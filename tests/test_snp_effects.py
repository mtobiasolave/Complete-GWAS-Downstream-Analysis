"""Tests for scripts/snp_effects.py (the app's SNP effect inspector helper).

Run from the repository root with snakemake9_env activated:
    python -m unittest discover -s tests -v
"""

import gzip
import json
import math
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import snp_effects as S  # noqa: E402


def records(*rows):
    """TRAIT + EFFECT_COLUMNS frame from (trait, a1, a2, metric, value, se, eaf) tuples."""
    frames = []
    for trait, a1, a2, metric, value, se, eaf in rows:
        raw = pd.DataFrame({"SNP": ["rsX"], "A1": [a1], "A2": [a2], metric: [value], "SE": [se],
                            "P": [0.01], **({"EAF": [eaf]} if eaf is not None else {})})
        frames.append(S.standardize_effects(raw).assign(TRAIT=trait))
    return pd.concat(frames, ignore_index=True)[["TRAIT"] + S.EFFECT_COLUMNS]


# =====================================================================
# (a) Scale conversion BETA <-> ln(OR)
# =====================================================================

class ScaleTests(unittest.TestCase):
    def test_beta_to_or_and_back(self):
        for beta in (-0.5, -0.01, 0.0, 0.03, 1.2):
            self.assertAlmostEqual(S.beta_to_or(beta), math.exp(beta))
            self.assertAlmostEqual(S.or_to_beta(S.beta_to_or(beta)), beta)
        self.assertAlmostEqual(S.or_to_beta(1.10), math.log(1.10))

    def test_invalid_or_is_missing(self):
        self.assertTrue(np.isnan(S.or_to_beta(0.0)))
        self.assertTrue(np.isnan(S.or_to_beta(-1.3)))
        self.assertTrue(np.isnan(S.or_to_beta(float("nan"))))
        out = S.or_to_beta(pd.Series([1.0, 0.0, -2.0, 2.0]))
        self.assertEqual([round(x, 6) if not np.isnan(x) else None for x in out], [0.0, None, None, round(math.log(2), 6)])

    def test_standardize_beta_or_and_z_files(self):
        beta = S.standardize_effects(pd.DataFrame({"SNP": ["rs1"], "A1": ["a"], "A2": ["g"], "BETA": [0.2],
                                                   "SE": [0.1], "P": [0.05]})).iloc[0]
        self.assertEqual((beta["METRIC"], beta["A1"], beta["A2"]), ("BETA", "A", "G"))
        self.assertAlmostEqual(beta["OR"], math.exp(0.2))
        self.assertAlmostEqual(beta["Z"], 2.0)
        self.assertEqual(beta["Z_SOURCE"], "BETA/SE")

        odds = S.standardize_effects(pd.DataFrame({"SNP": ["rs1", "rs2"], "A1": ["C", "C"], "A2": ["T", "T"],
                                                   "OR": [1.25, 0.0], "SE": [0.05, 0.05], "P": [1e-5, 0.5]}))
        self.assertAlmostEqual(odds.loc[0, "BETA"], math.log(1.25))
        self.assertEqual(odds.loc[0, "METRIC"], "OR")
        self.assertTrue(np.isnan(odds.loc[1, "BETA"]) and np.isnan(odds.loc[1, "OR"]))   # OR <= 0 guarded

        z_only = S.standardize_effects(pd.DataFrame({"SNP": ["rs1"], "A1": ["T"], "A2": ["G"], "Z": [-2.5],
                                                     "P": [0.012]})).iloc[0]
        self.assertEqual((z_only["METRIC"], z_only["Z"], z_only["Z_SOURCE"]), ("Z", -2.5, "reported"))
        self.assertTrue(np.isnan(z_only["BETA"]) and np.isnan(z_only["OR"]))

        no_se = S.standardize_effects(pd.DataFrame({"SNP": ["rs1"], "A1": ["T"], "A2": ["G"], "Beta": [-0.01],
                                                    "P": [0.05]})).iloc[0]
        self.assertAlmostEqual(no_se["Z"], -1.959964, places=5)                       # |Z| from P, sign of BETA
        self.assertEqual(no_se["Z_SOURCE"], "from P")

    def test_duplicate_snps_keep_first(self):
        out = S.standardize_effects(pd.DataFrame({"SNP": ["rs1", "rs1"], "A1": ["A", "G"], "A2": ["G", "A"],
                                                  "BETA": [0.1, -0.1], "P": [0.1, 0.1]}))
        self.assertEqual((len(out), out.loc[0, "A1"]), (1, "A"))


class ColumnDetectionTests(unittest.TestCase):
    """Headers of the raw GWAS formats in data/raw_data/."""

    def cols(self, header):
        return S.detect_effect_columns(header.split())

    def test_pgc_or_file(self):
        c = self.cols("CHR SNP BP A1 A2 FRQ_A_38691 FRQ_U_186843 INFO OR SE P Direction Nca Nco")
        self.assertEqual((c["A1"], c["A2"], c["OR"], c["BETA"], c["SE"], c["EAF"]),
                         ("A1", "A2", "OR", None, "SE", "FRQ_U_186843"))          # control frequency preferred

    def test_neale_ukb_ref_alt(self):
        c = self.cols("variant CHR BP ref alt SNP varid info AC AF minor_allele minor_AF N beta se tstat P")
        self.assertEqual((c["A1"], c["A2"], c["BETA"], c["SE"], c["EAF"], c["Z"]), ("alt", "ref", "beta", "se", "AF", None))

    def test_gwas_ssf_and_metal(self):
        c = self.cols("chromosome base_pair_location effect_allele other_allele beta standard_error "
                      "effect_allele_frequency p_value rsid n")
        self.assertEqual((c["SNP"], c["A1"], c["A2"], c["SE"], c["EAF"], c["P"]),
                         ("rsid", "effect_allele", "other_allele", "standard_error", "effect_allele_frequency", "p_value"))
        metal = self.cols("rsID Allele1 Allele2 Weight Zscore P-value HetISq Total_N")
        self.assertEqual((metal["A1"], metal["A2"], metal["Z"], metal["BETA"], metal["OR"]),
                         ("Allele1", "Allele2", "Zscore", None, None))
        cocaine = self.cols("SNP CHR BP A1 A2 Effect StdErr P.value Direction N A1_A2 A1_fl A2_fl")
        self.assertEqual((cocaine["A1"], cocaine["BETA"], cocaine["SE"]), ("A1", "Effect", "StdErr"))

    def test_maf_is_not_used_as_effect_allele_frequency(self):
        c = self.cols("CHR BP SNP A1 A2 BETA SE P MAF N Neff")
        self.assertIsNone(c["EAF"])
        self.assertEqual(self.cols("CHROM ID POS A1 A2 FCAS FCON BETA SE PVAL")["EAF"], "FCON")


# =====================================================================
# (b) A1/A2 swaps, (c) strand complements & palindromic SNPs
# =====================================================================

class HarmonizationTests(unittest.TestCase):
    def test_direct_and_swapped(self):
        self.assertEqual(S.harmonize_alleles("A", "G", "A", "G"), (1, S.STATUS_ALIGNED, True))
        self.assertEqual(S.harmonize_alleles("g", "a", "A", "G"), (-1, S.STATUS_FLIPPED, True))

    def test_swap_inverts_beta_or_and_z(self):
        h_beta, h_or, h_z = S.harmonize_effect(0.2, math.exp(0.2), 2.0, -1)
        self.assertAlmostEqual(h_beta, -0.2)
        self.assertAlmostEqual(h_or, 1 / math.exp(0.2))
        self.assertAlmostEqual(h_or, math.exp(-0.2))
        self.assertEqual(h_z, -2.0)
        self.assertEqual(S.harmonize_effect(0.2, 1.22, 2.0, 1), (0.2, 1.22, 2.0))
        self.assertTrue(all(np.isnan(x) for x in S.harmonize_effect(0.2, 1.22, 2.0, None)))

    def test_strand_complement(self):
        self.assertEqual(S.harmonize_alleles("T", "C", "A", "G"), (1, S.STATUS_STRAND_ALIGNED, True))
        self.assertEqual(S.harmonize_alleles("C", "T", "A", "G"), (-1, S.STATUS_STRAND_FLIPPED, True))
        self.assertEqual(S.harmonize_alleles("A", "C", "A", "G")[1], S.STATUS_MISMATCH)
        # Indels are never complemented
        self.assertEqual(S.harmonize_alleles("CA", "C", "CA", "C"), (1, S.STATUS_ALIGNED, True))
        self.assertEqual(S.harmonize_alleles("GT", "G", "CA", "C")[1], S.STATUS_MISMATCH)

    def test_missing_alleles(self):
        self.assertEqual(S.harmonize_alleles("", "G", "A", "G"), (None, S.STATUS_NO_ALLELES, False))
        self.assertEqual(S.harmonize_alleles(float("nan"), "G", "A", "G")[1], S.STATUS_NO_ALLELES)

    def test_palindromic_without_frequencies_is_flagged(self):
        self.assertTrue(S.is_palindromic("A", "T") and S.is_palindromic("g", "c"))
        self.assertFalse(S.is_palindromic("A", "G"))
        self.assertEqual(S.harmonize_alleles("A", "T", "A", "T"), (1, S.STATUS_PAL_AMBIGUOUS, False))
        self.assertEqual(S.harmonize_alleles("T", "A", "A", "T"), (-1, S.STATUS_PAL_AMBIGUOUS, False))
        # Frequencies near 0.5 cannot decide the strand either
        self.assertEqual(S.harmonize_alleles("A", "T", "A", "T", eaf=0.45, ref_eaf=0.2)[1], S.STATUS_PAL_AMBIGUOUS)
        self.assertEqual(S.harmonize_alleles("A", "T", "A", "T", eaf=0.2, ref_eaf=0.57)[1], S.STATUS_PAL_AMBIGUOUS)

    def test_palindromic_resolved_by_frequency(self):
        # Same labels, same frequency side: same strand
        self.assertEqual(S.harmonize_alleles("A", "T", "A", "T", eaf=0.20, ref_eaf=0.22), (1, S.STATUS_PAL_ALIGNED, True))
        # Same labels, opposite frequency side: the trait's A is the reference's T
        self.assertEqual(S.harmonize_alleles("A", "T", "A", "T", eaf=0.80, ref_eaf=0.22), (-1, S.STATUS_PAL_FLIPPED, True))
        # Swapped labels: expected frequency of the trait's A1 (= T) is 1 - 0.22
        self.assertEqual(S.harmonize_alleles("T", "A", "A", "T", eaf=0.78, ref_eaf=0.22), (-1, S.STATUS_PAL_ALIGNED, True))
        self.assertEqual(S.harmonize_alleles("T", "A", "A", "T", eaf=0.21, ref_eaf=0.22), (1, S.STATUS_PAL_FLIPPED, True))
        self.assertEqual(S.harmonize_alleles("C", "A", "C", "G")[1], S.STATUS_MISMATCH)


class RecordTableTests(unittest.TestCase):
    def test_reference_is_first_trait_and_can_be_flipped(self):
        recs = records(("T1", "G", "A", "OR", 1.10, 0.02, None),
                       ("T2", "A", "G", "BETA", 0.05, 0.01, None),
                       ("T3", "C", "T", "BETA", 0.03, 0.01, None))          # strand complement of G/A
        ref, table = S.harmonize_records(recs)
        self.assertEqual((ref["trait"], ref["A1"], ref["A2"]), ("T1", "G", "A"))
        t = table.set_index("Trait")
        self.assertEqual(list(t["Harmonization status"]), [S.STATUS_REFERENCE, S.STATUS_FLIPPED, S.STATUS_STRAND_ALIGNED])
        self.assertAlmostEqual(t.loc["T1", "Harmonized BETA"], math.log(1.10))
        self.assertAlmostEqual(t.loc["T2", "Harmonized BETA"], -0.05)
        self.assertAlmostEqual(t.loc["T2", "Harmonized OR"], 1 / math.exp(0.05))
        self.assertEqual(list(t["Direction"]), [S.RISK, S.PROTECTIVE, S.RISK])
        self.assertAlmostEqual(t.loc["T1", "CI_LOW"], math.log(1.10) - 1.96 * 0.02)

        ref_f, flipped = S.harmonize_records(recs, flip=True)
        self.assertEqual((ref_f["A1"], ref_f["A2"]), ("A", "G"))
        f = flipped.set_index("Trait")
        self.assertAlmostEqual(f.loc["T1", "Harmonized BETA"], -math.log(1.10))
        self.assertAlmostEqual(f.loc["T1", "Harmonized OR"], 1 / 1.10)
        self.assertEqual(list(f["Direction"]), [S.PROTECTIVE, S.RISK, S.PROTECTIVE])
        self.assertEqual(list(table.columns[:len(S.TABLE_COLUMNS)]), S.TABLE_COLUMNS)

    def test_z_only_trait_uses_harmonized_z(self):
        recs = records(("T1", "A", "G", "BETA", 0.05, 0.01, None), ("T2", "G", "A", "Z", 3.1, None, None))
        _, table = S.harmonize_records(recs)
        t = table.set_index("Trait")
        self.assertTrue(np.isnan(t.loc["T2", "Harmonized BETA"]))
        self.assertEqual((t.loc["T2", "Harmonized Z"], t.loc["T2", "Direction"]), (-3.1, S.PROTECTIVE))
        self.assertIn("only Z reported", t.loc["T2", "Original metric"])

    def test_palindromic_reference_prefers_a_trait_with_frequency(self):
        recs = records(("T1", "A", "T", "BETA", 0.05, 0.01, None),       # no EAF
                       ("T2", "A", "T", "BETA", 0.04, 0.01, 0.15),
                       ("T3", "A", "T", "BETA", -0.02, 0.01, 0.86),       # opposite strand -> flipped
                       ("T4", "T", "A", "BETA", 0.03, 0.01, None))
        ref, table = S.harmonize_records(recs)
        self.assertEqual(ref["trait"], "T2")
        t = table.set_index("Trait")
        self.assertEqual(t.loc["T1", "Harmonization status"], S.STATUS_PAL_AMBIGUOUS)
        self.assertEqual(t.loc["T3", "Harmonization status"], S.STATUS_PAL_FLIPPED)
        self.assertAlmostEqual(t.loc["T3", "Harmonized BETA"], 0.02)
        self.assertEqual(list(t["COUNTED"]), [False, True, True, False])


# =====================================================================
# (d) Concordance summaries
# =====================================================================

class ConcordanceTests(unittest.TestCase):
    def table(self, directions, counted=None):
        counted = counted or [True] * len(directions)
        return pd.DataFrame({"Trait": [f"T{i}" for i in range(len(directions))], "Direction": directions,
                             "COUNTED": counted})

    def test_concordant_risk(self):
        s = S.concordance_summary(self.table([S.RISK] * 7), "G")
        self.assertEqual(s["kind"], "concordant_risk")
        self.assertEqual(s["message"], "Concordant Risk Effect: All 7/7 traits show a Risk direction for allele G")

    def test_concordant_protective(self):
        s = S.concordance_summary(self.table([S.PROTECTIVE] * 7), "G")
        self.assertEqual(s["message"], "Concordant Protective Effect: All 7/7 traits show a Protective direction for allele G")

    def test_discordant(self):
        s = S.concordance_summary(self.table([S.RISK] * 5 + [S.PROTECTIVE] * 2), "G")
        self.assertEqual((s["kind"], s["n_risk"], s["n_protective"]), ("discordant", 5, 2))
        self.assertEqual(s["message"], "Discordant Effect Direction: 5 traits Risk vs. 2 traits Protective for allele G")

    def test_uncounted_traits_are_reported_not_counted(self):
        s = S.concordance_summary(self.table([S.RISK, S.RISK, S.PROTECTIVE, S.UNKNOWN], [True, True, False, False]), "A")
        self.assertEqual((s["kind"], s["n"], s["n_excluded"]), ("concordant_risk", 2, 2))
        self.assertTrue(s["message"].startswith("Concordant Risk Effect: All 2/2 traits"))
        self.assertIn("2 trait(s) not counted", s["message"])
        self.assertEqual(S.concordance_summary(self.table([S.UNKNOWN], [False]), "A")["kind"], "none")

    def test_single_trait_is_not_called_concordant(self):
        s = S.concordance_summary(self.table([S.PROTECTIVE, S.RISK], [True, False]), "C")
        self.assertEqual(s["kind"], "single")
        self.assertTrue(s["message"].startswith("Only 1 trait counted: Protective direction for allele C"))


# =====================================================================
# Raw-file extraction & disk cache
# =====================================================================

class ExtractionCacheTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.gwas = self.dir / "TraitA_gwas.txt.gz"
        self.write_gwas([("rs1", "A", "G", 1.2), ("rs2", "C", "T", 0.9), ("rs3", "A", "T", 1.05)])
        self.cache = self.dir / "cache"

    def write_gwas(self, rows):
        lines = ["CHR SNP BP A1 A2 FRQ_U_100 OR SE P"] + [f"1 {s} {i} {a1} {a2} 0.2 {o} 0.01 0.001"
                                                          for i, (s, a1, a2, o) in enumerate(rows, start=1)]
        with gzip.open(self.gwas, "wt") as f:
            f.write("\n".join(lines) + "\n")

    def test_extracts_once_and_only_new_snps(self):
        with mock.patch.object(S, "extract_matching_gwas_df", wraps=S.extract_matching_gwas_df) as spy:
            rows, cols = S.trait_effects("TraitA", str(self.gwas), {"rs1", "rs9"}, self.cache)
            self.assertEqual(list(rows["SNP"]), ["rs1"])
            self.assertEqual((cols["OR"], cols["EAF"]), ("OR", "FRQ_U_100"))
            self.assertAlmostEqual(rows.loc[0, "BETA"], math.log(1.2))
            S.trait_effects("TraitA", str(self.gwas), {"rs1", "rs9"}, self.cache)       # all cached
            self.assertEqual(spy.call_count, 1)
            self.assertFalse(S.needs_extraction(self.cache, "TraitA", str(self.gwas), {"rs1", "rs9"}))
            self.assertTrue(S.needs_extraction(self.cache, "TraitA", str(self.gwas), {"rs2"}))
            rows2, _ = S.trait_effects("TraitA", str(self.gwas), {"rs1", "rs2"}, self.cache)
            self.assertEqual(spy.call_args[0][1], {"rs2"})                              # only the new SNP
            self.assertEqual(sorted(rows2["SNP"]), ["rs1", "rs2"])
        meta = json.loads((self.cache / "TraitA.json").read_text())
        self.assertEqual(meta["queried"], ["rs1", "rs2", "rs9"])
        self.assertNotIn(str(self.dir), json.dumps(meta))                               # no absolute paths

    def test_cache_resets_when_the_gwas_file_changes(self):
        S.trait_effects("TraitA", str(self.gwas), {"rs1"}, self.cache)
        time.sleep(0.05)
        self.write_gwas([("rs1", "G", "A", 0.8)])
        os.utime(self.gwas, ns=(time.time_ns(), time.time_ns()))
        self.assertTrue(S.needs_extraction(self.cache, "TraitA", str(self.gwas), {"rs1"}))
        rows, _ = S.trait_effects("TraitA", str(self.gwas), {"rs1"}, self.cache)
        self.assertEqual((rows.loc[0, "A1"], rows.loc[0, "REPORTED"]), ("G", 0.8))

    def test_cached_alleles_round_trip_as_text(self):
        S.trait_effects("TraitA", str(self.gwas), {"rs3"}, self.cache)
        rows, _ = S.trait_effects("TraitA", str(self.gwas), {"rs3"}, self.cache)       # read from the TSV
        self.assertEqual((rows.loc[0, "A1"], rows.loc[0, "A2"], rows.loc[0, "EAF"]), ("A", "T", 0.2))

    def test_snp_records_follow_trait_order(self):
        effects = {"T2": S.standardize_effects(pd.DataFrame({"SNP": ["rs1"], "A1": ["A"], "A2": ["G"], "BETA": [0.1], "P": [0.1]})),
                   "T1": S.standardize_effects(pd.DataFrame({"SNP": ["rs1"], "A1": ["G"], "A2": ["A"], "BETA": [0.2], "P": [0.1]}))}
        recs = S.snp_records("rs1", ["T1", "T2", "T3"], effects)
        self.assertEqual(list(recs["TRAIT"]), ["T1", "T2"])
        self.assertTrue(S.snp_records("rsZ", ["T1"], effects).empty)


if __name__ == "__main__":
    unittest.main()
