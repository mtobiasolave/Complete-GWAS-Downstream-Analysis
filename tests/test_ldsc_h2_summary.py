"""Tests for scripts/ldsc_h2_summary.py: munge-time N passed back to h2 runs, prevalence checks.

Run from the repository root:
    python -m unittest discover -s tests
"""

import gzip
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from common_utils import munge_column_flags  # noqa: E402
from ldsc_h2_summary import h2_flags, munge_n_config, munge_n_source, validate_prevalence  # noqa: E402

# Header of a GWAS without an N column (the failing HPC trait), and one with an Neff column
NO_N_HEADER = ["snp", "chr", "bp", "allele1", "allele2", "z", "p.value"]
NEFF_HEADER = ["SNP", "CHR", "BP", "A1", "A2", "BETA", "P", "Neff"]


def munge_log(call_flags: str) -> str:
    """Minimal munge_sumstats.py log with the given flags in its Call block."""
    return (
        "Call: \n./munge_sumstats.py \\\n--out results/munged/T \\\n"
        f"{call_flags} \\\n--sumstats data/raw_data/T_gwas.txt.gz \n\nInterpreting column names as follows:\n"
    )


class MungeNConfigTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write_log(self, trait: str, call_flags: str) -> None:
        (self.dir / f"{trait}.log").write_text(munge_log(call_flags), encoding="utf-8")

    def test_manual_n_is_passed_back(self):
        self.write_log("OpioidUseDisorder", "--N 425944.0")
        cfg = munge_n_config(["OpioidUseDisorder"], self.dir)
        self.assertEqual(cfg, {"n_override": {"OpioidUseDisorder": 425944}, "n_col_override": {"OpioidUseDisorder": ""}})

    def test_non_integer_manual_n_kept_as_float(self):
        self.write_log("T", "--N 1234.5")
        self.assertEqual(munge_n_config(["T"], self.dir)["n_override"]["T"], 1234.5)

    def test_n_column_is_passed_back_with_empty_manual_n(self):
        self.write_log("BD", "--N-col Neff")
        cfg = munge_n_config(["BD"], self.dir)
        self.assertEqual(cfg, {"n_override": {"BD": ""}, "n_col_override": {"BD": "Neff"}})

    def test_missing_or_flagless_log_is_left_out(self):
        self.write_log("NoFlag", "--snp SNP")
        self.assertEqual(munge_n_config(["Missing", "NoFlag"], self.dir), {})

    def test_mixed_traits(self):
        self.write_log("A", "--N 1000")
        self.write_log("B", "--N-col N_EFF")
        cfg = munge_n_config(["A", "B", "Missing"], self.dir)
        self.assertEqual(set(cfg["n_override"]), {"A", "B"})
        self.assertNotIn("Missing", cfg["n_col_override"])

    def test_config_survives_json_and_rebuilds_munge_flags(self):
        """Regression: the HPC h2 run failed with 'No sample-size column in header [...]'."""
        self.write_log("OUD", "--N 425944.0")
        self.write_log("BD", "--N-col Neff")
        cfg = json.loads(json.dumps(munge_n_config(["OUD", "BD"], self.dir)))
        with self.assertRaisesRegex(ValueError, "No sample-size column"):
            munge_column_flags(NO_N_HEADER)
        oud = munge_column_flags(NO_N_HEADER, cfg["n_override"]["OUD"], cfg["n_col_override"]["OUD"])
        self.assertEqual(oud, ["--snp", "snp", "--a1", "allele1", "--a2", "allele2", "--p", "p.value", "--N", "425944"])
        bd = munge_column_flags(NEFF_HEADER, cfg["n_override"]["BD"], cfg["n_col_override"]["BD"])
        self.assertEqual(bd[-2:], ["--N-col", "Neff"])

    def test_snakemake_string_values_still_work(self):
        """Compute jobs re-parse --config and receive numbers as strings ('425944')."""
        self.assertEqual(munge_column_flags(NO_N_HEADER, "425944", "")[-2:], ["--N", "425944"])


INTERPRETED_WITH_N_COLUMNS = (
    "Interpreting column names as follows:\nSNP:\tVariant ID (e.g., rs number)\nP:\tp-Value\n"
    "N:\tSample size\nN_CAS:\tNumber of cases\nN_CON:\tNumber of controls\n\n"
    "Removed 244 SNPs with N < 249508.99 (1289 SNPs remain).\n"
)
INTERPRETED_WITHOUT_N = "Interpreting column names as follows:\nSNP:\tVariant ID (e.g., rs number)\nP:\tp-Value\n\n"


class MungeNSourceTests(unittest.TestCase):
    """The N reported in the h2 tab must be the N LDSC actually wrote to the munged file."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def source(self, text: str):
        path = self.dir / "T.log"
        path.write_text(text, encoding="utf-8")
        return munge_n_source(path)

    def test_manual_n_applied(self):
        log = munge_log("--N 55627.0") + INTERPRETED_WITHOUT_N + "Using N = 55627.0\n"
        self.assertEqual(self.source(log), ("manual", "manual N = 55,627"))

    def test_manual_n_ignored_when_gwas_has_n_columns(self):
        """Regression (CUD2020): LDSC ignores --N if the GWAS has N/N_CAS/N_CON and uses its total N."""
        kind, detail = self.source(munge_log("--N 55627.0") + INTERPRETED_WITH_N_COLUMNS)
        self.assertEqual(kind, "total")
        self.assertIn("N, N_CAS, N_CON", detail)
        self.assertIn("manual N = 55,627 was ignored", detail)

    def test_manual_n_ignored_hpc_log_with_spaces(self):
        """The CUD munge log as copied from the HPC (column descriptions after spaces, not a tab)."""
        log = munge_log("--N 55627.0") + "N:      Sample size\nN_CAS:  Number of cases\nN_CON:  Number of controls\n"
        self.assertEqual(self.source(log)[0], "total")

    def test_n_columns(self):
        self.assertEqual(self.source(munge_log("--N-col Neff"))[0], "effective")
        self.assertEqual(self.source(munge_log("--N-col Neff_half"))[0], "half_effective")
        self.assertEqual(self.source(munge_log("--N-col N"))[0], "total")
        self.assertEqual(self.source(munge_log("--snp SNP"))[0], "unknown")


CUD_HEADER = ["CHR", "SNP", "BP", "A1", "A2", "Z", "P", "N", "N_CAS", "N_CON"]
LDSC_MUNGE = Path(__file__).resolve().parents[2] / "ldsc" / "munge_sumstats.py"


class ManualNMungeFlagTests(unittest.TestCase):
    """A manual N must reach the munged file: LDSC ignores --N when the GWAS has N columns."""

    def test_manual_n_ignores_the_files_n_columns(self):
        flags = munge_column_flags(CUD_HEADER, 55627.0, "")
        self.assertEqual(flags[-4:], ["--N", "55627", "--ignore", "N,N_CAS,N_CON"])

    def test_ldsc_name_cleaning_and_aliases(self):
        header = ["SNP", "A1", "A2", "P", "Weight", "n.cases", "N-CONTROLS", "NSTUDY", "Neff"]
        self.assertEqual(munge_column_flags(header, 1000, "")[-2:], ["--ignore", "Weight,n.cases,N-CONTROLS"])

    def test_no_ignore_without_manual_n_or_n_columns(self):
        self.assertNotIn("--ignore", munge_column_flags(CUD_HEADER))
        self.assertNotIn("--ignore", munge_column_flags(CUD_HEADER, "", "N"))
        self.assertNotIn("--ignore", munge_column_flags(NO_N_HEADER, 425944, ""))

    @unittest.skipUnless(LDSC_MUNGE.is_file(), "sibling ../ldsc checkout not found")
    def test_ldsc_writes_the_manual_n(self):
        """End to end with munge_sumstats.py: every munged N is the manual N (CUD2020 regression)."""
        alleles = [("A", "G"), ("C", "T"), ("G", "A"), ("T", "C")]
        rows = "".join(
            f"1 rs{i} {1000 + i} {alleles[i % 4][0]} {alleles[i % 4][1]} {(i % 5 - 2) / 2:.2f} "
            f"{min(1.0, (i + 1) / 60):.4g} {368000 - i} {16000 + i} {352000 - 2 * i}\n"
            for i in range(1, 41)
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "CUD_gwas.txt").write_text(" ".join(CUD_HEADER) + "\n" + rows, encoding="utf-8")
            flags = munge_column_flags(CUD_HEADER, 55627.0, "")
            result = subprocess.run(
                [sys.executable, str(LDSC_MUNGE), "--sumstats", "CUD_gwas.txt", "--out", "CUD", *flags],
                capture_output=True, text=True, cwd=tmp,
            )
            self.assertEqual(result.returncode, 0, msg=result.stdout[-2000:])
            with gzip.open(tmp / "CUD.sumstats.gz", "rt") as f:
                munged = [line.split() for line in f]
            self.assertEqual(len(munged), 41)
            self.assertEqual({float(row[4]) for row in munged[1:]}, {55627.0})
            self.assertEqual(munge_n_source(tmp / "CUD.log"), ("manual", "manual N = 55,627"))


class PrevalenceTests(unittest.TestCase):
    def test_liability_flags(self):
        cfg = {"prevalence": {"T": {"pop_prev": 0.02, "samp_prev": 0.5}}}
        self.assertEqual(h2_flags("T", cfg), ["--samp-prev", "0.5", "--pop-prev", "0.02"])

    def test_string_prevalences_from_compute_jobs(self):
        cfg = {"prevalence": {"T": {"pop_prev": "0.02", "samp_prev": "0.5"}}}
        self.assertEqual(h2_flags("T", cfg), ["--samp-prev", "0.5", "--pop-prev", "0.02"])

    def test_observed_scale_has_no_flags(self):
        self.assertEqual(h2_flags("T", {"prevalence": {"T": {"pop_prev": "", "samp_prev": ""}}}), [])
        self.assertEqual(h2_flags("T", {}), [])

    def test_invalid_prevalences(self):
        for pop, samp in ((0.02, None), (0, 0.5), (1, 0.5), (0.02, 1.0), (2.0, 0.5)):
            with self.subTest(pop=pop, samp=samp), self.assertRaises(ValueError):
                validate_prevalence(pop, samp)


if __name__ == "__main__":
    unittest.main()
