"""Tests for scripts/ldsc_h2_summary.py: munge-time N passed back to h2 runs, prevalence checks.

Run from the repository root:
    python -m unittest discover -s tests
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from common_utils import munge_column_flags  # noqa: E402
from ldsc_h2_summary import h2_flags, munge_n_config, validate_prevalence  # noqa: E402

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
