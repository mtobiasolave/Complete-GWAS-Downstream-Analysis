"""Tests for the in-process LDSC summary writers used by the Snakefile (rules rg_summary, h2_summary).

They replace a shell command that passed one log path per pair/trait: with 210 rg pairs that command
exceeded cmd.exe's 8,191-character limit on Windows ("La linea de comandos es demasiado larga").

Run from the repository root:
    python -m unittest discover -s tests
"""

import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from ldsc_h2_summary import H2_RESULT_COLUMNS, write_summary as write_h2_summary  # noqa: E402
from ldsc_rg_summary import RG_RESULT_COLUMNS, write_summary as write_rg_summary  # noqa: E402

RG_LOG = """Summary of Genetic Correlation Results
p1 p2 rg se z p h2_obs h2_obs_se h2_int h2_int_se gcov_int gcov_int_se
results/munged/{a}.sumstats.gz results/munged/{b}.sumstats.gz {rg} 0.05 {z} {p} 0.1 0.01 1.0 0.01 0.0 0.01

Analysis finished
"""
H2_LOG = """Total Observed scale h2: 0.1234 (0.0101)
Lambda GC: 1.1
Mean Chi^2: 1.2
Intercept: 1.0050 (0.0070)
Ratio: 0.0250 (0.0350)
Analysis finished
"""


class SummaryWriterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_rg_summary_of_many_pairs(self):
        """300 pairs: far more paths than fit on a Windows command line; no subprocess is involved."""
        paths = []
        for i in range(300):
            a, b = f"TraitA{i:03d}", f"TraitB{i:03d}"
            path = self.dir / f"{a}__{b}.log"
            path.write_text(RG_LOG.format(a=a, b=b, rg=0.5, z=10.0, p=1e-20), encoding="utf-8")
            paths.append(str(path))
        self.assertGreater(len(" ".join(paths)), 8191)
        out = self.dir / "sub" / "rg_summary.tsv"
        summary = write_rg_summary(paths, 0.05, str(out))
        written = pd.read_csv(out, sep="\t")
        self.assertEqual(len(written), 300)
        self.assertEqual(list(written.columns), RG_RESULT_COLUMNS)
        self.assertEqual(len(summary), 300)
        self.assertTrue((written["rg"] == 0.5).all())

    def test_rg_summary_keeps_incomplete_logs(self):
        path = self.dir / "A__B.log"
        path.write_text("Reading summary statistics\n", encoding="utf-8")
        out = self.dir / "rg_summary.tsv"
        write_rg_summary([str(path)], 0.05, str(out))
        written = pd.read_csv(out, sep="\t")
        self.assertEqual(len(written), 1)
        self.assertTrue(written["rg"].isna().all())

    def test_h2_summary(self):
        paths = []
        for trait in ("T2", "T1"):
            path = self.dir / f"{trait}.log"
            path.write_text(H2_LOG, encoding="utf-8")
            paths.append(str(path))
        out = self.dir / "h2_summary.tsv"
        write_h2_summary(paths, str(out))
        written = pd.read_csv(out, sep="\t")
        self.assertEqual(list(written.columns), H2_RESULT_COLUMNS)
        self.assertEqual(list(written["Trait"]), ["T1", "T2"])
        self.assertTrue((written["h2 (observed)"] == 0.1234).all())


if __name__ == "__main__":
    unittest.main()
