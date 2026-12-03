"""Compressed (.gz / BGZF .bgz) and plain raw GWAS files must behave identically everywhere.

Covers trait discovery (suffix stripping, one entry per trait), header sniffing, the munge column
flags, the DNA and RNA overlap readers, the SNP effect inspector and LDSC munge_sumstats.py
(sibling ../ldsc checkout, skipped when absent). Each consumer reads the same synthetic GWAS stored
plain, gzip, BGZF and gzip-under-a-plain-name, and must return the same result.

Run from the repository root:
    python -m unittest discover -s tests
"""

import gzip
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

from common_utils import (  # noqa: E402
    discover_gwas,
    extract_matching_gwas_df,
    gwas_lookup,
    is_gzipped,
    munge_column_flags,
    open_text_auto,
    read_gwas_header,
    split_gwas_name,
)
from overlap_dna_asm import MAPPING_COLUMNS, run_overlap_dna_asm  # noqa: E402
from overlap_rna_m6a import run_overlap_rna_m6a  # noqa: E402
import snp_effects  # noqa: E402

LDSC_MUNGE = REPO.parent / "ldsc" / "munge_sumstats.py"

# Non-ambiguous alleles (munge_sumstats.py drops A/T and C/G SNPs)
ALLELES = [("A", "G"), ("C", "T"), ("G", "A"), ("T", "C")]
GWAS_TEXT = "SNP\tCHR\tBP\tA1\tA2\tBETA\tSE\tP\tN\n" + "".join(
    f"rs{i}\t1\t{1000 + i}\t{ALLELES[i % 4][0]}\t{ALLELES[i % 4][1]}\t{(i % 7 - 3) / 100:.3f}\t0.010\t"
    f"{min(1.0, (i + 1) / 60):.4g}\t10000\n"
    for i in range(1, 51)
)


def bgzf(data: bytes, block_size: int = 64) -> bytes:
    """BGZF (bgzip) encoding: many small gzip members with the BC extra field, plus the EOF block."""
    out = b""
    for start in range(0, len(data), block_size):
        chunk = data[start:start + block_size]
        comp = zlib.compressobj(6, zlib.DEFLATED, -15)
        cdata = comp.compress(chunk) + comp.flush()
        header = b"\x1f\x8b\x08\x04" + b"\x00" * 4 + b"\x00\xff" + struct.pack("<H", 6) + b"BC"
        header += struct.pack("<HH", 2, 18 + len(cdata) + 8 - 1)
        out += header + cdata + struct.pack("<II", zlib.crc32(chunk) & 0xFFFFFFFF, len(chunk))
    return out + bytes.fromhex("1f8b08040000000000ff0600424302001b0003000000000000000000")


class GzFixture(unittest.TestCase):
    """Writes the synthetic GWAS as plain, .gz, .bgz and gzip-named-.txt files."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        data = GWAS_TEXT.encode("utf-8")
        self.files = {
            "plain": self.dir / "Plain_gwas.txt",
            "gz": self.dir / "Gz_gwas.txt.gz",
            "bgz": self.dir / "Bgz_gwas.txt.bgz",
            "misnamed": self.dir / "Misnamed_gwas.tsv",  # gzip content, plain name
        }
        self.files["plain"].write_bytes(data)
        self.files["gz"].write_bytes(gzip.compress(data))
        self.files["bgz"].write_bytes(bgzf(data))
        self.files["misnamed"].write_bytes(gzip.compress(data))

    def tearDown(self):
        self.tmp.cleanup()


class DiscoveryTests(unittest.TestCase):
    def test_suffix_stripping(self):
        cases = {
            "Trait_gwas.txt.gz": "Trait", "Trait_gwas.tsv.gz": "Trait", "Trait_gwas.txt.bgz": "Trait",
            "Trait_gwas.txt": "Trait", "Trait_gwas.tsv": "Trait", "Trait_gwas.gz": "Trait",
            "Trait.sumstats.gz": "Trait", "Trait.txt.gz": "Trait", "Trait.tsv.bgz": "Trait",
            "Trait.txt": "Trait", "Trait.gz": "Trait", "Trait.bgz": "Trait",
            "SUD2023_gwas.txt.gz": "SUD2023",
        }
        for name, trait in cases.items():
            with self.subTest(name=name):
                self.assertEqual(split_gwas_name(name)[0], trait)
        for name in ("Trait_gwas.txt.gz.bak", "README.md", "_gwas.txt.gz", ".gz"):
            with self.subTest(name=name):
                self.assertIsNone(split_gwas_name(name))

    def test_one_entry_per_trait_compressed_gwas_file_preferred(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            for name in ("A_gwas.txt", "A_gwas.txt.gz", "B.txt", "B_gwas.txt.bgz", "C.txt.gz", "C_gwas.txt",
                         "D.gz", "E_gwas.txt.gz.bak", ".hidden_gwas.txt"):
                (raw / name).write_text("SNP P\n", encoding="utf-8")
            (raw / "sub_gwas.txt").mkdir()
            found = {trait: Path(path).name for trait, path in discover_gwas(raw).items()}
        self.assertEqual(found, {
            "A": "A_gwas.txt.gz",     # same trait plain + gz: the gz, as before this change
            "B": "B_gwas.txt.bgz",
            "C": "C_gwas.txt",        # "_gwas" naming over a bare ".txt.gz", as before
            "D": "D.gz",
        })


class HeaderAndReaderTests(GzFixture):
    def test_gzip_detected_from_magic_bytes(self):
        self.assertEqual({k: is_gzipped(p) for k, p in self.files.items()},
                         {"plain": False, "gz": True, "bgz": True, "misnamed": True})

    def test_header_sniffing_without_unicode_errors(self):
        expected = ["SNP", "CHR", "BP", "A1", "A2", "BETA", "SE", "P", "N"]
        for kind, path in self.files.items():
            with self.subTest(kind=kind):
                self.assertEqual(read_gwas_header(path), expected)
        # Plain open() of a gzip file is what raised "'utf-8' codec can't decode byte 0x8b"
        with self.assertRaises(UnicodeDecodeError):
            with open(self.files["gz"], encoding="utf-8") as f:
                f.readline()

    def test_full_stream_is_identical(self):
        """BGZF has many gzip members; every line must be read, not just the first block's."""
        for kind, path in self.files.items():
            with self.subTest(kind=kind), open_text_auto(path) as f:
                self.assertEqual(f.read(), GWAS_TEXT)

    def test_munge_flags_from_compressed_header(self):
        flags = {kind: munge_column_flags(read_gwas_header(path)) for kind, path in self.files.items()}
        self.assertEqual(flags["plain"], ["--snp", "SNP", "--a1", "A1", "--a2", "A2", "--p", "P", "--N-col", "N"])
        self.assertTrue(all(f == flags["plain"] for f in flags.values()))


class ConsumerTests(GzFixture):
    SNPS = {"rs3", "rs10", "rs25", "rs49", "rs_absent"}

    def assert_same_for_all(self, results: dict):
        reference = results["plain"]
        for kind, result in results.items():
            with self.subTest(kind=kind):
                pd.testing.assert_frame_equal(result.reset_index(drop=True), reference.reset_index(drop=True))

    def test_raw_row_extraction(self):
        self.assert_same_for_all({k: extract_matching_gwas_df(str(p), self.SNPS) for k, p in self.files.items()})

    def test_dna_overlap_reader(self):
        self.assert_same_for_all({k: gwas_lookup(str(p), self.SNPS) for k, p in self.files.items()})

    def test_dna_overlap_script(self):
        mapping = self.dir / "mapping.tsv"
        pd.DataFrame(
            [("cg1", "rs3", "rs3", "TAG"), ("cg1", "rs3", "rs10", "PROXY"), ("cg2", "rs25", "rs25", "TAG")],
            columns=MAPPING_COLUMNS,
        ).to_csv(mapping, sep="\t", index=False)
        results = {}
        for kind, path in self.files.items():
            out_all, out_sig = self.dir / f"{kind}_all.tsv", self.dir / f"{kind}_sig.tsv"
            run_overlap_dna_asm(str(mapping), str(path), "T", str(out_all), str(out_sig), alpha=0.05)
            results[kind] = pd.read_csv(out_all, sep="\t")
        self.assertGreater(len(results["plain"]), 0)
        self.assert_same_for_all(results)

    def test_rna_overlap_script(self):
        snp_list = self.dir / "m6a.txt"
        snp_list.write_text("\n".join(sorted(self.SNPS)) + "\n", encoding="utf-8")
        results = {}
        for kind, path in self.files.items():
            out = self.dir / f"{kind}_rna.tsv"
            run_overlap_rna_m6a(str(snp_list), str(path), "T", str(out), alpha=0.05)
            results[kind] = pd.read_csv(out, sep="\t")
        self.assertEqual(len(results["plain"]), 4)
        self.assert_same_for_all(results)

    def test_snp_effect_inspector(self):
        results = {}
        for kind, path in self.files.items():
            rows, columns = snp_effects.trait_effects("T", str(path), self.SNPS, self.dir / f"cache_{kind}")
            self.assertEqual(columns, snp_effects.trait_effects("T", str(self.files["plain"]), self.SNPS,
                                                                 self.dir / "cache_ref")[1])
            results[kind] = rows.sort_values("SNP")
        self.assertEqual(len(results["plain"]), 4)
        self.assert_same_for_all(results)


@unittest.skipUnless(LDSC_MUNGE.is_file(), "sibling ../ldsc checkout not found")
class LdscMungeTests(GzFixture):
    """munge_sumstats.py reads .gz/.bgz directly (needs the read_header fix of patches/ldsc_python3.patch).

    LDSC picks the decompressor from the extension, so the misnamed file is not part of this test.
    """

    def munge(self, kind: str) -> str:
        out = self.dir / f"munged_{kind}"
        result = subprocess.run(
            [sys.executable, str(LDSC_MUNGE), "--sumstats", str(self.files[kind]), "--out", str(out)],
            capture_output=True, text=True, cwd=self.dir,
        )
        self.assertEqual(result.returncode, 0, msg=result.stdout[-2000:] + result.stderr[-2000:])
        with gzip.open(f"{out}.sumstats.gz", "rt") as f:
            return f.read()

    def test_compressed_inputs_munge_like_plain(self):
        plain = self.munge("plain")
        self.assertEqual(len(plain.splitlines()), 51)  # header + 50 SNPs
        self.assertEqual(self.munge("gz"), plain)
        self.assertEqual(self.munge("bgz"), plain)


if __name__ == "__main__":
    unittest.main()
