"""Tests for scripts/gwas_preview.py: bounded header + first-rows preview of raw GWAS files.

Run from the repository root:
    python -m unittest discover -s tests
"""

import gzip
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import gwas_preview  # noqa: E402
from gwas_preview import compression_type, preview_gwas  # noqa: E402

HEADER = ["SNP", "CHR", "BP", "A1", "A2", "BETA", "P"]


def gwas_lines(n_rows: int, sep: str = "\t", header_prefix: str = "") -> list:
    rows = [header_prefix + sep.join(HEADER)]
    rows += [sep.join([f"rs{i}", "1", str(1000 + i), "A", "G", f"{(i % 7 - 3) / 100:.2f}", f"{(i + 1) / (n_rows + 2):.4g}"])
             for i in range(1, n_rows + 1)]
    return [r + "\n" for r in rows]


def bgzf_block(data: bytes) -> bytes:
    """One BGZF block: a gzip member with the 'BC' extra subfield (SAM/BAM spec 4.1)."""
    import struct
    import zlib

    comp = zlib.compressobj(6, zlib.DEFLATED, -15)
    body = comp.compress(data) + comp.flush()
    extra = b"BC" + struct.pack("<HH", 2, len(body) + 25)
    header = b"\x1f\x8b\x08\x04" + b"\x00" * 4 + b"\x00\xff" + struct.pack("<H", len(extra)) + extra
    return header + body + struct.pack("<II", zlib.crc32(data) & 0xFFFFFFFF, len(data) & 0xFFFFFFFF)


class GwasPreviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name: str, lines: list) -> Path:
        path = self.dir / name
        path.write_text("".join(lines), encoding="utf-8")
        return path

    def test_uncompressed_tsv_returns_header_and_exactly_ten_rows(self):
        prev = preview_gwas(self.write("T_gwas.tsv", gwas_lines(50)))
        self.assertTrue(prev.ok, prev.error)
        self.assertEqual(prev.columns, HEADER)
        self.assertEqual(len(prev.rows), 10)
        self.assertEqual(prev.rows[0][0], "rs1")
        self.assertEqual(prev.rows[-1][0], "rs10")
        self.assertEqual((prev.delimiter, prev.compression), ("tab", "uncompressed"))
        self.assertFalse(prev.reached_eof)
        df = prev.frame()
        self.assertEqual(df.shape, (10, 7))
        self.assertTrue(pd_is_numeric(df["BP"]) and pd_is_numeric(df["P"]))
        self.assertFalse(pd_is_numeric(df["SNP"]))

    def test_gzip_file(self):
        path = self.dir / "T_gwas.txt.gz"
        with gzip.open(path, "wt", encoding="utf-8") as f:
            f.writelines(gwas_lines(30, sep=" "))
        prev = preview_gwas(path)
        self.assertTrue(prev.ok, prev.error)
        self.assertEqual((prev.compression, prev.delimiter), ("gzip", "whitespace"))
        self.assertEqual(prev.columns, HEADER)
        self.assertEqual(len(prev.rows), 10)
        self.assertEqual(prev.size_bytes, path.stat().st_size)

    def test_bgzf_file(self):
        path = self.dir / "T_gwas.txt.bgz"
        data = "".join(gwas_lines(25)).encode("utf-8")
        path.write_bytes(bgzf_block(data[:200]) + bgzf_block(data[200:]) + bgzf_block(b""))
        prev = preview_gwas(path)
        self.assertTrue(prev.ok, prev.error)
        self.assertEqual(prev.compression, "BGZF (bgzip)")
        self.assertEqual([r[0] for r in prev.rows], [f"rs{i}" for i in range(1, 11)])

    def test_metadata_lines_and_hash_prefixed_header(self):
        lines = ["##fileformat=GWAS-SSF\n", "##genome_build=GRCh37\n", "\n"] + gwas_lines(12, header_prefix="#")
        prev = preview_gwas(self.write("T_gwas.tsv", lines))
        self.assertTrue(prev.ok, prev.error)
        self.assertEqual(prev.metadata_lines, 2)
        self.assertEqual(prev.columns, HEADER)       # leading '#' stripped
        self.assertEqual(len(prev.rows), 10)

    def test_comma_delimited(self):
        prev = preview_gwas(self.write("T_gwas.txt", gwas_lines(3, sep=",")))
        self.assertEqual((prev.delimiter, prev.columns), ("comma", HEADER))

    def test_fewer_than_ten_rows(self):
        prev = preview_gwas(self.write("T_gwas.txt", gwas_lines(4) + ["\n"]))
        self.assertTrue(prev.ok, prev.error)
        self.assertEqual(len(prev.rows), 4)
        self.assertTrue(prev.reached_eof)

    def test_header_only_and_empty_file(self):
        header_only = preview_gwas(self.write("H_gwas.txt", gwas_lines(0)))
        self.assertTrue(header_only.ok)
        self.assertEqual((header_only.columns, header_only.rows), (HEADER, []))
        empty = preview_gwas(self.write("E_gwas.txt", []))
        self.assertFalse(empty.ok)
        self.assertIn("No header", empty.error)

    def test_ragged_rows_are_padded_and_counted(self):
        lines = gwas_lines(2) + ["rs99\t1\t5\n"]
        prev = preview_gwas(self.write("T_gwas.tsv", lines))
        self.assertEqual(prev.ragged_rows, 1)
        self.assertEqual(prev.rows[-1], ["rs99", "1", "5", "", "", "", ""])

    def test_missing_file(self):
        prev = preview_gwas(self.dir / "absent_gwas.txt.gz")
        self.assertFalse(prev.ok)
        self.assertIn("not found", prev.error)
        self.assertEqual(prev.rows, [])

    def test_binary_file(self):
        path = self.dir / "B_gwas.txt"
        path.write_bytes(bytes(range(256)) * 40)
        prev = preview_gwas(path)
        self.assertFalse(prev.ok)
        self.assertIn("binary", prev.error)

    def test_corrupt_gzip(self):
        path = self.dir / "C_gwas.txt.gz"
        path.write_bytes(b"\x1f\x8b\x08\x00" + b"\x00garbage-not-deflate" * 50)
        prev = preview_gwas(path)
        self.assertFalse(prev.ok)
        self.assertIn("corrupt", prev.error)

    def test_streaming_stops_after_ten_rows_plain(self):
        """Only metadata + header + 10 rows are read: binary junk after row 11 is never reached."""
        path = self.dir / "Big_gwas.tsv"
        with open(path, "wb") as f:
            f.write("".join(["##meta\n"] + gwas_lines(11)).encode("utf-8"))
            f.write(b"\x00\xff" * 500_000)
        prev = preview_gwas(path)
        self.assertTrue(prev.ok, prev.error)
        self.assertEqual(len(prev.rows), 10)
        self.assertEqual(prev.lines_read, 1 + 1 + 10)

    def test_streaming_stops_after_ten_rows_truncated_gzip(self):
        """A gzip cut mid-stream fails only when read to the end; the preview must not get there."""
        path = self.dir / "Trunc_gwas.txt.gz"
        full = gzip.compress("".join(gwas_lines(200_000)).encode("utf-8"))
        path.write_bytes(full[: len(full) // 2])
        with self.assertRaises(EOFError):            # sanity: a full read of this file fails
            with gzip.open(path, "rt") as f:
                for _ in f:
                    pass
        prev = preview_gwas(path)
        self.assertTrue(prev.ok, prev.error)
        self.assertEqual(prev.lines_read, 11)
        self.assertFalse(prev.reached_eof)

    def test_reads_are_bounded_by_line_count(self):
        """Count readline calls on the opened handle: header + 10, whatever the file length."""
        path = self.write("Long_gwas.tsv", gwas_lines(5_000))
        calls = []
        real_open = gwas_preview.open_text_auto

        class CountingFile:
            def __init__(self, inner):
                self.inner = inner

            def readline(self, *args):
                calls.append(1)
                return self.inner.readline(*args)

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                self.inner.close()

        gwas_preview.open_text_auto = lambda p: CountingFile(real_open(p))
        try:
            prev = preview_gwas(path)
        finally:
            gwas_preview.open_text_auto = real_open
        self.assertTrue(prev.ok, prev.error)
        self.assertEqual(len(calls), 11)

    def test_compression_type(self):
        plain = self.write("p.txt", ["a\n"])
        gz = self.dir / "g.gz"
        gz.write_bytes(gzip.compress(b"a\n"))
        self.assertEqual(compression_type(plain), "uncompressed")
        self.assertEqual(compression_type(gz), "gzip")


def pd_is_numeric(series) -> bool:
    import pandas as pd

    return pd.api.types.is_numeric_dtype(series)


if __name__ == "__main__":
    unittest.main()
