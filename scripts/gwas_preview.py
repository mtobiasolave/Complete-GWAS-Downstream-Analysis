"""Bounded preview of a raw GWAS file (header + first rows) for the Pipeline tab of app.py.

Only the lines needed for the preview are read: leading '##' metadata lines, the header and at most
`n_rows` data rows. The file is never loaded whole or line-counted, so a multi-GB GWAS previews
instantly. Plain, gzip and BGZF files are opened with common_utils.open_text_auto (compression
detected from the magic bytes, as everywhere else in the pipeline).
"""

import gzip
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Union

import pandas as pd

from common_utils import GZIP_MAGIC, open_text_auto

PREVIEW_ROWS = 10
MAX_LINE_CHARS = 1_000_000      # a GWAS row is far shorter; longer means binary / not a table
MAX_METADATA_LINES = 10_000     # leading '##' lines skipped before giving up on finding a header
DELIMITERS = {"\t": "tab", ",": "comma", None: "whitespace"}


@dataclass
class GwasPreview:
    path: str
    file_name: str
    compression: str = "unknown"            # "gzip", "BGZF (bgzip)", "uncompressed"
    size_bytes: Optional[int] = None
    columns: List[str] = field(default_factory=list)
    rows: List[List[str]] = field(default_factory=list)
    delimiter: str = ""                     # "tab", "comma" or "whitespace"
    metadata_lines: int = 0                 # leading '##' lines skipped
    lines_read: int = 0                     # every line read from the file, metadata included
    ragged_rows: int = 0                    # data rows whose field count differs from the header
    reached_eof: bool = False               # True when the file has no more than len(rows) data rows
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.error is None

    def frame(self) -> pd.DataFrame:
        """Preview rows as a DataFrame; columns whose every non-empty value is numeric become numbers."""
        columns, seen = [], {}
        for name in self.columns:                    # unique labels: duplicated / empty header names
            name = name or "(unnamed)"
            seen[name] = seen.get(name, -1) + 1
            columns.append(f"{name}.{seen[name]}" if seen[name] else name)
        df = pd.DataFrame(self.rows, columns=columns, dtype=object)
        for col in df.columns:
            values = df[col].replace("", None)
            numeric = pd.to_numeric(values, errors="coerce")
            if numeric.notna().sum() == values.notna().sum():
                df[col] = numeric
        return df


def compression_type(path: Union[str, Path]) -> str:
    """'BGZF (bgzip)', 'gzip' or 'uncompressed', from the first gzip member's header bytes."""
    with open(path, "rb") as f:
        head = f.read(16)
    if head[:2] != GZIP_MAGIC:
        return "uncompressed"
    # BGZF = gzip member with FEXTRA (FLG bit 2) and a 'BC' extra subfield (SAM/BAM spec, section 4.1)
    if len(head) >= 14 and head[3] & 4 and head[12:14] == b"BC":
        return "BGZF (bgzip)"
    return "gzip"


def _split(line: str, sep: Optional[str]) -> List[str]:
    return [v.strip() for v in line.split(sep)] if sep else line.split()


def _readline(f, preview: GwasPreview) -> Optional[str]:
    """Next line without its newline, or None at EOF; raises ValueError for non-text content."""
    line = f.readline(MAX_LINE_CHARS + 1)
    if line == "":
        return None
    preview.lines_read += 1
    if len(line) > MAX_LINE_CHARS:
        raise ValueError(f"line {preview.lines_read} is longer than {MAX_LINE_CHARS:,} characters")
    if "\x00" in line or line.count("�") > max(3, len(line) // 20):
        raise ValueError("binary content")
    return line.rstrip("\r\n")


def preview_gwas(path: Union[str, Path], n_rows: int = PREVIEW_ROWS) -> GwasPreview:
    """Header and first `n_rows` data rows of a GWAS file; problems are reported in `.error`, never raised.

    Leading '##' lines are skipped as metadata, a single leading '#' is stripped from the header line,
    blank lines are ignored, and the delimiter is inferred from the header (tab > comma > whitespace).
    """
    path = Path(path)
    preview = GwasPreview(path=path.as_posix(), file_name=path.name)
    try:
        preview.size_bytes = path.stat().st_size
    except OSError:
        preview.error = "File not found."
        return preview
    if not path.is_file():
        preview.error = "Not a regular file."
        return preview

    try:
        preview.compression = compression_type(path)
        with open_text_auto(path) as f:
            header = None
            while header is None:
                line = _readline(f, preview)
                if line is None:
                    preview.reached_eof = True
                    preview.error = "No header line found (empty file or metadata only)."
                    return preview
                if line.startswith("##"):
                    preview.metadata_lines += 1
                    if preview.metadata_lines > MAX_METADATA_LINES:
                        preview.error = f"More than {MAX_METADATA_LINES:,} '##' metadata lines; no header found."
                        return preview
                elif line.strip():
                    header = line[1:] if line.startswith("#") else line

            sep = "\t" if "\t" in header else "," if "," in header else None
            preview.delimiter = DELIMITERS[sep]
            preview.columns = _split(header, sep)
            n_cols = len(preview.columns)

            while len(preview.rows) < n_rows:
                line = _readline(f, preview)
                if line is None:
                    preview.reached_eof = True
                    break
                if not line.strip():
                    continue
                values = _split(line, sep)
                if len(values) != n_cols:
                    preview.ragged_rows += 1
                    values = (values + [""] * n_cols)[:n_cols]
                preview.rows.append(values)
    except (OSError, EOFError, zlib.error, gzip.BadGzipFile, UnicodeError) as exc:
        preview.error = f"Could not read the file ({type(exc).__name__}: {exc}); it may be corrupt or truncated."
    except ValueError as exc:
        preview.error = f"Not a readable text table ({exc})."
    return preview
