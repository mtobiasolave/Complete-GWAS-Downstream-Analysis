"""hg19 Chromosome Pleiotropy Track (ideogram / lollipop plot) for the Step 2 DNA and RNA views.

One lollipop per SNP: x = hg19 position (cumulative genome-wide, or Mb on one chromosome),
y = number of selected traits the SNP is BH-significant in.

Coordinates come ONLY from local files (no network code in this module):
  - results/rna/rna_sig_genes.tsv (CHR / POS written by the RNA gene annotation step),
  - the RNA annotation caches (UCSC dbSNP rsID positions, UCSC / Ensembl gene caches),
  - the LDSC LD-score reference (CHR / SNP / BP, HapMap3 SNPs, hg19),
  - optionally, for DNA SNPs without a SNP position, the hg19 position of their ASM CpG (approximate).
SNPs without a usable position are counted and reported, never looked up online.
"""

import glob
import gzip
import json
import math
import os
from dataclasses import dataclass, field

import pandas as pd
import plotly.graph_objects as go

# GRCh37 / hg19 primary assembly chromosome lengths (UCSC hg19 chromInfo)
HG19_LENGTHS = {
    "chr1": 249250621, "chr2": 243199373, "chr3": 198022430, "chr4": 191154276,
    "chr5": 180915260, "chr6": 171115067, "chr7": 159138663, "chr8": 146364022,
    "chr9": 141213431, "chr10": 135534747, "chr11": 135006516, "chr12": 133851895,
    "chr13": 115169878, "chr14": 107349540, "chr15": 102531392, "chr16": 90354753,
    "chr17": 81195210, "chr18": 78077248, "chr19": 59128983, "chr20": 63025520,
    "chr21": 48129895, "chr22": 51304566, "chrX": 155270560, "chrY": 59373566,
}
CHROM_ORDER = list(HG19_LENGTHS)
AUTOSOMES = CHROM_ORDER[:22]
SEX_CHROMOSOMES = ("chrX", "chrY")
ALL_CHROMOSOMES = "All chromosomes"
GENOME_GAP_BP = 12_000_000          # visual padding between chromosomes (whole-genome view)
STEM_LIMIT = 1500                   # more stems than this -> heads only
LABEL_MIN_SEP = 0.025               # peak labels at least 2.5% of the x-axis span apart
COLOR_MODES = ("chromosome", "category", "multiomics")

# Position sources (labels shown in hovers / tables)
SRC_RNA_TABLE = "RNA annotation table"
SRC_DBSNP_CACHE = "UCSC dbSNP cache"
SRC_GENE_CACHE = "RNA annotation cache"
SRC_LDSC = "LDSC HapMap3 reference"
SRC_CPG = "ASM CpG (approximate)"
UCSC_POSITIONS_CACHE = "ucsc_hg19_rsid_positions.json"   # = rna_genes_ucsc.POSITIONS_CACHE_NAME

TAG_SNP, LD_PROXY = "Tag SNP", "LD proxy"
MULTI_YES, MULTI_NO = "Multi-Omics (DNA + RNA)", "One track only"

# Theme-safe colors (readable on light and dark backgrounds)
ALT_COLORS = ("#3b6fb6", "#6f8b98")                     # blue / slate, alternating chromosomes
CATEGORY_COLORS = {TAG_SNP: "#0072B2", LD_PROXY: "#E69F00"}   # Okabe-Ito blue / orange
MULTI_COLORS = {MULTI_YES: "#D55E00", MULTI_NO: "#8a96a3"}    # Okabe-Ito vermillion / muted gray
OTHER_COLOR = "#8a96a3"
STEM_COLOR = "rgba(128, 128, 128, 0.45)"
BAND_FILL = "rgba(128, 128, 128, 0.07)"
STRIP_FILLS = ("rgba(128, 128, 128, 0.45)", "rgba(128, 128, 128, 0.25)")

LOCI_COLUMNS = ["rsid", "chrom", "pos", "trait_count", "traits", "gene", "category", "multi_omics",
                "pos_source", "approximate"]


# ---------------------------------------------------------------------------
# Coordinates
# ---------------------------------------------------------------------------

def normalize_chrom(value):
    """'1' / 'chr1' / 'X' / 'chrX' / 23 ... -> 'chr1' .. 'chr22', 'chrX', 'chrY'; anything else -> None."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    text = str(value).strip()
    if text.lower().startswith("chr"):
        text = text[3:]
    if text.endswith(".0") and text[:-2].isdigit():      # 6.0 from a float column
        text = text[:-2]
    text = text.upper()
    if text.isdigit():
        number = int(text)
        if 1 <= number <= 22:
            return f"chr{number}"
        return {23: "chrX", 24: "chrY"}.get(number)
    return f"chr{text}" if text in ("X", "Y") else None


def parse_position(value, chrom):
    """Base-pair position as int if it lies on `chrom` (1-based, <= hg19 length), else None."""
    if chrom not in HG19_LENGTHS or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number != int(number):
        return None
    pos = int(number)
    return pos if 1 <= pos <= HG19_LENGTHS[chrom] else None


def displayed_chromosomes(present):
    """chr1..chr22 always; chrX / chrY only when some locus maps there."""
    present = set(present)
    return AUTOSOMES + [c for c in SEX_CHROMOSOMES if c in present]


def chrom_offsets(chromosomes, gap=GENOME_GAP_BP):
    """Cumulative genome-wide start (bp) of each chromosome, in hg19 order, `gap` bp apart."""
    offsets, start = {}, 0
    for chrom in sorted(chromosomes, key=CHROM_ORDER.index):
        offsets[chrom] = start
        start += HG19_LENGTHS[chrom] + gap
    return offsets


# ---------------------------------------------------------------------------
# Local position sources ({rsid: (chrom, pos)}); missing / unreadable files -> {}
# ---------------------------------------------------------------------------

def _clean(chrom, pos):
    chrom = normalize_chrom(chrom)
    pos = parse_position(pos, chrom)
    return (chrom, pos) if pos is not None else None


def read_table_positions(path, snp_col="SNP", chr_col="CHR", pos_col="POS"):
    """Positions from a TSV with SNP / CHR / POS columns (e.g. rna_sig_genes.tsv)."""
    try:
        df = pd.read_csv(path, sep="\t", usecols=[snp_col, chr_col, pos_col], dtype=str)
    except (OSError, ValueError):
        return {}
    out = {}
    for snp, chrom, pos in zip(df[snp_col], df[chr_col], df[pos_col]):
        hit = _clean(chrom, pos)
        if isinstance(snp, str) and hit and snp not in out:
            out[snp] = hit
    return out


def read_cache_positions(path):
    """Positions from an RNA annotation JSON cache: gene caches ({'chr', 'pos'}) or the UCSC rsID
    position cache ({'loci': [[chrom, start, end], ...]}; only SNPs with one primary locus)."""
    try:
        with open(path, encoding="utf-8") as handle:
            cache = json.load(handle)
    except (OSError, ValueError):
        return {}
    out = {}
    if not isinstance(cache, dict):
        return out
    for snp, entry in cache.items():
        if not isinstance(entry, dict):
            continue
        hit = None
        if "loci" in entry:
            loci = [_clean(l[0], l[-1]) for l in entry.get("loci") or [] if isinstance(l, list) and len(l) >= 2]
            loci = {l for l in loci if l}
            hit = next(iter(loci)) if len(loci) == 1 else None
        elif "chr" in entry:
            hit = _clean(entry.get("chr"), entry.get("pos"))
        if hit:
            out[snp] = hit
    return out


def read_ldscore_positions(directory, snps=None):
    """Positions from LDSC LD-score files (`<chr>.l2.ldscore.gz`: CHR SNP BP ...), optionally only `snps`."""
    wanted = set(snps) if snps is not None else None
    out = {}
    for path in sorted(glob.glob(os.path.join(str(directory), "*.l2.ldscore.gz"))):
        try:
            df = pd.read_csv(path, sep="\t", usecols=["CHR", "SNP", "BP"], dtype=str)
        except (OSError, ValueError, EOFError, gzip.BadGzipFile):
            continue
        if wanted is not None:
            df = df[df["SNP"].isin(wanted)]
        for snp, chrom, pos in zip(df["SNP"], df["CHR"], df["BP"]):
            hit = _clean(chrom, pos)
            if hit and snp not in out:
                out[snp] = hit
    return out


def merge_position_sources(sources, snps=None):
    """{rsid: (chrom, pos, source label)} from [(label, {rsid: (chrom, pos)}), ...]; earlier sources win."""
    wanted = set(snps) if snps is not None else None
    merged = {}
    for label, positions in sources:
        for snp, (chrom, pos) in positions.items():
            if snp not in merged and (wanted is None or snp in wanted):
                merged[snp] = (chrom, pos, label)
    return merged


def read_cpg_positions(path):
    """{CpG ID: (chrom, pos)} from cpg_coordinates_hg19.tsv (CPG_ID / CHR / CPG_POS)."""
    return read_table_positions(path, "CPG_ID", "CHR", "CPG_POS")


def cpg_position(cpg_ids, cpg_coords):
    """Approximate SNP position = lower-median position of its linked CpGs; None if they are on
    several chromosomes or none has coordinates."""
    ids = [i.strip() for i in str(cpg_ids or "").split(",") if i.strip()]
    hits = [cpg_coords[i] for i in ids if i in cpg_coords]
    if not hits or len({c for c, _ in hits}) != 1:
        return None
    positions = sorted(p for _, p in hits)
    return hits[0][0], positions[(len(positions) - 1) // 2]


def read_tag_snps(path):
    """rsIDs that are an ASM tag SNP for at least one CpG (DNA_ASM_mapping_table.tsv TAG_SNP)."""
    try:
        return set(pd.read_csv(path, sep="\t", usecols=["TAG_SNP"], dtype=str)["TAG_SNP"].dropna())
    except (OSError, ValueError):
        return set()


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------

@dataclass
class ChrTrack:
    loci: pd.DataFrame                 # LOCI_COLUMNS + x (genome-wide Mb or chromosome Mb)
    view: str                          # ALL_CHROMOSOMES or one chromosome
    chromosomes: list                  # chromosomes drawn (whole-genome view) or [chrom]
    offsets: dict = field(default_factory=dict)   # genome-wide start (bp) per chromosome
    n_input: int = 0                   # unique SNPs received
    n_unmapped: int = 0                # passing the filters but without a local hg19 position
    n_below_min: int = 0               # mapped, but fewer than min_traits traits
    n_category_filtered: int = 0
    n_other_chrom: int = 0             # mapped, passing, on another chromosome (single-chromosome view)
    n_approximate: int = 0             # plotted at an approximate (CpG) position

    @property
    def n_loci(self):
        return len(self.loci)

    @property
    def chromosomes_spanned(self):
        return sorted(set(self.loci["chrom"]), key=CHROM_ORDER.index)


def _trait_list(value):
    if isinstance(value, (list, tuple, set)):
        return sorted({str(t) for t in value if str(t)})
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return []
    return sorted({t.strip() for t in str(value).split(",") if t.strip()})


def _gene_text(values):
    genes = []
    for value in values:
        for gene in str(value or "").split(","):
            gene = gene.strip()
            if gene and gene.upper() not in ("NA", "NAN", "NONE", "INTERGENIC") and gene not in genes:
                genes.append(gene)
    return ", ".join(genes)


def dedup_records(records):
    """One row per rsID: max trait count, union of traits / genes, first valid position,
    Tag SNP if any row says so, Multi-Omics if any row says so."""
    df = records.copy()
    for col, default in (("gene", ""), ("category", None), ("multi_omics", False),
                         ("pos_source", ""), ("approximate", False)):
        if col not in df.columns:
            df[col] = default
    df["chrom"] = df["chrom"].map(normalize_chrom)
    df["pos"] = [parse_position(p, c) for p, c in zip(df["pos"], df["chrom"])]
    df.loc[df["pos"].isna(), "chrom"] = None
    df["traits"] = df["traits"].map(_trait_list)
    df["trait_count"] = pd.to_numeric(df["trait_count"], errors="coerce").fillna(0).astype(int)
    df["multi_omics"] = df["multi_omics"].fillna(False).astype(bool)
    df["approximate"] = df["approximate"].fillna(False).astype(bool)
    df["category"] = [c if isinstance(c, str) and c else None for c in df["category"]]
    df["pos_source"] = [s if isinstance(s, str) else "" for s in df["pos_source"]]
    df.loc[df["pos"].isna(), ["pos_source", "approximate"]] = ["", False]

    # Plain Python grouping: one pass, only rsIDs that occur more than once are merged
    groups = {}
    for row in df[LOCI_COLUMNS].to_dict("records"):
        groups.setdefault(row["rsid"], []).append(row)
    rows = []
    for rsid, grp in groups.items():
        if len(grp) == 1:
            row = dict(grp[0], gene=_gene_text([grp[0]["gene"]]))
        else:
            mapped = [r for r in grp if r["pos"] is not None and r["pos"] == r["pos"]]
            first = mapped[0] if mapped else None
            categories = [r["category"] for r in grp if r["category"]]
            row = {
                "rsid": rsid,
                "chrom": first["chrom"] if first else None,
                "pos": first["pos"] if first else None,
                "trait_count": max(r["trait_count"] for r in grp),
                "traits": sorted({t for r in grp for t in r["traits"]}),
                "gene": _gene_text(r["gene"] for r in grp),
                "category": TAG_SNP if TAG_SNP in categories else (categories[0] if categories else None),
                "multi_omics": any(r["multi_omics"] for r in grp),
                "pos_source": first["pos_source"] if first else "",
                "approximate": first["approximate"] if first else False,
            }
        if row["pos"] is not None and row["pos"] == row["pos"]:
            row["pos"] = int(row["pos"])
        else:
            row["chrom"], row["pos"] = None, None
        rows.append(row)
    return pd.DataFrame(rows, columns=LOCI_COLUMNS)


def prepare_chr_track_data(records, min_traits=2, chrom_filter=ALL_CHROMOSOMES, category_filter=None,
                           gap=GENOME_GAP_BP):
    """Filter and place per-SNP pleiotropy records on the hg19 axis.

    records: DataFrame with rsid, chrom, pos, trait_count, traits (list or 'A, B'), and optional
    gene, category ('Tag SNP' / 'LD proxy'), multi_omics (bool), pos_source, approximate (bool).
    category_filter: None (all) or one category value to keep.
    """
    if chrom_filter != ALL_CHROMOSOMES and normalize_chrom(chrom_filter) is None:
        raise ValueError(f"chrom_filter must be {ALL_CHROMOSOMES!r} or a chromosome, got {chrom_filter!r}")
    if records is None or len(records) == 0:
        df = pd.DataFrame(columns=LOCI_COLUMNS)
    else:
        df = dedup_records(records)
    n_input = len(df)

    n_category = 0
    if category_filter is not None:
        keep = df["category"].eq(category_filter)
        n_category = int((~keep).sum())
        df = df[keep]
    passing = df[df["trait_count"] >= max(int(min_traits), 1)]
    n_below_min = int((df["pos"].notna() & (df["trait_count"] < max(int(min_traits), 1))).sum())
    n_unmapped = int(passing["pos"].isna().sum())
    loci = passing[passing["pos"].notna()].copy()
    loci["pos"] = loci["pos"].astype(int)

    if chrom_filter == ALL_CHROMOSOMES:
        chromosomes = displayed_chromosomes(loci["chrom"])
        offsets = chrom_offsets(chromosomes, gap)
        n_other = 0
        loci["x"] = [(offsets[c] + p) / 1e6 for c, p in zip(loci["chrom"], loci["pos"])]
    else:
        chrom = normalize_chrom(chrom_filter)
        chromosomes, offsets = [chrom], {chrom: 0}
        on_chrom = loci["chrom"].eq(chrom)
        n_other = int((~on_chrom).sum())
        loci = loci[on_chrom].copy()
        loci["x"] = loci["pos"] / 1e6
        chrom_filter = chrom
    order = loci["chrom"].map(CHROM_ORDER.index)
    loci = (loci.assign(_o=order).sort_values(["_o", "pos", "rsid"]).drop(columns="_o")
            .reset_index(drop=True))
    return ChrTrack(
        loci=loci, view=chrom_filter, chromosomes=chromosomes, offsets=offsets, n_input=n_input,
        n_unmapped=n_unmapped, n_below_min=n_below_min, n_category_filtered=n_category,
        n_other_chrom=n_other, n_approximate=int(loci["approximate"].astype(bool).sum()),
    )


def present_chromosomes(records):
    """Chromosomes (hg19 order) that at least one record maps to, for the view selector."""
    if records is None or len(records) == 0:
        return []
    found = set()
    for chrom, pos in zip(records["chrom"], records["pos"]):
        chrom = normalize_chrom(chrom)
        if parse_position(pos, chrom) is not None:
            found.add(chrom)
    return sorted(found, key=CHROM_ORDER.index)


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

def _short_list(items, limit, per_line=4):
    shown = list(items[:limit])
    lines = [", ".join(shown[i:i + per_line]) for i in range(0, len(shown), per_line)]
    text = ",<br>".join(lines)
    if len(items) > limit:
        text += f" … +{len(items) - limit} more"
    return text


def _color_key(row, color_by, chrom_index):
    if color_by == "category":
        return row["category"] if row["category"] in CATEGORY_COLORS else "Other"
    if color_by == "multiomics":
        return MULTI_YES if row["multi_omics"] else MULTI_NO
    return "even" if chrom_index[row["chrom"]] % 2 == 0 else "odd"


def _genes(group):
    text = _gene_text(r["gene"] for r in group)
    return text.split(", ") if text else []


def _color(key):
    if key in ("even", "odd"):
        return ALT_COLORS[0] if key == "even" else ALT_COLORS[1]
    return {**CATEGORY_COLORS, **MULTI_COLORS}.get(key, OTHER_COLOR)


def _hover(group):
    """Hover text of one head; `group` = list of locus dicts sharing position and trait count."""
    first = group[0]
    where = f"{first['chrom']}:{int(first['pos']):,} (hg19"
    where += f" · {first['pos_source']})" if first["pos_source"] else ")"
    traits = sorted({t for r in group for t in r["traits"]})
    genes = _genes(group)
    if len(group) == 1:
        lines = [f"<b>{first['rsid']}</b>"]
    else:
        lines = [f"<b>{len(group)} SNPs at this position</b>", _short_list([r["rsid"] for r in group], 6)]
    lines += [where, f"Traits: {int(first['trait_count'])}"]
    if traits:
        lines.append(("Traits (any of these SNPs): " if len(group) > 1 else "") + _short_list(traits, 12))
    lines.append(f"Gene(s): {_short_list(genes, 6) if genes else '—'}")
    categories = sorted({r["category"] for r in group if isinstance(r["category"], str) and r["category"]})
    if categories:
        lines.append("Category: " + " / ".join(categories))
    if any(r["multi_omics"] for r in group):
        lines.append("Multi-Omics: BH-significant in both DNA and RNA tracks")
    if first["approximate"]:
        lines.append("<i>Approximate: no local SNP position, plotted at its ASM CpG</i>")
    return "<br>".join(lines)


def _label(group):
    text = str(group[0]["rsid"]) + (f" +{len(group) - 1}" if len(group) > 1 else "")
    genes = _genes(group)
    return f"{text} ({genes[0]})" if genes else text


def _empty_figure(message):
    fig = go.Figure()
    fig.add_annotation(text=message, x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False,
                       font=dict(size=14), name="empty")
    fig.update_layout(height=220, xaxis=dict(visible=False), yaxis=dict(visible=False),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(l=10, r=10, t=10, b=10))
    return fig


def build_chr_pleiotropy_figure(track, color_by="chromosome", top_k=8, stem_limit=STEM_LIMIT, height=460,
                                empty_message="No SNPs with a local hg19 position pass the current filters"):
    """Lollipop / ideogram figure of a ChrTrack. Heads at the same position and trait count are merged
    into one marker (hover lists the SNPs); stems are drawn once per position (tallest)."""
    if color_by not in COLOR_MODES:
        raise ValueError(f"color_by must be one of {COLOR_MODES}, got {color_by!r}")
    loci = track.loci
    if loci.empty:
        return _empty_figure(empty_message)

    genome = track.view == ALL_CHROMOSOMES
    chrom_index = {c: i for i, c in enumerate(track.chromosomes)}
    records = loci.to_dict("records")
    for row in records:
        row["color_key"] = _color_key(row, color_by, chrom_index)
    max_y = int(loci["trait_count"].max())
    fig = go.Figure()

    # Background: alternating chromosome bands + ideogram strip below y = 0 (set in one call:
    # add_shape / add_annotation copy the whole list on every call)
    strip_y0, strip_y1 = -0.62, -0.22
    shapes, annotations = [], []

    def strip(x0, x1, fill):
        shapes.append(dict(type="rect", x0=x0, x1=x1, y0=strip_y0, y1=strip_y1, line_width=0,
                           fillcolor=fill, layer="below"))

    if genome:
        for i, chrom in enumerate(track.chromosomes):
            x0 = track.offsets[chrom] / 1e6
            x1 = (track.offsets[chrom] + HG19_LENGTHS[chrom]) / 1e6
            if i % 2 == 1:
                shapes.append(dict(type="rect", x0=x0, x1=x1, y0=0, y1=1, yref="paper", line_width=0,
                                   fillcolor=BAND_FILL, layer="below"))
            strip(x0, x1, STRIP_FILLS[i % 2])
    else:
        strip(0, HG19_LENGTHS[track.chromosomes[0]] / 1e6, STRIP_FILLS[0])

    # Stems: one None-separated line trace, tallest stem per x
    stems = loci.groupby("x", sort=True)["trait_count"].max()
    stems_drawn = len(stems) <= stem_limit
    if stems_drawn:
        xs, ys = [], []
        for x, y in stems.items():
            xs += [x, x, None]
            ys += [0, y, None]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=STEM_COLOR, width=1),
                                 hoverinfo="skip", showlegend=False, meta="stems"))
    else:
        annotations.append(dict(text=f"Stems hidden ({len(stems):,} positions > {stem_limit:,}); heads only",
                                x=1, y=1.02, xref="paper", yref="paper", xanchor="right", yanchor="bottom",
                                showarrow=False, font=dict(size=11), opacity=0.7, name="stem_note"))

    # Heads: merge loci sharing position, trait count and color group
    grouped = {}
    for row in records:
        grouped.setdefault((row["chrom"], row["pos"], row["trait_count"], row["color_key"]), []).append(row)
    heads = pd.DataFrame([
        {"x": grp[0]["x"], "y": key[2], "color_key": key[3], "hover": _hover(grp), "label": _label(grp),
         "approx": bool(grp[0]["approximate"]), "order": (-key[2], CHROM_ORDER.index(key[0]), key[1])}
        for key, grp in grouped.items()
    ])
    legend = color_by != "chromosome"
    if color_by == "category":
        key_order = list(CATEGORY_COLORS) + ["Other"]
    elif color_by == "multiomics":
        key_order = [MULTI_YES, MULTI_NO]
    else:
        key_order = ["even", "odd"]
    for key in key_order:
        color, shown = _color(key), False
        # exact positions: filled markers; approximate (CpG) positions: open markers, own trace
        for approx in (False, True):
            part = heads[(heads["color_key"] == key) & (heads["approx"] == approx)]
            if part.empty:
                continue
            marker = (dict(color=color, size=9, symbol="circle-open", line=dict(width=2, color=color))
                      if approx else
                      dict(color=color, size=9, opacity=0.9, line=dict(width=0.6, color="rgba(255,255,255,0.6)")))
            fig.add_trace(go.Scatter(
                x=part["x"].tolist(), y=part["y"].tolist(), mode="markers", name=key, legendgroup=key,
                showlegend=legend and not shown, meta="loci", marker=marker,
                hovertext=part["hover"].tolist(), hovertemplate="%{hovertext}<extra></extra>",
            ))
            shown = True

    # Peak labels for the top-K most pleiotropic heads, one per region: a head closer than
    # LABEL_MIN_SEP (fraction of the x-axis span) to an already labeled one is skipped
    if genome:
        last = track.chromosomes[-1]
        span = (track.offsets[last] + HG19_LENGTHS[last]) / 1e6
    else:
        span = HG19_LENGTHS[track.chromosomes[0]] / 1e6
    chosen = []
    for peak in heads.sort_values("order").itertuples(index=False):
        if len(chosen) >= max(int(top_k), 0):
            break
        if all(abs(peak.x - other.x) >= LABEL_MIN_SEP * span for other in chosen):
            chosen.append(peak)
    peaks = sorted(chosen, key=lambda pk: pk.x)
    for i, peak in enumerate(peaks):
        annotations.append(dict(x=peak.x, y=peak.y, text=peak.label, showarrow=True, arrowhead=0,
                                arrowwidth=1, arrowcolor=STEM_COLOR, ax=0, ay=-22 - 16 * (i % 3),
                                font=dict(size=11), name="peak"))
    fig.update_layout(shapes=shapes, annotations=annotations)

    # Axes
    label_room = 1.0 if len(peaks) else 0.4
    yaxis = dict(title="Traits (selected)", range=[strip_y0 - 0.25, max_y + 0.6 + label_room], tick0=0,
                 zeroline=False, gridcolor="rgba(128,128,128,0.18)")
    if max_y <= 15:
        yaxis.update(tickmode="linear", dtick=1)
    if genome:
        mids = [(track.offsets[c] + HG19_LENGTHS[c] / 2) / 1e6 for c in track.chromosomes]
        end = (track.offsets[track.chromosomes[-1]] + HG19_LENGTHS[track.chromosomes[-1]]) / 1e6
        xaxis = dict(title="Chromosome (hg19)", tickmode="array", tickvals=mids,
                     ticktext=[c[3:] for c in track.chromosomes], showgrid=False, zeroline=False,
                     range=[-GENOME_GAP_BP / 2e6, end + GENOME_GAP_BP / 2e6])
    else:
        chrom = track.chromosomes[0]
        xaxis = dict(title=f"{chrom} position (Mb, hg19)", range=[0, HG19_LENGTHS[chrom] / 1e6],
                     showgrid=False, zeroline=False)
    fig.update_layout(
        height=height, xaxis=xaxis, yaxis=yaxis, hovermode="closest",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=36, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        meta={"stems_drawn": stems_drawn, "n_heads": len(heads)},
    )
    return fig
