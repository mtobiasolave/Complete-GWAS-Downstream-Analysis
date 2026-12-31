"""Candidate Explorer (Step 2): weight-free, criteria-driven SNP and gene selection.

Builds one row per rsID from the already-loaded DNA ASM and RNA m6A pleiotropy tables, filters it with
explicit inclusion rules (no scores or weights), reports a filter funnel, derives the candidate genes and
draws a Plotly Sankey diagram (Traits -> SNPs -> Genes, or Traits -> Evidence layer -> Genes).

Local data only; no network code. Inputs (columns of results/dna/pleiotropy_dna.tsv and
results/rna/pleiotropy_rna.tsv):
  DNA: SNP, TRAITS_PRESENT (or TRAIT_LIST), CONCORDANT, CONCORDANT_GENES, CPG_GENES_5KB, GTEX_BRAIN_GENES
  RNA: SNP, TRAITS_PRESENT (or TRAIT_LIST), GENES
Tag SNPs: rsIDs listed as TAG_SNP in the DNA ASM mapping table (passed in as a set).
"""

import re
from dataclasses import dataclass

import pandas as pd
import plotly.graph_objects as go

LAYER_BOTH, LAYER_DNA, LAYER_RNA = "DNA + RNA", "DNA only", "RNA only"
LAYER_ORDER = {LAYER_BOTH: 0, LAYER_DNA: 1, LAYER_RNA: 2}
LAYER_MODES = {"any": None, "both": LAYER_BOTH, "dna_only": LAYER_DNA, "rna_only": LAYER_RNA}

EV_CONCORDANT = "DNA TSS + eQTL Concordant"
EV_EQTL = "DNA Brain eQTL"
EV_TSS = "DNA TSS ≤ 5 kb"
EV_DNA_UNMAPPED = "DNA Methylation (unmapped)"
EV_RNA = "RNA m6A"
EVIDENCE_ORDER = [EV_CONCORDANT, EV_EQTL, EV_TSS, EV_DNA_UNMAPPED, EV_RNA]

SNP_MULTI, SNP_TAG, SNP_PROXY, SNP_RNA = "Multi-Omics", "DNA Tag", "DNA Proxy", "RNA m6A"

# Theme-safe palette: indigo/blue = DNA, teal = RNA, violet = Multi-Omics, slate = traits / genes
COLORS = {
    SNP_MULTI: "#8e5cc7", SNP_TAG: "#2f5fb3", SNP_PROXY: "#6f9fd8", SNP_RNA: "#1f9e89",
    EV_CONCORDANT: "#2a4a9a", EV_EQTL: "#4f86c6", EV_TSS: "#8fb3e0", EV_DNA_UNMAPPED: "#9aa3ad",
    EV_RNA: "#1f9e89", "trait": "#6b7a8c", "gene": "#8a96a3",
}
LINK_ALPHA = 0.35
DETAILED_MAX_GENES = 40

NULL_TOKENS = {"", "NA", "N/A", "NAN", "NONE", "NULL", "INTERGENIC", "-", "."}
GENE_SPLIT = re.compile(r"[,;|/]")

LOCUS_COLUMNS = [
    "rsid", "layers", "in_dna", "in_rna", "trait_count", "dna_trait_count", "rna_trait_count", "traits",
    "dna_traits", "rna_traits", "is_tag_snp", "has_tss_gene", "has_eqtl_gene", "tss_eqtl_concordant",
    "has_rna_gene", "tss_genes", "eqtl_genes", "concordant_genes", "dna_genes", "rna_genes", "genes",
    "evidence_categories",
]
GENE_COLUMNS = ["gene", "layers", "passing_snps_count", "trait_count", "has_tag_snp", "has_tss", "has_eqtl",
                "has_tss_eqtl_concordant", "has_rna_overlap", "supporting_snps", "traits"]


# ---------------------------------------------------------------------------
# Cleaning helpers
# ---------------------------------------------------------------------------

def split_genes(value):
    """'A, B;NA|intergenic' -> ['A', 'B'] (order kept, duplicates and null tokens dropped)."""
    if value is None or isinstance(value, float):
        return []
    if isinstance(value, (list, tuple, set)):
        tokens = [str(v) for v in value]
    else:
        tokens = GENE_SPLIT.split(str(value))
    out, seen = [], set()
    for token in tokens:
        token = token.strip()
        if token.upper() in NULL_TOKENS or token.casefold() in seen:
            continue
        seen.add(token.casefold())
        out.append(token)
    return out


def _prefer(a, b):
    """Of two spellings of one gene (case-insensitive), keep the one with lowercase letters
    (HGNC style, e.g. C2orf15 over C2ORF15), else the first."""
    return b if (not any(c.islower() for c in a) and any(c.islower() for c in b)) else a


def merge_genes(*lists):
    """Case-insensitive union of gene lists, sorted case-insensitively."""
    chosen = {}
    for genes in lists:
        for gene in genes:
            key = gene.casefold()
            chosen[key] = _prefer(chosen[key], gene) if key in chosen else gene
    return sorted(chosen.values(), key=str.casefold)


def _traits(row):
    value = row.get("TRAIT_LIST")
    if isinstance(value, (list, tuple, set)):
        items = value
    else:
        items = str(row.get("TRAITS_PRESENT", "") or "").split(",")
    return {str(t).strip() for t in items if str(t).strip() and str(t).strip().upper() not in NULL_TOKENS}


def _truthy(value):
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes")
    try:
        return bool(value) and value == value
    except (TypeError, ValueError):
        return False


def _table_traits(df):
    if df is None or len(df) == 0:
        return set()
    return {t for row in df.to_dict("records") for t in _traits(row)}


# ---------------------------------------------------------------------------
# 1. Unified locus table
# ---------------------------------------------------------------------------

def build_candidate_locus_table(dna_df=None, rna_df=None, selected_traits=None, tag_snps=None):
    """One row per rsID significant in at least one selected trait (DNA and/or RNA)."""
    tag_snps = set(tag_snps or ())
    selected = set(selected_traits) if selected_traits is not None else (_table_traits(dna_df) | _table_traits(rna_df))
    loci = {}

    def entry(rsid):
        return loci.setdefault(rsid, {"dna_traits": set(), "rna_traits": set(), "tss": [], "eqtl": [],
                                      "conc": [], "rna": [], "concordant_flag": False})

    if dna_df is not None and len(dna_df):
        for row in dna_df.to_dict("records"):
            traits = _traits(row) & selected
            rsid = str(row.get("SNP", "")).strip()
            if not traits or not rsid:
                continue
            e = entry(rsid)
            e["dna_traits"] |= traits
            e["tss"] = merge_genes(e["tss"], split_genes(row.get("CPG_GENES_5KB")))
            e["eqtl"] = merge_genes(e["eqtl"], split_genes(row.get("GTEX_BRAIN_GENES")))
            conc = split_genes(row.get("CONCORDANT_GENES"))
            e["conc"] = merge_genes(e["conc"], conc)
            e["concordant_flag"] |= _truthy(row.get("CONCORDANT")) if "CONCORDANT" in row else bool(conc)
    if rna_df is not None and len(rna_df):
        for row in rna_df.to_dict("records"):
            traits = _traits(row) & selected
            rsid = str(row.get("SNP", "")).strip()
            if not traits or not rsid:
                continue
            e = entry(rsid)
            e["rna_traits"] |= traits
            e["rna"] = merge_genes(e["rna"], split_genes(row.get("GENES")))

    rows = []
    for rsid, e in loci.items():
        in_dna, in_rna = bool(e["dna_traits"]), bool(e["rna_traits"])
        dna_genes = merge_genes(e["tss"], e["eqtl"], e["conc"])
        genes = merge_genes(dna_genes, e["rna"])
        row = {
            "rsid": rsid,
            "layers": LAYER_BOTH if in_dna and in_rna else (LAYER_DNA if in_dna else LAYER_RNA),
            "in_dna": in_dna, "in_rna": in_rna,
            "trait_count": len(e["dna_traits"] | e["rna_traits"]),
            "dna_trait_count": len(e["dna_traits"]), "rna_trait_count": len(e["rna_traits"]),
            "traits": sorted(e["dna_traits"] | e["rna_traits"]),
            "dna_traits": sorted(e["dna_traits"]), "rna_traits": sorted(e["rna_traits"]),
            "is_tag_snp": in_dna and rsid in tag_snps,
            "has_tss_gene": bool(e["tss"]), "has_eqtl_gene": bool(e["eqtl"]),
            "tss_eqtl_concordant": in_dna and (e["concordant_flag"] or bool(e["conc"])),
            "has_rna_gene": bool(e["rna"]),
            "tss_genes": e["tss"], "eqtl_genes": e["eqtl"], "concordant_genes": e["conc"],
            "dna_genes": dna_genes, "rna_genes": e["rna"], "genes": genes,
        }
        row["evidence_categories"] = sorted({ev for _, ev in gene_evidence(row)} |
                                            ({EV_DNA_UNMAPPED} if in_dna and not dna_genes else set()) |
                                            ({EV_RNA} if in_rna else set()), key=EVIDENCE_ORDER.index)
        rows.append(row)
    return sort_candidates(pd.DataFrame(rows, columns=LOCUS_COLUMNS))


def gene_evidence(row):
    """[(gene, evidence)] of one locus row: each DNA gene once with its strongest DNA evidence
    (concordant > brain eQTL > TSS <= 5 kb), each RNA gene with 'RNA m6A'."""
    conc = {g.casefold() for g in row["concordant_genes"]}
    eqtl = {g.casefold() for g in row["eqtl_genes"]}
    pairs = []
    for gene in row["dna_genes"]:
        key = gene.casefold()
        pairs.append((gene, EV_CONCORDANT if key in conc else EV_EQTL if key in eqtl else EV_TSS))
    pairs += [(gene, EV_RNA) for gene in row["rna_genes"]]
    return pairs


def sort_candidates(df):
    """trait_count desc, then DNA + RNA / DNA only / RNA only, then rsID."""
    if df.empty:
        return df.reset_index(drop=True)
    return (df.assign(_layer=df["layers"].map(LAYER_ORDER))
            .sort_values(["trait_count", "_layer", "rsid"], ascending=[False, True, True])
            .drop(columns="_layer").reset_index(drop=True))


# ---------------------------------------------------------------------------
# 2. Criteria filter + funnel
# ---------------------------------------------------------------------------

@dataclass
class Criteria:
    layer_mode: str = "any"
    min_traits: int = 1
    required_traits: tuple = ()
    require_tag_snp: bool = False
    require_tss_gene: bool = False
    require_eqtl_gene: bool = False
    require_tss_eqtl_concordant: bool = False
    require_rna_gene: bool = False
    gene_query: str = ""

    def __post_init__(self):
        if self.layer_mode not in LAYER_MODES:
            raise ValueError(f"layer_mode must be one of {list(LAYER_MODES)}, got {self.layer_mode!r}")
        if int(self.min_traits) < 1:
            raise ValueError("min_traits must be >= 1")
        self.min_traits = int(self.min_traits)
        self.required_traits = tuple(sorted(set(self.required_traits or ())))
        self.gene_query = (self.gene_query or "").strip()

    @property
    def gene_evidence_active(self):
        """True when a gene-level evidence criterion is on (TSS, eQTL, concordant, RNA gene)."""
        return (self.require_tss_gene or self.require_eqtl_gene or self.require_tss_eqtl_concordant
                or self.require_rna_gene)


def unique_gene_count(df):
    return len({g.casefold() for genes in df["genes"] for g in genes}) if len(df) else 0


def filter_candidates(locus_df, criteria=None, **kwargs):
    """Apply the active criteria in a fixed order.

    Returns (filtered_snps_df, funnel_steps, criteria_summary); funnel_steps = [(label, n_snps, n_genes)]
    starting with the full pool and adding one step per active criterion.
    """
    c = criteria if criteria is not None else Criteria(**kwargs)
    df = locus_df if locus_df is not None else pd.DataFrame(columns=LOCUS_COLUMNS)
    steps = [("All SNPs", len(df), unique_gene_count(df))]
    summary = []

    def step(label, mask, text=None):
        nonlocal df
        df = df[mask.astype(bool)] if len(df) else df
        steps.append((label, len(df), unique_gene_count(df)))
        summary.append(text or label)

    if c.layer_mode != "any":
        layer = LAYER_MODES[c.layer_mode]
        step(layer, df["layers"].eq(layer), f"Layers: {layer}")
    if c.min_traits > 1:
        step(f"≥ {c.min_traits} traits", df["trait_count"] >= c.min_traits, f"Traits >= {c.min_traits}")
    if c.required_traits:
        need = set(c.required_traits)
        step("Includes " + ", ".join(c.required_traits), df["traits"].map(lambda ts: need <= set(ts)),
             "Must include: " + ", ".join(c.required_traits))
    if c.require_tag_snp:
        step("Tag SNP", df["is_tag_snp"], "Direct Tag SNP")
    if c.require_tss_gene:
        step("TSS ≤ 5 kb gene", df["has_tss_gene"], "Has TSS <= 5 kb gene")
    if c.require_eqtl_gene:
        step("Brain eQTL gene", df["has_eqtl_gene"], "Has GTEx brain eQTL gene")
    if c.require_tss_eqtl_concordant:
        step("TSS + eQTL concordant", df["tss_eqtl_concordant"], "TSS + Brain eQTL concordant")
    if c.require_rna_gene:
        step("RNA gene", df["has_rna_gene"], "Has mapped RNA gene")
    if c.gene_query:
        q = c.gene_query.casefold()
        mask = [q in rsid.casefold() or any(q in g.casefold() for g in genes)
                for rsid, genes in zip(df["rsid"], df["genes"])]
        step(f"Search “{c.gene_query}”", pd.Series(mask, index=df.index, dtype=bool),
             f"Search: {c.gene_query}")
    return sort_candidates(df), steps, " | ".join(summary) if summary else "All SNPs (no criteria)"


def format_funnel(steps):
    """'1,420 SNPs → 98 DNA + RNA → 9 TSS + eQTL concordant (6 unique mapped genes)' (all genes of the
    SNPs at the last step, before any gene scope)."""
    if not steps:
        return ""
    parts = [f"{steps[0][1]:,} SNPs"] + [f"{n:,} {label}" for label, n, _ in steps[1:]]
    n_genes = steps[-1][2]
    return " → ".join(parts) + f" ({n_genes:,} unique mapped gene{'' if n_genes == 1 else 's'})"


# ---------------------------------------------------------------------------
# 3. Derived candidate genes
# ---------------------------------------------------------------------------

def _scoped_pairs(row, criteria):
    """(gene, evidence) pairs of a locus kept under the 'evidence' gene scope: every active gene-level
    requirement (TSS, eQTL, concordant, RNA gene) must hold for that SNP-gene pair."""
    tss = {g.casefold() for g in row["tss_genes"] + row["concordant_genes"]}
    eqtl = {g.casefold() for g in row["eqtl_genes"] + row["concordant_genes"]}
    conc = {g.casefold() for g in row["concordant_genes"]}
    rna = {g.casefold() for g in row["rna_genes"]}
    keep = []
    for gene in row["genes"]:
        key = gene.casefold()
        ok = ((not criteria.require_tss_gene or key in tss)
              and (not criteria.require_eqtl_gene or key in eqtl)
              and (not criteria.require_tss_eqtl_concordant or key in conc)
              and (not criteria.require_rna_gene or key in rna))
        if ok:
            keep.append(gene)
    return keep


GENE_SCOPES = ("auto", "all", "evidence")


def resolve_gene_scope(gene_scope, criteria=None):
    """'auto' -> 'evidence' when a gene-evidence criterion is active, else 'all'; 'all' / 'evidence' as given."""
    if gene_scope not in GENE_SCOPES:
        raise ValueError(f"gene_scope must be one of {GENE_SCOPES}, got {gene_scope!r}")
    if gene_scope == "auto":
        return "evidence" if criteria is not None and criteria.gene_evidence_active else "all"
    return gene_scope


def describe_gene_scope(gene_scope, criteria=None):
    """'Genes: evidence-matched (auto)' / 'Genes: all of the passing SNPs' ..."""
    resolved = resolve_gene_scope(gene_scope, criteria)
    text = "evidence-matched" if resolved == "evidence" else "all of the passing SNPs"
    return f"Genes: {text}" + (" (auto)" if gene_scope == "auto" else "")


def selection_summary(criteria_summary, gene_scope, criteria=None):
    """Criteria summary plus the gene scope, e.g. 'Traits >= 2 | TSS + Brain eQTL concordant |
    Genes: evidence-matched (auto)'."""
    return f"{criteria_summary} | {describe_gene_scope(gene_scope, criteria)}"


def candidate_gene_pairs(snps_df, gene_scope="all", criteria=None):
    """{rsid: [genes]} under the gene scope ('all' = every mapped gene of a passing SNP;
    'evidence' = only genes carrying the required evidence, see _scoped_pairs; 'auto' = resolve_gene_scope)."""
    gene_scope = resolve_gene_scope(gene_scope, criteria)
    out = {}
    for row in snps_df.to_dict("records"):
        out[row["rsid"]] = (_scoped_pairs(row, criteria) if gene_scope == "evidence" and criteria is not None
                            else list(row["genes"]))
    return out


@dataclass
class GeneTable:
    genes: pd.DataFrame
    n_snps_without_gene: int


def derive_candidate_genes(snps_df, gene_scope="all", criteria=None):
    """One row per candidate gene (case-insensitive), from the passing SNPs."""
    if snps_df is None or snps_df.empty:
        return GeneTable(pd.DataFrame(columns=GENE_COLUMNS), 0)
    pairs = candidate_gene_pairs(snps_df, gene_scope, criteria)
    agg, unmapped = {}, 0
    for row in snps_df.to_dict("records"):
        genes = pairs[row["rsid"]]
        if not genes:
            unmapped += 1
            continue
        tss = {g.casefold() for g in row["tss_genes"] + row["concordant_genes"]}
        eqtl = {g.casefold() for g in row["eqtl_genes"] + row["concordant_genes"]}
        conc = {g.casefold() for g in row["concordant_genes"]}
        rna = {g.casefold() for g in row["rna_genes"]}
        for gene in genes:
            key = gene.casefold()
            a = agg.setdefault(key, {"gene": gene, "snps": set(), "traits": set(), "tag": False, "tss": False,
                                     "eqtl": False, "conc": False, "rna": False, "dna_layer": False})
            a["gene"] = _prefer(a["gene"], gene)
            a["snps"].add(row["rsid"])
            a["traits"] |= set(row["traits"])
            a["tag"] |= bool(row["is_tag_snp"])
            a["tss"] |= key in tss
            a["eqtl"] |= key in eqtl
            a["conc"] |= key in conc
            a["rna"] |= key in rna
            a["dna_layer"] |= key in tss or key in eqtl
    rows = [{
        "gene": a["gene"],
        "layers": LAYER_BOTH if a["dna_layer"] and a["rna"] else (LAYER_DNA if a["dna_layer"] else LAYER_RNA),
        "passing_snps_count": len(a["snps"]), "trait_count": len(a["traits"]),
        "has_tag_snp": a["tag"], "has_tss": a["tss"], "has_eqtl": a["eqtl"], "has_tss_eqtl_concordant": a["conc"],
        "has_rna_overlap": a["rna"], "supporting_snps": sorted(a["snps"]), "traits": sorted(a["traits"]),
    } for a in agg.values()]
    genes = pd.DataFrame(rows, columns=GENE_COLUMNS)
    if not genes.empty:
        genes = (genes.assign(_g=genes["gene"].str.casefold())
                 .sort_values(["trait_count", "passing_snps_count", "_g"], ascending=[False, False, True])
                 .drop(columns="_g").reset_index(drop=True))
    return GeneTable(genes, unmapped)


# ---------------------------------------------------------------------------
# 4. Sankey
# ---------------------------------------------------------------------------

def rgba(hex_color, alpha=LINK_ALPHA):
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r}, {g}, {b}, {alpha})"


def snp_class(row):
    if row["in_dna"] and row["in_rna"]:
        return SNP_MULTI
    if row["in_dna"]:
        return SNP_TAG if row["is_tag_snp"] else SNP_PROXY
    return SNP_RNA


class SankeyBuilder:
    """Column-wise node / link registry. Columns are appended left to right (a future
    '→ Enriched Pathways' column is one more add_node / add_link pass)."""

    def __init__(self):
        self.labels, self.colors, self.hovers, self.columns = [], [], [], []
        self.index = {}
        self.links = {}   # (source, target) -> {"value", "color", "hover"}

    def add_node(self, column, key, label, color, hover):
        if (column, key) not in self.index:
            self.index[(column, key)] = len(self.labels)
            self.labels.append(label)
            self.colors.append(color)
            self.hovers.append(hover)
            self.columns.append(column)
        return self.index[(column, key)]

    def add_link(self, source, target, value, color, hover):
        link = self.links.setdefault((source, target), {"value": 0, "color": color, "hover": hover})
        link["value"] += value
        link["hover"] = hover

    def column_size(self, column):
        return self.columns.count(column)

    def figure(self, title_note=""):
        sources, targets = zip(*self.links) if self.links else ((), ())
        fig = go.Figure(go.Sankey(
            arrangement="snap",
            textfont=dict(size=12, shadow="none"),
            # align='left': a node sits at its own column (depth) even without outgoing links, so a SNP
            # whose genes are not displayed stays in the SNP column instead of jumping to the right
            node=dict(label=self.labels, color=self.colors, pad=10, thickness=14, align="left",
                      line=dict(width=0), customdata=self.hovers,
                      hovertemplate="%{customdata}<extra></extra>"),
            link=dict(source=list(sources), target=list(targets),
                      value=[l["value"] for l in self.links.values()],
                      color=[l["color"] for l in self.links.values()],
                      customdata=[l["hover"] for l in self.links.values()],
                      hovertemplate="%{customdata}<extra></extra>"),
        ))
        tallest = max((self.column_size(c) for c in set(self.columns)), default=1)
        fig.update_layout(
            height=int(min(max(300, 90 + 24 * tallest), 1400)),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=10, r=10, t=34 if title_note else 10, b=10),
        )
        if title_note:
            fig.add_annotation(text=title_note, x=0, y=1.0, xref="paper", yref="paper", xanchor="left",
                               yanchor="bottom", showarrow=False, font=dict(size=12), opacity=0.75, name="note")
        return fig


def _empty_figure(message):
    fig = go.Figure()
    fig.add_annotation(text=message, x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False,
                       font=dict(size=14), name="empty")
    fig.update_layout(height=200, xaxis=dict(visible=False), yaxis=dict(visible=False),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(l=10, r=10, t=10, b=10))
    return fig


def _trait_node(builder, trait):
    return builder.add_node(0, trait, trait, COLORS["trait"], f"<b>{trait}</b><br>Trait")


def build_candidate_sankey_figure(snps_df, mode="detailed", max_snps=15, max_genes=20, gene_scope="all",
                                  criteria=None):
    """Sankey of the passing candidates. mode 'detailed': Traits → SNPs → Genes (top `max_snps` SNPs,
    at most DETAILED_MAX_GENES genes); 'compact': Traits → Evidence layer → Genes (top `max_genes` genes).
    layout.meta = {"mode", "shown_snps", "total_snps", "shown_genes", "total_genes", "note"}."""
    if mode not in ("detailed", "compact"):
        raise ValueError("mode must be 'detailed' or 'compact'")
    if snps_df is None or snps_df.empty:
        fig = _empty_figure("No candidate SNPs pass the current criteria")
        fig.update_layout(meta={"mode": mode, "shown_snps": 0, "total_snps": 0, "shown_genes": 0,
                                "total_genes": 0, "note": ""})
        return fig
    snps = sort_candidates(snps_df)
    pairs = candidate_gene_pairs(snps, gene_scope, criteria)
    gene_table = derive_candidate_genes(snps, gene_scope, criteria).genes
    total_genes = len(gene_table)
    b = SankeyBuilder()
    notes = []

    if mode == "detailed":
        shown = snps.head(max(int(max_snps), 1))
        if len(shown) < len(snps):
            notes.append(f"Showing top {len(shown)} of {len(snps):,} passing SNPs")
        # genes of the displayed SNPs, ranked by support among them (then the overall gene order)
        rank = {g.casefold(): i for i, g in enumerate(gene_table["gene"])}
        support = {}
        for rsid in shown["rsid"]:
            for gene in pairs[rsid]:
                support[gene.casefold()] = support.get(gene.casefold(), 0) + 1
        keep = set(sorted(support, key=lambda k: (-support[k], rank.get(k, 1e9), k))[:DETAILED_MAX_GENES])
        if len(support) > len(keep):
            notes.append(f"top {len(keep)} of {len(support)} genes of these SNPs")
        names = dict(zip(gene_table["gene"].str.casefold(), gene_table["gene"]))
        shown_genes = set()
        for row in shown.to_dict("records"):
            cls = snp_class(row)
            ev = {g.casefold(): e for g, e in gene_evidence(row) if e != EV_RNA}   # DNA evidence only
            rna_keys = {g.casefold() for g in row["rna_genes"]}
            genes_txt = ", ".join(pairs[row["rsid"]]) or "—"
            snp = b.add_node(1, row["rsid"], row["rsid"], COLORS[cls],
                             f"<b>{row['rsid']}</b> · {cls}<br>{row['layers']} · {row['trait_count']} traits"
                             f"<br>Genes: {genes_txt}")
            for trait in row["traits"]:
                t = _trait_node(b, trait)
                b.add_link(t, snp, 1, rgba(COLORS[cls]), f"{trait} → {row['rsid']}<br>{cls}")
            for gene in pairs[row["rsid"]]:
                key = gene.casefold()
                if key not in keep:
                    continue
                shown_genes.add(key)
                name = names.get(key, gene)
                g = b.add_node(2, key, name, COLORS["gene"], f"<b>{name}</b><br>Gene")
                evidence = [ev[key]] if key in ev else []
                if key in rna_keys:
                    evidence.append(EV_RNA)
                b.add_link(snp, g, 1, rgba(COLORS[cls]),
                           f"{row['rsid']} → {name}<br>{' + '.join(evidence) or 'mapped gene'}")
        for (col, key), idx in b.index.items():
            if col == 2:
                n = support.get(key, 0)
                b.hovers[idx] = f"<b>{b.labels[idx]}</b><br>Gene · {n} displayed SNP{'s' if n != 1 else ''}"
            if col == 0:
                n = sum(1 for r in shown["traits"] if key in r)
                b.hovers[idx] = f"<b>{key}</b><br>Trait · {n} displayed SNP{'s' if n != 1 else ''}"
        meta = {"shown_snps": len(shown), "shown_genes": len(shown_genes)}
    else:
        top = gene_table.head(max(int(max_genes), 1))
        if len(top) < total_genes:
            notes.append(f"Showing top {len(top)} of {total_genes:,} candidate genes")
        keep = dict(zip(top["gene"].str.casefold(), top["gene"]))
        # (trait, evidence) -> SNPs ; (evidence, gene) -> SNPs
        trait_ev, ev_gene = {}, {}
        used_snps = set()
        for row in snps.to_dict("records"):
            scoped = {g.casefold() for g in pairs[row["rsid"]]}
            ev_pairs = [(g, e) for g, e in gene_evidence(row) if g.casefold() in scoped and g.casefold() in keep]
            evidences = {e for _, e in ev_pairs}
            dna_gene_keys = {g.casefold() for g in row["dna_genes"]}
            if row["in_dna"] and not (dna_gene_keys & scoped):
                evidences.add(EV_DNA_UNMAPPED)
            if row["in_rna"] and not ({g.casefold() for g in row["rna_genes"]} & scoped):
                evidences.add(EV_RNA)
            if not evidences:
                continue
            used_snps.add(row["rsid"])
            for e in evidences:
                layer_traits = row["rna_traits"] if e == EV_RNA else row["dna_traits"]
                for trait in layer_traits:
                    trait_ev.setdefault((trait, e), set()).add(row["rsid"])
            for g, e in ev_pairs:
                ev_gene.setdefault((e, g.casefold()), set()).add(row["rsid"])
        for (trait, e), members in sorted(trait_ev.items(), key=lambda kv: (EVIDENCE_ORDER.index(kv[0][1]), kv[0][0])):
            t = _trait_node(b, trait)
            ev_node = b.add_node(1, e, e, COLORS[e], f"<b>{e}</b><br>Evidence layer")
            b.add_link(t, ev_node, len(members), rgba(COLORS[e]),
                       f"{trait} → {e}<br>{len(members)} SNP{'s' if len(members) != 1 else ''}: "
                       + ", ".join(sorted(members)[:8]) + (" …" if len(members) > 8 else ""))
        for (e, key), members in sorted(ev_gene.items(), key=lambda kv: (EVIDENCE_ORDER.index(kv[0][0]), kv[0][1])):
            ev_node = b.add_node(1, e, e, COLORS[e], f"<b>{e}</b><br>Evidence layer")
            g = b.add_node(2, key, keep[key], COLORS["gene"], f"<b>{keep[key]}</b><br>Gene")
            b.add_link(ev_node, g, len(members), rgba(COLORS[e]),
                       f"{e} → {keep[key]}<br>{len(members)} SNP{'s' if len(members) != 1 else ''}: "
                       + ", ".join(sorted(members)[:8]) + (" …" if len(members) > 8 else ""))
        for (col, key), idx in b.index.items():
            if col == 1:
                members = set().union(*[m for (e, _), m in trait_ev.items() if e == key])
                b.hovers[idx] = f"<b>{key}</b><br>Evidence layer · {len(members)} SNP{'s' if len(members) != 1 else ''}"
            if col == 2:
                row = top[top["gene"].str.casefold() == key].iloc[0]
                b.hovers[idx] = (f"<b>{row['gene']}</b><br>Gene · {row['passing_snps_count']} passing SNPs · "
                                 f"{row['trait_count']} traits")
        meta = {"shown_snps": len(used_snps), "shown_genes": sum(1 for c in b.columns if c == 2)}

    note = "; ".join(notes)
    fig = b.figure(note)
    fig.update_layout(meta={"mode": mode, "total_snps": len(snps), "total_genes": total_genes, "note": note, **meta})
    return fig
