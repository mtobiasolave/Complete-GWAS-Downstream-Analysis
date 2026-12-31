"""On-demand g:Profiler pathway / GO enrichment of a candidate gene list (Candidate Explorer, Step 3).

1. REST client: POST https://biit.cs.ut.ee/gprofiler/api/gost/profile/ through the repo's hardened session
   (rna_genes_common.create_session: trust_env = False, no hidden urllib3 retries), explicit timeout, one short
   retry on connection errors / 429 / 5xx, and a single fallback to the environment proxy only when the direct
   connection fails (same rule as the RNA annotation backends). Never raises: returns EnrichmentResult(ok=False,
   error=...) on DNS failure, timeout, HTTP error or malformed JSON.
2. Deterministic disk cache: results/.cache/gprofiler/<sha256>.json (raw response + settings), keyed by
   query_key(); force_refresh bypasses and overwrites it.
3. Parsing: one row per significant term; exact overlapping query genes are read from the term's positional
   `intersections`, which align with meta.genes_metadata.query.<query>.ensgs (deduplicated, unrecognised symbols
   removed) and are mapped back to the input symbols through `mapping`. (Aligning them with
   meta.query_metadata.queries is wrong as soon as a symbol is unrecognised or duplicated.)
4. Driver terms: g:Profiler flags `highlighted` driver terms (requested with "highlight": true) only for
   hierarchical GO sources; flat pathway sources (REAC, KEGG, WP) are never highlighted, so the "GO driver terms
   only" filter keeps them.
5. Plotly dot plot (terms x -log10(p_adj) or gene ratio, size = overlapping genes, color = source).

Only gene symbols (and the background gene list, if chosen) are sent to g:Profiler; nothing else leaves the
machine.
"""

import hashlib
import json
import math
import os
import re
import time
from dataclasses import dataclass, field

import pandas as pd
import plotly.graph_objects as go
import requests

from rna_genes_common import (CONNECTION_ERRORS, RETRYABLE_STATUS, ascii_safe, create_session, describe_response,
                              retry_delay, write_json_atomic)

GPROFILER_URL = "https://biit.cs.ut.ee/gprofiler/api/gost/profile/"
ORGANISM = "hsapiens"
SOURCES = ("GO:BP", "GO:MF", "GO:CC", "REAC", "KEGG", "WP")
DEFAULT_SOURCES = ("GO:BP", "REAC", "KEGG")
SOURCE_LABELS = {"GO:BP": "GO Biological Process", "GO:MF": "GO Molecular Function",
                 "GO:CC": "GO Cellular Component", "REAC": "Reactome", "KEGG": "KEGG", "WP": "WikiPathways"}
DOMAIN_SCOPES = ("annotated", "custom_annotated")
METHODS = ("fdr", "g_SCS")
DEFAULT_THRESHOLD = 0.05
TIMEOUT = 30                 # seconds (connect and read)
ATTEMPTS = 2                 # direct attempts before giving up (or trying the environment proxy)
MAX_RETRY_WAIT = 4.0         # seconds: keep the dashboard responsive
CACHE_SCHEMA = 1             # bump when the payload / parsing changes, to invalidate old cache entries
P_FLOOR = 1e-300
LABEL_MAX = 55
HOVER_GENES_MAX = 40

# Calm, theme-safe source palette (indigo, violet, slate, teal, amber, coral). Checked for all pairs: OKLab
# delta E x100 >= 17 for normal vision and >= 10 under protan / deutan / tritan simulation (Machado 2009);
# contrast >= 2.2 on white and on the dark theme surface. Marker symbols are a second, color-free encoding.
SOURCE_COLORS = {"GO:BP": "#24489a", "GO:MF": "#b48ae6", "GO:CC": "#6b7a8c",
                 "REAC": "#36c2ad", "KEGG": "#c98a1c", "WP": "#b5452f"}
SOURCE_SYMBOLS = {"GO:BP": "circle", "GO:MF": "diamond", "GO:CC": "square",
                  "REAC": "triangle-up", "KEGG": "hexagon", "WP": "star"}

# Static "Database guide" shown in the dashboard popover (one row per selectable source, same order as SOURCES).
SOURCE_GUIDE = {
    "GO:BP": ("Gene Ontology: Biological Process",
              "Broader biological programs (e.g. synaptic signaling, chromatin remodeling). Hierarchical: tick "
              "*GO driver terms only* to reduce parent/child redundancy."),
    "GO:MF": ("Gene Ontology: Molecular Function",
              "Biochemical activity of the protein (e.g. ion channel activity, RNA binding). Hierarchical."),
    "GO:CC": ("Gene Ontology: Cellular Component",
              "Where gene products localize (e.g. postsynaptic density, nucleus). Hierarchical."),
    "REAC": ("Reactome",
             "Curated, mechanistic molecular cascades (reaction by reaction); fine-grained and human-centred."),
    "KEGG": ("Kyoto Encyclopedia of Genes and Genomes",
             "Canonical signaling, metabolic and disease pathway maps. Shared HLA/MHC genes can trigger several "
             "immune / infection maps at once."),
    "WP": ("WikiPathways",
           "Community-curated biological and disease pathways, including syndrome / CNV gene sets."),
}
SETTINGS_GUIDE = (
    "**Whole genome vs. Assay background:** *Whole genome* = all annotated human genes; *Assay background* = all "
    "loaded methylation-linked genes (controls for assay coverage bias). *Exclude extended MHC* removes SNPs in "
    "chr6:25–34 Mb (hg19) from both the candidate query and the assay background.",
    "**BH FDR vs. g:SCS:** *BH FDR* matches the pipeline's 5% FDR standard; *g:SCS* is g:Profiler's own "
    "correction, which accounts for the overlapping structure of annotated gene sets (such as GO trees) and is "
    "usually stricter.",
    "**GO driver terms only:** prunes redundant GO parent/child hits while keeping every non-GO pathway "
    "(`REAC`, `KEGG`, `WP`).",
)


def database_guide_markdown() -> str:
    """Markdown for the dashboard's "Database guide": a source table followed by the settings bullets."""
    rows = [f"| `{src}` | **{SOURCE_GUIDE[src][0]}**: {SOURCE_GUIDE[src][1]} |" for src in SOURCES]
    table = "\n".join(["| Code | Database: what it captures |", "|---|---|", *rows])
    return table + "\n\n" + "\n".join(f"- {line}" for line in SETTINGS_GUIDE)

TERM_COLUMNS = ["source", "term_id", "term_name", "p_value", "neg_log10_p", "term_size", "query_size",
                "intersection_size", "gene_ratio", "overlap_label", "highlighted", "genes", "genes_display"]
NULL_TOKENS = {"", "NA", "N/A", "NAN", "NONE", "NULL", "INTERGENIC", "-", "."}
OFFLINE_HINT = ("Check the internet connection. HPC compute nodes are often offline: run the enrichment from "
                "a login node or your workstation (results are cached and reused).")


# ---------------------------------------------------------------------------
# Query preparation
# ---------------------------------------------------------------------------

def clean_genes(genes):
    """Strip, drop null tokens ('NA', 'intergenic', ...) and deduplicate case-insensitively (first spelling kept).
    Accepts an iterable or a free-text string (split on whitespace, commas, semicolons, '|' and '/')."""
    if genes is None:
        return []
    if isinstance(genes, str):
        genes = re.split(r"[\s,;|/]+", genes)
    out, seen = [], set()
    for gene in genes:
        gene = str(gene).strip()
        if gene.upper() in NULL_TOKENS or gene.casefold() in seen:
            continue
        seen.add(gene.casefold())
        out.append(gene)
    return out


def _sorted_genes(genes):
    return sorted(clean_genes(genes), key=lambda g: (g.casefold(), g))


def build_payload(genes, sources=DEFAULT_SOURCES, domain_scope="annotated", background=None, method="fdr",
                  threshold=DEFAULT_THRESHOLD):
    """g:Profiler g:GOSt request body. no_evidences=False keeps the per-term `intersections`; highlight=True
    returns the GO driver-term flag; background only for domain_scope='custom_annotated'."""
    if domain_scope not in DOMAIN_SCOPES:
        raise ValueError(f"domain_scope must be one of {DOMAIN_SCOPES}, got {domain_scope!r}")
    if method not in METHODS:
        raise ValueError(f"significance method must be one of {METHODS}, got {method!r}")
    unknown = set(sources) - set(SOURCES)
    if unknown:
        raise ValueError(f"unknown source(s) {sorted(unknown)}; choose from {SOURCES}")
    payload = {
        "organism": ORGANISM, "query": _sorted_genes(genes), "sources": sorted(set(sources)),
        "user_threshold": float(threshold), "significance_threshold_method": method,
        "domain_scope": domain_scope, "no_evidences": False, "highlight": True,
    }
    if domain_scope == "custom_annotated":
        payload["background"] = _sorted_genes(background or [])
    return payload


def query_key(genes, sources=DEFAULT_SOURCES, domain_scope="annotated", background=None, method="fdr",
              threshold=DEFAULT_THRESHOLD):
    """SHA-256 of the normalized request (genes, sources, scope, background if custom, method, threshold)."""
    payload = build_payload(genes, sources, domain_scope, background, method, threshold)
    payload["cache_schema"] = CACHE_SCHEMA
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Result object + parsing
# ---------------------------------------------------------------------------

@dataclass
class EnrichmentResult:
    ok: bool
    terms: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=TERM_COLUMNS))
    error: str = ""
    from_cache: bool = False
    cache_key: str = ""
    query_genes: list = field(default_factory=list)
    unrecognized: list = field(default_factory=list)
    settings: dict = field(default_factory=dict)
    version: str = ""
    timestamp: str = ""
    via_proxy: bool = False

    @property
    def n_terms(self):
        return len(self.terms)


def _intersection_genes(term, aligned):
    """Query genes overlapping a term: positions i with a non-empty intersections[i] list, mapped through
    `aligned` (list of symbol lists, one per position)."""
    inter = term.get("intersections") or []
    if not isinstance(inter, list) or len(inter) != len(aligned):
        raise ValueError("intersections do not align with the recognised query genes")
    genes = {g for evidence, symbols in zip(inter, aligned) if evidence for g in symbols}
    return sorted(genes, key=lambda g: (g.casefold(), g))


def _aligned_symbols(meta, query_name):
    """One list of input symbols per intersections position (from genes_metadata ensgs + mapping); falls back
    to the deduplicated recognised query symbols when genes_metadata is absent."""
    gm = (meta or {}).get("genes_metadata") or {}
    q = (gm.get("query") or {}).get(query_name) or {}
    ensgs, mapping = q.get("ensgs"), q.get("mapping")
    if isinstance(ensgs, list) and isinstance(mapping, dict):
        by_ensg = {}
        for symbol, ids in mapping.items():
            for ensg in ids or []:
                by_ensg.setdefault(ensg, []).append(symbol)
        return [by_ensg.get(ensg, [ensg]) for ensg in ensgs]
    queries = ((meta or {}).get("query_metadata") or {}).get("queries") or {}
    failed = {g.casefold() for g in gm.get("failed") or []}
    return [[g] for g in clean_genes(queries.get(query_name) or []) if g.casefold() not in failed]


def parse_gprofiler_results(response):
    """Raw g:GOSt JSON -> (terms DataFrame with TERM_COLUMNS sorted by p_adj, unrecognised input symbols).
    Raises ValueError on a malformed response."""
    if not isinstance(response, dict) or not isinstance(response.get("result"), list):
        raise ValueError("response has no 'result' list")
    meta = response.get("meta") or {}
    failed = list(((meta.get("genes_metadata") or {}).get("failed")) or [])
    aligned_by_query = {}
    rows = []
    for term in response["result"]:
        if not term.get("significant", True):
            continue
        query_name = term.get("query", "query_1")
        if query_name not in aligned_by_query:
            aligned_by_query[query_name] = _aligned_symbols(meta, query_name)
        genes = _intersection_genes(term, aligned_by_query[query_name])
        p = float(term["p_value"])
        k, n_query, n_term = int(term["intersection_size"]), int(term["query_size"]), int(term["term_size"])
        source = term["source"]
        rows.append({
            "source": source, "term_id": term["native"], "term_name": term["name"], "p_value": p,
            "neg_log10_p": -math.log10(max(p, P_FLOOR)), "term_size": n_term, "query_size": n_query,
            "intersection_size": k, "gene_ratio": k / n_query if n_query else 0.0,
            "overlap_label": f"{k} / {n_term}",
            "highlighted": bool(term.get("highlighted", False)) and source.startswith("GO:"),
            "genes": genes, "genes_display": ", ".join(genes),
        })
    df = pd.DataFrame(rows, columns=TERM_COLUMNS)
    if not df.empty:
        df = df.sort_values(["p_value", "intersection_size", "term_id"], ascending=[True, False, True]).reset_index(drop=True)
    return df, failed


def filter_enrichment_results(terms, driver_only=False, sources=None):
    """Optional display filters. driver_only: GO terms (source GO:*) must be highlighted driver terms; non-GO
    pathway terms (REAC, KEGG, WP; never highlighted by g:Profiler) are always kept. sources: keep only these."""
    df = terms if terms is not None else pd.DataFrame(columns=TERM_COLUMNS)
    if sources is not None:
        df = df[df["source"].isin(list(sources))]
    if driver_only and len(df):
        is_go = df["source"].str.startswith("GO:")
        df = df[~is_go | df["highlighted"].astype(bool)]
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# REST client + cache
# ---------------------------------------------------------------------------

def default_cache_dir():
    from common_utils import PROJECT_ROOT
    return os.path.join(str(PROJECT_ROOT), "results", ".cache", "gprofiler")


def environ_proxies(url=GPROFILER_URL):
    """Proxy settings from the environment for `url` (empty dict when none)."""
    return requests.utils.get_environ_proxies(url) or {}


def _post(session, payload, timeout, attempts, sleep):
    """POST with a short retry on connection errors / retryable HTTP statuses. Returns (json, None) or
    (None, (kind, message)) with kind 'connection' | 'http' | 'json'."""
    last = ("connection", "no attempt made")
    for attempt in range(max(int(attempts), 1)):
        try:
            resp = session.post(GPROFILER_URL, json=payload, timeout=timeout)
        except CONNECTION_ERRORS as exc:
            kind = "timeout" if isinstance(exc, requests.exceptions.Timeout) else "connection"
            last = ("connection", f"{kind}: {ascii_safe(exc)[:200]}")
            if attempt + 1 < attempts:
                sleep(min(retry_delay(attempt), MAX_RETRY_WAIT))
            continue
        except requests.exceptions.RequestException as exc:
            return None, ("connection", ascii_safe(exc)[:200])
        if resp.status_code != 200:
            last = ("http", describe_response(resp))
            if resp.status_code in RETRYABLE_STATUS and attempt + 1 < attempts:
                sleep(min(retry_delay(attempt, resp), MAX_RETRY_WAIT))
                continue
            return None, last
        try:
            return resp.json(), None
        except ValueError:
            return None, ("json", "g:Profiler returned a response that is not valid JSON")
    return None, last


def run_gprofiler_enrichment(genes, sources=DEFAULT_SOURCES, domain_scope="annotated", background=None,
                             method="fdr", threshold=DEFAULT_THRESHOLD, cache_dir=None, force_refresh=False,
                             session=None, timeout=TIMEOUT, attempts=ATTEMPTS, sleep=time.sleep):
    """Run (or load from cache) one g:GOSt enrichment. Never raises for network / server / parsing problems."""
    query = _sorted_genes(genes)
    settings = {"sources": sorted(set(sources)), "domain_scope": domain_scope, "method": method,
                "threshold": float(threshold), "n_background": len(_sorted_genes(background or []))
                if domain_scope == "custom_annotated" else 0}
    if not query:
        return EnrichmentResult(False, error="No genes to test: the candidate gene list is empty.", settings=settings)
    if not sources:
        return EnrichmentResult(False, error="Select at least one database.", query_genes=query, settings=settings)
    if domain_scope == "custom_annotated" and not settings["n_background"]:
        return EnrichmentResult(False, error="The assay background gene list is empty.", query_genes=query,
                                settings=settings)
    payload = build_payload(query, sources, domain_scope, background, method, threshold)
    key = query_key(query, sources, domain_scope, background, method, threshold)
    cache_dir = cache_dir if cache_dir is not None else default_cache_dir()
    cache_path = os.path.join(str(cache_dir), f"{key}.json")
    common = {"cache_key": key, "query_genes": query, "settings": settings}

    if not force_refresh and os.path.isfile(cache_path):
        try:
            with open(cache_path, encoding="utf-8") as f:
                cached = json.load(f)
            terms, failed = parse_gprofiler_results(cached["response"])
            meta = cached["response"].get("meta") or {}
            return EnrichmentResult(True, terms, from_cache=True, unrecognized=failed,
                                    version=str(meta.get("version", "")), timestamp=str(cached.get("saved", "")),
                                    **common)
        except (OSError, ValueError, KeyError, TypeError):
            pass   # unreadable / outdated cache entry: query again and overwrite it

    owns_session = session is None
    session = session or create_session()
    via_proxy = False
    try:
        data, err = _post(session, payload, timeout, attempts, sleep)
        if err and err[0] == "connection" and owns_session and environ_proxies():
            proxy_session = requests.Session()   # trust_env stays True: use the environment proxy once
            try:
                data, err = _post(proxy_session, payload, timeout, 1, sleep)
                via_proxy = err is None
            finally:
                proxy_session.close()
    finally:
        if owns_session:
            session.close()
    if err:
        kind, message = err
        if kind == "connection":
            text = f"Could not reach g:Profiler (biit.cs.ut.ee): {message}. {OFFLINE_HINT}"
        elif kind == "http":
            text = f"g:Profiler rejected the request ({message})."
        else:
            text = f"{message}. Try again later."
        return EnrichmentResult(False, error=text, **common)
    try:
        terms, failed = parse_gprofiler_results(data)
    except (ValueError, KeyError, TypeError) as exc:
        return EnrichmentResult(False, error=f"g:Profiler returned an unexpected response ({ascii_safe(exc)[:160]}).",
                                **common)
    saved = time.strftime("%Y-%m-%d %H:%M")
    try:
        write_json_atomic(cache_path, {"saved": saved, "request": payload, "response": data})
    except OSError:
        pass   # caching is best-effort
    meta = data.get("meta") or {}
    return EnrichmentResult(True, terms, unrecognized=failed, version=str(meta.get("version", "")),
                            timestamp=saved, via_proxy=via_proxy, **common)


# ---------------------------------------------------------------------------
# Dot plot
# ---------------------------------------------------------------------------

X_MODES = {"neg_log10_p": "-log10(p_adj)", "gene_ratio": "Gene ratio"}


def truncate(text, limit=LABEL_MAX):
    text = str(text)
    return text if len(text) <= limit else text[:limit - 1].rstrip() + "…"


def term_labels(names, ids, limit=LABEL_MAX):
    """Truncated y-axis labels; labels that collide after truncation get their term ID appended."""
    short = [truncate(n, limit) for n in names]
    counts = {l: short.count(l) for l in short}
    return [l if counts[l] == 1 else f"{truncate(n, max(limit - len(i) - 3, 12))} ({i})"
            for l, n, i in zip(short, names, ids)]


def _genes_hover(genes, per_line=8, limit=HOVER_GENES_MAX):
    shown = list(genes)[:limit]
    lines = [", ".join(shown[i:i + per_line]) for i in range(0, len(shown), per_line)]
    extra = len(genes) - len(shown)
    return "<br>".join(lines) + (f"<br>… (+{extra} more)" if extra > 0 else "") if shown else "—"


def _empty_figure(message):
    fig = go.Figure()
    fig.add_annotation(text=message, x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False,
                       font=dict(size=14), name="empty")
    fig.update_layout(height=200, xaxis=dict(visible=False), yaxis=dict(visible=False),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=10, b=10))
    return fig


X_PAD = 1.15             # headroom above the largest x value (room for the largest marker)
NEG_LOG10_MIN_UPPER = 2.0
GENE_RATIO_MIN_UPPER = 0.01
GENE_RATIO_MAX = 1.0     # gene ratio is a fraction (overlap / query genes), never above 1


def dotplot_x_range(values, x="neg_log10_p", alpha=DEFAULT_THRESHOLD):
    """Explicit [0, upper] x range, so Plotly never autoranges into negative values (1 term, tied values).
    neg_log10_p: upper = max(max_x, -log10(alpha)) * X_PAD, at least NEG_LOG10_MIN_UPPER.
    gene_ratio: upper = max_x * X_PAD, at least GENE_RATIO_MIN_UPPER, at most GENE_RATIO_MAX."""
    vals = pd.to_numeric(pd.Series(values, dtype="float64"), errors="coerce").dropna()
    max_x = max(float(vals.max()), 0.0) if len(vals) else 0.0
    if x == "neg_log10_p":
        line = -math.log10(alpha) if 0 < alpha < 1 else 0.0
        return [0.0, max(max(max_x, line) * X_PAD, NEG_LOG10_MIN_UPPER)]
    return [0.0, min(max(max_x * X_PAD, GENE_RATIO_MIN_UPPER), GENE_RATIO_MAX)]


def dotplot_height(n_terms, n_sources):
    """26 px per term; for few terms, at least enough plot area for the legend and the threshold label."""
    legend_px = 30 + 22 * max(int(n_sources), 1)            # legend title + one row per source
    floor = 70 + max(140, legend_px)                         # 70 = top + bottom margins (axis ticks and title)
    return int(min(max(floor, 90 + 26 * int(n_terms)), 1200))


def build_enrichment_dotplot(terms, x="neg_log10_p", top_n=20, alpha=DEFAULT_THRESHOLD):
    """Top `top_n` terms by significance (p_adj, then overlap), drawn with the largest x value at the top.
    x: 'neg_log10_p' (with a dotted line at -log10(alpha)) or 'gene_ratio'. Marker size = overlapping genes,
    color = source (one legend entry per source). layout.meta = {"x", "shown", "total"}."""
    if x not in X_MODES:
        raise ValueError(f"x must be one of {list(X_MODES)}")
    total = 0 if terms is None else len(terms)
    if not total:
        fig = _empty_figure("No enriched terms pass the significance threshold")
        fig.update_layout(meta={"x": x, "shown": 0, "total": 0})
        return fig
    top = (terms.sort_values(["p_value", "intersection_size", "term_id"], ascending=[True, False, True])
           .head(max(int(top_n), 1)))
    top = top.sort_values([x, "p_value"], ascending=[True, False]).reset_index(drop=True)   # largest x at the top
    k = top["intersection_size"].astype(float)
    k_min, k_max = k.min(), k.max()
    sizes = (10.0 + 18.0 * (k - k_min) / (k_max - k_min)) if k_max > k_min else pd.Series(16.0, index=k.index)

    fig = go.Figure()
    for source in [s for s in SOURCES if s in set(top["source"])] + sorted(set(top["source"]) - set(SOURCES)):
        part = top[top["source"] == source]
        hover = []
        for r in part.to_dict("records"):
            driver = ("Yes" if r["highlighted"] else "No") if str(r["source"]).startswith("GO:") else "n/a (pathway source)"
            hover.append(
                f"<b>{r['term_name']}</b><br>{r['term_id']} · {SOURCE_LABELS.get(r['source'], r['source'])}"
                f"<br>p_adj = {r['p_value']:.2e}<br>Overlap: {r['overlap_label']} (Gene ratio: {r['gene_ratio']:.1%})"
                f"<br>GO driver: {driver}<br>Genes: {_genes_hover(r['genes'])}")
        fig.add_trace(go.Scatter(
            x=part[x], y=part["term_id"], mode="markers", name=source,
            marker=dict(size=sizes[part.index].tolist(), color=SOURCE_COLORS.get(source, "#8a96a3"), opacity=0.9,
                        symbol=SOURCE_SYMBOLS.get(source, "circle"),
                        line=dict(width=1, color="rgba(255,255,255,0.6)")),
            customdata=hover, hovertemplate="%{customdata}<extra></extra>",
            cliponaxis=False,   # a marker at gene ratio 1.0 (the range cap) is drawn whole
        ))
    if x == "neg_log10_p":
        fig.add_vline(x=-math.log10(alpha), line=dict(dash="dot", width=1, color="rgba(128,128,128,0.7)"),
                      annotation_text=f"p_adj = {alpha:g}", annotation_position="bottom right",
                      annotation_font_size=11, annotation_opacity=0.8)
    fig.update_layout(
        height=dotplot_height(len(top), len(fig.data)),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=30, b=40), showlegend=True,      # also with a single source
        legend=dict(title_text="Source", orientation="v"),
        xaxis=dict(title=X_MODES[x], zeroline=False, gridcolor="rgba(128,128,128,0.2)",
                   range=dotplot_x_range(top[x], x, alpha), autorange=False,
                   # Autoscale / double-click switch to autorange: keep it at >= 0 there too
                   rangemode="tozero", minallowed=0, autorangeoptions=dict(minallowed=0)),
        yaxis=dict(tickmode="array", tickvals=top["term_id"].tolist(),
                   ticktext=term_labels(top["term_name"].tolist(), top["term_id"].tolist()), categoryorder="array",
                   categoryarray=top["term_id"].tolist(), gridcolor="rgba(128,128,128,0.12)", automargin=True),
        meta={"x": x, "shown": len(top), "total": total},
    )
    return fig
