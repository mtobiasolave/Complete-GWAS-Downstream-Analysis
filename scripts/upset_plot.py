"""UpSet plot of cross-trait overlaps (Step 2 views of app.py: DNA, RNA and Multi-Omics).

An UpSet plot replaces a Venn diagram when there are many sets (traits). Every item (SNP or gene) is
assigned to exactly ONE intersection: the exact set of traits that contain it ("exclusive"
intersections), so no item is counted twice across overlapping trait subsets and the bar heights sum
to the number of items placed.

Layout (2 x 2, pure Plotly):
    [ empty            ][ intersection size bars ]
    [ per-trait totals ][ combination matrix     ]
Rows of the matrix are traits (largest total on top), columns are the displayed intersections; a
column's filled dots mark the traits of that intersection, joined by a vertical line.
"""

import math
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set

import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Tokens that mean "no value" in pipeline tables (pleiotropy.py writes "NA" for empty gene lists)
MISSING_TOKENS = {"", "NA", "N/A", "NAN", "NONE", "NULL", "<NA>", "-", "."}
# Gene cells are joined with ", " by common_utils.join_unique_clean, which splits on , and ;
ITEM_SPLIT_RE = re.compile(r"[,;]")

SORT_OPTIONS = ("size", "degree")
DEFAULT_ACCENT = "#4c5fd5"          # dashboard navigation accent (app.NAV_ACCENT)
INACTIVE_DOT = "rgba(140, 140, 140, 0.28)"
PREVIEW_ITEMS = 8


def clean_items(value) -> Set[str]:
    """Item tokens of one table cell: None/NaN/empty/NA dropped, delimited multi-gene cells split."""
    if value is None:
        return set()
    if isinstance(value, (list, tuple, set, frozenset)):
        return set().union(*(clean_items(v) for v in value)) if value else set()
    if isinstance(value, float) and math.isnan(value):
        return set()
    tokens = (t.strip() for t in ITEM_SPLIT_RE.split(str(value)))
    return {t for t in tokens if t.upper() not in MISSING_TOKENS}


def trait_item_sets(rows: Iterable, traits: Optional[Iterable[str]] = None) -> Dict[str, Set[str]]:
    """{trait: items} from (trait list, item cell) pairs, e.g. zip(df["TRAIT_LIST"], df["SNP"]).

    An item belongs to a trait when any row carrying it lists that trait (a gene counts for a trait when
    at least one of its SNPs is significant there). `traits` restricts the result to those traits (all
    of them are kept as keys, even when empty); None keeps every trait seen.
    """
    wanted = None if traits is None else set(traits)
    sets: Dict[str, Set[str]] = {t: set() for t in (wanted or ())}
    for row_traits, cell in rows:
        items = clean_items(cell)
        if not items:
            continue
        for trait in clean_items(row_traits):
            if wanted is None or trait in wanted:
                sets.setdefault(trait, set()).update(items)
    return sets


@dataclass
class Intersection:
    traits: tuple            # traits of the combination, in the plot's row order
    items: List[str]         # sorted members

    @property
    def degree(self) -> int:
        return len(self.traits)

    @property
    def size(self) -> int:
        return len(self.items)

    def label(self, item_label: str = "items") -> str:
        return f"{' ∩ '.join(self.traits)} ({self.size:,} {item_label})"


@dataclass
class UpSetData:
    traits: List[str]                       # matrix rows, top to bottom: total descending, then name
    totals: Dict[str, int]                  # unique items per trait
    intersections: List[Intersection]       # displayed columns, left to right
    n_matching: int = 0                     # intersections passing min_degree (before top_n)
    n_items: int = 0                        # unique items across all traits
    empty_traits: List[str] = field(default_factory=list)   # requested traits without any item

    @property
    def truncated(self) -> bool:
        return self.n_matching > len(self.intersections)


def compute_upset(sets: Dict[str, Iterable[str]], min_degree: int = 2, sort_by: str = "size",
                  top_n: Optional[int] = 20) -> UpSetData:
    """Exclusive intersections of `sets` ({trait: items}).

    min_degree: minimum number of traits per intersection (1 includes single-trait items).
    sort_by: "size" (largest first, then most traits) or "degree" (most traits first, then largest);
        remaining ties follow the row order of the traits, so the result is deterministic.
    top_n: keep the first N intersections after sorting (None or <= 0 keeps all).
    """
    if sort_by not in SORT_OPTIONS:
        raise ValueError(f"sort_by must be one of {SORT_OPTIONS}, not {sort_by!r}")
    clean = {str(t): set(items) for t, items in sets.items()}
    totals = {t: len(items) for t, items in clean.items() if items}
    traits = sorted(totals, key=lambda t: (-totals[t], t))
    rank = {t: i for i, t in enumerate(traits)}
    empty = sorted(t for t, items in clean.items() if not items)

    membership: Dict[str, Set[str]] = {}
    for trait, items in clean.items():
        for item in items:
            membership.setdefault(item, set()).add(trait)
    buckets: Dict[tuple, List[str]] = {}
    for item, item_traits in membership.items():
        key = tuple(sorted(item_traits, key=rank.__getitem__))
        buckets.setdefault(key, []).append(item)

    matching = [Intersection(key, sorted(items)) for key, items in buckets.items() if len(key) >= max(min_degree, 1)]
    order = lambda x: [rank[t] for t in x.traits]  # noqa: E731
    if sort_by == "size":
        matching.sort(key=lambda x: (-x.size, -x.degree, order(x)))
    else:
        matching.sort(key=lambda x: (-x.degree, -x.size, order(x)))
    shown = matching[:top_n] if top_n and top_n > 0 else matching
    return UpSetData(traits, totals, shown, len(matching), len(membership), empty)


def _preview(items: Sequence[str], n: int = PREVIEW_ITEMS) -> str:
    head = ", ".join(items[:n])
    return head + (f"<br>… and {len(items) - n:,} more" if len(items) > n else "")


def _wrap_traits(traits: Sequence[str], per_line: int = 3) -> str:
    lines = [" ∩ ".join(traits[i:i + per_line]) for i in range(0, len(traits), per_line)]
    return " ∩<br>".join(lines)


def upset_figure(data: UpSetData, item_label: str = "SNPs", accent: str = DEFAULT_ACCENT) -> go.Figure:
    """2 x 2 UpSet figure; an annotated empty figure when there is nothing to draw."""
    if not data.intersections:
        fig = go.Figure()
        fig.add_annotation(text=f"No intersections of {item_label} to show", showarrow=False,
                           xref="paper", yref="paper", x=0.5, y=0.5)
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False)
        fig.update_layout(height=200, margin=dict(t=10, b=10, l=10, r=10),
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        return fig

    traits, inters = data.traits, data.intersections
    n_rows, n_cols = len(traits), len(inters)
    row_of = {t: i for i, t in enumerate(traits)}
    bar_px, row_px = 260, 28
    matrix_px = max(row_px * n_rows, 60)
    fig = make_subplots(
        rows=2, cols=2, column_widths=[0.2, 0.8], row_heights=[bar_px, matrix_px],
        shared_xaxes="columns", shared_yaxes="rows", horizontal_spacing=0.01, vertical_spacing=0.02,
        specs=[[None, {"type": "xy"}], [{"type": "xy"}, {"type": "xy"}]],
    )

    hover = [
        f"<b>{_wrap_traits(x.traits)}</b><br>Degree: {x.degree} trait{'s' if x.degree > 1 else ''}"
        f"<br>{x.size:,} {item_label}<br>{_preview(x.items)}"
        for x in inters
    ]
    xs = list(range(n_cols))

    # Top right: intersection sizes
    fig.add_trace(go.Bar(
        x=xs, y=[x.size for x in inters], text=[f"{x.size:,}" for x in inters], textposition="outside",
        cliponaxis=False, marker_color=accent, customdata=hover, hovertemplate="%{customdata}<extra></extra>",
        name="Intersection size", showlegend=False,
    ), row=1, col=2)

    # Bottom right: combination matrix (inactive dots, connectors, active dots)
    active = {(c, row_of[t]) for c, x in enumerate(inters) for t in x.traits}
    inactive = [(c, r) for c in xs for r in range(n_rows) if (c, r) not in active]
    dot = 11 if n_cols <= 30 else 9
    fig.add_trace(go.Scatter(
        x=[c for c, _ in inactive], y=[r for _, r in inactive], mode="markers",
        marker=dict(size=dot, color=INACTIVE_DOT), hoverinfo="skip", name="Inactive", showlegend=False,
    ), row=2, col=2)
    seg_x, seg_y = [], []
    for c, x in enumerate(inters):
        if x.degree > 1:
            rows = [row_of[t] for t in x.traits]
            seg_x += [c, c, None]
            seg_y += [min(rows), max(rows), None]
    fig.add_trace(go.Scatter(
        x=seg_x, y=seg_y, mode="lines", line=dict(color=accent, width=3), hoverinfo="skip",
        name="Connector", showlegend=False,
    ), row=2, col=2)
    act = sorted(active)
    fig.add_trace(go.Scatter(
        x=[c for c, _ in act], y=[r for _, r in act], mode="markers", marker=dict(size=dot + 1, color=accent),
        customdata=[hover[c] for c, _ in act], hovertemplate="%{customdata}<extra></extra>",
        name="Active", showlegend=False,
    ), row=2, col=2)

    # Bottom left: unique items per trait, aligned with the matrix rows
    totals = [data.totals[t] for t in traits]
    fig.add_trace(go.Bar(
        x=totals, y=list(range(n_rows)), orientation="h", text=[f"{v:,}" for v in totals],
        textposition="outside", cliponaxis=False, marker=dict(color=accent, opacity=0.65),   # text stays opaque
        customdata=traits, hovertemplate=f"%{{customdata}}: %{{x:,}} {item_label}<extra></extra>",
        name="Trait total", showlegend=False,
    ), row=2, col=1)

    longest = max(len(t) for t in traits)
    fig.update_yaxes(title_text=f"Intersection size<br>({item_label})", row=1, col=2,
                     showgrid=True, gridcolor="rgba(128,128,128,0.18)", zeroline=False, rangemode="tozero")
    fig.update_xaxes(row=1, col=2, showticklabels=False, showgrid=False, zeroline=False)
    fig.update_xaxes(row=2, col=2, showticklabels=False, showgrid=False, zeroline=False,
                     range=[-0.6, n_cols - 0.4])
    fig.update_yaxes(row=2, col=2, showticklabels=False, showgrid=False, zeroline=False)
    fig.update_yaxes(row=2, col=1, tickmode="array", tickvals=list(range(n_rows)), ticktext=traits,
                     autorange="reversed", showgrid=False, zeroline=False, ticks="")
    fig.update_xaxes(row=2, col=1, title_text=f"{item_label} per trait", showgrid=False, zeroline=False,
                     range=[0, max(totals) * 1.35])
    fig.update_layout(
        height=bar_px + matrix_px + 110,
        margin=dict(t=30, b=50, r=10, l=min(20 + 7 * longest, 260)),
        bargap=0.25, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        hoverlabel=dict(align="left"),
    )
    return fig
