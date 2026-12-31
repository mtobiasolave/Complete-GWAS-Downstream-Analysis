"""Genetic correlation network (Network Graph mode of the Genetic Correlations tab in app.py).

Traits are nodes; trait pairs whose rg passes the filters are undirected edges. Pure NumPy/Plotly (no
networkx), so the Windows and HPC environments stay identical:

- build_rg_network: filters pairs (significance, |rg|, sign), deduplicates A-B / B-A, drops self-pairs and
  non-finite rg, and computes per-trait degree, mean |rg|, strongest partner, optional h2 and a cluster id
  (deterministic weighted label propagation over the shown edges, weights = |rg|).
- layout_positions: seeded Fruchterman-Reingold spring layout (attraction proportional to |rg|, so strongly
  correlated traits sit closer) or a circular layout ordered by cluster and degree.
- build_rg_network_figure: edges colored by the sign of rg and widened with |rg|, invisible midpoint markers
  carrying each edge's tooltip, nodes sized by h2 (uniform fallback) and colored by cluster, degree or h2.
"""

import math
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.colors import qualitative

SIGNIFICANCE = ("fdr", "p", "all")
SIGNS = ("both", "positive", "negative")
LAYOUTS = ("force", "circular")
COLOR_BY = ("cluster", "degree", "h2")

# Defaults follow the rg heatmap of app.py (diverging blue = negative, red = positive)
POSITIVE_COLOR = "#c8463f"
NEGATIVE_COLOR = "#3a7bd5"
CLUSTER_COLORS = qualitative.Safe            # colorblind-safe qualitative palette (11 colors)
NODE_PX = (16.0, 46.0)                       # node diameter range for h2 sizing
UNIFORM_PX = 24.0                            # every node when no trait has a usable h2
MISSING_PX = 18.0                            # traits without h2 when others have it
EDGE_PX = (1.2, 6.0)                         # edge width range over |rg| in [0, 1]


@dataclass
class Edge:
    a: str
    b: str
    rg: float
    se: float
    p: float
    fdr: float

    @property
    def sign(self) -> str:
        return "positive" if self.rg > 0 else "negative"


@dataclass
class Node:
    trait: str
    degree: int = 0
    mean_abs_rg: float = float("nan")
    strongest: Optional[Tuple[str, float]] = None     # (partner, rg) with the largest |rg|
    h2: Optional[float] = None
    h2_se: Optional[float] = None
    cluster: int = 0                                  # 1..K, largest cluster first


@dataclass
class RgNetwork:
    nodes: List[Node]
    edges: List[Edge]
    hidden: List[str] = field(default_factory=list)   # isolated traits dropped by hide_isolated

    @property
    def traits(self) -> List[str]:
        return [n.trait for n in self.nodes]

    @property
    def n_with_h2(self) -> int:
        return sum(_usable_h2(n.h2) for n in self.nodes)

    @property
    def n_clusters(self) -> int:
        return len({n.cluster for n in self.nodes})

    def counts(self) -> Dict[str, int]:
        pos = sum(e.rg > 0 for e in self.edges)
        return {"traits": len(self.nodes), "edges": len(self.edges), "positive": pos, "negative": len(self.edges) - pos}

    def strongest_edge(self) -> Optional[Edge]:
        return max(self.edges, key=lambda e: (abs(e.rg), -_finite_or(e.p, 1.0)), default=None)


def _finite(x) -> bool:
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def _finite_or(x, default: float) -> float:
    return float(x) if _finite(x) else default


def _usable_h2(h2) -> bool:
    return _finite(h2) and float(h2) > 0


def _passes(rg: float, p: float, fdr: float, significance: str, alpha: float, min_abs_rg: float, sign: str) -> bool:
    if abs(rg) < min_abs_rg:
        return False
    if (sign == "positive" and rg <= 0) or (sign == "negative" and rg >= 0):
        return False
    if significance == "fdr":
        return _finite(fdr) and fdr < alpha
    if significance == "p":
        return _finite(p) and p < alpha
    return True


def build_rg_network(rg: pd.DataFrame, traits: Optional[Sequence[str]] = None,
                     h2: Optional[Mapping[str, Tuple[float, float]]] = None, significance: str = "fdr",
                     alpha: float = 0.05, min_abs_rg: float = 0.2, sign: str = "both",
                     hide_isolated: bool = True) -> RgNetwork:
    """Filtered rg network.

    rg: one row per pair with columns Trait 1, Trait 2, rg, SE, P-value, FDR (app.py's rg table).
    traits: node candidates (default: every trait in `rg`); pairs with other traits are ignored.
    h2: optional {trait: (h2, SE)} for node size and hover; missing, NA or <= 0 values fall back.
    significance: "fdr" (FDR < alpha), "p" (P < alpha) or "all"; min_abs_rg: |rg| >= threshold;
    sign: "both", "positive" or "negative"; hide_isolated: drop traits without a passing edge.
    """
    if significance not in SIGNIFICANCE:
        raise ValueError(f"significance must be one of {SIGNIFICANCE}, not {significance!r}")
    if sign not in SIGNS:
        raise ValueError(f"sign must be one of {SIGNS}, not {sign!r}")
    h2 = h2 or {}
    if traits is None:
        traits = pd.concat([rg["Trait 1"], rg["Trait 2"]]).dropna().astype(str).unique().tolist() if len(rg) else []
    candidates = sorted({str(t) for t in traits})
    wanted = set(candidates)

    best: Dict[Tuple[str, str], Edge] = {}
    for row in rg.to_dict("records"):
        a, b = str(row.get("Trait 1")), str(row.get("Trait 2"))
        if a == b or a not in wanted or b not in wanted or not _finite(row.get("rg")):
            continue
        key = tuple(sorted((a, b)))
        edge = Edge(key[0], key[1], float(row["rg"]), _finite_or(row.get("SE"), float("nan")),
                    _finite_or(row.get("P-value"), float("nan")), _finite_or(row.get("FDR"), float("nan")))
        # Duplicate A-B / B-A rows: keep the most significant one
        if key not in best or _finite_or(edge.p, 2.0) < _finite_or(best[key].p, 2.0):
            best[key] = edge
    edges = [e for e in best.values()
             if _passes(e.rg, e.p, e.fdr, significance, alpha, min_abs_rg, sign)]
    edges.sort(key=lambda e: (e.a, e.b))

    nodes = {t: Node(t) for t in candidates}
    incident: Dict[str, List[Tuple[str, float]]] = {t: [] for t in candidates}
    for e in edges:
        incident[e.a].append((e.b, e.rg))
        incident[e.b].append((e.a, e.rg))
    for t, node in nodes.items():
        partners = incident[t]
        node.degree = len(partners)
        if partners:
            node.mean_abs_rg = float(np.mean([abs(r) for _, r in partners]))
            node.strongest = min(partners, key=lambda pr: (-abs(pr[1]), pr[0]))   # ties: first by name
        value = h2.get(t)
        if value is not None:
            h2_val, h2_se = (value if isinstance(value, (tuple, list)) else (value, None))
            node.h2 = float(h2_val) if _finite(h2_val) else None
            node.h2_se = float(h2_se) if _finite(h2_se) else None

    hidden = [t for t in candidates if hide_isolated and nodes[t].degree == 0]
    kept = [nodes[t] for t in candidates if t not in hidden]
    _assign_clusters(kept, edges)
    return RgNetwork(kept, edges, hidden)


def _assign_clusters(nodes: List[Node], edges: List[Edge], max_iter: int = 100) -> None:
    """Deterministic weighted label propagation (weights |rg|). Nodes are visited in a fixed order
    (degree descending, then name); ties keep the current label, else take the smallest label. Clusters
    are numbered 1..K by size (descending), then by their first trait name."""
    order = sorted(nodes, key=lambda n: (-n.degree, n.trait))
    label = {n.trait: i for i, n in enumerate(order)}
    neighbors: Dict[str, List[Tuple[str, float]]] = {n.trait: [] for n in nodes}
    for e in edges:
        if e.a in neighbors and e.b in neighbors:
            neighbors[e.a].append((e.b, abs(e.rg)))
            neighbors[e.b].append((e.a, abs(e.rg)))
    for _ in range(max_iter):
        changed = False
        for n in order:
            if not neighbors[n.trait]:
                continue
            score: Dict[int, float] = {}
            for other, w in neighbors[n.trait]:
                score[label[other]] = score.get(label[other], 0.0) + w
            top = max(score.values())
            best = [lab for lab, s in score.items() if math.isclose(s, top, rel_tol=1e-12, abs_tol=1e-12)]
            new = label[n.trait] if label[n.trait] in best else min(best)
            if new != label[n.trait]:
                label[n.trait], changed = new, True
        if not changed:
            break
    groups: Dict[int, List[str]] = {}
    for t, lab in label.items():
        groups.setdefault(lab, []).append(t)
    ranked = sorted(groups.values(), key=lambda members: (-len(members), min(members)))
    cluster_of = {t: i + 1 for i, members in enumerate(ranked) for t in members}
    for n in nodes:
        n.cluster = cluster_of[n.trait]


def layout_positions(network: RgNetwork, method: str = "force", seed: int = 42,
                     iterations: int = 300) -> Dict[str, Tuple[float, float]]:
    """{trait: (x, y)} in [-1, 1]; identical for identical input (fixed seed, fixed node order)."""
    if method not in LAYOUTS:
        raise ValueError(f"method must be one of {LAYOUTS}, not {method!r}")
    nodes = network.nodes
    n = len(nodes)
    if n == 0:
        return {}
    if n == 1:
        return {nodes[0].trait: (0.0, 0.0)}
    if method == "circular":
        ordered = sorted(nodes, key=lambda nd: (nd.cluster, -nd.degree, nd.trait))
        angles = math.pi / 2 - 2 * math.pi * np.arange(n) / n          # clockwise from 12 o'clock
        return {nd.trait: (float(math.cos(a)), float(math.sin(a))) for nd, a in zip(ordered, angles)}
    return _spring(nodes, network.edges, seed, iterations)


def _spring(nodes: List[Node], edges: List[Edge], seed: int, iterations: int) -> Dict[str, Tuple[float, float]]:
    """Fruchterman-Reingold with |rg|-weighted attraction and a weak pull to the center (keeps disconnected
    traits on the canvas). Starts from a circle plus seeded jitter."""
    n = len(nodes)
    idx = {nd.trait: i for i, nd in enumerate(nodes)}
    rng = np.random.default_rng(seed)
    angles = 2 * np.pi * np.arange(n) / n
    pos = np.column_stack([np.cos(angles), np.sin(angles)]) + rng.normal(scale=0.05, size=(n, 2))
    weight = np.zeros((n, n))
    for e in edges:
        if e.a in idx and e.b in idx:
            i, j = idx[e.a], idx[e.b]
            weight[i, j] = weight[j, i] = min(abs(e.rg), 1.0)
    k = 1.0 / math.sqrt(n)
    temp = 0.1
    cool = temp / (iterations + 1)
    for _ in range(iterations):
        delta = pos[:, None, :] - pos[None, :, :]
        dist = np.sqrt((delta ** 2).sum(axis=-1))
        np.fill_diagonal(dist, 1.0)
        dist = np.maximum(dist, 1e-3)
        repulse = k * k / dist
        np.fill_diagonal(repulse, 0.0)
        attract = weight * dist * dist / k
        disp = (((repulse - attract) / dist)[:, :, None] * delta).sum(axis=1) - 0.05 * pos
        length = np.maximum(np.sqrt((disp ** 2).sum(axis=1)), 1e-9)
        pos += disp / length[:, None] * np.minimum(length, temp)[:, None]
        temp -= cool
    pos -= pos.mean(axis=0)
    scale = np.abs(pos).max() or 1.0
    pos /= scale
    return {nd.trait: (float(x), float(y)) for nd, (x, y) in zip(nodes, pos)}


def node_sizes(network: RgNetwork) -> List[float]:
    """Marker diameters: h2 mapped linearly onto NODE_PX (0 .. max h2 shown); traits without a usable h2
    get MISSING_PX, or every node UNIFORM_PX when no trait has one."""
    values = [n.h2 if _usable_h2(n.h2) else None for n in network.nodes]
    usable = [v for v in values if v is not None]
    if not usable:
        return [UNIFORM_PX] * len(values)
    top = max(usable)
    lo, hi = NODE_PX
    return [MISSING_PX if v is None else lo + (hi - lo) * v / top for v in values]


def _fmt(x, spec: str) -> str:
    return format(x, spec) if _finite(x) else "NA"


def _edge_hover(e: Edge) -> str:
    return (f"<b>{e.a} ↔ {e.b}</b><br>rg = {_fmt(e.rg, '.3f')} ± {_fmt(e.se, '.3f')}"
            f"<br>P = {_fmt(e.p, '.2e')} · BH FDR = {_fmt(e.fdr, '.2e')}")


def _node_hover(n: Node) -> str:
    h2 = (f"h² = {n.h2:.3f}" + (f" ± {n.h2_se:.3f}" if n.h2_se is not None else "")) if n.h2 is not None \
        else "h² not run"
    strongest = f"{n.strongest[0]} (rg {n.strongest[1]:.2f})" if n.strongest else "none"
    return (f"<b>{n.trait}</b><br>{h2}<br>Edges shown: {n.degree}"
            f"<br>Mean |rg|: {_fmt(n.mean_abs_rg, '.2f')}<br>Strongest pair: {strongest}<br>Cluster {n.cluster}")


def build_rg_network_figure(network: RgNetwork, layout: str = "force", color_by: str = "cluster",
                            show_edge_labels: bool = False, positive_color: str = POSITIVE_COLOR,
                            negative_color: str = NEGATIVE_COLOR, seed: int = 42) -> go.Figure:
    """Plotly network figure; an annotated empty figure when no edge passes the filters."""
    if color_by not in COLOR_BY:
        raise ValueError(f"color_by must be one of {COLOR_BY}, not {color_by!r}")
    if not network.edges:
        fig = go.Figure()
        fig.add_annotation(text="No trait pairs pass the current filters", showarrow=False,
                           xref="paper", yref="paper", x=0.5, y=0.5)
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False)
        fig.update_layout(height=220, margin=dict(t=10, b=10, l=10, r=10),
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        return fig

    pos = layout_positions(network, layout, seed=seed)
    fig = go.Figure()

    # Edges: one line trace each (width and color per edge); the first of each sign carries the legend
    shown_legend = set()
    for e in sorted(network.edges, key=lambda e: abs(e.rg)):            # strongest drawn on top
        (x0, y0), (x1, y1) = pos[e.a], pos[e.b]
        color = positive_color if e.rg > 0 else negative_color
        width = EDGE_PX[0] + (EDGE_PX[1] - EDGE_PX[0]) * min(abs(e.rg), 1.0)
        fig.add_trace(go.Scatter(
            x=[x0, x1], y=[y0, y1], mode="lines", line=dict(color=color, width=width), opacity=0.8,
            hoverinfo="skip", name="Positive rg" if e.rg > 0 else "Negative rg", legendgroup=e.sign,
            showlegend=e.sign not in shown_legend, meta="edge",
        ))
        shown_legend.add(e.sign)

    # Invisible midpoint markers: Plotly lines have no per-segment hover, so tooltips live here
    mids = [((pos[e.a][0] + pos[e.b][0]) / 2, (pos[e.a][1] + pos[e.b][1]) / 2) for e in network.edges]
    fig.add_trace(go.Scatter(
        x=[m[0] for m in mids], y=[m[1] for m in mids],
        mode="markers+text" if show_edge_labels else "markers",
        marker=dict(size=14, color="rgba(0,0,0,0)"),
        text=[f"{e.rg:.2f}" for e in network.edges] if show_edge_labels else None,
        textfont=dict(size=10), customdata=[_edge_hover(e) for e in network.edges],
        hovertemplate="%{customdata}<extra></extra>", name="Edge info", showlegend=False, meta="edge_hover",
    ))

    # Nodes
    nodes = network.nodes
    marker = dict(size=node_sizes(network), line=dict(width=1.5, color="rgba(255,255,255,0.85)"), opacity=0.95)
    if color_by == "cluster":
        marker["color"] = [CLUSTER_COLORS[(n.cluster - 1) % len(CLUSTER_COLORS)] for n in nodes]
    elif color_by == "degree":
        marker.update(color=[n.degree for n in nodes], colorscale="Viridis", showscale=True,
                      colorbar=dict(title="Edges", thickness=12, len=0.6))
    else:
        h2_values = [n.h2 if n.h2 is not None else np.nan for n in nodes]
        marker.update(color=h2_values, colorscale="Viridis", showscale=True,
                      colorbar=dict(title="h²", thickness=12, len=0.6))
    fig.add_trace(go.Scatter(
        x=[pos[n.trait][0] for n in nodes], y=[pos[n.trait][1] for n in nodes], mode="markers+text",
        marker=marker, text=[n.trait for n in nodes],
        textposition=["top center" if pos[n.trait][1] >= 0 else "bottom center" for n in nodes],
        textfont=dict(size=12), customdata=[_node_hover(n) for n in nodes],
        hovertemplate="%{customdata}<extra></extra>", name="Traits", showlegend=False, meta="nodes",
    ))

    pad = 0.35
    fig.update_xaxes(visible=False, showgrid=False, zeroline=False, range=[-1 - pad, 1 + pad])
    fig.update_yaxes(visible=False, showgrid=False, zeroline=False, range=[-1 - pad, 1 + pad],
                     scaleanchor="x", scaleratio=1)
    fig.update_layout(
        height=min(520 + 12 * len(nodes), 820), margin=dict(t=30, b=10, l=10, r=10), hovermode="closest",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", hoverlabel=dict(align="left"),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0),
    )
    return fig
