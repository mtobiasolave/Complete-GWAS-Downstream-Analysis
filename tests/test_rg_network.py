"""Tests for the genetic correlation network (scripts/rg_network.py, Network Graph mode of app.py).

Run from the repository root:
    python -m unittest discover -s tests
"""

import math
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from rg_network import (  # noqa: E402
    MISSING_PX,
    NODE_PX,
    UNIFORM_PX,
    build_rg_network,
    build_rg_network_figure,
    layout_positions,
    node_sizes,
)

COLUMNS = ["Trait 1", "Trait 2", "rg", "SE", "P-value", "FDR"]


def frame(*rows):
    return pd.DataFrame(list(rows), columns=COLUMNS)


# A-B strong positive, A-C moderate negative, B-C weak, D-E strong positive (second component), F isolated
RG = frame(
    ("A", "B", 0.80, 0.05, 1e-10, 1e-9),
    ("A", "C", -0.45, 0.08, 1e-5, 1e-4),
    ("B", "C", 0.10, 0.07, 0.15, 0.30),
    ("D", "E", 0.60, 0.06, 1e-8, 1e-7),
    ("C", "D", 0.30, 0.09, 0.01, 0.03),
    ("A", "F", 0.05, 0.10, 0.60, 0.70),
)
TRAITS = ["A", "B", "C", "D", "E", "F"]


def edge_keys(net):
    return {(e.a, e.b) for e in net.edges}


class EdgeTest(unittest.TestCase):
    def test_dedup_self_loops_and_non_finite(self):
        rg = frame(
            ("A", "B", 0.5, 0.05, 1e-4, 1e-3),
            ("B", "A", 0.5, 0.05, 1e-6, 1e-5),      # same pair reversed, more significant: kept
            ("A", "A", 1.0, 0.0, 0.0, 0.0),          # self-pair
            ("A", "C", math.nan, math.nan, math.nan, math.nan),
            ("B", "C", math.inf, 0.1, 1e-3, 1e-3),
            ("C", "Z", 0.9, 0.05, 1e-9, 1e-9),       # Z not among the traits
        )
        net = build_rg_network(rg, ["A", "B", "C"], significance="all", min_abs_rg=0, hide_isolated=False)
        self.assertEqual(edge_keys(net), {("A", "B")})
        self.assertEqual(net.edges[0].p, 1e-6)
        self.assertEqual(net.traits, ["A", "B", "C"])

    def test_significance_filters(self):
        fdr = build_rg_network(RG, TRAITS, significance="fdr", alpha=0.05, min_abs_rg=0)
        self.assertEqual(edge_keys(fdr), {("A", "B"), ("A", "C"), ("D", "E"), ("C", "D")})
        p = build_rg_network(RG, TRAITS, significance="p", alpha=0.2, min_abs_rg=0)
        self.assertEqual(edge_keys(p), {("A", "B"), ("A", "C"), ("B", "C"), ("D", "E"), ("C", "D")})
        everything = build_rg_network(RG, TRAITS, significance="all", min_abs_rg=0)
        self.assertEqual(len(everything.edges), 6)

    def test_nan_fdr_fails_significance_but_passes_all(self):
        rg = frame(("A", "B", 0.5, 0.05, math.nan, math.nan))
        self.assertEqual(build_rg_network(rg, ["A", "B"], significance="fdr", min_abs_rg=0).edges, [])
        self.assertEqual(len(build_rg_network(rg, ["A", "B"], significance="all", min_abs_rg=0).edges), 1)

    def test_min_abs_rg_and_sign(self):
        strong = build_rg_network(RG, TRAITS, significance="all", min_abs_rg=0.5)
        self.assertEqual(edge_keys(strong), {("A", "B"), ("D", "E")})
        pos = build_rg_network(RG, TRAITS, significance="all", min_abs_rg=0, sign="positive")
        self.assertTrue(all(e.rg > 0 for e in pos.edges))
        neg = build_rg_network(RG, TRAITS, significance="all", min_abs_rg=0, sign="negative")
        self.assertEqual(edge_keys(neg), {("A", "C")})
        self.assertEqual(neg.counts(), {"traits": 2, "edges": 1, "positive": 0, "negative": 1})

    def test_hide_isolated(self):
        hidden = build_rg_network(RG, TRAITS, significance="fdr", min_abs_rg=0.2, hide_isolated=True)
        self.assertEqual(hidden.hidden, ["F"])
        self.assertNotIn("F", hidden.traits)
        shown = build_rg_network(RG, TRAITS, significance="fdr", min_abs_rg=0.2, hide_isolated=False)
        self.assertIn("F", shown.traits)
        self.assertEqual(shown.hidden, [])

    def test_bad_arguments(self):
        with self.assertRaises(ValueError):
            build_rg_network(RG, significance="q")
        with self.assertRaises(ValueError):
            build_rg_network(RG, sign="up")


class NodeTest(unittest.TestCase):
    def setUp(self):
        self.net = build_rg_network(RG, TRAITS, significance="fdr", min_abs_rg=0.2, hide_isolated=False)
        self.by = {n.trait: n for n in self.net.nodes}

    def test_degree_mean_and_strongest(self):
        a = self.by["A"]
        self.assertEqual(a.degree, 2)
        self.assertAlmostEqual(a.mean_abs_rg, (0.80 + 0.45) / 2)
        self.assertEqual(a.strongest, ("B", 0.80))
        self.assertEqual(self.by["F"].degree, 0)
        self.assertIsNone(self.by["F"].strongest)

    def test_clusters_deterministic_and_component_aware(self):
        again = build_rg_network(RG, TRAITS, significance="fdr", min_abs_rg=0.2, hide_isolated=False)
        self.assertEqual([n.cluster for n in self.net.nodes], [n.cluster for n in again.nodes])
        # A-B is the strongest link and D-E a separate strong pair: they are never merged
        self.assertEqual(self.by["A"].cluster, self.by["B"].cluster)
        self.assertEqual(self.by["D"].cluster, self.by["E"].cluster)
        self.assertNotEqual(self.by["A"].cluster, self.by["F"].cluster)
        self.assertEqual(min(n.cluster for n in self.net.nodes), 1)

    def test_strongest_tie_breaks_by_name(self):
        rg = frame(("A", "C", 0.5, 0.1, 1e-3, 1e-3), ("A", "B", -0.5, 0.1, 1e-3, 1e-3))
        net = build_rg_network(rg, significance="all", min_abs_rg=0)
        self.assertEqual({n.trait: n for n in net.nodes}["A"].strongest, ("B", -0.5))

    def test_node_sizes_complete_partial_missing_h2(self):
        full = build_rg_network(RG, TRAITS, {"A": (0.2, 0.02), "B": (0.1, 0.01), "C": (0.05, 0.01),
                                             "D": (0.2, 0.02), "E": (0.15, 0.02)},
                                significance="fdr", min_abs_rg=0.2)
        sizes = dict(zip(full.traits, node_sizes(full)))
        self.assertEqual(sizes["A"], NODE_PX[1])
        self.assertAlmostEqual(sizes["B"], NODE_PX[0] + (NODE_PX[1] - NODE_PX[0]) * 0.5)
        partial = build_rg_network(RG, TRAITS, {"A": (0.2, 0.02), "B": (-0.01, 0.02), "C": (math.nan, None)},
                                   significance="fdr", min_abs_rg=0.2)
        sizes = dict(zip(partial.traits, node_sizes(partial)))
        self.assertEqual(sizes["A"], NODE_PX[1])
        self.assertEqual(sizes["B"], MISSING_PX)          # negative h2 is not usable for size
        self.assertEqual(sizes["C"], MISSING_PX)          # NA
        self.assertEqual(sizes["D"], MISSING_PX)          # not run
        self.assertEqual(partial.n_with_h2, 1)
        none = build_rg_network(RG, TRAITS, None, significance="fdr", min_abs_rg=0.2)
        self.assertEqual(set(node_sizes(none)), {UNIFORM_PX})
        self.assertEqual(none.n_with_h2, 0)


class LayoutTest(unittest.TestCase):
    def nets(self):
        yield build_rg_network(RG, TRAITS, significance="fdr", min_abs_rg=0.2, hide_isolated=False)  # disconnected
        yield build_rg_network(frame(("A", "B", 0.7, 0.05, 1e-6, 1e-6)), significance="all", min_abs_rg=0)  # 1 edge

    def test_reproducible_and_bounded(self):
        for net in self.nets():
            for method in ("force", "circular"):
                first, second = layout_positions(net, method), layout_positions(net, method)
                self.assertEqual(first, second, method)
                self.assertEqual(set(first), set(net.traits))
                for x, y in first.values():
                    self.assertLessEqual(abs(x), 1.0 + 1e-9)
                    self.assertLessEqual(abs(y), 1.0 + 1e-9)
                    self.assertTrue(math.isfinite(x) and math.isfinite(y))

    def test_strong_edges_pull_traits_together(self):
        net = build_rg_network(RG, TRAITS, significance="all", min_abs_rg=0, hide_isolated=False)
        pos = layout_positions(net, "force")
        dist = lambda a, b: math.dist(pos[a], pos[b])  # noqa: E731
        self.assertLess(dist("A", "B"), dist("B", "F"))

    def test_trivial_sizes(self):
        empty = build_rg_network(frame(), [], significance="all")
        self.assertEqual(layout_positions(empty), {})
        single = build_rg_network(frame(), ["A"], significance="all", hide_isolated=False)
        self.assertEqual(layout_positions(single), {"A": (0.0, 0.0)})


class FigureTest(unittest.TestCase):
    def test_trace_structure_and_hover(self):
        net = build_rg_network(RG, TRAITS, {"A": (0.2, 0.02)}, significance="fdr", min_abs_rg=0.2)
        fig = build_rg_network_figure(net)
        metas = [t.meta for t in fig.data]
        self.assertEqual(metas.count("edge"), len(net.edges))
        self.assertEqual(metas.count("edge_hover"), 1)
        self.assertEqual(metas.count("nodes"), 1)
        edge_hover = fig.data[metas.index("edge_hover")]
        self.assertEqual(len(edge_hover.x), len(net.edges))
        self.assertTrue(any("A ↔ B" in h and "rg = 0.800 ± 0.050" in h for h in edge_hover.customdata))
        self.assertIsNone(edge_hover.text)                       # edge labels off by default
        nodes = fig.data[metas.index("nodes")]
        self.assertEqual(list(nodes.text), net.traits)
        hover = dict(zip(net.traits, nodes.customdata))
        self.assertIn("h² = 0.200 ± 0.020", hover["A"])
        self.assertIn("h² not run", hover["B"])
        # legend: one entry per sign present
        legend = [t.name for t in fig.data if t.showlegend]
        self.assertEqual(sorted(legend), ["Negative rg", "Positive rg"])
        widths = {t.line.width for t in fig.data if t.meta == "edge"}
        self.assertTrue(all(1.2 <= w <= 6.0 for w in widths))

    def test_edge_labels_and_color_modes(self):
        net = build_rg_network(RG, TRAITS, {"A": (0.2, 0.02)}, significance="fdr", min_abs_rg=0.2)
        fig = build_rg_network_figure(net, layout="circular", color_by="degree", show_edge_labels=True)
        hover = next(t for t in fig.data if t.meta == "edge_hover")
        self.assertEqual(len(hover.text), len(net.edges))
        nodes = next(t for t in fig.data if t.meta == "nodes")
        self.assertEqual(list(nodes.marker.color), [n.degree for n in net.nodes])
        h2_fig = build_rg_network_figure(net, color_by="h2")
        colors = next(t for t in h2_fig.data if t.meta == "nodes").marker.color
        self.assertAlmostEqual(colors[0], 0.2)
        self.assertTrue(math.isnan(colors[1]))
        with self.assertRaises(ValueError):
            build_rg_network_figure(net, color_by="size")

    def test_empty_network_figure(self):
        for net in (build_rg_network(RG, TRAITS, significance="fdr", min_abs_rg=0.99),
                    build_rg_network(frame(), [], significance="all")):
            fig = build_rg_network_figure(net)
            self.assertEqual(len(fig.data), 0)
            self.assertIn("No trait pairs", fig.layout.annotations[0].text)


if __name__ == "__main__":
    unittest.main()
