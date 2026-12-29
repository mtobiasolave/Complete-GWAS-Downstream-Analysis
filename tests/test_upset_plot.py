"""Tests for the cross-trait UpSet helper (scripts/upset_plot.py, Step 2 tabs of app.py).

Run from the repository root:
    python -m unittest discover -s tests
"""

import math
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from upset_plot import (  # noqa: E402
    clean_items,
    compute_upset,
    trait_item_sets,
    upset_figure,
)

# A: s1 s2 s3 s4 s5   B: s2 s3 s4 s6   C: s3 s4 s7   (s8 nowhere)
SETS = {
    "A": {"s1", "s2", "s3", "s4", "s5"},
    "B": {"s2", "s3", "s4", "s6"},
    "C": {"s3", "s4", "s7"},
}


def buckets(data):
    return {x.traits: x.items for x in data.intersections}


class CleaningTest(unittest.TestCase):
    def test_missing_tokens_dropped(self):
        for value in (None, float("nan"), pd.NA, "", "  ", "NA", "na", "nan", "None", "<NA>", "-"):
            self.assertEqual(clean_items(value), set(), repr(value))

    def test_multi_gene_cells_split_and_stripped(self):
        self.assertEqual(clean_items("GNL3, PBRM1 ;SNORD19,,NA, "), {"GNL3", "PBRM1", "SNORD19"})
        self.assertEqual(clean_items(["A, B", None, "NA", "C"]), {"A", "B", "C"})

    def test_trait_item_sets_union_per_trait_and_restriction(self):
        rows = [
            (["T1", "T2"], "G1, G2"),
            (["T2"], "G2; G3"),
            (["T1", "T3"], "NA"),        # unannotated SNP: contributes nothing
            (["T3"], "G4"),
        ]
        self.assertEqual(trait_item_sets(rows), {"T1": {"G1", "G2"}, "T2": {"G1", "G2", "G3"}, "T3": {"G4"}})
        restricted = trait_item_sets(rows, ["T2", "T4"])
        self.assertEqual(restricted, {"T2": {"G1", "G2", "G3"}, "T4": set()})


class PartitionTest(unittest.TestCase):
    def test_exclusive_partition_no_double_counting(self):
        data = compute_upset(SETS, min_degree=1, top_n=None)
        got = buckets(data)
        self.assertEqual(got[("A", "B", "C")], ["s3", "s4"])
        self.assertEqual(got[("A", "B")], ["s2"])
        self.assertEqual(got[("A",)], ["s1", "s5"])
        self.assertEqual(got[("B",)], ["s6"])
        self.assertEqual(got[("C",)], ["s7"])
        self.assertNotIn(("A", "C"), got)              # s3/s4 are in A∩B∩C only, not also in A∩C
        all_items = [i for items in got.values() for i in items]
        self.assertEqual(len(all_items), len(set(all_items)))
        self.assertEqual(sum(x.size for x in data.intersections), data.n_items)
        self.assertEqual(data.n_items, 7)

    def test_totals_and_row_order(self):
        data = compute_upset(SETS)
        self.assertEqual(data.totals, {"A": 5, "B": 4, "C": 3})
        self.assertEqual(data.traits, ["A", "B", "C"])
        tie = compute_upset({"Z": {"x"}, "Y": {"y"}, "X": {"x", "y"}})
        self.assertEqual(tie.traits, ["X", "Y", "Z"])   # total descending, then name

    def test_min_degree(self):
        self.assertEqual(len(compute_upset(SETS, min_degree=1, top_n=None).intersections), 5)
        two = compute_upset(SETS, min_degree=2, top_n=None)
        self.assertEqual(set(buckets(two)), {("A", "B", "C"), ("A", "B")})
        self.assertEqual(two.n_matching, 2)
        self.assertEqual(compute_upset(SETS, min_degree=4).intersections, [])
        self.assertEqual(compute_upset(SETS, min_degree=0, top_n=None).n_matching, 5)   # < 1 behaves as 1


class SortingTest(unittest.TestCase):
    def setUp(self):
        # A∩B: 3 items · A: 3 items · A∩B∩C: 1 item · C: 1 item · B∩C: 1 item
        self.sets = {
            "A": {"ab1", "ab2", "ab3", "a1", "a2", "a3", "abc"},
            "B": {"ab1", "ab2", "ab3", "abc", "bc"},
            "C": {"abc", "c1", "bc"},
        }

    def test_sort_by_size_with_tie_breaks(self):
        order = [x.traits for x in compute_upset(self.sets, min_degree=1, sort_by="size", top_n=None).intersections]
        # size 3: A∩B (degree 2) before A; size 1: degree 3, then B∩C, then C
        self.assertEqual(order, [("A", "B"), ("A",), ("A", "B", "C"), ("B", "C"), ("C",)])

    def test_sort_by_degree_with_tie_breaks(self):
        order = [x.traits for x in compute_upset(self.sets, min_degree=1, sort_by="degree", top_n=None).intersections]
        self.assertEqual(order, [("A", "B", "C"), ("A", "B"), ("B", "C"), ("A",), ("C",)])

    def test_top_n_slicing(self):
        data = compute_upset(self.sets, min_degree=1, sort_by="size", top_n=2)
        self.assertEqual([x.traits for x in data.intersections], [("A", "B"), ("A",)])
        self.assertEqual(data.n_matching, 5)
        self.assertTrue(data.truncated)
        self.assertFalse(compute_upset(self.sets, min_degree=1, top_n=0).truncated)   # 0 keeps all

    def test_deterministic(self):
        runs = {tuple(x.traits for x in compute_upset(self.sets, min_degree=1).intersections) for _ in range(5)}
        self.assertEqual(len(runs), 1)

    def test_bad_sort(self):
        with self.assertRaises(ValueError):
            compute_upset(self.sets, sort_by="name")


class EdgeCaseTest(unittest.TestCase):
    def test_fewer_than_two_traits(self):
        self.assertEqual(compute_upset({"A": {"x", "y"}}).intersections, [])
        one = compute_upset({"A": {"x", "y"}}, min_degree=1)
        self.assertEqual(buckets(one), {("A",): ["x", "y"]})
        self.assertEqual(compute_upset({}).intersections, [])

    def test_empty_traits_reported_not_plotted(self):
        data = compute_upset({"A": {"x"}, "B": {"x"}, "C": set()})
        self.assertEqual(data.traits, ["A", "B"])
        self.assertEqual(data.empty_traits, ["C"])


class FigureTest(unittest.TestCase):
    def traces(self, fig):
        return {t.name: t for t in fig.data}

    def test_trace_structure(self):
        data = compute_upset(SETS, min_degree=1, top_n=None)
        fig = upset_figure(data, "SNPs")
        t = self.traces(fig)
        self.assertEqual(set(t), {"Intersection size", "Inactive", "Connector", "Active", "Trait total"})
        n_cols, n_rows = len(data.intersections), len(data.traits)
        self.assertEqual(list(t["Intersection size"].y), [x.size for x in data.intersections])
        self.assertEqual(list(t["Trait total"].x), [5, 4, 3])
        n_active = sum(x.degree for x in data.intersections)
        self.assertEqual(len(t["Active"].x), n_active)
        self.assertEqual(len(t["Inactive"].x), n_cols * n_rows - n_active)
        # one connector segment (x, x, None) per intersection with degree > 1
        n_multi = sum(x.degree > 1 for x in data.intersections)
        self.assertEqual(len(t["Connector"].x), 3 * n_multi)
        abc = [x.traits for x in data.intersections].index(("A", "B", "C"))
        hover = t["Intersection size"].customdata[abc]
        self.assertIn("A ∩ B ∩ C", hover)
        self.assertIn("Degree: 3 traits", hover)
        self.assertIn("2 SNPs", hover)
        self.assertIn("s3, s4", hover)
        # trait labels on the totals axis, in row order
        self.assertEqual(list(fig.layout.yaxis2.ticktext), ["A", "B", "C"])

    def test_degree_one_single_dot_no_connector(self):
        data = compute_upset({"A": {"x"}, "B": {"y"}}, min_degree=1)
        t = self.traces(upset_figure(data))
        self.assertEqual(len(t["Active"].x), 2)
        self.assertEqual(len(t["Connector"].x), 0)

    def test_hover_preview_truncated(self):
        sets = {"A": {f"rs{i:03d}" for i in range(15)}, "B": {f"rs{i:03d}" for i in range(15)}}
        hover = upset_figure(compute_upset(sets)).data[0].customdata[0]
        self.assertIn("rs000, rs001", hover)
        self.assertIn("… and 7 more", hover)
        self.assertNotIn("rs014", hover)

    def test_height_scales_with_traits(self):
        small = upset_figure(compute_upset({"A": {"x"}, "B": {"x"}}))
        many = {f"Trait{i:02d}": {"x", f"u{i}"} for i in range(21)}
        large = upset_figure(compute_upset(many))
        self.assertGreater(large.layout.height, small.layout.height)
        self.assertGreater(large.layout.margin.l, 20)

    def test_empty_input_returns_annotated_figure(self):
        for data in (compute_upset({}), compute_upset(SETS, min_degree=9)):
            fig = upset_figure(data, "genes")
            self.assertEqual(len(fig.data), 0)
            self.assertIn("No intersections of genes", fig.layout.annotations[0].text)

    def test_unannotated_cells_never_become_items(self):
        rows = [(["A", "B"], "G1, NA"), (["A"], math.nan), (["B"], ""), (["A", "B"], None)]
        fig = upset_figure(compute_upset(trait_item_sets(rows), min_degree=1), "genes")
        text = " ".join(map(str, fig.data[0].customdata)) + " " + " ".join(fig.layout.yaxis2.ticktext)
        self.assertIn("G1", text)
        self.assertNotIn("nan", text.lower())
        self.assertNotIn("NA,", text)


if __name__ == "__main__":
    unittest.main()
