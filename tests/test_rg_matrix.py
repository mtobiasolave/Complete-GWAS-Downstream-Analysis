"""Tests for the lower-triangular All-vs-All rg matrix helper (scripts/rg_matrix.py, Genetic Correlation tab).

Run from the repository root:
    python -m unittest discover -s tests
"""

import math
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from rg_matrix import NOT_COMPUTED, lower_triangle  # noqa: E402

COLUMNS = ["Trait 1", "Trait 2", "rg", "SE", "Z", "P-value", "FDR", "Note"]


def pair(t1, t2, rg, fdr=0.01, note=""):
    se = 0.05
    z = rg / se if not pd.isna(rg) else math.nan
    return {"Trait 1": t1, "Trait 2": t2, "rg": rg, "SE": se, "Z": z, "P-value": fdr / 2, "FDR": fdr, "Note": note}


def view(*rows):
    return pd.DataFrame(list(rows), columns=COLUMNS)


class LowerTriangleTest(unittest.TestCase):
    def setUp(self):
        # Traits given unsorted, and pairs given in both orientations: placement must follow alphabetical order.
        self.traits = ["D", "B", "A", "C"]
        self.view = view(
            pair("A", "B", 0.50),
            pair("C", "A", -0.30, fdr=0.20),        # reversed orientation, not significant
            pair("B", "D", 0.90),
            pair("D", "C", 0.10, fdr=0.04),         # reversed orientation
        )
        self.mat = lower_triangle(self.view, self.traits, alpha=0.05)

    def test_axes_drop_diagonal_row_and_column(self):
        self.assertEqual(self.mat.rows, ["B", "C", "D"])
        self.assertEqual(self.mat.cols, ["A", "B", "C"])
        self.assertEqual(self.mat.z.shape, (3, 3))

    def test_upper_triangle_is_masked(self):
        mask = self.mat.mask
        np.testing.assert_array_equal(mask, np.triu(np.ones((3, 3), dtype=bool), k=1))
        self.assertTrue(np.isnan(self.mat.z[mask]).all())
        self.assertTrue(all(s == "" for s in self.mat.text[mask]))
        self.assertTrue(all(s == "" for s in self.mat.hover[mask]))

    def test_lower_triangle_values_at_sorted_positions(self):
        z = self.mat.z
        self.assertAlmostEqual(z[0, 0], 0.50)    # B × A
        self.assertAlmostEqual(z[1, 0], -0.30)   # C × A (given as C, A)
        self.assertAlmostEqual(z[2, 1], 0.90)    # D × B
        self.assertAlmostEqual(z[2, 2], 0.10)    # D × C (given as D, C)
        self.assertTrue(np.isnan(z[1, 1]))       # C × B: no pair in the view

    def test_text_stars_follow_alpha(self):
        text = self.mat.text
        self.assertEqual(text[0, 0], "0.50*")
        self.assertEqual(text[1, 0], "-0.30")    # FDR 0.20 >= 0.05
        self.assertEqual(text[2, 2], "0.10*")    # FDR 0.04 < 0.05

    def test_no_nan_strings_anywhere(self):
        for arr in (self.mat.text, self.mat.hover):
            self.assertFalse(any("nan" in s.lower() for s in arr.ravel()))

    def test_missing_pair_in_lower_triangle(self):
        self.assertEqual(self.mat.text[1, 1], "")
        self.assertEqual(self.mat.hover[1, 1], f"C × B<br>{NOT_COMPUTED}")
        self.assertTrue(self.mat.gaps[1, 1])
        # Exactly the two missing lower cells (C × B, D × A) are gaps; masked cells are never gaps.
        np.testing.assert_array_equal(np.argwhere(self.mat.gaps), [[1, 1], [2, 0]])
        self.assertFalse((self.mat.gaps & self.mat.mask).any())

    def test_hover_reports_statistics(self):
        hover = self.mat.hover[0, 0]
        self.assertIn("A × B", hover)
        self.assertIn("rg = 0.500 (SE 0.050)", hover)
        self.assertIn("FDR = 1.00e-02", hover)


class EdgeCaseTest(unittest.TestCase):
    def test_single_pair_two_traits(self):
        mat = lower_triangle(view(pair("Y", "X", 0.25)), ["Y", "X"], alpha=0.05)
        self.assertEqual((mat.rows, mat.cols), (["Y"], ["X"]))
        self.assertEqual(mat.z.shape, (1, 1))
        self.assertAlmostEqual(mat.z[0, 0], 0.25)
        self.assertEqual(mat.text[0, 0], "0.25*")
        self.assertFalse(mat.mask.any())
        self.assertFalse(mat.gaps.any())

    def test_na_rg_inside_lower_triangle(self):
        v = view(pair("A", "B", math.nan, note="h2 out of bounds"), pair("A", "C", 0.4), pair("B", "C", 0.2))
        mat = lower_triangle(v, ["A", "B", "C"], alpha=0.05)
        self.assertTrue(np.isnan(mat.z[0, 0]))
        self.assertEqual(mat.text[0, 0], "NA")
        self.assertEqual(mat.hover[0, 0], "A × B<br>rg not estimated: h2 out of bounds")
        self.assertTrue(mat.gaps[0, 0])
        self.assertEqual(int(mat.gaps.sum()), 1)

    def test_empty_view_all_lower_cells_not_computed(self):
        mat = lower_triangle(view(), ["A", "B", "C"], alpha=0.05)
        lower = ~mat.mask
        self.assertTrue(np.isnan(mat.z).all())
        self.assertTrue(all(s == "" for s in mat.text.ravel()))
        self.assertTrue(all(s.endswith(NOT_COMPUTED) for s in mat.hover[lower]))
        np.testing.assert_array_equal(mat.gaps, lower)

    def test_pairs_outside_selection_and_self_pairs_ignored(self):
        v = view(pair("A", "Z", 0.9), pair("A", "A", 1.0), pair("A", "B", 0.3))
        mat = lower_triangle(v, ["A", "B"], alpha=0.05)
        self.assertEqual(mat.z.shape, (1, 1))
        self.assertAlmostEqual(mat.z[0, 0], 0.3)

    def test_fewer_than_two_traits(self):
        for traits in ([], ["A"]):
            mat = lower_triangle(view(), traits, alpha=0.05)
            self.assertEqual((mat.rows, mat.cols), ([], []))
            self.assertEqual(mat.z.shape, (0, 0))
            self.assertEqual(mat.mask.shape, (0, 0))


if __name__ == "__main__":
    unittest.main()
