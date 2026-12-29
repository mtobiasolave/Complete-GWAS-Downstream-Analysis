"""Lower-triangular layout of the All-vs-All genetic correlation matrix (Genetic Correlation tab of app.py).

Each unordered pair is shown once. With traits sorted alphabetically and the y axis reversed (row 0 at
the top), a pair (A, B) with A < B sits at row B, column A: strictly below the diagonal. The diagonal
carries no value (a trait's rg with itself is not estimated), so the first row and the last column,
which would hold only diagonal or upper-triangle cells, are dropped:
rows = traits[1:], columns = traits[:-1]. Masked (upper-triangle) cells get z = NaN, no text and no
hover text, so they render blank and show no tooltip.
"""

from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd

NOT_COMPUTED = "Not computed yet"


@dataclass
class RgMatrix:
    rows: List[str]          # y-axis labels, top to bottom (traits[1:])
    cols: List[str]          # x-axis labels, left to right (traits[:-1])
    z: np.ndarray            # rg; NaN for masked cells and pairs without an estimate
    text: np.ndarray         # cell label: "0.34*", "NA" or "" (masked / not computed)
    hover: np.ndarray        # tooltip HTML; "" on masked cells

    @property
    def mask(self) -> np.ndarray:
        """True on masked (upper-triangle) cells."""
        m = len(self.rows)
        return np.triu(np.ones((m, m), dtype=bool), k=1)

    @property
    def gaps(self) -> np.ndarray:
        """True on lower-triangle cells without an rg (not computed, or LDSC gave NA). The heatmap draws
        these as a transparent overlay so they keep their tooltip while the masked half shows none."""
        return ~self.mask & np.isnan(self.z)


def lower_triangle(view: pd.DataFrame, traits: list, alpha: float) -> RgMatrix:
    """Lower-triangular rg matrix of `traits` from the pairs in `view` (Trait 1/2, rg, SE, Z, P-value, FDR, Note).

    Cell (i, j) holds the pair (rows[i], cols[j]) when j <= i; cells with j > i are masked.
    """
    traits = sorted(traits)
    if len(traits) < 2:
        empty = np.empty((0, 0))
        return RgMatrix([], [], empty, empty.astype(object), empty.astype(object))
    rows, cols = traits[1:], traits[:-1]
    m = len(rows)
    pos = {t: i for i, t in enumerate(traits)}

    z = np.full((m, m), np.nan)
    text = np.full((m, m), "", dtype=object)
    hover = np.full((m, m), "", dtype=object)
    for i in range(m):
        for j in range(i + 1):
            hover[i, j] = f"{rows[i]} × {cols[j]}<br>{NOT_COMPUTED}"

    for row in view.to_dict("records"):
        t1, t2 = row["Trait 1"], row["Trait 2"]
        if t1 not in pos or t2 not in pos or t1 == t2:
            continue
        lo, hi = sorted((pos[t1], pos[t2]))
        i, j = hi - 1, lo                     # row = later trait (traits[hi] = rows[hi - 1]), column = earlier
        if pd.isna(row["rg"]):
            text[i, j] = "NA"
            hover[i, j] = f"{t1} × {t2}<br>rg not estimated: {row['Note']}"
        else:
            text[i, j] = f"{row['rg']:.2f}" + ("*" if row["FDR"] < alpha else "")
            hover[i, j] = (
                f"{t1} × {t2}<br>rg = {row['rg']:.3f} (SE {row['SE']:.3f})"
                f"<br>Z = {row['Z']:.2f} · P = {row['P-value']:.2e} · FDR = {row['FDR']:.2e}"
            )
        z[i, j] = row["rg"]
    return RgMatrix(rows, cols, z, text, hover)
