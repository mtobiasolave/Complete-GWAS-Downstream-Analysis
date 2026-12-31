"""Dashboard navigation model: 5 main tabs, step headers, legacy tab labels, view-pill guard, footer targets."""
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import dashboard_nav as nav  # noqa: E402

EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿]")

OLD_8_TABS = ["1 · Pipeline", "2 · DNA Methylation", "2 · RNA Methylation", "2 · Multi-Omics Overlap",
              "2 · Candidate Explorer", "3 · Munge Sumstats", "4 · Heritability (h²)", "4 · Genetic Correlations (rg)"]
OLD_EMOJI_TABS = ["1 · 🚀 Pipeline", "2 · 🧬 DNA Methylation", "2 · 🔬 RNA Methylation", "2 · 🔗 Multi-Omics Overlap",
                  "2 · 🎯 Candidate Explorer", "3 · 🧹 Munge Sumstats", "4 · 🌱 Heritability (h²)",
                  "4 · 📊 Genetic Correlations (rg)"]
EXPECTED = [  # same order as both legacy lists
    (nav.TAB_PIPELINE, None), (nav.TAB_METHYLATION, nav.VIEW_DNA), (nav.TAB_METHYLATION, nav.VIEW_RNA),
    (nav.TAB_METHYLATION, nav.VIEW_MULTI), (nav.TAB_CANDIDATE, None), (nav.TAB_MUNGE, None),
    (nav.TAB_LDSC, nav.VIEW_H2), (nav.TAB_LDSC, nav.VIEW_RG),
]


class TabsTest(unittest.TestCase):
    def test_five_numbered_emoji_free_tabs(self):
        self.assertEqual(nav.MAIN_TABS, [
            "1 · Pipeline", "2 · DNA / RNA Methylation", "3 · Candidate Explorer", "4 · Munge Sumstats",
            "5 · Heritability & Genetic Correlations",
        ])
        for i, tab in enumerate(nav.MAIN_TABS, 1):
            self.assertTrue(tab.startswith(f"{i} · "))
            self.assertIsNone(EMOJI.search(tab), tab)
        self.assertEqual([tab for _, _, tab in nav.ROADMAP], nav.MAIN_TABS)
        self.assertEqual([step for step, _, _ in nav.ROADMAP], [1, 2, 3, 4, 5])

    def test_views(self):
        self.assertEqual(nav.TAB_VIEWS[nav.TAB_METHYLATION], ["DNA Methylation", "RNA Methylation", "Multi-Omics Overlap"])
        self.assertEqual(nav.TAB_VIEWS[nav.TAB_LDSC], ["Heritability (h²)", "Genetic Correlations (rg)"])
        self.assertEqual(set(nav.VIEW_KEYS), set(nav.TAB_VIEWS))
        self.assertEqual(len(set(nav.VIEW_KEYS.values())), 2)

    def test_step_headers(self):
        self.assertEqual([nav.step_header_text(t) for t in nav.MAIN_TABS], [
            "Step 1 of 5 · Pipeline",
            "Step 2 of 5 · DNA / RNA Methylation",
            "Step 3 of 5 · Candidate Explorer",
            "Step 4 of 5 · Munge Sumstats",
            "Step 5 of 5 · Heritability & Genetic Correlations",
        ])
        self.assertEqual(nav.tab_name(nav.TAB_METHYLATION), "DNA / RNA Methylation")   # split on the first " · " only


class LegacyTest(unittest.TestCase):
    def test_previous_eight_emoji_free_tabs(self):
        self.assertEqual([nav.resolve_tab(t) for t in OLD_8_TABS], EXPECTED)

    def test_legacy_emoji_tabs(self):
        self.assertEqual([nav.resolve_tab(t) for t in OLD_EMOJI_TABS], EXPECTED)

    def test_current_and_unknown_labels(self):
        for tab in nav.MAIN_TABS:
            self.assertEqual(nav.resolve_tab(tab), (tab, None))
        self.assertEqual(nav.resolve_tab("📊 Genetic Correlation"), (nav.TAB_LDSC, nav.VIEW_RG))   # pre-roadmap label
        self.assertEqual(nav.resolve_tab("🔬 RNA Methylation"), (nav.TAB_METHYLATION, nav.VIEW_RNA))
        for junk in ("", None, "9 · Something else"):
            self.assertEqual(nav.resolve_tab(junk), (nav.TAB_PIPELINE, None))

    def test_every_legacy_view_is_a_pill_of_its_tab(self):
        for tab, view in nav.LEGACY_TABS.values():
            self.assertIn(tab, nav.MAIN_TABS)
            if view is not None:
                self.assertIn(view, nav.TAB_VIEWS[tab])


class PillGuardTest(unittest.TestCase):
    views = nav.TAB_VIEWS[nav.TAB_METHYLATION]

    def test_valid_value_kept(self):
        self.assertEqual(nav.valid_view(nav.VIEW_RNA, nav.VIEW_DNA, self.views), nav.VIEW_RNA)

    def test_deselection_falls_back_to_last_then_default(self):
        self.assertEqual(nav.valid_view(None, nav.VIEW_MULTI, self.views), nav.VIEW_MULTI)
        self.assertEqual(nav.valid_view(None, None, self.views), nav.VIEW_DNA)
        self.assertEqual(nav.valid_view([], None, self.views), nav.VIEW_DNA)

    def test_stale_values_fall_back(self):
        self.assertEqual(nav.valid_view("2 · RNA Methylation", nav.VIEW_RNA, self.views), nav.VIEW_RNA)
        self.assertEqual(nav.valid_view("gone", "also gone", self.views), nav.VIEW_DNA)
        self.assertEqual(nav.valid_view(None, nav.VIEW_RG, nav.TAB_VIEWS[nav.TAB_LDSC]), nav.VIEW_RG)
        self.assertEqual(nav.valid_view(None, nav.VIEW_DNA, nav.TAB_VIEWS[nav.TAB_LDSC]), nav.VIEW_H2)


class FooterTest(unittest.TestCase):
    def test_next_targets(self):
        step3 = (3, "Candidate Explorer", nav.TAB_CANDIDATE)
        self.assertEqual(nav.next_targets(nav.TAB_PIPELINE), (None, (2, "DNA / RNA Methylation", nav.TAB_METHYLATION)))
        self.assertEqual(nav.next_targets(nav.TAB_METHYLATION, nav.VIEW_DNA), (nav.VIEW_RNA, step3))
        self.assertEqual(nav.next_targets(nav.TAB_METHYLATION, nav.VIEW_RNA), (nav.VIEW_MULTI, step3))
        self.assertEqual(nav.next_targets(nav.TAB_METHYLATION, nav.VIEW_MULTI), (None, step3))
        self.assertEqual(nav.next_targets(nav.TAB_CANDIDATE), (None, (4, "Munge Sumstats", nav.TAB_MUNGE)))
        self.assertEqual(nav.next_targets(nav.TAB_MUNGE)[1][2], nav.TAB_LDSC)
        self.assertEqual(nav.next_targets(nav.TAB_LDSC, nav.VIEW_H2), (nav.VIEW_RG, None))
        self.assertEqual(nav.next_targets(nav.TAB_LDSC, nav.VIEW_RG), (None, None))


if __name__ == "__main__":
    unittest.main()
