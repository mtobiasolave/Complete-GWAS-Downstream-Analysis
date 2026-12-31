"""Tests for scripts/candidate_explorer.py (Step 2 Candidate Explorer)."""

import os
import sys
import unittest

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

import candidate_explorer as ce  # noqa: E402

DNA = pd.DataFrame([
    # SNP, TRAITS_PRESENT, CONCORDANT, CONCORDANT_GENES, CPG_GENES_5KB, GTEX_BRAIN_GENES
    ("rs1", "A, B, C", True, "GNL3", "GNL3, PBRM1", "GNL3, ITIH4"),
    ("rs2", "A, B", False, "", "CTNND1", ""),
    ("rs3", "A", False, "NA", "", "NA"),                       # DNA SNP without genes
    ("rs4", "B, C", True, "C2ORF15", "C2ORF15, TSGA10", "C2orf15; LIPT1"),
    ("rs5", "C", False, "", "", "SND1"),
], columns=["SNP", "TRAITS_PRESENT", "CONCORDANT", "CONCORDANT_GENES", "CPG_GENES_5KB", "GTEX_BRAIN_GENES"])
RNA = pd.DataFrame([
    ("rs1", "A, D", "GNL3"),
    ("rs6", "B, D", "NCAM1, NA"),
    ("rs7", "A, B, D", "intergenic"),
    ("rs4", "C", "TSGA10|CCDC157"),
], columns=["SNP", "TRAITS_PRESENT", "GENES"])
TAGS = {"rs1", "rs3", "rs6"}   # rs6 is RNA only: not a DNA tag in the locus table


def table(traits=None, dna=DNA, rna=RNA):
    return ce.build_candidate_locus_table(dna, rna, traits, TAGS)


def row(df, rsid):
    return df.set_index("rsid").loc[rsid]


class CleaningTest(unittest.TestCase):
    def test_split_genes(self):
        self.assertEqual(ce.split_genes("A, B;C|D/E"), ["A", "B", "C", "D", "E"])
        self.assertEqual(ce.split_genes("NA, intergenic, , nan, NONE"), [])
        self.assertEqual(ce.split_genes("GNL3, gnl3, GNL3"), ["GNL3"])
        self.assertEqual(ce.split_genes(None), [])
        self.assertEqual(ce.split_genes(float("nan")), [])
        self.assertEqual(ce.split_genes(["X", "NA", "Y"]), ["X", "Y"])

    def test_merge_genes_case_insensitive(self):
        self.assertEqual(ce.merge_genes(["C2ORF15", "b1"], ["C2orf15", "A1"]), ["A1", "b1", "C2orf15"])


class LocusTableTest(unittest.TestCase):
    def test_both_layers(self):
        df = table()
        self.assertEqual(len(df), 7)
        self.assertEqual(df["rsid"].is_unique, True)
        r1 = row(df, "rs1")
        self.assertEqual(r1["layers"], ce.LAYER_BOTH)
        self.assertEqual((r1["trait_count"], r1["dna_trait_count"], r1["rna_trait_count"]), (4, 3, 2))
        self.assertEqual(r1["traits"], ["A", "B", "C", "D"])
        self.assertTrue(r1["is_tag_snp"] and r1["has_tss_gene"] and r1["has_eqtl_gene"])
        self.assertTrue(r1["tss_eqtl_concordant"] and r1["has_rna_gene"])
        self.assertEqual(r1["dna_genes"], ["GNL3", "ITIH4", "PBRM1"])
        self.assertEqual(r1["genes"], ["GNL3", "ITIH4", "PBRM1"])
        self.assertEqual(r1["evidence_categories"], [ce.EV_CONCORDANT, ce.EV_EQTL, ce.EV_TSS, ce.EV_RNA])
        # sorting: trait_count desc, multi-omics first, rsID
        self.assertEqual(df["rsid"].tolist()[:3], ["rs1", "rs7", "rs4"])
        self.assertTrue((df["trait_count"].diff().dropna() <= 0).all())

    def test_gene_cleaning_and_flags(self):
        df = table()
        r3 = row(df, "rs3")
        self.assertEqual((r3["genes"], r3["has_tss_gene"], r3["has_eqtl_gene"]), ([], False, False))
        self.assertFalse(r3["tss_eqtl_concordant"])
        self.assertEqual(r3["evidence_categories"], [ce.EV_DNA_UNMAPPED])
        r4 = row(df, "rs4")
        self.assertEqual(r4["dna_genes"], ["C2orf15", "LIPT1", "TSGA10"])     # case-merged, HGNC spelling
        self.assertEqual(r4["rna_genes"], ["CCDC157", "TSGA10"])
        self.assertEqual(r4["genes"], ["C2orf15", "CCDC157", "LIPT1", "TSGA10"])
        self.assertFalse(r4["is_tag_snp"])
        r6, r7 = row(df, "rs6"), row(df, "rs7")
        self.assertEqual(r6["genes"], ["NCAM1"])
        self.assertFalse(r6["is_tag_snp"])                                     # RNA-only SNP
        self.assertEqual((r7["genes"], r7["has_rna_gene"]), ([], False))       # 'intergenic' stripped
        self.assertEqual(r7["evidence_categories"], [ce.EV_RNA])

    def test_selected_traits(self):
        df = table(traits=["D"])
        self.assertEqual(sorted(df["rsid"]), ["rs1", "rs6", "rs7"])
        r1 = row(df, "rs1")
        self.assertEqual((r1["layers"], r1["trait_count"], r1["in_dna"]), (ce.LAYER_RNA, 1, False))
        self.assertFalse(r1["is_tag_snp"])
        self.assertTrue(table(traits=[]).empty)

    def test_single_layer_and_empty(self):
        dna_only = table(rna=None)
        self.assertEqual(sorted(dna_only["rsid"]), ["rs1", "rs2", "rs3", "rs4", "rs5"])
        self.assertTrue(dna_only["layers"].eq(ce.LAYER_DNA).all())
        rna_only = table(dna=pd.DataFrame(columns=DNA.columns))
        self.assertEqual(sorted(rna_only["rsid"]), ["rs1", "rs4", "rs6", "rs7"])
        self.assertTrue(rna_only["layers"].eq(ce.LAYER_RNA).all())
        self.assertFalse(rna_only["has_tss_gene"].any())
        empty = ce.build_candidate_locus_table(None, None)
        self.assertTrue(empty.empty)
        self.assertEqual(list(empty.columns), ce.LOCUS_COLUMNS)

    def test_trait_list_column(self):
        dna = DNA.assign(TRAIT_LIST=DNA["TRAITS_PRESENT"].str.split(", "))
        self.assertEqual(table(dna=dna)["rsid"].tolist(), table()["rsid"].tolist())


class FilterTest(unittest.TestCase):
    def setUp(self):
        self.df = table()

    def run_filter(self, **kw):
        out, steps, summary = ce.filter_candidates(self.df, **kw)
        return sorted(out["rsid"]), steps, summary

    def test_no_criteria(self):
        snps, steps, summary = self.run_filter()
        self.assertEqual(len(snps), 7)
        self.assertEqual(steps, [("All SNPs", 7, 10)])
        self.assertEqual(summary, "All SNPs (no criteria)")

    def test_individual_criteria(self):
        cases = {
            "layer_mode": ({"layer_mode": "both"}, ["rs1", "rs4"]),
            "dna_only": ({"layer_mode": "dna_only"}, ["rs2", "rs3", "rs5"]),
            "rna_only": ({"layer_mode": "rna_only"}, ["rs6", "rs7"]),
            "min_traits": ({"min_traits": 3}, ["rs1", "rs7"]),
            "required": ({"required_traits": ["A", "D"]}, ["rs1", "rs7"]),
            "tag": ({"require_tag_snp": True}, ["rs1", "rs3"]),
            "tss": ({"require_tss_gene": True}, ["rs1", "rs2", "rs4"]),
            "eqtl": ({"require_eqtl_gene": True}, ["rs1", "rs4", "rs5"]),
            "concordant": ({"require_tss_eqtl_concordant": True}, ["rs1", "rs4"]),
            "rna_gene": ({"require_rna_gene": True}, ["rs1", "rs4", "rs6"]),
            "query_gene": ({"gene_query": "ncam"}, ["rs6"]),
            "query_rsid": ({"gene_query": "RS7"}, ["rs7"]),
            "query_case_merged": ({"gene_query": "c2orf"}, ["rs4"]),
        }
        for name, (kw, expected) in cases.items():
            with self.subTest(name):
                snps, steps, _ = self.run_filter(**kw)
                self.assertEqual(snps, expected)
                self.assertEqual(len(steps), 2)
                self.assertEqual(steps[-1][1], len(expected))

    def test_combined_funnel(self):
        out, steps, summary = ce.filter_candidates(
            self.df, layer_mode="both", min_traits=3, require_tss_eqtl_concordant=True, require_tag_snp=True)
        self.assertEqual(out["rsid"].tolist(), ["rs1"])
        self.assertEqual([s[0] for s in steps], ["All SNPs", ce.LAYER_BOTH, "≥ 3 traits", "Tag SNP",
                                                 "TSS + eQTL concordant"])
        self.assertEqual([s[1] for s in steps], [7, 2, 1, 1, 1])
        self.assertEqual(steps[-1][2], 3)          # GNL3, ITIH4, PBRM1
        counts = [s[1] for s in steps]
        self.assertEqual(counts, sorted(counts, reverse=True))
        self.assertEqual(summary, "Layers: DNA + RNA | Traits >= 3 | Direct Tag SNP | TSS + Brain eQTL concordant")
        self.assertEqual(ce.format_funnel(steps),
                         "7 SNPs → 2 DNA + RNA → 1 ≥ 3 traits → 1 Tag SNP → 1 TSS + eQTL concordant (3 unique mapped genes)")

    def test_format_funnel_singular(self):
        self.assertEqual(ce.format_funnel([("All SNPs", 3, 2), ("RNA gene", 1, 1)]), "3 SNPs → 1 RNA gene (1 unique mapped gene)")
        self.assertEqual(ce.format_funnel([]), "")

    def test_funnel_monotonic_everything_on(self):
        _, steps, _ = ce.filter_candidates(
            self.df, layer_mode="any", min_traits=2, required_traits=["B"], require_tag_snp=False,
            require_tss_gene=True, require_eqtl_gene=True, require_tss_eqtl_concordant=True,
            require_rna_gene=True, gene_query="tsga")
        snps = [s[1] for s in steps]
        genes = [s[2] for s in steps]
        self.assertEqual(snps, sorted(snps, reverse=True))
        self.assertEqual(genes, sorted(genes, reverse=True))
        self.assertEqual(snps[-1], 1)              # rs4 (TSGA10)

    def test_sorted_output_and_errors(self):
        out, _, _ = ce.filter_candidates(self.df, min_traits=2)
        self.assertEqual(out["rsid"].tolist(), ["rs1", "rs7", "rs4", "rs2", "rs6"])
        with self.assertRaises(ValueError):
            ce.filter_candidates(self.df, layer_mode="all")
        with self.assertRaises(ValueError):
            ce.filter_candidates(self.df, min_traits=0)
        empty, steps, _ = ce.filter_candidates(table(traits=[]), min_traits=2, require_rna_gene=True)
        self.assertTrue(empty.empty)
        self.assertEqual([s[1] for s in steps], [0, 0, 0])


class GeneTest(unittest.TestCase):
    def test_aggregation(self):
        snps, _, _ = ce.filter_candidates(table(), min_traits=2)
        result = ce.derive_candidate_genes(snps)
        genes = result.genes.set_index("gene")
        self.assertEqual(result.n_snps_without_gene, 1)                       # rs7 (intergenic)
        self.assertTrue(result.genes["gene"].is_unique)
        self.assertNotIn("NA", genes.index)
        tsga = genes.loc["TSGA10"]
        self.assertEqual((tsga["layers"], tsga["passing_snps_count"], tsga["trait_count"]), (ce.LAYER_BOTH, 1, 2))
        self.assertTrue(tsga["has_tss"] and tsga["has_rna_overlap"])
        self.assertFalse(tsga["has_tss_eqtl_concordant"])
        gnl3 = genes.loc["GNL3"]
        self.assertEqual(gnl3["supporting_snps"], ["rs1"])
        self.assertTrue(gnl3["has_tag_snp"] and gnl3["has_tss_eqtl_concordant"] and gnl3["has_eqtl"])
        self.assertEqual(gnl3["traits"], ["A", "B", "C", "D"])
        self.assertIn("C2orf15", genes.index)
        self.assertNotIn("C2ORF15", genes.index)
        self.assertEqual(genes.loc["NCAM1", "layers"], ce.LAYER_RNA)
        self.assertEqual(genes.loc["CTNND1", "layers"], ce.LAYER_DNA)
        # sort: trait_count desc, SNP count desc, name
        self.assertEqual(result.genes["gene"].tolist()[:3], ["GNL3", "ITIH4", "PBRM1"])

    def test_shared_gene_dedup(self):
        dna = pd.DataFrame([("rsA", "A, B", False, "", "GENE1", ""), ("rsB", "C", False, "", "gene1", "")],
                           columns=DNA.columns)
        genes = ce.derive_candidate_genes(ce.build_candidate_locus_table(dna, None)).genes
        self.assertEqual(len(genes), 1)
        self.assertEqual((genes.iloc[0]["passing_snps_count"], genes.iloc[0]["trait_count"]), (2, 3))
        self.assertEqual(genes.iloc[0]["supporting_snps"], ["rsA", "rsB"])

    def test_evidence_scope(self):
        crit = ce.Criteria(require_tss_eqtl_concordant=True)
        snps, _, _ = ce.filter_candidates(table(), crit)
        everything = ce.derive_candidate_genes(snps, "all", crit).genes["gene"].tolist()
        scoped = ce.derive_candidate_genes(snps, "evidence", crit).genes["gene"].tolist()
        self.assertEqual(sorted(everything, key=str.casefold),
                         ["C2orf15", "CCDC157", "GNL3", "ITIH4", "LIPT1", "PBRM1", "TSGA10"])
        self.assertEqual(sorted(scoped, key=str.casefold), ["C2orf15", "GNL3"])
        rna_crit = ce.Criteria(require_rna_gene=True, require_tss_gene=True)
        snps, _, _ = ce.filter_candidates(table(), rna_crit)
        self.assertEqual(ce.derive_candidate_genes(snps, "evidence", rna_crit).genes["gene"].tolist(), ["GNL3", "TSGA10"])
        with self.assertRaises(ValueError):
            ce.derive_candidate_genes(snps, "some")

    def test_auto_scope(self):
        concordant = ce.Criteria(require_tss_eqtl_concordant=True)
        plain = ce.Criteria(min_traits=2, require_tag_snp=True)       # no gene-evidence criterion
        self.assertTrue(concordant.gene_evidence_active)
        self.assertFalse(plain.gene_evidence_active)
        self.assertEqual(ce.resolve_gene_scope("auto", concordant), "evidence")
        self.assertEqual(ce.resolve_gene_scope("auto", plain), "all")
        self.assertEqual(ce.resolve_gene_scope("auto", None), "all")
        self.assertEqual(ce.resolve_gene_scope("all", concordant), "all")
        with self.assertRaises(ValueError):
            ce.resolve_gene_scope("most", plain)
        snps, _, _ = ce.filter_candidates(table(), concordant)
        self.assertEqual(ce.derive_candidate_genes(snps, "auto", concordant).genes["gene"].tolist(),
                         ce.derive_candidate_genes(snps, "evidence", concordant).genes["gene"].tolist())
        snps, _, _ = ce.filter_candidates(table(), plain)
        self.assertEqual(ce.derive_candidate_genes(snps, "auto", plain).genes["gene"].tolist(),
                         ce.derive_candidate_genes(snps, "all", plain).genes["gene"].tolist())

    def test_selection_summary_includes_scope(self):
        crit = ce.Criteria(layer_mode="both", min_traits=2, require_tss_eqtl_concordant=True)
        _, _, summary = ce.filter_candidates(table(), crit)
        self.assertEqual(ce.selection_summary(summary, "auto", crit),
                         "Layers: DNA + RNA | Traits >= 2 | TSS + Brain eQTL concordant | Genes: evidence-matched (auto)")
        self.assertEqual(ce.selection_summary("All SNPs (no criteria)", "auto", ce.Criteria()),
                         "All SNPs (no criteria) | Genes: all of the passing SNPs (auto)")
        self.assertEqual(ce.selection_summary(summary, "all", crit), summary + " | Genes: all of the passing SNPs")
        self.assertEqual(ce.selection_summary(summary, "evidence", crit), summary + " | Genes: evidence-matched")

    def test_empty(self):
        result = ce.derive_candidate_genes(table(traits=[]))
        self.assertTrue(result.genes.empty)
        self.assertEqual(list(result.genes.columns), ce.GENE_COLUMNS)
        unmapped = ce.derive_candidate_genes(ce.filter_candidates(table(), gene_query="rs7")[0])
        self.assertTrue(unmapped.genes.empty)
        self.assertEqual(unmapped.n_snps_without_gene, 1)


def sankey(fig):
    return next(t for t in fig.data if t.type == "sankey")


class SankeyTest(unittest.TestCase):
    def check_valid(self, fig):
        s = sankey(fig)
        n = len(s.node.label)
        self.assertGreater(n, 0)
        self.assertTrue(all(0 <= i < n for i in s.link.source))
        self.assertTrue(all(0 <= i < n for i in s.link.target))
        self.assertTrue(all(v > 0 for v in s.link.value))
        self.assertEqual(len(s.link.source), len(s.link.color))
        self.assertTrue(all(c.startswith("rgba(") and c.endswith(", 0.35)") for c in s.link.color))
        self.assertEqual(len(s.node.customdata), n)
        self.assertEqual(fig.layout.paper_bgcolor, "rgba(0,0,0,0)")
        self.assertEqual(s.node.align, "left")
        return s

    def test_detailed(self):
        snps = table()
        fig = ce.build_candidate_sankey_figure(snps, "detailed")
        s = self.check_valid(fig)
        labels = list(s.node.label)
        for name in ("A", "D", "rs1", "rs7", "GNL3", "C2orf15", "NCAM1"):
            self.assertIn(name, labels)
        rs1 = labels.index("rs1")
        self.assertEqual(s.node.color[rs1], ce.COLORS[ce.SNP_MULTI])
        self.assertEqual(s.node.color[labels.index("rs3")], ce.COLORS[ce.SNP_TAG])
        self.assertEqual(s.node.color[labels.index("rs2")], ce.COLORS[ce.SNP_PROXY])
        self.assertEqual(s.node.color[labels.index("rs6")], ce.COLORS[ce.SNP_RNA])
        # rs1 has 4 trait links in and 3 gene links out
        self.assertEqual(sum(1 for t in s.link.target if t == rs1), 4)
        self.assertEqual(sum(1 for src in s.link.source if src == rs1), 3)
        hover = " ".join(s.link.customdata)
        self.assertIn("rs1 → GNL3<br>DNA TSS + eQTL Concordant + RNA m6A", hover)
        self.assertIn("rs4 → TSGA10<br>DNA TSS ≤ 5 kb + RNA m6A", hover)
        self.assertEqual(fig.layout.meta["note"], "")
        self.assertEqual((fig.layout.meta["shown_snps"], fig.layout.meta["total_snps"]), (7, 7))

    def test_detailed_truncation(self):
        fig = ce.build_candidate_sankey_figure(table(), "detailed", max_snps=2)
        s = self.check_valid(fig)
        snp_nodes = [l for l in s.node.label if l.startswith("rs")]
        self.assertEqual(snp_nodes, ["rs1", "rs7"])
        self.assertEqual(fig.layout.meta["note"], "Showing top 2 of 7 passing SNPs")
        self.assertTrue(any(a.name == "note" for a in fig.layout.annotations))

    def test_compact(self):
        fig = ce.build_candidate_sankey_figure(table(), "compact")
        s = self.check_valid(fig)
        labels = list(s.node.label)
        for ev in (ce.EV_CONCORDANT, ce.EV_EQTL, ce.EV_TSS, ce.EV_DNA_UNMAPPED, ce.EV_RNA):
            self.assertIn(ev, labels)
        self.assertFalse(any(l.startswith("rs") for l in labels))
        # D (RNA-only trait for rs1/rs6/rs7) only links to the RNA layer
        d = labels.index("D")
        targets = {labels[t] for src, t in zip(s.link.source, s.link.target) if src == d}
        self.assertEqual(targets, {ce.EV_RNA})
        # RNA m6A from D: rs1, rs6, rs7 = 3 SNPs
        rna = labels.index(ce.EV_RNA)
        value = next(v for src, t, v in zip(s.link.source, s.link.target, s.link.value) if src == d and t == rna)
        self.assertEqual(value, 3)

    def test_compact_truncation(self):
        fig = ce.build_candidate_sankey_figure(table(), "compact", max_genes=2)
        s = self.check_valid(fig)
        gene_nodes = [l for l, c in zip(s.node.label, s.node.color) if c == ce.COLORS["gene"]]
        self.assertEqual(len(gene_nodes), 2)
        self.assertEqual(fig.layout.meta["note"], "Showing top 2 of 10 candidate genes")

    def test_evidence_scope_sankey(self):
        crit = ce.Criteria(require_tss_eqtl_concordant=True)
        snps, _, _ = ce.filter_candidates(table(), crit)
        s = self.check_valid(ce.build_candidate_sankey_figure(snps, "detailed", gene_scope="evidence", criteria=crit))
        genes = [l for l, c in zip(s.node.label, s.node.color) if c == ce.COLORS["gene"]]
        self.assertEqual(sorted(genes), ["C2orf15", "GNL3"])

    def test_no_genes_and_empty(self):
        only_unmapped, _, _ = ce.filter_candidates(table(), gene_query="rs7")
        for mode in ("detailed", "compact"):
            s = self.check_valid(ce.build_candidate_sankey_figure(only_unmapped, mode))
            self.assertFalse(any(c == ce.COLORS["gene"] for c in s.node.color))
            empty = ce.build_candidate_sankey_figure(table(traits=[]), mode)
            self.assertEqual(len(empty.data), 0)
            self.assertEqual([a.name for a in empty.layout.annotations], ["empty"])
        with self.assertRaises(ValueError):
            ce.build_candidate_sankey_figure(table(), "wide")

    def test_height_grows_with_nodes(self):
        small = ce.build_candidate_sankey_figure(table(), "detailed", max_snps=1)
        big = ce.build_candidate_sankey_figure(table(), "detailed", max_snps=15)
        self.assertLessEqual(small.layout.height, big.layout.height)
        self.assertGreaterEqual(small.layout.height, 300)


if __name__ == "__main__":
    unittest.main()
