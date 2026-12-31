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
        out, funnel, summary = ce.filter_candidates(self.df, **kw)
        return sorted(out["rsid"]), funnel, summary

    def test_no_filters(self):
        snps, funnel, summary = self.run_filter()
        self.assertEqual(len(snps), 7)
        self.assertEqual(funnel, {"total": 7, "dna": 5, "rna": 4, "both": 2, "steps": [], "final": 7, "genes": 10})
        self.assertEqual(summary, "All loaded SNPs (no filters active)")
        self.assertEqual(ce.format_funnel(funnel), "7 SNPs loaded (DNA 5 · RNA 4; 2 in both) → Final: 7 SNPs (10 unique genes)")

    def test_individual_filters(self):
        cases = {
            "min_traits_2": ({"min_traits": 2}, ["rs1", "rs2", "rs4", "rs6", "rs7"]),
            "min_traits_3": ({"min_traits": 3}, ["rs1", "rs7"]),
            "required_one": ({"required_traits": ["B"]}, ["rs1", "rs2", "rs4", "rs6", "rs7"]),
            "required_two": ({"required_traits": ["A", "D"]}, ["rs1", "rs7"]),
            "query_gene": ({"gene_query": "ncam"}, ["rs6"]),
            "query_rsid": ({"gene_query": "RS7"}, ["rs7"]),
            "query_case_merged": ({"gene_query": "c2orf"}, ["rs4"]),       # C2ORF15 / C2orf15 merged
            "query_rna_gene": ({"gene_query": "ccdc"}, ["rs4"]),
            "query_padded": ({"gene_query": "  gnl3 "}, ["rs1"]),
        }
        for name, (kw, expected) in cases.items():
            with self.subTest(name):
                snps, funnel, _ = self.run_filter(**kw)
                self.assertEqual(snps, expected)
                self.assertEqual(len(funnel["steps"]), 1)
                self.assertEqual(funnel["steps"][0][1], len(expected))
                self.assertEqual(funnel["final"], len(expected))

    def test_combined_filters(self):
        out, funnel, summary = ce.filter_candidates(self.df, min_traits=2, required_traits=["B"], gene_query="gnl")
        self.assertEqual(out["rsid"].tolist(), ["rs1"])
        self.assertEqual(funnel["steps"], [("≥ 2 traits", 5), ("Must include B", 5), ("Search “gnl”", 1)])
        self.assertEqual((funnel["final"], funnel["genes"]), (1, 3))          # GNL3, ITIH4, PBRM1
        self.assertEqual(summary, "Minimum traits >= 2 | Must include trait(s): B | Search: gnl")
        self.assertEqual(ce.format_funnel(funnel), "7 SNPs loaded (DNA 5 · RNA 4; 2 in both) → ≥ 2 traits: 5 → "
                                                   "Must include B: 5 → Search “gnl”: 1 → Final: 1 SNP (3 unique genes)")
        self.assertEqual(ce.format_funnel({}), "")

    def test_funnel_matches_pandas(self):
        df = self.df
        g = df[df["trait_count"] >= 2]
        g2 = g[g["traits"].map(lambda ts: "A" in ts)]
        genes = {x.casefold() for gs in g2["genes"] for x in gs}
        out, funnel, _ = ce.filter_candidates(df, ce.Criteria(min_traits=2, required_traits=("A",)))
        self.assertEqual((funnel["total"], funnel["dna"], funnel["rna"], funnel["both"]),
                         (len(df), int(df["in_dna"].sum()), int(df["in_rna"].sum()),
                          int((df["in_dna"] & df["in_rna"]).sum())))
        self.assertEqual([n for _, n in funnel["steps"]], [len(g), len(g2)])
        self.assertEqual(sorted(out["rsid"]), sorted(g2["rsid"]))
        self.assertEqual(funnel["genes"], len(genes))
        self.assertEqual((len(g), len(g2), len(genes)), (5, 3, 4))           # rs1, rs2, rs7 -> 4 genes

    def test_funnel_monotonic(self):
        _, funnel, _ = ce.filter_candidates(self.df, min_traits=2, required_traits=["B"], gene_query="tsga")
        counts = [funnel["total"]] + [n for _, n in funnel["steps"]]
        self.assertEqual(counts, sorted(counts, reverse=True))
        self.assertEqual(funnel["final"], 1)                                   # rs4 (TSGA10)

    def test_sorted_output_and_errors(self):
        out, _, _ = ce.filter_candidates(self.df, min_traits=2)
        self.assertEqual(out["rsid"].tolist(), ["rs1", "rs7", "rs4", "rs2", "rs6"])
        self.assertEqual(list(out.columns), ce.LOCUS_COLUMNS)
        with self.assertRaises(ValueError):
            ce.filter_candidates(self.df, min_traits=0)
        with self.assertRaises(TypeError):                                     # removed layer / evidence filters
            ce.filter_candidates(self.df, layer_mode="any")
        with self.assertRaises(TypeError):
            ce.filter_candidates(self.df, require_tss_eqtl_concordant=True)
        empty, funnel, _ = ce.filter_candidates(table(traits=[]), min_traits=2, gene_query="x")
        self.assertTrue(empty.empty)
        self.assertEqual((funnel["total"], funnel["final"], funnel["genes"]), (0, 0, 0))
        self.assertEqual([n for _, n in funnel["steps"]], [0, 0])
        self.assertEqual(ce.filter_candidates(None)[1]["total"], 0)


# Local hg19 positions {rsid: (chrom, pos, source)} around the extended-MHC boundaries (chr6:25,000,000-34,000,000)
POS = {
    "rs1": ("chr6", 30_000_000, "LDSC"),      # inside -> excluded (only SNP of GNL3, ITIH4, PBRM1)
    "rs2": (6, 25_000_000, "LDSC"),           # start, inclusive -> excluded (CTNND1)
    "rs3": ("6.0", 34_000_000, "LDSC"),       # end, inclusive -> excluded (no genes)
    "rs4": ("CHR6", 34_000_001, "LDSC"),      # just after -> kept
    "rs5": ("chr6", 24_999_999, "LDSC"),      # just before -> kept
    "rs6": ("7", 28_000_000, "LDSC"),         # other chromosome inside the bp window -> kept
    "rs7": ("chr6", float("nan"), "LDSC"),    # no valid position -> kept (unmapped)
}


class MhcTest(unittest.TestCase):
    def setUp(self):
        self.df = table()

    def test_constants_and_chrom_normalization(self):
        self.assertEqual((ce.MHC_CHROM, ce.MHC_START_HG19, ce.MHC_END_HG19), ("6", 25_000_000, 34_000_000))
        for value in ("6", 6, "chr6", "CHR6", "6.0", 6.0, " chr6 "):
            with self.subTest(value=value):
                self.assertEqual(ce.chrom_id(value), "6")
        self.assertEqual(ce.chrom_id("chrX"), "X")
        for value in (None, float("nan"), "", "chr6_ssto_hap7", "MT", 25):
            with self.subTest(value=value):
                self.assertIsNone(ce.chrom_id(value))

    def test_boundaries(self):
        cases = [(("chr6", 24_999_999), False), (("chr6", 25_000_000), True), (("6", 29_500_000), True),
                 ((6, 34_000_000), True), (("chr6", 34_000_001), False), (("chr7", 28_000_000), False),
                 (("6", "30000000"), True), (("6", "30000000.0"), True), (("6", None), False),
                 (("6", float("nan")), False), (("6", "abc"), False), (("6", 30_000_000.5), False)]
        for (chrom, pos), expected in cases:
            with self.subTest(chrom=chrom, pos=pos):
                self.assertIs(ce.in_extended_mhc(chrom, pos), expected)
        self.assertEqual({r: ce.mhc_status(r, POS) for r in sorted(POS)},
                         {"rs1": ce.MHC_IN, "rs2": ce.MHC_IN, "rs3": ce.MHC_IN, "rs4": ce.MHC_OUT,
                          "rs5": ce.MHC_OUT, "rs6": ce.MHC_OUT, "rs7": ce.MHC_UNMAPPED})
        self.assertEqual(ce.mhc_status("rs_missing", POS), ce.MHC_UNMAPPED)
        self.assertEqual(ce.mhc_status("rs1", None), ce.MHC_UNMAPPED)
        self.assertEqual(ce.mhc_status("rs1", {"rs1": ("chr6",)}), ce.MHC_UNMAPPED)

    def test_default_off_is_identical(self):
        for kw in ({}, {"min_traits": 2}, {"required_traits": ["B"], "gene_query": "gnl"}):
            with self.subTest(kw=kw):
                base = ce.filter_candidates(self.df, **kw)
                with_pos = ce.filter_candidates(self.df, positions=POS, **kw)
                pd.testing.assert_frame_equal(base[0], with_pos[0])
                self.assertEqual(base[1:], with_pos[1:])
                self.assertNotIn("mhc_excluded", base[1])
        snps, funnel, summary = ce.filter_candidates(self.df, positions=POS)
        self.assertEqual(ce.format_funnel(funnel), "7 SNPs loaded (DNA 5 · RNA 4; 2 in both) → Final: 7 SNPs "
                                                   "(10 unique genes)")
        self.assertEqual(summary, "All loaded SNPs (no filters active)")
        self.assertEqual(ce.background_genes(self.df), ce.merge_genes(*self.df["genes"]))
        self.assertEqual(ce.background_genes(self.df, False, POS), ce.background_genes(self.df))

    def test_exclude_mhc(self):
        snps, funnel, summary = ce.filter_candidates(self.df, ce.Criteria(exclude_mhc=True), POS)
        self.assertEqual(sorted(snps["rsid"]), ["rs4", "rs5", "rs6", "rs7"])
        self.assertEqual(list(snps.columns), ce.LOCUS_COLUMNS)               # column contract unchanged
        self.assertEqual((funnel["mhc_excluded"], funnel["mhc_unmapped"], funnel["final"]), (3, 1, 4))
        self.assertEqual(funnel["steps"], [("Non-MHC (−3 in chr6:25–34 Mb)", 4)])
        self.assertEqual(funnel["genes"], 6)               # C2orf15, CCDC157, LIPT1, TSGA10, SND1, NCAM1
        self.assertEqual(summary, "Excl. extended MHC (chr6:25–34 Mb)")
        self.assertEqual(ce.format_funnel(funnel), "7 SNPs loaded (DNA 5 · RNA 4; 2 in both) → Non-MHC (−3 in "
                                                   "chr6:25–34 Mb): 4 → Final: 4 SNPs (6 unique genes)")
        genes = ce.derive_candidate_genes(snps).genes["gene"].tolist()
        self.assertEqual(sorted(genes, key=str.casefold), ["C2orf15", "CCDC157", "LIPT1", "NCAM1", "SND1", "TSGA10"])
        for gone in ("GNL3", "ITIH4", "PBRM1", "CTNND1"):
            self.assertNotIn(gone, genes)

    def test_exclude_mhc_with_other_filters(self):
        snps, funnel, summary = ce.filter_candidates(self.df, ce.Criteria(2, (), "", True), POS)
        self.assertEqual(sorted(snps["rsid"]), ["rs4", "rs6", "rs7"])
        self.assertEqual(funnel["steps"], [("Non-MHC (−3 in chr6:25–34 Mb)", 4), ("≥ 2 traits", 3)])
        self.assertEqual(summary, "Minimum traits >= 2 | Excl. extended MHC (chr6:25–34 Mb)")
        self.assertEqual(funnel["mhc_unmapped"], 1)                          # rs7 passes and has no position
        _, funnel, _ = ce.filter_candidates(self.df, ce.Criteria(gene_query="ncam", exclude_mhc=True), POS)
        self.assertEqual((funnel["final"], funnel["mhc_unmapped"]), (1, 0))

    def test_missing_positions_keep_everything(self):
        for positions in (None, {}, {"rs1": (None, None, "x")}):
            with self.subTest(positions=positions):
                snps, funnel, summary = ce.filter_candidates(self.df, exclude_mhc=True, positions=positions)
                self.assertEqual(len(snps), 7)
                self.assertEqual((funnel["mhc_excluded"], funnel["mhc_unmapped"]), (0, 7))
                self.assertEqual(summary, ce.MHC_LABEL)
        empty, funnel, _ = ce.filter_candidates(table(traits=[]), exclude_mhc=True, positions=POS)
        self.assertTrue(empty.empty)
        self.assertEqual((funnel["mhc_excluded"], funnel["mhc_unmapped"], funnel["final"]), (0, 0, 0))

    def test_background_genes(self):
        self.assertEqual(len(ce.background_genes(self.df)), 10)
        non_mhc = ce.background_genes(self.df, True, POS)
        self.assertEqual(non_mhc, ["C2orf15", "CCDC157", "LIPT1", "NCAM1", "SND1", "TSGA10"])
        # background ignores trait / search filters but a gene stays if any non-MHC SNP maps to it
        dna = pd.DataFrame([("rsA", "A", False, "", "HLA-A, GENE1", ""), ("rsB", "B", False, "", "GENE1", ""),
                            ("rsC", "A", False, "", "HIST1H2BK", "")], columns=DNA.columns)
        loci = ce.build_candidate_locus_table(dna, None)
        pos = {"rsA": ("6", 29_910_000, "x"), "rsB": ("1", 1_000_000, "x"), "rsC": ("6", 27_100_000, "x")}
        self.assertEqual(ce.background_genes(loci, True, pos), ["GENE1"])
        self.assertEqual(ce.background_genes(loci, False, pos), ["GENE1", "HIST1H2BK", "HLA-A"])
        self.assertEqual(ce.background_genes(None, True, pos), [])

    def test_sankey_follows_filter(self):
        snps, _, _ = ce.filter_candidates(self.df, exclude_mhc=True, positions=POS)
        for mode in ("detailed", "compact"):
            with self.subTest(mode=mode):
                s = sankey(ce.build_candidate_sankey_figure(snps, mode))
                labels = set(s.node.label)
                self.assertFalse({"rs1", "rs2", "rs3", "GNL3", "ITIH4", "PBRM1", "CTNND1"} & labels)
                self.assertIn("NCAM1", labels)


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
        self.assertEqual(len(genes), 9)        # all mapped genes of rs1 (3), rs2 (1), rs4 (4), rs6 (1); rs7 unmapped
        # sort: trait_count desc, SNP count desc, name
        self.assertEqual(result.genes["gene"].tolist()[:3], ["GNL3", "ITIH4", "PBRM1"])

    def test_shared_gene_dedup(self):
        dna = pd.DataFrame([("rsA", "A, B", False, "", "GENE1", ""), ("rsB", "C", False, "", "gene1", "")],
                           columns=DNA.columns)
        genes = ce.derive_candidate_genes(ce.build_candidate_locus_table(dna, None)).genes
        self.assertEqual(len(genes), 1)
        self.assertEqual((genes.iloc[0]["passing_snps_count"], genes.iloc[0]["trait_count"]), (2, 3))
        self.assertEqual(genes.iloc[0]["supporting_snps"], ["rsA", "rsB"])

    def test_tag_snp_lookup(self):
        """Tag SNP = rsID listed as TAG_SNP in the DNA ASM mapping table (passed in as a set)."""
        self.assertEqual(sorted(table().query("is_tag_snp")["rsid"]), ["rs1", "rs3"])   # rs6 is RNA only
        no_tags = ce.build_candidate_locus_table(DNA, RNA, None, set())
        self.assertFalse(no_tags["is_tag_snp"].any())
        genes = ce.derive_candidate_genes(no_tags).genes
        self.assertFalse(genes["has_tag_snp"].any())

    def test_empty(self):
        result = ce.derive_candidate_genes(table(traits=[]))
        self.assertTrue(result.genes.empty)
        self.assertEqual(list(result.genes.columns), ce.GENE_COLUMNS)
        unmapped = ce.derive_candidate_genes(ce.filter_candidates(table(), gene_query="rs7")[0])
        self.assertTrue(unmapped.genes.empty)
        self.assertEqual(unmapped.n_snps_without_gene, 1)


def sankey(fig):
    return next(t for t in fig.data if t.type == "sankey")


def gene_nodes(s):
    return sorted(l for l, c in zip(s.node.label, s.node.color) if c == ce.COLORS["gene"])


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
        for snps in (table(), ce.filter_candidates(table())[0]):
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
            self.assertEqual(fig.layout.meta["total_genes"], 10)

    def test_filtered(self):
        snps, _, _ = ce.filter_candidates(table(), min_traits=3)              # rs1, rs7
        for mode in ("detailed", "compact"):
            with self.subTest(mode):
                fig = ce.build_candidate_sankey_figure(snps, mode)
                s = self.check_valid(fig)
                self.assertEqual(gene_nodes(s), ["GNL3", "ITIH4", "PBRM1"])
                self.assertEqual((fig.layout.meta["total_snps"], fig.layout.meta["total_genes"]), (2, 3))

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
        self.assertEqual(len(gene_nodes(s)), 2)
        self.assertEqual(fig.layout.meta["note"], "Showing top 2 of 10 candidate genes")

    def test_no_genes_and_empty(self):
        only_unmapped, _, _ = ce.filter_candidates(table(), gene_query="rs7")
        for mode in ("detailed", "compact"):
            s = self.check_valid(ce.build_candidate_sankey_figure(only_unmapped, mode))
            self.assertEqual(gene_nodes(s), [])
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
