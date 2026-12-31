"""Tests for scripts/chr_pleiotropy_track.py (hg19 Chromosome Pleiotropy Track)."""

import gzip
import json
import math
import os
import sys
import tempfile
import unittest

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

import chr_pleiotropy_track as ct  # noqa: E402


def records(rows):
    cols = ["rsid", "chrom", "pos", "trait_count", "traits", "gene", "category", "multi_omics"]
    return pd.DataFrame([dict(zip(cols, r)) for r in rows])


SAMPLE = records([
    ("rs1", "1", 1_000_000, 3, "A, B, C", "GENE1", ct.TAG_SNP, False),
    ("rs2", "chr1", 2_000_000, 1, "A", "", ct.LD_PROXY, False),
    ("rs3", "6", 31_000_000, 5, "A, B, C, D, E", "HLA-X", ct.TAG_SNP, True),
    ("rs4", "chr6", 33_500_000, 2, "B, C", "intergenic", ct.LD_PROXY, False),
    ("rs5", "MT", 100, 4, "A, B, C, D", "", ct.TAG_SNP, False),        # mitochondrial -> unmapped
    ("rs6", "chrUn_gl000220", 5, 2, "A, B", "", ct.LD_PROXY, False),   # unplaced contig -> unmapped
    ("rs7", "22", None, 2, "A, B", "", ct.LD_PROXY, False),            # missing position -> unmapped
    ("rs8", "X", 10_000_000, 2, "D, E", "XG", ct.LD_PROXY, True),
])


class CoordinateTest(unittest.TestCase):
    def test_normalize_chrom(self):
        for raw, expected in [("1", "chr1"), ("chr1", "chr1"), (1, "chr1"), (6.0, "chr6"), ("6.0", "chr6"),
                              ("X", "chrX"), ("chrX", "chrX"), ("x", "chrX"), ("Y", "chrY"), (23, "chrX"),
                              (" chr22 ", "chr22")]:
            self.assertEqual(ct.normalize_chrom(raw), expected, raw)
        for raw in ["MT", "chrM", "M", "0", "25", "chrUn_gl000220", "6_ssto_hap7", "", None, float("nan"), "abc"]:
            self.assertIsNone(ct.normalize_chrom(raw), raw)

    def test_parse_position(self):
        self.assertEqual(ct.parse_position("12345", "chr1"), 12345)
        self.assertEqual(ct.parse_position(12345.0, "chr1"), 12345)
        self.assertEqual(ct.parse_position(ct.HG19_LENGTHS["chr21"], "chr21"), ct.HG19_LENGTHS["chr21"])
        for value in [None, "", "abc", float("nan"), 0, -5, 1.5, ct.HG19_LENGTHS["chr21"] + 1]:
            self.assertIsNone(ct.parse_position(value, "chr21"), value)
        self.assertIsNone(ct.parse_position(100, None))

    def test_hg19_lengths(self):
        self.assertEqual(ct.CHROM_ORDER[:3], ["chr1", "chr2", "chr3"])
        self.assertEqual(len(ct.HG19_LENGTHS), 24)
        self.assertEqual(ct.HG19_LENGTHS["chr1"], 249250621)
        self.assertEqual(ct.HG19_LENGTHS["chrX"], 155270560)
        self.assertEqual(sum(ct.HG19_LENGTHS[c] for c in ct.AUTOSOMES), 2881033286)

    def test_cumulative_offsets_ordered_and_non_overlapping(self):
        offsets = ct.chrom_offsets(ct.AUTOSOMES)
        self.assertEqual(list(offsets), ct.AUTOSOMES)
        self.assertEqual(offsets["chr1"], 0)
        for prev, nxt in zip(ct.AUTOSOMES, ct.AUTOSOMES[1:]):
            end = offsets[prev] + ct.HG19_LENGTHS[prev]
            self.assertEqual(offsets[nxt] - end, ct.GENOME_GAP_BP)
        # input order does not matter
        self.assertEqual(ct.chrom_offsets(list(reversed(ct.AUTOSOMES))), offsets)

    def test_displayed_chromosomes(self):
        self.assertEqual(ct.displayed_chromosomes(["chr6"]), ct.AUTOSOMES)
        self.assertEqual(ct.displayed_chromosomes(["chrX"]), ct.AUTOSOMES + ["chrX"])
        self.assertEqual(ct.displayed_chromosomes(["chrY", "chrX"]), ct.AUTOSOMES + ["chrX", "chrY"])

    def test_cpg_position(self):
        coords = {"cg1": ("chr6", 300), "cg2": ("chr6", 100), "cg3": ("chr6", 200), "cg4": ("chr7", 5)}
        self.assertEqual(ct.cpg_position("cg1, cg2, cg3", coords), ("chr6", 200))
        self.assertEqual(ct.cpg_position("cg1, cg2", coords), ("chr6", 100))   # lower median
        self.assertIsNone(ct.cpg_position("cg1, cg4", coords))                 # two chromosomes
        self.assertIsNone(ct.cpg_position("cg9", coords))
        self.assertIsNone(ct.cpg_position("", coords))


class LocalSourcesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def path(self, name):
        return os.path.join(self.dir, name)

    def test_table_cache_and_ldscore_positions(self):
        pd.DataFrame({"SNP": ["rs1", "rs2", "rs3"], "CHR": ["4", "MT", "22"], "POS": ["100", "5", "NA"],
                      "GENES": ["A", "B", "C"]}).to_csv(self.path("genes.tsv"), sep="\t", index=False)
        self.assertEqual(ct.read_table_positions(self.path("genes.tsv")), {"rs1": ("chr4", 100)})

        with open(self.path("gene_cache.json"), "w", encoding="utf-8") as fh:
            json.dump({"rs2": {"chr": "19", "pos": "50169020"}, "rs9": {"status": "failed"}}, fh)
        self.assertEqual(ct.read_cache_positions(self.path("gene_cache.json")), {"rs2": ("chr19", 50169020)})

        with open(self.path(ct.UCSC_POSITIONS_CACHE), "w", encoding="utf-8") as fh:
            json.dump({"rs3": {"loci": [["chr22", 30771458, 30771458]]},
                       "rs4": {"loci": [["chr1", 10, 10], ["chr2", 20, 20]]},      # ambiguous -> skipped
                       "rs5": {"loci": [["chr6_ssto_hap7", 10, 10], ["chr6", 30, 30]]}}, fh)
        self.assertEqual(ct.read_cache_positions(self.path(ct.UCSC_POSITIONS_CACHE)),
                         {"rs3": ("chr22", 30771458), "rs5": ("chr6", 30)})

        ld_dir = self.path("ld")
        os.mkdir(ld_dir)
        with gzip.open(os.path.join(ld_dir, "1.l2.ldscore.gz"), "wt") as fh:
            fh.write("CHR\tSNP\tBP\tL2\n1\trs10\t721290\t1.2\n1\trs11\t752566\t6.4\n")
        self.assertEqual(ct.read_ldscore_positions(ld_dir), {"rs10": ("chr1", 721290), "rs11": ("chr1", 752566)})
        self.assertEqual(ct.read_ldscore_positions(ld_dir, {"rs11"}), {"rs11": ("chr1", 752566)})

    def test_missing_files_are_empty(self):
        self.assertEqual(ct.read_table_positions(self.path("nope.tsv")), {})
        self.assertEqual(ct.read_cache_positions(self.path("nope.json")), {})
        self.assertEqual(ct.read_ldscore_positions(self.path("nodir")), {})
        self.assertEqual(ct.read_tag_snps(self.path("nope.tsv")), set())
        with open(self.path("bad.json"), "w", encoding="utf-8") as fh:
            fh.write("{not json")
        self.assertEqual(ct.read_cache_positions(self.path("bad.json")), {})

    def test_merge_priority_and_tags(self):
        merged = ct.merge_position_sources(
            [("first", {"rs1": ("chr1", 5)}), ("second", {"rs1": ("chr2", 9), "rs2": ("chr3", 7)})],
            snps={"rs1", "rs2", "rs3"})
        self.assertEqual(merged, {"rs1": ("chr1", 5, "first"), "rs2": ("chr3", 7, "second")})
        pd.DataFrame({"CPG_ID": ["cg1", "cg1"], "TAG_SNP": ["rs1", "rs1"], "QUERY_SNP": ["rs1", "rs2"],
                      "RELATIONSHIP": ["TAG", "LD_PROXY"]}).to_csv(self.path("map.tsv"), sep="\t", index=False)
        self.assertEqual(ct.read_tag_snps(self.path("map.tsv")), {"rs1"})

    def test_cache_file_name_matches_ucsc_backend(self):
        import rna_genes_ucsc
        self.assertEqual(ct.UCSC_POSITIONS_CACHE, rna_genes_ucsc.POSITIONS_CACHE_NAME)


class PrepareTest(unittest.TestCase):
    def test_unmapped_and_min_traits(self):
        track = ct.prepare_chr_track_data(SAMPLE, min_traits=2)
        self.assertEqual(track.n_input, 8)
        self.assertEqual(list(track.loci["rsid"]), ["rs1", "rs3", "rs4", "rs8"])
        self.assertEqual(track.n_unmapped, 3)          # rs5 (MT), rs6 (contig), rs7 (no pos)
        self.assertEqual(track.n_below_min, 1)         # rs2
        self.assertEqual(track.chromosomes, ct.AUTOSOMES + ["chrX"])
        self.assertEqual(track.chromosomes_spanned, ["chr1", "chr6", "chrX"])
        one = ct.prepare_chr_track_data(SAMPLE, min_traits=1)
        self.assertIn("rs2", set(one.loci["rsid"]))
        self.assertEqual(ct.prepare_chr_track_data(SAMPLE, min_traits=5).loci["rsid"].tolist(), ["rs3"])

    def test_x_only_when_mapped(self):
        track = ct.prepare_chr_track_data(SAMPLE[SAMPLE["rsid"] != "rs8"], min_traits=1)
        self.assertEqual(track.chromosomes, ct.AUTOSOMES)

    def test_genome_coordinates(self):
        track = ct.prepare_chr_track_data(SAMPLE, min_traits=1)
        x = dict(zip(track.loci["rsid"], track.loci["x"]))
        self.assertAlmostEqual(x["rs1"], 1.0)
        self.assertAlmostEqual(x["rs3"], (track.offsets["chr6"] + 31_000_000) / 1e6)
        self.assertTrue(track.loci["x"].is_monotonic_increasing)
        # every locus inside its own chromosome span
        for chrom, xv in zip(track.loci["chrom"], track.loci["x"]):
            self.assertLessEqual(track.offsets[chrom] / 1e6, xv)
            self.assertLessEqual(xv, (track.offsets[chrom] + ct.HG19_LENGTHS[chrom]) / 1e6)

    def test_single_chromosome_mb(self):
        track = ct.prepare_chr_track_data(SAMPLE, min_traits=1, chrom_filter="chr6")
        self.assertEqual(track.view, "chr6")
        self.assertEqual(track.chromosomes, ["chr6"])
        self.assertEqual(track.loci["x"].tolist(), [31.0, 33.5])
        self.assertEqual(track.n_other_chrom, 3)       # rs1, rs2, rs8
        self.assertEqual(ct.prepare_chr_track_data(SAMPLE, chrom_filter="6").view, "chr6")
        with self.assertRaises(ValueError):
            ct.prepare_chr_track_data(SAMPLE, chrom_filter="chrM")

    def test_dedup_by_snp(self):
        dup = pd.concat([SAMPLE, records([
            ("rs1", "1", 1_000_000, 4, "A, D", "GENE2", ct.LD_PROXY, True),
            ("rs4", None, None, 2, "B", "", ct.TAG_SNP, False),
        ])], ignore_index=True)
        track = ct.prepare_chr_track_data(dup, min_traits=1)
        self.assertEqual(track.loci["rsid"].tolist().count("rs1"), 1)
        row = track.loci.set_index("rsid").loc["rs1"]
        self.assertEqual(row["trait_count"], 4)
        self.assertEqual(row["traits"], ["A", "B", "C", "D"])
        self.assertEqual(row["gene"], "GENE1, GENE2")
        self.assertEqual(row["category"], ct.TAG_SNP)
        self.assertTrue(row["multi_omics"])
        rs4 = track.loci.set_index("rsid").loc["rs4"]
        self.assertEqual((rs4["chrom"], rs4["pos"], rs4["category"]), ("chr6", 33_500_000, ct.TAG_SNP))
        self.assertEqual(rs4["gene"], "")             # "intergenic" dropped

    def test_category_filter(self):
        track = ct.prepare_chr_track_data(SAMPLE, min_traits=1, category_filter=ct.TAG_SNP)
        self.assertEqual(track.loci["rsid"].tolist(), ["rs1", "rs3"])
        self.assertEqual(track.n_category_filtered, 5)
        self.assertEqual(track.n_unmapped, 1)          # rs5

    def test_empty_inputs(self):
        for recs in (None, records([])):
            track = ct.prepare_chr_track_data(recs)
            self.assertEqual((track.n_loci, track.n_input, track.n_unmapped), (0, 0, 0))
        unmapped = ct.prepare_chr_track_data(SAMPLE[SAMPLE["rsid"].isin(["rs5", "rs6", "rs7"])])
        self.assertEqual((unmapped.n_loci, unmapped.n_unmapped), (0, 3))

    def test_present_chromosomes(self):
        self.assertEqual(ct.present_chromosomes(SAMPLE), ["chr1", "chr6", "chrX"])
        self.assertEqual(ct.present_chromosomes(None), [])


def traces(fig, meta):
    return [t for t in fig.data if t.meta == meta]


class FigureTest(unittest.TestCase):
    def test_stems_and_heads(self):
        track = ct.prepare_chr_track_data(SAMPLE, min_traits=1)
        fig = ct.build_chr_pleiotropy_figure(track, top_k=0)
        stems = traces(fig, "stems")
        self.assertEqual(len(stems), 1)
        self.assertEqual(stems[0].mode, "lines")
        ys = list(stems[0].y)
        self.assertEqual(len(ys), 3 * track.n_loci)
        self.assertEqual(ys[2::3], [None] * track.n_loci)
        self.assertEqual(sorted(ys[1::3]), sorted(track.loci["trait_count"]))
        heads = traces(fig, "loci")
        self.assertEqual(sum(len(t.x) for t in heads), track.n_loci)
        self.assertTrue(all(t.mode == "markers" for t in heads))
        self.assertTrue(fig.layout.meta["stems_drawn"])
        # chromosome ticks
        self.assertEqual(list(fig.layout.xaxis.ticktext), [c[3:] for c in ct.AUTOSOMES] + ["X"])
        self.assertEqual(fig.layout.yaxis.dtick, 1)
        self.assertEqual(fig.layout.paper_bgcolor, "rgba(0,0,0,0)")
        self.assertGreaterEqual(len(fig.layout.shapes), 22)   # bands + ideogram strip

    def test_hover_content(self):
        track = ct.prepare_chr_track_data(SAMPLE, min_traits=1)
        fig = ct.build_chr_pleiotropy_figure(track)
        hover = " ".join(h for t in traces(fig, "loci") for h in t.hovertext)
        self.assertIn("<b>rs3</b>", hover)
        self.assertIn("chr6:31,000,000 (hg19)", hover)
        self.assertIn("Traits: 5", hover)
        self.assertIn("HLA-X", hover)
        self.assertIn("Multi-Omics", hover)
        self.assertIn("Category: Tag SNP", hover)

    def test_stem_limit(self):
        track = ct.prepare_chr_track_data(SAMPLE, min_traits=1)
        fig = ct.build_chr_pleiotropy_figure(track, stem_limit=2)
        self.assertEqual(traces(fig, "stems"), [])
        self.assertFalse(fig.layout.meta["stems_drawn"])
        self.assertTrue(any(a.name == "stem_note" for a in fig.layout.annotations))
        self.assertEqual(sum(len(t.x) for t in traces(fig, "loci")), track.n_loci)

    def test_shared_positions_merge(self):
        same = records([
            ("rsA", "2", 500_000, 3, "A, B, C", "G1", ct.LD_PROXY, False),
            ("rsB", "2", 500_000, 3, "A, B, D", "G2", ct.LD_PROXY, False),
            ("rsC", "2", 500_000, 2, "A, B", "G1", ct.LD_PROXY, False),
        ])
        fig = ct.build_chr_pleiotropy_figure(ct.prepare_chr_track_data(same, min_traits=1), top_k=1)
        self.assertEqual(fig.layout.meta["n_heads"], 2)
        stems = traces(fig, "stems")[0]
        self.assertEqual(list(stems.y), [0, 3, None])           # one stem, tallest
        hover = " ".join(h for t in traces(fig, "loci") for h in t.hovertext)
        self.assertIn("2 SNPs at this position", hover)
        peaks = [a for a in fig.layout.annotations if a.name == "peak"]
        self.assertEqual([a.text for a in peaks], ["rsA +1 (G1)"])

    def test_peak_labels(self):
        track = ct.prepare_chr_track_data(SAMPLE, min_traits=1)
        peaks = [a for a in ct.build_chr_pleiotropy_figure(track, top_k=2).layout.annotations if a.name == "peak"]
        self.assertEqual(sorted(a.text for a in peaks), ["rs1 (GENE1)", "rs3 (HLA-X)"])
        none = [a for a in ct.build_chr_pleiotropy_figure(track, top_k=0).layout.annotations if a.name == "peak"]
        self.assertEqual(none, [])
        # one label per region: rs2 (1 Mb from rs1) and rs4 (2.5 Mb from rs3) stay unlabeled
        many = [a for a in ct.build_chr_pleiotropy_figure(track, top_k=50).layout.annotations if a.name == "peak"]
        self.assertEqual(sorted(a.text for a in many), ["rs1 (GENE1)", "rs3 (HLA-X)", "rs8 (XG)"])
        chr6 = ct.prepare_chr_track_data(SAMPLE, min_traits=1, chrom_filter="chr6")
        labels = [a.text for a in ct.build_chr_pleiotropy_figure(chr6, top_k=5).layout.annotations if a.name == "peak"]
        self.assertEqual(labels, ["rs3 (HLA-X)"])     # 2.5 Mb < 2.5% of chr6 (4.3 Mb)
        far = ct.prepare_chr_track_data(SAMPLE.assign(pos=SAMPLE["pos"].where(SAMPLE["rsid"] != "rs4", 120_000_000)),
                                        min_traits=1, chrom_filter="chr6")
        labels = [a.text for a in ct.build_chr_pleiotropy_figure(far, top_k=5).layout.annotations if a.name == "peak"]
        self.assertEqual(labels, ["rs3 (HLA-X)", "rs4"])

    def test_color_modes(self):
        track = ct.prepare_chr_track_data(SAMPLE, min_traits=1)
        alt = ct.build_chr_pleiotropy_figure(track, "chromosome")
        self.assertFalse(any(t.showlegend for t in traces(alt, "loci")))
        cat = ct.build_chr_pleiotropy_figure(track, "category")
        self.assertEqual({t.name: t.marker.color for t in traces(cat, "loci")}, ct.CATEGORY_COLORS)
        multi = ct.build_chr_pleiotropy_figure(track, "multiomics")
        by_name = {t.name: len(t.x) for t in traces(multi, "loci")}
        self.assertEqual(by_name, {ct.MULTI_YES: 2, ct.MULTI_NO: 3})
        with self.assertRaises(ValueError):
            ct.build_chr_pleiotropy_figure(track, "rainbow")

    def test_single_chromosome_axis(self):
        track = ct.prepare_chr_track_data(SAMPLE, min_traits=1, chrom_filter="chr6")
        fig = ct.build_chr_pleiotropy_figure(track)
        self.assertEqual(fig.layout.xaxis.title.text, "chr6 position (Mb, hg19)")
        self.assertAlmostEqual(fig.layout.xaxis.range[1], ct.HG19_LENGTHS["chr6"] / 1e6)
        self.assertEqual(sorted(x for t in traces(fig, "loci") for x in t.x), [31.0, 33.5])

    def test_approximate_marker(self):
        recs = SAMPLE.assign(approximate=SAMPLE["rsid"].eq("rs3"),
                             pos_source=[ct.SRC_CPG if r == "rs3" else ct.SRC_LDSC for r in SAMPLE["rsid"]])
        track = ct.prepare_chr_track_data(recs, min_traits=1)
        self.assertEqual(track.n_approximate, 1)
        fig = ct.build_chr_pleiotropy_figure(track)
        open_heads = sum(len(t.x) for t in traces(fig, "loci") if t.marker.symbol == "circle-open")
        self.assertEqual(open_heads, 1)
        self.assertEqual(sum(len(t.x) for t in traces(fig, "loci")), track.n_loci)
        # one legend entry per color group even when it is split into exact + approximate traces
        cat = ct.build_chr_pleiotropy_figure(track, "category")
        self.assertEqual(sorted(t.name for t in traces(cat, "loci") if t.showlegend), sorted(ct.CATEGORY_COLORS))
        hover = " ".join(h for t in traces(fig, "loci") for h in t.hovertext)
        self.assertIn("Approximate", hover)
        self.assertIn(ct.SRC_CPG, hover)

    def test_empty_figure(self):
        for track in (ct.prepare_chr_track_data(None),
                      ct.prepare_chr_track_data(SAMPLE, min_traits=99),
                      ct.prepare_chr_track_data(SAMPLE[SAMPLE["rsid"] == "rs5"], min_traits=1)):
            fig = ct.build_chr_pleiotropy_figure(track)
            self.assertEqual(len(fig.data), 0)
            self.assertEqual([a.name for a in fig.layout.annotations], ["empty"])

    def test_large_trait_counts_use_auto_ticks(self):
        many = records([(f"rs{i}", "3", 1_000 * (i + 1), 20 if i == 0 else 1, "A", "", None, False)
                        for i in range(3)])
        fig = ct.build_chr_pleiotropy_figure(ct.prepare_chr_track_data(many, min_traits=1))
        self.assertIsNone(fig.layout.yaxis.dtick)
        self.assertTrue(math.isclose(fig.layout.yaxis.range[0], -0.87))


if __name__ == "__main__":
    unittest.main()
