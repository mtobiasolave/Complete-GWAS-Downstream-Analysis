"""Tests for scripts/gprofiler_enrichment.py (on-demand g:Profiler enrichment in the Candidate Explorer).

All HTTP is mocked. The live smoke test is skipped unless RUN_LIVE_GPROFILER=1 (biit.cs.ut.ee):
    RUN_LIVE_GPROFILER=1 python -m unittest discover -s tests -k Live -v
"""

import copy
import json
import math
import os
import sys
import tempfile
import unittest
from unittest import mock

import pandas as pd
import requests

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

import gprofiler_enrichment as ge  # noqa: E402

QUERY = ["GENE_A", "NOTAGENE", "GENE_B", "gene_c", "GENE_A", "GENE_D"]


def term(source, native, name, p, term_size, query_size, inter, highlighted=None, significant=True):
    t = {"source": source, "native": native, "name": name, "p_value": p, "term_size": term_size,
         "query_size": query_size, "intersection_size": sum(1 for x in inter if x), "intersections": inter,
         "significant": significant, "query": "query_1"}
    if highlighted is not None:
        t["highlighted"] = highlighted
    return t


# Mirrors the live g:GOSt structure: intersections align with genes_metadata.query.query_1.ensgs (the
# unrecognised NOTAGENE and the duplicate GENE_A are not in it), NOT with query_metadata.queries.
RESPONSE = {
    "result": [
        term("GO:BP", "GO:0000001", "alpha process", 1e-5, 50, 4, [["IDA"], ["IEA"], [], ["IMP"]], True),
        term("GO:BP", "GO:0000002", "beta process", 0.0, 10, 4, [[], ["IEA"], ["IDA"], []], False),
        term("GO:MF", "GO:0000003", "gamma binding", 0.01, 200, 4, [["IEA"], [], [], []], False),
        term("REAC", "REAC:R-HSA-1", "Reactome pathway one", 0.002, 30, 3, [["REAC"], [], ["REAC"], []], False),
        term("KEGG", "KEGG:00001", "KEGG pathway one", 0.03, 100, 2, [[], ["KEGG"], [], ["KEGG"]]),
        term("WP", "WP:WP1", "Not significant", 0.2, 40, 2, [[], ["WP"], [], []], False, significant=False),
    ],
    "meta": {
        "query_metadata": {"queries": {"query_1": ["GENE_A", "GENE_B", "gene_c", "GENE_D", "NOTAGENE"]}},
        "genes_metadata": {"failed": ["NOTAGENE"], "ambiguous": {}, "duplicates": [],
                           "query": {"query_1": {"ensgs": ["E1", "E2", "E3", "E4"],
                                                 "mapping": {"GENE_A": ["E1"], "GENE_B": ["E2"], "gene_c": ["E3"],
                                                             "GENE_D": ["E4"]}}}},
        "version": "e114_test",
    },
}


class FakeResponse:
    def __init__(self, status=200, payload=None, text=None, headers=None):
        self.status_code = status
        self._payload = payload
        self.content = (text if text is not None else json.dumps(payload)).encode("utf-8")
        self.headers = headers or {"Content-Type": "application/json"}

    def json(self):
        if self._payload is None:
            raise ValueError("not JSON")
        return self._payload


class FakeSession:
    """Records POSTs; `outcomes` = list of FakeResponse or exception instances (last one repeats)."""
    def __init__(self, *outcomes):
        self.outcomes = list(outcomes) or [FakeResponse(payload=RESPONSE)]
        self.calls = []
        self.trust_env = False

    def post(self, url, json=None, timeout=None):
        self.calls.append({"url": url, "json": copy.deepcopy(json), "timeout": timeout})
        outcome = self.outcomes[min(len(self.calls), len(self.outcomes)) - 1]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def close(self):
        pass


def run(session, cache_dir, **kw):
    kw.setdefault("sources", ["GO:BP", "REAC", "KEGG"])
    return ge.run_gprofiler_enrichment(kw.pop("genes", QUERY), cache_dir=cache_dir, session=session,
                                       sleep=lambda s: None, **kw)


class PayloadTest(unittest.TestCase):
    def test_whole_genome_payload(self):
        p = ge.build_payload(QUERY, ["REAC", "GO:BP", "KEGG"])
        self.assertEqual(p["organism"], "hsapiens")
        self.assertEqual(p["query"], ["GENE_A", "GENE_B", "gene_c", "GENE_D", "NOTAGENE"])   # cleaned, deduplicated
        self.assertEqual(p["sources"], ["GO:BP", "KEGG", "REAC"])
        self.assertEqual((p["user_threshold"], p["significance_threshold_method"], p["domain_scope"]),
                         (0.05, "fdr", "annotated"))
        self.assertIs(p["no_evidences"], False)
        self.assertIs(p["highlight"], True)
        self.assertNotIn("background", p)

    def test_assay_background_payload(self):
        p = ge.build_payload(["B", "a"], ["GO:BP"], "custom_annotated", background=["Z", "a", "NA", "b", "A"],
                             method="g_SCS", threshold=0.01)
        self.assertEqual(p["domain_scope"], "custom_annotated")
        self.assertEqual(p["background"], ["a", "b", "Z"])                 # sorted, cleaned, case-deduplicated
        self.assertEqual((p["significance_threshold_method"], p["user_threshold"]), ("g_SCS", 0.01))
        self.assertIs(p["no_evidences"], False)

    def test_invalid_settings(self):
        for kw in ({"domain_scope": "custom"}, {"method": "bonferroni"}, {"sources": ["HP"]}):
            with self.subTest(kw):
                with self.assertRaises(ValueError):
                    ge.build_payload(["A"], **{"sources": ["GO:BP"], **kw})

    def test_clean_genes(self):
        self.assertEqual(ge.clean_genes("TP53, tp53;BRCA1\nNA  intergenic|ATM/ATM"), ["TP53", "BRCA1", "ATM"])
        self.assertEqual(ge.clean_genes(None), [])

    def test_session_ignores_proxy_env(self):
        real_create_session = ge.create_session
        self.assertFalse(real_create_session().trust_env)
        captured = []

        def factory():
            s = FakeSession()
            s.trust_env = real_create_session().trust_env
            captured.append(s)
            return s
        with tempfile.TemporaryDirectory() as d, mock.patch.object(ge, "create_session", factory):
            result = ge.run_gprofiler_enrichment(QUERY, ["GO:BP"], cache_dir=d)
        self.assertTrue(result.ok)
        self.assertEqual(len(captured), 1)
        self.assertFalse(captured[0].trust_env)
        self.assertEqual(captured[0].calls[0]["url"], ge.GPROFILER_URL)
        self.assertEqual(captured[0].calls[0]["timeout"], ge.TIMEOUT)

    def test_query_key(self):
        base = ge.query_key(QUERY, ["GO:BP", "REAC"])
        self.assertEqual(base, ge.query_key(list(reversed(QUERY)) + ["gene_a"], ["REAC", "GO:BP"]))
        self.assertNotEqual(base, ge.query_key(QUERY + ["GENE_E"], ["GO:BP", "REAC"]))
        self.assertNotEqual(base, ge.query_key(QUERY, ["GO:BP"]))
        self.assertNotEqual(base, ge.query_key(QUERY, ["GO:BP", "REAC"], method="g_SCS"))
        self.assertNotEqual(base, ge.query_key(QUERY, ["GO:BP", "REAC"], threshold=0.01))
        custom = ge.query_key(QUERY, ["GO:BP", "REAC"], "custom_annotated", background=["X", "Y"])
        self.assertNotEqual(base, custom)
        self.assertNotEqual(custom, ge.query_key(QUERY, ["GO:BP", "REAC"], "custom_annotated", background=["X"]))
        self.assertEqual(base, ge.query_key(QUERY, ["GO:BP", "REAC"], background=["ignored"]))   # whole genome


class ParseTest(unittest.TestCase):
    def setUp(self):
        self.terms, self.failed = ge.parse_gprofiler_results(RESPONSE)
        self.by_id = self.terms.set_index("term_id")

    def test_columns_and_order(self):
        self.assertEqual(list(self.terms.columns), ge.TERM_COLUMNS)
        self.assertEqual(self.terms["term_id"].tolist(),
                         ["GO:0000002", "GO:0000001", "REAC:R-HSA-1", "GO:0000003", "KEGG:00001"])   # p ascending
        self.assertNotIn("WP:WP1", self.by_id.index)                       # significant=False dropped
        self.assertEqual(self.failed, ["NOTAGENE"])

    def test_exact_overlapping_genes(self):
        self.assertEqual(self.by_id.loc["GO:0000001", "genes"], ["GENE_A", "GENE_B", "GENE_D"])
        self.assertEqual(self.by_id.loc["GO:0000002", "genes"], ["GENE_B", "gene_c"])
        self.assertEqual(self.by_id.loc["REAC:R-HSA-1", "genes"], ["GENE_A", "gene_c"])
        self.assertEqual(self.by_id.loc["KEGG:00001", "genes_display"], "GENE_B, GENE_D")
        for genes, k in zip(self.terms["genes"], self.terms["intersection_size"]):
            self.assertEqual(len(genes), k)

    def test_ambiguous_symbol_and_fallback(self):
        resp = copy.deepcopy(RESPONSE)
        resp["result"] = [term("REAC", "REAC:R-X", "x", 0.01, 5, 2, [[], [], ["REAC"]])]
        resp["meta"]["genes_metadata"]["query"]["query_1"] = {"ensgs": ["E1", "E5", "E6"],
                                                              "mapping": {"GENE_A": ["E1"], "GENE_X": ["E5", "E6"]}}
        self.assertEqual(ge.parse_gprofiler_results(resp)[0].loc[0, "genes"], ["GENE_X"])
        # without genes_metadata: deduplicated recognised query symbols (failed ones removed)
        resp = copy.deepcopy(RESPONSE)
        resp["meta"]["genes_metadata"] = {"failed": ["NOTAGENE"]}
        self.assertEqual(ge.parse_gprofiler_results(resp)[0].set_index("term_id").loc["GO:0000001", "genes"],
                         ["GENE_A", "GENE_B", "GENE_D"])

    def test_p_value_clamp_and_ratio(self):
        self.assertEqual(self.by_id.loc["GO:0000002", "p_value"], 0.0)
        self.assertAlmostEqual(self.by_id.loc["GO:0000002", "neg_log10_p"], 300.0)
        self.assertAlmostEqual(self.by_id.loc["GO:0000001", "neg_log10_p"], 5.0)
        self.assertAlmostEqual(self.by_id.loc["GO:0000001", "gene_ratio"], 0.75)
        self.assertAlmostEqual(self.by_id.loc["REAC:R-HSA-1", "gene_ratio"], 2 / 3)
        self.assertEqual(self.by_id.loc["GO:0000001", "overlap_label"], "3 / 50")
        self.assertTrue(all(math.isfinite(v) for v in self.terms["neg_log10_p"]))

    def test_highlighted_only_for_go(self):
        self.assertTrue(self.by_id.loc["GO:0000001", "highlighted"])
        self.assertFalse(self.by_id.loc["GO:0000002", "highlighted"])
        self.assertFalse(self.by_id.loc["KEGG:00001", "highlighted"])      # key absent in the response

    def test_malformed(self):
        for bad in (None, [], {"meta": {}}, {"result": "x"}):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    ge.parse_gprofiler_results(bad)
        misaligned = copy.deepcopy(RESPONSE)
        misaligned["result"][0]["intersections"] = [["IDA"]]
        with self.assertRaises(ValueError):
            ge.parse_gprofiler_results(misaligned)
        empty, failed = ge.parse_gprofiler_results({"result": [], "meta": {}})
        self.assertTrue(empty.empty)
        self.assertEqual(list(empty.columns), ge.TERM_COLUMNS)


class DriverFilterTest(unittest.TestCase):
    def test_driver_only_keeps_pathways(self):
        terms, _ = ge.parse_gprofiler_results(RESPONSE)
        kept = ge.filter_enrichment_results(terms, driver_only=True)
        self.assertEqual(sorted(kept["term_id"]), ["GO:0000001", "KEGG:00001", "REAC:R-HSA-1"])
        self.assertEqual(len(ge.filter_enrichment_results(terms, driver_only=False)), len(terms))
        self.assertEqual(ge.filter_enrichment_results(terms, sources=["REAC"])["term_id"].tolist(), ["REAC:R-HSA-1"])
        wp = pd.DataFrame([{**terms.iloc[0].to_dict(), "source": "WP", "term_id": "WP:1", "highlighted": False}])
        self.assertEqual(len(ge.filter_enrichment_results(wp, driver_only=True)), 1)
        self.assertTrue(ge.filter_enrichment_results(None, driver_only=True).empty)


class CacheTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def test_hit_miss_refresh(self):
        s = FakeSession()
        first = run(s, self.dir)
        self.assertTrue(first.ok and not first.from_cache)
        self.assertEqual(len(s.calls), 1)
        self.assertTrue(os.path.isfile(os.path.join(self.dir, f"{first.cache_key}.json")))
        same = run(s, self.dir, genes=list(reversed(QUERY)), sources=["KEGG", "REAC", "GO:BP"])
        self.assertTrue(same.ok and same.from_cache)
        self.assertEqual(len(s.calls), 1)
        pd.testing.assert_frame_equal(first.terms, same.terms)
        run(s, self.dir, genes=QUERY + ["GENE_E"])                         # genes changed -> miss
        self.assertEqual(len(s.calls), 2)
        run(s, self.dir, domain_scope="custom_annotated", background=["GENE_A", "GENE_B"])
        self.assertEqual(len(s.calls), 3)
        self.assertEqual(s.calls[-1]["json"]["background"], ["GENE_A", "GENE_B"])
        run(s, self.dir, domain_scope="custom_annotated", background=["GENE_A", "GENE_B", "GENE_C"])
        self.assertEqual(len(s.calls), 4)                                  # background changed -> miss
        refreshed = run(s, self.dir, force_refresh=True)
        self.assertEqual(len(s.calls), 5)
        self.assertFalse(refreshed.from_cache)
        self.assertTrue(run(s, self.dir).from_cache)

    def test_corrupt_cache_requeries(self):
        s = FakeSession()
        key = run(s, self.dir).cache_key
        with open(os.path.join(self.dir, f"{key}.json"), "w", encoding="utf-8") as f:
            f.write("{not json")
        again = run(s, self.dir)
        self.assertTrue(again.ok and not again.from_cache)
        self.assertEqual(len(s.calls), 2)

    def test_non_mhc_background_never_reuses_full_background_cache(self):
        """Candidate Explorer Non-MHC toggle: the assay background shrinks, so the cache key must change."""
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
        import candidate_explorer as ce
        dna = pd.DataFrame([("rsA", "A", False, "", "HLA-A, GENE_A", ""), ("rsB", "B", False, "", "GENE_A, GENE_B", ""),
                            ("rsC", "A", False, "", "HIST1H2BK", "")],
                           columns=["SNP", "TRAITS_PRESENT", "CONCORDANT", "CONCORDANT_GENES", "CPG_GENES_5KB",
                                    "GTEX_BRAIN_GENES"])
        loci = ce.build_candidate_locus_table(dna, None)
        pos = {"rsA": ("6", 29_910_000, "x"), "rsB": ("1", 1_000_000, "x"), "rsC": ("chr6", 27_100_000, "x")}
        full, non_mhc = ce.background_genes(loci), ce.background_genes(loci, True, pos)
        self.assertEqual((len(full), non_mhc), (4, ["GENE_A", "GENE_B"]))
        s = FakeSession()
        a = run(s, self.dir, domain_scope="custom_annotated", background=full)
        b = run(s, self.dir, domain_scope="custom_annotated", background=non_mhc)
        self.assertNotEqual(a.cache_key, b.cache_key)
        self.assertFalse(b.from_cache)                                  # a fresh query, not the full-background entry
        self.assertEqual(len(s.calls), 2)
        self.assertEqual(s.calls[1]["json"]["background"], ["GENE_A", "GENE_B"])
        self.assertEqual((a.settings["n_background"], b.settings["n_background"]), (4, 2))
        self.assertEqual(len(os.listdir(self.dir)), 2)
        again = run(s, self.dir, domain_scope="custom_annotated", background=list(reversed(non_mhc)))
        self.assertTrue(again.from_cache and again.cache_key == b.cache_key)   # sorted set -> same key

    def test_failures_not_cached(self):
        s = FakeSession(requests.exceptions.ConnectionError("dns"))
        self.assertFalse(run(s, self.dir).ok)
        self.assertEqual(os.listdir(self.dir), [])


class ErrorTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def test_connection_and_timeout(self):
        for exc in (requests.exceptions.ConnectionError("Name or service not known"),
                    requests.exceptions.ReadTimeout("read timed out")):
            with self.subTest(type(exc).__name__):
                s = FakeSession(exc)
                result = run(s, self.dir)
                self.assertFalse(result.ok)
                self.assertIn("Could not reach g:Profiler", result.error)
                self.assertIn("HPC", result.error)
                self.assertEqual(len(s.calls), ge.ATTEMPTS)
                self.assertTrue(result.terms.empty)

    def test_http_errors(self):
        bad = FakeResponse(400, {"message": "No legal source provided"})
        s = FakeSession(bad)
        result = run(s, self.dir)
        self.assertFalse(result.ok)
        self.assertIn("HTTP 400", result.error)
        self.assertEqual(len(s.calls), 1)                                  # 4xx: no retry
        s = FakeSession(FakeResponse(503, None, text="<title>Service Unavailable</title>",
                                     headers={"Content-Type": "text/html"}))
        result = run(s, self.dir)
        self.assertFalse(result.ok)
        self.assertIn("HTTP 503", result.error)
        self.assertEqual(len(s.calls), ge.ATTEMPTS)                        # retryable status
        s = FakeSession(FakeResponse(503, None, text="busy"), FakeResponse(payload=RESPONSE))
        self.assertTrue(run(s, self.dir).ok)                               # recovers on retry

    def test_malformed_json(self):
        for resp in (FakeResponse(200, None, text="<html>oops</html>"), FakeResponse(200, {"unexpected": 1})):
            with self.subTest(resp=resp.content[:20]):
                result = run(FakeSession(resp), self.dir)
                self.assertFalse(result.ok)
                self.assertTrue(result.error)

    def test_input_guards(self):
        s = FakeSession()
        self.assertIn("empty", run(s, self.dir, genes=["NA", "intergenic"]).error)
        self.assertIn("database", run(s, self.dir, sources=[]).error)
        self.assertIn("background", run(s, self.dir, domain_scope="custom_annotated", background=[]).error)
        self.assertEqual(s.calls, [])

    def test_proxy_fallback(self):
        proxy = FakeSession(FakeResponse(payload=RESPONSE))
        with mock.patch.object(ge, "create_session", lambda: FakeSession(requests.exceptions.ConnectionError("x"))), \
                mock.patch.object(ge, "environ_proxies", lambda url=ge.GPROFILER_URL: {"https": "http://proxy:8080"}), \
                mock.patch.object(ge.requests, "Session", lambda: proxy):
            result = ge.run_gprofiler_enrichment(QUERY, ["GO:BP"], cache_dir=self.dir, sleep=lambda s: None)
        self.assertTrue(result.ok and result.via_proxy)
        self.assertEqual(len(proxy.calls), 1)
        with mock.patch.object(ge, "create_session", lambda: FakeSession(requests.exceptions.ConnectionError("x"))), \
                mock.patch.object(ge, "environ_proxies", lambda url=ge.GPROFILER_URL: {}):
            result = ge.run_gprofiler_enrichment(QUERY, ["GO:BP"], cache_dir=self.dir, sleep=lambda s: None,
                                                 force_refresh=True)
        self.assertFalse(result.ok)


class DotPlotTest(unittest.TestCase):
    def setUp(self):
        self.terms, _ = ge.parse_gprofiler_results(RESPONSE)

    def points(self, fig):
        return [(y, x) for t in fig.data for x, y in zip(t.x, t.y)]

    def test_neg_log10_mode(self):
        fig = ge.build_enrichment_dotplot(self.terms, "neg_log10_p", top_n=20)
        self.assertEqual(fig.layout.meta["shown"], 5)
        self.assertEqual(fig.layout.xaxis.title.text, "-log10(p_adj)")
        self.assertEqual(fig.layout.yaxis.categoryarray[-1], "GO:0000002")   # most significant at the top
        self.assertEqual(len(fig.layout.shapes), 1)                          # threshold line
        self.assertAlmostEqual(fig.layout.shapes[0].x0, -math.log10(0.05))
        self.assertEqual({t.name for t in fig.data}, {"GO:BP", "GO:MF", "REAC", "KEGG"})
        self.assertEqual(fig.layout.paper_bgcolor, "rgba(0,0,0,0)")
        go_bp = next(t for t in fig.data if t.name == "GO:BP")
        self.assertEqual(go_bp.marker.color, ge.SOURCE_COLORS["GO:BP"])
        self.assertEqual(go_bp.marker.symbol, ge.SOURCE_SYMBOLS["GO:BP"])

    def test_gene_ratio_mode(self):
        fig = ge.build_enrichment_dotplot(self.terms, "gene_ratio", top_n=20)
        self.assertEqual(fig.layout.xaxis.title.text, "Gene ratio")
        self.assertEqual(len(fig.layout.shapes), 0)
        points = dict(self.points(fig))
        self.assertAlmostEqual(points["GO:0000001"], 0.75)
        self.assertEqual(fig.layout.yaxis.categoryarray[-1], "KEGG:00001")   # ratio 1.0 at the top

    def test_top_n_and_sizes(self):
        fig = ge.build_enrichment_dotplot(self.terms, top_n=2)
        self.assertEqual(sorted(y for y, _ in self.points(fig)), ["GO:0000001", "GO:0000002"])
        self.assertEqual((fig.layout.meta["shown"], fig.layout.meta["total"]), (2, 5))
        sizes = [s for t in ge.build_enrichment_dotplot(self.terms).data for s in t.marker.size]
        self.assertTrue(all(10 <= s <= 28 for s in sizes))
        self.assertGreater(ge.build_enrichment_dotplot(self.terms, top_n=40).layout.height, 0)

    def test_hover_and_labels(self):
        long = self.terms.copy()
        long.loc[0, "term_name"] = "an extremely long gene ontology biological process term name that goes on and on"
        fig = ge.build_enrichment_dotplot(long)
        labels = list(fig.layout.yaxis.ticktext)
        self.assertTrue(any(l.endswith("…") and len(l) <= ge.LABEL_MAX for l in labels))
        hover = " ".join(h for t in fig.data for h in t.customdata)
        self.assertIn("an extremely long gene ontology biological process term name that goes on and on", hover)
        self.assertIn("GO:0000001", hover)
        self.assertIn("GENE_A, GENE_B, GENE_D", hover)
        self.assertIn("Overlap: 3 / 50 (Gene ratio: 75.0%)", hover)
        self.assertIn("GO driver: Yes", hover)
        self.assertIn("GO driver: n/a (pathway source)", hover)
        self.assertIn("p_adj = 1.00e-05", hover)

    def test_colliding_labels_and_single_source_legend(self):
        long = "Defective HDR through Homologous Recombination Repair (HRR) due to "
        labels = ge.term_labels([long + "BRCA1 loss", long + "PALB2 loss", "short"], ["R-1", "R-2", "R-3"])
        self.assertEqual(len(set(labels)), 3)
        self.assertTrue(labels[0].endswith("(R-1)") and labels[1].endswith("(R-2)"))
        self.assertEqual(labels[2], "short")
        only_go = self.terms[self.terms["source"] == "GO:BP"]
        self.assertTrue(ge.build_enrichment_dotplot(only_go).layout.showlegend)

    def one_term(self, p=3.78e-5, ratio=0.02):
        term = self.terms.iloc[[0]].copy()
        term["source"], term["term_id"], term["p_value"] = "WP", "WP:WP4949", p
        term["neg_log10_p"], term["gene_ratio"] = -math.log10(p), ratio
        return term

    def assert_tight_range(self, fig, max_x, cap=None, floor=None):
        lo, hi = fig.layout.xaxis.range
        self.assertEqual(lo, 0)
        self.assertIs(fig.layout.xaxis.autorange, False)
        # Autoscale / double-click fall back to autorange: it must stay non-negative as well
        self.assertEqual(fig.layout.xaxis.rangemode, "tozero")
        self.assertEqual((fig.layout.xaxis.minallowed, fig.layout.xaxis.autorangeoptions.minallowed), (0, 0))
        self.assertGreaterEqual(hi, max_x)
        if cap is not None:
            self.assertLessEqual(hi, cap)
        self.assertLessEqual(hi, max(max_x * ge.X_PAD, floor or 0) + 1e-9)
        self.assertTrue(all(v >= 0 for t in fig.data for v in t.x))

    def test_single_term_neg_log10_range(self):
        fig = ge.build_enrichment_dotplot(self.one_term(), "neg_log10_p")
        max_x = -math.log10(3.78e-5)                                   # 4.42
        self.assert_tight_range(fig, max_x, floor=ge.NEG_LOG10_MIN_UPPER)
        self.assertAlmostEqual(fig.layout.xaxis.range[1], max_x * ge.X_PAD)
        self.assertLess(fig.layout.shapes[0].x0, fig.layout.xaxis.range[1])   # threshold line inside the range
        # barely significant: the threshold line, not the point, sets the range; minimum upper bound 2.0
        weak = ge.build_enrichment_dotplot(self.one_term(p=0.04), "neg_log10_p")
        self.assertEqual(list(weak.layout.xaxis.range), [0, ge.NEG_LOG10_MIN_UPPER])
        self.assertAlmostEqual(ge.dotplot_x_range([3.0], "neg_log10_p", 1e-4)[1], 4 * ge.X_PAD)

    def test_single_term_gene_ratio_range(self):
        fig = ge.build_enrichment_dotplot(self.one_term(ratio=0.02), "gene_ratio")
        self.assert_tight_range(fig, 0.02, cap=1.0, floor=ge.GENE_RATIO_MIN_UPPER)
        self.assertAlmostEqual(fig.layout.xaxis.range[1], 0.02 * ge.X_PAD)
        full = ge.build_enrichment_dotplot(self.one_term(ratio=1.0), "gene_ratio")
        self.assertEqual(list(full.layout.xaxis.range), [0, 1.0])                   # capped at the scale maximum
        self.assertTrue(all(t.cliponaxis is False for t in full.data))       # edge marker drawn whole
        self.assertEqual(ge.dotplot_x_range([0.001], "gene_ratio"), [0, ge.GENE_RATIO_MIN_UPPER])

    def test_tied_x_values_never_negative(self):
        tied = self.terms.copy()
        tied["p_value"], tied["neg_log10_p"], tied["gene_ratio"] = 1e-3, 3.0, 0.4
        for mode, max_x, cap in (("neg_log10_p", 3.0, None), ("gene_ratio", 0.4, 1.0)):
            with self.subTest(mode=mode):
                fig = ge.build_enrichment_dotplot(tied, mode)
                self.assert_tight_range(fig, max_x, cap=cap)
                self.assertAlmostEqual(fig.layout.xaxis.range[1], max_x * ge.X_PAD)
        self.assertEqual(ge.dotplot_x_range([], "neg_log10_p"), [0, ge.NEG_LOG10_MIN_UPPER])

    def test_compact_height_for_few_terms(self):
        one = ge.build_enrichment_dotplot(self.one_term()).layout.height
        five = ge.build_enrichment_dotplot(self.terms).layout.height
        self.assertLess(one, 320)                                            # old fixed minimum
        self.assertGreaterEqual(one, 70 + 30 + 22)                           # legend (1 source) still fits
        self.assertLessEqual(one, five)
        self.assertGreaterEqual(ge.dotplot_height(1, 6), 70 + 30 + 22 * 6)   # 6-source legend fits
        self.assertEqual(ge.dotplot_height(40, 1), 90 + 26 * 40)
        self.assertEqual(ge.dotplot_height(100, 1), 1200)

    def test_many_genes_truncated_in_hover(self):
        self.assertIn("(+10 more)", ge._genes_hover([f"G{i}" for i in range(50)]))

    def test_empty_and_errors(self):
        for empty in (pd.DataFrame(columns=ge.TERM_COLUMNS), None):
            fig = ge.build_enrichment_dotplot(empty)
            self.assertEqual(len(fig.data), 0)
            self.assertEqual([a.name for a in fig.layout.annotations], ["empty"])
            self.assertEqual(fig.layout.meta["shown"], 0)
        with self.assertRaises(ValueError):
            ge.build_enrichment_dotplot(self.terms, "fold")


class GuideTest(unittest.TestCase):
    def test_guide_covers_every_source_and_setting(self):
        self.assertEqual(list(ge.SOURCE_GUIDE), list(ge.SOURCES))
        md = ge.database_guide_markdown()
        lines = md.splitlines()
        self.assertEqual(lines[0], "| Code | Database: what it captures |")
        rows = [line for line in lines[2:] if line.startswith("| `")]
        self.assertEqual([r.split("`")[1] for r in rows], list(ge.SOURCES))
        self.assertTrue(all(r.count("|") == 3 for r in rows))          # no stray pipes inside cells
        bullets = [line for line in lines if line.startswith("- ")]
        self.assertEqual(len(bullets), 3)
        for word in ("Assay background", "g:SCS", "GO driver terms only", "Exclude extended MHC", "chr6:25–34 Mb"):
            self.assertIn(word, md)


@unittest.skipUnless(os.environ.get("RUN_LIVE_GPROFILER") == "1", "set RUN_LIVE_GPROFILER=1 to query biit.cs.ut.ee")
class LiveGprofilerTest(unittest.TestCase):
    def test_live_query(self):
        with tempfile.TemporaryDirectory() as d:
            result = ge.run_gprofiler_enrichment(["TP53", "BRCA1", "BRCA2", "ATM", "CHEK2", "NOTAGENE1"],
                                                 ["GO:BP", "REAC"], cache_dir=d)
            self.assertTrue(result.ok, result.error)
            self.assertGreater(result.n_terms, 0)
            self.assertIn("NOTAGENE1", result.unrecognized)
            for genes, k in zip(result.terms["genes"], result.terms["intersection_size"]):
                self.assertEqual(len(genes), k)
            self.assertTrue(result.terms.query("source == 'GO:BP'")["highlighted"].any())
            self.assertTrue(ge.run_gprofiler_enrichment(["TP53", "BRCA1", "BRCA2", "ATM", "CHEK2", "NOTAGENE1"],
                                                        ["GO:BP", "REAC"], cache_dir=d).from_cache)


if __name__ == "__main__":
    unittest.main()
