# AGENTS.md: technical reference for AI agents (gc_automated_pipeline)

Current-state facts and do-not-break rules for agents working in this repository. Human-facing setup
and usage live in `README.md`; do not duplicate them here. Claude Code loads this file through `CLAUDE.md`.

## 1. Stack
- Snakemake 9.24 workflow (`Snakefile`) + Streamlit 1.66 dashboard (`app.py`) + Plotly 7.1, Python 3.12,
  pandas 3.0, numpy 2.5, requests 2.34 / urllib3 2.8. One conda env for everything: `envs/snakemake9.yaml`
  (`snakemake9_env`, conda-forge + bioconda, `nodefaults`), including `snakemake-executor-plugin-slurm` 2.8.
- LDSC is NOT vendored: it is the sibling checkout `../ldsc` (CBIIT/ldsc 6c67395) plus
  `patches/ldsc_python3.patch` (Python 3 / pandas 3 fixes in 4 files: `ldscore/parse.py`,
  `ldscore/regressions.py`, `ldscore/sumstats.py`, `munge_sumstats.py`, incl. reading `.gz` headers in text mode).
- Genome build: hg19 / GRCh37 everywhere (CpG coordinates, GENCODE v19 TSS, UCSC hg19, Ensembl GRCh37 server).

## 2. Module map
| Path | Role |
|---|---|
| `Snakefile` | Targets `all`, `dna`, `rna`, `munge`, `rg`, `h2`; rules below; loads `config.yaml`, then `config_local.yaml` if present |
| `app.py` | Dashboard (sections: constants, run launching/monitor, cached loaders and filters, UpSet, SNP effect inspector, munge/rg/h2 helpers, navigation/CSS, page) |
| `config.yaml` | HPC defaults (all keys documented inline); `config_local.yaml` = git-ignored local overrides |
| `profiles/slurm/config.yaml` | Slurm executor profile (partition `irbio01`, `slurm-logdir: logs/slurm`, per-rule `set-resources`) |
| `.streamlit/config.toml` | Git-ignored (whole `.streamlit/`), local only: `port = 8502`, `toolbarMode = "viewer"` |
| `scripts/common_utils.py` | `PROJECT_ROOT`; GWAS discovery (`GWAS_SUFFIXES`, `discover_gwas`); `open_text_auto` / `is_gzipped` (gzip/BGZF by magic bytes); `HEADER_ALIASES` + `detect_column`; streaming extraction (`extract_matching_gwas_df`, `gwas_lookup`, `gwas_overlap_bh`); `bh_fdr`; `join_unique_clean`; `create_http_session` (urllib3 retries, GTEx); JSON caches; `read_gwas_header`, `MUNGE_ALIASES`, `MUNGE_N_ALIASES`, `munge_column_flags` |
| `scripts/overlap_dna_asm.py` | A1: tag-SNP overlap + BH, then LD-proxy expansion |
| `scripts/map_cpg_tss.py` | A2: CpG -> genes with TSS <= `dna.tss_distance_cutoff` (5 kb) |
| `scripts/lookup_gtex_brain_eqtls.py` | A3: GTEx v10 brain eQTLs (13 tissues), BH-significant SNPs only, cache `results/.cache/gtex_eqtl_cache.json` |
| `scripts/compare_tss_gtex.py` | A4: CpG gene == GTEx eQTL gene concordance |
| `scripts/pleiotropy.py` | A5 / B3: `--mode dna` / `--mode rna` cross-trait tables |
| `scripts/overlap_rna_m6a.py` | B1: RNA m6A SNP overlap + BH |
| `scripts/annotate_rna_genes.py` | B2 CLI (`--source ucsc|ensembl`), one job for all traits |
| `scripts/rna_genes_common.py` | Shared B2 network/cache code: `create_session` (`trust_env = False`, no hidden retries), `ApiClient` (timeouts, pacing, backoff + jitter, Retry-After), server `check` with proxy fallback, `ascii_safe`, atomic JSON writes, per-source caches |
| `scripts/rna_genes_ucsc.py` / `scripts/rna_genes_ensembl.py` | B2 backends: UCSC REST hg19 (dbSNP positions, GENCODE V19 tracks, ~1 req/s) / Ensembl VEP GRCh37 (`/info/ping` fail-fast, batches of 25, 2 workers) |
| `scripts/ldsc_rg_summary.py` | rg pair selection (`rg_pairs`, `pair_stem`, `PAIR_SEP = "__"`), log parsing, `add_fdr`, `write_summary` |
| `scripts/ldsc_h2_summary.py` | h2 flags/validation (`h2_flags`, `validate_prevalence`), log parsing (observed + liability), munge-N reuse (`munge_n_config`, `munge_n_source`), `write_summary` |
| `scripts/job_status.py` | Per-job status for munge/rg/h2 tabs from run logs, run state, `squeue`, LDSC log content |
| `scripts/snp_effects.py` | SNP Effect & Direction Inspector: read-only raw-GWAS extraction, allele harmonization, concordance; cache `results/.cache/snp_effects/` |
| `scripts/gwas_preview.py` | Bounded 10-row raw GWAS preview (Pipeline tab) |
| `scripts/rg_matrix.py` | Lower-triangular All-vs-all rg matrix data (`lower_triangle`, `RgMatrix.mask/gaps`) |
| `scripts/rg_network.py` | rg Network Graph: `build_rg_network` (dedup, significance / abs(rg) / sign filters, node stats, deterministic weighted label-propagation clusters), `layout_positions` (seeded NumPy Fruchterman-Reingold or circular), `node_sizes`, `build_rg_network_figure`; pure NumPy/Plotly, no networkx |
| `scripts/chr_pleiotropy_track.py` | Chromosome Pleiotropy Track: `HG19_LENGTHS`, `normalize_chrom`, `chrom_offsets`, local position readers (`read_table_positions`, `read_cache_positions`, `read_ldscore_positions`, `merge_position_sources`, `cpg_position`, `read_tag_snps`), `prepare_chr_track_data`, `build_chr_pleiotropy_figure`; no network code |
| `scripts/dashboard_nav.py` | Dashboard navigation model (no Streamlit import): `MAIN_TABS` / `TAB_*`, `TAB_VIEWS` / `VIEW_*` / `VIEW_KEYS`, `ROADMAP`, `step_header_text`, `resolve_tab` + `LEGACY_TABS` (older tab labels -> (tab, view)), `valid_view` (pill guard), `next_targets` (footer) |
| `scripts/candidate_explorer.py` | Candidate Explorer: `build_candidate_locus_table` (one row per rsID, DNA + RNA, informational evidence attributes), `Criteria` (`min_traits`, `required_traits`, `gene_query`, `exclude_mhc`) + `filter_candidates` (fixed order, funnel dict, criteria summary; optional `positions`), extended-MHC helpers (`MHC_*`, `chrom_id`, `in_extended_mhc`, `mhc_status`, `background_genes`; reuses `chr_pleiotropy_track.normalize_chrom` / `parse_position`), `format_funnel`, `derive_candidate_genes`, `build_candidate_sankey_figure` (`SankeyBuilder`, detailed / compact); no weights, no network code |
| `scripts/gprofiler_enrichment.py` | On-demand g:Profiler enrichment (Candidate Explorer): `build_payload` / `query_key` (SHA-256), `run_gprofiler_enrichment` (POST g:GOSt via `rna_genes_common.create_session`, never raises -> `EnrichmentResult`), `parse_gprofiler_results`, `filter_enrichment_results`, `build_enrichment_dotplot` (explicit x range from 0 via `dotplot_x_range`, also under Autoscale; `dotplot_height` compact for few terms); cache `results/.cache/gprofiler/` |
| `scripts/upset_plot.py` | Cross-trait UpSet: `clean_items`, `trait_item_sets`, `compute_upset` (exclusive intersections), `upset_figure` (2x2 Plotly) |
| `scripts/run_pipeline.py` | Launcher used by `app.py` and the sbatch controller (`python -m snakemake <target> --rerun-incomplete ...`) |
| `scripts/run_pipeline.sbatch` | Slurm controller job (`--partition=irbio01`, log `logs/runs/controller_%j.log`) |
| `scripts/ldsnps_filtering.py`, `scripts/tss_fetching.py` | Standalone reference builders (Excel -> `DNA_ASM_mapping_table.tsv`; GENCODE v19 GTF -> `gencode_v19_gene_tss.tsv`); not pipeline steps |
| `patches/ldsc_python3.patch` | Patch for `../ldsc` (see invariants) |

Tests (`tests/`, unittest, each file inserts `scripts/` on `sys.path`; no shared helpers module):
`test_annotate_rna_genes.py` (both RNA backends, offline fakes + 2 opt-in live classes), `test_candidate_explorer.py`,
`test_dashboard_nav.py` (tabs, headers, legacy labels, pill guard, footer targets),
`test_chr_pleiotropy_track.py`, `test_gprofiler_enrichment.py` (mocked HTTP + 1 opt-in live class), `test_gwas_preview.py`,
`test_gz_inputs.py` (.gz/.bgz across modules + LDSC munge), `test_job_status.py`, `test_ldsc_h2_summary.py`,
`test_rg_matrix.py`, `test_rg_network.py`, `test_snp_effects.py`, `test_summary_writers.py` (in-process rg/h2 writers, >8,191-char inputs),
`test_upset_plot.py`.

## 3. Snakefile
- Track A rules: `overlap_dna_asm` -> `map_cpg_to_tss_genes`, `lookup_gtex_brain_eqtls` -> `compare_tss_and_gtex_genes` -> `pleiotropy_dna`.
- Track B rules: `overlap_rna_m6a` -> `annotate_rna_genes` (all traits, one job) -> `pleiotropy_rna`.
- LDSC rules: `munge_sumstats`; `ldsc_rg` (one job per pair) -> `rg_summary`; `ldsc_h2` (one per trait) -> `h2_summary`.
  `rg_summary` / `h2_summary` are `run:` blocks calling `write_summary` in-process (see portability).
- Traits: every file in `raw_data_dir` matching `GWAS_SUFFIXES` (+ `gwas_sumstats`), restricted by config
  `traits` (list or `"A,B"` string). Trait names must not contain `__` (pair separator, wildcard constraint).
- rg pairs: config `rg: {traits, target}` (empty target = all-vs-all); h2 traits: config `h2.traits`.
- `ancient()` on the LDSC scripts and reference: updating `../ldsc` must not force re-runs.
- `localrules`: targets, summaries, pleiotropy rules. Shell rules call `{PYTHON}` = quoted POSIX path of
  `sys.executable` (the Snakemake interpreter; Slurm jobs inherit the env with `--export=ALL`).
- The RNA source is validated at parse time (`ucsc` | `ensembl`); server/cache keys are read as
  `rna.{source}_server` / `rna.{source}_cache_file` (f-strings: not dead keys).

## 4. Dashboard architecture (`app.py`)
- Navigation model lives in `scripts/dashboard_nav.py` (pure, unit-tested): 5 main tabs, one per roadmap step
  (`MAIN_TABS` = `ROADMAP` order, no emojis): `1 · Pipeline`, `2 · DNA / RNA Methylation`, `3 · Candidate Explorer`,
  `4 · Munge Sumstats`, `5 · Heritability & Genetic Correlations`. Steps 2 and 5 hold views (`TAB_VIEWS`):
  `DNA Methylation` (default) / `RNA Methylation` / `Multi-Omics Overlap`, and `Heritability (h²)` (default) /
  `Genetic Correlations (rg)`. Always refer to them through the `TAB_*` / `VIEW_*` constants. Step headers:
  `step_header_text` -> `Step X of 5 · <name>` (`tab_name` splits on the first `" · "`). No sidebar
  (`initial_sidebar_state="collapsed"` is a harmless leftover).
- `st.tabs(MAIN_TABS, key="main_tab", on_change="rerun")`; roadmap cards and "Next step" buttons call
  `go_to_tab(tab, view=None)`, which sets `st.session_state["main_tab"]` and, for Steps 2 / 5, the view key.
  Main tab content is NOT gated on `.open`: every main tab renders on every run, so cross-tab values (selected
  traits, engine, cores) persist and the Candidate Explorer never depends on a Step 2 view having been shown.
- View pills (`view_selector`): `st.segmented_control(required=True)` keyed `methylation_view` (Step 2) /
  `ldsc_view` (Step 5), drawn under the step header; `dashboard_nav.valid_view` repairs a `None` or stale value
  before the widget is created (last valid view in `_<key>_last`, then the default), so a tab is never blank.
  Lazy rendering: `if / elif` on the pill calls ONE view function (`dna_methylation_view`, `rna_methylation_view`,
  `multiomics_overlap_view`, `heritability_view`, `genetic_correlation_view`); the others do not run. Streamlit
  drops the state of widgets that are not rendered, so every keyed value widget inside these views (and in
  `trait_sharing_filter`, `upset_section`, `chr_track_section`, `snp_effect_inspector`, `rg_network_section`, the
  rg / h2 log viewers) passes `persist_state="page"`; keep doing that for new widgets there. `st.data_editor` has
  no `persist_state`: the h2 prevalence editor mirrors its values in `h2_prev_values` and re-seeds from it.
  `rna_gene_source` (RNA view) is read by the Pipeline tab while hidden, which `persist_state` allows.
- Legacy tab labels: `restore_tab_state()` runs before `st.tabs`; `dashboard_nav.resolve_tab` maps labels of the
  previous 8-tab scheme (`2 · RNA Methylation`, `4 · Genetic Correlations (rg)`, ...) and the older emoji labels
  (`LEGACY_TABS`, then name fragments) to `(main tab, view)` and preselects the view pill; unknown -> Pipeline.
- "Next step" footer (`next_step_footer(tab, text, view)`, `dashboard_nav.next_targets`): *Continue: <next view>*
  within Steps 2 / 5, plus the primary `Step N · <title>` button to the next step; keys `next_step_<step>[_<view
  index>]_{within,stage,restart}`.
- The roadmap (5 cards) is drawn last into `roadmap_slot` (it needs the Pipeline tab's trait selection and the
  Candidate Explorer handoff). Stage status badges come from result files only (cheap checks); Step 3 = handoff
  SNP / gene counts (not started without pleiotropy tables).
- Run strip: `run_monitor` in an `st.fragment` (`run_every=3` while a run is active), rendered in the open tab;
  "Last run" summary, progress, collapsed "View log" expander, red `⛔ Cancel run` (key `cancel_<run_id>`).
- Runs: `start_run` writes `logs/runs/<run_id>.log` + status file. Local engine: `sys.executable
  scripts/run_pipeline.py` (Windows `CREATE_NEW_PROCESS_GROUP`, POSIX `start_new_session`); HPC engine:
  `sbatch --parsable scripts/run_pipeline.sbatch`. HPC is preselected when `sbatch` is on PATH. Cancel:
  `scancel` / `taskkill /T /F` / `killpg`. `run_status`: exit-code file, then `squeue` (error -> "unknown",
  never "failed"), then local process liveness. Finished runs trigger one full-page rerun.
- Step 2 views: pleiotropy tables loaded once (`load_pleiotropy`, `st.cache_data` keyed on mtime);
  `trait_sharing_filter` (keys `{dna,rna,multi}_traits`, `_known_traits`, `_min_n`; newly seen traits are
  auto-selected) -> search -> table + TSV export -> UpSet section (keys `{dna,rna,multiomics}_upset_*`) ->
  Chromosome Pleiotropy Track and SNP Effect & Direction Inspector (DNA and RNA views only). Multi-Omics = SNPs in both pleiotropy tables
  (`load_multiomics`, trait list = union of both tracks). RNA source selectbox (key `rna_gene_source`,
  initialized from config at startup) lives in the RNA view and applies to the next run.
- UpSet: built in memory from the tab's filtered table and selected traits; each item counted once in its
  exact trait combination; genes count for a trait when any of their SNPs is significant there. DNA gene sets:
  `CONCORDANT_GENES` / `CPG_GENES_5KB` / `GTEX_BRAIN_GENES`; Multi-Omics adds RNA `GENES` mapped by SNP.
  No tag/proxy split is possible (the pleiotropy tables have no such column).
- Chromosome Pleiotropy Track (`chr_track_section`, keys `{dna,rna}_chr_track_*`): built from the tab's filtered
  table (y = `N_SELECTED`). hg19 positions come ONLY from local files, never HTTP (`chr_position_stamps` ->
  cached `local_snp_positions`, priority: `rna_sig_genes.tsv` CHR/POS, UCSC rsID-position cache, UCSC / Ensembl gene
  caches, LDSC LD-score files `ldsc.ld_ref_chr`). DNA tables have no SNP positions: unmatched DNA SNPs are
  reported as unmapped, or (opt-in checkbox) drawn at the lower-median hg19 position of their CpGs, flagged
  approximate. Tag SNP = `TAG_SNP` of `dna.mapping_table`; Multi-Omics = SNP in both pleiotropy tables.
- Candidate Explorer tab, Step 3 (`candidate_explorer_section`, keys `cand_exp_*`): counts every trait of the loaded
  pleiotropy tables (`effect_traits`; no own trait selection). Locus table from the loaded tables
  (`candidate_locus_table`, cached on mtimes): DNA `SNP`, `TRAITS_PRESENT`, `CPG_GENES_5KB` (TSS), `GTEX_BRAIN_GENES`
  (eQTL), `CONCORDANT` / `CONCORDANT_GENES`; RNA `SNP`, `TRAITS_PRESENT`, `GENES`; Tag SNP = `TAG_SNP` of
  `dna.mapping_table`. Genes are split on `,;|/`, `NA` / `intergenic` dropped, deduplicated case-insensitively (HGNC
  spelling kept, e.g. C2orf15). Exactly three filters in one keyed container (`cand_exp_filters`): `cand_exp_min_traits`
  (slider), `cand_exp_required` (multiselect), `cand_exp_search` (rsID / gene substring, case-insensitive); applied in
  that order by `filter_candidates`. Layers, Tag SNP, TSS, eQTL, concordance and RNA-gene columns are informational
  only (not filters); derived genes = every mapped gene of the passing SNPs. Funnel (`format_funnel`): loaded SNPs
  (DNA / RNA / both counts) -> one step per active filter -> `Final: X SNPs (Y unique genes)`; criteria summary e.g.
  "Minimum traits >= 2 | Must include trait(s): A | Search: x", or "All loaded SNPs (no filters active)". Sankey modes
  detailed / compact; nodes use `align="left"` (columns stay fixed when a node has no outgoing link).
- Non-MHC sensitivity toggle (`cand_exp_exclude_mhc`, default off = baseline unchanged): `Criteria.exclude_mhc` drops
  SNPs with a local GRCh37/hg19 position in the extended MHC, `MHC_CHROM = "6"`, `MHC_START_HG19 = 25_000_000` to
  `MHC_END_HG19 = 34_000_000` (both inclusive; `in_extended_mhc`, chromosome via `chrom_id`: 6 / "chr6" / "6.0" -> "6").
  Applied first (funnel step `Non-MHC (−N in chr6:25–34 Mb)`), but appended last to the criteria summary
  (`Excl. extended MHC (chr6:25–34 Mb)`). SNP positions = the chromosome track's local sources (`local_snp_positions`
  + `chr_position_stamps`, same priority), never TSS / CpG positions, never HTTP at render time. A SNP without a
  local position is KEPT (`mhc_status` = unmapped) and counted in `funnel["mhc_unmapped"]` (caption). DNA tables
  have no SNP coordinates: DNA positions come from LDSC HapMap3 and from `ucsc_hg19_rsid_positions.json`, which
  also holds exact dbSNP positions of the DNA SNPs missing from HapMap3 (filled once by a UCSC `/search` lookup with
  `rna_genes_ucsc.resolve_positions`; the cache is git-ignored, so a fresh checkout or the HPC needs it copied or
  re-filled, otherwise those SNPs count as unmapped).
- Downstream handoff contract: `st.session_state["candidate_explorer_selection"]` (`CANDIDATE_SELECTION_KEY`) =
  `{snps: sorted rsIDs, genes: sorted symbols, criteria_summary: str, snps_df, genes_df, traits: counted traits,
  exclude_mhc: bool, background_genes: assay background (every mapped gene of the loaded SNPs before trait / search
  filters, non-MHC SNPs only when exclude_mhc)}`, rewritten on every run of the tab. Downstream features read it; keep the keys stable.
- Pathway & GO Enrichment (g:Profiler) at the bottom of the Candidate Explorer tab (`gprofiler_section`, keys
  `cand_exp_gprof_*`, result in session state `cand_exp_gprof_result` = {key: query hash, result}): input = handoff
  `genes` (or a pasted list from the collapsed expander), queried ONLY on *Run enrichment* (never on widget changes).
  Settings: databases (`GO:BP`, `GO:MF`, `GO:CC`, `REAC`, `KEGG`, `WP`; default GO:BP + REAC + KEGG), background
  `annotated` (whole genome) or `custom_annotated` (assay background = every mapped gene of the loaded locus table),
  correction `fdr` (BH, default) or `g_SCS`, threshold 0.05. The assay background is the handoff `background_genes`
  (label shows its count, "non-MHC" when the toggle is on); a pasted custom list is never SNP-filtered. The disk cache
  key hashes the sorted background, and the stale check key adds `|non_mhc=<bool>` so flipping the toggle always
  flags the shown result. Payload always has `no_evidences: false` (per-term
  `intersections`) and `highlight: true` (without it g:Profiler returns no `highlighted` flag). Exact overlapping genes:
  `intersections[i]` aligns with `meta.genes_metadata.query.<q>.ensgs` (deduplicated, unrecognised symbols removed),
  mapped back to input symbols via `mapping`; never align it with `meta.query_metadata.queries`. *GO driver terms only*
  is a display filter: GO terms must be `highlighted`, REAC / KEGG / WP terms are always kept (g:Profiler never
  highlights them). Cache: `results/.cache/gprofiler/<query_key>.json` (raw response + request); repeat runs load it,
  *Re-query (ignore cache)* = `force_refresh`. A stale result (selection or settings changed) stays visible with a
  caption. Failures (offline node, HTTP error, bad JSON) show an error box, never an exception. A `st.popover`
  (*More info · Databases & settings*, key `cand_exp_gprof_guide`, right of the section title) shows the static guide
  `gprof.database_guide_markdown()` (`SOURCE_GUIDE` table + `SETTINGS_GUIDE` notes) in a keyed container
  (`cand_exp_gprof_guide_body`, compact CSS so it fits a 900 px-high window without inner scrolling); closed by default.
- rg view (Step 5): modes All-vs-All Matrix (lower triangle via `rg_matrix.lower_triangle`; diagonal trimmed; transparent
  overlay trace for NA / not-computed cells; `hoverongaps=False`), Target vs. Panel (forest plot) and Network
  Graph (`rg_network_section`; reuses the matrix trait selection; keys `rg_net_*`; edges red = positive / blue =
  negative like `RG_COLORSCALE`; node size = observed h² from `results/ldsc_h2` via `rg_h2_map`, uniform fallback).
  BH FDR is recomputed across the pairs on screen. Already computed pairs are reused unless *Re-run*.
- h2 view (Step 5): observed / liability scale, intercept modes, settings-aware reuse, Panel vs. Target views,
  diagnostic checklist; BH FDR recomputed across the traits on screen (table + highlighting; the file
  `h2_summary.tsv` itself has no FDR column).

### UI guardrails
- Accent `NAV_ACCENT = #4c5fd5` (indigo) only for the active roadmap card, the selected tab pill and "Next
  step" buttons; `DANGER = #d33b3b` (red) only for failures and Cancel run. Do not change the global
  Streamlit `primaryColor` (sliders etc. keep the default theme).
- All CSS lives in `inject_styles()` and is scoped with Streamlit 1.66 hooks: `.st-key-<key>` classes
  (`main_tab`, `roadmap_row`, `roadmap_step_*`, `roadmap_go_*`, `run_strip`, `cancel_run_*`,
  `next_step_*_stage`, `cand_exp_gprof_guide_body`), `[data-testid="stTab"]`, `[data-selected]`, `[data-hovered]`,
  `.react-aria-SelectionIndicator`, `[data-testid="stAppDeployButton"]` (hidden). Never add unscoped rules that
  reach inner widgets or the rg view; never set `p { margin-bottom: 0 }` (Streamlit offsets markdown `p` by -1rem).
  Renaming a widget/container key silently breaks its CSS.
- Widget keys are per tab / view (`pipeline_`, `dna_`, `rna_`, `multi_`/`multiomics_`, `cand_exp_`, `munge_`, `rg_`, `h2_` prefixes;
  view pills `methylation_view` / `ldsc_view`); keep
  existing keys stable (session state and CSS depend on them).
- Keyed widgets keep stale values when their options change: reconcile `st.session_state` before creating
  the widget (patterns: `trait_sharing_filter`, UpSet min-degree clamp, UpSet inspector key with a checksum).
- Theme-safe figures: transparent backgrounds, no hard-coded text colors; check light and dark.
- Streamlit does not reload imported `scripts/` modules: restart the server after editing them.

## 5. Analytical and engineering invariants (do not break)
- Compression: `.gz` and `.bgz` (BGZF) and plain files are detected by magic bytes, never by extension;
  every reader goes through `open_text_auto` (UTF-8, undecodable bytes replaced). `discover_gwas` prefers
  the compressed `_gwas` file when a trait has several. LDSC munge reads `.gz` only with the patch.
- Pipeline GWAS readers take the FIRST line as the header and split on whitespace; `##` metadata lines and
  comma-separated files are handled only by the dashboard preview (`gwas_preview.py`).
- Columns: `HEADER_ALIASES` match case-insensitively (SNP/P/BETA/OR); `MUNGE_ALIASES` / `MUNGE_N_ALIASES` are
  case-sensitive lists that include lowercase forms (`snp`, `allele1`, `p.value`, `n`, `NTotal`, ...).
- Sample size for munging: `ldsc.n_override` > `ldsc.n_col_override` > detected N column. A manual N passes
  `--N` AND `--ignore <the file's N, N_CAS, N_CON-type columns>` (LDSC otherwise ignores `--N`).
- rg and h2 runs pass each trait's munge-time N back as `ldsc=` extra config (`munge_n_config`), because the
  DAG re-evaluates `munge_sumstats` params. The h2 tab reports the N LDSC used (`munge_n_source`), pre-fills
  P = 0.5 for effective-N traits and warns for P = 0.5 with a total N or a half effective N (`Neff_half`).
- Multiple testing: Benjamini-Hochberg via `common_utils.bh_fdr` at `fdr_alpha` (0.05) is the only
  correction. Applied per trait at A1/B1. A1 family = one test per DNA ASM tag (not tags + proxies); a tag
  absent from the GWAS is tested via its highest-LD_R2 proxy present (`dna.tag_fallback: best_ld_proxy`,
  chosen on LD, never on P); every LD proxy of a significant tag is kept, even if absent from the GWAS.
  `LD_R2` = tag-proxy r². rg: BH across the run's/screen's pairs. h2 P-values are one-sided (h2 > 0); compute
  normal tails with `math.erfc`, not `NormalDist().cdf` (underflows above Z ≈ 8).
- RNA annotation: both backends are supported (UCSC hg19 default, Ensembl GRCh37); identical output columns;
  a gene is reported only when the SNP lies inside one of its transcripts (no up/downstream genes); one cache
  per source (`results/.cache/ucsc_hg19_genes_cache.json` + `ucsc_hg19_rsid_positions.json`,
  `results/.cache/ensembl_grch37_genes_cache.json`), never mixed; failed requests are never cached (the job
  fails; a re-run retries only those). Keep `session.trust_env = False`, the server check (fail fast on outage),
  batching and backoff.
- Job status: from the run's Snakemake log (`Finished jobid`, `Error in rule`, Slurm submission lines), the
  run state (exit file / `squeue` / process) and LDSC log content. Never compare file mtimes with the run start
  (cluster clock skew made finished jobs look failed).
- `../ldsc` carries exactly the edits of `patches/ldsc_python3.patch` (4 files). Never revert, overwrite or
  re-clone it; check with `git -C ../ldsc diff` vs. the patch. Do not modify `../ldsc` from this repository.

## 6. Portability (Windows workstation + VIBRA HPC)
- Snakemake runs shell rules through `cmd.exe` on Windows: keep `{PYTHON}` quoted, keep command lines short.
  Per-pair/per-trait summaries run in-process (`run:`), because 210 rg pairs exceeded cmd.exe's 8,191-character
  limit. Don't turn them back into shell commands.
- Run everything from the ACTIVATED env; calling the env's `python.exe` directly leaves its DLL folder off
  `PATH` and LDSC crashes in NumPy (`Windows fatal exception: code 0xc06d007f`).
- Console safety: `run_pipeline.py` sets `PYTHONIOENCODING=utf-8` and `PYTHONUNBUFFERED=1`; network error text
  passes through `ascii_safe`; logs are read with `errors="replace"`.
- Relative paths only (Snakefile `workdir: workflow.basedir`; scripts use `common_utils.PROJECT_ROOT`; app uses
  its own location). `data/raw_data` may be a Windows directory junction: never `resolve()` it for display,
  and remove a junction only with `cmd /c rmdir data\raw_data` (recursive deletes follow it).
- Network: the RNA backends ignore proxy variables (`trust_env = False`) unless the direct connection fails;
  GTEx uses `create_http_session` (honours proxy variables). A3 and B2 need outbound internet on the node
  that runs them. The dashboard's g:Profiler enrichment uses the same `create_session` (`trust_env = False`), one
  short retry, and the environment proxy only when the direct connection fails; it sends gene symbols only.
- Config: `config_local.yaml` (git-ignored) overrides `config.yaml` whenever present; don't copy it to the HPC.
  Slurm profile: never put `--output`, `--error`, `--partition`, `--mem` or `--time` in `slurm_extra` (the
  executor plugin forbids them); use resources and `slurm-logdir`.

## 7. Agent operating rules
1. Never read whole files in `data/`, `results/`, `logs/` or `.snakemake/` (multi-GB GWAS, big tables). At
   most `head -n 5 <file>` or `zcat <file> | head -n 5`.
2. No absolute or personal paths in tracked files.
3. After editing the `Snakefile`, validate with `snakemake -n <target>` before running anything.
4. Don't change statistics, filters or annotation sources without the user's approval.
5. Work on a branch; `main` changes only through `git merge --no-ff` after the user approves.

## 8. Dev and verification commands (from the repo root, env activated)
```bash
conda activate snakemake9_env
python -m unittest discover -s tests       # pytest is NOT installed; 295 tests, 4 live-API tests skip by default
RUN_LIVE_UCSC=1 RUN_LIVE_ENSEMBL=1 RUN_LIVE_GPROFILER=1 python -m unittest discover -s tests   # include live API checks
python -m py_compile app.py scripts/*.py   # syntax check
snakemake -n all                           # DAG dry-run (also: dna, rna, munge, rg, h2)
streamlit run app.py                       # dashboard (port from .streamlit/config.toml if present)
git -C ../ldsc diff | diff -q - patches/ldsc_python3.patch   # LDSC edits intact
```
Headless dashboard checks: `streamlit.testing.v1.AppTest` (use a fresh `AppTest` per scenario; its element
tree replays stale widgets across reruns).

## 9. Keeping this file current
Any branch that adds, removes or renames a script, Snakemake rule, config key, dashboard tab/visualization,
widget-key scheme or invariant must update this file, and `README.md` where users are affected, in the
same branch.
