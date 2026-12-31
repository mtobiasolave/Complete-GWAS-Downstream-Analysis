# Complete-GWAS-Downstream-Analysis

An automated Snakemake pipeline with an interactive Streamlit dashboard for the downstream analysis of psychiatric and behavioral GWAS summary statistics:

1. **Methylation overlap and pleiotropy (hg19 / GRCh37).** GWAS SNPs are overlapped with two functional methylation variant panels:
   - **DNA allele-specific methylation (DNA ASM)** tag SNPs and their LD proxies, annotated with CpG-proximal genes and GTEx v10 brain eQTL genes.
   - **RNA m6A methylation** SNPs, annotated with the genes they fall inside.

   Both tracks give cross-trait pleiotropy tables.
2. **LDSC.** Summary statistics are munged with LDSC, then used for univariate **SNP heritability (h²)** and pairwise **genetic correlations (r<sub>g</sub>)**.

Multiple testing is controlled with **Benjamini-Hochberg FDR at 5%**:
- **Per trait, in both methylation tracks.** DNA ASM uses one test per tag SNP; a tag absent from the GWAS is tested via its highest-LD proxy (`dna.tag_fallback`), and every LD proxy of a significant tag is kept, even if absent from the GWAS. RNA m6A tests the reference SNPs found in that trait's GWAS.
- **Across the trait pairs (r<sub>g</sub>) or traits (h²)** shown in the dashboard.

The dashboard (`app.py`) launches runs, locally or on a Slurm cluster, and explores every result. The pipeline also runs from the command line.

---

## Workflow

```text
GWAS summary statistics (data/raw_data/: plain, .gz or .bgz)
  │
  ├──► Track A: DNA methylation (DNA ASM tag SNPs & LD proxies with CpG annotations)
  │      A1 overlap_dna_asm.py         Tag SNPs x GWAS + BH FDR 5%, then expand significant tags to LD proxies
  │      A2 map_cpg_tss.py             CpG -> genes with TSS within 5 kb (hg19, GENCODE v19)
  │      A3 lookup_gtex_brain_eqtls.py GTEx v10 eQTL target genes, 13 brain regions (significant SNPs only)
  │      A4 compare_tss_gtex.py        Concordance: CpG-proximal gene == GTEx brain eQTL gene
  │      A5 pleiotropy.py --mode dna   results/dna/pleiotropy_dna.tsv
  │
  ├──► Track B: RNA methylation (RNA m6A SNP list)
  │      B1 overlap_rna_m6a.py         Overlap reference SNPs with GWAS + BH FDR 5%
  │      B2 annotate_rna_genes.py      Genes each significant SNP falls inside (UCSC hg19 GENCODE V19 or Ensembl GRCh37)
  │      B3 pleiotropy.py --mode rna   results/rna/pleiotropy_rna.tsv
  │
  ├──► Munging (target `munge`, independent of both tracks)
  │      ../ldsc/munge_sumstats.py     results/munged/{trait}.sumstats.gz (+ LDSC .log)
  │
  ├──► Genetic correlation (target `rg`, from munged sumstats)
  │      ../ldsc/ldsc.py --rg          results/ldsc_rg/{trait1}__{trait2}.log (one job per pair)
  │      ldsc_rg_summary.py            results/ldsc_rg/rg_summary.tsv (rg, SE, Z, P, BH FDR across the run's pairs)
  │
  └──► SNP heritability (target `h2`, from munged sumstats)
         ../ldsc/ldsc.py --h2          results/ldsc_h2/{trait}.log (one job per trait; observed or liability scale)
         ldsc_h2_summary.py            results/ldsc_h2/h2_summary.tsv (observed & liability h2, SE, Z, P, intercept, ratio)
```

A SNP is *present* in a trait when it is BH-significant in that trait. The pleiotropy tables keep every SNP significant in at least one trait; the trait-sharing threshold is applied interactively in the dashboard.

| Output | Columns |
|---|---|
| `results/dna/pleiotropy_dna.tsv` | `SNP, N_TRAITS, TRAITS_PRESENT, CONCORDANT, CONCORDANT_GENES, CPG_GENES_5KB, GTEX_BRAIN_GENES, CPG_IDS, GTEX_TISSUES, MIN_FDR_BH` |
| `results/rna/pleiotropy_rna.tsv` | `SNP, GENES, N_TRAITS, TRAITS_PRESENT, MIN_FDR_BH`. `GENES` holds the overlapping genes, or `intergenic` / `no primary-assembly locus` / `not in dbSNP` (UCSC) / `not in Ensembl` (Ensembl) |
| `results/rna/rna_sig_genes.tsv` | One row per BH-significant RNA m6A SNP: `SNP, GENES, ENSEMBL_GENE_IDS, STATUS, CHR, POS` (hg19/GRCh37, 1-based), `CONSEQUENCES, TRANSCRIPT_BIOTYPES, ENSEMBL_RELEASE` (annotation source: `UCSC hg19 GENCODE V19 + <dbSNP track>`, or the Ensembl release number). Same columns for both sources |
| `results/dna/{trait}_overlap_all.tsv` | Every mapping row (tag + LD proxies) of each tested tag. Tag-level: `GWAS_P, GWAS_BETA, GWAS_FDR_BH, BH_SIGNIFICANT, TESTED_SNP`. Row-level: `LD_R2, QUERY_IN_GWAS, QUERY_GWAS_P, QUERY_GWAS_BETA` |
| `results/rna/{trait}_overlap_bh.tsv` | Every overlapping RNA m6A SNP, with the same BH columns |
| `results/ldsc_rg/rg_summary.tsv` | `Trait 1, Trait 2, rg, SE, Z, P-value, FDR`, h2 per trait, `gcov_int`, `Note` (why rg is NA) |
| `results/ldsc_h2/h2_summary.tsv` | `Trait, Scale, h2 (observed), SE (observed), h2 (liability), SE (liability), Z, P-value` (one-sided, h2 > 0), `Pop prev (K), Samp prev (P), Intercept, Intercept SE, Lambda GC, Mean chi2, Ratio, Ratio SE, SNPs, Note` |

---

## Interactive dashboard

```bash
streamlit run app.py
```

A **5-step roadmap** at the top shows each step's status (Ready / Partial / Not started); click a card to open its tab. There is one tab per step. Steps 2 and 5 have a row of view buttons (pills) under the step header; only the selected view is computed, and each view keeps its filters while another one is shown. "Next step" buttons at the bottom of every view move to the next view or step.

| Tab | Views (pills) |
|---|---|
| 1 · Pipeline | – |
| 2 · DNA / RNA Methylation | DNA Methylation (default) · RNA Methylation · Multi-Omics Overlap |
| 3 · Candidate Explorer | – |
| 4 · Munge Sumstats | – |
| 5 · Heritability & Genetic Correlations | Heritability (h²) (default) · Genetic Correlations (r<sub>g</sub>) |

The **Last run** strip under the tab bar shows the latest run's status, target, engine and progress. **View log** (collapsed by default) shows the live log, and **⛔ Cancel run** stops an active run. The page refreshes the result tables when a run finishes.

- **Pipeline**
  - Select traits (every GWAS file found in `data/raw_data/`) and preview the first 10 rows of any raw GWAS file.
  - Choose the target: Both (DNA + RNA), DNA only or RNA only.
  - Choose the execution engine: Local, or HPC (Slurm). HPC is preselected when `sbatch` is available.
  - Press **Run pipeline**. Runs continue in the background, also after closing the browser.
- **Step 2 · DNA / RNA Methylation**: views DNA Methylation, RNA Methylation and Multi-Omics Overlap (Multi-Omics lists the SNPs significant in both tracks)
  - Filter the pleiotropy table by traits counted and a minimum number of shared traits, search by rsID, gene or CpG, and export the filtered table (TSV).
  - **Cross-trait overlap (UpSet)**, built from the filtered table:
    - Each SNP or gene is counted once, in the exact combination of selected traits where it is present, with per-trait totals.
    - Controls: minimum traits per intersection (default 2), number of intersections shown, sort order.
    - An inspector lists and exports the members of one intersection.
    - Genes come from the view's gene columns. DNA: concordant, CpG ≤ 5 kb or GTEx brain eQTL genes. RNA: genes containing the SNP. Multi-Omics: those plus the RNA genes. A gene counts for a trait when at least one of its SNPs is significant there.
  - **Chromosome pleiotropy track (hg19)** (DNA and RNA views): a lollipop plot of the filtered SNPs along the genome, with height = number of selected traits.
    - Views: whole genome (alternating chromosome bands, ideogram strip) or a single chromosome with the real hg19 position in Mb (e.g. the MHC region on chr6).
    - Controls: minimum traits (default 2), color by chromosome / Tag SNP vs. LD proxy (DNA) / Multi-Omics (DNA + RNA) SNPs, labels for the top K loci (one per region). Hover shows rsID, hg19 position, traits, genes and category. A *Loci in view* table exports the plotted SNPs (TSV).
    - Positions are read only from local files, never online: the RNA annotation table and caches, then the LDSC HapMap3 LD-score reference. DNA tables store no SNP positions, so DNA SNPs outside those files are counted as "no local hg19 position". Optionally they can be drawn at their ASM CpG instead (approximate, open markers).
  - **SNP Effect & Direction Inspector** (DNA and RNA views): compares a selected SNP's effect across the traits where it is significant.
    - BETA/OR are harmonized to one reference allele (A1/A2 swaps and strand complements aligned; A/T and C/G SNPs resolved by allele frequency or flagged as strand-ambiguous).
    - Shows a concordance banner (Risk vs. Protective), a comparison table and a forest plot.
    - Statistics are read from the raw GWAS files (read-only; each file is read once and cached in `results/.cache/snp_effects/`).
  - **RNA gene annotation source** (RNA view): UCSC Genome Browser (hg19 / GENCODE v19, default) or Ensembl REST API (GRCh37). Applies to the next RNA run; the view shows which source annotated the current table.
- **Step 3 · Candidate Explorer**: narrows the SNPs of the DNA and RNA pleiotropy tables to a candidate set with three transparent filters. There are no weights or scores.
  - Filters (one compact box): **Minimum traits** (slider), **Must include trait(s)** (every listed trait must be present) and **Search rsID / Gene** (case-insensitive part of an rsID or mapped gene). Trait counts use every trait of the loaded tables.
  - **Exclude extended MHC (chr6:25–34 Mb)** (toggle, off by default): a sensitivity check that drops SNPs located at GRCh37/hg19 chr6:25,000,000–34,000,000, so long-range LD across the HLA / histone clusters cannot dominate the candidates or the enrichment (its *Assay background* is then built from the non-MHC SNPs too). Positions come from local files only (the same sources as the chromosome track); a SNP without a local position is kept, and the funnel says how many. DNA SNPs outside the LDSC HapMap3 reference get their exact dbSNP hg19 position from the local UCSC rsID cache (`results/.cache/ucsc_hg19_rsid_positions.json`, git-ignored: copy it to another machine or those SNPs stay unchecked).
  - A filter funnel below the box shows each active filter, e.g. `7,368 SNPs loaded (DNA 4,813 · RNA 2,624; 69 in both) → ≥ 2 traits: 2,166 → Final: 2,166 SNPs (1,115 unique genes)`, plus the criteria summary.
  - *Candidate SNPs* table: one row per rsID with informational evidence columns (Layers = DNA + RNA / DNA only / RNA only, trait counts, Tag SNP, TSS ≤ 5 kb, Brain eQTL, TSS = eQTL, RNA Gene, gene(s), trait list) and a TSV download. Genes are cleaned (`NA` / `intergenic` dropped) and deduplicated case-insensitively (e.g. C2ORF15 / C2orf15 → C2orf15).
  - *Derived Candidate Genes* table: every mapped gene of the passing SNPs with supporting SNPs, trait count and evidence flags; TSV download and a plain gene list (.txt, one gene per line) for enrichment tools.
  - A live Sankey diagram shows the flow: *Detailed* (traits → SNPs → genes, top N SNPs) or *Compact* (traits → evidence layer → genes, top N genes).
  - The current selection (SNPs, genes, criteria summary, both tables, the Non-MHC setting and the matching assay background) is kept in the session for downstream features.
  - **Pathway & GO Enrichment (g:Profiler)**, below the Sankey: tests the candidate genes (or a pasted gene list) for over-representation with [g:Profiler](https://biit.cs.ut.ee/gprofiler/). Nothing is sent until you press **Run enrichment**, and only gene symbols are sent.
    - Settings: databases (GO:BP, GO:MF, GO:CC, Reactome, KEGG, WikiPathways), background (*Whole genome* or *Assay background* = all genes mapped to the loaded DNA and RNA SNPs, which accounts for the genes the assays can reach) and correction (BH FDR 5%, matching the pipeline, or g:Profiler's g:SCS 5%). *More info · Databases & settings* (next to the section title) opens a short guide to each database and these settings.
    - *GO driver terms only* collapses redundant GO hierarchy hits to g:Profiler's highlighted driver terms; Reactome, KEGG and WikiPathways terms are always kept.
    - Results: a dot plot of the top terms (x = -log10 adjusted p or gene ratio, dot size = overlapping candidate genes, color and symbol = database; PNG or SVG export from the chart toolbar) and a sortable table with the exact matching candidate genes per term, with TSV download.
    - Results are cached in `results/.cache/gprofiler/`; repeating a query loads the cache (*Re-query* refreshes it). Without internet (e.g. an HPC compute node) the section shows an error and the rest of the tab keeps working.
- **Step 4 · Munge Sumstats**
  - Select traits to munge (or tick *Include already munged traits*), check the reference alleles file and each trait's sample size (manual N > N column override > detected N column; the resolved LDSC flags are shown), then press **Run Munging**.
  - Each trait shows Queued / Running / Done with a live log.
  - The inventory lists `results/munged/` with size, date, SNPs with Z, mean χ² and λGC, plus file previews.
- **Step 5 · Heritability & Genetic Correlations**, view **Heritability (h²)**
  - Select munged traits (*Select all* for a batch). For case-control traits switch on **Liability scale** and enter the population and sample prevalence (see [liability scale](#heritability-h2-liability-scale)).
  - **⚙️ Advanced options** sets the intercept: *Free* (LDSC default), *Constrained to 1* or a *Fixed value*.
  - Traits already computed with the same settings are reused (tick *Re-run* to force).
  - **Multi-Trait Comparison (Panel):**
    - A forest plot with 95% CI or ± 1 SE, sortable by h², name or Z.
    - Traits with BH FDR < 5% across the traits shown are highlighted; h² outside 0–1 is an open diamond; non-converged or invalid-SE traits are listed instead of plotted.
    - A comparative table with FDR, and TSV export.
  - **Single Trait Deep-Dive (Target):**
    - Metric cards and the trait's CI among the others.
    - An **LDSC diagnostic checklist**: mean χ² ≥ 1.02, intercept ≈ 1 (or lower if GC-corrected), ratio ≈ 0 (10–20% is not uncommon), ≥ 200,000 regression SNPs, 0 ≤ h² ≤ 1. These benchmarks are quoted from the LDSC wiki, which defines no minimum h² Z-score.
    - The raw LDSC log.
  - Results computed with settings other than the selected ones are flagged.
- **Step 5**, view **Genetic Correlations (r<sub>g</sub>)**
  - Check the munged-sumstats QC table, choose **All-vs-All Matrix** (N ≥ 2 traits, N(N−1)/2 pairs), **Target vs. Panel** (one target, K panel traits) or **Network Graph** (same trait selection as the matrix), then press **Run Genetic Correlation**.
  - Already computed pairs are reused (tick *Re-run* to recompute), and a status panel shows per-pair progress and a live LDSC log.
  - Results show a **lower-triangular r<sub>g</sub> heatmap** (each pair once; pairs that are NA or not yet computed keep a tooltip) or a forest plot with 95% CI, plus a table with BH FDR across the pairs on screen (`*` = FDR < 5%) and TSV export.
  - The **Network Graph** draws traits as nodes and significant correlations as edges (red = positive, blue = negative, width ∝ |r<sub>g</sub>|). Filters: significance (BH FDR / nominal P / all pairs), minimum |r<sub>g</sub>|, edge sign, hide isolated traits. Layout: force-directed (reproducible, seed 42) or circular. Nodes are sized by observed-scale h² from the Heritability (h²) view when available and colored by cluster, degree or h². Hovering an edge shows r<sub>g</sub> ± SE, P and FDR. Below the graph are a summary line and the filtered edge table (TSV export).

---

## Installation

```bash
git clone git@github.com:mtobiasolave/Complete-GWAS-Downstream-Analysis.git
cd Complete-GWAS-Downstream-Analysis

# Strict channel priority keeps the Anaconda defaults channel out of the solve
CONDA_CHANNEL_PRIORITY=strict conda env create -f envs/snakemake9.yaml
conda activate snakemake9_env
conda list | grep -c pkgs/main   # expect 0
```
`envs/snakemake9.yaml` pins the tested versions: Python 3.12, Snakemake 9.24 (+ Slurm executor plugin 2.8), pandas 3.0, Streamlit 1.66, Plotly 7.1. If `pkgs/main` packages still appear, create the environment with `conda create -n snakemake9_env --override-channels -c conda-forge -c bioconda --strict-channel-priority` and the package list from the YAML.

### LDSC (sibling repository)
The `munge`, `rg` and `h2` targets use LDSC from a sibling checkout, `../ldsc`, with this repository's Python 3 fixes (`patches/ldsc_python3.patch`, 4 files, including reading `.gz` sumstats). From the repository root:
```bash
git clone https://github.com/CBIIT/ldsc.git ../ldsc
git -C ../ldsc checkout 6c67395      # CBIIT/ldsc base commit the patch applies to
git -C ../ldsc apply --check "$PWD/patches/ldsc_python3.patch" && git -C ../ldsc apply "$PWD/patches/ldsc_python3.patch"
```
(`git -C` resolves relative paths from `../ldsc`, hence `$PWD`.) Keep these local edits in `../ldsc`: do not reset or re-clone it.

### Reference and annotation files
| Path | Tracked | Used by |
|---|---|---|
| `data/methylation/DNA_ASM_mapping_table.tsv`, `RNA_m6A_SNPlist.txt` | yes | Steps A1, B1 |
| `data/annotations/cpg_coordinates_hg19.tsv`, `gencode_v19_gene_tss.tsv` | yes | Step A2 |
| `data/annotations/gencode.v19.annotation.gtf_withproteinids` | no | Only to rebuild `gencode_v19_gene_tss.tsv` with `scripts/tss_fetching.py` |
| `data/reference/w_hm3.snplist`, `data/reference/LDscores/` (1000G HapMap3 LD scores, chr 1–22) | no (copy separately) | `munge`, `rg`, `h2` |

---

## Input data

- **Location:** GWAS summary statistics go in `data/raw_data/` (git-ignored; set by `raw_data_dir`). Extra files elsewhere can be listed in `gwas_sumstats: {trait: path}`.
- **Trait names:** taken from the file name minus a recognized suffix: `_gwas.txt(.gz|.bgz)`, `_gwas.tsv(.gz|.bgz)`, `_gwas.gz`, `.sumstats.gz`, `.txt`, `.tsv`, `.gz`, `.bgz`, and their combinations. If a trait has both a plain and a compressed `_gwas` file, the compressed one is used. Trait names must not contain `__`.
- **Formats:**
  - Plain, gzip (`.gz`) and BGZF (`.bgz`) files are detected by content, not extension.
  - The **first line must be the header**, with tab- or space-separated columns.
  - Comma-separated files and `##` metadata lines are shown by the dashboard preview but not supported by the pipeline steps.
- **Columns:**
  - The overlap steps recognize SNP / P / BETA / OR under common names, in any letter case (`rsid`, `MarkerName`, `pval`, `p.value`, `logOR`, …).
  - Munging recognizes `SNP`/`snp`/`rsID`, `A1`/`allele1`/`effect_allele`, `A2`/`allele2`/`other_allele`, `P`/`p`/`p.value`/`PVAL`, and sample-size columns `N`, `n`, `N_eff`, `Neff`, `N_EFF`, `N_TOTAL`, `NTotal`, `Weight`.
- **Sample size for munging:** a manual N (Munge tab, or `ldsc.n_override` in `config.yaml`) wins over an N column override (`ldsc.n_col_override`), which wins over the detected column.
  - A manual N also tells LDSC to ignore the file's N / N_CAS / N_CON columns; without that, LDSC would silently keep the file's N.
  - h² and r<sub>g</sub> runs reuse each trait's munge-time N automatically, and the Heritability (h²) view shows which N was used.

### Directory structure
All paths are relative to the repository root, so the folder can move between a workstation and the HPC unchanged.

```text
├── app.py                         # Streamlit dashboard
├── Snakefile                      # Workflow: targets all, dna, rna, munge, rg, h2
├── config.yaml                    # Pipeline configuration (HPC defaults; every key documented inline)
├── config_local.yaml              # Optional, git-ignored local overrides (e.g. a trait subset)
├── envs/snakemake9.yaml           # Conda environment (pipeline + dashboard)
├── profiles/slurm/config.yaml     # Snakemake 9 Slurm executor profile (partition irbio01)
├── patches/ldsc_python3.patch     # Python 3 fixes for the sibling ../ldsc repository
├── AGENTS.md, CLAUDE.md           # Technical reference for AI coding assistants
├── scripts/
│   ├── common_utils.py            # GWAS discovery & streaming, column aliases, BH FDR, HTTP/cache helpers
│   ├── overlap_dna_asm.py         # A1
│   ├── map_cpg_tss.py             # A2
│   ├── lookup_gtex_brain_eqtls.py # A3
│   ├── compare_tss_gtex.py        # A4
│   ├── pleiotropy.py              # A5 / B3
│   ├── overlap_rna_m6a.py         # B1
│   ├── annotate_rna_genes.py      # B2 (--source ucsc | ensembl)
│   ├── rna_genes_common.py        # B2 shared network & cache code
│   ├── rna_genes_ucsc.py          # B2 backend: UCSC Genome Browser REST API (hg19)
│   ├── rna_genes_ensembl.py       # B2 backend: Ensembl VEP REST API (GRCh37)
│   ├── ldsc_rg_summary.py         # rg pair selection, LDSC log parser, BH FDR across pairs, summary
│   ├── ldsc_h2_summary.py         # h2 flags & validation, LDSC log parser (observed/liability), summary
│   ├── job_status.py              # Per-job status of munge/rg/h2 runs (dashboard)
│   ├── snp_effects.py             # SNP Effect & Direction Inspector (dashboard)
│   ├── gwas_preview.py            # 10-row raw GWAS preview (dashboard)
│   ├── rg_matrix.py               # Lower-triangular rg matrix (dashboard)
│   ├── upset_plot.py              # Cross-trait UpSet plot (dashboard)
│   ├── chr_pleiotropy_track.py    # hg19 chromosome pleiotropy track (dashboard)
│   ├── candidate_explorer.py      # Candidate Explorer: 3-input filter + Non-MHC toggle, funnel, genes, Sankey (dashboard)
│   ├── gprofiler_enrichment.py    # On-demand g:Profiler GO / pathway enrichment + dot plot (dashboard)
│   ├── rg_network.py              # Interactive rg network graph (dashboard)
│   ├── dashboard_nav.py           # Dashboard tabs, view pills, step headers, legacy tab labels
│   ├── run_pipeline.py            # Launcher used by the dashboard and run_pipeline.sbatch
│   ├── run_pipeline.sbatch        # Slurm controller job
│   ├── ldsnps_filtering.py        # Reference builder: Excel -> DNA_ASM_mapping_table.tsv
│   └── tss_fetching.py            # Reference builder: GENCODE GTF -> gencode_v19_gene_tss.tsv
├── tests/                         # unittest suite (python -m unittest discover -s tests)
├── data/
│   ├── annotations/               # CpG coordinates, GENCODE v19 TSS (+ optional GTF)
│   ├── methylation/               # DNA ASM mapping table, RNA m6A SNP list
│   ├── reference/                 # LDSC HapMap3 SNP list and LD scores (git-ignored)
│   └── raw_data/                  # GWAS summary statistics (git-ignored)
├── results/                       # dna/, rna/, munged/, ldsc_rg/ & ldsc_h2/ (+ stdout/ live logs), .cache/ (git-ignored)
└── logs/                          # runs/ (dashboard & controller logs), munge/ (live munge output), slurm/ (git-ignored)
../ldsc/                           # Sibling LDSC repository (munge_sumstats.py, ldsc.py), patched
```

---

## Running

Always run from the **activated** `snakemake9_env` (`conda activate snakemake9_env`, or `conda run -n snakemake9_env ...`), from the repository root.

### Locally (Windows, macOS, Linux)
```bash
conda activate snakemake9_env
streamlit run app.py
```
- On Windows, use a shell where conda is initialized (e.g. Anaconda Prompt or Git Bash). Calling the environment's `python.exe` directly leaves its DLL folder off `PATH`, and the LDSC regressions (`rg`, `h2`) then crash in NumPy with `Windows fatal exception: code 0xc06d007f`.
- An optional `.streamlit/config.toml` (git-ignored) can fix the port, e.g. `[server] port = 8502`. The Deploy button is always hidden by the app.
- **Small system drive (Windows).** Large GWAS files can live on another drive.
  - Link them in with a directory junction, then remove the junction only with `rmdir`, which leaves the target files untouched. A recursive delete can follow the junction and delete the files themselves.
    ```bat
    mklink /J data\raw_data <other-drive>:\sumstats
    rmdir data\raw_data
    ```
  - To keep temporary files off the system drive as well, set them for the session before launching:
    ```bat
    set "TEMP=<other-drive>:\tmp" & set "TMP=<other-drive>:\tmp"
    ```

### On the HPC (Slurm)
- **Dashboard:** start it on a login node, pick the **HPC (Slurm)** engine, and open it through SSH port forwarding, e.g. `ssh -L 8502:localhost:8502 <user>@<cluster>`.
  - Each run is a lightweight controller job (`scripts/run_pipeline.sbatch`, partition `irbio01`) that submits every step as its own Slurm job and survives logouts.
  - Job states come from the run's Snakemake log, `squeue` and the LDSC logs.
- **Network:** steps A3 (GTEx) and B2 (UCSC/Ensembl) need outbound internet access on the node that runs them.
- **Config:** `config_local.yaml` overrides `config.yaml` whenever it is present; don't copy it to the HPC unless you want its settings there.

### Command line
```bash
# Dry-run DAG validation
snakemake -n all

# Local run (traits from config / config_local.yaml, or explicit)
snakemake --cores 2 all
snakemake --cores 2 dna --config traits=SUD2023,BipolarDisorder2024

# LDSC munging (all traits, or a subset; manual N per trait lives in config.yaml ldsc.n_override)
snakemake --cores 2 munge
snakemake --cores 2 munge --config "traits=SUD2023" --forcerun munge_sumstats

# Genetic correlation: all pairs of rg.traits, or rg.target vs each of rg.traits
snakemake --cores 2 rg --config traits=A,B,C 'rg={"traits": ["A", "B", "C"], "target": ""}'
snakemake --cores 2 rg --config traits=A,B,C 'rg={"traits": ["B", "C"], "target": "A"}'

# SNP heritability: observed scale for all h2.traits ...
snakemake --cores 2 h2 --config traits=A,B 'h2={"traits": ["A", "B"]}'
# ... A on the liability scale (both prevalences), B observed, intercept fixed at 1
snakemake --cores 2 h2 --config traits=A,B 'h2={"traits": ["A", "B"], "intercept_h2": 1, "prevalence": {"A": {"pop_prev": 0.01, "samp_prev": 0.5}}}'

# RNA gene annotation with Ensembl instead of UCSC
snakemake --cores 2 rna --config rna_gene_source=ensembl

# Slurm, directly from the login node
snakemake --profile profiles/slurm all

# Slurm, as a controller job that survives logout
mkdir -p logs/runs
sbatch scripts/run_pipeline.sbatch all SUD2023,BipolarDisorder2024
```

### Tests
```bash
python -m unittest discover -s tests
```
Four live API tests are skipped by default; set `RUN_LIVE_UCSC=1`, `RUN_LIVE_ENSEMBL=1` and/or `RUN_LIVE_GPROFILER=1` to include them. Two LDSC munge tests also skip when `../ldsc` is missing.

---

## Heritability (h²): liability scale
LDSC estimates SNP heritability on the **observed scale**. For a case-control trait it can be transformed to the **liability scale** with two prevalences, which must be given together (both or neither) and each strictly between 0 and 1 (enforced by the dashboard, the Snakefile and LDSC itself):

- `--pop-prev` (**K**): population (lifetime) prevalence of the disorder.
- `--samp-prev` (**P**): proportion of cases in the GWAS sample.
  - Use **P = 0.5** when the trait was munged with an **effective sample size** (sum of per-cohort effective N, e.g. a `Neff` / `N_EFF` column), as recommended by Grotzinger et al. (2023, *Biological Psychiatry*) for meta-analysed GWAS.
  - Otherwise (total N, or a manual N of cases + controls) use the actual case fraction, cases / (cases + controls).
  - The Heritability (h²) view shows which N each trait was munged with (from its munge log) and pre-fills P = 0.5 for effective-N traits.
  - It warns when P = 0.5 is used with a total N, or when a half effective N (`Neff_half`) was used, which would inflate h² about 2×.

LDSC prints either the observed or the liability estimate. For liability runs, the observed-scale h² is recovered exactly with LDSC's own conversion factor.

Z = h² / SE is identical on both scales, and the P-value is one-sided (h² > 0). LDSC reports h² and SE with 4 decimals, so Z and P carry that rounding; this matters only for weak signals (Z ≈ 2).

## Configuration
`config.yaml` documents its keys inline (`rg` is not in the file: the dashboard or `--config` sets it per run). The most used ones:

| Key | Purpose |
|---|---|
| `traits` | Traits to analyze (empty = every file in `raw_data_dir`); also `--config traits=A,B` |
| `fdr_alpha` | BH FDR level (default 0.05) |
| `dna.tag_fallback` | `best_ld_proxy` (test absent tags via their highest-LD proxy) or `none` |
| `rna_gene_source` | `ucsc` (default) or `ensembl`; set per run by the dashboard |
| `ldsc.n_override` / `ldsc.n_col_override` | Manual N / N column per trait for munging |
| `h2.traits`, `h2.intercept_h2`, `h2.prevalence` | h² traits (set per run), intercept (empty = free), per-trait `{pop_prev, samp_prev}` defaults |
| `rg.traits`, `rg.target` | r<sub>g</sub> traits and optional target (set per run) |
| `profiles/slurm/config.yaml` `set-resources` | HPC runtime and memory per rule |

## Notes on external services
- **GTEx (step A3):** queries the GTEx Portal API. Results are cached in `results/.cache/gtex_eqtl_cache.json`; failed requests are not cached and make the job fail, so a re-run retries them.
- **RNA gene annotation (step B2), two sources.** Both report a gene when the SNP falls inside one of its transcripts (any biotype; up/downstream genes excluded) and write the same columns.
  - `ucsc` (default): UCSC Genome Browser REST API, hg19 to match Track A.
    - Each rsID is placed with UCSC's newest dbSNP track (dbSnp155).
    - Genes come from GENCODE V19 (`wgEncodeGencodeCompV19` + `wgEncodeGencodePseudoGeneV19`), with gene IDs and biotypes from `wgEncodeGencodeAttrsV19` (downloaded once, ~4.5 MB).
    - Requests are paced at about one per second (UCSC's usage limit), so a cold run of ~1,500 SNPs takes about an hour.
  - `ensembl`: Ensembl VEP REST API on the GRCh37 server, in batches of 25 rsIDs with 2 concurrent requests.
  - **Caches:** each source has its own, never mixed: `results/.cache/ucsc_hg19_genes_cache.json` + `ucsc_hg19_rsid_positions.json`, and `results/.cache/ensembl_grch37_genes_cache.json`.
    - Switching source re-runs only `annotate_rna_genes` and `pleiotropy_rna`, and queries only uncached SNPs.
  - **Reliability:** both sources check the server first (an outage fails fast), retry with backoff, ignore proxy environment variables unless the direct connection fails, and never cache failed requests.

## Contributing
`AGENTS.md` is the technical reference for AI coding assistants (module map, invariants, guardrails); `CLAUDE.md` points Claude Code to it. A branch that adds or removes a script, rule, config key or dashboard feature updates `AGENTS.md`, and this README where users are affected, in the same branch.
