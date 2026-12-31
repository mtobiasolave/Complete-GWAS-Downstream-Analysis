"""
Methylation x GWAS Explorer: Streamlit Front-End for the DNA & RNA Methylation Pipeline.

Configures and launches Snakemake runs (local background process or Slurm controller job),
explores the cross-trait pleiotropy tables written to results/dna/ and results/rna/, and
runs and visualizes LDSC genetic correlations (results/ldsc_rg/).

Run from the repository root with snakemake9_env activated:
    streamlit run app.py
"""

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import zlib
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))
from common_utils import (  # noqa: E402
    detect_n_column,
    discover_gwas,
    munge_column_flags,
    open_text_auto,
    read_gwas_header,
)
from ldsc_rg_summary import (  # noqa: E402
    PAIR_SEP,
    RG_RESULT_COLUMNS,
    RG_TABLE_COLUMNS,
    add_fdr,
    pair_stem,
    parse_rg_log,
    rg_pairs,
)
from common_utils import bh_fdr  # noqa: E402
from ldsc_h2_summary import (  # noqa: E402
    H2_RESULT_COLUMNS,
    H2_TABLE_COLUMNS,
    logged_h2_settings,
    munge_n_config,
    munge_n_source,
    parse_h2_log,
    requested_h2_settings,
    validate_prevalence,
)
import job_status  # noqa: E402
import snp_effects  # noqa: E402
from rg_matrix import lower_triangle  # noqa: E402
from gwas_preview import PREVIEW_ROWS, preview_gwas  # noqa: E402
from upset_plot import clean_items, compute_upset, trait_item_sets, upset_figure  # noqa: E402
from rg_network import build_rg_network, build_rg_network_figure  # noqa: E402
import chr_pleiotropy_track as chr_track  # noqa: E402
import candidate_explorer as cand  # noqa: E402
import gprofiler_enrichment as gprof  # noqa: E402
import dashboard_nav as nav  # noqa: E402
from dashboard_nav import (  # noqa: E402
    MAIN_TABS, ROADMAP, TAB_CANDIDATE, TAB_LDSC, TAB_METHYLATION, TAB_MUNGE, TAB_PIPELINE, TAB_VIEWS, VIEW_DNA,
    VIEW_H2, VIEW_KEYS, VIEW_MULTI, VIEW_RG, VIEW_RNA,
)

RUNS_DIR = ROOT / "logs" / "runs"
# SNP effect inspector (DNA & RNA tabs): per-trait raw GWAS extracts, harmonized in snp_effects.py
SNP_EFFECTS_CACHE_DIR = ROOT / "results" / ".cache" / "snp_effects"
EFFECT_SCALES = ["Harmonized BETA (95% CI)", "Harmonized Z"]
# Diverging pair (reference palette blue / red) + neutral gray; marker shape is the non-color cue
EFFECT_COLORS = {
    snp_effects.RISK: "#ec4647",
    snp_effects.PROTECTIVE: "#257de0",
    snp_effects.NEUTRAL: "#898781",
    snp_effects.UNKNOWN: "#898781",
}
EFFECT_SYMBOLS = {
    snp_effects.RISK: "triangle-right",
    snp_effects.PROTECTIVE: "triangle-left",
    snp_effects.NEUTRAL: "diamond",
    snp_effects.UNKNOWN: "circle",
}
DIRECTION_ICONS = {snp_effects.RISK: "🔴", snp_effects.PROTECTIVE: "🔵", snp_effects.NEUTRAL: "⚪", snp_effects.UNKNOWN: "❔"}
DNA_TABLE = ROOT / "results" / "dna" / "pleiotropy_dna.tsv"
RNA_TABLE = ROOT / "results" / "rna" / "pleiotropy_rna.tsv"
MUNGED_DIR = ROOT / "results" / "munged"
MUNGE_LOG_DIR = ROOT / "logs" / "munge"
LDSC_WRITE_RE = re.compile(r"Writing summary statistics for [\d,]+ SNPs \(([\d,]+) with nonmissing")
LDSC_METRIC_RE = {
    "Mean chi²": re.compile(r"Mean chi\^2 = ([\d.]+)"),
    "λGC": re.compile(r"Lambda GC = ([\d.]+)"),
}
RG_DIR = ROOT / "results" / "ldsc_rg"
RG_STDOUT_DIR = RG_DIR / "stdout"
RG_MODES = ["All-vs-All Matrix", "Target vs. Panel (Hub & Spokes)", "Network Graph"]
# Network Graph controls (label -> rg_network argument)
RG_NET_SIGNIFICANCE = {"BH FDR": "fdr", "Nominal P": "p", "All pairs": "all"}
RG_NET_SIGNS = {"All": "both", "Positive only": "positive", "Negative only": "negative"}
RG_NET_LAYOUTS = {"Force-directed": "force", "Circular": "circular"}
RG_NET_COLORS = {"Cluster": "cluster", "Degree (edges shown)": "degree", "Heritability (h²)": "h2"}
# Diverging blue <-> red with a neutral gray midpoint at rg = 0
RG_COLORSCALE = [[0.0, "#184f95"], [0.25, "#6da7ec"], [0.5, "#f0efec"], [0.75, "#ec8f8e"], [1.0, "#a32c2b"]]
RG_SIG_COLOR = "#2a78d6"
RG_NS_COLOR = "#898781"
H2_DIR = ROOT / "results" / "ldsc_h2"
H2_STDOUT_DIR = H2_DIR / "stdout"
H2_INTERCEPT_MODES = ["Free (LDSC default)", "Constrained to 1", "Fixed value"]
H2_VIEW_MODES = ["Multi-Trait Comparison (Panel)", "Single Trait Deep-Dive (Target)"]
H2_SORTS = ["h² (descending)", "Trait name", "Significance (Z)"]

TARGET_MODES = {
    "Both (DNA + RNA)": "all",
    "DNA Methylation Only": "dna",
    "RNA Methylation Only": "rna",
}
ENGINES = {
    "Local (Direct Snakemake)": "local",
    "HPC (Slurm / sbatch)": "slurm",
}
# Step B2 gene annotation source (Snakemake config `rna_gene_source`)
RNA_GENE_SOURCES = {
    "UCSC Genome Browser (hg19 / GENCODE v19)": "ucsc",
    "Ensembl REST API (GRCh37)": "ensembl",
}
RNA_GENES_TABLE = ROOT / "results" / "rna" / "rna_sig_genes.tsv"
# Chromosome Pleiotropy Track controls (label -> chr_pleiotropy_track argument)
CHR_TRACK_COLORS = {
    "Chromosome (alternating)": "chromosome",
    "Tag SNP vs. LD proxy": "category",
    "Highlight Multi-Omics (DNA + RNA)": "multiomics",
}
CHR_TRACK_SNP_SETS = {"All SNPs": None, "Tag SNPs only": chr_track.TAG_SNP, "LD proxies only": chr_track.LD_PROXY}
# Candidate Explorer (label -> candidate_explorer argument) and its downstream handoff
CAND_SANKEY_MODES = {
    "Detailed: Traits → SNPs → Genes": "detailed",
    "Compact: Traits → Evidence Layer → Genes": "compact",
}
CAND_DEFAULTS = {"cand_exp_min_traits": 1, "cand_exp_required": [], "cand_exp_search": "",
                 "cand_exp_exclude_mhc": False}
# st.session_state[CANDIDATE_SELECTION_KEY] = {snps, genes, criteria_summary, snps_df, genes_df, traits}: the
# current Candidate Explorer result, read by downstream (enrichment) features
CANDIDATE_SELECTION_KEY = "candidate_explorer_selection"
# On-demand g:Profiler enrichment inside the Candidate Explorer (keys cand_exp_gprof_*)
GPROF_DEFAULTS = {
    "cand_exp_gprof_sources": list(gprof.DEFAULT_SOURCES), "cand_exp_gprof_background": "annotated",
    "cand_exp_gprof_method": "fdr", "cand_exp_gprof_driver": False, "cand_exp_gprof_use_custom": False,
    "cand_exp_gprof_custom": "", "cand_exp_gprof_x": "neg_log10_p", "cand_exp_gprof_top_n": 20,
    "cand_exp_gprof_export": "png",
}
GPROF_RESULT_KEY = "cand_exp_gprof_result"     # {"key": query hash, "result": EnrichmentResult}
GPROF_CACHE_DIR = ROOT / "results" / ".cache" / "gprofiler"
# Main tabs (one per roadmap step) and the view pills of Steps 2 and 5: see scripts/dashboard_nav.py.
# The active tab label lives in st.session_state[MAIN_TAB_KEY], the active view in
# st.session_state[VIEW_KEYS[tab]], so roadmap cards and "Next step" buttons can switch both.
MAIN_TAB_KEY = "main_tab"
NAV_ACCENT = "#4c5fd5"   # indigo: active roadmap card, tab pill and next-step buttons only
DANGER = "#d33b3b"       # red is reserved for failures and the Cancel run button
STAGE_BADGES = {  # status -> (label, icon, st.badge color)
    "ready": ("Ready", ":material/check_circle:", "green"),
    "partial": ("Partial", ":material/timelapse:", "orange"),
    "not_started": ("Not started", ":material/radio_button_unchecked:", "gray"),
}
PROGRESS_RE = re.compile(r"(\d+) of (\d+) steps \((\d+(?:\.\d+)?)%\) done")
IS_WINDOWS = os.name == "nt"

COLUMN_CONFIG = {
    "SNP": st.column_config.TextColumn("rsID"),
    "N_TRAITS": st.column_config.NumberColumn("N traits (all)"),
    "N_SELECTED": st.column_config.NumberColumn("N traits (selected)"),
    "TRAITS_PRESENT": st.column_config.TextColumn("Traits present"),
    "CONCORDANT": st.column_config.CheckboxColumn("Concordant"),
    "CONCORDANT_GENES": st.column_config.TextColumn("Concordant gene(s)"),
    "GENES": st.column_config.TextColumn(
        "Gene(s) (overlapping)",
        help="hg19/GRCh37 genes whose transcripts the SNP falls inside, from the RNA gene annotation source "
        "of the run (UCSC GENCODE V19 or Ensembl GRCh37)",
    ),
    "CPG_GENES_5KB": st.column_config.TextColumn("CpG gene(s) (TSS ≤ 5 kb)"),
    "GTEX_BRAIN_GENES": st.column_config.TextColumn("GTEx brain eQTL gene(s)"),
    "CPG_IDS": st.column_config.TextColumn("CpG ID(s)"),
    "GTEX_TISSUES": st.column_config.TextColumn("GTEx brain tissues"),
    "MIN_FDR_BH": st.column_config.NumberColumn("Min BH FDR", format="%.2e"),
    "MIN_FDR_BH_DNA": st.column_config.NumberColumn("Min BH FDR (DNA)", format="%.2e"),
    "MIN_FDR_BH_RNA": st.column_config.NumberColumn("Min BH FDR (RNA)", format="%.2e"),
}

st.set_page_config(
    page_title="Methylation x GWAS Explorer", page_icon="🧬", layout="wide", initial_sidebar_state="collapsed"
)


# =====================================================================
# 1. Configuration & Trait Discovery
# =====================================================================

def load_config() -> dict:
    """Merge config.yaml with config_local.yaml (same precedence as the Snakefile)."""
    config = {}
    for name in ("config.yaml", "config_local.yaml"):
        path = ROOT / name
        if path.exists():
            config.update(yaml.safe_load(path.read_text(encoding="utf-8")) or {})
    return config


def available_traits(config: dict) -> dict:
    """Map trait name -> GWAS file for every summary statistics file the pipeline can use."""
    traits = discover_gwas(ROOT / config.get("raw_data_dir", "data/raw_data"))
    traits.update(config.get("gwas_sumstats") or {})
    return traits


# =====================================================================
# 2. Asynchronous Run Management (Local Process or Slurm Controller Job)
# =====================================================================

@st.cache_resource
def local_processes() -> dict:
    """Popen handles of local runs started by this server (run id -> Popen)."""
    return {}


def latest_run():
    runs = sorted(RUNS_DIR.glob("run_*.json"))
    return json.loads(runs[-1].read_text(encoding="utf-8")) if runs else None


def start_run(
    target: str, traits: list, engine: str, cores: int, extra_config: list = None, forcerun: str = None
) -> dict:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    log_rel = f"logs/runs/{run_id}.log"
    status_rel = f"logs/runs/{run_id}.exit"
    traits_arg = ",".join(traits)
    run = {
        "id": run_id,
        "target": target,
        "traits": traits,
        "engine": engine,
        "log": log_rel,
        "status_file": status_rel,
        "started": datetime.now().isoformat(timespec="seconds"),
        "forcerun": forcerun,
        "extra_config": extra_config or [],
    }
    pipeline_opts = [opt for item in extra_config or [] for opt in ("--extra-config", item)]
    if forcerun:
        pipeline_opts += ["--forcerun", forcerun]

    if engine == "local":
        cmd = [
            sys.executable, "scripts/run_pipeline.py",
            "--target", target, "--traits", traits_arg, "--engine", "local",
            "--cores", str(cores), "--status-file", status_rel, *pipeline_opts,
        ]
        # Detach from the Streamlit server so the run survives page reloads
        detach = (
            {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
            if IS_WINDOWS
            else {"start_new_session": True}
        )
        with open(ROOT / log_rel, "w", encoding="utf-8") as log_file:
            proc = subprocess.Popen(
                cmd, cwd=ROOT, stdout=log_file, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, **detach,
            )
        run["pid"] = proc.pid
        local_processes()[run_id] = proc
    else:
        cmd = [
            "sbatch", "--parsable", f"--output={log_rel}",
            "scripts/run_pipeline.sbatch", target, traits_arg, status_rel, *pipeline_opts,
        ]
        result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
        run["job_id"] = result.stdout.strip().split(";")[0]

    (RUNS_DIR / f"{run_id}.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    return run


def local_process_alive(run: dict) -> bool:
    proc = local_processes().get(run["id"])
    if proc is not None:
        return proc.poll() is None
    # Run started by an earlier server session: fall back to a PID check
    if IS_WINDOWS:
        out = subprocess.run(
            ["tasklist", "/FI", f"PID eq {run['pid']}", "/NH"], capture_output=True, text=True
        )
        return str(run["pid"]) in out.stdout
    try:
        os.kill(run["pid"], 0)
        return True
    except OSError:
        return False


def run_status(run: dict) -> str:
    """Return 'running', 'pending', 'succeeded', 'failed', 'cancelled' or 'unknown'."""
    status_path = ROOT / run["status_file"]
    if status_path.exists():
        code = status_path.read_text(encoding="utf-8").strip()
        return {"0": "succeeded", "cancelled": "cancelled"}.get(code, "failed")

    if run["engine"] == "slurm":
        try:
            out = subprocess.run(
                ["squeue", "-h", "-j", run["job_id"], "-o", "%T"], capture_output=True, text=True
            )
        except OSError:
            return "unknown"
        state = out.stdout.strip().upper()
        if state == "PENDING":
            return "pending"
        # A controller that left the queue without an exit code was killed (time limit, node failure)
        return "running" if state else "failed"

    return "running" if local_process_alive(run) else "failed"


def cancel_run(run: dict) -> None:
    if run["engine"] == "slurm":
        subprocess.run(["scancel", run["job_id"]], capture_output=True)
    elif IS_WINDOWS:
        subprocess.run(["taskkill", "/PID", str(run["pid"]), "/T", "/F"], capture_output=True)
        # A forced kill on Windows leaves the Snakemake lock behind
        subprocess.run([sys.executable, "-m", "snakemake", "--unlock"], cwd=ROOT, capture_output=True)
    else:
        try:
            os.killpg(run["pid"], signal.SIGTERM)
        except OSError:
            pass
    (ROOT / run["status_file"]).write_text("cancelled", encoding="utf-8")


def read_log_tail(path: Path, max_bytes: int = 64_000) -> str:
    if not path.exists():
        return ""
    with open(path, "rb") as f:
        f.seek(0, os.SEEK_END)
        f.seek(max(0, f.tell() - max_bytes))
        return f.read().decode("utf-8", errors="replace")


def job_statuses(run: dict, status: str, outputs: dict, kind: str, ldsc_logs: dict = None) -> dict:
    """{key: status label} for the jobs of `run` producing `outputs` ({key: output Path}).

    Uses the run's Snakemake log, its exit state and the LDSC log content (scripts/job_status.py),
    never file mtimes against the run start: cluster file timestamps need not follow this host's clock.
    """
    log_path = ROOT / run["log"]
    log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    jobs = job_status.parse_run_log(log_text)
    rel_outputs = {key: path.relative_to(ROOT).as_posix() for key, path in outputs.items()}
    slurm_states = {}
    if run["engine"] == "slurm" and status in job_status.ACTIVE_RUN:
        slurm_states = job_status.squeue_states(job_status.unfinished_slurm_ids(jobs, rel_outputs.values()))
    ldsc_logs = ldsc_logs or {}
    return job_status.run_statuses(
        jobs, rel_outputs, status,
        lambda key: job_status.output_ok(outputs[key], kind, ldsc_logs.get(key)),
        forcerun=bool(run.get("forcerun")),
        slurm_states=slurm_states,
    )


def run_monitor() -> None:
    """Live status, progress and log tail of the most recent run."""
    run = latest_run()
    if run is None:
        st.info("No pipeline runs yet. Configure a run in **Step 1 · Pipeline**.")
        return

    status = run_status(run)
    active = status in ("running", "pending")
    icon = {"running": "⏳", "pending": "🕒", "succeeded": "✅", "failed": "❌", "cancelled": "⛔"}.get(status, "❔")
    engine_label = "Slurm job " + run["job_id"] if run["engine"] == "slurm" else "local process"

    log_text = read_log_tail(ROOT / run["log"])
    matches = PROGRESS_RE.findall(log_text)
    done, total, pct = (int(matches[-1][0]), int(matches[-1][1]), float(matches[-1][2])) if matches else (0, 0, 0.0)
    if status == "succeeded":
        pct = 100.0

    # Slim status strip: summary, progress and Cancel always visible; details and log tail in a
    # collapsed "View log" expander (constant label + key, so its open state survives the 3 s refresh)
    with st.container(border=True, key="run_strip"):
        with st.container(horizontal=True, vertical_alignment="center", gap="medium"):
            st.markdown(
                f"{icon} **Last run** `{run['id']}` · {status} · target `{run['target']}` · {engine_label}",
                width="content",
            )
            st.progress(pct / 100, width=220)
            st.caption(f"{done} of {total} steps ({pct:.0f}%)" if total else "Waiting for Snakemake to start…",
                       width="content")
            if active and st.button("⛔ Cancel run", key=f"cancel_{run['id']}"):
                cancel_run(run)
                st.rerun(scope="app")
        with st.expander("View log", icon=":material/terminal:", expanded=False, key="run_log_view"):
            st.caption(f"Traits: {', '.join(run['traits'])} · Started {run['started']} · Log: `{run['log']}`")
            st.code("\n".join(log_text.splitlines()[-40:]) or "(log is empty)", language="log", height=300)

    # Reload the whole page once a run this session watched has finished, so result tables refresh
    if active:
        st.session_state["watching_run"] = run["id"]
    elif st.session_state.pop("watching_run", None) == run["id"]:
        st.rerun(scope="app")


# =====================================================================
# 3. Cached Table Loaders & In-Memory Filters
# =====================================================================

@st.cache_data(show_spinner=False)
def load_pleiotropy(path: str, mtime: float) -> pd.DataFrame:
    """Load a pleiotropy TSV; `mtime` keys the cache so a finished run invalidates it."""
    df = pd.read_csv(path, sep="\t")
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna("").astype(str)
    if "CONCORDANT" in df.columns:
        df["CONCORDANT"] = df["CONCORDANT"].astype(str).str.lower().eq("true")
    df["TRAIT_LIST"] = df["TRAITS_PRESENT"].str.split(", ")
    return df


def table_or_none(path: Path):
    return load_pleiotropy(str(path), path.stat().st_mtime) if path.exists() else None


@st.cache_data(show_spinner=False)
def rna_annotation_sources(path: str, mtime: float) -> list:
    """(annotation source, SNP count) pairs of rna_sig_genes.tsv, from its ENSEMBL_RELEASE column
    ('UCSC hg19 GENCODE V19 + <dbSNP track>' or an Ensembl release number)."""
    try:
        releases = pd.read_csv(path, sep="\t", usecols=["ENSEMBL_RELEASE"], dtype=str)["ENSEMBL_RELEASE"]
    except (OSError, ValueError):
        return []
    labels = releases.fillna("NA").map(lambda r: r if r.startswith("UCSC") else f"Ensembl GRCh37 release {r}")
    return list(labels.value_counts().items())


@st.cache_data(show_spinner=False)
def load_multiomics(dna_mtime: float, rna_mtime: float) -> pd.DataFrame:
    """SNPs BH-significant in both the DNA and RNA methylation tracks."""
    dna = load_pleiotropy(str(DNA_TABLE), dna_mtime)
    rna = load_pleiotropy(str(RNA_TABLE), rna_mtime)
    merged = pd.merge(
        dna[["SNP", "TRAIT_LIST", "CONCORDANT", "CONCORDANT_GENES", "CPG_GENES_5KB", "GTEX_BRAIN_GENES", "MIN_FDR_BH"]],
        rna[["SNP", "TRAIT_LIST", "MIN_FDR_BH"]],
        on="SNP",
        suffixes=("_DNA", "_RNA"),
    )
    # Plain joins, not .str.join: a column built from an empty list (no shared SNPs) is float64
    merged["TRAITS_DNA"] = [", ".join(t) for t in merged["TRAIT_LIST_DNA"]]
    merged["TRAITS_RNA"] = [", ".join(t) for t in merged["TRAIT_LIST_RNA"]]
    merged["TRAIT_LIST"] = [
        sorted(set(d) | set(r)) for d, r in zip(merged["TRAIT_LIST_DNA"], merged["TRAIT_LIST_RNA"])
    ]
    merged["TRAITS_PRESENT"] = [", ".join(t) for t in merged["TRAIT_LIST"]]
    return merged.drop(columns=["TRAIT_LIST_DNA", "TRAIT_LIST_RNA"])


def trait_sharing_filter(df: pd.DataFrame, key: str) -> pd.DataFrame:
    """Count presence among user-selected traits and keep SNPs present in >= N of them."""
    all_traits = sorted({t for traits in df["TRAIT_LIST"] for t in traits})

    # A keyed multiselect keeps its value across reruns, so traits that first appear after a
    # new run (or a renamed trait) would silently stay unselected and every SNP carrying them
    # would be under-counted. Select newly seen traits; keep the user's deselections.
    traits_key, known_key = f"{key}_traits", f"{key}_known_traits"
    if traits_key in st.session_state:
        previously_known = set(st.session_state.get(known_key, all_traits))
        kept = {t for t in st.session_state[traits_key] if t in all_traits}
        st.session_state[traits_key] = sorted(kept | (set(all_traits) - previously_known))
    else:
        st.session_state[traits_key] = all_traits
    st.session_state[known_key] = all_traits

    selected = set(st.multiselect(
        "Traits to count",
        all_traits,
        key=traits_key, persist_state="page",
        help="Traits with at least one BH-significant SNP in the latest run.",
    ))
    not_counted = [t for t in all_traits if t not in selected]
    if not_counted:
        st.caption(
            f"Counting {len(selected)} of {len(all_traits)} traits. Not counted in "
            f"**N traits (selected)**: {', '.join(not_counted)}."
        )

    n_selected = df["TRAIT_LIST"].map(lambda traits: len(selected.intersection(traits)))
    # Upper bound = highest count any SNP reaches, so every slider position can return rows
    max_n = max(int(n_selected.max()) if len(n_selected) else 0, 1)
    slider_key = f"{key}_min_n"
    if max_n > 1:
        if slider_key in st.session_state:
            st.session_state[slider_key] = min(max(int(st.session_state[slider_key]), 1), max_n)
            min_n = st.slider("Present in ≥ N selected traits", 1, max_n, key=slider_key, persist_state="page")
        else:
            min_n = st.slider("Present in ≥ N selected traits", 1, max_n, 1, key=slider_key, persist_state="page")
    else:
        min_n = 1
    return df.assign(N_SELECTED=n_selected)[n_selected >= min_n]


def search_filter(df: pd.DataFrame, query: str, columns: list) -> pd.DataFrame:
    if not query:
        return df
    mask = pd.Series(False, index=df.index)
    for col in columns:
        mask |= df[col].astype(str).str.contains(query.strip(), case=False, regex=False)
    return df[mask]


def show_table(df: pd.DataFrame, columns: list, file_name: str, key: str) -> None:
    sorted_df = df.sort_values(["N_SELECTED", columns[-1]], ascending=[False, True])
    st.dataframe(
        sorted_df[columns], hide_index=True, width="stretch", height=520, column_config=COLUMN_CONFIG
    )
    st.download_button(
        "⬇️ Export filtered table (TSV)",
        sorted_df[columns].to_csv(sep="\t", index=False).encode("utf-8"),
        file_name=file_name,
        mime="text/tab-separated-values",
        key=f"{key}_download",
    )


UPSET_SORTS = {"Size (largest first)": "size", "Degree (most traits first)": "degree"}


def upset_section(view: pd.DataFrame, prefix: str, traits: list, gene_sets: dict, snp_columns: list) -> None:
    """Interactive UpSet plot of the SNPs (or genes) of a filtered Step 2 table across the selected traits,
    plus an inspector listing the members of one intersection. Widget keys: {prefix}_upset_*.

    gene_sets: {label: gene cells aligned with `view`}; snp_columns: member table columns for SNPs.
    """
    st.subheader("Cross-trait overlap (UpSet)")
    c_entity, c_degree, c_top, c_sort = st.columns([1.1, 1, 1.3, 1.3])
    entity = c_entity.radio("Count", ["SNPs", "Genes"], horizontal=True, key=f"{prefix}_upset_entity", persist_state="page")
    max_degree = max(len(traits), 2)
    degree_key = f"{prefix}_upset_min_degree"
    if degree_key in st.session_state:   # the trait selection may have shrunk since the last run
        st.session_state[degree_key] = min(max(int(st.session_state[degree_key] or 2), 1), max_degree)
        min_degree = c_degree.number_input("Min. traits per intersection", 1, max_degree, step=1, key=degree_key, persist_state="page",
                                           help="2 keeps cross-trait overlaps only; 1 adds single-trait items.")
    else:
        min_degree = c_degree.number_input("Min. traits per intersection", 1, max_degree, 2, step=1, key=degree_key, persist_state="page",
                                           help="2 keeps cross-trait overlaps only; 1 adds single-trait items.")
    min_degree = int(min_degree)
    top_n = c_top.slider("Top intersections", 5, 40, 20, key=f"{prefix}_upset_top_n", persist_state="page")
    sort_by = UPSET_SORTS[c_sort.selectbox("Sort by", list(UPSET_SORTS), key=f"{prefix}_upset_sort", persist_state="page")]

    if entity == "Genes":
        names = list(gene_sets)
        name = st.selectbox("Gene set", names, key=f"{prefix}_upset_gene_set", persist_state="page") if len(names) > 1 else names[0]
        cells, item_label, unit = gene_sets[name], "genes", "gene"
    else:
        cells, item_label, unit = view["SNP"], "SNPs", "SNP"

    sets = trait_item_sets(zip(view["TRAIT_LIST"], cells), traits)
    if not any(sets.values()):
        if entity == "Genes":
            st.info("No gene annotations for the SNPs shown (this gene set is empty, or the annotation step "
                    "has not been run yet). Switch to **SNPs**, or pick another gene set.")
        else:
            st.info("No SNPs to plot: select at least one trait and loosen the filters above.")
        return
    data = compute_upset(sets, min_degree=min_degree, sort_by=sort_by, top_n=top_n)
    if not data.intersections:
        st.info(f"No {unit} is shared by ≥ {min_degree} of the selected traits. "
                "Lower **Min. traits per intersection** (1 shows single-trait items).")
        return

    basis = ("A gene counts for a trait when at least one of its SNPs shown above is BH-significant there. "
             if entity == "Genes" else "")
    st.caption(
        f"Built from the table above (its trait selection and filters). Each {unit} is counted once, in the "
        f"exact combination of selected traits where it is present. {basis}"
        f"Showing {len(data.intersections)} of {data.n_matching:,} intersections with ≥ {min_degree} "
        f"traits · {data.n_items:,} {item_label} in total."
        + (f" No {item_label} for: {', '.join(data.empty_traits)}." if data.empty_traits else "")
    )
    st.plotly_chart(upset_figure(data, item_label, NAV_ACCENT), width="stretch", key=f"{prefix}_upset_chart")

    # Intersection inspector
    # The key carries a checksum of the plotted intersections, so a new list (other gene set, filters,
    # sort or top N) starts a fresh selectbox instead of keeping a selection that no longer exists
    labels = [x.label(item_label) for x in data.intersections]
    inspect_key = f"{prefix}_upset_inspect_{zlib.crc32(chr(31).join(labels).encode('utf-8')):08x}"
    chosen = data.intersections[labels.index(st.selectbox("Inspect intersection", labels, key=inspect_key, persist_state="page"))]
    members = set(chosen.items)
    if entity == "Genes":
        snps_of = {}
        for snp, cell in zip(view["SNP"], cells):
            for gene in clean_items(cell) & members:
                snps_of.setdefault(gene, set()).add(snp)
        table = pd.DataFrame({
            "Gene": chosen.items,
            "N SNPs": [len(snps_of.get(g, ())) for g in chosen.items],
            "SNPs": [", ".join(sorted(snps_of.get(g, ()))) for g in chosen.items],
        })
    else:
        table = view.loc[view["SNP"].isin(members), snp_columns].sort_values("SNP")
    st.dataframe(table, hide_index=True, width="stretch", height=min(38 + 35 * len(table), 360),
                 column_config=COLUMN_CONFIG)
    st.download_button(
        f"⬇️ Export these {len(table):,} {item_label} (TSV)",
        table.to_csv(sep="\t", index=False).encode("utf-8"),
        file_name=f"{prefix}_upset_{chosen.degree}traits_{len(table)}{item_label}.tsv",
        mime="text/tab-separated-values",
        key=f"{prefix}_upset_download",
    )


def chr_position_stamps() -> tuple:
    """(label, path, mtime) of every local hg19 SNP-position source that exists, in priority order;
    keys the position cache so a new run or annotation refreshes it."""
    rna_cfg = config.get("rna") or {}
    ucsc_cache = ROOT / rna_cfg.get("ucsc_cache_file", "results/.cache/ucsc_hg19_genes_cache.json")
    ensembl_cache = ROOT / rna_cfg.get("ensembl_cache_file", "results/.cache/ensembl_grch37_genes_cache.json")
    ld_dir = ROOT / (config.get("ldsc") or {}).get("ld_ref_chr", "data/reference/LDscores/")
    candidates = [
        (chr_track.SRC_RNA_TABLE, RNA_GENES_TABLE),
        (chr_track.SRC_DBSNP_CACHE, ucsc_cache.parent / chr_track.UCSC_POSITIONS_CACHE),
        (chr_track.SRC_GENE_CACHE, ucsc_cache),
        (chr_track.SRC_GENE_CACHE, ensembl_cache),
    ]
    stamps = [(label, str(path), path.stat().st_mtime) for label, path in candidates if path.is_file()]
    ld_files = sorted(ld_dir.glob("*.l2.ldscore.gz")) if ld_dir.is_dir() else []
    if ld_files:
        stamps.append((chr_track.SRC_LDSC, str(ld_dir), max(f.stat().st_mtime for f in ld_files)))
    return tuple(stamps)


@st.cache_data(show_spinner="Reading local hg19 SNP positions (no online lookup)…")
def local_snp_positions(snps: tuple, stamps: tuple) -> dict:
    """{rsID: (chrom, pos, source)} for `snps` from local files only (see chr_position_stamps)."""
    sources = []
    for label, path, _ in stamps:
        if label == chr_track.SRC_LDSC:
            positions = chr_track.read_ldscore_positions(path, snps)
        elif label == chr_track.SRC_RNA_TABLE:
            positions = chr_track.read_table_positions(path)
        else:
            positions = chr_track.read_cache_positions(path)
        sources.append((label, positions))
    return chr_track.merge_position_sources(sources, snps)


@st.cache_data(show_spinner=False)
def dna_track_lookups(cpg_path: str, cpg_mtime: float, map_path: str, map_mtime: float) -> tuple:
    """(CpG hg19 positions, ASM tag-SNP set) from the DNA reference tables."""
    return chr_track.read_cpg_positions(cpg_path), chr_track.read_tag_snps(map_path)


def dna_reference_lookups() -> tuple:
    """(CpG hg19 positions, ASM tag-SNP set) for the configured DNA reference tables (cached on mtimes)."""
    dna_cfg = config.get("dna") or {}
    cpg_path = ROOT / dna_cfg.get("cpg_coordinates", "data/annotations/cpg_coordinates_hg19.tsv")
    map_path = ROOT / dna_cfg.get("mapping_table", "data/methylation/DNA_ASM_mapping_table.tsv")
    return dna_track_lookups(
        str(cpg_path), cpg_path.stat().st_mtime if cpg_path.exists() else 0.0,
        str(map_path), map_path.stat().st_mtime if map_path.exists() else 0.0,
    )


def chr_track_records(view: pd.DataFrame, track: str, positions: dict, cpg_fallback: bool) -> pd.DataFrame:
    """Per-SNP records of a filtered Step 2 table for chr_pleiotropy_track (trait count = N selected)."""
    selected = set(st.session_state.get(f"{track}_traits", []))
    multi = dna_snps & rna_snps
    cpg_coords, tags = dna_reference_lookups() if track == "dna" else ({}, set())
    rows = []
    for row in view.itertuples(index=False):
        hit = positions.get(row.SNP)
        approximate = False
        if hit is None and cpg_fallback and track == "dna":
            cpg = chr_track.cpg_position(row.CPG_IDS, cpg_coords)
            if cpg is not None:
                hit, approximate = (cpg[0], cpg[1], chr_track.SRC_CPG), True
        if track == "dna":
            gene = row.CONCORDANT_GENES if row.CONCORDANT_GENES not in ("", "NA") else row.CPG_GENES_5KB
            category = chr_track.TAG_SNP if row.SNP in tags else chr_track.LD_PROXY
        else:
            gene, category = row.GENES, None
        rows.append({
            "rsid": row.SNP, "chrom": hit[0] if hit else None, "pos": hit[1] if hit else None,
            "trait_count": row.N_SELECTED, "traits": [t for t in row.TRAIT_LIST if t in selected],
            "gene": gene, "category": category, "multi_omics": row.SNP in multi,
            "pos_source": hit[2] if hit else "", "approximate": approximate,
        })
    return pd.DataFrame(rows, columns=chr_track.LOCI_COLUMNS)


def chr_track_section(view: pd.DataFrame, track: str) -> None:
    """hg19 Chromosome Pleiotropy Track (lollipop / ideogram) of a filtered Step 2 table.
    Local coordinates only; widget keys {track}_chr_track_*."""
    key = f"{track}_chr_track"
    st.subheader("Chromosome pleiotropy track (hg19)")
    if view.empty:
        st.info("No SNPs in the table above. Relax the filters to see the chromosome track.")
        return
    positions = local_snp_positions(effect_universe, chr_position_stamps())

    is_dna = track == "dna"
    if is_dna:
        c_set, c_fallback = st.columns([1, 2], vertical_alignment="bottom")
        snp_set = c_set.selectbox("SNPs", list(CHR_TRACK_SNP_SETS), key=f"{key}_snp_set", persist_state="page",
                                  help="Tag SNP = ASM tag SNP of at least one CpG (DNA_ASM_mapping_table.tsv).")
        cpg_fallback = c_fallback.checkbox(
            "Place SNPs without a local hg19 position at their ASM CpG (approximate)", value=False,
            key=f"{key}_cpg_fallback", persist_state="page",
            help="DNA tables store no SNP positions. Exact positions come from local files (LDSC HapMap3 "
            "reference, RNA annotation table and caches); the others can be drawn at the lower-median hg19 "
            "position of their linked CpGs (open markers; ASM SNPs can lie up to ~1 Mb from their CpG).",
        )
    else:
        snp_set, cpg_fallback = "All SNPs", False
    records = chr_track_records(view, track, positions, cpg_fallback)

    views = [chr_track.ALL_CHROMOSOMES] + chr_track.present_chromosomes(records)
    if st.session_state.get(f"{key}_view") not in views:
        st.session_state[f"{key}_view"] = chr_track.ALL_CHROMOSOMES
    max_n = max(int(view["N_SELECTED"].max()), 1)
    min_key = f"{key}_min_traits"
    st.session_state[min_key] = min(max(int(st.session_state.get(min_key, 2)), 1), max_n)
    colors = list(CHR_TRACK_COLORS) if is_dna else [c for c, v in CHR_TRACK_COLORS.items() if v != "category"]

    c_view, c_min, c_color, c_labels = st.columns([1.1, 1.2, 1.4, 1.1])
    chosen_view = c_view.selectbox("View", views, key=f"{key}_view", persist_state="page",
                                   help="Whole genome, or one chromosome with its real hg19 position in Mb.")
    if max_n > 1:
        min_traits = c_min.slider("Minimum traits", 1, max_n, key=min_key, persist_state="page",
                                  help="Present in at least this many selected traits.")
    else:
        min_traits = 1
        c_min.caption("Minimum traits: 1 (no SNP is shared by more than one selected trait).")
    color_label = c_color.selectbox("Color / highlight", colors, key=f"{key}_color", persist_state="page")
    top_k = c_labels.slider("Peak labels (top K)", 0, 20, 8, key=f"{key}_labels", persist_state="page")

    data = chr_track.prepare_chr_track_data(records, min_traits, chosen_view, CHR_TRACK_SNP_SETS[snp_set])
    st.plotly_chart(chr_track.build_chr_pleiotropy_figure(data, CHR_TRACK_COLORS[color_label], top_k),
                    width="stretch", key=f"{key}_chart")

    spanned = data.chromosomes_spanned
    summary = (f"**{data.n_loci:,}** SNPs plotted on **{len(spanned)}** chromosome{'s' if len(spanned) != 1 else ''}"
               f" · minimum {min_traits} selected trait{'s' if min_traits != 1 else ''}")
    if data.n_loci:
        sources = data.loci["pos_source"].value_counts()
        summary += " · positions: " + ", ".join(f"{n:,} {label}" for label, n in sources.items())
    st.markdown(summary)
    notes = []
    if data.n_unmapped:
        hint = (" Tick *Place SNPs … at their ASM CpG* to draw them approximately." if is_dna and not cpg_fallback
                else " Run the RNA gene annotation (RNA Methylation Only) to add positions." if not is_dna else "")
        notes.append(f"{data.n_unmapped:,} SNP{'s' if data.n_unmapped != 1 else ''} passing the filters "
                     f"{'have' if data.n_unmapped != 1 else 'has'} no local hg19 position and "
                     f"{'are' if data.n_unmapped != 1 else 'is'} not plotted (no online lookup).{hint}")
    if data.n_approximate:
        notes.append(f"{data.n_approximate:,} SNPs are drawn at their ASM CpG position (open markers, approximate).")
    if data.n_other_chrom:
        notes.append(f"{data.n_other_chrom:,} SNPs passing the filters lie on other chromosomes.")
    if notes:
        st.caption(" ".join(notes))

    with st.expander(f"Loci in view ({data.n_loci:,})"):
        loci = data.loci.assign(
            _o=data.loci["chrom"].map(chr_track.CHROM_ORDER.index),
            traits=data.loci["traits"].map(", ".join),
        ).sort_values(["trait_count", "_o", "pos"], ascending=[False, True, True])
        columns = {"rsid": "rsID", "chrom": "chr", "pos": "pos (hg19)", "trait_count": "trait_count",
                   "gene": "gene", "traits": "traits"}
        if is_dna:
            columns["category"] = "category"
        columns.update({"multi_omics": "multi_omics", "pos_source": "position source"})
        table = loci[list(columns)].rename(columns=columns)
        st.dataframe(table, hide_index=True, width="stretch", height=min(400, 38 + 35 * max(len(table), 1)))
        st.download_button(
            "⬇️ Export loci (TSV)", table.to_csv(sep="\t", index=False).encode("utf-8"),
            file_name=f"chromosome_track_{track}_{chosen_view.replace(' ', '_')}.tsv",
            mime="text/tab-separated-values", key=f"{key}_download",
        )


def table_mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


@st.cache_data(show_spinner=False, max_entries=16)
def candidate_locus_table(dna_mtime: float, rna_mtime: float, traits: tuple) -> pd.DataFrame:
    """Unified one-row-per-rsID table of both pleiotropy tables for the counted traits (mtimes key the
    cache; 0.0 = table missing)."""
    dna = load_pleiotropy(str(DNA_TABLE), dna_mtime) if dna_mtime else None
    rna = load_pleiotropy(str(RNA_TABLE), rna_mtime) if rna_mtime else None
    tags = dna_reference_lookups()[1] if dna is not None else set()
    return cand.build_candidate_locus_table(dna, rna, traits, tags)


@st.cache_data(show_spinner=False, max_entries=64)
def candidate_selection(dna_mtime: float, rna_mtime: float, traits: tuple, criteria: tuple, stamps: tuple) -> tuple:
    """(passing SNPs, funnel, criteria summary, gene table, SNPs without a gene, assay background genes) for one
    filter set (criteria = (min_traits, required_traits, gene_query, exclude_mhc)). Local hg19 SNP positions
    (same sources as the chromosome track; stamps = chr_position_stamps()) are read only when exclude_mhc."""
    locus = candidate_locus_table(dna_mtime, rna_mtime, traits)
    c = cand.Criteria(*criteria)
    # sorted rsIDs = the chromosome track's effect_universe -> shares its local_snp_positions cache entry
    positions = local_snp_positions(tuple(sorted(locus["rsid"])), stamps) if c.exclude_mhc else None
    snps, funnel, summary = cand.filter_candidates(locus, c, positions)
    genes = cand.derive_candidate_genes(snps)
    background = cand.background_genes(locus, c.exclude_mhc, positions)
    return snps, funnel, summary, genes.genes, genes.n_snps_without_gene, background


def check(flag) -> str:
    return "✓" if flag else "—"


def candidate_explorer_section() -> None:
    """Candidate SNP / gene selection with three filters (minimum traits, must-include traits, rsID / gene
    search) over every loaded trait. Widget keys cand_exp_*; result handed off in
    st.session_state[CANDIDATE_SELECTION_KEY]."""
    has_dna = dna_table is not None and len(dna_table) > 0
    has_rna = rna_table is not None and len(rna_table) > 0
    if not (has_dna and has_rna):
        missing, present = ("DNA", "RNA") if not has_dna else ("RNA", "DNA")
        st.info(f"No {missing} methylation results yet: candidates come from the {present} track only. "
                f"Run **{missing} Methylation Only** from Step 1 to add them.")
    for key, value in CAND_DEFAULTS.items():
        st.session_state.setdefault(key, value)

    traits = list(effect_traits)   # every trait of the loaded pleiotropy tables is counted
    dna_mtime, rna_mtime = table_mtime(DNA_TABLE) if has_dna else 0.0, table_mtime(RNA_TABLE) if has_rna else 0.0
    locus = candidate_locus_table(dna_mtime, rna_mtime, tuple(traits))

    # Reconcile stale widget state before the widgets are created
    max_n = max(int(locus["trait_count"].max()) if len(locus) else 1, 1)
    st.session_state["cand_exp_min_traits"] = min(max(int(st.session_state["cand_exp_min_traits"]), 1), max_n)
    st.session_state["cand_exp_required"] = [t for t in st.session_state["cand_exp_required"] if t in traits]

    with st.container(border=True, key="cand_exp_filters"):
        st.markdown("**Filters** · SNPs of the DNA and RNA pleiotropy tables, counted over all loaded traits")
        c_min, c_req, c_search = st.columns([1, 1.6, 1.1], vertical_alignment="bottom")
        if max_n > 1:
            min_traits = c_min.slider("Minimum traits", 1, max_n, key="cand_exp_min_traits")
        else:
            min_traits = 1
            c_min.caption("Minimum traits: 1 (no SNP is shared by more than one loaded trait).")
        required = c_req.multiselect("Must include trait(s)", traits, key="cand_exp_required",
                                     help="A SNP passes only if it is significant in every trait listed here.")
        query = c_search.text_input("Search rsID / Gene", key="cand_exp_search",
                                    help="Case-insensitive substring of the rsID or of any mapped gene.")
        exclude_mhc = st.toggle(
            "Exclude extended MHC (chr6:25–34 Mb)", key="cand_exp_exclude_mhc",
            help="Sensitivity check: drops SNPs at GRCh37/hg19 chr6:25,000,000–34,000,000 so long-range LD across the "
            "HLA / histone clusters cannot dominate the candidates and the pathway enrichment (its assay background "
            "too). SNP positions come from local files only; SNPs without a local position are kept.")
    criteria = cand.Criteria(min_traits, tuple(required), query, exclude_mhc)
    snps, funnel, summary, genes, n_without_gene, background = candidate_selection(
        dna_mtime, rna_mtime, tuple(traits),
        (criteria.min_traits, criteria.required_traits, criteria.gene_query, criteria.exclude_mhc),
        chr_position_stamps())

    with st.container(border=True, key="cand_exp_funnel"):
        st.markdown("**Filter funnel** · " + cand.format_funnel(funnel))
        st.caption(f"Criteria: {summary}")
        if criteria.exclude_mhc:
            unmapped = funnel["mhc_unmapped"]
            st.caption(f"Non-MHC filter: {funnel['mhc_excluded']:,} SNP{'' if funnel['mhc_excluded'] == 1 else 's'} "
                       f"with a local hg19 position in chr6:25–34 Mb excluded. "
                       + (f"{unmapped:,} of the {funnel['final']:,} passing SNPs have no local hg19 position and were "
                          "kept unchecked." if unmapped else "Every passing SNP has a local hg19 position."))

    gene_list = genes["gene"].tolist()
    st.session_state[CANDIDATE_SELECTION_KEY] = {
        "snps": sorted(snps["rsid"]), "genes": sorted(gene_list, key=str.casefold),
        "criteria_summary": summary, "snps_df": snps, "genes_df": genes, "traits": traits,
        "exclude_mhc": criteria.exclude_mhc, "background_genes": background,
    }
    st.caption(f"Active candidate set: **{len(snps):,} SNP{'' if len(snps) == 1 else 's'} · "
               f"{len(gene_list):,} mapped gene{'' if len(gene_list) == 1 else 's'}**, ready for downstream enrichment.")

    st.session_state.setdefault("cand_exp_output", "snps")
    labels = {"snps": f"Candidate SNPs ({len(snps):,})", "genes": f"Derived Candidate Genes ({len(gene_list):,})"}
    output = st.segmented_control("Output", list(labels), format_func=labels.get, key="cand_exp_output",
                                  label_visibility="collapsed") or "snps"
    join = ", ".join
    if output == "snps":
        shown = pd.DataFrame({
            "rsID": snps["rsid"], "Layers": snps["layers"], "Traits": snps["trait_count"],
            "DNA traits": snps["dna_trait_count"], "RNA traits": snps["rna_trait_count"],
            "Tag SNP": snps["is_tag_snp"].map(check), "TSS ≤ 5 kb": snps["has_tss_gene"].map(check),
            "Brain eQTL": snps["has_eqtl_gene"].map(check), "TSS = eQTL": snps["tss_eqtl_concordant"].map(check),
            "RNA Gene": snps["has_rna_gene"].map(check), "Gene(s)": snps["genes"].map(join),
            "Trait List": snps["traits"].map(join),
        })
        st.dataframe(shown, hide_index=True, width="stretch", height=min(460, 38 + 35 * max(len(shown), 1)))
        export = snps.drop(columns=["evidence_categories"]).assign(**{
            col: snps[col].map(join) for col in ("traits", "dna_traits", "rna_traits", "tss_genes", "eqtl_genes",
                                                 "concordant_genes", "dna_genes", "rna_genes", "genes")
        })
        st.download_button("⬇️ Download Candidate SNPs (.tsv)", export.to_csv(sep="\t", index=False).encode("utf-8"),
                           file_name="candidate_snps.tsv", mime="text/tab-separated-values",
                           key="cand_exp_download_snps")
    else:
        shown = pd.DataFrame({
            "Gene": genes["gene"], "Layers": genes["layers"], "Passing SNPs": genes["passing_snps_count"],
            "Traits": genes["trait_count"], "Tag SNP": genes["has_tag_snp"].map(check),
            "TSS ≤ 5 kb": genes["has_tss"].map(check), "Brain eQTL": genes["has_eqtl"].map(check),
            "TSS = eQTL": genes["has_tss_eqtl_concordant"].map(check), "RNA overlap": genes["has_rna_overlap"].map(check),
            "Supporting SNPs": genes["supporting_snps"].map(join), "Trait List": genes["traits"].map(join),
        })
        st.dataframe(shown, hide_index=True, width="stretch", height=min(460, 38 + 35 * max(len(shown), 1)))
        if n_without_gene:
            st.caption(f"{n_without_gene:,} passing SNP{'s have' if n_without_gene != 1 else ' has'} no mapped gene "
                       f"and {'are' if n_without_gene != 1 else 'is'} not listed here.")
        export = genes.assign(supporting_snps=genes["supporting_snps"].map(join), traits=genes["traits"].map(join))
        c_tsv, c_txt, _ = st.columns([1, 1, 2])
        c_tsv.download_button("⬇️ Download Candidate Genes (.tsv)",
                              export.to_csv(sep="\t", index=False).encode("utf-8"),
                              file_name="candidate_genes.tsv", mime="text/tab-separated-values",
                              key="cand_exp_download_genes", width="stretch")
        c_txt.download_button("⬇️ Download Gene List (.txt)", ("\n".join(gene_list) + "\n" if gene_list else "").encode("utf-8"),
                              file_name="candidate_gene_list.txt", mime="text/plain",
                              key="cand_exp_download_gene_list", width="stretch")

    st.subheader("Candidate flow (Sankey)")
    c_mode, c_max = st.columns([2, 1], vertical_alignment="bottom")
    mode_label = c_mode.radio("Mode", list(CAND_SANKEY_MODES), key="cand_exp_sankey_mode", horizontal=True)
    mode = CAND_SANKEY_MODES[mode_label]
    if mode == "detailed":
        max_snps = c_max.slider("Max SNPs to display", 1, 50, 15, key="cand_exp_sankey_max_snps")
        max_genes = 20
    else:
        max_genes = c_max.slider("Max genes to display", 1, 60, 20, key="cand_exp_sankey_max_genes")
        max_snps = 15
    fig = cand.build_candidate_sankey_figure(snps, mode, max_snps, max_genes)
    st.plotly_chart(fig, width="stretch", key="cand_exp_sankey_chart")
    if len(snps):
        legend = ("SNP colors: violet = Multi-Omics (DNA + RNA), dark blue = DNA tag SNP, light blue = DNA LD proxy, "
                  "teal = RNA m6A; ribbons take the SNP color." if mode == "detailed" else
                  "Middle column = evidence layer of each SNP-gene link (a DNA gene takes its strongest DNA evidence: "
                  "concordant > brain eQTL > TSS ≤ 5 kb); ribbon width = number of SNPs.")
        st.caption(legend)
    gprofiler_section(st.session_state[CANDIDATE_SELECTION_KEY])


def gprof_go_driver(row) -> str:
    return ("✓" if row["highlighted"] else "—") if str(row["source"]).startswith("GO:") else "n/a"


def gprofiler_section(selection: dict) -> None:
    """On-demand g:Profiler enrichment of the Candidate Explorer genes (keys cand_exp_gprof_*). Queries only on
    the Run button; results are cached on disk (results/.cache/gprofiler/) and kept in session state. The assay
    background is selection["background_genes"] (non-MHC when selection["exclude_mhc"])."""
    universe, non_mhc = selection["background_genes"], selection["exclude_mhc"]
    st.divider()
    c_title, c_guide = st.columns([3, 1], vertical_alignment="center")
    c_title.subheader("Pathway & GO Enrichment (g:Profiler)")
    with c_guide.container(horizontal=True, horizontal_alignment="right"):
        with st.popover("More info · Databases & settings", type="tertiary", icon=":material/info:",
                        key="cand_exp_gprof_guide"), st.container(key="cand_exp_gprof_guide_body", gap="small"):
            st.markdown(gprof.database_guide_markdown())
    for key, value in GPROF_DEFAULTS.items():
        st.session_state.setdefault(key, value)
    st.session_state["cand_exp_gprof_sources"] = [s for s in st.session_state["cand_exp_gprof_sources"]
                                                  if s in gprof.SOURCES]

    with st.expander("Optional: paste or edit custom gene list", expanded=False):
        use_custom = st.checkbox("Use this gene list instead of the Candidate Explorer genes",
                                 key="cand_exp_gprof_use_custom")
        custom_text = st.text_area("Gene symbols (one per line, or separated by commas / spaces)",
                                   key="cand_exp_gprof_custom", height=120,
                                   help="For ad-hoc tests; the Candidate Explorer filters above stay unchanged.")
    custom_genes = gprof.clean_genes(custom_text)
    if use_custom and custom_genes:
        genes = custom_genes
        st.caption(f"Input: **{len(genes):,} unique gene{'' if len(genes) == 1 else 's'}** from the custom list "
                   "(not filtered by the Candidate Explorer filters or the Non-MHC toggle)")
    else:
        genes = gprof.clean_genes(selection["genes"])
        st.caption(f"Input: **{len(genes):,} unique gene{'' if len(genes) == 1 else 's'}** from "
                   f"{len(selection['snps']):,} SNP{'' if len(selection['snps']) == 1 else 's'} · "
                   f"Criteria: {selection['criteria_summary']}"
                   + (" · custom list is empty, using the candidate genes" if use_custom else ""))

    c_src, c_bg, c_method, c_driver, c_run = st.columns([1.9, 1.5, 1.1, 1.05, 0.9], vertical_alignment="bottom")
    sources = c_src.multiselect("Databases", list(gprof.SOURCES), key="cand_exp_gprof_sources",
                                help="GO:BP / GO:MF / GO:CC = Gene Ontology biological process / molecular function "
                                "/ cellular component; REAC = Reactome; KEGG; WP = WikiPathways.")
    domain_scope = c_bg.selectbox(
        "Background", list(gprof.DOMAIN_SCOPES), key="cand_exp_gprof_background",
        format_func=lambda s: ("Whole genome (annotated)" if s == "annotated"
                               else f"Assay background ({len(universe):,} non-MHC methylation genes)" if non_mhc
                               else f"Assay background (all {len(universe):,} loaded methylation genes)"),
        help="Whole genome: all annotated human genes. Assay background: only the genes mapped to any SNP of the "
        "loaded DNA ASM and RNA m6A tables (corrects for the genes the assays can reach); with *Exclude extended "
        "MHC* on, only genes of the SNPs outside chr6:25–34 Mb.")
    method = c_method.selectbox("Multiple-testing correction", list(gprof.METHODS), key="cand_exp_gprof_method",
                                format_func=lambda m: "BH FDR (5%)" if m == "fdr" else "g:SCS (5%)",
                                help="BH FDR matches the pipeline's correction; g:SCS is g:Profiler's default.")
    driver_only = c_driver.checkbox(
        "GO driver terms only", key="cand_exp_gprof_driver",
        help="Collapses redundant GO hierarchy hits to g:Profiler's highlighted driver terms. Reactome, KEGG and "
        "WikiPathways terms are always kept (g:Profiler highlights GO terms only).")
    run = c_run.button("Run enrichment", type="primary", key="cand_exp_gprof_run", width="stretch",
                       disabled=not genes or not sources)

    background = universe if domain_scope == "custom_annotated" else None
    # Disk cache key = request hash (incl. the sorted background); the stale check also tracks the Non-MHC toggle,
    # so flipping it always flags the shown result even when the request itself is unchanged.
    current_key = (gprof.query_key(genes, sources, domain_scope, background, method) + f"|non_mhc={non_mhc}"
                   if genes and sources else "")
    stored = st.session_state.get(GPROF_RESULT_KEY)
    # "Re-query (ignore cache)" sets this flag (on_click); it applies only to the settings it was shown for
    refresh = (bool(st.session_state.pop("cand_exp_gprof_refresh_clicked", False)) and bool(stored)
               and stored["key"] == current_key)
    if run or refresh:
        with st.spinner("Querying g:Profiler…" if refresh else "Running g:Profiler enrichment…"):
            result = gprof.run_gprofiler_enrichment(genes, sources, domain_scope, background, method,
                                                    cache_dir=GPROF_CACHE_DIR, force_refresh=refresh)
        stored = {"key": current_key, "result": result, "non_mhc": non_mhc}
        st.session_state[GPROF_RESULT_KEY] = stored
    if not stored:
        st.caption("Choose databases and a background, then press **Run enrichment** (nothing is sent until then; "
                   "only gene symbols are sent to g:Profiler).")
        return
    result = stored["result"]
    if stored["key"] != current_key:
        st.caption("Candidate selection, Non-MHC toggle or enrichment settings changed since the last run — click "
                   "**Run enrichment** to refresh. Showing the previous results.")
    if not result.ok:
        st.error(result.error)
        return

    shown = gprof.filter_enrichment_results(result.terms, driver_only=driver_only)
    settings = result.settings
    bg_text = ("whole genome (annotated)" if settings["domain_scope"] == "annotated"
               else f"{'non-MHC ' if stored.get('non_mhc') else ''}assay background ({settings['n_background']:,} genes)")
    origin = (f"Loaded from local cache ({result.timestamp})" if result.from_cache
              else "Live g:Profiler query · saved to cache" + (" (via environment proxy)" if result.via_proxy else ""))
    count = f"{result.n_terms:,} enriched term{'' if result.n_terms == 1 else 's'}"
    if driver_only:
        count += f" ({len(shown):,} after GO driver filter)"
    c_status, c_refresh = st.columns([5, 1], vertical_alignment="center")
    c_status.caption(f"**{count}** · {origin} · Background: {bg_text} · "
                     f"Correction: {'BH FDR' if settings['method'] == 'fdr' else 'g:SCS'} "
                     f"(p_adj ≤ {settings['threshold']:g}) · {', '.join(settings['sources'])}"
                     + (f" · g:Profiler {result.version}" if result.version else ""))
    if result.from_cache:
        c_refresh.button("Re-query (ignore cache)", key="cand_exp_gprof_refresh", width="stretch",
                         on_click=lambda: st.session_state.update(cand_exp_gprof_refresh_clicked=True),
                         disabled=stored["key"] != current_key)
    if result.unrecognized:
        st.caption(f"{len(result.unrecognized):,} input gene{'s' if len(result.unrecognized) != 1 else ''} not "
                   f"recognised by g:Profiler: {', '.join(result.unrecognized[:15])}"
                   + (" …" if len(result.unrecognized) > 15 else ""))

    c_x, c_top, c_fmt = st.columns([1.6, 1.6, 1], vertical_alignment="bottom")
    x_mode = c_x.radio("X-axis", list(gprof.X_MODES), format_func=gprof.X_MODES.get, key="cand_exp_gprof_x",
                       horizontal=True)
    top_n = c_top.slider("Max terms", 5, 40, key="cand_exp_gprof_top_n")
    fmt = c_fmt.selectbox("Image export", ["png", "svg"], format_func=str.upper, key="cand_exp_gprof_export",
                          help="Format of the camera button in the chart toolbar.")
    fig = gprof.build_enrichment_dotplot(shown, x_mode, top_n, settings["threshold"])
    st.plotly_chart(fig, width="stretch", key="cand_exp_gprof_chart",
                    config={"toImageButtonOptions": {"format": fmt, "filename": "candidate_enrichment_dotplot",
                                                     "scale": 2}})
    if len(shown):
        st.caption("Dot size = overlapping candidate genes; color and symbol = database. "
                   + ("Dotted line = significance threshold." if x_mode == "neg_log10_p" else
                      "Gene ratio = overlapping genes / query genes annotated in that database."))
        table = pd.DataFrame({
            "Source": shown["source"], "Term ID": shown["term_id"], "Term Name": shown["term_name"],
            "p_adj": shown["p_value"], "Overlap": shown["overlap_label"], "Gene Ratio": shown["gene_ratio"],
            "GO Driver": shown.apply(gprof_go_driver, axis=1), "Matching Candidate Genes": shown["genes_display"],
        })
        st.dataframe(table, hide_index=True, width="stretch", height=min(420, 38 + 35 * len(table)),
                     column_config={"p_adj": st.column_config.NumberColumn(format="%.2e"),
                                    "Gene Ratio": st.column_config.NumberColumn(format="percent"),
                                    "Overlap": st.column_config.TextColumn(help="Overlapping genes / term size")})
        export = shown.drop(columns=["genes"]).rename(columns={"p_value": "p_adj", "highlighted": "go_driver"})
        st.download_button("⬇️ Download Enriched Terms (.tsv)", export.to_csv(sep="\t", index=False).encode("utf-8"),
                           file_name="candidate_enrichment_terms.tsv", mime="text/tab-separated-values",
                           key="cand_exp_gprof_download")


@st.cache_data(show_spinner=False, max_entries=128)
def load_trait_effects(trait: str, gwas_path: str, signature: tuple, snps: tuple) -> tuple:
    """Per-trait effect statistics of `snps` (raw GWAS, disk-cached by snp_effects); `signature`
    (GWAS size, mtime) keys the in-memory cache so a replaced GWAS file is re-read."""
    return snp_effects.trait_effects(trait, gwas_path, snps, SNP_EFFECTS_CACHE_DIR)


def effect_forest(table: pd.DataFrame, allele: str, scale: str) -> go.Figure:
    """Harmonized BETA (± 1.96 SE) or Z per trait, centered on 0, colored and shaped by direction."""
    use_z = scale == EFFECT_SCALES[1]
    value_col = "Harmonized Z" if use_z else "Harmonized BETA"
    df = table.dropna(subset=[value_col]).sort_values(value_col)
    fig = go.Figure()
    for direction in (snp_effects.PROTECTIVE, snp_effects.NEUTRAL, snp_effects.RISK, snp_effects.UNKNOWN):
        part = df[df["Direction"] == direction]
        if part.empty:
            continue
        half_ci = (1.96 * part["SE"]).where(part["Harmonized BETA"].notna())
        symbols = [EFFECT_SYMBOLS[direction] + ("" if counted else "-open") for counted in part["COUNTED"]]
        fig.add_trace(go.Scatter(
            x=part[value_col], y=part["Trait"], mode="markers", name=direction,
            marker=dict(color=EFFECT_COLORS[direction], size=12, symbol=symbols, line=dict(width=2, color=EFFECT_COLORS[direction])),
            error_x=None if use_z else dict(type="data", array=half_ci.fillna(0), color=EFFECT_COLORS[direction],
                                            thickness=2, width=4),
            customdata=part[["Harmonized BETA", "CI_LOW", "CI_HIGH", "Harmonized OR", "Harmonized Z", "P-value",
                             "Harmonization status", "Original metric"]].to_numpy(),
            hovertemplate=(
                "<b>%{y}</b> · " + direction +
                "<br>BETA = %{customdata[0]:.4f} (95% CI %{customdata[1]:.4f} to %{customdata[2]:.4f})"
                "<br>OR = %{customdata[3]:.4f} · Z = %{customdata[4]:.2f} · P = %{customdata[5]:.2e}"
                "<br>%{customdata[6]} · original %{customdata[7]}<extra></extra>"
            ),
        ))
    fig.add_vline(x=0, line_dash="dash", line_width=1, line_color=EFFECT_COLORS[snp_effects.NEUTRAL])
    measure = "Harmonized Z" if use_z else "Harmonized BETA (95% CI)"
    fig.update_xaxes(title=f"← Protective   ·   {measure} for allele {allele}   ·   Risk →", zeroline=False)
    fig.update_yaxes(categoryorder="array", categoryarray=df["Trait"].tolist(), title=None)
    fig.update_layout(
        height=min(180 + 36 * len(df), 900),
        margin=dict(t=40, l=10, r=10, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    return fig


def snp_effect_inspector(view: pd.DataFrame, key: str, other_snps: set, other_track: str,
                         universe: tuple, all_traits: list, gwas_paths: dict) -> None:
    """Pick one filtered SNP and compare its harmonized effect size and direction across traits."""
    st.divider()
    st.subheader("🧭 SNP effect direction across traits")
    st.caption(
        "Compare the selected SNP's effect size (BETA / OR) and direction across the GWAS where it is "
        "BH-significant, with every trait harmonized to one reference allele. Statistics come from the raw "
        "GWAS files (the pipeline's tables keep no alleles); each trait's file is read once and cached."
    )
    if view.empty:
        st.info("No SNP matches the current filters.")
        return

    ordered = view.sort_values(["N_SELECTED", "MIN_FDR_BH"], ascending=[False, True])
    options = ordered["SNP"].tolist()
    select_key = f"{key}_effect_snp_select"
    if st.session_state.get(select_key) not in (None, *options):
        st.session_state.pop(select_key)               # filtered out since it was chosen
    n_traits = dict(zip(ordered["SNP"], ordered["N_TRAITS"]))

    def option_label(snp):
        label = f"{snp} · {n_traits[snp]} trait{'s' if n_traits[snp] != 1 else ''}"
        return label + (f" · ⇄ also in {other_track} methylation" if snp in other_snps else "")

    snp = st.selectbox(
        "SNP to inspect", options, index=None, key=select_key, persist_state="page", format_func=option_label,
        placeholder=f"Choose one of the {len(options):,} SNPs matching the filters…",
        help=f"Ordered like the table. ⇄ = the SNP is also BH-significant in the {other_track} methylation track.",
    )
    if snp is None:
        return

    col_flip, col_all, col_scale = st.columns([1, 1.4, 1.6])
    flip = col_flip.toggle("Flip reference allele", key=f"{key}_effect_flip", persist_state="page",
                           help="Report effects for the other allele (BETA → −BETA, OR → 1/OR).")
    include_all = col_all.toggle(
        "Include traits where it is not BH-significant", key=f"{key}_effect_all_traits", persist_state="page",
        help="Also show every other trait with BH-significant SNPs in this run. The first use reads those "
        "traits' GWAS files once (large files can take a few minutes); later views are instant.",
    )
    scale = col_scale.radio("Plot", EFFECT_SCALES, key=f"{key}_effect_scale", persist_state="page", horizontal=True)

    significant = list(ordered.set_index("SNP").at[snp, "TRAIT_LIST"])
    traits = sorted(set(all_traits) | set(significant)) if include_all else significant
    no_file = [t for t in traits if t not in gwas_paths]
    traits = [t for t in traits if t in gwas_paths]

    effects, failed = {}, []
    pending = [t for t in traits if snp_effects.needs_extraction(SNP_EFFECTS_CACHE_DIR, t, gwas_paths[t], universe)]
    status = st.status(f"Reading {len(pending)} GWAS file(s) once…", expanded=True) if pending else None
    for trait in traits:
        path = gwas_paths[trait]
        try:
            if status is not None and trait in pending:
                size_mb = os.path.getsize(path) / 1e6
                status.write(f"{trait} ({size_mb:,.0f} MB)")
            stat = os.stat(path)
            effects[trait], _ = load_trait_effects(trait, path, (stat.st_size, stat.st_mtime_ns), universe)
        except (OSError, ValueError) as exc:
            failed.append(f"{trait} ({exc})")
    if status is not None:
        status.update(label=f"Read {len(pending)} GWAS file(s); cached for later views.", state="complete", expanded=False)

    records = snp_effects.snp_records(snp, traits, effects)
    absent = [t for t in traits if t in effects and t not in set(records["TRAIT"])]
    if records.empty:
        st.info(f"{snp} was not found in the GWAS files of {', '.join(traits) or 'any selected trait'}.")
        return

    ref, table = snp_effects.harmonize_records(records, flip=flip)
    allele = ref.get("A1", "?")
    summary = snp_effects.concordance_summary(table, allele)
    banner = {"concordant_risk": st.success, "concordant_protective": st.success, "discordant": st.warning}
    banner.get(summary["kind"], st.info)(f"**{summary['message']}**")
    if ref:
        st.caption(
            f"Reference alleles A1_ref / A2_ref = **{ref['A1']} / {ref['A2']}**, from {ref['trait']}"
            + (" (flipped)" if ref["flipped"] else "") + f". Effects are for allele **{allele}**. "
            "Risk = harmonized BETA > 0 (OR > 1); for continuous traits, the allele increases the trait."
        )
    if (table["Harmonization status"] == snp_effects.STATUS_PAL_AMBIGUOUS).any():
        st.warning(
            "This is a palindromic (A/T or C/G) SNP and some files lack a usable effect-allele frequency "
            "(or it is close to 0.5), so their strand cannot be determined. Those rows show the direction implied "
            "by the allele labels, drawn as open markers, and are **not counted** in the summary."
        )

    shown = table.copy()
    shown["Direction"] = shown["Direction"].map(lambda d: f"{DIRECTION_ICONS.get(d, '')} {d}")
    if include_all:
        shown.insert(1, "BH significant", shown["Trait"].isin(significant))
    st.dataframe(
        shown.drop(columns=["CI_LOW", "CI_HIGH", "COUNTED", "Z_SOURCE"]),
        hide_index=True, width="stretch",
        column_config={
            "Harmonized BETA": st.column_config.NumberColumn(f"Harmonized BETA ({allele})", format="%.4f"),
            "Harmonized OR": st.column_config.NumberColumn(f"Harmonized OR ({allele})", format="%.4f"),
            "Harmonized Z": st.column_config.NumberColumn(f"Harmonized Z ({allele})", format="%.2f"),
            "SE": st.column_config.NumberColumn("SE", format="%.4f"),
            "P-value": st.column_config.NumberColumn("P-value", format="%.2e"),
            "BH significant": st.column_config.CheckboxColumn("BH significant"),
        },
    )
    plotted = table.dropna(subset=["Harmonized Z" if scale == EFFECT_SCALES[1] else "Harmonized BETA"])
    if plotted.empty:
        st.info("No trait has a value on this scale; switch the plot to the other scale.")
    else:
        st.plotly_chart(effect_forest(table, allele, scale), key=f"{key}_effect_forest")
    if scale == EFFECT_SCALES[0] and len(plotted) < len(table):
        st.caption(f"Not plotted (no BETA/OR, Z only): {', '.join(sorted(set(table['Trait']) - set(plotted['Trait'])))}. "
                   "Switch to **Harmonized Z** to see every trait.")

    notes = []
    if key == "dna":
        notes.append("For LD proxies, the effect shown is the SNP's own association in each GWAS "
                     "(the BH test was done on its tag SNP).")
    if absent:
        notes.append(f"Not in the GWAS file: {', '.join(absent)}.")
    if no_file:
        notes.append(f"No GWAS file found for: {', '.join(no_file)}.")
    if failed:
        notes.append(f"Could not read: {'; '.join(failed)}.")
    if "BETA" in set(records["METRIC"]):
        notes.append("BETA magnitudes are on each GWAS's own scale (log-odds for case-control logistic models, "
                     "trait units for linear models); exp(BETA) is an odds ratio only for log-odds. Compare "
                     "directions, or use the Z view to compare strength.")
    with st.expander("How these effects were harmonized"):
        st.markdown(
            "- **Scale:** OR → BETA = ln(OR); BETA → OR = exp(BETA); traits reporting only Z keep a harmonized Z. "
            "SE of an OR file is the SE of ln(OR). Z = reported Z, else BETA/SE, else from the two-sided P.\n"
            "- **Alleles:** same A1/A2 → aligned; swapped → BETA → −BETA, OR → 1/OR; strand complement of a "
            "non-palindromic SNP → strand-aligned/-flipped; A/T or C/G SNPs are resolved with the effect-allele "
            f"frequency only when MAF < {snp_effects.PALINDROME_MAF_MAX} in both files, otherwise flagged.\n"
            + "".join(f"- {note}\n" for note in notes)
        )
        st.dataframe(
            records.assign(**{"Z source": table["Z_SOURCE"].to_numpy()})[
                ["TRAIT", "A1", "A2", "METRIC", "REPORTED", "SE", "Z", "Z source", "P", "EAF"]],
            hide_index=True, width="stretch",
            column_config={"TRAIT": "Trait", "EAF": st.column_config.NumberColumn("EAF (A1)", format="%.3f")},
        )


def missing_results(track: str, target: str) -> None:
    st.info(
        f"No {track} methylation results yet. Run the pipeline with "
        f"**Both (DNA + RNA)** or **{target}** from **Step 1 · Pipeline**."
    )


# =====================================================================
# 4. GWAS Sumstats Munging (LDSC munge_sumstats.py)
# =====================================================================

@st.cache_data(show_spinner=False)
def gwas_header(path: str, mtime: float) -> list:
    return read_gwas_header(path)


def munged_signature() -> tuple:
    """Names, sizes and mtimes of results/munged/ files; keys the inventory cache."""
    if not MUNGED_DIR.is_dir():
        return ()
    return tuple(
        (p.name, p.stat().st_size, p.stat().st_mtime) for p in sorted(MUNGED_DIR.iterdir()) if p.is_file()
    )


@st.cache_data(show_spinner=False)
def munged_inventory(signature: tuple) -> pd.DataFrame:
    """One row per results/munged/*.sumstats.gz with summary metrics parsed from its LDSC log."""
    rows = []
    for name, size, mtime in signature:
        if not name.endswith(".sumstats.gz"):
            continue
        trait = name[: -len(".sumstats.gz")]
        log_path = MUNGED_DIR / f"{trait}.log"
        log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
        written = LDSC_WRITE_RE.search(log_text)
        row = {
            "Trait": trait,
            "Size (MB)": round(size / 1e6, 2),
            "Last modified": datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M"),
            "SNPs with Z": int(written.group(1).replace(",", "")) if written else None,
        }
        for label, pattern in LDSC_METRIC_RE.items():
            match = pattern.search(log_text)
            row[label] = float(match.group(1)) if match else None
        rows.append(row)
    return pd.DataFrame(rows, columns=["Trait", "Size (MB)", "Last modified", "SNPs with Z", *LDSC_METRIC_RE])


def file_head(path: Path, n_lines: int = 5) -> str:
    with open_text_auto(path) as f:
        return "".join(line for _, line in zip(range(n_lines), f))


def munge_statuses(run: dict, status: str) -> dict:
    """{trait: status} within a munge run; a result needs its LDSC munge log to show the written file."""
    traits = run["traits"]
    return job_statuses(
        run, status, {t: MUNGED_DIR / f"{t}.sumstats.gz" for t in traits}, "munge",
        ldsc_logs={t: MUNGED_DIR / f"{t}.log" for t in traits},
    )


def munge_monitor() -> None:
    """Per-trait status and live log viewer for the latest munging run."""
    run = latest_run()
    if run is None or run["target"] != "munge":
        st.caption("No munging run in progress or recorded as the latest run.")
        return

    status = run_status(run)
    st.markdown(f"**Latest munging run** `{run['id']}` — {status}")
    states = munge_statuses(run, status)
    st.dataframe(
        pd.DataFrame([{"Trait": t, "Status": states[t]} for t in run["traits"]]),
        hide_index=True,
    )
    trait = st.selectbox("Log viewer", run["traits"], key="munge_log_trait")
    live_log = MUNGE_LOG_DIR / f"{trait}.log"
    log_path = live_log if live_log.exists() else MUNGED_DIR / f"{trait}.log"
    log_text = read_log_tail(log_path)
    st.caption(f"`{log_path.relative_to(ROOT).as_posix()}`")
    st.code(
        "\n".join(log_text.splitlines()[-60:]) or "(no log yet: trait is queued)",
        language="log",
        height=320,
    )


# =====================================================================
# 5. Genetic Correlation (LDSC ldsc.py --rg)
# =====================================================================

def rg_signature() -> tuple:
    """Names and mtimes of results/ldsc_rg/{trait1}__{trait2}.log files; keys the results cache."""
    if not RG_DIR.is_dir():
        return ()
    return tuple((p.name, p.stat().st_mtime) for p in sorted(RG_DIR.glob(f"*{PAIR_SEP}*.log")))


@st.cache_data(show_spinner=False)
def load_rg_results(signature: tuple) -> pd.DataFrame:
    """rg, SE, Z, P (plus h2 and intercepts) parsed from every computed pair's LDSC log."""
    rows = [parse_rg_log(RG_DIR / name) for name, _ in signature]
    return pd.DataFrame(rows, columns=RG_RESULT_COLUMNS)


def rg_view(results: pd.DataFrame, pairs: list) -> pd.DataFrame:
    """Computed pairs of the current selection, with BH FDR across them (the on-screen family)."""
    finished = results[~results["Note"].str.startswith(("incomplete", "unparseable"))]
    wanted = pd.DataFrame(pairs, columns=["Trait 1", "Trait 2"])
    return add_fdr(wanted.merge(finished.drop(columns="FDR"), on=["Trait 1", "Trait 2"]))


def rg_heatmap(view: pd.DataFrame, traits: list, alpha: float) -> go.Figure:
    """Lower-triangular rg matrix (each pair once) on a diverging -1..+1 scale; '*' marks BH FDR < alpha.

    Layout and masking live in scripts/rg_matrix.py: rows = traits[1:], columns = traits[:-1] (the empty
    diagonal is trimmed); upper-triangle cells have z = NaN, no text and no hover text.
    Hover: the rg trace skips gaps (hoverongaps=False), so the masked half shows no tooltip at all;
    lower-triangle pairs without an rg (NA / not computed) get a transparent overlay that keeps their
    label and tooltip.
    """
    n = len(traits)
    mat = lower_triangle(view, traits, alpha)
    gaps = mat.gaps
    fig = go.Figure(go.Heatmap(
        z=mat.z, x=mat.cols, y=mat.rows, zmin=-1, zmax=1, colorscale=RG_COLORSCALE,
        text=np.where(gaps, "", mat.text), texttemplate="%{text}", customdata=mat.hover,
        hovertemplate="%{customdata}<extra></extra>", hoverongaps=False, xgap=2, ygap=2,
        colorbar=dict(title="rg", tickvals=[-1, -0.5, 0, 0.5, 1]),
    ))
    if gaps.any():
        fig.add_trace(go.Heatmap(
            z=np.where(gaps, 0.0, np.nan), x=mat.cols, y=mat.rows,
            colorscale=[[0, "rgba(0,0,0,0)"], [1, "rgba(0,0,0,0)"]], showscale=False,
            text=np.where(gaps, mat.text, ""), texttemplate="%{text}", textfont=dict(color=RG_NS_COLOR),
            customdata=mat.hover, hovertemplate="%{customdata}<extra></extra>", hoverongaps=False,
            xgap=2, ygap=2,
        ))
    fig.update_yaxes(autorange="reversed", showgrid=False, zeroline=False)
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_layout(height=min(220 + 48 * n, 900), margin=dict(t=20, l=10, r=10, b=10))
    return fig


def rg_forest(view: pd.DataFrame, target: str, alpha: float) -> go.Figure:
    """rg of each panel trait with the target, 95% CI (rg ± 1.96 SE), sorted by rg."""
    df = view.dropna(subset=["rg"]).copy()
    df["Trait"] = np.where(df["Trait 1"] == target, df["Trait 2"], df["Trait 1"])
    df["CI low"], df["CI high"] = df["rg"] - 1.96 * df["SE"], df["rg"] + 1.96 * df["SE"]
    df = df.sort_values("rg")
    significant = df["FDR"] < alpha

    fig = go.Figure()
    for is_sig, name, color in ((False, "Not significant", RG_NS_COLOR), (True, f"BH FDR < {alpha:g}", RG_SIG_COLOR)):
        part = df[significant == is_sig]
        if part.empty:
            continue
        fig.add_trace(go.Scatter(
            x=part["rg"], y=part["Trait"], mode="markers", name=name,
            marker=dict(color=color, size=10),
            error_x=dict(type="data", array=1.96 * part["SE"], color=color, thickness=2, width=4),
            customdata=part[["SE", "CI low", "CI high", "Z", "P-value", "FDR"]].to_numpy(),
            hovertemplate=(
                "%{y}<br>rg = %{x:.3f} (SE %{customdata[0]:.3f})"
                "<br>95% CI %{customdata[1]:.3f} to %{customdata[2]:.3f}"
                "<br>Z = %{customdata[3]:.2f} · P = %{customdata[4]:.2e} · FDR = %{customdata[5]:.2e}<extra></extra>"
            ),
        ))
    fig.add_vline(x=0, line_dash="dash", line_width=1, line_color=RG_NS_COLOR)
    fig.update_yaxes(categoryorder="array", categoryarray=df["Trait"].tolist(), title=None)
    fig.update_xaxes(title=f"Genetic correlation with {target} (rg, 95% CI)")
    fig.update_layout(
        height=min(180 + 36 * len(df), 900),
        margin=dict(t=40, l=10, r=10, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    return fig

def rg_h2_map() -> dict:
    """{trait: (observed-scale h2, SE)} from the Heritability view's LDSC logs (results/ldsc_h2/)."""
    h2 = load_h2_results(h2_signature())
    return {t: (v, se) for t, v, se in zip(h2["Trait"], h2["h2 (observed)"], h2["SE (observed)"]) if pd.notna(v)}


def rg_network_section(view: pd.DataFrame, traits: list, alpha: float) -> None:
    """Network Graph mode: controls (keys rg_net_*), the network figure, a summary line and the edge table."""
    c_sig, c_thr, c_rg, c_sign = st.columns([1.1, 0.9, 1.5, 1.1])
    significance = RG_NET_SIGNIFICANCE[c_sig.selectbox("Significance", list(RG_NET_SIGNIFICANCE), key="rg_net_significance", persist_state="page")]
    threshold = c_thr.number_input(
        "Threshold", min_value=0.0001, max_value=1.0, value=float(alpha), step=0.01, format="%.4g",
        key="rg_net_alpha", persist_state="page", disabled=significance == "all",
        help="Edges need FDR (or P) below this value. Default: the pipeline's fdr_alpha.",
    )
    min_abs_rg = c_rg.slider("Minimum |rg|", 0.0, 1.0, 0.20, 0.05, key="rg_net_min_abs", persist_state="page")
    sign = RG_NET_SIGNS[c_sign.selectbox("Edge sign", list(RG_NET_SIGNS), key="rg_net_sign", persist_state="page")]
    c_layout, c_color, c_hide, c_labels = st.columns([1.1, 0.9, 1.5, 1.1], vertical_alignment="bottom")
    layout = RG_NET_LAYOUTS[c_layout.radio("Layout", list(RG_NET_LAYOUTS), horizontal=True, key="rg_net_layout", persist_state="page")]
    color_label = c_color.selectbox("Node color", list(RG_NET_COLORS), key="rg_net_color", persist_state="page")
    hide_isolated = c_hide.checkbox("Hide isolated traits", value=True, key="rg_net_hide_isolated", persist_state="page")
    edge_labels = c_labels.checkbox("Show rg labels on edges", value=False, key="rg_net_edge_labels", persist_state="page")

    net = build_rg_network(view, traits, rg_h2_map(), significance, float(threshold), min_abs_rg, sign, hide_isolated)
    color_by = RG_NET_COLORS[color_label]
    notes = []
    if color_by == "h2" and net.n_with_h2 == 0:
        color_by = "cluster"
        notes.append("No h² results for these traits, so nodes are colored by cluster.")
    if not net.edges:
        st.info("No trait pair passes the current filters. Loosen the significance filter, lower the minimum "
                "|rg| or include both signs.")
    else:
        st.plotly_chart(build_rg_network_figure(net, layout, color_by, edge_labels), key="rg_network")

    counts = net.counts()
    strongest = net.strongest_edge()
    st.markdown(
        f"**{counts['traits']}** traits · **{counts['edges']}** edges "
        f"(**{counts['positive']}** positive, **{counts['negative']}** negative)"
        + (f" · strongest: **{strongest.a} ↔ {strongest.b}** (rg {strongest.rg:.2f})" if strongest else "")
    )
    if net.hidden:
        notes.append(f"{len(net.hidden)} isolated trait(s) hidden: {', '.join(net.hidden)}.")
    if net.nodes and net.n_with_h2 == 0:
        notes.append("Node size is uniform: no h² results in `results/ldsc_h2/` for these traits "
                     "(run them in the **Heritability (h²)** view of Step 5).")
    elif net.nodes and net.n_with_h2 < len(net.nodes):
        notes.append(f"Node size = observed-scale h² (Heritability (h²) view); {len(net.nodes) - net.n_with_h2} trait(s) "
                     "without a positive h² are drawn small (hover: \"h² not run\").")
    elif net.nodes:
        notes.append("Node size = observed-scale h² from the Heritability (h²) view.")
    st.caption(
        "Red = positive rg, blue = negative rg (as in the matrix); edge width grows with |rg|. Hover an edge's "
        "midpoint for its statistics. Force-directed layout pulls strongly correlated traits together; clusters "
        "group traits linked by strong shown edges (either sign). " + " ".join(notes)
    )

    edges = pd.DataFrame(
        [(e.a, e.b, e.rg, e.se, e.p, e.fdr) for e in net.edges],
        columns=["Trait 1", "Trait 2", "rg", "SE", "P-value", "FDR"],
    )
    edges = edges.reindex(edges["rg"].abs().sort_values(ascending=False).index)
    with st.expander(f"Filtered edge table ({len(edges)})"):
        st.dataframe(edges, hide_index=True, width="stretch", column_config={
            "rg": st.column_config.NumberColumn(format="%.3f"),
            "SE": st.column_config.NumberColumn(format="%.3f"),
            "P-value": st.column_config.NumberColumn(format="%.2e"),
            "FDR": st.column_config.NumberColumn("FDR (BH)", format="%.2e"),
        })
        st.download_button(
            "⬇️ Export edges (TSV)", edges.to_csv(sep="\t", index=False, na_rep="NA").encode("utf-8"),
            file_name="genetic_correlation_network_edges.tsv", mime="text/tab-separated-values",
            key="rg_net_download",
        )


def rg_run_pairs(run: dict) -> list:
    """Trait pairs of an rg run, from the `rg=` Snakemake config it was launched with."""
    for item in run.get("extra_config", []):
        if item.startswith("rg="):
            rg_cfg = json.loads(item[len("rg="):])
            return rg_pairs(rg_cfg.get("traits") or [], rg_cfg.get("target") or None)
    return []


def rg_statuses(stems: list, run: dict, status: str) -> dict:
    """{pair stem: status} within an rg run (output: the pair's LDSC log)."""
    return job_statuses(run, status, {stem: RG_DIR / f"{stem}.log" for stem in stems}, "rg")


def rg_monitor() -> None:
    """Status spinner, per-pair progress and live LDSC log of the latest rg run."""
    run = latest_run()
    if run is None or run["target"] != "rg":
        st.caption("No genetic correlation run in progress or recorded as the latest run.")
        return

    status = run_status(run)
    stems = [pair_stem(*pair) for pair in rg_run_pairs(run)]
    pair_states = rg_statuses(stems, run, status)
    states = [pair_states[stem] for stem in stems]
    n_done = sum(state.startswith("✅") for state in states)
    box_state = "running" if status in ("running", "pending") else "complete" if status == "succeeded" else "error"
    with st.status(
        f"LDSC rg run `{run['id']}` — {status} · {n_done} of {len(stems)} pairs done",
        state=box_state,
        expanded=box_state != "complete",
    ):
        st.dataframe(
            pd.DataFrame({"Pair": [s.replace(PAIR_SEP, " × ") for s in stems], "Status": states}),
            hide_index=True,
        )
        if stems:
            stem = st.selectbox(
                "Log viewer", stems, format_func=lambda s: s.replace(PAIR_SEP, " × "), key="rg_log_pair", persist_state="page"
            )
            live_log = RG_STDOUT_DIR / f"{stem}.log"
            log_path = live_log if live_log.exists() else RG_DIR / f"{stem}.log"
            st.caption(f"`{log_path.relative_to(ROOT).as_posix()}`")
            st.code(
                "\n".join(read_log_tail(log_path).splitlines()[-60:]) or "(no log yet: pair is queued)",
                language="log",
                height=320,
            )


# =====================================================================
# 6. SNP Heritability (LDSC ldsc.py --h2)
# =====================================================================

def h2_signature() -> tuple:
    """Names and mtimes of results/ldsc_h2/{trait}.log files; keys the results cache."""
    if not H2_DIR.is_dir():
        return ()
    return tuple((p.name, p.stat().st_mtime) for p in sorted(H2_DIR.glob("*.log")))


@st.cache_data(show_spinner=False)
def load_h2_results(signature: tuple) -> pd.DataFrame:
    """Observed/liability h2, Z, P, intercept, ratio parsed from every trait's LDSC log."""
    rows = [parse_h2_log(H2_DIR / name) for name, _ in signature]
    return pd.DataFrame(rows, columns=H2_RESULT_COLUMNS)


@st.cache_data(show_spinner=False)
def load_h2_settings(signature: tuple) -> dict:
    """{trait: settings} each existing log was computed with (prevalences, fixed intercept)."""
    return {
        Path(name).stem: logged_h2_settings((H2_DIR / name).read_text(encoding="utf-8", errors="replace"))
        for name, _ in signature
    }


def same_h2_settings(logged: dict, requested: dict) -> bool:
    for key in ("pop_prev", "samp_prev", "intercept_h2"):
        a, b = logged.get(key), requested.get(key)
        if (a is None) != (b is None) or (a is not None and not np.isclose(a, b)):
            return False
    return True


def format_p(p: float) -> str:
    if pd.isna(p):
        return "NA"
    return "< 1e-300" if p == 0 else f"{p:.2e}"


def h2_run_traits(run: dict) -> list:
    """Traits of an h2 run, from the `h2=` Snakemake config it was launched with."""
    for item in run.get("extra_config", []):
        if item.startswith("h2="):
            return json.loads(item[len("h2="):]).get("traits") or []
    return []


def h2_statuses(traits: list, run: dict, status: str) -> dict:
    """{trait: status} within an h2 run (output: the trait's LDSC log, observed or liability scale)."""
    return job_statuses(run, status, {trait: H2_DIR / f"{trait}.log" for trait in traits}, "h2")


def h2_monitor() -> None:
    """Status, per-trait progress and live LDSC log of the latest h2 run."""
    run = latest_run()
    if run is None or run["target"] != "h2":
        st.caption("No heritability run in progress or recorded as the latest run.")
        return

    status = run_status(run)
    traits = h2_run_traits(run)
    trait_states = h2_statuses(traits, run, status)
    states = [trait_states[trait] for trait in traits]
    n_done = sum(state.startswith("✅") for state in states)
    box_state = "running" if status in ("running", "pending") else "complete" if status == "succeeded" else "error"
    with st.status(
        f"LDSC h2 run `{run['id']}` — {status} · {n_done} of {len(traits)} traits done",
        state=box_state,
        expanded=box_state != "complete",
    ):
        st.dataframe(pd.DataFrame({"Trait": traits, "Status": states}), hide_index=True)
        if traits:
            trait = st.selectbox("Log viewer", traits, key="h2_log_trait", persist_state="page")
            live_log = H2_STDOUT_DIR / f"{trait}.log"
            log_path = live_log if live_log.exists() else H2_DIR / f"{trait}.log"
            st.caption(f"`{log_path.relative_to(ROOT).as_posix()}`")
            st.code(
                "\n".join(read_log_tail(log_path).splitlines()[-60:]) or "(no log yet: trait is queued)",
                language="log",
                height=320,
            )


def h2_plot_frame(view: pd.DataFrame, scale: str, alpha: float) -> tuple:
    """Plottable traits on `scale` with 95% CI and BH FDR across them, plus (trait, reason) exclusions."""
    h2_col, se_col = ("h2 (liability)", "SE (liability)") if scale == "Liability" else ("h2 (observed)", "SE (observed)")
    df = view.assign(h2=view[h2_col], SE=view[se_col])
    excluded = []
    for row in df.to_dict("records"):
        if row["Scale"] == "":
            excluded.append((row["Trait"], row["Note"] or "LDSC did not converge"))
        elif pd.isna(row["h2"]):
            excluded.append((row["Trait"], "no liability-scale estimate (run with both prevalences)"))
        elif not row["SE"] > 0:
            excluded.append((row["Trait"], f"invalid SE ({row['SE']})"))
    ok = df[~df["Trait"].isin([t for t, _ in excluded])].copy()
    ok["CI low"], ok["CI high"] = ok["h2"] - 1.96 * ok["SE"], ok["h2"] + 1.96 * ok["SE"]
    ok["FDR"] = bh_fdr(ok["P-value"].to_numpy(dtype=float)) if not ok.empty else []
    ok["Significant"] = ok["FDR"] < alpha
    ok["Out of bounds"] = (ok["h2"] < 0) | (ok["h2"] > 1)
    return ok, excluded


def h2_forest(df: pd.DataFrame, scale: str, alpha: float, sort_by: str, ci: bool, highlight: str = None) -> go.Figure:
    """h2 per trait with error bars (95% CI or ±1 SE), reference line at h2 = 0.

    Panel view colors by BH FDR < alpha; with `highlight`, one trait is emphasized and the rest
    grayed (context view). Out-of-bounds estimates (h2 < 0 or > 1) use an open diamond marker.
    """
    # Plotly draws the first category at the bottom, so each order is listed bottom -> top:
    # largest h2 / Z on top, and Z..A so that A is on top
    column, ascending = {
        "h² (descending)": ("h2", True),
        "Trait name": ("Trait", False),
        "Significance (Z)": ("Z", True),
    }[sort_by]
    df = df.sort_values(column, ascending=ascending, key=(lambda s: s.str.lower()) if column == "Trait" else None)
    categories = df["Trait"].tolist()
    width = 1.96 if ci else 1.0
    hover_data = df.assign(
        intercept_txt=[
            f"{i:.4f} (fixed)" if pd.isna(se) else f"{i:.4f} (SE {se:.4f})"
            for i, se in zip(df["Intercept"], df["Intercept SE"])
        ],
        ratio_txt=[
            f"{r:.4f} (SE {se:.4f})" if pd.notna(r) else (note.split("; ")[-1] if "Ratio" in note else "NA")
            for r, se, note in zip(df["Ratio"], df["Ratio SE"], df["Note"])
        ],
        flag_txt=np.where(df["Out of bounds"], "<br>⚠ outside 0–1", ""),
    )

    if highlight:
        groups = [
            (hover_data["Trait"] != highlight, "Other traits", RG_NS_COLOR, 9),
            (hover_data["Trait"] == highlight, highlight, RG_SIG_COLOR, 13),
        ]
    else:
        groups = [
            (~hover_data["Significant"], "Not significant", RG_NS_COLOR, 10),
            (hover_data["Significant"], f"BH FDR < {alpha:g}", RG_SIG_COLOR, 10),
        ]

    fig = go.Figure()
    for mask, name, color, size in groups:
        part = hover_data[mask]
        if part.empty:
            continue
        fig.add_trace(go.Scatter(
            x=part["h2"], y=part["Trait"], mode="markers", name=name,
            marker=dict(
                color=color, size=size, line=dict(width=2, color=color),
                symbol=np.where(part["Out of bounds"], "diamond-open", "circle").tolist(),
            ),
            error_x=dict(type="data", array=width * part["SE"], color=color, thickness=2, width=4),
            customdata=part[
                ["SE", "CI low", "CI high", "Z", "P-value", "FDR", "intercept_txt", "ratio_txt", "flag_txt"]
            ].to_numpy(),
            hovertemplate=(
                "<b>%{y}</b><br>h² = %{x:.4f} ± %{customdata[0]:.4f} (SE)"
                "<br>95% CI %{customdata[1]:.4f} to %{customdata[2]:.4f}"
                "<br>Z = %{customdata[3]:.2f} · P = %{customdata[4]:.2e} · FDR = %{customdata[5]:.2e}"
                "<br>Intercept %{customdata[6]} · Ratio %{customdata[7]}%{customdata[8]}<extra></extra>"
            ),
        ))
    if hover_data["Out of bounds"].any():
        fig.add_trace(go.Scatter(
            x=[None], y=[None], mode="markers", name="Outside 0–1",
            marker=dict(symbol="diamond-open", size=10, color=RG_NS_COLOR, line=dict(width=2, color=RG_NS_COLOR)),
        ))
    fig.add_vline(x=0, line_dash="dash", line_width=1, line_color=RG_NS_COLOR)
    fig.update_yaxes(categoryorder="array", categoryarray=categories, title=None)
    fig.update_xaxes(title=f"SNP heritability, {scale.lower()} scale (h², {'95% CI' if ci else '± 1 SE'})")
    fig.update_layout(
        height=min(180 + 30 * len(df), 1400),
        margin=dict(t=40, l=10, r=10, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    return fig


def h2_ldsc_checks(rec: pd.Series, scale: str) -> pd.DataFrame:
    """Data-quality checks for one trait, benchmarks quoted from the LDSC wiki (FAQ; Heritability and rg)."""
    rows = []

    def add(check, value, benchmark, ok, problem=""):
        # ok may be a numpy.bool_ (from pandas comparisons): test truthiness, not identity with True
        if ok is None:
            status = "ℹ️ Info"
        elif bool(ok):
            status = "✅ Pass"
        else:
            status = f"⚠️ Check{': ' + problem if problem else ''}"
        rows.append({"Check": check, "Value": value, "LDSC benchmark": benchmark, "Status": status})

    mean_chi2 = rec["Mean chi2"]
    add("Mean χ²", f"{mean_chi2:.4f}", "≥ 1.02 (below: data probably not suitable for LDSC)",
        mean_chi2 >= 1.02 if pd.notna(mean_chi2) else False, "too little polygenic signal")

    intercept, intercept_se = rec["Intercept"], rec["Intercept SE"]
    if pd.isna(intercept_se):
        add("Intercept", f"{intercept:.4f} (fixed)", "≈ 1; lower if the GWAS was GC-corrected", None)
    else:
        low, high = intercept - 1.96 * intercept_se, intercept + 1.96 * intercept_se
        problem = "above 1: part of the χ² inflation is not polygenic" if low > 1 else (
            "below 1: consistent with GC correction (h² biased downwards)" if high < 1 else "")
        add("Intercept", f"{intercept:.4f} (SE {intercept_se:.4f})", "≈ 1; lower if the GWAS was GC-corrected",
            low <= 1 <= high, problem)

    if pd.notna(rec["Ratio"]):
        add("Ratio", f"{rec['Ratio']:.4f} (SE {rec['Ratio SE']:.4f})", "≈ 0; 10–20% not uncommon",
            rec["Ratio"] <= 0.2, "> 20% of the inflation attributed to non-polygenic causes")
    elif "Ratio < 0" in rec["Note"]:
        add("Ratio", "< 0", "≈ 0; 10–20% not uncommon", False, "usually indicates GC correction (h² biased downwards)")
    else:
        add("Ratio", "NA", "≈ 0; 10–20% not uncommon", None)

    snps = rec["SNPs"]
    add("Regression SNPs", f"{int(snps):,}" if pd.notna(snps) else "NA", "≥ 200,000 (fewer usually means a merge problem)",
        snps >= 200_000 if pd.notna(snps) else False)

    h2_value = rec["h2"]
    if h2_value < 0:
        problem = "negative: usually true h² near 0 plus sampling error"
    elif h2_value > 1:
        problem = ("above 1 on the liability scale: check N and the .M_5_50 files" if scale == "Liability"
                   else "above 1: possible for an ascertained rare disease on the observed scale; check N")
    else:
        problem = ""
    add(f"h² bounds ({scale.lower()})", f"{h2_value:.4f}", "0 ≤ h² ≤ 1", 0 <= h2_value <= 1, problem)
    return pd.DataFrame(rows)


# =====================================================================
# 7. Roadmap Navigation, Styling & Raw GWAS Preview
# =====================================================================

def inject_styles() -> None:
    """Pill tabs, roadmap cards, run strip and navigation buttons. Selectors are the stable hooks of
    Streamlit 1.66: the `st-key-<key>` class of keyed elements, `data-testid="stTab"` and react-aria's
    `data-selected` / `data-hovered`. Every rule is scoped to those keys, so nothing inside the tabs
    (radios, inputs, plots) is restyled and the theme's primaryColor is left as it is. Neutral tints
    mix `currentColor` (the theme's text color) and text keeps the theme color, so light and dark
    themes both stay legible."""
    accent = NAV_ACCENT
    tabs = f".st-key-{MAIN_TAB_KEY}"
    card = '[class*="st-key-roadmap_step_"]'
    st.html(
        f"""<style>
        /* No Deploy button, on any machine (.streamlit/config.toml is git-ignored, so it can't do this
           on the HPC); the ⋮ menu with Settings > theme stays */
        [data-testid="stAppDeployButton"] {{ display: none; }}
        {tabs} [role="tablist"] {{ gap: 0.5rem; padding: 0.3rem 0.15rem 0.6rem; flex-wrap: wrap; }}
        {tabs} [role="tablist"]::after {{ display: none; }}
        {tabs} [data-testid="stTab"] {{
            height: auto; min-height: 3rem; padding: 0.5rem 1rem; color: inherit;
            border: 1px solid color-mix(in srgb, currentColor 20%, transparent);
            border-radius: 0.8rem;
            background: color-mix(in srgb, currentColor 4%, transparent);
            transition: background-color 150ms, border-color 150ms, box-shadow 150ms;
        }}
        {tabs} [data-testid="stTab"] p {{ font-size: 1.05rem; font-weight: 600; line-height: 1.3; margin: 0; }}
        {tabs} [data-testid="stTab"][data-hovered] {{
            color: inherit; border-color: {accent}; background: color-mix(in srgb, {accent} 8%, transparent);
        }}
        {tabs} [data-testid="stTab"][data-selected] {{
            color: inherit; border-color: {accent}; box-shadow: inset 0 0 0 1px {accent};
            background: color-mix(in srgb, {accent} 16%, transparent);
        }}
        {tabs} [data-testid="stTab"][data-selected] p {{ font-weight: 700; }}
        {tabs} [data-testid="stTab"] .react-aria-SelectionIndicator {{ display: none; }}

        /* Equal-height cards: the row stretches its columns; each column's block fills it, the card's
           wrapper grows into that height and the card fills its wrapper (children never shrink) */
        .st-key-roadmap_row [data-testid="stColumn"] > [data-testid="stVerticalBlock"] {{
            height: 100%; justify-content: center;
        }}
        .st-key-roadmap_row [data-testid="stColumn"] > [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"] {{
            flex: 1 1 auto;
        }}
        {card} {{
            position: relative; flex: 1 1 auto; justify-content: center; border-radius: 0.9rem; gap: 0.3rem;
            padding: 0.65rem 0.9rem; transition: border-color 150ms, background-color 150ms;
        }}
        {card} > * {{ flex-shrink: 0; }}
        {card}:hover {{ border-color: {accent} !important; background: color-mix(in srgb, {accent} 5%, transparent); }}
        {card}:has(button:focus-visible) {{ box-shadow: 0 0 0 2px {accent}; }}
        {card}[class*="_current"] {{
            border-color: {accent} !important; box-shadow: inset 0 0 0 1px {accent};
            background: color-mix(in srgb, {accent} 10%, transparent);
        }}
        /* Whole-card click target: the card's native st.button, stretched over the card and transparent */
        [class*="st-key-roadmap_go_"] {{ position: absolute; inset: 0; z-index: 2; margin: 0; }}
        [class*="st-key-roadmap_go_"] > div, [class*="st-key-roadmap_go_"] button {{
            width: 100%; height: 100%; min-height: 0; opacity: 0; cursor: pointer;
        }}
        .roadmap-arrow {{ text-align: center; font-size: 1.5rem; opacity: 0.45; }}

        .st-key-run_strip {{ padding: 0.45rem 0.9rem; gap: 0.2rem; border-radius: 0.8rem; }}
        [class*="st-key-cancel_run_"] button {{ background: {DANGER}; border-color: {DANGER}; color: #ffffff; }}
        [class*="st-key-cancel_run_"] button:hover {{ filter: brightness(0.92); color: #ffffff; border-color: {DANGER}; }}
        [class*="st-key-next_step_"][class*="_stage"] button {{ background: {accent}; border-color: {accent}; color: #ffffff; }}
        [class*="st-key-next_step_"][class*="_stage"] button:hover {{ filter: brightness(0.92); color: #ffffff; }}

        /* g:Profiler "Database guide" popover body: compact text so table + notes fit without inner scrolling */
        .st-key-cand_exp_gprof_guide_body [data-testid="stMarkdownContainer"] {{ font-size: 0.8rem; line-height: 1.3; }}
        .st-key-cand_exp_gprof_guide_body th, .st-key-cand_exp_gprof_guide_body td {{ padding: 0.2rem 0.5rem; }}
        .st-key-cand_exp_gprof_guide_body li {{ margin: 0 0 0.15rem 0; }}
        </style>"""
    )


def go_to_tab(label: str, view: str = None) -> None:
    """on_click callback: select a main tab and optionally its view pill (runs before the rerun, so
    st.tabs and the pill selector pick them up)."""
    st.session_state[MAIN_TAB_KEY] = label
    if view is not None and label in VIEW_KEYS:
        st.session_state[VIEW_KEYS[label]] = view


def restore_tab_state() -> None:
    """Before st.tabs: map a tab label persisted by an older version (emoji labels or the 8-tab scheme) to
    the current tab, and preselect the matching view pill (e.g. '4 · Genetic Correlations (rg)')."""
    label = st.session_state.get(MAIN_TAB_KEY, TAB_PIPELINE)
    if label not in MAIN_TABS:
        tab, view = nav.resolve_tab(label)
        go_to_tab(tab, view)


def step_header(tab: str, purpose: str = None) -> None:
    st.markdown(f"##### {nav.step_header_text(tab)}")
    if purpose:
        st.caption(purpose)


def view_selector(tab: str) -> str:
    """Single-select pill row of a multi-view tab; returns the active view, never None.
    `required=True` blocks deselection in the browser; nav.valid_view also repairs a None or stale value
    in session state (falls back to the last valid view, then the default) before the widget is drawn."""
    key, views = VIEW_KEYS[tab], TAB_VIEWS[tab]
    last_key = f"_{key}_last"
    view = nav.valid_view(st.session_state.get(key), st.session_state.get(last_key), views)
    st.session_state[key] = view
    st.session_state[last_key] = view
    st.segmented_control(f"{nav.tab_name(tab)} view", views, key=key, required=True,
                         label_visibility="collapsed")
    return view


def next_step_footer(tab: str, text: str, view: str = None) -> None:
    """Bottom prompt: continue to the next view of the same tab and/or jump to the next roadmap step."""
    within, next_stage = nav.next_targets(tab, view)
    key = f"next_step_{nav.tab_step(tab)}" + (f"_{TAB_VIEWS[tab].index(view)}" if view else "")

    st.divider()
    col_text, col_within, col_stage = st.columns([3, 2, 2], vertical_alignment="center")
    col_text.markdown(f"**Next step:** {text}")
    if within:
        col_within.button(
            f"Continue: {within} →", key=f"{key}_within", width="stretch",
            on_click=go_to_tab, args=(tab, within),
        )
    if next_stage:
        col_stage.button(
            f"Step {next_stage[0]} · {next_stage[1]} →", key=f"{key}_stage", type="primary", width="stretch",
            on_click=go_to_tab, args=(next_stage[2],),
        )
    elif not within:
        col_stage.button(
            "↺ Back to Step 1 · Pipeline", key=f"{key}_restart", width="stretch",
            on_click=go_to_tab, args=(TAB_PIPELINE,),
        )


def stage_status(done: int, total: int) -> str:
    if total == 0 or done == 0:
        return "not_started"
    return "ready" if done >= total else "partial"


def roadmap_statuses(traits: list) -> dict:
    """{step: (status, detail)} for the selected traits.

    Cheap by design: per-trait output existence (results/dna, results/rna, results/munged) and the
    cached LDSC result tables (h2/rg logs are small; keyed on their mtimes). Raw GWAS files are only
    checked for existence, never opened.
    """
    def has(path: Path) -> bool:
        try:
            return path.stat().st_size > 0
        except OSError:
            return False

    n = len(traits)
    found = sum(has(ROOT / gwas_files[t]) for t in traits)
    statuses = {1: (
        stage_status(found, n),
        "No traits selected" if not n
        else f"{n} trait{'s' if n != 1 else ''} selected" + (f" · {n - found} file(s) missing" if found < n else ""),
    )}

    dna = sum(has(ROOT / "results" / "dna" / f"{t}_concordance.tsv") for t in traits)
    rna = sum(has(ROOT / "results" / "rna" / f"{t}_overlap_bh.tsv") for t in traits)
    # Multi-Omics Overlap has no output file: it is the in-memory join of the two pleiotropy tables,
    # cached on their mtimes and computed by the Multi-Omics tab on every run anyway (cache hit here)
    multi = (
        f"{len(load_multiomics(DNA_TABLE.stat().st_mtime, RNA_TABLE.stat().st_mtime)):,} shared SNPs"
        if DNA_TABLE.exists() and RNA_TABLE.exists() else "not available"
    )
    statuses[2] = (stage_status(dna + rna, 2 * n), f"DNA {dna}/{n} · RNA {rna}/{n} · Multi-omics: {multi}")

    # Candidate Explorer: no output file; its current selection (handoff, rewritten by the tab on every run)
    selection = st.session_state.get(CANDIDATE_SELECTION_KEY) or {}
    if not (DNA_TABLE.exists() or RNA_TABLE.exists()):
        statuses[3] = ("not_started", "No methylation results yet")
    else:
        n_snps, n_genes = len(selection.get("snps", [])), len(selection.get("genes", []))
        statuses[3] = ("ready" if n_snps else "partial", f"{n_snps:,} SNPs · {n_genes:,} genes selected")

    munged = sum(has(MUNGED_DIR / f"{t}.sumstats.gz") for t in traits)
    statuses[4] = (stage_status(munged, n), f"{munged}/{n} traits munged")

    h2_sig, rg_sig = h2_signature(), rg_signature()
    h2_done = 0
    if h2_sig and n:
        h2_results = load_h2_results(h2_sig)
        h2_ok = h2_results[~h2_results["Note"].astype(str).str.startswith(("LDSC error", "incomplete"))]
        h2_done = int(h2_ok["Trait"].isin(traits).sum())
    pairs = rg_pairs(traits, None) if n >= 2 else []
    rg_done = len(rg_view(load_rg_results(rg_sig), pairs)) if pairs and rg_sig else 0
    statuses[5] = (
        stage_status(h2_done + rg_done, n + len(pairs)),
        f"h² {h2_done}/{n} traits · r<sub>g</sub> {rg_done}/{len(pairs)} pairs",
    )
    return statuses


def render_roadmap(statuses: dict) -> None:
    """Horizontal 1 → 2 → 3 → 4 → 5 stepper. Each compact card (title + status on one row, metric line
    below) is a click target: its native st.button is stretched over it by CSS (inject_styles), so it
    stays keyboard-focusable and needs no JavaScript. Navigation is never blocked."""
    active = st.session_state.get(MAIN_TAB_KEY, TAB_PIPELINE)
    with st.container(key="roadmap_row"):
        cols = st.columns([1, 0.06] * (len(ROADMAP) - 1) + [1], gap="small")
    for i, (step, title, first_tab) in enumerate(ROADMAP):
        if i:
            cols[2 * i - 1].markdown("<div class='roadmap-arrow'>→</div>", unsafe_allow_html=True)
        status, detail = statuses[step]
        label, icon, color = STAGE_BADGES[status]
        current = active == first_tab
        with cols[2 * i].container(border=True, key=f"roadmap_step_{step}" + ("_current" if current else "")):
            with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="distribute",
                              gap="small"):
                st.markdown(f"**Step {step}** · {title}", width="content")
                st.badge(label, icon=icon, color=color)
            st.caption(detail, unsafe_allow_html=True)
            st.button(f"Open Step {step} · {title}", key=f"roadmap_go_{step}", on_click=go_to_tab, args=(first_tab,))


@st.cache_data(show_spinner=False, max_entries=64)
def cached_gwas_preview(path: str, mtime: float, size: int):
    """Header + first rows of a raw GWAS file; (path, mtime, size) key the cache."""
    return preview_gwas(path, PREVIEW_ROWS)


def format_size(n_bytes: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n_bytes < 1024 or unit == "GB":
            return f"{n_bytes:,.0f} {unit}" if unit == "B" else f"{n_bytes:,.1f} {unit}"
        n_bytes /= 1024


def gwas_preview_panel(traits: list) -> None:
    """Dropdown of the selected traits, a metadata bar and the first data rows of the chosen GWAS file."""
    if not traits:
        st.info("Select at least one trait above to preview its raw GWAS file.")
        return
    key = "pipeline_preview_trait"
    if st.session_state.get(key) not in (None, *traits):
        st.session_state.pop(key)               # deselected above since it was chosen
    trait = st.selectbox("GWAS file to preview", traits, key=key, width=480)
    path = ROOT / gwas_files[trait]
    try:                                        # shown relative to the repository, never as an absolute path
        shown = path.relative_to(ROOT).as_posix()   # no resolve(): data/raw_data may be a junction
    except ValueError:
        shown = path.name
    try:
        stat = path.stat()
    except OSError:
        st.warning(f"GWAS file not found for **{trait}**: `{shown}`.")
        return
    preview = cached_gwas_preview(str(path), stat.st_mtime, stat.st_size)
    if not preview.ok:
        st.warning(f"Could not preview `{path.name}`: {preview.error}")
        return

    with st.container(horizontal=True, gap="small"):
        st.badge(preview.file_name, icon=":material/description:", color="blue")
        st.badge(preview.compression, icon=":material/folder_zip:", color="violet")
        st.badge(format_size(preview.size_bytes), icon=":material/hard_drive:", color="gray")
        st.badge(f"{len(preview.columns)} columns · {preview.delimiter}-delimited", icon=":material/view_column:",
                 color="gray")
    if preview.rows:
        st.dataframe(preview.frame(), hide_index=True, width="stretch")
    else:
        st.info("The file has a header but no data rows.")
    notes = [f"First {len(preview.rows)} data row{'s' if len(preview.rows) != 1 else ''}"
             + (" (the whole file)" if preview.reached_eof else f" (only these {preview.lines_read} lines were read)")]
    if preview.metadata_lines:
        notes.append(f"{preview.metadata_lines} leading `##` metadata line(s) skipped")
    if preview.ragged_rows:
        notes.append(f"{preview.ragged_rows} row(s) with a different field count than the header (padded/cut)")
    st.caption(" · ".join(notes) + f" · `{shown}`")


# =====================================================================
# 8. Main Area: Roadmap, Run Monitor & Tabs
# =====================================================================

config = load_config()
gwas_files = available_traits(config)
current_run = latest_run()
run_active = current_run is not None and run_status(current_run) in ("running", "pending")
trait_names = sorted(gwas_files)
has_sbatch = shutil.which("sbatch") is not None

# RNA gene annotation source: its selector lives in the RNA tab, but a run launched from the
# Pipeline tab needs a value even if that tab was never opened, so set the default once here
if "rna_gene_source" not in st.session_state:
    source_values = list(RNA_GENE_SOURCES.values())
    configured_source = str(config.get("rna_gene_source") or "ucsc").strip().lower()
    st.session_state["rna_gene_source"] = list(RNA_GENE_SOURCES)[
        source_values.index(configured_source) if configured_source in source_values else 0
    ]

inject_styles()
st.title("🧬 Methylation × GWAS Pleiotropy Explorer")
st.caption(
    "DNA ASM tag SNPs & LD proxies → CpG gene (TSS ≤ 5 kb) vs. GTEx v10 brain eQTL concordance · "
    "RNA m6A SNPs → overlapping genes (hg19/GRCh37: UCSC GENCODE V19 or Ensembl) · BH FDR 5% per trait"
)
# Filled at the end of the script, once the Pipeline tab has defined the trait selection
roadmap_slot = st.container()

# Shared by the SNP effect inspectors of the DNA and RNA tabs: every SNP of both tables is
# extracted in one pass per trait GWAS, so switching SNPs (or tabs) needs no further reads
dna_table, rna_table = table_or_none(DNA_TABLE), table_or_none(RNA_TABLE)
effect_tables = [df for df in (dna_table, rna_table) if df is not None]
dna_snps = set(dna_table["SNP"]) if dna_table is not None else set()
rna_snps = set(rna_table["SNP"]) if rna_table is not None else set()
effect_universe = tuple(sorted(dna_snps | rna_snps))
effect_traits = sorted({t for df in effect_tables for traits in df["TRAIT_LIST"] for t in traits})

# Stateful tabs (on_change="rerun") so the roadmap and "Next step" buttons can select a tab through
# st.session_state[MAIN_TAB_KEY]. Main tab content is NOT gated on `.open`: every main tab renders on
# each run, so cross-tab values (engine, cores, trait selection) and job-status fragments persist. Inside
# Steps 2 and 5 only the view chosen in the pill selector renders (if / elif below); widgets of those
# views use persist_state="page", so their values survive while another view is shown.
restore_tab_state()
main_tabs = st.tabs(MAIN_TABS, key=MAIN_TAB_KEY, on_change="rerun")
tab_pipeline, tab_methylation, tab_candidate, tab_munge, tab_ldsc = main_tabs

# Run status strip: st.tabs draws its pill bar and panels as one element, so the strip goes at the
# top of the active tab's panel (`.open`), i.e. below the pills and above the content. One instance
# per run, so the fragment, its 3 s auto-refresh and the Cancel button key stay unique.
with next((tab for tab in main_tabs if tab.open), tab_pipeline):
    st.fragment(run_monitor, run_every=3 if run_active else None)()

with tab_pipeline:
    step_header(TAB_PIPELINE, "Select GWAS traits, preview their raw files, choose what to run and where, then launch.")
    col_traits, col_exec = st.columns([3, 2], gap="large")
    with col_traits.container(border=True):
        st.markdown("#### 🧬 Trait selection")
        configured = config.get("traits") or []
        default_traits = [t for t in configured if t in gwas_files] or trait_names
        selected_traits = st.multiselect(
            "GWAS traits",
            trait_names,
            default=default_traits,
            help=f"Summary statistics found in `{config.get('raw_data_dir', 'data/raw_data')}/`.",
        )
        st.caption(f"{len(selected_traits)} of {len(trait_names)} available traits selected.")

    with col_exec.container(border=True):
        st.markdown("#### ⚙️ Execution controls")
        mode_label = st.radio("Target mode", list(TARGET_MODES))
        run_extra_config = []
        if TARGET_MODES[mode_label] in ("all", "rna"):
            rna_source_label = st.session_state["rna_gene_source"]
            run_extra_config.append(f"rna_gene_source={RNA_GENE_SOURCES[rna_source_label]}")
            col_src, col_link = st.columns([4, 1], vertical_alignment="center")
            col_src.caption(f"RNA gene annotation source: **{rna_source_label}** "
                            f"(configure in Step 2 · DNA / RNA Methylation → {VIEW_RNA})")
            col_link.button("Change →", key="pipeline_rna_source_link", type="tertiary",
                            on_click=go_to_tab, args=(TAB_METHYLATION, VIEW_RNA))

        engine_label = st.radio(
            "Execution engine",
            list(ENGINES),
            index=1 if has_sbatch else 0,
            help="Auto-detected: HPC is preselected when `sbatch` is available on this machine.",
        )
        engine = ENGINES[engine_label]
        cores = 1
        if engine == "local":
            cpu_count = os.cpu_count() or 1
            cores = st.number_input("Local cores", 1, cpu_count, min(2, cpu_count))
        elif not has_sbatch:
            st.warning("`sbatch` was not found on this machine; HPC runs are unavailable here.")
        else:
            st.caption("Submits a controller job to `irbio01`, which submits each step via `profiles/slurm`.")

        launch_blocked = run_active or not selected_traits or (engine == "slurm" and not has_sbatch)
        if st.button("🚀 Run pipeline", type="primary", disabled=launch_blocked, width="stretch"):
            try:
                start_run(TARGET_MODES[mode_label], selected_traits, engine, int(cores), extra_config=run_extra_config)
                st.rerun()
            except (OSError, subprocess.CalledProcessError) as exc:
                detail = getattr(exc, "stderr", "") or str(exc)
                st.error(f"Could not start the pipeline: {detail}")
        if run_active:
            st.caption("A run is in progress; results below show the last completed outputs.")
        st.caption(
            "Multiple testing: Benjamini-Hochberg FDR ≤ 5%, applied per trait across the reference SNPs found in its GWAS."
        )

    with col_traits.container(border=True):
        st.markdown("#### 🔎 Selected GWAS preview")
        gwas_preview_panel(selected_traits)

    next_step_footer(TAB_PIPELINE, "explore the DNA and RNA methylation overlap of the selected traits.")

# ---- Step 2 views (rendered lazily: only the pill-selected one runs) ----
def dna_methylation_view() -> None:
    st.caption('DNA ASM tag SNPs and LD proxies → CpG genes (TSS ≤ 5 kb) vs. GTEx brain eQTL genes, plus the SNP Effect & Direction Inspector.')
    dna_df = table_or_none(DNA_TABLE)
    if dna_df is None:
        missing_results("DNA", "DNA Methylation Only")
    else:
        col_filters, col_search = st.columns([3, 2])
        with col_filters:
            dna_view = trait_sharing_filter(dna_df, "dna")
        with col_search:
            concordant_only = st.toggle("Only show concordant genes (CpG gene == GTEx brain eQTL)", key="dna_concordant",
                                        persist_state="page")
            dna_query = st.text_input("Search rsID / gene / CpG", key="dna_search", persist_state="page")
        if concordant_only:
            dna_view = dna_view[dna_view["CONCORDANT"]]
        dna_view = search_filter(
            dna_view, dna_query, ["SNP", "CONCORDANT_GENES", "CPG_GENES_5KB", "GTEX_BRAIN_GENES", "CPG_IDS"]
        )

        m1, m2, m3 = st.columns(3)
        m1.metric("SNPs shown", f"{len(dna_view):,}", f"of {len(dna_df):,}", delta_color="off")
        m2.metric("Concordant SNPs shown", f"{int(dna_view['CONCORDANT'].sum()):,}")
        m3.metric("Concordant genes shown", f"{dna_view['CONCORDANT_GENES'].str.split(', ').explode().replace('', pd.NA).nunique():,}")
        show_table(
            dna_view,
            ["SNP", "N_SELECTED", "TRAITS_PRESENT", "CONCORDANT", "CONCORDANT_GENES", "CPG_GENES_5KB",
             "GTEX_BRAIN_GENES", "CPG_IDS", "GTEX_TISSUES", "MIN_FDR_BH"],
            "pleiotropy_dna_filtered.tsv",
            "dna",
        )
        with st.container(border=True):
            upset_section(
                dna_view, "dna", st.session_state.get("dna_traits", []),
                {
                    "Concordant genes (CpG gene = GTEx brain eQTL gene)": dna_view["CONCORDANT_GENES"],
                    "CpG genes (TSS ≤ 5 kb)": dna_view["CPG_GENES_5KB"],
                    "GTEx brain eQTL genes": dna_view["GTEX_BRAIN_GENES"],
                },
                ["SNP", "TRAITS_PRESENT", "CONCORDANT", "CONCORDANT_GENES", "CPG_GENES_5KB",
                 "GTEX_BRAIN_GENES", "MIN_FDR_BH"],
            )
        with st.container(border=True):
            chr_track_section(dna_view, "dna")
        snp_effect_inspector(dna_view, "dna", rna_snps, "RNA", effect_universe, effect_traits, gwas_files)

    next_step_footer(TAB_METHYLATION, 'check the RNA m6A track, or move on to the Candidate Explorer once the overlap '
                     'results look right.', VIEW_DNA)


def rna_methylation_view() -> None:
    st.caption('RNA m6A SNPs → the genes they fall inside (annotation source below), plus the SNP Effect & Direction Inspector.')
    st.selectbox(
        "RNA gene annotation source",
        list(RNA_GENE_SOURCES),
        key="rna_gene_source",
        persist_state="page",   # read by the Pipeline tab while this view is hidden
        width=480,
        help="Database used to find the genes each BH-significant RNA m6A SNP falls inside (hg19/GRCh37). "
        "Each source keeps its own cache; switching re-runs only the gene annotation and the RNA summary.",
    )
    st.caption("Applied to the next **RNA Methylation Only** or **Both (DNA + RNA)** run launched from Step 1 · Pipeline.")
    rna_df = table_or_none(RNA_TABLE)
    if rna_df is None:
        missing_results("RNA", "RNA Methylation Only")
    else:
        if "GENES" not in rna_df.columns:
            st.info("This RNA table predates the gene annotation step. Re-run **RNA Methylation Only** to add the gene column.")
            rna_df = rna_df.assign(GENES="")
        col_filters, col_search = st.columns([3, 2])
        with col_filters:
            rna_view = trait_sharing_filter(rna_df, "rna")
        with col_search:
            rna_query = st.text_input("Search rsID / gene", key="rna_search", persist_state="page")
        rna_view = search_filter(rna_view, rna_query, ["SNP", "GENES"])

        st.metric("SNPs shown", f"{len(rna_view):,}", f"of {len(rna_df):,}", delta_color="off")
        if RNA_GENES_TABLE.exists():
            sources = rna_annotation_sources(str(RNA_GENES_TABLE), RNA_GENES_TABLE.stat().st_mtime)
            if sources:
                st.caption("Gene annotation source: " + "; ".join(f"{label} ({n:,} SNPs)" for label, n in sources))
        show_table(
            rna_view,
            ["SNP", "GENES", "N_SELECTED", "TRAITS_PRESENT", "MIN_FDR_BH"],
            "pleiotropy_rna_filtered.tsv",
            "rna",
        )
        with st.container(border=True):
            upset_section(
                rna_view, "rna", st.session_state.get("rna_traits", []),
                {"Genes containing the SNP": rna_view["GENES"]},
                ["SNP", "GENES", "TRAITS_PRESENT", "MIN_FDR_BH"],
            )
        with st.container(border=True):
            chr_track_section(rna_view, "rna")
        snp_effect_inspector(rna_view, "rna", dna_snps, "DNA", effect_universe, effect_traits, gwas_files)

    next_step_footer(TAB_METHYLATION, 'compare the SNPs shared by both tracks, or move on to the Candidate Explorer.',
                     VIEW_RNA)


def multiomics_overlap_view() -> None:
    st.caption('SNPs BH-significant in both the DNA and the RNA methylation track.')
    if not (DNA_TABLE.exists() and RNA_TABLE.exists()):
        st.info("Both DNA and RNA results are needed. Run the pipeline with **Both (DNA + RNA)**.")
    else:
        multi_df = load_multiomics(DNA_TABLE.stat().st_mtime, RNA_TABLE.stat().st_mtime)
        st.caption(
            "SNPs that are BH-significant in at least one trait in **both** tracks "
            "(DNA ASM tag/proxy SNP and RNA m6A SNP). Trait counts use the union of both tracks."
        )
        if multi_df.empty:
            st.warning("No SNP is significant in both the DNA and RNA methylation tracks.")
        else:
            col_filters, col_search = st.columns([3, 2])
            with col_filters:
                multi_view = trait_sharing_filter(multi_df, "multi")
            with col_search:
                multi_query = st.text_input("Search rsID / gene", key="multi_search", persist_state="page")
            multi_view = search_filter(
                multi_view, multi_query, ["SNP", "CONCORDANT_GENES", "CPG_GENES_5KB", "GTEX_BRAIN_GENES"]
            )

            st.metric("Shared DNA ∩ RNA SNPs shown", f"{len(multi_view):,}", f"of {len(multi_df):,}", delta_color="off")
            show_table(
                multi_view,
                ["SNP", "N_SELECTED", "TRAITS_PRESENT", "TRAITS_DNA", "TRAITS_RNA", "CONCORDANT",
                 "CONCORDANT_GENES", "CPG_GENES_5KB", "GTEX_BRAIN_GENES", "MIN_FDR_BH_DNA", "MIN_FDR_BH_RNA"],
                "multiomics_overlap_filtered.tsv",
                "multi",
            )
            # RNA genes come from the RNA table already in memory (load_multiomics keeps DNA genes only)
            rna_genes_of = (dict(zip(rna_table["SNP"], rna_table["GENES"]))
                            if rna_table is not None and "GENES" in rna_table.columns else {})
            with st.container(border=True):
                upset_section(
                    multi_view, "multiomics", st.session_state.get("multi_traits", []),
                    {
                        "Concordant genes (CpG gene = GTEx brain eQTL gene)": multi_view["CONCORDANT_GENES"],
                        "CpG genes (TSS ≤ 5 kb)": multi_view["CPG_GENES_5KB"],
                        "GTEx brain eQTL genes": multi_view["GTEX_BRAIN_GENES"],
                        "RNA m6A genes (SNP inside the gene)": multi_view["SNP"].map(rna_genes_of).fillna(""),
                    },
                    ["SNP", "TRAITS_DNA", "TRAITS_RNA", "CONCORDANT_GENES", "CPG_GENES_5KB",
                     "GTEX_BRAIN_GENES", "MIN_FDR_BH_DNA", "MIN_FDR_BH_RNA"],
                )

    next_step_footer(TAB_METHYLATION, "narrow the loaded SNPs to candidate loci and genes in the Candidate Explorer.",
                     VIEW_MULTI)


with tab_methylation:
    step_header(TAB_METHYLATION)
    methylation_view = view_selector(TAB_METHYLATION)
    if methylation_view == VIEW_DNA:
        dna_methylation_view()
    elif methylation_view == VIEW_RNA:
        rna_methylation_view()
    elif methylation_view == VIEW_MULTI:
        multiomics_overlap_view()

with tab_candidate:
    step_header(TAB_CANDIDATE, "Narrow the loaded DNA / RNA methylation SNPs by trait sharing and rsID / gene "
                "search (no weights or scores); the evidence columns are informational. The current selection is "
                "kept for downstream analyses.")
    if dna_table is None and rna_table is None:
        st.info("No DNA or RNA methylation results yet. Run the pipeline from Step 1 · Pipeline.")
    else:
        candidate_explorer_section()
    next_step_footer(TAB_CANDIDATE, "munge the selected traits' summary statistics for LDSC.")

with tab_munge:
    step_header(TAB_MUNGE, 'Harmonize raw GWAS for LDSC: sample size per trait (manual N override) and per-trait job status.')
    ldsc_cfg = config.get("ldsc") or {}
    munge_script = ROOT / ldsc_cfg.get("munge_script", "../ldsc/munge_sumstats.py")
    munged_traits = {t for t in trait_names if (MUNGED_DIR / f"{t}.sumstats.gz").exists()}
    st.caption(
        "Harmonize raw GWAS summary statistics with LDSC `munge_sumstats.py` into "
        "`results/munged/{trait}.sumstats.gz`. Runs with the execution engine selected in **Step 1 · Pipeline**."
    )
    if not munge_script.is_file():
        st.error(f"LDSC munge script not found: `{ldsc_cfg.get('munge_script')}` (config `ldsc.munge_script`).")
    elif not all(
        fix in munge_script.read_text(encoding="utf-8", errors="replace")
        # Python 3 fixes of the patch: chunked reading, and text-mode header reading of .gz/.bgz GWAS
        for fix in ("usecols=list(cname_translation.keys())", "with openfunc(fh, 'rt') as f:")
    ):
        st.warning(
            "This LDSC copy looks unpatched (or has an older version of the patch) for Python 3. Apply the "
            "bundled fixes with `git -C ../ldsc apply \"$PWD/patches/ldsc_python3.patch\"` (run from the "
            "repository root; if an older version is applied, first undo it with `git -C ../ldsc checkout -- .`)."
        )

    include_munged = st.checkbox("Include already munged traits (re-munge)", key="munge_include_done")
    munge_options = trait_names if include_munged else [t for t in trait_names if t not in munged_traits]
    munge_traits = st.multiselect(
        "Raw GWAS traits to munge",
        munge_options,
        key="munge_traits",
        placeholder="Choose traits" if munge_options else "All traits are already munged",
    )

    n_problems = {}
    n_override_out, n_col_override_out = {}, {}
    with st.expander("⚙️ Munging options", expanded=bool(munge_traits)):
        merge_alleles = st.text_input(
            "Reference alleles file (--merge-alleles)",
            value=ldsc_cfg.get("merge_alleles", "data/reference/w_hm3.snplist"),
            help="Path relative to the repository root.",
        )
        merge_ok = (ROOT / merge_alleles).is_file()
        if not merge_ok:
            st.error(f"Reference alleles file not found: `{merge_alleles}`")

        st.markdown(
            "**Sample size per trait.** Precedence: manual N > N column override > detected N column."
        )
        n_defaults = ldsc_cfg.get("n_override") or {}
        n_col_defaults = ldsc_cfg.get("n_col_override") or {}
        headers = {
            t: gwas_header(str(ROOT / gwas_files[t]), (ROOT / gwas_files[t]).stat().st_mtime)
            for t in munge_traits
        }
        n_table = pd.DataFrame(
            [
                {
                    "Trait": t,
                    "Detected N column": detect_n_column(headers[t]) or "— none —",
                    "N column override": str(n_col_defaults.get(t) or ""),
                    "Manual N": float(n_defaults[t]) if n_defaults.get(t) not in (None, "") else None,
                }
                for t in munge_traits
            ],
            columns=["Trait", "Detected N column", "N column override", "Manual N"],
        )
        edited = st.data_editor(
            n_table,
            hide_index=True,
            width="stretch",
            disabled=["Trait", "Detected N column"],
            column_config={
                "N column override": st.column_config.TextColumn(help="Header column holding the per-SNP sample size"),
                "Manual N": st.column_config.NumberColumn(min_value=1, step=1, format="%d", help="Constant N (--N)"),
            },
            key="munge_n_editor_" + "_".join(munge_traits),
        )

        resolved_flags = []
        for row in edited.to_dict("records"):
            trait = row["Trait"]
            manual_n = None if pd.isna(row["Manual N"]) else float(row["Manual N"])
            n_col = str(row["N column override"] or "").strip()
            try:
                flags = munge_column_flags(headers[trait], n_override=manual_n, n_col_override=n_col)
                resolved_flags.append(f"{trait}: {' '.join(flags)}")
            except ValueError as exc:
                n_problems[trait] = str(exc)
            n_override_out[trait] = manual_n if manual_n is not None else ""
            n_col_override_out[trait] = n_col
        if resolved_flags:
            st.code("\n".join(resolved_flags), language="text")
        for trait, message in n_problems.items():
            st.error(f"**{trait}**: {message}")

    munge_blocked = (
        run_active
        or not munge_traits
        or bool(n_problems)
        or not merge_ok
        or not munge_script.is_file()
        or (engine == "slurm" and not has_sbatch)
    )
    if st.button("🧹 Run Munging", type="primary", disabled=munge_blocked, key="munge_run"):
        overrides = {
            "merge_alleles": merge_alleles,
            "n_override": n_override_out,
            "n_col_override": n_col_override_out,
        }
        try:
            start_run(
                "munge",
                munge_traits,
                engine,
                int(cores),
                extra_config=[f"ldsc={json.dumps(overrides)}"],
                forcerun="munge_sumstats" if munged_traits.intersection(munge_traits) else None,
            )
            st.rerun()
        except (OSError, subprocess.CalledProcessError) as exc:
            detail = getattr(exc, "stderr", "") or str(exc)
            st.error(f"Could not start munging: {detail}")
    if run_active:
        st.caption("Another run is in progress; munging can start once it finishes.")

    munge_active = run_active and current_run["target"] == "munge"
    st.fragment(munge_monitor, run_every=3 if munge_active else None)()

    st.divider()
    st.subheader("📦 Munged sumstats inventory")
    inventory = munged_inventory(munged_signature())
    if inventory.empty:
        st.info("No munged sumstats in `results/munged/` yet.")
    else:
        st.dataframe(
            inventory,
            hide_index=True,
            width="stretch",
            column_config={
                "SNPs with Z": st.column_config.NumberColumn(format="%d"),
                "Mean chi²": st.column_config.NumberColumn(format="%.3f"),
                "λGC": st.column_config.NumberColumn(format="%.3f"),
            },
        )
        col_trait, col_kind, col_toggle = st.columns([2, 3, 1])
        preview_trait = col_trait.selectbox("Preview trait", inventory["Trait"], key="munge_preview_trait")
        preview_kind = col_kind.radio(
            "File", [".sumstats.gz (first 5 lines)", ".log (full LDSC log)"], horizontal=True, key="munge_preview_kind"
        )
        if col_toggle.toggle("Show preview", key="munge_preview_on"):
            if preview_kind.startswith(".sumstats"):
                st.code(file_head(MUNGED_DIR / f"{preview_trait}.sumstats.gz"), language="text")
            else:
                log_path = MUNGED_DIR / f"{preview_trait}.log"
                if log_path.exists():
                    st.code(log_path.read_text(encoding="utf-8", errors="replace"), language="log", height=400)
                else:
                    st.warning(f"No LDSC log found for {preview_trait}.")

    next_step_footer(TAB_MUNGE, 'estimate SNP heritability and genetic correlations from the munged files.')

# ---- Step 5 views (rendered lazily: only the pill-selected one runs) ----
def genetic_correlation_view() -> None:
    st.caption('Pairwise genetic correlations between munged traits with LDSC `--rg`, with per-pair job status.')
    ldsc_cfg = config.get("ldsc") or {}
    rg_script_rel = ldsc_cfg.get("ldsc_script", "../ldsc/ldsc.py")
    ld_ref_dirs = {ldsc_cfg.get("ld_ref_chr", "data/reference/LDscores/"), ldsc_cfg.get("w_ld_chr", "data/reference/LDscores/")}
    rg_script_ok = (ROOT / rg_script_rel).is_file()
    ld_ref_ok = all(any((ROOT / d).glob("*.l2.ldscore.gz")) for d in ld_ref_dirs)
    fdr_alpha = float(config.get("fdr_alpha", 0.05))
    st.caption(
        "Pairwise genetic correlation with LDSC `ldsc.py --rg` on munged summary statistics. Each pair runs "
        "once (traits in alphabetical order) as `results/ldsc_rg/{trait1}__{trait2}.log` and is reused across "
        "modes. Runs with the execution engine selected in **Step 1 · Pipeline**."
    )
    if not rg_script_ok:
        st.error(f"LDSC script not found: `{rg_script_rel}` (config `ldsc.ldsc_script`).")
    if not ld_ref_ok:
        st.error(
            f"No LD scores (`*.l2.ldscore.gz`) in {', '.join(f'`{d}`' for d in sorted(ld_ref_dirs))} "
            "(config `ldsc.ld_ref_chr` / `ldsc.w_ld_chr`)."
        )

    rg_inventory = munged_inventory(munged_signature())
    if rg_inventory.empty:
        st.info("No munged sumstats in `results/munged/` yet. Munge traits in **Step 4 · Munge Sumstats** first.")
    else:
        rg_inventory["Raw GWAS"] = rg_inventory["Trait"].isin(gwas_files)
        rg_choices = rg_inventory.loc[rg_inventory["Raw GWAS"], "Trait"].tolist()
        mean_chi2 = dict(zip(rg_inventory["Trait"], rg_inventory["Mean chi²"]))

        def rg_label(trait: str) -> str:
            chi2 = mean_chi2.get(trait)
            return trait if chi2 is None or pd.isna(chi2) else f"{trait} · mean χ² {chi2:.3f}"

        def keep_valid(key: str, options: list) -> None:
            """Drop remembered selections that are no longer offered (e.g. a deleted munged file)."""
            if key in st.session_state:
                st.session_state[key] = [t for t in st.session_state[key] if t in options]

        with st.expander("🩺 Munged sumstats QC", expanded=True):
            st.dataframe(
                rg_inventory[["Trait", "SNPs with Z", "Mean chi²", "λGC", "Raw GWAS"]],
                hide_index=True,
                width="stretch",
                column_config={
                    "SNPs with Z": st.column_config.NumberColumn("SNPs retained", format="%d"),
                    "Mean chi²": st.column_config.NumberColumn("Mean χ²", format="%.3f"),
                    "λGC": st.column_config.NumberColumn(format="%.3f"),
                    "Raw GWAS": st.column_config.CheckboxColumn(
                        help="Traits whose raw GWAS file is no longer in the raw data folder cannot be selected."
                    ),
                },
            )

        rg_mode = st.radio("Analysis Mode", RG_MODES, horizontal=True, key="rg_mode", persist_state="page")
        hub_mode = rg_mode == RG_MODES[1]
        net_mode = rg_mode == RG_MODES[2]   # Network Graph: same trait selection and pairs as the matrix
        if hub_mode:
            rg_target = st.selectbox("Primary / Target trait", rg_choices, key="rg_target", format_func=rg_label,
                                     persist_state="page")
            panel_choices = [t for t in rg_choices if t != rg_target]
            keep_valid("rg_panel", panel_choices)
            rg_traits = st.multiselect(
                "Comparison panel", panel_choices, key="rg_panel", format_func=rg_label, placeholder="Choose traits",
                persist_state="page",
            )
        else:
            rg_target = None
            keep_valid("rg_matrix_traits", rg_choices)
            col_all, col_clear, _ = st.columns([1, 1, 4])
            col_all.button(
                "Select all", key="rg_select_all", width="stretch",
                on_click=lambda: st.session_state.update(rg_matrix_traits=list(rg_choices)),
            )
            col_clear.button(
                "Clear all", key="rg_clear_all", width="stretch",
                on_click=lambda: st.session_state.update(rg_matrix_traits=[]),
            )
            rg_traits = st.multiselect(
                "Traits (N ≥ 2)", rg_choices, key="rg_matrix_traits", format_func=rg_label, placeholder="Choose traits",
                persist_state="page",
            )

        selected_pairs = rg_pairs(rg_traits, rg_target)
        rg_results = rg_view(load_rg_results(rg_signature()), selected_pairs)
        n_computed = len(rg_results)
        m1, m2, m3 = st.columns(3)
        m1.metric("Regressions (K)" if hub_mode else "Pairwise combinations N(N−1)/2", len(selected_pairs))
        m2.metric("Already computed", n_computed)
        m3.metric("To run", len(selected_pairs) - n_computed)

        rerun_pairs = st.checkbox("Re-run already computed pairs", key="rg_rerun", persist_state="page")
        rg_blocked = (
            run_active
            or not selected_pairs
            or not rg_script_ok
            or not ld_ref_ok
            or (engine == "slurm" and not has_sbatch)
            or (n_computed == len(selected_pairs) and not rerun_pairs)
        )
        if st.button("📊 Run Genetic Correlation", type="primary", disabled=rg_blocked, key="rg_run"):
            rg_run_cfg = {"traits": sorted(rg_traits), "target": rg_target or ""}
            rg_run_traits = sorted(set(rg_traits) | ({rg_target} if rg_target else set()))
            # Re-pass each trait's munge-time N (manual N / N column from the Munge tab): Snakemake
            # evaluates the munge params of every rg trait while building the DAG
            rg_extra_config = [f"rg={json.dumps(rg_run_cfg)}"]
            rg_munge_n = munge_n_config(rg_run_traits, MUNGED_DIR)
            if rg_munge_n:
                rg_extra_config.append(f"ldsc={json.dumps(rg_munge_n)}")
            try:
                start_run(
                    "rg",
                    rg_run_traits,
                    engine,
                    int(cores),
                    extra_config=rg_extra_config,
                    forcerun="ldsc_rg" if rerun_pairs else None,
                )
                st.rerun()
            except (OSError, subprocess.CalledProcessError) as exc:
                detail = getattr(exc, "stderr", "") or str(exc)
                st.error(f"Could not start the genetic correlation run: {detail}")
        if run_active:
            st.caption("Another run is in progress; genetic correlation can start once it finishes.")
        elif selected_pairs and n_computed == len(selected_pairs) and not rerun_pairs:
            st.caption("Every pair of this selection is already computed; tick **Re-run** to recompute them.")

    rg_active = run_active and current_run["target"] == "rg"
    st.fragment(rg_monitor, run_every=3 if rg_active else None)()

    if not rg_inventory.empty:
        st.divider()
        st.subheader("📈 Results")
        if rg_results.empty:
            st.info("No computed pairs for this selection yet.")
        else:
            n_estimated = int(rg_results["rg"].notna().sum())
            st.caption(
                f"{n_computed} of {len(selected_pairs)} pairs computed · BH FDR across the {n_estimated} pairs "
                f"shown with an estimated rg · `*` = FDR < {fdr_alpha:g}. Pairs where LDSC could not estimate rg "
                "(e.g. h2 out of bounds) are listed with a note."
            )
            if n_estimated == 0:
                st.warning("No pair of this selection has an estimated rg; see the Note column.")
            elif hub_mode:
                st.plotly_chart(rg_forest(rg_results, rg_target, fdr_alpha), key="rg_forest")
            elif net_mode:
                rg_network_section(rg_results, rg_traits, fdr_alpha)
            else:
                st.plotly_chart(rg_heatmap(rg_results, rg_traits, fdr_alpha), key="rg_heatmap")

            rg_table = rg_results.sort_values(["P-value", "Trait 1", "Trait 2"], na_position="last")
            st.dataframe(
                rg_table[RG_TABLE_COLUMNS + ["Note"]],
                hide_index=True,
                width="stretch",
                column_config={
                    "rg": st.column_config.NumberColumn(format="%.3f"),
                    "SE": st.column_config.NumberColumn(format="%.3f"),
                    "Z": st.column_config.NumberColumn(format="%.2f"),
                    "P-value": st.column_config.NumberColumn(format="%.2e"),
                    "FDR": st.column_config.NumberColumn("FDR (BH)", format="%.2e"),
                },
            )
            st.download_button(
                "⬇️ Export table (TSV, incl. h2 & intercepts)",
                rg_table[RG_RESULT_COLUMNS].to_csv(sep="\t", index=False, na_rep="NA").encode("utf-8"),
                file_name="genetic_correlation_hub.tsv" if hub_mode else "genetic_correlation_matrix.tsv",
                mime="text/tab-separated-values",
                key="rg_download",
            )

    next_step_footer(TAB_LDSC, 'this is the last step of the roadmap. Go back to Step 1 to select other traits or '
                     'launch new runs.', VIEW_RG)


def heritability_view() -> None:
    st.caption('SNP heritability per munged trait with LDSC `--h2` (observed or liability scale), with per-trait job status.')
    ldsc_cfg = config.get("ldsc") or {}
    h2_defaults = config.get("h2") or {}
    h2_script_rel = ldsc_cfg.get("ldsc_script", "../ldsc/ldsc.py")
    h2_ld_ref = ldsc_cfg.get("ld_ref_chr", "data/reference/LDscores/")
    h2_w_ld = ldsc_cfg.get("w_ld_chr", "data/reference/LDscores/")
    h2_script_ok = (ROOT / h2_script_rel).is_file()
    h2_ld_ok = all(any((ROOT / d).glob("*.l2.ldscore.gz")) for d in {h2_ld_ref, h2_w_ld})
    st.caption(
        "Univariate SNP heritability with LDSC `ldsc.py --h2` on munged summary statistics, one run per "
        "trait (`results/ldsc_h2/{trait}.log`). Case-control traits can be reported on the liability scale. "
        "Runs with the execution engine selected in **Step 1 · Pipeline**."
    )
    if not h2_script_ok:
        st.error(f"LDSC script not found: `{h2_script_rel}` (config `ldsc.ldsc_script`).")
    if not h2_ld_ok:
        st.error(f"No LD scores (`*.l2.ldscore.gz`) in `{h2_ld_ref}` / `{h2_w_ld}` (config `ldsc.ld_ref_chr` / `ldsc.w_ld_chr`).")

    h2_inventory = munged_inventory(munged_signature())
    h2_traits = []
    h2_problems = {}
    if h2_inventory.empty:
        st.info("No munged sumstats in `results/munged/` yet. Munge traits in **Step 4 · Munge Sumstats** first.")
    else:
        h2_choices = h2_inventory.loc[h2_inventory["Trait"].isin(gwas_files), "Trait"].tolist()
        if "h2_traits" in st.session_state:
            st.session_state["h2_traits"] = [t for t in st.session_state["h2_traits"] if t in h2_choices]
        col_all, col_clear, _ = st.columns([1, 1, 4])
        col_all.button(
            "Select all", key="h2_select_all", width="stretch",
            on_click=lambda: st.session_state.update(h2_traits=list(h2_choices)),
        )
        col_clear.button(
            "Clear all", key="h2_clear_all", width="stretch",
            on_click=lambda: st.session_state.update(h2_traits=[]),
        )
        h2_traits = st.multiselect(
            "Traits", h2_choices, key="h2_traits", placeholder="Choose traits", persist_state="page",
            help="Munged traits whose raw GWAS file is still in the raw data folder.",
        )

        # ---- Liability scale: per-trait prevalences (co-dependent, strictly in (0, 1)) ----
        liability = st.toggle("Liability scale (case-control traits)", key="h2_liability", persist_state="page")
        h2_prevalence = {t: {"pop_prev": "", "samp_prev": ""} for t in h2_traits}
        if liability and h2_traits:
            st.info(
                "**Sample prevalence (`--samp-prev`)**: use **0.5** when the trait was munged with an "
                "**effective N** (sum of effective sample sizes: an `Neff` column, or a manual N that is a "
                "pre-calculated N_eff), as recommended by Grotzinger et al. (2023, *Biological Psychiatry*). "
                "With a total N (cases + controls) use the GWAS case fraction, cases / (cases + controls). "
                "The **N at munge** column shows the N LDSC actually used. "
                "**Population prevalence (`--pop-prev`)**: lifetime prevalence of the disorder. Leave both empty for "
                "a trait to keep it on the observed scale."
            )
            n_sources = {t: munge_n_source(MUNGED_DIR / f"{t}.log") for t in h2_traits}
            prevalence_defaults = h2_defaults.get("prevalence") or {}
            # st.data_editor has no persist_state: keep the entered values, so they survive switching views
            prev_entered = st.session_state.setdefault("h2_prev_values", {})
            prev_rows = []
            for t in h2_traits:
                default = prevalence_defaults.get(t) or {}
                kind, detail = n_sources[t]
                samp_default = default.get("samp_prev")
                if samp_default in (None, "") and kind == "effective":
                    samp_default = 0.5
                pop_value = None if default.get("pop_prev") in (None, "") else float(default["pop_prev"])
                samp_value = None if samp_default in (None, "") else float(samp_default)
                if t in prev_entered:
                    pop_value, samp_value = prev_entered[t]
                prev_rows.append({
                    "Trait": t,
                    "N at munge": f"{detail} ({kind.replace('_', ' ')})",
                    "Pop prev (K)": pop_value,
                    "Samp prev (P)": samp_value,
                })
            prev_edited = st.data_editor(
                pd.DataFrame(prev_rows, columns=["Trait", "N at munge", "Pop prev (K)", "Samp prev (P)"]),
                hide_index=True,
                width="stretch",
                disabled=["Trait", "N at munge"],
                column_config={
                    "Pop prev (K)": st.column_config.NumberColumn(
                        min_value=0.0, max_value=1.0, step=0.0001, format="%.4f", help="--pop-prev, 0 < K < 1"
                    ),
                    "Samp prev (P)": st.column_config.NumberColumn(
                        min_value=0.0, max_value=1.0, step=0.0001, format="%.4f", help="--samp-prev, 0 < P < 1"
                    ),
                },
                key="h2_prev_editor_" + "_".join(h2_traits),
            )
            for row in prev_edited.to_dict("records"):
                t = row["Trait"]
                pop = None if pd.isna(row["Pop prev (K)"]) else float(row["Pop prev (K)"])
                samp = None if pd.isna(row["Samp prev (P)"]) else float(row["Samp prev (P)"])
                prev_entered[t] = (pop, samp)
                try:
                    validate_prevalence(pop, samp)
                except ValueError as exc:
                    h2_problems[t] = str(exc)
                    continue
                h2_prevalence[t] = {"pop_prev": "" if pop is None else pop, "samp_prev": "" if samp is None else samp}
                kind, detail = n_sources[t]
                if samp == 0.5 and kind == "total":
                    st.warning(
                        f"**{t}** was munged with a total N ({detail}); P = 0.5 is only appropriate with an "
                        "effective N. Use the GWAS case fraction, or re-munge with an effective N."
                    )
                elif samp is not None and kind == "manual":
                    # A constant manual N can be either kind of N; only the user knows which
                    st.info(
                        f"**{t}** was munged with a {detail}. P = 0.5 is correct if this manual N is an "
                        "**effective N** (N_eff, e.g. summed per-cohort 4 / (1/cases + 1/controls)); use the GWAS "
                        "case fraction, cases / (cases + controls), only if it is the **total** sample size."
                    )
                elif samp is not None and kind == "half_effective":
                    st.warning(
                        f"**{t}** was munged with a half effective N ({detail}); h² would be inflated about 2×. "
                        "Re-munge with the full effective N."
                    )
                elif samp is not None and samp != 0.5 and kind == "effective":
                    st.warning(f"**{t}** was munged with an effective N ({detail}); the recommended sample prevalence is 0.5.")
            for t, message in h2_problems.items():
                st.error(f"**{t}**: {message}")

        # ---- Advanced options: LD reference (display) & intercept constraint ----
        with st.expander("⚙️ Advanced options"):
            st.markdown(f"**LD reference** · `--ref-ld-chr {h2_ld_ref}` · `--w-ld-chr {h2_w_ld}`")
            st.caption("Set in `config.yaml` (`ldsc.ld_ref_chr` / `ldsc.w_ld_chr`); shared with the Genetic Correlations (rg) view.")
            intercept_default = h2_defaults.get("intercept_h2")
            if intercept_default in (None, ""):
                default_mode = 0
            else:
                default_mode = 1 if float(intercept_default) == 1.0 else 2
            intercept_mode = st.radio(
                "LD Score regression intercept", H2_INTERCEPT_MODES, index=default_mode, horizontal=True,
                key="h2_intercept_mode", persist_state="page",
                help="Free: estimated (two-step estimator, χ² cutoff 30). Constrained to 1: assumes no confounding "
                "or sample overlap (smaller SE, biased if inflation is not polygenic). Fixed value: --intercept-h2.",
            )
            h2_intercept = ""
            if intercept_mode == H2_INTERCEPT_MODES[1]:
                h2_intercept = 1.0
            elif intercept_mode == H2_INTERCEPT_MODES[2]:
                h2_intercept = st.number_input(
                    "Intercept value (--intercept-h2)", min_value=0.0001,
                    value=float(intercept_default) if default_mode == 2 else 1.0, step=0.01, format="%.4f",
                    key="h2_intercept_value", persist_state="page",
                )

        h2_run_cfg = {"traits": sorted(h2_traits), "intercept_h2": h2_intercept, "prevalence": h2_prevalence}
        h2_logged = load_h2_settings(h2_signature())
        h2_finished = set(load_h2_results(h2_signature()).query("Scale != ''")["Trait"])
        h2_up_to_date = [
            t for t in h2_traits
            if t not in h2_problems and t in h2_finished
            and same_h2_settings(h2_logged.get(t, {}), requested_h2_settings(t, h2_run_cfg))
        ]
        m1, m2, m3 = st.columns(3)
        m1.metric("Traits selected", len(h2_traits))
        m2.metric("Computed with these settings", len(h2_up_to_date))
        m3.metric("To run", len(h2_traits) - len(h2_up_to_date))

        rerun_h2 = st.checkbox("Re-run traits already computed with these settings", key="h2_rerun", persist_state="page")
        h2_blocked = (
            run_active
            or not h2_traits
            or bool(h2_problems)
            or not h2_script_ok
            or not h2_ld_ok
            or (engine == "slurm" and not has_sbatch)
            or (len(h2_up_to_date) == len(h2_traits) and not rerun_h2)
        )
        if st.button("🌱 Run Heritability", type="primary", disabled=h2_blocked, key="h2_run"):
            # Re-pass each trait's munge-time N (manual N / N column from the Munge tab): Snakemake
            # evaluates the munge params of every h2 trait while building the DAG
            h2_extra_config = [f"h2={json.dumps(h2_run_cfg)}"]
            h2_munge_n = munge_n_config(sorted(h2_traits), MUNGED_DIR)
            if h2_munge_n:
                h2_extra_config.append(f"ldsc={json.dumps(h2_munge_n)}")
            try:
                start_run(
                    "h2",
                    sorted(h2_traits),
                    engine,
                    int(cores),
                    extra_config=h2_extra_config,
                    forcerun="ldsc_h2" if rerun_h2 else None,
                )
                st.rerun()
            except (OSError, subprocess.CalledProcessError) as exc:
                detail = getattr(exc, "stderr", "") or str(exc)
                st.error(f"Could not start the heritability run: {detail}")
        if run_active:
            st.caption("Another run is in progress; heritability can start once it finishes.")
        elif h2_traits and len(h2_up_to_date) == len(h2_traits) and not rerun_h2:
            st.caption("Every selected trait is already computed with these settings; tick **Re-run** to recompute.")

    h2_active = run_active and current_run["target"] == "h2"
    st.fragment(h2_monitor, run_every=3 if h2_active else None)()

    if not h2_inventory.empty:
        st.divider()
        st.subheader("📈 Results")
        h2_results = load_h2_results(h2_signature())
        h2_view = h2_results[h2_results["Trait"].isin(h2_traits)].sort_values("Trait")
        fdr_alpha = float(config.get("fdr_alpha", 0.05))
        if not h2_traits:
            st.info("Select one or more traits above to display the heritability comparison.")
        elif h2_view.empty:
            st.info("No computed traits for this selection yet.")
        else:
            stale = [
                t for t in h2_view["Trait"]
                if t not in h2_problems
                and not same_h2_settings(h2_logged.get(t, {}), requested_h2_settings(t, h2_run_cfg))
            ]
            if stale:
                st.warning(
                    f"Shown results for {', '.join(stale)} were computed with different settings "
                    "(scale, prevalences or intercept) than selected above; run to update them."
                )

            # ---- View controls (persist while hidden, so switching views keeps choices) ----
            col_view, col_scale = st.columns([3, 2])
            view_mode = col_view.radio(
                "View", H2_VIEW_MODES, horizontal=True, key="h2_view_mode", persist_state="page"
            )
            has_liability = h2_view["h2 (liability)"].notna().any()
            if has_liability:
                scale_label = col_scale.radio(
                    "Scale", ["Observed scale (h²)", "Liability scale (h²_liab)"], horizontal=True,
                    key="h2_scale", persist_state="page",
                    help="Liability-scale values exist only for traits run with both prevalences.",
                )
                h2_scale = "Liability" if scale_label.startswith("Liability") else "Observed"
            else:
                h2_scale = "Observed"
                col_scale.caption("Scale: observed (no trait in this selection was run on the liability scale).")

            plot_df, excluded = h2_plot_frame(h2_view, h2_scale, fdr_alpha)
            if excluded:
                st.warning(
                    "Not plotted: " + "; ".join(f"**{t}** ({reason})" for t, reason in excluded)
                )
            out_of_bounds = plot_df.loc[plot_df["Out of bounds"], "Trait"].tolist()
            if out_of_bounds:
                st.warning(
                    f"h² outside 0–1 for {', '.join(out_of_bounds)} (open diamonds). Negative estimates usually mean "
                    "a true h² near 0 plus sampling error; see the LDSC checks in the Target view."
                )

            if view_mode == H2_VIEW_MODES[0]:
                # ---- Multi-trait comparison: forest plot + comparative table ----
                col_sort, col_bars = st.columns([3, 2])
                sort_by = col_sort.radio("Sort by", H2_SORTS, horizontal=True, key="h2_sort", persist_state="page")
                bars = col_bars.radio(
                    "Error bars", ["95% CI (± 1.96 SE)", "± 1 SE"], horizontal=True, key="h2_bars", persist_state="page"
                )
                if plot_df.empty:
                    st.info("No trait of this selection has a plottable estimate on this scale.")
                else:
                    n_sig = int(plot_df["Significant"].sum())
                    st.caption(
                        f"{len(plot_df)} traits · blue = BH FDR < {fdr_alpha:g} across the traits shown "
                        f"({n_sig} of {len(plot_df)}), one-sided P for h² > 0 · dashed line: h² = 0."
                    )
                    st.plotly_chart(
                        h2_forest(plot_df, h2_scale, fdr_alpha, sort_by, ci=bars.startswith("95")),
                        key="h2_forest",
                        alt=f"Forest plot of {h2_scale.lower()}-scale SNP heritability for {len(plot_df)} traits",
                    )

                table = h2_view.merge(plot_df[["Trait", "FDR"]], on="Trait", how="left")
                st.caption(
                    "Z = h² / SE (identical on both scales); one-sided P-value for h² > 0; FDR = BH across the traits "
                    "plotted. LDSC reports h² and SE with 4 decimals, so Z and P inherit that rounding."
                )
                st.dataframe(
                    table[H2_TABLE_COLUMNS + ["FDR", "Pop prev (K)", "Samp prev (P)", "Intercept", "Intercept SE", "Lambda GC", "Mean chi2", "Note"]],
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "h2 (observed)": st.column_config.NumberColumn("h² (observed)", format="%.4f"),
                        "SE (observed)": st.column_config.NumberColumn(format="%.4f"),
                        "h2 (liability)": st.column_config.NumberColumn("h² (liability)", format="%.4f"),
                        "SE (liability)": st.column_config.NumberColumn(format="%.4f"),
                        "Z": st.column_config.NumberColumn(format="%.2f"),
                        "P-value": st.column_config.NumberColumn("P (h² > 0)", format="%.2e"),
                        "FDR": st.column_config.NumberColumn("FDR (BH)", format="%.2e"),
                        "Intercept": st.column_config.NumberColumn(format="%.4f"),
                        "Intercept SE": st.column_config.NumberColumn(format="%.4f"),
                        "Lambda GC": st.column_config.NumberColumn("λGC", format="%.4f"),
                        "Mean chi2": st.column_config.NumberColumn("Mean χ²", format="%.4f"),
                    },
                )
                st.download_button(
                    "⬇️ Export table (TSV, incl. ratio & SNP counts)",
                    table[H2_RESULT_COLUMNS + ["FDR"]].to_csv(sep="\t", index=False, na_rep="NA").encode("utf-8"),
                    file_name="ldsc_h2_summary.tsv",
                    mime="text/tab-separated-values",
                    key="h2_download",
                )
            else:
                # ---- Single trait deep-dive: metric cards, trait in panel context, LDSC checks, raw log ----
                lookup = st.selectbox(
                    "Target trait", h2_view["Trait"].tolist(), key="h2_lookup", persist_state="page"
                )
                rec = h2_view.set_index("Trait").loc[lookup]
                if rec["Scale"] == "":
                    st.error(f"No h² estimate for {lookup}: {rec['Note']}")
                elif lookup not in set(plot_df["Trait"]):
                    st.warning(f"{lookup} has no plottable estimate on the {h2_scale.lower()} scale; switch the scale above.")
                else:
                    target = plot_df.set_index("Trait").loc[lookup]
                    c1, c2, c3, c4, c5 = st.columns(5)
                    c1.metric(f"h² ({h2_scale.lower()} scale)", f"{target['h2']:.4f}")
                    c2.metric("SE", f"{target['SE']:.4f}")
                    c3.metric("Z (h² / SE)", f"{target['Z']:.2f}")
                    c4.metric("P-value (h² > 0)", format_p(target["P-value"]))
                    c5.metric(
                        "Intercept",
                        f"{target['Intercept']:.4f}",
                        "fixed" if pd.isna(target["Intercept SE"]) else f"SE {target['Intercept SE']:.4f}",
                        delta_color="off",
                    )
                    params = [
                        f"95% CI {target['CI low']:.4f} to {target['CI high']:.4f}",
                        f"λGC {target['Lambda GC']:.4f}",
                    ]
                    if rec["Scale"] == "Liability":
                        params.append(
                            f"liability scale with population prevalence K = {rec['Pop prev (K)']:g}, "
                            f"sample prevalence P = {rec['Samp prev (P)']:g} · observed-scale h² "
                            f"{rec['h2 (observed)']:.4f} (SE {rec['SE (observed)']:.4f})"
                        )
                    else:
                        params.append("observed scale (no prevalences)")
                    st.caption(" · ".join(params))

                    st.plotly_chart(
                        h2_forest(plot_df, h2_scale, fdr_alpha, "h² (descending)", ci=True, highlight=lookup),
                        key="h2_context",
                        alt=f"{lookup} SNP heritability with 95% CI among {len(plot_df)} selected traits",
                    )
                    if len(plot_df) == 1:
                        st.caption("Select more traits above to see this trait in the context of others.")

                    st.markdown("**LDSC diagnostic checks**")
                    st.dataframe(h2_ldsc_checks(target, h2_scale), hide_index=True, width="stretch")
                    st.caption(
                        "Benchmarks from the LDSC wiki (github.com/bulik/ldsc/wiki: FAQ; Heritability and Genetic "
                        "Correlation). LDSC defines no minimum h² Z-score."
                    )

                with st.expander(f"📄 Raw LDSC log — {lookup}"):
                    raw_log = H2_DIR / f"{lookup}.log"
                    st.caption(f"`{raw_log.relative_to(ROOT).as_posix()}`")
                    st.code(raw_log.read_text(encoding="utf-8", errors="replace"), language="log", height=400)

    next_step_footer(TAB_LDSC, 'compute pairwise genetic correlations between the munged traits.', VIEW_H2)


with tab_ldsc:
    step_header(TAB_LDSC)
    ldsc_view = view_selector(TAB_LDSC)
    if ldsc_view == VIEW_H2:
        heritability_view()
    elif ldsc_view == VIEW_RG:
        genetic_correlation_view()

# Roadmap stepper at the top of the page, filled last: it needs the Pipeline tab's trait selection
# and the Candidate Explorer's current selection
with roadmap_slot:
    render_roadmap(roadmap_statuses(selected_traits))
