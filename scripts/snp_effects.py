#!/usr/bin/env python3
"""
Read-only helper for the app's SNP effect inspector: per-trait association statistics of selected
SNPs, harmonized to one reference allele so effect directions can be compared across GWAS.

Data source
    The pipeline's intermediate tables keep GWAS_P and GWAS_BETA but no alleles, and munged
    sumstats (results/munged/) keep only A1/A2/Z for HapMap3 SNPs. Harmonization needs the
    alleles, so statistics are read from the raw GWAS files with the pipeline's own SNP-column
    detection and streaming extraction (common_utils), and BETA follows the same rule as the
    overlap step (BETA column, else ln(OR)). Raw files are never modified. Extracted rows are
    cached per trait in results/.cache/snp_effects/ ({trait}.tsv + {trait}.json); the cache is
    reset when the GWAS file's size or modification time changes and only SNPs not queried
    before are extracted again.

Scale
    BETA reported -> OR = exp(BETA) (an odds ratio only when BETA is a log-odds)
    OR reported   -> BETA = ln(OR) (OR <= 0 -> missing)
    Z only        -> harmonized Z is shown, BETA/OR stay missing
    Z for every trait: reported Z, else BETA / SE, else |Z| from the two-sided P with the
    sign of BETA. SE of an OR file is taken as the SE of ln(OR) (PGC / Ricopili convention).

Allele harmonization (effect allele A1 vs the reference pair A1_ref / A2_ref)
    A1 = A1_ref, A2 = A2_ref                      Aligned                 sign +1
    A1 = A2_ref, A2 = A1_ref                      Flipped (A1/A2 swapped) sign -1
    complement(A1/A2) = A1_ref/A2_ref (non-pal.)  Strand-aligned          sign +1
    complement(A1/A2) = A2_ref/A1_ref (non-pal.)  Strand-flipped          sign -1
    A/T or C/G SNP: strand cannot be read from the alleles. With an effect-allele frequency in
    both the trait and the reference and MAF < 0.42 in both (TwoSampleMR's default threshold),
    the frequencies decide the strand ("Palindromic, aligned/flipped by EAF"); otherwise the
    row is "Palindromic (strand-ambiguous)": shown with the sign implied by the allele labels,
    but not counted in the concordance summary.
    Anything else is an "Allele mismatch" and is not harmonized.

Direction (harmonized effect of A1_ref): Risk > 0, Protective < 0, Neutral = 0. For continuous
traits "Risk" means the allele increases the trait value.
"""

import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from common_utils import HEADER_ALIASES, detect_column, extract_matching_gwas_df

CACHE_VERSION = 1
PALINDROME_MAF_MAX = 0.42
COMPLEMENT = {"A": "T", "T": "A", "C": "G", "G": "C"}

# Effect allele first: A1 (PLINK/LDSC/PGC), effect_allele (GWAS-SSF), Allele1 (METAL), alt (Neale UKB)
ALLELE_ALIASES = {
    "A1": ["A1", "EFFECT_ALLELE", "ALLELE1", "EA", "ALT", "ALT_ALLELE", "TESTED_ALLELE"],
    "A2": ["A2", "OTHER_ALLELE", "ALLELE2", "NEA", "NON_EFFECT_ALLELE", "REF", "REF_ALLELE"],
}
SE_ALIASES = ["SE", "STDERR", "STD_ERR", "STANDARD_ERROR", "SE_BETA", "SEBETA", "LOG_OR_SE"]
Z_ALIASES = ["Z", "ZSCORE", "Z_SCORE", "ZSTAT", "Z_STAT"]
# Frequency of the effect allele, population/control frequencies first. MAF columns are not
# allele-specific and are deliberately not used.
EAF_ALIASES = ["EAF", "A1_FRQ", "FRQ_A1", "HRC_FRQ_A1", "EFFECT_ALLELE_FREQUENCY", "EFFECT_ALLELE_FREQ",
               "FREQ1", "FREQ_A1", "AF_ALT", "AF", "FRQ", "FCON"]
EAF_PREFIXES = [("FRQ_U_", 0), ("FRQ_A_", 2)]        # (prefix, rank): controls before cases
EAF_CASE_ALIASES = ["FCAS"]

EFFECT_COLUMNS = ["SNP", "A1", "A2", "METRIC", "REPORTED", "BETA", "OR", "SE", "Z", "Z_SOURCE", "P", "EAF"]

STATUS_REFERENCE = "Aligned (reference)"
STATUS_ALIGNED = "Aligned"
STATUS_FLIPPED = "Flipped (A1/A2 swapped)"
STATUS_STRAND_ALIGNED = "Strand-aligned"
STATUS_STRAND_FLIPPED = "Strand-flipped"
STATUS_PAL_ALIGNED = "Palindromic, aligned by EAF"
STATUS_PAL_FLIPPED = "Palindromic, flipped by EAF"
STATUS_PAL_AMBIGUOUS = "Palindromic (strand-ambiguous)"
STATUS_MISMATCH = "Allele mismatch"
STATUS_NO_ALLELES = "No allele information"
STATUS_NO_EFFECT = "No effect size"

RISK, PROTECTIVE, NEUTRAL, UNKNOWN = "Risk", "Protective", "Neutral", "Unknown"

TABLE_COLUMNS = [
    "Trait", "Original A1/A2", "Original metric", "Harmonized BETA", "Harmonized OR", "Harmonized Z",
    "SE", "P-value", "Direction", "Harmonization status",
]


# =====================================================================
# 1. Column Detection & Scale Standardization
# =====================================================================

def detect_alias(columns, aliases) -> str:
    """First column (case-insensitive) matching `aliases`, in alias order, or None."""
    col_map = {str(c).upper(): c for c in columns}
    for alias in aliases:
        if alias.upper() in col_map:
            return col_map[alias.upper()]
    return None


def detect_eaf(columns) -> str:
    """Effect-allele frequency column: named aliases, then FRQ_U_<n> (controls), FRQ_A_<n>, FCAS."""
    named = detect_alias(columns, EAF_ALIASES)
    if named:
        return named
    for prefix, _ in EAF_PREFIXES:
        for col in columns:
            if str(col).upper().startswith(prefix):
                return col
    return detect_alias(columns, EAF_CASE_ALIASES)


def detect_effect_columns(columns) -> dict:
    """Source column of each standardized field (None when absent); SNP/P/BETA/OR use the
    pipeline's own aliases (common_utils.HEADER_ALIASES), so they match the overlap step."""
    return {
        "SNP": detect_column(columns, "SNP"),
        "A1": detect_alias(columns, ALLELE_ALIASES["A1"]),
        "A2": detect_alias(columns, ALLELE_ALIASES["A2"]),
        "BETA": detect_column(columns, "BETA"),
        "OR": detect_column(columns, "OR"),
        "SE": detect_alias(columns, SE_ALIASES),
        "Z": detect_alias(columns, Z_ALIASES),
        "P": detect_column(columns, "P"),
        "EAF": detect_eaf(columns),
    }


def beta_to_or(beta):
    return np.exp(beta)


def or_to_beta(odds_ratio):
    """ln(OR); OR <= 0 or missing -> NaN."""
    values = pd.to_numeric(pd.Series(odds_ratio), errors="coerce")
    out = np.log(values.where(values > 0))
    return out.iloc[0] if np.isscalar(odds_ratio) else out.to_numpy()


def z_from_p(p, sign):
    """|Z| of a two-sided P with the given sign (P = 0 is capped at 1e-300)."""
    p = np.clip(pd.to_numeric(pd.Series(p), errors="coerce").to_numpy(dtype=float), 1e-300, 1.0)
    return np.sign(sign) * norm.isf(p / 2.0)


def standardize_effects(df_raw: pd.DataFrame, columns: dict = None) -> pd.DataFrame:
    """Raw GWAS rows -> EFFECT_COLUMNS (one row per SNP, first occurrence kept like the pipeline)."""
    columns = columns or detect_effect_columns(df_raw.columns)
    if df_raw.empty or not columns["SNP"]:
        return pd.DataFrame(columns=EFFECT_COLUMNS)

    def numeric(field):
        col = columns.get(field)
        return pd.to_numeric(df_raw[col], errors="coerce") if col else pd.Series(np.nan, index=df_raw.index)

    def allele(field):
        col = columns.get(field)
        return df_raw[col].astype(str).str.strip().str.upper() if col else pd.Series("", index=df_raw.index)

    out = pd.DataFrame({"SNP": df_raw[columns["SNP"]].astype(str).str.strip(),
                        "A1": allele("A1"), "A2": allele("A2")})
    se, z, p, eaf = numeric("SE"), numeric("Z"), numeric("P"), numeric("EAF")
    if columns["BETA"]:
        out["METRIC"], out["REPORTED"] = "BETA", numeric("BETA")
        out["BETA"] = out["REPORTED"]
        out["OR"] = beta_to_or(out["BETA"])
    elif columns["OR"]:
        out["METRIC"], out["REPORTED"] = "OR", numeric("OR")
        out["BETA"] = or_to_beta(out["REPORTED"])
        out["OR"] = out["REPORTED"].where(out["REPORTED"] > 0)
    elif columns["Z"]:
        out["METRIC"], out["REPORTED"] = "Z", z
        out["BETA"], out["OR"] = np.nan, np.nan
    else:
        out["METRIC"], out["REPORTED"], out["BETA"], out["OR"] = "", np.nan, np.nan, np.nan

    out["SE"] = se.where(se > 0)
    out["Z"], out["Z_SOURCE"] = np.nan, ""
    reported_z = z.notna()
    out.loc[reported_z, "Z"], out.loc[reported_z, "Z_SOURCE"] = z[reported_z], "reported"
    from_se = out["Z"].isna() & out["BETA"].notna() & out["SE"].notna()
    out.loc[from_se, "Z"] = out["BETA"][from_se] / out["SE"][from_se]
    out.loc[from_se, "Z_SOURCE"] = "BETA/SE"
    from_p = out["Z"].isna() & out["BETA"].notna() & p.between(0, 1)
    if from_p.any():
        out.loc[from_p, "Z"] = z_from_p(p[from_p], out["BETA"][from_p])
        out.loc[from_p, "Z_SOURCE"] = "from P"
    out["P"] = p
    out["EAF"] = eaf.where(eaf.between(0, 1))
    return out.drop_duplicates(subset=["SNP"], keep="first").reset_index(drop=True)[EFFECT_COLUMNS]


# =====================================================================
# 2. Allele Harmonization & Direction
# =====================================================================

def clean_allele(allele) -> str:
    text = "" if allele is None or (isinstance(allele, float) and math.isnan(allele)) else str(allele)
    text = text.strip().upper()
    return "" if text in ("", "NAN", "NA", ".", "-") else text


def complement(allele: str) -> str:
    """Strand complement of a single-base allele (A<->T, C<->G); other alleles unchanged."""
    return COMPLEMENT.get(allele, allele)


def is_palindromic(a1, a2) -> bool:
    return {clean_allele(a1), clean_allele(a2)} in ({"A", "T"}, {"C", "G"})


def usable_eaf(eaf, maf_max: float = PALINDROME_MAF_MAX) -> bool:
    """An allele frequency that can tell the strand of a palindromic SNP (MAF < maf_max)."""
    try:
        value = float(eaf)
    except (TypeError, ValueError):
        return False
    return not math.isnan(value) and 0.0 <= value <= 1.0 and min(value, 1.0 - value) < maf_max


def harmonize_alleles(a1, a2, ref_a1, ref_a2, eaf=None, ref_eaf=None, maf_max: float = PALINDROME_MAF_MAX) -> tuple:
    """(sign or None, status, counted) of a trait's effect relative to ref_a1.

    `counted` is False when the strand is ambiguous or the alleles cannot be aligned, so the
    trait is left out of the concordance summary.
    """
    a1, a2, r1, r2 = (clean_allele(x) for x in (a1, a2, ref_a1, ref_a2))
    if not (a1 and a2 and r1 and r2) or a1 == a2:
        return None, STATUS_NO_ALLELES, False

    if is_palindromic(r1, r2) or is_palindromic(a1, a2):
        if {a1, a2} != {r1, r2}:
            return None, STATUS_MISMATCH, False
        label_sign = 1 if a1 == r1 else -1
        if usable_eaf(eaf, maf_max) and usable_eaf(ref_eaf, maf_max):
            # Frequency the trait's A1 should have if both files are on the same strand
            expected = float(ref_eaf) if a1 == r1 else 1.0 - float(ref_eaf)
            if (float(eaf) > 0.5) == (expected > 0.5):
                return label_sign, STATUS_PAL_ALIGNED, True
            return -label_sign, STATUS_PAL_FLIPPED, True
        return label_sign, STATUS_PAL_AMBIGUOUS, False

    if (a1, a2) == (r1, r2):
        return 1, STATUS_ALIGNED, True
    if (a1, a2) == (r2, r1):
        return -1, STATUS_FLIPPED, True
    c1, c2 = complement(a1), complement(a2)
    if len(a1) == len(a2) == 1:
        if (c1, c2) == (r1, r2):
            return 1, STATUS_STRAND_ALIGNED, True
        if (c1, c2) == (r2, r1):
            return -1, STATUS_STRAND_FLIPPED, True
    return None, STATUS_MISMATCH, False


def harmonize_effect(beta, odds_ratio, z, sign) -> tuple:
    """(harmonized BETA, OR, Z) for an allele `sign` (+1 aligned, -1 flipped): -BETA, 1/OR, -Z."""
    if sign is None:
        return np.nan, np.nan, np.nan
    h_beta = sign * beta if pd.notna(beta) else np.nan
    h_or = (odds_ratio if sign > 0 else 1.0 / odds_ratio) if pd.notna(odds_ratio) and odds_ratio > 0 else np.nan
    h_z = sign * z if pd.notna(z) else np.nan
    return h_beta, h_or, h_z


def classify_direction(value) -> str:
    """Risk (> 0), Protective (< 0) or Neutral (0) for a harmonized BETA or Z."""
    if value is None or pd.isna(value):
        return UNKNOWN
    if value > 0:
        return RISK
    if value < 0:
        return PROTECTIVE
    return NEUTRAL


def choose_reference(records: pd.DataFrame, flip: bool = False) -> dict:
    """Reference allele pair: the first trait with usable alleles (for a palindromic SNP, the
    first such trait that also has a usable EAF). `flip` swaps A1_ref and A2_ref."""
    valid = records[[bool(clean_allele(a)) and bool(clean_allele(b)) and clean_allele(a) != clean_allele(b)
                     for a, b in zip(records["A1"], records["A2"])]]
    if valid.empty:
        return {}
    first = valid.iloc[0]
    chosen = first
    if is_palindromic(first["A1"], first["A2"]):
        with_eaf = valid[valid["EAF"].map(usable_eaf)]
        if not with_eaf.empty:
            chosen = with_eaf.iloc[0]
    ref = {"trait": chosen["TRAIT"], "A1": clean_allele(chosen["A1"]), "A2": clean_allele(chosen["A2"]),
           "EAF": float(chosen["EAF"]) if pd.notna(chosen["EAF"]) else None,
           "palindromic": is_palindromic(chosen["A1"], chosen["A2"]), "flipped": bool(flip)}
    if flip:
        ref["A1"], ref["A2"] = ref["A2"], ref["A1"]
        ref["EAF"] = None if ref["EAF"] is None else 1.0 - ref["EAF"]
    return ref


def original_metric(row) -> str:
    value = row.get("REPORTED")
    if row.get("METRIC") == "BETA":
        return f"BETA = {value:.4g}"
    if row.get("METRIC") == "OR":
        return f"OR = {value:.4g}" + ("" if pd.notna(row.get("OR")) else " (invalid: OR <= 0)")
    if row.get("METRIC") == "Z":
        return f"Z = {value:.3g} (only Z reported)"
    return "none"


def harmonize_records(records: pd.DataFrame, flip: bool = False) -> tuple:
    """Harmonize one SNP's per-trait records (TRAIT + EFFECT_COLUMNS).

    Returns (reference dict, table DataFrame with TABLE_COLUMNS plus CI_LOW, CI_HIGH, COUNTED,
    EFFECT_SCALE helper columns). Direction uses the harmonized BETA, or the harmonized Z when
    the trait reports Z only.
    """
    ref = choose_reference(records, flip)
    rows = []
    for _, rec in records.iterrows():
        if not ref:
            sign, status, counted = None, STATUS_NO_ALLELES, False
        elif rec["TRAIT"] == ref["trait"]:
            sign, status, counted = (-1 if ref["flipped"] else 1), STATUS_REFERENCE, True
        else:
            sign, status, counted = harmonize_alleles(rec["A1"], rec["A2"], ref["A1"], ref["A2"],
                                                      rec["EAF"], ref["EAF"])
        h_beta, h_or, h_z = harmonize_effect(rec["BETA"], rec["OR"], rec["Z"], sign)
        effect = h_beta if pd.notna(h_beta) else h_z
        if sign is not None and pd.isna(effect):
            status, counted = f"{status}; {STATUS_NO_EFFECT}", False
        se = rec["SE"]
        rows.append({
            "Trait": rec["TRAIT"],
            "Original A1/A2": f"{clean_allele(rec['A1']) or '?'}/{clean_allele(rec['A2']) or '?'}",
            "Original metric": original_metric(rec),
            "Harmonized BETA": h_beta,
            "Harmonized OR": h_or,
            "Harmonized Z": h_z,
            "SE": se,
            "P-value": rec["P"],
            "Direction": classify_direction(effect) if sign is not None else UNKNOWN,
            "Harmonization status": status,
            "CI_LOW": h_beta - 1.96 * se if pd.notna(h_beta) and pd.notna(se) else np.nan,
            "CI_HIGH": h_beta + 1.96 * se if pd.notna(h_beta) and pd.notna(se) else np.nan,
            "COUNTED": counted,
            "Z_SOURCE": rec.get("Z_SOURCE", ""),
        })
    return ref, pd.DataFrame(rows, columns=TABLE_COLUMNS + ["CI_LOW", "CI_HIGH", "COUNTED", "Z_SOURCE"])


def concordance_summary(table: pd.DataFrame, allele: str) -> dict:
    """Direction concordance of the counted traits: kind (concordant_risk, concordant_protective,
    discordant, neutral, single, none), counts and a one-line message."""
    counted = table[table["COUNTED"] & table["Direction"].isin([RISK, PROTECTIVE, NEUTRAL])]
    n_risk = int((counted["Direction"] == RISK).sum())
    n_prot = int((counted["Direction"] == PROTECTIVE).sum())
    n_neutral = int((counted["Direction"] == NEUTRAL).sum())
    n = len(counted)
    excluded = len(table) - n
    if n == 0:
        kind, message = "none", f"No trait has a harmonizable effect for allele {allele}."
    elif n == 1:
        # One trait cannot be concordant or discordant with anything
        kind = "single"
        message = f"Only 1 trait counted: {counted['Direction'].iloc[0]} direction for allele {allele}"
    elif n_risk == n:
        kind, message = "concordant_risk", f"Concordant Risk Effect: All {n}/{n} traits show a Risk direction for allele {allele}"
    elif n_prot == n:
        kind, message = ("concordant_protective",
                         f"Concordant Protective Effect: All {n}/{n} traits show a Protective direction for allele {allele}")
    elif n_neutral == n:
        kind, message = "neutral", f"Neutral Effect: All {n}/{n} traits show no effect for allele {allele}"
    else:
        kind = "discordant"
        message = f"Discordant Effect Direction: {n_risk} traits Risk vs. {n_prot} traits Protective for allele {allele}"
        if n_neutral:
            message += f" ({n_neutral} Neutral)"
    if excluded:
        message += f" · {excluded} trait(s) not counted (strand-ambiguous, allele mismatch or no effect size)"
    return {"kind": kind, "n": n, "n_risk": n_risk, "n_protective": n_prot, "n_neutral": n_neutral,
            "n_excluded": excluded, "message": message}


# =====================================================================
# 3. Per-Trait Extraction with an Incremental Disk Cache
# =====================================================================

def file_signature(path) -> dict:
    stat = os.stat(path)
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def cache_paths(cache_dir, trait: str) -> tuple:
    base = Path(cache_dir) / trait
    return base.with_suffix(".tsv"), base.with_suffix(".json")


def _read_cache(cache_dir, trait: str, gwas_path: str) -> tuple:
    """(rows, metadata) of a trait's cache, or (empty, fresh metadata) when missing or stale."""
    tsv, meta_path = cache_paths(cache_dir, trait)
    fresh = {"version": CACHE_VERSION, "gwas_file": os.path.basename(gwas_path),
             **file_signature(gwas_path), "queried": [], "columns": None}
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        stale = any(meta.get(k) != fresh[k] for k in ("version", "gwas_file", "size", "mtime_ns"))
        if not stale and tsv.exists():
            rows = pd.read_csv(tsv, sep="\t", dtype={"SNP": str, "A1": str, "A2": str, "METRIC": str, "Z_SOURCE": str},
                               keep_default_na=False, na_values=[""])
            return rows, meta
    except (OSError, ValueError):
        pass
    return pd.DataFrame(columns=EFFECT_COLUMNS), fresh


def needs_extraction(cache_dir, trait: str, gwas_path: str, snps) -> bool:
    """True when some of `snps` have not been looked up in the trait's current GWAS file yet."""
    _, meta = _read_cache(cache_dir, trait, gwas_path)
    return not set(snps) <= set(meta["queried"])


def trait_effects(trait: str, gwas_path: str, snps, cache_dir) -> tuple:
    """Standardized rows (EFFECT_COLUMNS) of `snps` found in a trait's raw GWAS, plus the raw
    columns used. Only SNPs never looked up in this version of the file are extracted."""
    snps = {str(s).strip() for s in snps if str(s).strip()}
    rows, meta = _read_cache(cache_dir, trait, gwas_path)
    missing = snps - set(meta["queried"])
    if missing:
        df_raw = extract_matching_gwas_df(gwas_path, missing)
        columns = detect_effect_columns(df_raw.columns)
        new_rows = standardize_effects(df_raw, columns)
        rows = pd.concat([rows, new_rows], ignore_index=True) if len(rows) else new_rows
        rows = rows.drop_duplicates(subset=["SNP"], keep="first")
        meta["queried"] = sorted(set(meta["queried"]) | missing)
        meta["columns"] = columns
        tsv, meta_path = cache_paths(cache_dir, trait)
        tsv.parent.mkdir(parents=True, exist_ok=True)
        for path, write in ((tsv, lambda p: rows[EFFECT_COLUMNS].to_csv(p, sep="\t", index=False)),
                            (meta_path, lambda p: Path(p).write_text(json.dumps(meta), encoding="utf-8"))):
            tmp = f"{path}.{os.getpid()}.tmp"
            write(tmp)
            os.replace(tmp, path)
    found = rows[rows["SNP"].isin(snps)].reset_index(drop=True)
    return found[EFFECT_COLUMNS], meta.get("columns") or {}


def snp_records(snp: str, traits: list, effects_by_trait: dict) -> pd.DataFrame:
    """TRAIT + EFFECT_COLUMNS rows of one SNP, in `traits` order (traits lacking it are skipped)."""
    frames = []
    for trait in traits:
        rows = effects_by_trait.get(trait)
        if rows is None or rows.empty:
            continue
        hit = rows[rows["SNP"] == snp]
        if not hit.empty:
            frames.append(hit.head(1).assign(TRAIT=trait))
    if not frames:
        return pd.DataFrame(columns=["TRAIT"] + EFFECT_COLUMNS)
    return pd.concat(frames, ignore_index=True)[["TRAIT"] + EFFECT_COLUMNS]
