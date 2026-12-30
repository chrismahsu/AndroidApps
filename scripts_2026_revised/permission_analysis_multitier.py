"""Optimized Multi-Tier Permission Analysis (2023 vs. 2026)

Standalone, high-performance script evaluating Android permission requests across
four protection-level tiers (`normal`, `dangerous`, `signature-level`, and
`application-defined`) in addition to total permissions and individual permissions.

Inputs expected in the working directory:
  - english_apps_2023.parquet, app_perm_2023.csv, app_cat_2023.csv
  - english_apps_2026.parquet, app_perm_2026.csv, app_cat_2026.csv
  - english_apps_2026all.parquet, app_perm_2026all.csv, app_cat_2026all.csv
  - perm_lookup.csv (mapping permission ID -> permission name)
  - perm_types.csv  (mapping permission ID -> protection type:
                     normal, dangerous, signature-level, application-defined)

Run:
    python -u permission_analysis_multitier_v2.py

Outputs 12 CSV tables in `permission_analysis_multitier_results/`.
"""

from __future__ import annotations

import hashlib
import json
import time
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse, stats
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. CONFIGURATION & PROTECTION-LEVEL DEFINITIONS
# ==============================================================================
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "permission_analysis_multitier_results"
CACHE = OUT / "permission_cache"

PATHS = {
    "r23_all": ROOT / "all_app_links_2023.parquet",
    "r26_search": ROOT / "all_app_links_2026_search.parquet",
    "r26_direct": ROOT / "all_app_links_2026_direct.parquet",
    "y1_apps": ROOT / "english_apps_2023.parquet",
    "y1_perms": ROOT / "app_perm_2023.csv",
    "y1_cats": ROOT / "app_cat_2023.csv",
    "y2_search_apps": ROOT / "english_apps_2026.parquet",
    "y2_search_perms": ROOT / "app_perm_2026.csv",
    "y2_search_cats": ROOT / "app_cat_2026.csv",
    "y2_all_apps": ROOT / "english_apps_2026all.parquet",
    "y2_all_perms": ROOT / "app_perm_2026all.csv",
    "y2_all_cats": ROOT / "app_cat_2026all.csv",
    "perm_lookup": ROOT / "perm_lookup.csv",   # ID -> permission name
    "perm_types": ROOT / "perm_types.csv",     # ID -> permission protection type
}

# Column names in perm_lookup.csv
LOOKUP_ID_COL = "id"
LOOKUP_NAME_COL = "name"

# Column names in perm_types.csv
TYPE_ID_COL = "id"
TYPE_VAL_COL = "type"

# Canonical protection-level tiers (order controls output table ordering)
PROTECTION_TIERS = [
    ("normal", "normal"),
    ("dangerous", "dangerous"),
    ("signature-level", "signature"),
    ("application-defined", "app_defined"),
]

# Normalization map so slight spelling/casing variations in perm_types.csv map cleanly
TYPE_NORMALIZATION = {
    "normal": "normal",
    "dangerous": "dangerous",
    "signature": "signature-level",
    "signature-level": "signature-level",
    "signature_level": "signature-level",
    "application-defined": "application-defined",
    "application_defined": "application-defined",
    "app-defined": "application-defined",
    "custom": "application-defined",
}

# Aggregate count and binary-prevalence metrics evaluated across all analyses
AGGREGATE_METRICS = [
    "total_perms",
    "has_any_perm",
    "normal_perms",
    "has_normal_perm",
    "dangerous_perms",
    "has_dangerous_perm",
    "signature_perms",
    "has_signature_perm",
    "app_defined_perms",
    "has_app_defined_perm",
]

# Inference & Performance Settings
BOOTSTRAP_REPS = 5000
PROGRESS_EVERY = 250
BATCH_SIZE = 32
SEED = 20261212
RUN_INFERENCE = True
INDIVIDUAL_PERMISSIONS = True
FORCE_RELOAD = False


def log(*args) -> None:
    """Print timestamped progress logs with immediate stdout flushing."""
    print(time.strftime("%H:%M:%S"), *args, flush=True)


# ==============================================================================
# 2. DATA LOADING, TYPE MAPPING & PARQUET CACHING
# ==============================================================================
def load_perm_lookup_and_types(
    lookup_path: Path,
    types_path: Path,
    lookup_id_col: str,
    lookup_name_col: str,
    type_id_col: str,
    type_val_col: str,
) -> tuple[dict[int, str], dict[str, set[str]], dict[str, str]]:
    """
    Load permission ID->name and ID->protection-type mappings.

    When multiple numeric permission IDs map to the same normalized permission name,
    the highest-risk tier is assigned deterministically using the precedence:
        dangerous > signature-level > application-defined > normal.
    """
    df_name = pd.read_csv(lookup_path).dropna(subset=[lookup_id_col, lookup_name_col])
    id_to_name = dict(
        zip(
            df_name[lookup_id_col].astype(int),
            df_name[lookup_name_col].astype(str).str.strip(),
        )
    )

    df_type = pd.read_csv(types_path).dropna(subset=[type_id_col, type_val_col])
    raw_types = df_type[type_val_col].astype(str).str.strip().str.lower()
    mapped_types = raw_types.map(TYPE_NORMALIZATION)

    unrecognized = sorted(set(raw_types[mapped_types.isna()]))
    if unrecognized:
        raise ValueError(
            f"Unrecognized permission types in {types_path.name}: {unrecognized}. "
            f"Expected one of: {sorted(set(TYPE_NORMALIZATION.values()))}"
        )

    id_to_type = dict(zip(df_type[type_id_col].astype(int), mapped_types))

    # Resolve name -> protection tier with strict precedence if IDs share a name
    tier_priority = {
        "dangerous": 4,
        "signature-level": 3,
        "application-defined": 2,
        "normal": 1,
    }
    name_to_type: dict[str, str] = {}
    unmapped_type_ids = 0

    for pid, pname in id_to_name.items():
        ptype = id_to_type.get(pid)
        if ptype is None:
            unmapped_type_ids += 1
            continue
        prev = name_to_type.get(pname)
        if prev is None or tier_priority[ptype] > tier_priority[prev]:
            name_to_type[pname] = ptype

    # Default any permission ID present in perm_lookup.csv but missing from perm_types.csv
    for pname in set(id_to_name.values()):
        name_to_type.setdefault(pname, "application-defined")

    tier_name_sets: dict[str, set[str]] = {
        raw_label: {pname for pname, ptype in name_to_type.items() if ptype == raw_label}
        for raw_label, _ in PROTECTION_TIERS
    }

    log(
        f"Loaded {len(id_to_name)} permission IDs -> "
        f"{len(set(id_to_name.values()))} unique permission names."
    )
    if unmapped_type_ids:
        log(
            f"WARNING: {unmapped_type_ids} permission IDs in {lookup_path.name} were absent "
            f"from {types_path.name} and defaulted to 'application-defined'."
        )
    for raw_label, _ in PROTECTION_TIERS:
        log(f"  Tier '{raw_label}': {len(tier_name_sets[raw_label])} unique permission names")

    return id_to_name, tier_name_sets, name_to_type


def load_snapshot_with_perms(
    parquet_path: Path,
    perm_csv_path: Path,
    id_to_name: dict[int, str],
    tier_name_sets: dict[str, set[str]],
) -> pd.DataFrame:
    """
    Load master app list (preserving 0-permission apps), deduplicate requested
    permissions by canonical name, and compute total and tier-specific counts.
    """
    df_apps = (
        pd.read_parquet(parquet_path)
        .drop_duplicates("app_link")[["app_link"]]
        .copy()
    )
    df_apps["app_link"] = df_apps["app_link"].astype(str)

    df_p = pd.read_csv(perm_csv_path, usecols=["app_link", "permission"]).dropna()
    df_p["perm_name"] = pd.to_numeric(df_p["permission"], errors="coerce").map(id_to_name)
    df_p["app_link"] = df_p["app_link"].astype(str)
    df_p = df_p.dropna(subset=["perm_name"]).drop_duplicates(["app_link", "perm_name"])
    df_p = df_p[df_p["app_link"].isin(df_apps["app_link"])]

    perm_sets = df_p.groupby("app_link")["perm_name"].apply(set).rename("perm_set")
    df_merged = df_apps.merge(perm_sets, on="app_link", how="left")
    df_merged["perm_set"] = df_merged["perm_set"].apply(
        lambda x: x if isinstance(x, set) else set()
    )

    # Overall counts
    df_merged["total_perms"] = df_merged["perm_set"].str.len().astype(np.int32)
    df_merged["has_any_perm"] = (df_merged["total_perms"] > 0).astype(np.int32)

    # Tier-specific counts and binary indicators
    for raw_label, col_prefix in PROTECTION_TIERS:
        tier_set = tier_name_sets[raw_label]
        count_col = f"{col_prefix}_perms"
        has_col = f"has_{col_prefix}_perm"
        df_merged[count_col] = df_merged["perm_set"].apply(
            lambda s: len(s & tier_set)
        ).astype(np.int32)
        df_merged[has_col] = (df_merged[count_col] > 0).astype(np.int32)

    return df_merged


def cache_snapshot(
    apps_path: Path,
    perms_path: Path,
    id_to_name: dict[int, str],
    tier_name_sets: dict[str, set[str]],
) -> pd.DataFrame:
    """Cache deduplicated permission sets and tier counts to Parquet for fast reruns."""
    CACHE.mkdir(parents=True, exist_ok=True)
    sig_payload = [
        f"{apps_path.resolve()}:{apps_path.stat().st_mtime_ns}",
        f"{perms_path.resolve()}:{perms_path.stat().st_mtime_ns}",
        f"{PATHS['perm_lookup'].resolve()}:{PATHS['perm_lookup'].stat().st_mtime_ns}",
        f"{PATHS['perm_types'].resolve()}:{PATHS['perm_types'].stat().st_mtime_ns}",
        "multitier_v1",
    ]
    digest = hashlib.sha256(json.dumps(sig_payload, sort_keys=True).encode()).hexdigest()[:18]
    cache_path = CACHE / f"permission_multitier_{digest}.parquet"

    if cache_path.exists() and not FORCE_RELOAD:
        log("Loading cached multi-tier permission snapshot:", cache_path.name)
        d = pd.read_parquet(cache_path)
        d["perm_set"] = d["perm_set"].map(set)
        return d

    log("Loading and deduplicating multi-tier permissions:", perms_path.name)
    d = load_snapshot_with_perms(apps_path, perms_path, id_to_name, tier_name_sets)
    d = d.drop_duplicates("app_link").copy()
    d["app_link"] = d["app_link"].astype(str)

    to_cache = d.copy()
    to_cache["perm_set"] = to_cache["perm_set"].map(sorted)
    to_cache.to_parquet(cache_path, index=False)
    return d


def clean_memberships(memberships: pd.DataFrame, ids: set[str], na_id: int) -> pd.DataFrame:
    """Deduplicate app-to-category links and assign uncategorized apps to `na_id`."""
    d = memberships[["app_link", "category"]].dropna(subset=["app_link"]).copy()
    d["app_link"] = d["app_link"].astype(str)
    d = d[d.app_link.isin(ids)]
    d["category"] = pd.to_numeric(d.category, errors="coerce").fillna(na_id).astype(int)
    d = d.drop_duplicates(["app_link", "category"])

    missing = set(ids) - set(d.app_link)
    if missing:
        d = pd.concat(
            [d, pd.DataFrame({"app_link": list(missing), "category": na_id})],
            ignore_index=True,
        )
    return d.drop_duplicates(["app_link", "category"])


# ==============================================================================
# 3. STATISTICAL, BOOTSTRAP & DECOMPOSITION HELPERS
# ==============================================================================
def align(a: pd.DataFrame, b: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Partition indices of snapshots `a` and `b` into shared (paired) and unique subsets."""
    ai = pd.Index(a.app_link)
    bi = pd.Index(b.app_link)
    shared = ai.intersection(bi, sort=False)
    return (
        ai.get_indexer(shared),
        bi.get_indexer(shared),
        np.flatnonzero(~ai.isin(shared)),
        np.flatnonzero(~bi.isin(shared)),
    )


def sample_indices(
    groups: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw one partially paired bootstrap replicate preserving shared ID pairing."""
    pa, pb, ua, ub = groups
    n = len(pa)
    k = rng.integers(n, size=n) if n else np.empty(0, dtype=int)
    ia = np.r_[
        pa[k], ua[rng.integers(len(ua), size=len(ua))] if len(ua) else []
    ].astype(int)
    ib = np.r_[
        pb[k], ub[rng.integers(len(ub), size=len(ub))] if len(ub) else []
    ].astype(int)
    return ia, ib


def ci(draws: np.ndarray) -> tuple[float, float]:
    """Compute 95% percentile bootstrap confidence interval."""
    z = np.asarray(draws, dtype=float)
    z = z[np.isfinite(z)]
    return tuple(np.quantile(z, [0.025, 0.975])) if len(z) else (np.nan, np.nan)


def mean_summary(v: np.ndarray, prefix: str) -> dict[str, float | int]:
    """Return sample size, mean, median, IQR (Q1/Q3), and zero-inflation percentage."""
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if not len(v):
        return {f"{prefix}_n": 0, f"{prefix}_mean": np.nan, f"{prefix}_median": np.nan}
    return {
        f"{prefix}_n": len(v),
        f"{prefix}_mean": float(v.mean()),
        f"{prefix}_median": float(np.median(v)),
        f"{prefix}_q1": float(np.quantile(v, 0.25)),
        f"{prefix}_q3": float(np.quantile(v, 0.75)),
        f"{prefix}_zero_pct": float(100 * np.mean(v == 0)),
    }


def bootstrap_means(
    a: pd.DataFrame, b: pd.DataFrame, cols: list[str], rng: np.random.Generator
) -> np.ndarray:
    """Vectorized partially paired bootstrap across multiple metric columns simultaneously."""
    xa = a[cols].to_numpy(float)
    xb = b[cols].to_numpy(float)
    groups = align(a, b)
    draws = np.empty((BOOTSTRAP_REPS, len(cols)))
    for start in range(0, BOOTSTRAP_REPS, BATCH_SIZE):
        for k in range(start, min(start + BATCH_SIZE, BOOTSTRAP_REPS)):
            ia, ib = sample_indices(groups, rng)
            draws[k] = np.mean(xb[ib], axis=0) - np.mean(xa[ia], axis=0)
    return np.quantile(draws, [0.025, 0.975], axis=0)


def snapshot(
    a: pd.DataFrame, b: pd.DataFrame, cols: list[str], rng: np.random.Generator
) -> list[dict]:
    """Compare cross-sectional means between 2023 (`a`) and 2026 (`b`) snapshots."""
    bounds = bootstrap_means(a, b, cols, rng) if RUN_INFERENCE else None
    rows = []
    for j, col in enumerate(cols):
        x = a[col].to_numpy(float)
        y = b[col].to_numpy(float)
        rows.append(
            {
                "metric": col,
                **mean_summary(x, "y2023"),
                **mean_summary(y, "y2026"),
                "difference_2026_minus_2023": float(y.mean() - x.mean()),
                "ci_low": float(bounds[0, j]) if bounds is not None else np.nan,
                "ci_high": float(bounds[1, j]) if bounds is not None else np.nan,
            }
        )
    return rows


def paired(
    a: pd.DataFrame,
    b: pd.DataFrame,
    cols: list[str],
    rng: np.random.Generator,
    cohort: str,
) -> tuple[list[dict], pd.DataFrame]:
    """Compute within-app longitudinal change (2026 minus 2023) for matched cohorts."""
    z = a[["app_link"] + cols].merge(
        b[["app_link"] + cols], on="app_link", suffixes=("_23", "_26"), validate="one_to_one"
    )
    if z.empty:
        return [], pd.DataFrame(columns=cols)
    d = z[[c + "_26" for c in cols]].to_numpy(float) - z[[c + "_23" for c in cols]].to_numpy(float)

    bounds = None
    if RUN_INFERENCE:
        draws = np.empty((BOOTSTRAP_REPS, len(cols)))
        for k in range(BOOTSTRAP_REPS):
            draws[k] = d[rng.integers(len(d), size=len(d))].mean(axis=0)
        bounds = np.quantile(draws, [0.025, 0.975], axis=0)

    rows = []
    for j, col in enumerate(cols):
        v = d[:, j]
        nz = v[v != 0]
        row = {
            "cohort": cohort,
            "metric": col,
            **mean_summary(v, "change"),
            "pct_increase": 100 * np.mean(v > 0),
            "pct_decrease": 100 * np.mean(v < 0),
            "pct_unchanged": 100 * np.mean(v == 0),
            "ci_low": float(bounds[0, j]) if bounds is not None else np.nan,
            "ci_high": float(bounds[1, j]) if bounds is not None else np.nan,
        }
        if RUN_INFERENCE:
            row["sign_p_raw"] = (
                float(stats.binomtest(int((nz > 0).sum()), len(nz)).pvalue)
                if len(nz)
                else 1.0
            )
            try:
                row["wilcoxon_p_raw"] = (
                    float(stats.wilcoxon(v, zero_method="wilcox").pvalue)
                    if len(nz)
                    else 1.0
                )
            except ValueError:
                row["wilcoxon_p_raw"] = np.nan
        rows.append(row)
    return rows, pd.DataFrame(d, columns=cols)


def paired_permission_transitions(
    a: pd.DataFrame,
    b: pd.DataFrame,
    names: list[str],
    name_to_type: dict[str, str],
) -> list[dict]:
    """Compute paired 2x2 permission transitions (gained vs. lost) with exact McNemar test."""
    m = a[["app_link", "perm_set"]].merge(
        b[["app_link", "perm_set"]], on="app_link", suffixes=("_23", "_26")
    )
    rows = []
    for name in names:
        old = m.perm_set_23.map(lambda s: name in s).to_numpy(bool)
        new = m.perm_set_26.map(lambda s: name in s).to_numpy(bool)
        gained = int(np.sum(~old & new))
        lost = int(np.sum(old & ~new))
        p = (
            float(stats.binomtest(gained, gained + lost, 0.5).pvalue)
            if (gained + lost) and RUN_INFERENCE
            else (1.0 if RUN_INFERENCE else np.nan)
        )
        rows.append(
            {
                "permission": name,
                "protection_type": name_to_type.get(name, "unknown"),
                "n_paired": len(m),
                "none_to_none": int(np.sum(~old & ~new)),
                "gained": gained,
                "lost": lost,
                "both_years": int(np.sum(old & new)),
                "prevalence_change_pp": float(100 * (new.mean() - old.mean()))
                if len(m)
                else np.nan,
                "mcnemar_exact_p_raw": p,
            }
        )
    return rows


def paired_set_changes(
    a: pd.DataFrame,
    b: pd.DataFrame,
    tier_name_sets: dict[str, set[str]],
) -> pd.DataFrame:
    """
    Compute per-app permission-set edit metrics (changed, added, removed, churn,
    Jaccard distance) overall and broken down by protection-level tier.
    """
    m = a[["app_link", "perm_set"]].merge(
        b[["app_link", "perm_set"]], on="app_link", suffixes=("_23", "_26")
    )

    records = []
    for s, t in zip(m.perm_set_23, m.perm_set_26):
        rec = {
            "changed": int(s != t),
            "added": len(t - s),
            "removed": len(s - t),
            "churn": len(s ^ t),
            "jaccard_distance": 1.0 - len(s & t) / len(s | t) if (s | t) else 0.0,
        }
        for raw_label, col_prefix in PROTECTION_TIERS:
            tset = tier_name_sets[raw_label]
            s_tier = s & tset
            t_tier = t & tset
            rec[f"{col_prefix}_changed"] = int(s_tier != t_tier)
            rec[f"{col_prefix}_added"] = len(t_tier - s_tier)
            rec[f"{col_prefix}_removed"] = len(s_tier - t_tier)
            rec[f"{col_prefix}_churn"] = len(s_tier ^ t_tier)
        records.append(rec)

    z = pd.DataFrame(records)
    z.insert(0, "app_link", m.app_link.to_numpy())
    return z


def binary_change_rate(
    s: pd.DataFrame, f: pd.DataFrame, col: str = "changed", label: str = "all"
) -> dict:
    """Compare binary permission-set modification rates between Survivors and Faded apps."""
    x = s[col].to_numpy(int)
    y = f[col].to_numpy(int)
    a, b = int(x.sum()), int(len(x) - x.sum())
    c, d = int(y.sum()), int(len(y) - y.sum())
    table = np.array([[a, b], [c, d]])
    out = {
        "permission_tier": label,
        "survivor_n": len(x),
        "faded_n": len(y),
        "survivor_change_pct": 100 * x.mean(),
        "faded_change_pct": 100 * y.mean(),
        "change_difference_pp": 100 * (x.mean() - y.mean()),
    }
    if RUN_INFERENCE:
        expected = stats.contingency.expected_freq(table)
        if (expected < 5).any():
            out["test"] = "fisher_exact"
            out["p_raw"] = float(stats.fisher_exact(table).pvalue)
        else:
            out["test"] = "pearson_chi_square"
            out["p_raw"] = float(stats.chi2_contingency(table, correction=False).pvalue)
        aa, bb, cc, dd = table.ravel().astype(float) + 0.5
        logor = np.log(aa * dd / (bb * cc))
        se = np.sqrt(1 / aa + 1 / bb + 1 / cc + 1 / dd)
        out["odds_ratio_survivor_vs_faded"] = float(np.exp(logor))
        out["or_ci_low"] = float(np.exp(logor - 1.96 * se))
        out["or_ci_high"] = float(np.exp(logor + 1.96 * se))
    return out


def fractional_standardization(
    a: pd.DataFrame,
    b: pd.DataFrame,
    ma: pd.DataFrame,
    mb: pd.DataFrame,
    cols: list[str],
    rng: np.random.Generator,
) -> list[dict]:
    """
    Sparse-matrix category standardization holding category composition fixed
    (at 2023 baseline fractional weights and equal category weights).
    """
    cats = sorted(set(ma.category) & set(mb.category))
    if not cats:
        return []

    def weight_matrix(apps: pd.DataFrame, mem: pd.DataFrame) -> sparse.csr_matrix:
        idx = {v: i for i, v in enumerate(apps.app_link)}
        cat_idx = {v: i for i, v in enumerate(cats)}
        sizes = mem.groupby("app_link").size().to_dict()
        rr, cc, vv = [], [], []
        for app, category in mem.itertuples(index=False, name=None):
            if category in cat_idx:
                rr.append(idx[app])
                cc.append(cat_idx[category])
                vv.append(1.0 / sizes[app])
        return sparse.csr_matrix(
            (vv, (rr, cc)), shape=(len(apps), len(cats)), dtype=np.float64
        )

    wa = weight_matrix(a, ma)
    wb = weight_matrix(b, mb)
    baseline = np.asarray(wa.sum(axis=0)).ravel() / len(a)
    excluded = 1.0 - float(baseline.sum())
    if baseline.sum() <= 0:
        return []
    baseline /= baseline.sum()
    equal = np.ones(len(cats)) / len(cats)

    xa = a[cols].to_numpy(dtype=np.float64)
    xb = b[cols].to_numpy(dtype=np.float64)

    def differences(ca: np.ndarray, cb: np.ndarray) -> np.ndarray:
        va = wa.T @ (xa * ca[:, None])
        vb = wb.T @ (xb * cb[:, None])
        da = np.asarray(wa.T @ ca).ravel()
        db = np.asarray(wb.T @ cb).ravel()
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.asarray(vb / db[:, None] - va / da[:, None])

    observed = differences(np.ones(len(a)), np.ones(len(b)))
    draws = np.full((BOOTSTRAP_REPS, 2, len(cols)), np.nan)

    if RUN_INFERENCE:
        g = align(a, b)
        for k in range(BOOTSTRAP_REPS):
            ia, ib = sample_indices(g, rng)
            ca = np.bincount(ia, minlength=len(a)).astype(np.float64)
            cb = np.bincount(ib, minlength=len(b)).astype(np.float64)
            d = differences(ca, cb)
            for j in range(len(cols)):
                ok = np.isfinite(d[:, j])
                if ok.any():
                    w0 = baseline[ok]
                    w1 = equal[ok]
                    draws[k, 0, j] = w0 @ d[ok, j] / w0.sum()
                    draws[k, 1, j] = w1 @ d[ok, j] / w1.sum()
            if (k + 1) % PROGRESS_EVERY == 0:
                log("  fractional standardization", k + 1, "/", BOOTSTRAP_REPS)

    rows = []
    for ix, (label, w) in enumerate(
        [("baseline_fractional_2023", baseline), ("equal_category", equal)]
    ):
        for j, col in enumerate(cols):
            ok = np.isfinite(observed[:, j])
            point = (
                float(w[ok] @ observed[ok, j] / w[ok].sum()) if ok.any() else np.nan
            )
            valid = draws[:, ix, j]
            valid = valid[np.isfinite(valid)]
            low, high = ci(valid)
            crude = float(xb[:, j].mean() - xa[:, j].mean())
            rows.append(
                {
                    "metric": col,
                    "weighting": label,
                    "categories_common": len(cats),
                    "excluded_baseline_fractional_share": excluded,
                    "metric_excluded_baseline_share": float(1.0 - baseline[ok].sum())
                    if ok.any()
                    else 1.0,
                    "observed_difference": crude,
                    "standardized_difference": point,
                    "observed_minus_standardized": crude - point,
                    "ci_low": low,
                    "ci_high": high,
                    "valid_bootstrap_replicates": len(valid),
                }
            )
    return rows


def adjust(df: pd.DataFrame, raw: str, by: str | None = None) -> pd.DataFrame:
    """Apply Benjamini-Hochberg FDR correction to raw p-value columns."""
    if raw not in df:
        return df
    target = raw.replace("_raw", "_fdr")
    df[target] = np.nan
    groups = [df.index] if by is None else [v.index for _, v in df.groupby(by)]
    for ids in groups:
        p = pd.to_numeric(df.loc[ids, raw], errors="coerce")
        ok = np.isfinite(p)
        if ok.any():
            df.loc[p.index[ok], target] = multipletests(p[ok], method="fdr_bh")[1]
    return df


def save(rows: list[dict], name: str, corrections: tuple = ()) -> None:
    """Apply optional FDR corrections and export rows to CSV inside OUT."""
    df = pd.DataFrame(rows)
    for raw, by in corrections:
        df = adjust(df, raw, by)
    df.to_csv(OUT / name, index=False)
    log("SAVED", name, len(df), "rows")


def compare_groups(
    groups: dict[str, pd.DataFrame], cols: list[str]
) -> tuple[list[dict], list[dict]]:
    """Run omnibus Kruskal-Wallis and pairwise Mann-Whitney U tests across cohorts."""
    omnibus = []
    pairs = []
    for col in cols:
        v = {k: np.asarray(g[col], dtype=float) for k, g in groups.items()}
        nonempty = [x for x in v.values() if len(x)]
        try:
            p = (
                float(stats.kruskal(*nonempty).pvalue)
                if RUN_INFERENCE and len(nonempty) >= 2
                else np.nan
            )
        except ValueError:
            p = np.nan
        omnibus.append(
            {
                "metric": col,
                "kruskal_p_raw": p,
                **{f"n_{k}": len(x) for k, x in v.items()},
            }
        )
        for ga, gb in combinations(groups, 2):
            x, y = v[ga], v[gb]
            if RUN_INFERENCE and len(x) and len(y):
                u, p = stats.mannwhitneyu(x, y, alternative="two-sided")
                r = 2 * u / (len(x) * len(y)) - 1
            else:
                p, r = np.nan, np.nan
            pairs.append(
                {
                    "metric": col,
                    "group_a": ga,
                    "group_b": gb,
                    **mean_summary(x, "a"),
                    **mean_summary(y, "b"),
                    "mean_difference_a_minus_b": float(x.mean() - y.mean())
                    if len(x) and len(y)
                    else np.nan,
                    "mwu_p_raw": p,
                    "rank_biserial": r,
                }
            )
    return omnibus, pairs


# Alias in case external callers reference `group_comparison`
group_comparison = compare_groups


# ==============================================================================
# 4. MAIN EXECUTION PIPELINE
# ==============================================================================
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    # 1. Load permission ID->name and ID->protection-type mappings
    lookup, tier_name_sets, name_to_type = load_perm_lookup_and_types(
        PATHS["perm_lookup"],
        PATHS["perm_types"],
        LOOKUP_ID_COL,
        LOOKUP_NAME_COL,
        TYPE_ID_COL,
        TYPE_VAL_COL,
    )

    # 2. Load/cache app snapshots with multi-tier permission counts
    a = cache_snapshot(PATHS["y1_apps"], PATHS["y1_perms"], lookup, tier_name_sets)
    b = cache_snapshot(
        PATHS["y2_search_apps"], PATHS["y2_search_perms"], lookup, tier_name_sets
    )
    all26 = cache_snapshot(
        PATHS["y2_all_apps"], PATHS["y2_all_perms"], lookup, tier_name_sets
    )
    ids_r23 = set(
        pd.read_parquet(PATHS["r23_all"])["app_link"].dropna().astype(str).unique()
    )

    # 3. Clean category memberships (highest category ID = N/A)
    catfiles = [PATHS[k] for k in ("y1_cats", "y2_search_cats", "y2_all_cats")]
    raw = [pd.read_csv(p) for p in catfiles]
    cat_ids = pd.concat([pd.to_numeric(d.category, errors="coerce") for d in raw]).dropna()
    na_id = int(cat_ids.max()) if len(cat_ids) else 0
    log("Assigning N/A category ID =", na_id)

    ma = clean_memberships(raw[0], set(a.app_link), na_id)
    mb = clean_memberships(raw[1], set(b.app_link), na_id)

    # 4. Define longitudinal cohorts
    ids_a = set(a.app_link)
    ids_b = set(b.app_link)
    ids_all = set(all26.app_link)
    ids_r26_all = (
        set(pd.read_parquet(PATHS["r26_search"])["app_link"].dropna().astype(str))
        | set(pd.read_parquet(PATHS["r26_direct"])["app_link"].dropna().astype(str))
    )
    cohorts = {
        "Survivor": ids_a & ids_b,                  # n = 54,959
        "Faded": (ids_a & ids_all) - ids_b,         # n = 51,300
        #"Not_retrievable": ids_a - ids_all,         # n = 107,156
        "Not_retrievable": ids_a - ids_r26_all,     # n = 107,025
    }

    true_new_2026 = ids_b - ids_r23                         # n = 122,735
    localized_search = (ids_b - ids_a) & ids_r23            # n = 88
    localized_direct = (ids_all - ids_b - ids_a) & ids_r23  # n = 105
    unmatched_direct = (ids_all - ids_b - ids_a) - ids_r23  # n = 40

    save(
        [{"cohort": k, "n_apps": len(v)} for k, v in cohorts.items()]
        + [
            {"cohort": "New_2026", "n_apps": len(true_new_2026)},
            {"cohort": "Localized_to_EN_Search", "n_apps": len(localized_search)},
            {"cohort": "Localized_to_EN_DirectLookup", "n_apps": len(localized_direct)},
            {"cohort": "Unmatched_DirectLookup", "n_apps": len(unmatched_direct)},
        ],
        "cohort_counts.csv",
    )

    # Export summary stats for True New 2026 (n = 122,735) for Table 14 Panel A
    new26 = b[b.app_link.isin(true_new_2026)].reset_index(drop=True)
    save(
        [
            {"cohort": "New_2026", "metric": col, **mean_summary(new26[col].to_numpy(float), "y2026")}
            for col in AGGREGATE_METRICS
        ],
        "results_1b_new2026_summary.csv",
    )

    # 5. Overall snapshot comparisons across all protection tiers
    log("START overall aggregate & multi-tier permission comparisons")
    save(snapshot(a, b, AGGREGATE_METRICS, rng), "results_1_snapshot_counts.csv")

    # 6. Individual permission prevalence (tagged with protection_type)
    names = sorted(set().union(*a.perm_set, *b.perm_set, *all26.perm_set))
    if INDIVIDUAL_PERMISSIONS:
        log("START individual permission prevalence:", len(names))

        def indicators(frame: pd.DataFrame) -> pd.DataFrame:
            sets = frame.perm_set.tolist()
            name_index = {n: i for i, n in enumerate(names)}
            matrix = np.zeros((len(frame), len(names)), dtype=np.float32)
            for i, ps in enumerate(sets):
                for name in ps:
                    if name in name_index:
                        matrix[i, name_index[name]] = 1
            return pd.concat(
                [
                    frame[["app_link"]].reset_index(drop=True),
                    pd.DataFrame(matrix, columns=["PERM__" + n for n in names]),
                ],
                axis=1,
            )

        aa = indicators(a)
        bb = indicators(b)
        prevalence = snapshot(aa, bb, ["PERM__" + n for n in names], rng)
        for row, name in zip(prevalence, names):
            row["permission"] = name
            row["protection_type"] = name_to_type.get(name, "unknown")
        save(prevalence, "results_2_permission_prevalence.csv")

    # 7. Within-app longitudinal comparisons across cohorts & tiers
    s23 = a[a.app_link.isin(cohorts["Survivor"])].reset_index(drop=True)
    s26 = b[b.app_link.isin(cohorts["Survivor"])].reset_index(drop=True)
    f23 = a[a.app_link.isin(cohorts["Faded"])].reset_index(drop=True)
    f26 = all26[all26.app_link.isin(cohorts["Faded"])].reset_index(drop=True)

    rows = []
    changes = {}
    for label, x, y in [("Survivor", s23, s26), ("Faded", f23, f26)]:
        rr, dd = paired(x, y, AGGREGATE_METRICS, rng, label)
        rows += rr
        changes[label] = dd
    save(rows, "results_3_within_app.csv", [("sign_p_raw", "cohort"), ("wilcoxon_p_raw", "cohort")])

    # 8. Paired individual permission transitions (tagged with protection_type)
    if INDIVIDUAL_PERMISSIONS:
        transitions = []
        for label, x, y in [("Survivor", s23, s26), ("Faded", f23, f26)]:
            if len(x) and len(y):
                transitions += [
                    {"cohort": label, **r}
                    for r in paired_permission_transitions(x, y, names, name_to_type)
                ]
        save(
            transitions,
            "results_4_paired_permission_transitions.csv",
            [("mcnemar_exact_p_raw", "cohort")],
        )

    # 9. Category-level snapshot comparisons across tiers
    log("START category comparisons")
    ea = ma.merge(a, on="app_link", validate="many_to_one")
    eb = mb.merge(b, on="app_link", validate="many_to_one")
    categories = []
    for category in sorted(set(ma.category) & set(mb.category)):
        x = ea[ea.category == category].reset_index(drop=True)
        y = eb[eb.category == category].reset_index(drop=True)
        categories.extend([{"category": category, **r} for r in snapshot(x, y, AGGREGATE_METRICS, rng)])
    save(categories, "results_5_categories.csv")

    # 10. Fractional category standardization across tiers
    log("START fractional category standardization")
    save(
        fractional_standardization(a, b, ma, mb, AGGREGATE_METRICS, rng),
        "results_6_fractional_standardization.csv",
    )

    # 11. Baseline cohort comparisons & longitudinal set-change depth across tiers
    baseline = {k: a[a.app_link.isin(v)] for k, v in cohorts.items()}
    omnibus, pairs = compare_groups(baseline, AGGREGATE_METRICS)
    save(omnibus, "results_7_baseline_omnibus.csv", [("kruskal_p_raw", None)])
    save(pairs, "results_8_baseline_pairwise.csv", [("mwu_p_raw", None)])

    if len(s23) and len(f23):
        sets_s = paired_set_changes(s23, s26, tier_name_sets)
        sets_f = paired_set_changes(f23, f26, tier_name_sets)

        rate_rows = [binary_change_rate(sets_s, sets_f, col="changed", label="all")]
        for raw_label, col_prefix in PROTECTION_TIERS:
            rate_rows.append(
                binary_change_rate(
                    sets_s, sets_f, col=f"{col_prefix}_changed", label=raw_label
                )
            )
        save(rate_rows, "results_9_set_change_rates.csv", [("p_raw", None)])

        depth_cols = ["added", "removed", "churn", "jaccard_distance"] + [
            f"{col_prefix}_{stat}"
            for _, col_prefix in PROTECTION_TIERS
            for stat in ("added", "removed", "churn")
        ]
        _, depth = compare_groups({"Survivor": sets_s, "Faded": sets_f}, depth_cols)
        save(depth, "results_10_set_change_depth.csv", [("mwu_p_raw", None)])

    _, comp = compare_groups(changes, AGGREGATE_METRICS)
    save(comp, "results_11_between_cohort_count_changes.csv", [("mwu_p_raw", None)])
    log("DONE", OUT)


if __name__ == "__main__":
    main()
