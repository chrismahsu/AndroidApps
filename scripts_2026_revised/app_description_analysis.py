"""
Longitudinal & Cross-Sectional App Description Analysis (2023 vs. 2026)

This standalone script loads 2023 and 2026 app datasets (both search-based
and direct-lookup collections), extracts lexical and thematic text features,
and performs finite-snapshot comparisons, paired longitudinal analyses,
category-stratified analyses, and fractional category standardization.

All outputs are saved as CSV files inside `description_analysis_results/`.
"""

import re
import time
import warnings
from datetime import datetime
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

START_TIME = time.perf_counter()


def log(msg):
    """Print message with wall-clock timestamp and cumulative elapsed time."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    elapsed = time.perf_counter() - START_TIME
    hrs, rem = divmod(elapsed, 3600)
    mins, secs = divmod(rem, 60)
    print(f"[{now} | +{int(hrs):02d}:{int(mins):02d}:{secs:05.2f}] {msg}", flush=True)


# ==============================================================================
# 1. CONFIGURATION & KEYWORD DICTIONARIES
# ==============================================================================
PATHS = {
    "r23_all": "all_app_links_2023.parquet",
    "r26_search": "all_app_links_2026_search.parquet",
    "r26_direct": "all_app_links_2026_direct.parquet",
    "y1_apps": "english_apps_2023.parquet",
    "y1_cats": "app_cat_2023.csv",
    "y2_search_apps": "english_apps_2026.parquet",
    "y2_search_cats": "app_cat_2026.csv",
    "y2_all_apps": "english_apps_2026all.parquet",
    "y2_all_cats": "app_cat_2026all.csv",
}

OUTPUT_DIR = Path("description_analysis_results")

# Analysis & Inference Settings
SEED = 20261212
MATTR_WINDOW = 50              # Standard 50-word sliding window (Covington & McFall, 2010)
BOOTSTRAP_REPS = 5000          # Set to 100 for quick testing; 5000+ for final paper results
BOOTSTRAP_BATCH_SIZE = 50      # Keeps peak RAM under ~3.5 GB while maintaining vectorized speed
RUN_INFERENCE = True           # Whether to compute bootstrap CIs and hypothesis tests
INCLUDE_KEYWORD_LEVEL = True   # Set True to include individual keyword columns alongside themes

# Thematic Keyword Dictionaries (case-insensitive whole-word/phrase matching)
THEMES = {
    "AI": [
        "ai",
        "artificial intelligence",
        "machine learning",
        "chatbot",
        "neural network",
        "neural networks",
        "generative ai",
        "large language model",
        "chatgpt",
        "natural language processing",
        "ai-powered",
        "computer vision",
        "voice recognition",
        "speech recognition",
        "facial recognition",
        "image recognition",
        "object recognition",
        "ocr",
        "optical character recognition",
        "text recognition",
        "handwriting recognition",
        "image-to-text",
        "image to text",
        "photo-to-text",
    ],
    "Privacy_Security": [
        "privacy",
        "encrypted",
        "encryption",
        "data protection",
        "personal data",
        "privacy policy",
        "privacy policies",
        "cybersecurity",
        "data privacy",
        "digital privacy",
        "gdpr",
        "ccpa",
        "terms of service",
        "terms of use",
        "terms and conditions",
        "terms & conditions",
        "explicit consent",
        "withdrawal of consent",
        "your consent",
        "vpn",
    ],
    "Social_Media": [
        "twitter",
        "tweet",
        "facebook",
        "instagram",
        "tiktok",
        "discord",
        "reddit",
        "youtube",
        "x.com",
        "linkedin",
        "pinterest",
        "snapchat",
        "telegram",
    ],
    "Marketing": [
        "awesome",
        "best",
        "great",
        "ultimate",
        "easy",
        "simple",
        "exclusive",
        "personalized",
        "effortless",
        "seamless",
        "intuitive",
        "tailored",
        "top-rated",
    ],
}


# ==============================================================================
# 2. DATA LOADING & CATEGORY INSPECTION
# ==============================================================================
def load_and_prepare_data():
    """Load app metadata and category mappings, assigning uncategorized apps to the N/A ID."""
    log("[STEP 1/4] Loading datasets and inspecting categories...")
    df_y1 = pd.read_parquet(PATHS["y1_apps"]).drop_duplicates("app_link")
    df_y2_s = pd.read_parquet(PATHS["y2_search_apps"]).drop_duplicates("app_link")
    df_y2_all = pd.read_parquet(PATHS["y2_all_apps"]).drop_duplicates("app_link")
    ids_r23 = set(pd.read_parquet(PATHS["r23_all"])["app_link"].dropna().astype(str).unique())
    r26_s = set(pd.read_parquet(PATHS["r26_search"])["app_link"].dropna().astype(str))
    r26_d = set(pd.read_parquet(PATHS["r26_direct"])["app_link"].dropna().astype(str))
    ids_r26_all = r26_s | r26_d

    cat_y1 = pd.read_csv(PATHS["y1_cats"])
    cat_y2_s = pd.read_csv(PATHS["y2_search_cats"])
    cat_y2_all = pd.read_csv(PATHS["y2_all_cats"])

    all_cats = pd.concat(
        [cat_y1["category"], cat_y2_s["category"], cat_y2_all["category"]]
    ).dropna()
    unique_cats = sorted(all_cats.unique())
    log(
        f"[INFO] Found {len(unique_cats)} unique categories. "
        f"Range: {min(unique_cats)} to {max(unique_cats)}"
    )

    uncategorized_id = int(max(unique_cats)) if len(unique_cats) > 0 else 0
    log(f"[INFO] Assigning cat_id = {uncategorized_id} to uncategorized apps.")

    def attach_categories(df_apps, df_cats):
        df_cats = df_cats[df_cats["app_link"].isin(df_apps["app_link"])].drop_duplicates()
        merged = df_apps[["app_link"]].merge(df_cats, on="app_link", how="left")
        merged["category"] = merged["category"].fillna(uncategorized_id).astype(int)
        return merged

    cats_map = {
        "y1": attach_categories(df_y1, cat_y1),
        "y2_search": attach_categories(df_y2_s, cat_y2_s),
        "y2_all": attach_categories(df_y2_all, cat_y2_all),
    }
    return df_y1, df_y2_s, df_y2_all, ids_r23, ids_r26_all, cats_map, uncategorized_id


# ==============================================================================
# 3. TEXT METRICS: WORD COUNT, MATTR & KEYWORD RATES (PER 10,000 WORDS)
# ==============================================================================
def compute_mattr(text, window_size=MATTR_WINDOW):
    """Compute Moving-Average Type-Token Ratio (MATTR) over a sliding token window."""
    tokens = re.findall(r"\b\w+\b", text.lower())
    n = len(tokens)
    if n == 0:
        return 0.0
    if n <= window_size:
        return len(set(tokens)) / n

    ttrs = [
        len(set(tokens[i : i + window_size])) / window_size
        for i in range(n - window_size + 1)
    ]
    return float(np.mean(ttrs))


def extract_text_features(df, themes_dict, label="dataset"):
    """Extract word count, MATTR-50, and normalized theme/keyword rates per 10,000 words."""
    t0 = time.perf_counter()
    log(f"  -> Extracting features for {label} ({len(df):,} apps)...")
    df = df.copy()
    texts = df["app_description"].fillna("").astype(str).tolist()

    word_counts = np.array([len(re.findall(r"\b\w+\b", t)) for t in texts], dtype=np.float64)
    denom = np.where(word_counts == 0, np.nan, word_counts)

    new_cols = {
        "word_count": word_counts,
        "mattr_50": np.array([compute_mattr(t, MATTR_WINDOW) for t in texts], dtype=np.float64),
    }
    feature_cols = ["word_count", "mattr_50"]

    for theme, kw_list in themes_dict.items():
        sorted_kws = sorted(set(kw_list), key=len, reverse=True)

        # 1. Theme-level rate (non-overlapping match across all terms in the theme)
        theme_pattern = re.compile(
            r"\b(?:" + "|".join(re.escape(k) for k in sorted_kws) + r")\b",
            re.IGNORECASE,
        )
        theme_col = f"THEME_{theme}_per10k"
        rates = (np.array([len(theme_pattern.findall(t)) for t in texts], dtype=np.float64) / denom) * 10000
        new_cols[theme_col] = np.nan_to_num(rates, nan=0.0)
        feature_cols.append(theme_col)

        # 2. Group orthographic variants normalizing to the same identifier (e.g. "image-to-text" & "image to text")
        grouped_kws = {}
        for kw in sorted_kws:
            safe_kw_name = re.sub(r"\W+", "_", kw.lower()).strip("_")
            grouped_kws.setdefault(safe_kw_name, []).append(kw)

        for safe_kw_name, variants in grouped_kws.items():
            variants_sorted = sorted(variants, key=len, reverse=True)
            kw_pattern = re.compile(
                r"\b(?:" + "|".join(re.escape(v) for v in variants_sorted) + r")\b",
                re.IGNORECASE,
            )
            kw_col = f"KW_{theme}_{safe_kw_name}_per10k"
            kw_rates = (np.array([len(kw_pattern.findall(t)) for t in texts], dtype=np.float64) / denom) * 10000
            new_cols[kw_col] = np.nan_to_num(kw_rates, nan=0.0)
            feature_cols.append(kw_col)

    drop_cols = [c for c in new_cols if c in df.columns]
    if drop_cols:
        df = df.drop(columns=drop_cols)
    df = pd.concat([df.reset_index(drop=True), pd.DataFrame(new_cols)], axis=1)
    log(f"  -> Finished {label} in {time.perf_counter() - t0:.1f}s")
    return df, feature_cols


# ==============================================================================
# 4. STATISTICAL & DECOMPOSITION HELPERS
# ==============================================================================
def clean_memberships(memberships, ids, na_id):
    """Deduplicate app-to-category links and fill missing IDs with `na_id`."""
    d = memberships[["app_link", "category"]].dropna(subset=["app_link"]).copy()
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


def describe(v, prefix):
    """Return sample size, mean, median, IQR (Q1/Q3), and zero-inflation percentage."""
    x = np.asarray(v, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return {f"{prefix}_n": 0, f"{prefix}_mean": np.nan, f"{prefix}_median": np.nan}
    return {
        f"{prefix}_n": len(x),
        f"{prefix}_mean": float(x.mean()),
        f"{prefix}_median": float(np.median(x)),
        f"{prefix}_q1": float(np.quantile(x, 0.25)),
        f"{prefix}_q3": float(np.quantile(x, 0.75)),
        f"{prefix}_zero_pct": float(np.mean(x == 0) * 100),
    }


def ci(draws):
    """Compute 95% percentile bootstrap confidence interval."""
    d = np.asarray(draws, dtype=float)
    d = d[np.isfinite(d)]
    return (
        (float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975)))
        if len(d)
        else (np.nan, np.nan)
    )


def precompute_bootstrap_indices(ids_a, ids_b, rng, n_reps=BOOTSTRAP_REPS):
    """Precompute bootstrap index arrays preserving joint pairing on shared app IDs."""
    sa = pd.Index(ids_a)
    sb = pd.Index(ids_b)
    shared = sa.intersection(sb, sort=False)

    common_a = sa.get_indexer(shared)
    common_b = sb.get_indexer(shared)
    ua = np.flatnonzero(~sa.isin(shared))
    ub = np.flatnonzero(~sb.isin(shared))

    k = len(shared)
    n_ua, n_ub = len(ua), len(ub)

    idx_a = np.empty((n_reps, k + n_ua), dtype=np.int32)
    idx_b = np.empty((n_reps, k + n_ub), dtype=np.int32)

    if k > 0:
        c_draws = rng.integers(k, size=(n_reps, k))
        idx_a[:, :k] = common_a[c_draws]
        idx_b[:, :k] = common_b[c_draws]
    if n_ua > 0:
        idx_a[:, k:] = ua[rng.integers(n_ua, size=(n_reps, n_ua))]
    if n_ub > 0:
        idx_b[:, k:] = ub[rng.integers(n_ub, size=(n_reps, n_ub))]

    return idx_a, idx_b


def snapshot_batch(a, b, metrics, rng, batch_size=BOOTSTRAP_BATCH_SIZE):
    """Vectorized snapshot comparison across all metrics simultaneously."""
    xa = a[metrics].to_numpy(np.float64)
    xb = b[metrics].to_numpy(np.float64)
    n_metrics = len(metrics)

    ci_low = np.full(n_metrics, np.nan)
    ci_high = np.full(n_metrics, np.nan)

    if RUN_INFERENCE and len(a) and len(b):
        idx_a, idx_b = precompute_bootstrap_indices(a.app_link, b.app_link, rng)
        draws = np.empty((BOOTSTRAP_REPS, n_metrics), dtype=np.float64)
        for start in range(0, BOOTSTRAP_REPS, batch_size):
            end = min(start + batch_size, BOOTSTRAP_REPS)
            draws[start:end] = (
                xb[idx_b[start:end]].mean(axis=1)
                - xa[idx_a[start:end]].mean(axis=1)
            )
        ci_low, ci_high = np.quantile(draws, [0.025, 0.975], axis=0)

    rows = []
    for j, m in enumerate(metrics):
        x, y = xa[:, j], xb[:, j]
        rows.append({
            "metric": m,
            **describe(x, "y2023"),
            **describe(y, "y2026"),
            "difference_2026_minus_2023": float(np.nanmean(y) - np.nanmean(x)),
            "ci_low": float(ci_low[j]),
            "ci_high": float(ci_high[j]),
        })
    return rows


def paired_batch(a, b, metrics, rng, cohort_name, batch_size=BOOTSTRAP_BATCH_SIZE):
    """Vectorized paired longitudinal comparison across all metrics simultaneously."""
    shared_ids = pd.Index(a["app_link"]).intersection(pd.Index(b["app_link"]), sort=False)
    a_aligned = a.set_index("app_link").loc[shared_ids]
    b_aligned = b.set_index("app_link").loc[shared_ids]

    n = len(shared_ids)
    n_metrics = len(metrics)
    d_mat = (
        b_aligned[metrics].to_numpy(np.float64)
        - a_aligned[metrics].to_numpy(np.float64)
    )

    ci_low = np.full(n_metrics, np.nan)
    ci_high = np.full(n_metrics, np.nan)
    if RUN_INFERENCE and n > 0:
        draws = np.empty((BOOTSTRAP_REPS, n_metrics), dtype=np.float64)
        for start in range(0, BOOTSTRAP_REPS, batch_size):
            end = min(start + batch_size, BOOTSTRAP_REPS)
            idx = rng.integers(n, size=(end - start, n))
            draws[start:end] = d_mat[idx].mean(axis=1)
        ci_low, ci_high = np.quantile(draws, [0.025, 0.975], axis=0)

    rows = []
    for j, m in enumerate(metrics):
        d = d_mat[:, j]
        d = d[np.isfinite(d)]
        out = {
            "cohort": cohort_name,
            "metric": m,
            **describe(d, "change"),
            "pct_increase": float(np.mean(d > 0) * 100) if len(d) else np.nan,
            "pct_decrease": float(np.mean(d < 0) * 100) if len(d) else np.nan,
            "pct_unchanged": float(np.mean(d == 0) * 100) if len(d) else np.nan,
        }
        if RUN_INFERENCE and len(d):
            out["ci_low"], out["ci_high"] = float(ci_low[j]), float(ci_high[j])
            nz = d[d != 0]
            out["sign_p_raw"] = float(stats.binomtest(int((nz > 0).sum()), len(nz)).pvalue) if len(nz) else 1.0
            try:
                out["wilcoxon_p_raw"] = float(stats.wilcoxon(d, zero_method="wilcox").pvalue) if len(nz) else 1.0
            except ValueError:
                out["wilcoxon_p_raw"] = np.nan
        rows.append(out)
    return rows


def weighted_category_means(apps, members, metric, cats):
    """Compute category means and shares using fractional 1/k weights for multi-category apps."""
    d = members.merge(apps[["app_link", metric]], on="app_link", validate="many_to_one")
    d["fraction"] = 1 / d.groupby("app_link")["category"].transform("size")
    d["weighted_value"] = d["fraction"] * d[metric]
    sums = d.groupby("category")[["fraction", "weighted_value"]].sum().reindex(cats)
    means = (sums.weighted_value / sums.fraction).to_numpy(float)
    weights = (sums.fraction / len(apps)).to_numpy(float)
    return means, weights


def fractional_standardization_fast(a, b, ca, cb, metrics, rng):
    """Vectorized fractional standardization across all metrics in one matrix pass."""
    cats = sorted(set(ca.category) & set(cb.category))
    if not cats:
        return []

    _, w0 = weighted_category_means(a, ca, metrics[0], cats)
    missing_share = 1 - np.nansum(w0)
    w = w0 / w0.sum()
    eq = np.ones(len(cats)) / len(cats)

    def build_weights(apps, mem):
        d = mem.assign(present=1).pivot_table(
            index="app_link", columns="category", values="present", aggfunc="max", fill_value=0
        )
        inc = d.reindex(index=apps.app_link, columns=cats, fill_value=0).to_numpy(np.float64)
        sizes = mem.groupby("app_link").size().reindex(apps.app_link).to_numpy(np.float64)[:, None]
        return inc / sizes

    wa = build_weights(a, ca)
    wb = build_weights(b, cb)
    xa = a[metrics].to_numpy(np.float64)
    xb = b[metrics].to_numpy(np.float64)

    def calc_all(weights_a, weights_b):
        da = weights_a.sum(axis=0)[:, None]
        db = weights_b.sum(axis=0)[:, None]
        if np.any(da == 0) or np.any(db == 0):
            return None
        return (weights_b.T @ xb) / db - (weights_a.T @ xa) / da

    delta_obs = calc_all(wa, wb)
    if delta_obs is None:
        return []

    crude_all = xb.mean(axis=0) - xa.mean(axis=0)
    draws_w = []
    draws_eq = []

    if RUN_INFERENCE:
        idx_a, idx_b = precompute_bootstrap_indices(a.app_link, b.app_link, rng)
        for k in range(BOOTSTRAP_REPS):
            dd = calc_all(wa[idx_a[k]], wb[idx_b[k]])
            if dd is not None:
                draws_w.append(w @ dd)
                draws_eq.append(eq @ dd)
        draws_w = np.asarray(draws_w)
        draws_eq = np.asarray(draws_eq)

    rows = []
    for method, ww, draws_mat in [
        ("baseline_fractional_2023", w, draws_w),
        ("equal_category", eq, draws_eq),
    ]:
        est_all = ww @ delta_obs
        for j, metric in enumerate(metrics):
            row = {
                "metric": metric,
                "weighting": method,
                "categories_common": len(cats),
                "excluded_baseline_fractional_share": float(missing_share),
                "observed_difference": float(crude_all[j]),
                "standardized_difference": float(est_all[j]),
                "observed_minus_standardized": float(crude_all[j] - est_all[j]),
                "decomposition_exact": bool(
                    np.isclose(missing_share, 0) and method == "baseline_fractional_2023"
                ),
            }
            if RUN_INFERENCE:
                valid = draws_mat[:, j] if len(draws_mat) else np.array([])
                row["valid_bootstrap_replicates"] = len(valid)
                row["ci_low"], row["ci_high"] = ci(valid)
            rows.append(row)
    return rows


def fdr(df, col, by=None):
    """Apply Benjamini-Hochberg FDR multiple-testing correction to raw p-value columns."""
    if col not in df:
        return df
    target = col.replace("_raw", "_fdr")
    df[target] = np.nan
    groups = [df.index] if by is None else [g.index for _, g in df.groupby(by)]
    for idx in groups:
        vals = pd.to_numeric(df.loc[idx, col], errors="coerce")
        good = vals.notna() & np.isfinite(vals)
        if good.any():
            df.loc[vals.index[good], target] = multipletests(
                vals[good], method="fdr_bh"
            )[1]
    return df


def save(rows, name, cols=()):
    """Apply optional FDR corrections and export rows to CSV inside OUTPUT_DIR."""
    d = pd.DataFrame(rows)
    for col in cols:
        d = fdr(d, col)
    d.to_csv(OUTPUT_DIR / name, index=False)
    log(f"[SAVED] {name} ({len(d)} rows)")


def group_comparison(groups, metrics):
    """Run omnibus Kruskal-Wallis and pairwise Mann-Whitney U tests across cohorts."""
    omnibus = []
    pairs = []
    for metric in metrics:
        v = {k: g[metric].to_numpy(float) for k, g in groups.items()}
        valid = [x for x in v.values() if len(x)]
        try:
            p = (
                float(stats.kruskal(*valid).pvalue)
                if RUN_INFERENCE and len(valid) >= 2
                else np.nan
            )
        except ValueError:
            p = np.nan
        omnibus.append(
            {
                "metric": metric,
                "kruskal_p_raw": p,
                **{f"n_{k}": len(x) for k, x in v.items()},
            }
        )
        for ga, gb in combinations(groups, 2):
            x, y = v[ga], v[gb]
            if len(x) and len(y) and RUN_INFERENCE:
                u, p = stats.mannwhitneyu(x, y, alternative="two-sided")
                r = 2 * u / (len(x) * len(y)) - 1
            else:
                p, r = np.nan, np.nan
            pairs.append(
                {
                    "metric": metric,
                    "group_a": ga,
                    "group_b": gb,
                    **describe(x, "a"),
                    **describe(y, "b"),
                    "mean_difference_a_minus_b": float(x.mean() - y.mean())
                    if len(x) and len(y)
                    else np.nan,
                    "mwu_p_raw": p,
                    "rank_biserial": r,
                }
            )
    return omnibus, pairs


# ==============================================================================
# 5. MAIN EXECUTION PIPELINE
# ==============================================================================
def run():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    # 1. Load data
    a, b, all26, ids_r23, ids_r26_all, raw_cats, na_id = load_and_prepare_data()

    # 2. Extract text features
    log("[STEP 2/4] Extracting lexical and thematic text features...")
    a, all_features = extract_text_features(a, THEMES, label="2023 Search (y1)")
    b, _ = extract_text_features(b, THEMES, label="2026 Search (y2_search)")
    all26, _ = extract_text_features(all26, THEMES, label="2026 All (y2_all)")

    metrics = (
        all_features
        if INCLUDE_KEYWORD_LEVEL
        else [
            x
            for x in all_features
            if x in ("word_count", "mattr_50") or x.startswith("THEME_")
        ]
    )

    # 3. Clean category memberships & define longitudinal cohorts
    log("[STEP 3/4] Defining cohorts (Search Survivors, Direct-Lookup Faded, Not Retrievable, New)...")
    ca = clean_memberships(raw_cats["y1"], set(a.app_link), na_id)
    cb = clean_memberships(raw_cats["y2_search"], set(b.app_link), na_id)

    ids_a = set(a.app_link)
    ids_b = set(b.app_link)
    ids_all = set(all26.app_link)

    cohorts = {
        "Survivor": ids_a & ids_b,
        "Faded": (ids_a & ids_all) - ids_b,
        "Not_retrievable": ids_a - ids_r26_all,
    }
    switched_to_non_en = (ids_a - ids_all) & ids_r26_all

    true_new_2026 = ids_b - ids_r23
    localized_search = (ids_b - ids_a) & ids_r23
    localized_direct = (ids_all - ids_b - ids_a) & ids_r23
    unmatched_direct = (ids_all - ids_b - ids_a) - ids_r23

    save(
        [{"cohort": k, "n_apps": len(v)} for k, v in cohorts.items()]
        + [
            {"cohort": "New_2026", "n_apps": len(true_new_2026)},
            {"cohort": "Localized_to_EN_Search", "n_apps": len(localized_search)},
            {"cohort": "Localized_to_EN_DirectLookup", "n_apps": len(localized_direct)},
            {"cohort": "Unmatched_DirectLookup", "n_apps": len(unmatched_direct)},
            {"cohort": "Switched_EN_to_NonEN_2026", "n_apps": len(switched_to_non_en)},
        ],
        "cohort_counts.csv",
    )

    # 4. Run core snapshot, longitudinal, category, and cohort analyses
    log("[STEP 4/4] Running snapshot, longitudinal, and standardization analyses...")
    save(snapshot_batch(a, b, metrics, rng), "cpl_results_1_snapshots.csv")

    s23 = a[a.app_link.isin(cohorts["Survivor"])]
    s26 = b[b.app_link.isin(cohorts["Survivor"])]
    f23 = a[a.app_link.isin(cohorts["Faded"])]
    f26 = all26[all26.app_link.isin(cohorts["Faded"])]
    new26 = b[b.app_link.isin(true_new_2026)]
    save(
        [{"cohort": "New_2026", "metric": m, **describe(new26[m], "y2026")} for m in metrics],
        "cpl_results_1b_new2026_summary.csv",
    )

    longitudinal = (
        paired_batch(s23, s26, metrics, rng, "Survivor")
        + paired_batch(f23, f26, metrics, rng, "Faded")
    )
    save(longitudinal, "cpl_results_2_longitudinal.csv", ["sign_p_raw", "wilcoxon_p_raw"])

    log("  -> Running category-stratified bootstrap comparisons...")
    ea = ca.merge(a, on="app_link", validate="many_to_one")
    eb = cb.merge(b, on="app_link", validate="many_to_one")
    category_rows = []
    for c in sorted(set(ca.category) | set(cb.category)):
        x = ea[ea.category == c]
        y = eb[eb.category == c]
        if len(x) and len(y):
            for r in snapshot_batch(x, y, metrics, rng):
                category_rows.append({"category": c, **r})
    save(category_rows, "cpl_results_3_categories.csv")

    log("  -> Running fractional category standardization...")
    save(
        fractional_standardization_fast(a, b, ca, cb, metrics, rng),
        "cpl_results_4_fractional_standardization.csv",
    )

    log("  -> Running cohort baseline & between-cohort change comparisons...")
    baseline = {k: a[a.app_link.isin(ids)] for k, ids in cohorts.items()}
    omni, pairs = group_comparison(baseline, metrics)
    save(omni, "cpl_results_5_baseline_omnibus.csv", ["kruskal_p_raw"])
    save(pairs, "cpl_results_6_baseline_pairwise.csv", ["mwu_p_raw"])

    changes = {}
    for name, x, y in [("Survivor", s23, s26), ("Faded", f23, f26)]:
        shared_ids = pd.Index(x["app_link"]).intersection(pd.Index(y["app_link"]), sort=False)
        xa = x.set_index("app_link").loc[shared_ids, metrics].to_numpy(np.float64)
        ya = y.set_index("app_link").loc[shared_ids, metrics].to_numpy(np.float64)
        changes[name] = pd.DataFrame(ya - xa, columns=metrics)
    _, cp = group_comparison(changes, metrics)
    save(cp, "cpl_results_7_between_cohort_changes.csv", ["mwu_p_raw"])

    log(
        f"Done! All CSV outputs saved to: {OUTPUT_DIR.resolve()} | "
        "All primary results describe collected apps; inference is model-based sensitivity only."
    )


if __name__ == "__main__":
    run()
