"""
Standalone Search Survivor vs. Direct-Lookup Faded Description Comparisons

This script compares Search Survivors (2023 search -> 2026 search) against
Direct-Lookup Faded apps (2023 search -> 2026 direct lookup) across baseline
lexical/thematic features, overall longitudinal changes, exact string revision
rates, and conditional revised-only edit magnitudes and thematic shifts.

Key Features:
  - Fully standalone: Embeds the four thematic keyword dictionaries, MATTR-50
    computation, Parquet feature caching, and edit-distance metrics directly—no
    external companion scripts required.
  - Parquet feature caching: Hashes input Parquet timestamps and theme definitions
    inside `description_survivor_faded_results/feature_cache/` so repeated runs
    skip slow regex and sliding-window MATTR extraction.
  - Exact definitions preserved:
      * revised: exact string inequality between 2023 and 2026 descriptions after
        filling missing values with `''` (whitespace/case edits count as revisions).
      * net_word_change: `word_count_2026 - word_count_2023`.
      * absolute_net_word_change: `abs(net_word_change)`.
      * token_multiset_churn: `sum(|count_2026(w) - count_2023(w)|)` across vocabulary.
      * word_jaccard_distance: `1 - |V_23 & V_26| / |V_23 | V_26|` (`0.0` if both empty).
      * mattr_50: 50-word sliding-window Moving-Average Type-Token Ratio.

Requires:
  pandas, numpy, scipy, statsmodels, pyarrow (or fastparquet)

Usage:
  python -u description_survivor_faded.py
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. CONFIGURATION & THEMATIC KEYWORD DICTIONARIES
# ==============================================================================
HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "description_survivor_faded_results"
CACHE_DIR = OUT_DIR / "feature_cache"

PATHS = {
    "y1_apps": HERE / "english_apps_2023.parquet",
    "y2_search_apps": HERE / "english_apps_2026.parquet",
    "y2_all_apps": HERE / "english_apps_2026all.parquet",
}

# Analysis & Inference Settings
SEED = 20261212
MATTR_WINDOW = 50            # Standard 50-word sliding window (Covington & McFall, 2010)
BOOTSTRAP_REPS = 5000        # Set to 100 for quick testing; 5000+ for final runs
RUN_INFERENCE = True         # Whether to compute Mann-Whitney U tests & bootstrap CIs
USE_CACHED_FEATURES = True   # Set False to force re-extraction of text features

TOKEN_PATTERN = re.compile(r"\b\w+\b", re.UNICODE)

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


def log(*args):
    """Print timestamped progress logs with immediate stdout flushing."""
    print(time.strftime("%H:%M:%S"), *args, flush=True)


# ==============================================================================
# 2. TEXT FEATURE EXTRACTION & PARQUET CACHING
# ==============================================================================
def unique_apps(parquet_path: Path) -> pd.DataFrame:
    """Load deduplicated app IDs and raw description strings from a Parquet snapshot."""
    df = pd.read_parquet(parquet_path, columns=["app_link", "app_description"])
    df = df.dropna(subset=["app_link"]).copy()
    df["app_link"] = df["app_link"].astype(str)
    df = df.drop_duplicates("app_link").reset_index(drop=True)
    df["app_description"] = df["app_description"].fillna("").astype(str)
    return df


def compute_mattr(text: str, window_size: int = MATTR_WINDOW) -> float:
    """Compute Moving-Average Type-Token Ratio (MATTR) over a sliding token window."""
    tokens = TOKEN_PATTERN.findall(text.lower())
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


def build_feature_specs(
    themes_dict: dict[str, list[str]],
) -> list[tuple[str, str, str, re.Pattern]]:
    """Build compiled regex specifications for theme-level and keyword-level rates."""
    specs: list[tuple[str, str, str, re.Pattern]] = []
    for theme, kw_list in themes_dict.items():
        # Longest-first ordering ensures multi-word phrases match before substrings
        sorted_kws = sorted(set(kw_list), key=len, reverse=True)

        theme_pattern = re.compile(
            r"\b(?:" + "|".join(re.escape(k) for k in sorted_kws) + r")\b",
            re.IGNORECASE,
        )
        specs.append((f"THEME_{theme}_per10k", theme, "", theme_pattern))

        for kw in sorted_kws:
            kw_pattern = re.compile(r"\b" + re.escape(kw) + r"\b", re.IGNORECASE)
            safe_kw_name = re.sub(r"\W+", "_", kw.lower()).strip("_")
            specs.append((f"KW_{theme}_{safe_kw_name}_per10k", theme, kw, kw_pattern))
    return specs


def extract_or_load_features(
    parquet_path: Path,
    specs: list[tuple[str, str, str, re.Pattern]],
    fingerprint: str,
) -> pd.DataFrame:
    """
    Load extracted text features from Parquet cache if file timestamps and config
    match; otherwise extract word_count, MATTR-50, and per-10k rates and cache.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    sig_payload = json.dumps(
        [f"{parquet_path.resolve()}:{parquet_path.stat().st_mtime_ns}", fingerprint],
        sort_keys=True,
    )
    cache_hash = hashlib.sha256(sig_payload.encode()).hexdigest()[:18]
    cache_path = CACHE_DIR / f"desc_features_{cache_hash}.parquet"

    if cache_path.exists() and USE_CACHED_FEATURES:
        log("Loading cached text features:", cache_path.name)
        return pd.read_parquet(cache_path)

    log("Extracting text features from:", parquet_path.name)
    df = unique_apps(parquet_path)
    texts = df["app_description"]

    out = pd.DataFrame({"app_link": df["app_link"]})
    out["word_count"] = texts.apply(lambda s: len(TOKEN_PATTERN.findall(s))).astype(np.float64)
    denom = out["word_count"].replace(0.0, np.nan)

    out["mattr_50"] = texts.apply(
        lambda s: compute_mattr(s, window_size=MATTR_WINDOW)
    ).astype(np.float64)

    for col_name, _, _, pattern in specs:
        rates = (texts.apply(lambda s: len(pattern.findall(s))) / denom) * 10000.0
        out[col_name] = rates.fillna(0.0).astype(np.float64)

    out.to_parquet(cache_path, index=False)
    return out


# ==============================================================================
# 3. STATISTICAL COMPARISON & EDIT-MAGNITUDE HELPERS
# ==============================================================================
def describe(v, prefix: str) -> dict:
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
        f"{prefix}_pct_zero": float(100.0 * np.mean(v == 0)),
    }


def compare(x, y, metric: str, context: str, rng: np.random.Generator) -> dict:
    """Compare Survivor (`x`) vs. Faded (`y`) distributions with Mann-Whitney U & bootstrap CI."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]

    row = {
        "analysis": context,
        "metric": metric,
        **describe(x, "survivor"),
        **describe(y, "faded"),
        "mean_diff_survivor_minus_faded": float(x.mean() - y.mean())
        if len(x) and len(y)
        else np.nan,
    }
    if not (len(x) and len(y)):
        return row

    if RUN_INFERENCE:
        u, p = stats.mannwhitneyu(x, y, alternative="two-sided")
        row["mwu_p_raw"] = float(p)
        row["rank_biserial"] = float(2 * u / (len(x) * len(y)) - 1)

        draws = np.empty(BOOTSTRAP_REPS)
        for k in range(BOOTSTRAP_REPS):
            draws[k] = (
                x[rng.integers(len(x), size=len(x))].mean()
                - y[rng.integers(len(y), size=len(y))].mean()
            )
        row["mean_diff_ci_low"], row["mean_diff_ci_high"] = np.quantile(
            draws, [0.025, 0.975]
        )

    return row


def fdr(
    df: pd.DataFrame, raw: str = "mwu_p_raw", family: tuple[str, ...] = ("analysis",)
) -> pd.DataFrame:
    """Apply Benjamini-Hochberg FDR multiple-testing correction within each analysis family."""
    if df.empty or raw not in df:
        return df
    df = df.copy()
    target = raw.replace("_raw", "_fdr")
    df[target] = np.nan
    groups = (
        [df.index] if not family else [g.index for _, g in df.groupby(list(family), dropna=False)]
    )
    for idx in groups:
        p = pd.to_numeric(df.loc[idx, raw], errors="coerce")
        good = np.isfinite(p)
        if good.any():
            df.loc[p.index[good], target] = multipletests(p[good], method="fdr_bh")[1]
    return df


def paired_feature_frame(
    first: pd.DataFrame, second: pd.DataFrame, cols: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Merge 2023 and 2026 feature frames and compute within-app 2026-minus-2023 changes."""
    merged = first[["app_link"] + cols].merge(
        second[["app_link"] + cols],
        on="app_link",
        suffixes=("_23", "_26"),
        validate="one_to_one",
    )
    changes = pd.DataFrame({"app_link": merged["app_link"]})
    for col in cols:
        changes[col] = merged[f"{col}_26"].to_numpy(float) - merged[f"{col}_23"].to_numpy(float)
    return merged, changes


def token_edit_metrics(before: str, after: str) -> dict[str, float | int]:
    """Compute net word change, absolute net word change, Jaccard distance, and token churn."""
    x = TOKEN_PATTERN.findall(before.lower())
    y = TOKEN_PATTERN.findall(after.lower())
    sx, sy = set(x), set(y)
    union = sx | sy
    c1, c2 = Counter(x), Counter(y)

    return {
        "net_word_change": len(y) - len(x),
        "absolute_net_word_change": abs(len(y) - len(x)),
        "word_jaccard_distance": 1.0 - len(sx & sy) / len(union) if union else 0.0,
        "token_multiset_churn": sum(abs(c1[k] - c2[k]) for k in c1.keys() | c2.keys()),
    }


def revision_frame(
    first: pd.DataFrame, second: pd.DataFrame, feature_change: pd.DataFrame
) -> tuple[dict[str, int], pd.DataFrame]:
    """Identify revised descriptions (exact string inequality) and compute edit magnitudes."""
    merged = first[["app_link", "app_description"]].merge(
        second[["app_link", "app_description"]],
        on="app_link",
        suffixes=("_23", "_26"),
        validate="one_to_one",
    )
    old = merged["app_description_23"].fillna("").astype(str)
    new = merged["app_description_26"].fillna("").astype(str)
    changed = old.ne(new)

    out = merged.loc[changed, ["app_link"]].copy()
    log("  calculating token edit metrics for", len(out), "revised apps")
    edit = [token_edit_metrics(x, y) for x, y in zip(old[changed], new[changed])]
    out = pd.concat([out.reset_index(drop=True), pd.DataFrame(edit)], axis=1)
    out = out.merge(feature_change, on="app_link", validate="one_to_one")

    counts = {
        "n_total": len(merged),
        "n_revised": int(changed.sum()),
        "n_unchanged": int((~changed).sum()),
    }
    return counts, out


def save(
    rows: list[dict],
    name: str,
    meta: pd.DataFrame | None = None,
    adjust: bool = False,
):
    """Attach metric metadata, apply optional FDR correction, and save CSV to OUT_DIR."""
    df = pd.DataFrame(rows)
    if meta is not None and "metric" in df:
        df = df.merge(meta, on="metric", how="left", validate="many_to_one")
    if adjust:
        df = fdr(df)
    df.to_csv(OUT_DIR / name, index=False)
    log("SAVED", name, len(df), "rows")


# ==============================================================================
# 4. MAIN EXECUTION PIPELINE
# ==============================================================================
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    # 1. Build feature specs & extract/load cached features for all snapshots
    specs = build_feature_specs(THEMES)
    fingerprint = json.dumps(
        {
            "themes": THEMES,
            "mattr_window": MATTR_WINDOW,
            "mattr": True,
            "individual": True,
            "version": 3,
        },
        sort_keys=True,
    )

    a = extract_or_load_features(PATHS["y1_apps"], specs, fingerprint)
    b = extract_or_load_features(PATHS["y2_search_apps"], specs, fingerprint)
    all26 = extract_or_load_features(PATHS["y2_all_apps"], specs, fingerprint)

    meta = pd.DataFrame(
        [
            {"metric": "word_count", "kind": "description_length", "theme": "", "keyword": ""},
            {"metric": "mattr_50", "kind": "lexical_diversity", "theme": "", "keyword": ""},
        ]
        + [
            {
                "metric": name,
                "kind": "theme_total" if not kw else "individual_keyword",
                "theme": theme,
                "keyword": kw,
            }
            for name, theme, kw, _ in specs
        ]
    )
    cols = meta["metric"].tolist()

    # 2. Partition Search Survivors vs. Direct-Lookup Faded cohorts
    ids23 = set(a["app_link"])
    ids_search = set(b["app_link"])
    ids_all = set(all26["app_link"])

    survivor = ids23 & ids_search
    faded = (ids23 & ids_all) - ids_search
    log("Survivors:", len(survivor), "| Faded:", len(faded))

    s23 = a[a["app_link"].isin(survivor)].reset_index(drop=True)
    s26 = b[b["app_link"].isin(survivor)].reset_index(drop=True)
    f23 = a[a["app_link"].isin(faded)].reset_index(drop=True)
    f26 = all26[all26["app_link"].isin(faded)].reset_index(drop=True)

    if s23.empty or f23.empty:
        raise ValueError(
            "One cohort is empty. Check app_link IDs and 2026 all-app lookup Parquet file."
        )

    save(
        [{"cohort": "Survivor", "n": len(s23)}, {"cohort": "Faded", "n": len(f23)}],
        "cohort_counts.csv",
    )

    # 3. Baseline 2023 feature comparisons (Survivor vs. Faded)
    log("START baseline metric comparisons")
    save(
        [compare(s23[c], f23[c], c, "2023_baseline", rng) for c in cols],
        "results_1_baseline.csv",
        meta,
        adjust=True,
    )

    # 4. Overall longitudinal change comparisons (2026 minus 2023 across all apps in cohort)
    log("START longitudinal change comparisons")
    _, sc = paired_feature_frame(s23, s26, cols)
    _, fc = paired_feature_frame(f23, f26, cols)
    save(
        [compare(sc[c], fc[c], c, "2023_2026_change", rng) for c in cols],
        "results_2_longitudinal_changes.csv",
        meta,
        adjust=True,
    )

    # 5. Exact string revision rates (2x2 contingency table + odds ratio)
    log("START reading original descriptions for revision analysis")
    raw23 = unique_apps(PATHS["y1_apps"])
    raw_search = unique_apps(PATHS["y2_search_apps"])
    raw_all = unique_apps(PATHS["y2_all_apps"])

    ss = raw23[raw23["app_link"].isin(survivor)]
    st = raw_search[raw_search["app_link"].isin(survivor)]
    fs = raw23[raw23["app_link"].isin(faded)]
    ft = raw_all[raw_all["app_link"].isin(faded)]

    counts_s, revised_s = revision_frame(ss, st, sc)
    counts_f, revised_f = revision_frame(fs, ft, fc)

    rates = {
        "survivor_total": counts_s["n_total"],
        "survivor_revised": counts_s["n_revised"],
        "survivor_unchanged": counts_s["n_unchanged"],
        "survivor_revision_pct": 100.0 * counts_s["n_revised"] / counts_s["n_total"],
        "faded_total": counts_f["n_total"],
        "faded_revised": counts_f["n_revised"],
        "faded_unchanged": counts_f["n_unchanged"],
        "faded_revision_pct": 100.0 * counts_f["n_revised"] / counts_f["n_total"],
    }

    table = np.array(
        [
            [counts_s["n_revised"], counts_s["n_unchanged"]],
            [counts_f["n_revised"], counts_f["n_unchanged"]],
        ]
    )
    if RUN_INFERENCE:
        expected = stats.contingency.expected_freq(table)
        if (expected < 5).any():
            rates["test"] = "Fisher exact"
            rates["p_raw"] = float(stats.fisher_exact(table).pvalue)
        else:
            rates["test"] = "Pearson chi-square"
            rates["p_raw"] = float(stats.chi2_contingency(table, correction=False).pvalue)

        # Haldane-Anscombe corrected log odds ratio
        aa, bb, cc, dd = table.ravel().astype(float) + 0.5
        lor = np.log(aa * dd / (bb * cc))
        se = np.sqrt(1 / aa + 1 / bb + 1 / cc + 1 / dd)
        rates["odds_ratio_survivor_vs_faded"] = float(np.exp(lor))
        rates["odds_ratio_ci_low"] = float(np.exp(lor - 1.96 * se))
        rates["odds_ratio_ci_high"] = float(np.exp(lor + 1.96 * se))

    save([rates], "results_3_revision_rates.csv")

    # 6. Conditional revised-only edit magnitude comparisons
    log("START revised-only edit magnitude comparisons")
    edit_metrics = [
        "net_word_change",
        "absolute_net_word_change",
        "word_jaccard_distance",
        "token_multiset_churn",
        "word_count",
        "mattr_50",
    ]
    save(
        [
            compare(revised_s[c], revised_f[c], c, "revised_only_edit_magnitude", rng)
            for c in edit_metrics
        ],
        "results_4_revised_only_edit_magnitude.csv",
        meta,
        adjust=True,
    )

    # 7. Conditional revised-only thematic & keyword change comparisons
    log("START revised-only theme and keyword comparisons")
    thematic = [c for c in cols if c.startswith("THEME_") or c.startswith("KW_")]
    save(
        [
            compare(revised_s[c], revised_f[c], c, "revised_only_thematic_change", rng)
            for c in thematic
        ],
        "results_5_revised_only_thematic_changes.csv",
        meta,
        adjust=True,
    )

    log("DONE! Saved all results to:", OUT_DIR)


if __name__ == "__main__":
    main()
