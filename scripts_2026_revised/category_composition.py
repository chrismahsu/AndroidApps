#!/usr/bin/env python3
"""
Standalone Category Composition & Total Variation Distance (TVD) Analysis (2023 vs. 2026)

This script compares fractional category composition across the 2023 and 2026
search-retrieved snapshots as well as the longitudinal cohorts (Search Survivors,
Direct-Lookup Faded, Not Retrievable, and New 2026 apps).

Key Features:
  - Already self-contained: Requires only standard scientific Python libraries
    (`pandas`, `numpy`, `pyarrow` or `fastparquet`).
  - Fractional category shares: Each app belonging to `k` categories contributes
    `1/k` weight to each of those categories so cohort category shares sum to 100%.
  - Flexible column & format parsing: Automatically detects ID/category columns,
    normalizes float-formatted integer IDs (e.g., `"50.0"` -> `"50"`), and parses
    single values, delimited strings, or Python list literals.
  - Total Variation Distance (TVD): Quantifies overall compositional shift
    (0 = identical distribution, 1 = completely disjoint) across six pairwise
    cohort comparisons.

Usage:
  python -u category_composition.py
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import numpy as np
import pandas as pd

# ==============================================================================
# 1. CONFIGURATION & COLUMN DETECTION SETTINGS
# ==============================================================================
ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "category_composition_results"

FILES = {
    "r23_all": "all_app_links_2023.parquet",
    "r26_search": "all_app_links_2026_search.parquet",  #
    "r26_direct": "all_app_links_2026_direct.parquet",  #
    "y1_apps": "english_apps_2023.parquet",
    "y1_cats": "app_cat_2023.csv",
    "y2_search_apps": "english_apps_2026.parquet",
    "y2_search_cats": "app_cat_2026.csv",
    "y2_all_apps": "english_apps_2026all.parquet",
    "y2_all_cats": "app_cat_2026all.csv",
}

MAPPING_FILE = "category_mapping_v2.csv"
MISSING_CATEGORY = "50"  # Category ID assigned to uncategorized / N/A apps
TOP_N = 10               # Number of largest-shift categories exported to top-N tables

# Optional explicit column overrides (leave None for automatic case-insensitive detection)
APP_ID_COL: str | None = None
CAT_APP_ID_COL: str | None = None
CAT_ID_COL: str | None = None
MAP_ID_COL: str | None = None
MAP_NAME_COL: str | None = None

ID_CANDIDATES = [
    "app_link",
    "app_id",
    "appid",
    "appId",
    "package_name",
    "package",
    "pkg",
    "id",
]
CAT_CANDIDATES = [
    "category_id",
    "cat_id",
    "category_ids",
    "cat_ids",
    "category",
    "cat",
    "categories",
]
NAME_CANDIDATES = ["category_name", "cat_name", "name", "category"]


# ==============================================================================
# 2. DATA PARSING & NORMALIZATION HELPERS
# ==============================================================================
def detect_col(
    df: pd.DataFrame, configured: str | None, candidates: list[str], label: str
) -> str:
    """Resolve column name via explicit override or unambiguous case-insensitive match."""
    if configured is not None:
        if configured not in df.columns:
            raise ValueError(
                f"{label}: column {configured!r} not found. Available: {list(df.columns)}"
            )
        return configured

    for candidate in candidates:
        matches = [c for c in df.columns if str(c).lower() == candidate.lower()]
        if len(matches) == 1:
            return matches[0]

    raise ValueError(
        f"Cannot detect {label}; set its CONFIG variable explicitly. "
        f"Available: {list(df.columns)}"
    )


def normalize_id(value) -> str | None:
    """Normalize app or category IDs to clean strings (stripping trailing '.0' from floats)."""
    if value is None or pd.isna(value):
        return None
    s = str(value).strip()
    if s.lower() in ("", "none", "nan", "null"):
        return None
    if re.fullmatch(r"\d+\.0", s):
        s = s[:-2]
    return s


def parse_category_cell(value) -> list[str]:
    """Parse single category IDs, delimited strings, or list literals into unique normalized IDs."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []

    if isinstance(value, (list, tuple, set, np.ndarray)):
        raw = list(value)
    else:
        text = str(value).strip()
        if not text or text.lower() in ("nan", "none", "null", "[]"):
            return []
        try:
            parsed = ast.literal_eval(text)
            raw = list(parsed) if isinstance(parsed, (list, tuple, set)) else [parsed]
        except (ValueError, SyntaxError):
            raw = re.split(r"[,;|]", text)

    values: list[str] = []
    for v in raw:
        key = normalize_id(v)
        if key is not None and key not in values:
            values.append(key)
    return values


# ==============================================================================
# 3. SNAPSHOT, MEMBERSHIP & MAPPING LOADERS
# ==============================================================================
def read_apps(file_key: str) -> set[str]:
    """Load unique normalized app IDs from a Parquet snapshot."""
    df = pd.read_parquet(ROOT / FILES[file_key])
    key = detect_col(df, APP_ID_COL, ID_CANDIDATES, f"{file_key} app ID")
    ids = df[key].map(normalize_id)

    if ids.isna().any():
        print(f"[WARNING] {file_key}: dropping {ids.isna().sum()} rows with missing app ID")
    if ids.duplicated().any():
        print(f"[INFO] {file_key}: collapsing {ids.duplicated().sum()} duplicate app IDs")

    return set(ids.dropna())


def read_cats(file_key: str, valid_ids: set[str]) -> dict[str, set[str]]:
    """Load app-to-category sets for `valid_ids`, assigning `MISSING_CATEGORY` where empty."""
    df = pd.read_csv(ROOT / FILES[file_key], low_memory=False)
    app_col = detect_col(df, CAT_APP_ID_COL, ID_CANDIDATES, f"{file_key} app ID")
    cat_col = detect_col(df, CAT_ID_COL, CAT_CANDIDATES, f"{file_key} category ID")

    df = df[[app_col, cat_col]].copy()
    df[app_col] = df[app_col].map(normalize_id)
    df = df[df[app_col].isin(valid_ids)]

    grouped: dict[str, set[str]] = {}
    for app, value in df.itertuples(index=False, name=None):
        grouped.setdefault(app, set()).update(parse_category_cell(value))

    result: dict[str, set[str]] = {}
    missing = 0
    for app in valid_ids:
        cats = grouped.get(app, set())
        if not cats:
            cats = {MISSING_CATEGORY}
            missing += 1
        result[app] = cats

    print(
        f"[INFO] {file_key}: {len(valid_ids):,} apps; "
        f"{missing:,} assigned category {MISSING_CATEGORY} (missing/empty mapping)"
    )
    return result


def load_mapping_names() -> dict[str, str]:
    """Load category ID -> human-readable name mapping from `MAPPING_FILE`."""
    path = ROOT / MAPPING_FILE
    if not path.exists():
        print(f"[WARNING] {MAPPING_FILE} absent; using numeric category IDs as names")
        return {MISSING_CATEGORY: "N/A"}

    df = pd.read_csv(path, low_memory=False)
    id_col = detect_col(df, MAP_ID_COL, CAT_CANDIDATES + ["id"], "mapping category ID")
    name_col = detect_col(df, MAP_NAME_COL, NAME_CANDIDATES, "mapping category name")

    names: dict[str, str] = {}
    for raw_id, raw_name in df[[id_col, name_col]].itertuples(index=False, name=None):
        key = normalize_id(raw_id)
        if key:
            names[key] = normalize_id(raw_name) or key

    names.setdefault(MISSING_CATEGORY, "N/A")
    return names


# ==============================================================================
# 4. FRACTIONAL CATEGORY DISTRIBUTION & COMPOSITIONAL SHIFT
# ==============================================================================
def fractional_distribution(
    app_ids: set[str], cats: dict[str, set[str]], universe: set[str]
) -> pd.Series:
    """
    Compute fractional category shares across `app_ids`.
    An app belonging to `k` categories contributes `1/k` weight to each category.
    """
    if not app_ids:
        raise ValueError("Empty cohort: cannot calculate category shares")

    weights = dict.fromkeys(universe, 0.0)
    for app in app_ids:
        members = cats[app]
        unknown = members - universe
        if unknown:
            raise ValueError(f"Unknown categories for app {app}: {sorted(unknown)}")
        share = 1.0 / len(members)
        for cat in members:
            weights[cat] += share

    return pd.Series(weights, dtype=float).sort_index() / len(app_ids)


# ==============================================================================
# 5. MAIN EXECUTION PIPELINE
# ==============================================================================
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load category mapping and snapshot app IDs
    names = load_mapping_names()
    universe = set(names)

    y1 = read_apps("y1_apps")
    y2s = read_apps("y2_search_apps")
    y2a = read_apps("y2_all_apps")
    r23_all = read_apps("r23_all")
    r26_all = read_apps("r26_search") | read_apps("r26_direct")

    if not y2s.issubset(y2a):
        raise ValueError(
            f"2026 all-apps Parquet misses {len(y2s - y2a):,} search apps"
        )

    # 2. Load category memberships and verify all observed IDs exist in mapping
    c1 = read_cats("y1_cats", y1)
    c2s = read_cats("y2_search_cats", y2s)
    c2a = read_cats("y2_all_cats", y2a)

    observed = set().union(
        *(set(x) for x in (list(c1.values()) + list(c2s.values()) + list(c2a.values())))
    )
    unknown = observed - universe
    if unknown:
        raise ValueError(
            f"Category IDs not found in {MAPPING_FILE}: {sorted(unknown)}. "
            "Check mapping file and CSV category column."
        )

    # 3. Partition longitudinal cohorts and save cohort size audit table
    survivor = y1 & y2s
    faded = (y1 - y2s) & y2a
    #not_retrievable = y1 - y2a
    not_retrievable = y1 - r26_all
    new_2026 = y2s - r23_all
    localized_search = (y2s - y1) & r23_all

    cohorts = {
        "search_2023": (y1, c1),
        "search_2026": (y2s, c2s),
        "survivor_2023": (survivor, c1),
        "survivor_2026": (survivor, c2s),
        "faded_2023": (faded, c1),
        "faded_2026_direct": (faded, c2a),
        "not_retrievable_2023": (not_retrievable, c1),
        "new_2026": (new_2026, c2s),
    }

    sizes = pd.DataFrame(
        [
            {
                "cohort": k,
                "apps": len(v[0]),
                "assigned_NA": sum(v[1][a] == {MISSING_CATEGORY} for a in v[0]),
            }
            for k, v in cohorts.items()
        ]
    )
    sizes.to_csv(OUT_DIR / "cohort_sizes.csv", index=False)
    print("\nCOHORT SIZES\n", sizes.to_string(index=False))
    print(
        "[INFO] Reference English-cohort counts: Survivors 54,959; "
        "Faded 51,300; Not retrievable 107,156; True New 2026 122,735 "
        f"(plus {len(localized_search):,} localized 2023 apps in 2026 search).\n"
    )

    # 4. Compute fractional category distributions & Total Variation Distance (TVD)
    comparisons = [
        ("search_2023_vs_2026", "search_2023", "search_2026"),
        ("survivor_vs_faded_2023", "survivor_2023", "faded_2023"),
        ("survivor_vs_not_retrievable_2023", "survivor_2023", "not_retrievable_2023"),
        ("survivor_vs_new_2026", "survivor_2026", "new_2026"),
        ("survivor_2023_vs_2026", "survivor_2023", "survivor_2026"),
        ("faded_2023_vs_2026", "faded_2023", "faded_2026_direct"),
    ]

    summaries = []
    for label, left, right in comparisons:
        l_ids, l_cat = cohorts[left]
        r_ids, r_cat = cohorts[right]
        if not l_ids or not r_ids:
            print(f"[SKIP] {label}: empty cohort")
            continue

        p = fractional_distribution(l_ids, l_cat, universe)
        q = fractional_distribution(r_ids, r_cat, universe)

        table = pd.DataFrame(
            {
                "category_id": p.index,
                "category_name": [names[c] for c in p.index],
                "left_share_pct": p.values * 100.0,
                "right_share_pct": q.values * 100.0,
            }
        )
        table["change_pp"] = table["right_share_pct"] - table["left_share_pct"]
        table["abs_change_pp"] = table["change_pp"].abs()
        table["relative_change_pct"] = np.where(
            table["left_share_pct"] > 0,
            table["change_pp"] / table["left_share_pct"] * 100.0,
            np.nan,
        )
        table = table.sort_values("abs_change_pp", ascending=False)

        table.to_csv(OUT_DIR / f"{label}_all_categories.csv", index=False)
        table.head(TOP_N).to_csv(OUT_DIR / f"{label}_top{TOP_N}.csv", index=False)

        # Total Variation Distance: 0.5 * sum(|p_i - q_i|), where shares are in % (divide by 200)
        tvd = float(table["abs_change_pp"].sum() / 200.0)
        summaries.append(
            {
                "comparison": label,
                "left_cohort": left,
                "right_cohort": right,
                "left_n": len(l_ids),
                "right_n": len(r_ids),
                "tvd": tvd,
                "tvd_pct": tvd * 100.0,
            }
        )
        print(
            f"[COMP] {label}: TVD={tvd:.4f}; largest change: "
            f"{table.iloc[0]['category_name']} ({table.iloc[0]['change_pp']:+.2f} pp)"
        )

    pd.DataFrame(summaries).to_csv(
        OUT_DIR / "category_composition_summary.csv", index=False
    )
    print(f"\n[DONE] Saved all category composition results to: {OUT_DIR}")


if __name__ == "__main__":
    main()
