"""
Standalone Category x Permission Prevalence Analysis (2023 vs. 2026)

This script computes observed permission request prevalences across app categories
for the 2023 and 2026 search-retrieved collections. It outputs auditable CSV
summary tables as well as a publication-ready 3-panel LaTeX table (`permission_category_table.tex`).

Key Features:
  - Fully standalone: No external companion script required (`source_module` removed).
  - Preserves zero-permission apps: Apps with no requested permissions remain in the
    denominator with an empty permission set.
  - Consistent N/A category ID handling: Uses `max(category_id)` as the N/A ID
    (matching your revised permission and description analysis scripts).
  - Regex target resolution & audit: Matches target network/location permissions by
    regex and writes candidate tables so you can verify exact names.
  - Optional category labels: Automatically uses `category_names.csv` (columns:
    `category,category_name`) if present in the working directory; otherwise defaults
    to `Category <ID>`.

Requires:
  pandas, numpy, pyarrow (or fastparquet)

Usage:
  python -u permission_category_prevalence.py
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

# ==============================================================================
# 1. CONFIGURATION & TARGET PERMISSION PATTERNS
# ==============================================================================
HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "permission_category_prevalence_results"

PATHS = {
    "y1_apps": HERE / "english_apps_2023.parquet",
    "y1_perms": HERE / "app_perm_2023.csv",
    "y1_cats": HERE / "app_cat_2023.csv",
    "y2_search_apps": HERE / "english_apps_2026.parquet",
    "y2_search_perms": HERE / "app_perm_2026.csv",
    "y2_search_cats": HERE / "app_cat_2026.csv",
    "y2_all_cats": HERE / "app_cat_2026all.csv",
    "perm_lookup": HERE / "perm_lookup.csv",        # CSV mapping permission ID -> name
    "category_names": HERE / "category_names.csv",  # Optional: category,category_name
}

# Column names in perm_lookup.csv
LOOKUP_ID_COL = "id"
LOOKUP_NAME_COL = "name"

# Ranking & Table Thresholds
MIN_CATEGORY_APPS = 30
TOP_N = 5
INCLUDE_NA_IN_RANKINGS = False

# Regex patterns searched against mapped permission *names*.
# Review `permission_name_candidates.csv` after running to verify exact matches.
TARGET_PATTERNS = {
    "internet_access": r"(?i)(?:full network access|access the internet|internet access|connect to the internet)",
    "network_state": r"(?i)(?:view network connections|access network state|network status)",
    "wifi_state": r"(?i)(?:view wi.fi connections|access wi.fi state)",
    "approx_location": r"(?i)(?:approximate location|coarse location|network.based location)",
    "precise_location": r"(?i)(?:precise location|fine location|gps)",
}

# Optional: Pin exact mapped names once candidates have been reviewed.
# Example: {"internet_access": "Have full network access", ...}
EXACT_PERMISSION_NAMES: dict[str, str] = {}


def log(*parts):
    """Print progress logs with immediate stdout flushing."""
    print("[INFO]", *parts, flush=True)


# ==============================================================================
# 2. DATA LOADING & CATEGORY MEMBERSHIP HELPERS
# ==============================================================================
def load_perm_lookup(lookup_path: Path, id_col: str, name_col: str) -> dict[int, str]:
    """Load permission ID-to-name mapping dictionary."""
    df_map = pd.read_csv(lookup_path).dropna(subset=[id_col, name_col])
    id_to_name = dict(
        zip(df_map[id_col].astype(int), df_map[name_col].astype(str).str.strip())
    )
    log(
        f"Loaded {len(id_to_name)} permission IDs -> "
        f"{len(set(id_to_name.values()))} unique permission names."
    )
    return id_to_name


def load_snapshot_perms(
    parquet_path: Path, perm_csv_path: Path, id_to_name: dict[int, str]
) -> pd.DataFrame:
    """
    Load an app snapshot and attach deduplicated permission-name sets.
    Apps with zero requested permissions are preserved with an empty set.
    """
    df_apps = pd.read_parquet(parquet_path).drop_duplicates("app_link")[["app_link"]].copy()
    df_apps["app_link"] = df_apps["app_link"].astype(str)

    if df_apps["app_link"].duplicated().any():
        raise ValueError(f"Duplicate app IDs after loading {parquet_path}")

    df_p = pd.read_csv(perm_csv_path, usecols=["app_link", "permission"]).dropna()
    df_p["perm_name"] = pd.to_numeric(df_p["permission"], errors="coerce").map(id_to_name)
    df_p["app_link"] = df_p["app_link"].astype(str)

    # Deduplicate by (app_link, perm_name) to prevent double-counting across UI groups
    df_p = df_p.dropna(subset=["perm_name"]).drop_duplicates(["app_link", "perm_name"])
    df_p = df_p[df_p["app_link"].isin(df_apps["app_link"])]

    perm_sets = df_p.groupby("app_link")["perm_name"].apply(set).rename("perm_set")
    df_merged = df_apps.merge(perm_sets, on="app_link", how="left")
    df_merged["perm_set"] = df_merged["perm_set"].apply(
        lambda x: x if isinstance(x, set) else set()
    )
    return df_merged[["app_link", "perm_set"]]


def category_memberships(path: Path, app_ids: set[str], na_id: int) -> pd.DataFrame:
    """Load, filter, and deduplicate app-to-category mappings, assigning missing apps to `na_id`."""
    d = pd.read_csv(path)
    if not {"app_link", "category"}.issubset(d.columns):
        raise ValueError(f"{path} must contain columns: app_link, category")

    d = d.dropna(subset=["app_link"]).copy()
    d["app_link"] = d["app_link"].astype(str)
    d = d[d["app_link"].isin(app_ids)].copy()
    d["category"] = pd.to_numeric(d["category"], errors="coerce").fillna(na_id).astype(int)
    d = d.drop_duplicates(["app_link", "category"])

    absent = set(app_ids) - set(d["app_link"])
    if absent:
        d = pd.concat(
            [d, pd.DataFrame({"app_link": list(absent), "category": na_id})],
            ignore_index=True,
        )
    return d


# ==============================================================================
# 3. TARGET RESOLUTION & PREVALENCE COMPUTATION
# ==============================================================================
def resolve_targets(names: set[str]) -> tuple[dict[str, str | None], pd.DataFrame]:
    """Match target permission regexes against observed mapped permission names."""
    candidates = []
    selected: dict[str, str | None] = {}

    for key, pattern in TARGET_PATTERNS.items():
        found = sorted(n for n in names if re.search(pattern, n))
        for name in found:
            candidates.append({"target": key, "candidate_permission_name": name})

        exact = EXACT_PERMISSION_NAMES.get(key)
        if exact is not None:
            if exact not in names:
                raise ValueError(
                    f"{key}: exact name {exact!r} absent from mapped permissions"
                )
            selected[key] = exact
        elif len(found) == 1:
            selected[key] = found[0]
        else:
            selected[key] = None
            log(
                f"Target '{key}' has {len(found)} candidate names; "
                "set EXACT_PERMISSION_NAMES to select one."
            )

    return selected, pd.DataFrame(
        candidates, columns=["target", "candidate_permission_name"]
    )


def prevalence_by_category(
    apps: pd.DataFrame,
    mem: pd.DataFrame,
    year: int,
    na_id: int,
    targets: dict[str, str | None],
) -> pd.DataFrame:
    """
    Compute per-category request counts and percentages for resolved target permissions
    as well as joint network and joint location request rates.
    """
    memberships = mem.merge(apps, on="app_link", how="inner", validate="many_to_one")
    rows = []

    for cat, g in memberships.groupby("category", sort=True):
        sets = g["perm_set"].tolist()
        n = len(sets)
        row = {
            "year": year,
            "category": int(cat),
            "is_na": int(cat) == na_id,
            "n_apps": n,
        }

        for key, name in targets.items():
            if name is not None:
                hits = sum(name in s for s in sets)
                row[f"{key}_n"] = hits
                row[f"{key}_pct"] = 100.0 * hits / n

        if targets.get("internet_access") and targets.get("network_state"):
            x, y = targets["internet_access"], targets["network_state"]
            hits = sum(x in s and y in s for s in sets)
            row["both_network_n"] = hits
            row["both_network_pct"] = 100.0 * hits / n

        if targets.get("approx_location") and targets.get("precise_location"):
            x, y = targets["approx_location"], targets["precise_location"]
            hits = sum(x in s and y in s for s in sets)
            row["both_location_n"] = hits
            row["both_location_pct"] = 100.0 * hits / n

        rows.append(row)

    return pd.DataFrame(rows)


# ==============================================================================
# 4. LATEX TABLE GENERATION
# ==============================================================================
def latex_escape(x) -> str:
    """Escape special LaTeX characters in category and permission names."""
    s = str(x)
    for old, new in [
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("_", r"\_"),
        ("#", r"\#"),
    ]:
        s = s.replace(old, new)
    return s


def build_latex(
    summary: pd.DataFrame, location: pd.DataFrame, network: pd.DataFrame
) -> str:
    """Build a three-panel LaTeX table summarizing 2026 category permission prevalences."""
    out = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\small",
        r"\caption{Common and category-specific permission requests in the 2026 search-retrieved collection}",
        r"\label{tab:category_permission_prevalence}",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Panel / Permission & Category & $N$ & Prevalence (\%) & Categories $\geq50\%$ & Categories $\geq75\%$ \\",
        r"\midrule",
    ]

    # Panel 1: Common permissions across categories
    for _, r in summary.head(8).iterrows():
        out.append(
            f"Common & {latex_escape(r.permission_name)} & -- & "
            f"{r.overall_prevalence_pct:.1f} & {int(r.categories_ge_50)} & "
            f"{int(r.categories_ge_75)} \\"
        )

    # Panel 2: Categories with high approximate & precise location requests
    out += [
        r"\midrule",
        r"\multicolumn{6}{l}{\textit{Location: categories with both approximate and precise requests $\geq75\%$}} \\",
        r"\midrule",
    ]
    for _, r in location.head(TOP_N).iterrows():
        out.append(
            f"Location & {latex_escape(r.category_label)} & {int(r.n_apps)} & "
            f"{r.approx_location_pct:.1f} / {r.precise_location_pct:.1f} & -- & -- \\"
        )
    if location.empty:
        out.append(r"No category met both location thresholds & -- & -- & -- & -- & -- \\")

    # Panel 3: Top categories requesting both network permissions
    out += [
        r"\midrule",
        r"\multicolumn{6}{l}{\textit{Network: highest prevalence of both network permissions}} \\",
        r"\midrule",
    ]
    for _, r in network.head(TOP_N).iterrows():
        out.append(
            f"Network & {latex_escape(r.category_label)} & {int(r.n_apps)} & "
            f"{r.both_network_pct:.1f} & -- & -- \\"
        )
    if network.empty:
        out.append(r"Network targets unresolved & -- & -- & -- & -- & -- \\")

    out += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\vspace{2pt}",
        r"\begin{minipage}{0.98\textwidth}\footnotesize",
        (
            r"Common permissions are ranked by the number of eligible categories with prevalence $\geq75\%$ "
            r"(ties by $\geq50\%$, then overall prevalence). Location values show approximate/precise prevalence, "
            r"respectively. Network values show the percentage requesting both selected network permissions. "
            f"Only categories with at least {MIN_CATEGORY_APPS} apps are ranked; N/A is excluded from rankings. "
            r"Multiple-category apps are included in each assigned category. These are observed requests, not verified permission use."
        ),
        r"\end{minipage}",
        r"\end{table*}",
    ]
    return "\n".join(out) + "\n"


# ==============================================================================
# 5. MAIN EXECUTION PIPELINE
# ==============================================================================
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load permission lookup and 2023 / 2026 search snapshots
    id_to_name = load_perm_lookup(PATHS["perm_lookup"], LOOKUP_ID_COL, LOOKUP_NAME_COL)
    a = load_snapshot_perms(PATHS["y1_apps"], PATHS["y1_perms"], id_to_name)
    b = load_snapshot_perms(PATHS["y2_search_apps"], PATHS["y2_search_perms"], id_to_name)

    # 2. Load category memberships (highest ID is N/A)
    cat_files = [PATHS["y1_cats"], PATHS["y2_search_cats"], PATHS["y2_all_cats"]]
    raw_cats = pd.concat(
        [pd.to_numeric(pd.read_csv(f)["category"], errors="coerce") for f in cat_files]
    ).dropna()
    na_id = int(raw_cats.max()) if len(raw_cats) else 0
    log("Assigned N/A category ID:", na_id)

    ma = category_memberships(PATHS["y1_cats"], set(a["app_link"]), na_id)
    mb = category_memberships(PATHS["y2_search_cats"], set(b["app_link"]), na_id)

    # 3. Resolve target permission names and save audit tables
    names = set().union(*a["perm_set"], *b["perm_set"])
    selected, candidates = resolve_targets(names)
    candidates.to_csv(OUT_DIR / "permission_name_candidates.csv", index=False)
    pd.DataFrame(
        [
            {
                "target": k,
                "selected_permission_name": v or "",
                "resolved": v is not None,
            }
            for k, v in selected.items()
        ]
    ).to_csv(OUT_DIR / "selected_permissions.csv", index=False)
    log("Resolved targets:", selected)

    # 4. Compute category-level prevalence for target permissions (2023 & 2026)
    cat = pd.concat(
        [
            prevalence_by_category(a, ma, 2023, na_id, selected),
            prevalence_by_category(b, mb, 2026, na_id, selected),
        ],
        ignore_index=True,
    )
    cat.to_csv(OUT_DIR / "category_target_prevalence_2023_2026.csv", index=False)

    # 5. Compute prevalence of EVERY permission in each category (sparse explosion)
    all_rows = []
    for year, apps, mem in [(2023, a, ma), (2026, b, mb)]:
        expanded = mem.merge(apps, on="app_link", validate="many_to_one")
        counts = expanded.groupby("category").size().to_dict()
        exploded = expanded[["category", "perm_set"]].explode("perm_set").dropna(subset=["perm_set"])
        hit = exploded.groupby(["category", "perm_set"]).size()
        for (category, permission), n in hit.items():
            all_rows.append(
                {
                    "year": year,
                    "category": int(category),
                    "permission": permission,
                    "n_apps": counts[category],
                    "n_requesting": int(n),
                    "prevalence_pct": 100.0 * n / counts[category],
                }
            )
    allprev = pd.DataFrame(all_rows)
    allprev.to_csv(OUT_DIR / "all_category_permission_prevalence.csv", index=False)

    # 6. Rank common permissions & top location/network categories for 2026
    eligible = cat[(cat["year"] == 2026) & (cat["n_apps"] >= MIN_CATEGORY_APPS)]
    if not INCLUDE_NA_IN_RANKINGS:
        eligible = eligible[~eligible["is_na"]]
    valid = set(eligible["category"])

    v = allprev[(allprev["year"] == 2026) & allprev["category"].isin(valid)]
    overall = {n: sum(n in s for s in b["perm_set"]) * 100.0 / len(b) for n in names}
    grouped = v.groupby("permission")

    summary_rows = []
    for permission in sorted(names):
        g = (
            grouped.get_group(permission)
            if permission in grouped.groups
            else pd.DataFrame(columns=["prevalence_pct"])
        )
        summary_rows.append(
            {
                "permission_name": permission,
                "overall_prevalence_pct": overall[permission],
                "eligible_categories": len(valid),
                "categories_ge_50": int((g["prevalence_pct"] >= 50).sum()),
                "categories_ge_75": int((g["prevalence_pct"] >= 75).sum()),
            }
        )
    summary = pd.DataFrame(summary_rows).sort_values(
        ["categories_ge_75", "categories_ge_50", "overall_prevalence_pct"],
        ascending=False,
    )
    summary.to_csv(OUT_DIR / "common_permissions_across_categories.csv", index=False)

    # Optional human-readable category labels from category_names.csv
    label_map: dict[int, str] = {}
    label_path = PATHS["category_names"]
    if label_path.exists():
        lab = pd.read_csv(label_path)
        if {"category", "category_name"}.issubset(lab.columns):
            label_map = dict(
                zip(lab["category"].astype(int), lab["category_name"].astype(str))
            )

    def add_labels(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["category_label"] = df["category"].map(
            lambda c: label_map.get(c, f"Category {c}")
        )
        return df

    loc = add_labels(eligible)
    if {"approx_location_pct", "precise_location_pct"}.issubset(loc.columns):
        loc = loc[
            (loc["approx_location_pct"] >= 75) & (loc["precise_location_pct"] >= 75)
        ].sort_values(["both_location_pct", "n_apps"], ascending=False)
    else:
        loc = loc.iloc[0:0]
    loc.to_csv(OUT_DIR / "location_categories_both_ge75.csv", index=False)

    net = add_labels(eligible)
    if "both_network_pct" in net.columns:
        net = net.sort_values(["both_network_pct", "n_apps"], ascending=False)
    else:
        net = net.iloc[0:0]
    net.to_csv(OUT_DIR / "network_categories_ranked.csv", index=False)

    # 7. Write LaTeX table
    (OUT_DIR / "permission_category_table.tex").write_text(
        build_latex(summary, loc, net), encoding="utf-8"
    )
    log("Saved results to:", OUT_DIR)

    if any(v is None for v in selected.values()):
        log(
            "WARNING: Some target permissions were unresolved. "
            "Review permission_name_candidates.csv, set EXACT_PERMISSION_NAMES, and rerun."
        )


if __name__ == "__main__":
    main()
