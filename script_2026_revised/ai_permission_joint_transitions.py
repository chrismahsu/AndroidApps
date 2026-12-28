"""
Standalone Joint Within-App Transitions: AI Mentions vs. Audio/Camera Permissions

This script analyzes paired Search Survivors (apps present in both the 2023 and
2026 search-retrieved collections) to measure joint longitudinal transitions
between AI description mentions and audio/camera permission requests.

Key Features:
  - Fully standalone: Embeds the AI keyword dictionary, permission ID-to-name
    mapping, and name-based deduplication directly—no external scripts required.
  - Preserves zero-permission apps: Apps without permission records remain in the
    cohort with empty permission sets.
  - Exact small-cell inference: Computes Fisher's exact test and Haldane-Anscombe
    corrected odds ratios with 95% confidence intervals (no chi-square approximations).

Requires:
  pandas, numpy, scipy, statsmodels, pyarrow (or fastparquet)

Usage:
  python -u ai_permission_joint_transitions.py
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from statsmodels.stats.contingency_tables import Table2x2

# ==============================================================================
# 1. CONFIGURATION, PERMISSION TARGETS & AI DICTIONARY
# ==============================================================================
ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "ai_permission_joint_transitions_results"

PATHS = {
    "y1_apps": ROOT / "english_apps_2023.parquet",
    "y1_perms": ROOT / "app_perm_2023.csv",
    "y2_search_apps": ROOT / "english_apps_2026.parquet",
    "y2_search_perms": ROOT / "app_perm_2026.csv",
    "perm_lookup": ROOT / "perm_lookup.csv",  # CSV mapping permission ID -> name
}

# Column names in perm_lookup.csv
LOOKUP_ID_COL = "id"
LOOKUP_NAME_COL = "name"

# Exact mapped permission names in perm_lookup.csv to track
AUDIO_NAME = "record audio"
CAMERA_NAME = "take pictures and videos"

# AI keyword & phrase list (matched case-insensitively with whole-word boundaries)
AI_KEYWORDS = [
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
]


# ==============================================================================
# 2. DATA LOADING & FEATURE EXTRACTION
# ==============================================================================
def load_perm_lookup(lookup_path: Path, id_col: str, name_col: str) -> dict[int, str]:
    """Load permission ID-to-name mapping dictionary."""
    df_map = pd.read_csv(lookup_path).dropna(subset=[id_col, name_col])
    id_to_name = dict(
        zip(df_map[id_col].astype(int), df_map[name_col].astype(str).str.strip())
    )
    print(
        f"[INFO] Loaded {len(id_to_name)} permission IDs -> "
        f"{len(set(id_to_name.values()))} unique permission names.",
        flush=True,
    )
    return id_to_name


def load_year(
    year: int,
    apps_path: Path,
    perms_path: Path,
    id_to_name: dict[int, str],
    ai_re: re.Pattern,
) -> pd.DataFrame:
    """
    Load an app snapshot, attach deduplicated permission sets (retaining 0-permission
    apps), and compute binary indicators for AI mentions, audio, and camera requests.
    """
    # 1. Master app universe & descriptions
    desc = pd.read_parquet(apps_path, columns=["app_link", "app_description"])
    desc = desc.dropna(subset=["app_link"]).copy()
    desc["app_link"] = desc["app_link"].astype(str)
    desc = desc.drop_duplicates("app_link")

    # 2. Load and deduplicate mapped permission names per app
    df_p = pd.read_csv(perms_path, usecols=["app_link", "permission"]).dropna()
    df_p["perm_name"] = pd.to_numeric(df_p["permission"], errors="coerce").map(id_to_name)
    df_p["app_link"] = df_p["app_link"].astype(str)
    df_p = df_p.dropna(subset=["perm_name"]).drop_duplicates(["app_link", "perm_name"])
    df_p = df_p[df_p["app_link"].isin(desc["app_link"])]

    perm_sets = df_p.groupby("app_link")["perm_name"].apply(set).rename("perm_set")
    d = desc.merge(perm_sets, on="app_link", how="left", validate="one_to_one")
    d["perm_set"] = d["perm_set"].apply(lambda x: x if isinstance(x, set) else set())

    if d["app_link"].duplicated().any():
        raise ValueError(f"{year}: duplicate app_link detected after merging permissions")

    # 3. Binary feature indicators
    d["ai"] = (
        d["app_description"]
        .fillna("")
        .astype(str)
        .map(lambda s: int(bool(ai_re.search(s))))
    )
    for key, name in [("audio", AUDIO_NAME), ("camera", CAMERA_NAME)]:
        d[key] = d["perm_set"].map(lambda x: int(name in x))

    return d[["app_link", "ai", "audio", "camera"]]


# ==============================================================================
# 3. TRANSITION STATE & CONTINGENCY TABLE HELPERS
# ==============================================================================
def transition_state(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Encode binary (2023, 2026) pairs into transition labels: 0->0, 0->1, 1->0, 1->1."""
    return np.select(
        [(a == 0) & (b == 0), (a == 0) & (b == 1), (a == 1) & (b == 0), (a == 1) & (b == 1)],
        ["0->0", "0->1", "1->0", "1->1"],
        default="?",
    )


def paired_table(df: pd.DataFrame, permission: str) -> dict:
    """
    Evaluate whether AI adoption (0->1) is associated with adding a permission (0->1)
    among Search Survivors that initially neither mentioned AI nor requested the permission.
    Uses Fisher's exact test and Haldane-Anscombe adjustment when zero cells occur.
    """
    eligible = df[(df["ai_23"] == 0) & (df[f"{permission}_23"] == 0)].copy()
    exposed = eligible["ai_26"] == 1
    outcome = eligible[f"{permission}_26"] == 1

    a = int((exposed & outcome).sum())
    b = int((exposed & ~outcome).sum())
    c = int((~exposed & outcome).sum())
    d = int((~exposed & ~outcome).sum())
    n1 = a + b
    n0 = c + d

    tab = np.array([[a, b], [c, d]])
    p = float(fisher_exact(tab).pvalue) if n1 and n0 else np.nan

    # Apply Haldane-Anscombe (+0.5) correction only when zero cells are present
    adjusted = tab.astype(float) + (0.5 if np.any(tab == 0) else 0.0)
    odds = Table2x2(adjusted)

    return {
        "permission": permission,
        "n_eligible": len(eligible),
        "ai_adopted_and_permission_added": a,
        "ai_adopted_no_permission_addition": b,
        "no_ai_adoption_permission_added": c,
        "neither_adopted": d,
        "ai_adopters_n": n1,
        "stable_non_ai_n": n0,
        "permission_add_pct_ai_adopters": 100.0 * a / n1 if n1 else np.nan,
        "permission_add_pct_stable_non_ai": 100.0 * c / n0 if n0 else np.nan,
        "risk_difference_pp": 100.0 * (a / n1 - c / n0) if n1 and n0 else np.nan,
        "odds_ratio": float(odds.oddsratio) if n1 and n0 else np.nan,
        "or_ci_low": float(odds.oddsratio_confint()[0]) if n1 and n0 else np.nan,
        "or_ci_high": float(odds.oddsratio_confint()[1]) if n1 and n0 else np.nan,
        "fisher_p_raw": p,
    }


# ==============================================================================
# 4. MAIN EXECUTION PIPELINE
# ==============================================================================
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load permission lookup and validate target permission names
    id_to_name = load_perm_lookup(PATHS["perm_lookup"], LOOKUP_ID_COL, LOOKUP_NAME_COL)
    names = set(id_to_name.values())
    for name in (AUDIO_NAME, CAMERA_NAME):
        if name not in names:
            raise ValueError(
                f"Permission name {name!r} not found in {PATHS['perm_lookup'].name}. "
                "Check exact spelling."
            )

    # 2. Compile AI regex (longest-first non-overlapping whole-word/phrase matching)
    words = sorted(set(AI_KEYWORDS), key=lambda w: (-len(w), w))
    ai_re = re.compile(r"\b(?:" + "|".join(map(re.escape, words)) + r")\b", re.IGNORECASE)

    # 3. Load 2023 and 2026 search snapshots and restrict to paired Search Survivors
    a = load_year(2023, PATHS["y1_apps"], PATHS["y1_perms"], id_to_name, ai_re)
    b = load_year(2026, PATHS["y2_search_apps"], PATHS["y2_search_perms"], id_to_name, ai_re)
    df = a.merge(b, on="app_link", how="inner", suffixes=("_23", "_26"), validate="one_to_one")

    print(f"[INFO] Search Survivors with paired records: {len(df)}", flush=True)
    if df.empty:
        raise ValueError("No shared app IDs found. Check app_link formatting and input datasets.")

    # 4. Compute 2023 -> 2026 transition states for AI, audio, and camera
    df["ai_transition"] = transition_state(df["ai_23"].to_numpy(), df["ai_26"].to_numpy())
    df["audio_transition"] = transition_state(
        df["audio_23"].to_numpy(), df["audio_26"].to_numpy()
    )
    df["camera_transition"] = transition_state(
        df["camera_23"].to_numpy(), df["camera_26"].to_numpy()
    )

    states = ["0->0", "0->1", "1->0", "1->1"]

    # 5. Export full 4x4 transition cross-tabulation (including zero cells)
    detailed = []
    for permission in ["audio", "camera"]:
        tab = pd.crosstab(df["ai_transition"], df[f"{permission}_transition"]).reindex(
            index=states, columns=states, fill_value=0
        )
        for ai_state in states:
            for perm_state in states:
                detailed.append(
                    {
                        "permission": permission,
                        "ai_transition": ai_state,
                        "permission_transition": perm_state,
                        "n_apps": int(tab.loc[ai_state, perm_state]),
                    }
                )
    pd.DataFrame(detailed).to_csv(OUT_DIR / "joint_transition_4x4.csv", index=False)

    # 6. Export conditional permission transition rates by AI transition state
    summary = []
    for permission in ["audio", "camera"]:
        for ai_state in states:
            sub = df[df["ai_transition"] == ai_state]
            n = len(sub)
            counts = sub[f"{permission}_transition"].value_counts()
            summary.append(
                {
                    "permission": permission,
                    "ai_transition": ai_state,
                    "n_apps": n,
                    **{f"permission_{s}_n": int(counts.get(s, 0)) for s in states},
                    "permission_added_pct_all": 100.0 * counts.get("0->1", 0) / n if n else np.nan,
                    "permission_removed_pct_all": 100.0 * counts.get("1->0", 0) / n if n else np.nan,
                    "permission_changed_pct_all": 100.0
                    * (counts.get("0->1", 0) + counts.get("1->0", 0))
                    / n
                    if n
                    else np.nan,
                }
            )
    pd.DataFrame(summary).to_csv(
        OUT_DIR / "conditional_permission_transitions.csv", index=False
    )

    # 7. Export focused 2x2 association table (AI adoption vs. permission addition)
    focus = [paired_table(df, perm) for perm in ["audio", "camera"]]
    pd.DataFrame(focus).to_csv(OUT_DIR / "ai_adoption_permission_adoption.csv", index=False)

    print(f"[DONE] Saved three CSV reports in: {OUT_DIR}", flush=True)
    print(
        "[NOTE] Fisher exact p-values are exploratory and unadjusted across the two permissions.",
        flush=True,
    )


if __name__ == "__main__":
    main()
