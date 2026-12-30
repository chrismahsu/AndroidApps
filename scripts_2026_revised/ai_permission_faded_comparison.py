"""
Standalone Joint AI-Mention & Audio/Camera Permission Adoption: Survivors vs. Faded

This script compares longitudinal AI mention adoption (0->1) and audio/camera
permission adoption (0->1) between Search Survivors (2023 search -> 2026 search)
and Direct-Lookup Faded apps (2023 search -> 2026 direct lookup), adjusting for
baseline 2023 multi-label category memberships.

Key Features:
  - Fully standalone: Embeds all data loaders, permission ID-to-name mapping,
    the AI keyword dictionary, multi-hot QR design builders, and GLM models
    directly—no external companion scripts required.
  - Cohort-specific & interaction models: Fits separate category-adjusted Binomial
    GLMs for Survivors and Faded apps, plus a pooled cohort-by-AI-adoption
    interaction model using orthogonalized QR category selection.
  - Flexible category mapping: Reads `category_mapping.csv` (headerless `ID,name`)
    if present, and safely falls back to `ID_<id>` labels if absent.

Requires:
  pandas, numpy, scipy, statsmodels, pyarrow (or fastparquet)

Usage:
  python -u ai_permission_faded_comparison.py
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.linalg import qr
from statsmodels.stats.multitest import multipletests

# ==============================================================================
# 1. CONFIGURATION, PERMISSION TARGETS & AI DICTIONARY
# ==============================================================================
HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "ai_permission_faded_comparison_results"

PATHS = {
    "y1_apps": HERE / "english_apps_2023.parquet",
    "y1_perms": HERE / "app_perm_2023.csv",
    "y1_cats": HERE / "app_cat_2023.csv",
    "y2_search_apps": HERE / "english_apps_2026.parquet",
    "y2_search_perms": HERE / "app_perm_2026.csv",
    "y2_all_apps": HERE / "english_apps_2026all.parquet",
    "y2_all_perms": HERE / "app_perm_2026all.csv",
    "perm_lookup": HERE / "perm_lookup.csv",          # CSV mapping permission ID -> name
    "category_mapping": HERE / "category_mapping.csv",  # Headerless CSV: category_id,name
}

# Column names in perm_lookup.csv
LOOKUP_ID_COL = "id"
LOOKUP_NAME_COL = "name"

# Exact mapped permission names in perm_lookup.csv to analyze
AUDIO_NAME = "record audio"
CAMERA_NAME = "take pictures and videos"

# Model & Descriptive Thresholds
MIN_CATEGORY_N = 30
MAX_ITER = 100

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
# 2. DATA LOADING & CATEGORY MAPPING HELPERS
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
    apps), and extract binary indicators for AI mentions, audio, and camera requests.
    """
    desc = pd.read_parquet(apps_path, columns=["app_link", "app_description"])
    desc = desc.dropna(subset=["app_link"]).copy()
    desc["app_link"] = desc["app_link"].astype(str)
    desc = desc.drop_duplicates("app_link")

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

    d["ai"] = (
        d["app_description"]
        .fillna("")
        .astype(str)
        .map(lambda s: int(bool(ai_re.search(s))))
    )
    for key, name in [("audio", AUDIO_NAME), ("camera", CAMERA_NAME)]:
        d[key] = d["perm_set"].map(lambda x: int(name in x))

    return d[["app_link", "ai", "audio", "camera"]]


def load_category_map(mapping_path: Path) -> dict[int, str]:
    """
    Load headerless two-column category mapping (e.g., `1,ART_AND_DESIGN; 50,N/A`).
    Falls back to an empty dict (with warning) if `category_mapping.csv` is absent.
    """
    if not mapping_path.exists():
        print(
            f"[WARNING] {mapping_path.name} not found; falling back to numeric ID_<id> labels.",
            flush=True,
        )
        return {}

    d = pd.read_csv(
        mapping_path, header=None, names=["category", "category_name"], keep_default_na=False
    )
    d["category"] = pd.to_numeric(d["category"], errors="coerce")
    d = d.dropna(subset=["category"]).copy()
    d["category"] = d["category"].astype(int)
    if d["category"].duplicated().any():
        raise ValueError(f"Duplicate category IDs found in {mapping_path.name}")
    return dict(zip(d["category"], d["category_name"].astype(str)))


def load_memberships(path: Path, app_ids: set[str], na_id: int) -> pd.DataFrame:
    """Load and deduplicate baseline 2023 category memberships, assigning missing apps to `na_id`."""
    d = pd.read_csv(path)
    if not {"app_link", "category"}.issubset(d.columns):
        raise ValueError(f"{path} must contain columns: app_link, category")

    d = d.dropna(subset=["app_link"]).copy()
    d["app_link"] = d["app_link"].astype(str)
    d = d[d["app_link"].isin(app_ids)]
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
# 3. DESIGN MATRIX & LOGISTIC REGRESSION HELPERS
# ==============================================================================
def eligible_frame(paired: pd.DataFrame, permission: str) -> pd.DataFrame:
    """Filter paired apps to those with neither AI mentions nor `permission` in 2023."""
    d = paired[(paired["ai_23"] == 0) & (paired[f"{permission}_23"] == 0)].copy()
    d["ai_adopted"] = d["ai_26"].astype(int)
    d["permission_added"] = d[f"{permission}_26"].astype(int)
    return d


def build_design(
    df: pd.DataFrame, mem: pd.DataFrame, cat_names: dict[int, str]
) -> tuple[np.ndarray, list[str]]:
    """
    Construct full-rank multi-hot design matrix for baseline 2023 category memberships.
    Uses pivoted QR decomposition to drop constant or linearly dependent categories.
    """
    cats = sorted(set(mem["category"]))
    index = pd.Index(df["app_link"])
    rows = index.get_indexer(mem["app_link"])
    col_index = {cat: i for i, cat in enumerate(cats)}

    matrix = np.zeros((len(df), len(cats)), dtype=np.float64)
    matrix[rows, mem["category"].map(col_index).to_numpy()] = 1.0

    varying = np.flatnonzero((matrix.sum(axis=0) > 0) & (matrix.sum(axis=0) < len(df)))
    matrix = matrix[:, varying]
    cats = [cats[j] for j in varying]

    base = np.column_stack([np.ones(len(df)), df["ai_adopted"].to_numpy(float)])
    full = np.column_stack([base, matrix])
    _, r, piv = qr(full, mode="economic", pivoting=True)
    diag = np.abs(np.diag(r))
    rank = int(np.sum(diag > max(diag[0], 1.0) * 1e-10)) if len(diag) else 0
    keep = set(piv[:rank])

    if not {0, 1}.issubset(keep):
        raise ValueError("AI adoption is perfectly collinear with category indicators")

    chosen = [j for j in range(matrix.shape[1]) if (j + 2) in keep]
    names = ["intercept", "ai_adopted"] + [
        f"cat_{cats[j]}_{cat_names.get(cats[j], 'Unknown')}" for j in chosen
    ]
    return np.column_stack([base, matrix[:, chosen]]), names


def run_one(
    paired: pd.DataFrame,
    all_mem: pd.DataFrame,
    permission: str,
    cat_names: dict[int, str],
) -> tuple[dict, list[dict], pd.DataFrame]:
    """
    Fit a category-adjusted Binomial GLM for `permission` adoption within a single cohort,
    and compute marginally standardized predicted probabilities and category-level rates.
    """
    eligible = eligible_frame(paired, permission)
    if eligible.empty:
        raise ValueError(f"No eligible apps found for {permission}")

    mem = all_mem[all_mem["app_link"].isin(eligible["app_link"])]
    X, names = build_design(eligible, mem, cat_names)
    y = eligible["permission_added"].to_numpy(int)

    model = sm.GLM(y, X, family=sm.families.Binomial()).fit(maxiter=MAX_ITER, disp=0)
    if not model.converged:
        print(f"[WARNING] {permission} logistic regression did not converge", flush=True)

    beta = float(model.params[1])
    lo, hi = model.conf_int()[1]

    # Marginal standardization over observed baseline category profiles
    X0 = X.copy()
    X0[:, 1] = 0.0
    X1 = X.copy()
    X1[:, 1] = 1.0
    p0 = float(model.predict(X0).mean())
    p1 = float(model.predict(X1).mean())

    a = int(((eligible["ai_adopted"] == 1) & (eligible["permission_added"] == 1)).sum())
    b = int(((eligible["ai_adopted"] == 1) & (eligible["permission_added"] == 0)).sum())
    c = int(((eligible["ai_adopted"] == 0) & (eligible["permission_added"] == 1)).sum())
    d = int(((eligible["ai_adopted"] == 0) & (eligible["permission_added"] == 0)).sum())
    unadj_or = (a * d) / (b * c) if (b * c) else np.nan

    summary = {
        "permission": permission,
        "n_eligible": len(eligible),
        "n_ai_adopters": a + b,
        "n_stable_non_ai": c + d,
        "unadjusted_or": unadj_or,
        "unadjusted_permission_add_pct_ai": 100.0 * a / (a + b) if (a + b) else np.nan,
        "unadjusted_permission_add_pct_non_ai": 100.0 * c / (c + d) if (c + d) else np.nan,
        "category_adjusted_or": float(np.exp(beta)),
        "adjusted_or_ci_low": float(np.exp(lo)),
        "adjusted_or_ci_high": float(np.exp(hi)),
        "adjusted_p_raw": float(model.pvalues[1]),
        "adjusted_predicted_pct_if_no_ai_adoption": 100.0 * p0,
        "adjusted_predicted_pct_if_ai_adoption": 100.0 * p1,
        "adjusted_risk_difference_pp": 100.0 * (p1 - p0),
        "n_category_indicators": len(names) - 2,
        "model_converged": bool(model.converged),
    }

    # Descriptive category-specific joint adoption rates
    merged = mem.merge(
        eligible[["app_link", "ai_adopted", "permission_added"]],
        on="app_link",
        validate="many_to_one",
    )
    rows = []
    for cat, g in merged.groupby("category"):
        exposed = g[g["ai_adopted"] == 1]
        other = g[g["ai_adopted"] == 0]
        rows.append(
            {
                "permission": permission,
                "category": int(cat),
                "category_name": cat_names.get(int(cat), f"ID_{cat}"),
                "n_eligible": len(g),
                "n_ai_adopters": len(exposed),
                "n_stable_non_ai": len(other),
                "permission_add_pct_ai_adopters": 100.0 * exposed["permission_added"].mean()
                if len(exposed)
                else np.nan,
                "permission_add_pct_stable_non_ai": 100.0 * other["permission_added"].mean()
                if len(other)
                else np.nan,
                "risk_difference_pp": 100.0
                * (exposed["permission_added"].mean() - other["permission_added"].mean())
                if len(exposed) and len(other)
                else np.nan,
                "meets_min_category_n": len(g) >= MIN_CATEGORY_N,
            }
        )

    coef_df = pd.DataFrame(
        {"term": names, "coefficient": model.params, "p_raw": model.pvalues}
    )
    return summary, rows, coef_df


# ==============================================================================
# 4. MAIN EXECUTION PIPELINE
# ==============================================================================
def run():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load category labels and permission ID-to-name mapping
    cat_names = load_category_map(PATHS["category_mapping"])
    id_to_name = load_perm_lookup(PATHS["perm_lookup"], LOOKUP_ID_COL, LOOKUP_NAME_COL)

    mapped_names = set(id_to_name.values())
    for name in (AUDIO_NAME, CAMERA_NAME):
        if name not in mapped_names:
            raise ValueError(
                f"Unknown permission name {name!r}. Check spelling in {PATHS['perm_lookup'].name}."
            )

    # 2. Compile AI regex (longest-first non-overlapping whole-word/phrase matching)
    words = sorted(set(AI_KEYWORDS), key=lambda w: (-len(w), w))
    ai_re = re.compile(r"\b(?:" + "|".join(map(re.escape, words)) + r")\b", re.IGNORECASE)

    # 3. Load 2023 baseline, 2026 search, and 2026 all-apps snapshots
    old = load_year(2023, PATHS["y1_apps"], PATHS["y1_perms"], id_to_name, ai_re)
    search = load_year(
        2026, PATHS["y2_search_apps"], PATHS["y2_search_perms"], id_to_name, ai_re
    )
    all26 = load_year(
        2026, PATHS["y2_all_apps"], PATHS["y2_all_perms"], id_to_name, ai_re
    )

    old_ids = set(old["app_link"])
    search_ids = set(search["app_link"])
    all_ids = set(all26["app_link"])

    cohorts = {
        "Survivor": old_ids & search_ids,           # Present in 2023 and 2026 search
        "Faded": (old_ids & all_ids) - search_ids,  # Present in 2023, missed by 2026 search, recovered via direct lookup
    }

    paired: dict[str, pd.DataFrame] = {}
    for cohort, ids in cohorts.items():
        a = old[old["app_link"].isin(ids)]
        b = (search if cohort == "Survivor" else all26)
        b = b[b["app_link"].isin(ids)]
        paired[cohort] = a.merge(
            b, on="app_link", suffixes=("_23", "_26"), validate="one_to_one"
        )
        print(f"[INFO] {cohort} paired apps: {len(paired[cohort])}", flush=True)
        if paired[cohort].empty:
            raise ValueError(f"Empty cohort: {cohort}")

    # 4. Determine N/A category ID and load baseline 2023 category memberships
    raw_cats = pd.read_csv(PATHS["y1_cats"])
    valid_cat_ids = pd.to_numeric(raw_cats["category"], errors="coerce").dropna()
    default_na = (
        int(valid_cat_ids.max())
        if len(valid_cat_ids)
        else (max(cat_names) if cat_names else 0)
    )
    na_id = next(
        (k for k, v in cat_names.items() if v.strip().upper() == "N/A"),
        default_na,
    )
    print(f"[INFO] Assigned N/A category ID: {na_id}", flush=True)

    mem = load_memberships(PATHS["y1_cats"], set().union(*cohorts.values()), na_id)

    # 5. Fit separate category-adjusted models by cohort and permission
    summaries = []
    cat_rows = []
    coef_rows = []
    eligible_frames = []

    for cohort in ("Survivor", "Faded"):
        for permission in ("audio", "camera"):
            print(f"[INFO] Fitting cohort model: {cohort} x {permission}", flush=True)
            result, rows, coefficients = run_one(
                paired[cohort], mem, permission, cat_names
            )
            result["cohort"] = cohort
            summaries.append(result)

            for row in rows:
                row["cohort"] = cohort
            cat_rows.extend(rows)

            coefficients.insert(0, "permission", permission)
            coefficients.insert(0, "cohort", cohort)
            coef_rows.append(coefficients)

            d = eligible_frame(paired[cohort], permission)
            d["cohort"] = cohort
            d["permission"] = permission
            eligible_frames.append(
                d[["app_link", "cohort", "permission", "ai_adopted", "permission_added"]]
            )

    # Save cohort-level summary, category breakdown, model coefficients, and 2x2 counts
    res_df = pd.DataFrame(summaries)
    res_df["adjusted_p_fdr_bh"] = multipletests(res_df["adjusted_p_raw"], method="fdr_bh")[1]
    res_df.to_csv(OUT_DIR / "cohort_adjusted_joint_adoption.csv", index=False)

    pd.DataFrame(cat_rows).to_csv(
        OUT_DIR / "cohort_category_specific_joint_adoption.csv", index=False
    )
    pd.concat(coef_rows, ignore_index=True).to_csv(
        OUT_DIR / "cohort_category_model_coefficients.csv", index=False
    )
    (
        pd.concat(eligible_frames, ignore_index=True)
        .groupby(["cohort", "permission", "ai_adopted", "permission_added"])
        .size()
        .rename("n_apps")
        .reset_index()
        .to_csv(OUT_DIR / "cohort_2x2_counts.csv", index=False)
    )

    # 6. Fit exploratory cohort-by-AI-adoption interaction model
    # Note: The interaction OR is a ratio of cohort-specific conditional odds ratios,
    # not a difference in risk differences.
    interaction_rows = []
    for permission in ("audio", "camera"):
        print(f"[INFO] Fitting cohort interaction model: {permission}", flush=True)
        data = pd.concat(
            [eligible_frame(paired[c], permission).assign(cohort=c) for c in ("Survivor", "Faded")],
            ignore_index=True,
        )
        data["faded"] = (data["cohort"] == "Faded").astype(int)
        data["ai_x_faded"] = data["ai_adopted"] * data["faded"]

        mm = mem[mem["app_link"].isin(data["app_link"])]
        X, _ = build_design(data, mm, cat_names)
        X = np.column_stack(
            [X, data["faded"].to_numpy(float), data["ai_x_faded"].to_numpy(float)]
        )

        # Project category indicators orthogonal to the four mandatory regressors
        # [intercept, ai_adopted, faded, ai_x_faded], then select full-rank subset via QR.
        base = X[:, [0, 1, X.shape[1] - 2, X.shape[1] - 1]]
        if np.linalg.matrix_rank(base) < 4:
            raise ValueError(f"Cohort interaction not identifiable for {permission}")

        cats = X[:, 2:-2]
        residual = cats - base @ np.linalg.lstsq(base, cats, rcond=None)[0]
        _, r, piv = qr(residual, mode="economic", pivoting=True)
        diag = np.abs(np.diag(r))
        rank = int(np.sum(diag > max(diag[0], 1.0) * 1e-10)) if len(diag) else 0
        kept = sorted(piv[:rank])

        design = np.column_stack([base, cats[:, kept]])
        model = sm.GLM(
            data["permission_added"].to_numpy(int),
            design,
            family=sm.families.Binomial(),
        ).fit(maxiter=MAX_ITER, disp=0)

        coef = float(model.params[3])
        lo, hi = model.conf_int()[3]
        interaction_rows.append(
            {
                "permission": permission,
                "n_eligible": len(data),
                "interaction_or_faded_vs_survivor": float(np.exp(coef)),
                "ci_low": float(np.exp(lo)),
                "ci_high": float(np.exp(hi)),
                "p_raw": float(model.pvalues[3]),
                "model_converged": bool(model.converged),
                "n_category_indicators": len(kept),
            }
        )

    inter_df = pd.DataFrame(interaction_rows)
    inter_df["p_fdr_bh"] = multipletests(inter_df["p_raw"], method="fdr_bh")[1]
    inter_df.to_csv(OUT_DIR / "cohort_interaction_category_adjusted.csv", index=False)

    print(f"[DONE] Saved all cohort comparison results to: {OUT_DIR}", flush=True)


if __name__ == "__main__":
    run()
