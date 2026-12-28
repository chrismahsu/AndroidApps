import os
import re
import pandas as pd

# ==============================================================================
# CONFIGURATION
# ==============================================================================
BASE_DIR = r"D:\fds\202627\codes"

PARQUET_2023 = "english_apps_2023.parquet"
PARQUET_2026 = "english_apps_2026.parquet"

SAMPLES_PER_YEAR_PER_KEYWORD = 10  # 10 from 2023 + 10 from 2026 = 20 samples per keyword
CONTEXT_CHARS = 80                # Characters shown before/after the target keyword
RANDOM_SEED = 42                  # Fixed seed for reproducibility

THEME_DICTIONARIES = {
    "ai_terms": [
        "ai",
        "artificial intelligence",
        "machine learning",
        "generative",
        "assistant",
        "chatbot",
        "smart",
        "intelligent",
        "automated",
        "automation",
        "recommendation",
        "recommendations",
        "prediction",
        "insights",
        "recognition",
        "personalized",
        "tailored",
        "powered",
    ],
    "pri_terms": [
        "privacy",
        "private",
        "secure",
        "security",
        "safe",
        "protected",
        "protection",
        "encrypted",
        "encryption",
        "trusted",
        "reliable",
        "policy",
        "policies",
        "terms",
        "consent",
        "compliance",
        "data protection",
        "personal data",
    ],
    "marketing_terms": [
        "awesome",
        "best",
        "great",
        "powerful",
        "ultimate",
        "easy",
        "simple",
        "premium",
        "exclusive",
        "amazing",
        "personalized",
        "professional",
        "discover",
        "transform",
        "effortless",
        "seamless",
        "intuitive",
    ],
    "social_terms": [
        "twitter",
        "tweet",
        "facebook",
        "instagram",
        "tiktok",
        "discord",
        "reddit",
        "youtube",
        "x.com",
        "x",
        "facebook.com",
        "instagram.com",
        "youtube.com",
    ],
}
# ==============================================================================

# Pre-compile regex patterns for every keyword
COMPILED_THEMES = {
    theme: {
        kw: re.compile(r"\b" + re.escape(kw.strip().lower()) + r"\b")
        for kw in terms
    }
    for theme, terms in THEME_DICTIONARIES.items()
}


def prepare_parquet(filename, year_label):
    """Loads Parquet and pre-normalizes whitespace once for fast regex scanning."""
    df = pd.read_parquet(os.path.join(BASE_DIR, filename))[["app_link", "app_description"]].copy()
    df["app_link"] = df["app_link"].astype(str).str.strip()
    df = df.drop_duplicates(subset=["app_link"]).reset_index(drop=True)

    df["clean_text"] = df["app_description"].fillna("").astype(str).apply(
        lambda t: re.sub(r"\s+", " ", t).strip()
    )
    df["lower_text"] = df["clean_text"].str.lower()
    df["source_year"] = year_label
    return df


def build_keyword_snippet(clean_text, lower_text, pattern, window=80, max_occurrences=3):
    """Extracts context snippets highlighting only the specific keyword being audited."""
    snippets = []
    for m in list(pattern.finditer(lower_text))[:max_occurrences]:
        start = max(0, m.start() - window)
        end = min(len(clean_text), m.end() + window)
        prefix = "..." if start > 0 else ""
        suffix = "..." if end < len(clean_text) else ""
        snippets.append(
            f"{prefix}{clean_text[start:m.start()]}"
            f"[[{clean_text[m.start():m.end()]}]]"
            f"{clean_text[m.end():end]}{suffix}"
        )
    return "  |  ".join(snippets)


# 1. Load and pre-normalize Parquet datasets once
print("Loading and pre-processing Parquet files...")
df_23 = prepare_parquet(PARQUET_2023, "2023")
df_26 = prepare_parquet(PARQUET_2026, "2026")
datasets = [("2023", df_23), ("2026", df_26)]

validation_rows = []
freq_audit_rows = []

# 2. Sample per individual keyword within each theme
for theme, kw_patterns in COMPILED_THEMES.items():
    print(f"Auditing keywords for theme: {theme} ({len(kw_patterns)} keywords)...")

    for kw, pat in kw_patterns.items():
        year_counts = {}

        for year_label, df in datasets:
            # Fast boolean mask for apps containing this specific keyword
            mask = df["lower_text"].str.contains(pat, regex=True)
            matched_df = df[mask].copy()
            hit_count = len(matched_df)
            year_counts[year_label] = hit_count

            if hit_count == 0:
                continue

            n_to_sample = min(SAMPLES_PER_YEAR_PER_KEYWORD, hit_count)
            sampled = matched_df.sample(n=n_to_sample, random_state=RANDOM_SEED).copy()

            # Build context snippets highlighting only `kw`
            sampled["context_snippets"] = [
                build_keyword_snippet(ct, lt, pat, window=CONTEXT_CHARS)
                for ct, lt in zip(sampled["clean_text"], sampled["lower_text"])
            ]

            # Note what other keywords from the same theme also appear in the sampled description
            other_terms_col = []
            for lt in sampled["lower_text"]:
                others = [
                    other_kw for other_kw, other_pat in kw_patterns.items()
                    if other_kw != kw and other_pat.search(lt)
                ]
                other_terms_col.append(", ".join(others))

            sampled["theme"] = theme
            sampled["keyword"] = kw
            sampled["total_apps_matching_kw_in_year"] = hit_count
            sampled["other_theme_terms_present"] = other_terms_col
            sampled["is_valid_match"] = ""   # Code as 1 (Valid) or 0 (False Positive)
            sampled["coder_notes"] = ""      # Optional notes (e.g., "false positive: obstacle course racing")

            cols = [
                "theme",
                "keyword",
                "source_year",
                "total_apps_matching_kw_in_year",
                "app_link",
                "context_snippets",
                "other_theme_terms_present",
                "is_valid_match",
                "coder_notes",
                "app_description",
            ]
            validation_rows.append(sampled[cols])

        freq_audit_rows.append({
            "theme": theme,
            "keyword": kw,
            "apps_matched_2023": year_counts.get("2023", 0),
            "apps_matched_2026": year_counts.get("2026", 0),
            "total_apps_matched": year_counts.get("2023", 0) + year_counts.get("2026", 0),
        })

# 3. Export both the coding sheet and the keyword hit-count audit table
coding_df = pd.concat(validation_rows, ignore_index=True)
coding_out = os.path.join(BASE_DIR, "keyword_level_validation_coding_sheet_2a.csv")
coding_df.to_csv(coding_out, index=False, encoding="utf-8-sig")

freq_df = pd.DataFrame(freq_audit_rows)
freq_out = os.path.join(BASE_DIR, "keyword_frequency_audit_2a.csv")
freq_df.to_csv(freq_out, index=False, encoding="utf-8-sig")

print(f"\nSaved {len(coding_df):,} keyword validation samples to: {coding_out}")
print(f"Saved keyword hit-count audit table to: {freq_out}")
