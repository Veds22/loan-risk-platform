"""
Pass 1 (missingness/domain) + Pass 2 (correlation) feature selection.

Operates on data/interim/clean_loans.parquet (post target-construction,
pre encoding/scaling). Outputs a reduced column list to
config/selected_features.yaml — Pass 3 (model-based importance) will
revise this further once a baseline model exists.
"""

from pathlib import Path

import pandas as pd
import yaml
from utils.logger import get_logger

logger = get_logger(__name__)

MISSINGNESS_THRESHOLD = 0.4  # drop columns missing >40% of values

# Domain-redundant pairs: keep the first, drop the second, when both present
DOMAIN_REDUNDANT_DROPS = {
    "fico_range_high",  # keep fico_range_low as single FICO proxy
}

CORRELATION_THRESHOLD = 0.85

# Manual categorical redundancy: drop_col -> (kept_col, reason)
CATEGORICAL_REDUNDANT_DROPS = {
    "grade": (
        "sub_grade",
        "sub_grade contains grade's info at finer resolution — redundant.",
    ),
    "title": (
        "purpose",
        "title is free-text/inconsistent; purpose is the clean controlled version.",
    ),
    "zip_code": (
        "addr_state",
        "zip_code is truncated, high-cardinality, low value over addr_state.",
    ),
}


# Object/categorical columns we intentionally keep even if cardinality
# is non-trivial (e.g. addr_state ~50 states, sub_grade 35 grades) —
# these are bounded, known categories, not free text.
HIGH_CARDINALITY_PROTECTED = {"sub_grade", "addr_state", "issue_d"}

HIGH_CARDINALITY_THRESHOLD = 50  # unique values, for object/categorical dtypes only


def high_cardinality_pass(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Drop object-dtype columns whose unique value count exceeds the
    threshold — a proxy for free-text/identifier-like columns (e.g.
    emp_title, zip_code) that don't encode cleanly and rarely carry
    structured signal, as opposed to bounded categorical fields.
    """
    dropped = []
    object_cols = df.select_dtypes(include="object").columns

    for col in object_cols:
        if col in HIGH_CARDINALITY_PROTECTED:
            continue
        n_unique = df[col].nunique(dropna=True)
        if n_unique > HIGH_CARDINALITY_THRESHOLD:
            dropped.append({"column": col, "n_unique": int(n_unique)})

    drop_cols = [d["column"] for d in dropped]
    if drop_cols:
        logger.info("Dropping %d high-cardinality columns: %s", len(drop_cols), dropped)
    df = df.drop(columns=drop_cols)

    return df, dropped

def categorical_redundancy_pass(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    dropped = []
    for drop_col, (kept_col, reason) in CATEGORICAL_REDUNDANT_DROPS.items():
        if drop_col in df.columns:
            if kept_col not in df.columns:
                logger.warning(
                    "Expected '%s' alongside '%s' but missing — skipping drop.",
                    kept_col, drop_col,
                )
                continue
            df = df.drop(columns=[drop_col])
            dropped.append({"dropped": drop_col, "kept": kept_col, "reason": reason})
            logger.info("Dropped '%s' in favor of '%s'", drop_col, kept_col)
    return df, dropped


def missingness_pass(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    missing_frac = df.isnull().mean()
    to_drop = missing_frac[missing_frac > MISSINGNESS_THRESHOLD].index.tolist()
    logger.info("Dropping %d columns above %.0f%% missing: %s",
                len(to_drop), MISSINGNESS_THRESHOLD * 100, to_drop)
    return df.drop(columns=to_drop), to_drop


def domain_redundancy_pass(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    to_drop = [c for c in DOMAIN_REDUNDANT_DROPS if c in df.columns]
    logger.info("Dropping domain-redundant columns: %s", to_drop)
    return df.drop(columns=to_drop), to_drop


def correlation_pass(df: pd.DataFrame) -> tuple[pd.DataFrame, list[tuple[str, str, float]]]:
    numeric_df = df.select_dtypes(include="number")
    corr = numeric_df.corr().abs()

    dropped = []
    to_drop_cols = set()
    cols = corr.columns

    for i, col_a in enumerate(cols):
        if col_a in to_drop_cols:
            continue
        for col_b in cols[i + 1:]:
            if col_b in to_drop_cols:
                continue
            if corr.loc[col_a, col_b] > CORRELATION_THRESHOLD:
                # keep the one with lower missingness, drop the other
                miss_a, miss_b = df[col_a].isnull().mean(), df[col_b].isnull().mean()
                drop_col = col_b if miss_a <= miss_b else col_a
                to_drop_cols.add(drop_col)
                dropped.append((col_a, col_b, round(corr.loc[col_a, col_b], 3)))

    logger.info("Correlation pass dropping %d columns", len(to_drop_cols))
    for a, b, r in dropped:
        logger.info("  %s ~ %s  (r=%.3f)", a, b, r)

    return df.drop(columns=list(to_drop_cols)), list(to_drop_cols)


def run_selection(interim_path: str, output_path: str,  processed_path: str) -> None:
    df = pd.read_parquet(interim_path)
    id_col, target_col = "id", "default"
    feature_df = df.drop(columns=[id_col, target_col])

    feature_df, dropped_missing = missingness_pass(feature_df)
    feature_df, dropped_domain = domain_redundancy_pass(feature_df)
    feature_df, dropped_corr = correlation_pass(feature_df)
    feature_df, dropped_categorical = categorical_redundancy_pass(feature_df)   
    feature_df, dropped_high_card = high_cardinality_pass(feature_df)
    final_features = feature_df.columns.tolist()
    logger.info("Final selected feature count: %d (from original %d)",
                len(final_features), df.shape[1] - 2)

    final_df = pd.concat([df[[id_col, target_col]], feature_df], axis=1)
    Path(processed_path).parent.mkdir(parents=True, exist_ok=True)
    final_df.to_parquet(processed_path, index=False)
    logger.info("Saved selected dataset (%s) to %s", final_df.shape, processed_path)

    manifest = {
        "selected_features": final_features,
        "dropped_missingness": dropped_missing,
        "dropped_domain_redundant": dropped_domain,
        "dropped_correlation": dropped_corr,
        "dropped_categorical_redundant": dropped_categorical,
        "dropped_high_cardinality": dropped_high_card,
        "note": "Pass 3 (model-based importance pruning) pending baseline training",
    }

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        yaml.dump(manifest, f, default_flow_style=False, sort_keys=False)

    logger.info("Selection manifest written to %s", output_path)

if __name__ == "__main__":
    run_selection(
        interim_path="data/interim/clean_loans.parquet",
        output_path="config/selected_features.yaml",
        processed_path="data/processed/selected_loans.parquet"
    )