"""
Fits preprocessing (imputation, encoding, scaling) on train data only,
then applies the same fitted transform to test data. The fitted
pipeline is persisted so the exact same transform can be reused at
inference time — critical for train/serve consistency.
"""

from pathlib import Path
import re

import joblib
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from utils.logger import get_logger

logger = get_logger(__name__)

ID_COL, TARGET_COL, DATE_COL = "id", "default", "issue_d"

SUB_GRADE_ORDER = [
    f"{letter}{num}" for letter in "ABCDEFG" for num in range(1, 6)
]

ORDINAL_COLS = ["sub_grade"]
NOMINAL_COLS = ["home_ownership", "verification_status", "purpose", "disbursement_method",
                 "addr_state", "application_type", "initial_list_status"]

# Columns that are numeric/ordinal in meaning but stored as formatted strings
PARSED_NUMERIC_COLS = {"emp_length", "term"}

def parse_emp_length(series: pd.Series) -> pd.Series:
    """'< 1 year' -> 0, '1 year' -> 1, ..., '10+ years' -> 10, NaN stays NaN."""
    def parse_one(val):
        if pd.isna(val):
            return np.nan
        if "< 1" in val:
            return 0
        match = re.search(r"\d+", val)
        return int(match.group()) if match else np.nan 
    return series.apply(parse_one).astype("float")


def parse_term(series: pd.Series) -> pd.Series:
    """'36 months' -> 36, '60 months' -> 60."""
    return series.str.extract(r"(\d+)").astype("float")


PARSERS = {
    "emp_length": parse_emp_length,
    "term": parse_term,
}


def apply_string_numeric_parsing(df: pd.DataFrame) -> pd.DataFrame:
    """Convert known string-encoded numeric/ordinal columns to real numbers
    before any dtype-based routing happens. This must run on train and
    test identically, and before fit/transform — it's deterministic
    parsing, not a fitted transform, so no leakage risk either way.
    """
    df = df.copy()
    for col, parser in PARSERS.items():
        if col in df.columns:
            df[col] = parser(df[col])
            logger.info("Parsed '%s' to numeric, %d nulls after parsing",
                        col, df[col].isna().sum())
    return df


def build_preprocessor(numeric_cols: list[str]) -> ColumnTransformer:
    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])

    ordinal_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OrdinalEncoder(categories=[SUB_GRADE_ORDER],
                                   handle_unknown="use_encoded_value",
                                   unknown_value=-1)),
    ])

    nominal_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipe, numeric_cols),
        ("ordinal", ordinal_pipe, ORDINAL_COLS),
        ("nominal", nominal_pipe, NOMINAL_COLS),
    ])


def fit_and_transform(train_path: str, test_path: str,
                       train_out: str, test_out: str, pipeline_out: str) -> None:
    train_df = pd.read_parquet(train_path)
    test_df = pd.read_parquet(test_path)

    train_df = apply_string_numeric_parsing(train_df)
    test_df = apply_string_numeric_parsing(test_df)

    drop_cols = [ID_COL, TARGET_COL, DATE_COL]
    feature_cols = [c for c in train_df.columns if c not in drop_cols]

    categorical_cols = ORDINAL_COLS + NOMINAL_COLS
    numeric_cols = [
        c for c in feature_cols
        if c not in categorical_cols and pd.api.types.is_numeric_dtype(train_df[c])
    ]

    unhandled = [c for c in feature_cols if c not in numeric_cols + categorical_cols]
    if unhandled:
        raise ValueError(
            f"Columns not assigned to numeric or categorical pipeline: {unhandled}. "
            "Likely a string-encoded numeric/ordinal column — add a parser to "
            "PARSERS, or explicitly classify it as ordinal/nominal."
        )
        
    preprocessor = build_preprocessor(numeric_cols)

    logger.info("Fitting preprocessor on train data only")
    X_train = preprocessor.fit_transform(train_df[feature_cols])
    X_test = preprocessor.transform(test_df[feature_cols])

    feature_names = preprocessor.get_feature_names_out()

    train_out_df = pd.DataFrame(X_train, columns=feature_names)
    train_out_df[ID_COL] = train_df[ID_COL].values
    train_out_df[TARGET_COL] = train_df[TARGET_COL].values
    train_out_df[DATE_COL] = train_df[DATE_COL].values

    test_out_df = pd.DataFrame(X_test, columns=feature_names)
    test_out_df[ID_COL] = test_df[ID_COL].values
    test_out_df[TARGET_COL] = test_df[TARGET_COL].values
    test_out_df[DATE_COL] = test_df[DATE_COL].values

    Path(train_out).parent.mkdir(parents=True, exist_ok=True)
    train_out_df.to_parquet(train_out, index=False)
    test_out_df.to_parquet(test_out, index=False)

    Path(pipeline_out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, pipeline_out)

    logger.info("Saved transformed train/test and fitted pipeline to %s", pipeline_out)


if __name__ == "__main__":
    fit_and_transform(
        train_path="data/processed/train.parquet",
        test_path="data/processed/test.parquet",
        train_out="data/processed/train_transformed.parquet",
        test_out="data/processed/test_transformed.parquet",
        pipeline_out="models/preprocessor.joblib",
    )