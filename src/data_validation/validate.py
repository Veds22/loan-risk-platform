"""
Loads raw Lending Club data restricted to manifest-approved columns,
filters to a clean binary-outcome population, and constructs the target.

This module is the boundary between "messy raw data" and everything
downstream. Nothing after this stage should need to know about loan_status
string values or excluded columns.
"""

from pathlib import Path

import pandas as pd
import yaml
from utils.logger import get_logger

logger = get_logger(__name__)

VALID_STATUSES = {
    "Fully Paid": 0,
    "Charged Off": 1,
    "Default": 1,
}


def load_manifest(manifest_path: str) -> dict[str, list[str]]:
    with open(manifest_path) as f:
        return yaml.safe_load(f)


def load_and_clean(raw_data_path: str, manifest_path: str) -> pd.DataFrame:
    """
    Load raw data restricted to origination + id_target columns, then
    filter rows and construct the binary target column `default`.
    """
    manifest = load_manifest(manifest_path)
    columns_to_load = manifest["id"] + manifest["origination"] + manifest["target"]

    logger.info("Loading %d columns out of full raw schema", len(columns_to_load))
    df = pd.read_csv(raw_data_path, usecols=columns_to_load, low_memory=False)

    logger.info("Raw loaded shape: %s", df.shape)
    logger.info("loan_status value counts:\n%s", df["loan_status"].value_counts())

    before = len(df)
    df = df[df["loan_status"].isin(VALID_STATUSES.keys())].copy()
    logger.info("Dropped %d rows with non-terminal/ambiguous status", before - len(df))

    df["default"] = df["loan_status"].map(VALID_STATUSES)
    df = df.drop(columns=["loan_status"])

    default_rate = df["default"].mean()
    logger.info("Final shape: %s | default rate: %.4f", df.shape, default_rate)

    return df


if __name__ == "__main__":
    df = load_and_clean(
        raw_data_path="data/raw/accepted_loans.csv",
        manifest_path="config/feature_manifest.yaml",
    )
    Path("data/interim").mkdir(parents=True, exist_ok=True)
    df.to_parquet("data/interim/clean_loans.parquet", index=False)
    logger.info("Saved cleaned data to data/interim/clean_loans.parquet")