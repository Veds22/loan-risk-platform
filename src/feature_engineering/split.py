"""
Time-based train/test split by loan issue date. Random splitting would
leak future loan-performance patterns into training data, since default
behavior correlates with macroeconomic conditions at time of issuance.

This split also defines the cohort boundary reused later for drift
simulation (train cohort = "known" distribution, test cohort = first
real distributional comparison point).
"""

from pathlib import Path
import pandas as pd
from utils.logger import get_logger

logger = get_logger(__name__)

SPLIT_CUTOFF = "2017-01-01"  # train: issue_d < cutoff, test: issue_d >= cutoff


def time_based_split(processed_path: str, train_out: str, test_out: str) -> None:
    df = pd.read_parquet(processed_path)

    df["issue_d_parsed"] = pd.to_datetime(df["issue_d"], format="%b-%Y")
    cutoff = pd.Timestamp(SPLIT_CUTOFF)

    train_df = df[df["issue_d_parsed"] < cutoff].drop(columns=["issue_d_parsed"])
    test_df = df[df["issue_d_parsed"] >= cutoff].drop(columns=["issue_d_parsed"])

    train_df = train_df.sort_values("issue_d").reset_index(drop=True)
    test_df = test_df.sort_values("issue_d").reset_index(drop=True)

    logger.info("Train shape: %s | Test shape: %s", train_df.shape, test_df.shape)
    logger.info("Train default rate: %.4f | Test default rate: %.4f",
                train_df["default"].mean(), test_df["default"].mean())

    Path(train_out).parent.mkdir(parents=True, exist_ok=True)
    train_df.to_parquet(train_out, index=False)
    test_df.to_parquet(test_out, index=False)
    logger.info("Saved train/test to %s, %s", train_out, test_out)


if __name__ == "__main__":
    time_based_split(
        processed_path="data/processed/selected_loans.parquet",
        train_out="data/processed/train.parquet",
        test_out="data/processed/test.parquet",
    )