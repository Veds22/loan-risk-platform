"""
Data ingestion — the pipeline's entry point.

Responsibility: acquire raw loan data from its source and persist it
into this project's own data/raw/ directory as a stable artifact for
everything downstream (validate.py) to depend on.

"""

from pathlib import Path

import pandas as pd
import yaml

from utils.logger import get_logger

logger = get_logger(__name__)


def load_ingestion_config(config_path: str) -> dict:
    """Load ingestion settings (source/output paths, integrity checks) from YAML."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Ingestion config not found at {path.resolve()}. "
            "Expected configs/ingestion_config.yaml at the project root."
        )
    with path.open("r") as f:
        return yaml.safe_load(f)["ingestion"]


def load_raw_data(source_path: str) -> pd.DataFrame:
    """
    Read the raw source file into memory.

    Isolated as its own function so the *source* of the data (local
    file today, potentially an API/cloud download later) can change
    without touching any other part of the ingestion or downstream
    pipeline — callers only depend on this function's return type,
    not on how the data was obtained.
    """
    path = Path(source_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Raw source file not found at {path.resolve()}. "
            "Ensure the Lending Club CSV has been downloaded to this path."
        )
    logger.info("Reading raw source file from %s", path)
    df = pd.read_csv(path, low_memory=False)
    logger.info("Loaded raw data: %s", df.shape)
    return df


def validate_ingestion_integrity(
    df: pd.DataFrame, expected_min_rows: int, required_columns: list[str]
) -> None:
    """
    Minimal sanity checks at the point of ingestion — NOT full schema
    validation (that's validate.py's job with the complete manifest).

    This exists to catch obviously broken ingestion early (a truncated
    download, a completely wrong file, an empty file) rather than
    letting a bad raw file propagate silently into feature engineering,
    where a failure would be much harder to trace back to its source.
    """
    if len(df) < expected_min_rows:
        raise ValueError(
            f"Ingested data has {len(df)} rows, expected at least "
            f"{expected_min_rows}. Possible truncated or incomplete download."
        )

    missing_cols = [c for c in required_columns if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Ingested data is missing required columns: {missing_cols}. "
            "Source file may be the wrong dataset or a corrupted export."
        )

    logger.info(
        "Ingestion integrity check passed: %d rows, all required columns present",
        len(df),
    )


def save_raw_data(df: pd.DataFrame, output_path: str) -> None:
    """Persist the ingested data to this project's data/raw/ directory."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    logger.info("Saved raw data to %s (%s)", path.resolve(), df.shape)


def run_ingestion(config_path: str = "config/ingestion_config.yaml") -> None:
    """
    Full ingestion pipeline: load config -> read source -> integrity
    check -> persist to data/raw/.
    """
    config = load_ingestion_config(config_path)

    df = load_raw_data(config["source_path"])

    validate_ingestion_integrity(
        df,
        expected_min_rows=config["expected_min_rows"],
        required_columns=config["required_columns"],
    )

    save_raw_data(df, config["output_path"])
    logger.info("Ingestion complete.")


if __name__ == "__main__":
    run_ingestion()