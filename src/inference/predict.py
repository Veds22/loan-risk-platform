"""
Batch/offline inference — scores a CSV of loan applications and writes
predictions to disk, without going through the HTTP API.

SEPARATE FROM api/predictor.py:
api/predictor.py serves ONE request at a time over HTTP for the live
frontend (online/real-time inference). This script scores MANY rows at
once from a file (batch/offline inference) -- e.g., nightly re-scoring
of a loan portfolio, or generating a batch of recent predictions to
feed a future monitoring pipeline's "current data" comparison against
the training-time reference distribution.
"""

from pathlib import Path

import pandas as pd
import yaml

from api.model_loader import model_store
from api.predictor import _align_to_preprocessor
from src.feature_engineering.preprocess import apply_string_numeric_parsing
from utils.logger import get_logger

logger = get_logger(__name__)


def load_batch_config(config_path: str = "config/batch_inference_config.yaml") -> dict:
    """Load input/output paths for batch inference from YAML."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Batch inference config not found at {path.resolve()}. "
            "Expected config/batch_inference_config.yaml at the project root."
        )
    with path.open("r") as f:
        return yaml.safe_load(f)["batch_inference"]


def load_applications(input_path: str) -> pd.DataFrame:
    """Read a CSV of raw loan applications, one row per application."""
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Batch input file not found at {path.resolve()}.")
    df = pd.read_csv(path)
    logger.info("Loaded %d applications for batch scoring.", len(df))
    return df


def score_batch(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Runs the exact same preprocessing + inference pipeline as the live
    API, but vectorized across every row in raw_df at once.

    Reuses:
      - apply_string_numeric_parsing (training-time parsing, same
        function used in api/predictor.py's _input_to_dataframe)
      - _align_to_preprocessor (same column alignment as the API)
      - model_store.transform / select_pruned_features / predict_proba
        (the exact same fitted artifacts the API serves from)
    """
    parsed_df = apply_string_numeric_parsing(raw_df)
    aligned_df = _align_to_preprocessor(parsed_df)
    transformed_df = model_store.transform(aligned_df)
    transformed_df = model_store.select_pruned_features(transformed_df)

    probabilities = model_store.predict_proba(transformed_df)

    results = raw_df.copy()
    results["default_probability"] = probabilities
    results["risk_tier"] = [
        _get_risk_tier_for_batch(p) for p in probabilities
    ]
    return results


def _get_risk_tier_for_batch(probability: float) -> str:
    """
    Mirrors Settings.get_risk_tier's logic for batch use, avoiding a
    dependency on the API's Settings object here (this script should
    be runnable independent of the FastAPI app's config wiring).

    """
    if probability <= 0.2:
        return "low"
    elif probability <= 0.5:
        return "medium"
    return "high"


def save_predictions(results: pd.DataFrame, output_path: str) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(path, index=False)
    logger.info("Saved %d predictions to %s", len(results), path.resolve())


def run_batch_inference(config_path: str = "config/batch_inference_config.yaml") -> None:
    config = load_batch_config(config_path)

    if not model_store.is_loaded:
        logger.info("Loading model artifacts for batch inference...")
        model_store.load()

    raw_df = load_applications(config["input_path"])
    results = score_batch(raw_df)
    save_predictions(results, config["output_path"])
    logger.info("Batch inference complete.")


if __name__ == "__main__":
    run_batch_inference()