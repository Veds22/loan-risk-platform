"""
One-time export: pulls the registered model out of the local MLflow
Registry (which has Windows-absolute-path baggage) into a clean,
portable directory that can be copied into any environment, including
a Linux Docker container, without path resolution issues.

Run this locally whenever the registered model version changes.
"""

import shutil
from pathlib import Path

import mlflow
from mlflow.artifacts import download_artifacts
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
MODEL_URI = "models:/loan_default_xgboost_tuned/1"
EXPORT_PATH = Path("models/registry_export/loan_default_xgboost_tuned")


def export_model() -> None:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    if EXPORT_PATH.exists():
        logger.info("Removing existing export at %s", EXPORT_PATH)
        shutil.rmtree(EXPORT_PATH)
    EXPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Downloading artifacts for %s", MODEL_URI)
    downloaded_path = download_artifacts(artifact_uri=MODEL_URI)

    shutil.copytree(downloaded_path, EXPORT_PATH)
    logger.info("Exported model to %s", EXPORT_PATH.resolve())
    logger.info("This directory is portable -- copy it into any environment, "
                "including a Docker build context, without path issues.")


if __name__ == "__main__":
    export_model()