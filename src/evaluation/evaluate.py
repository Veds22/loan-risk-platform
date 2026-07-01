"""
src/evaluation/evaluate.py

Model-agnostic evaluation module for the loan-risk-platform.

Design principles:
------------------
1. Model-agnostic: works for any sklearn-compatible model (LR, RF,
   XGBoost, MLP) via the .predict_proba() interface — no model-type
   branching logic anywhere in this file.

2. Decoupled from training: can be called programmatically from any
   training script OR run standalone against a saved model artifact.
   Evaluation methodology is defined once and shared everywhere.

3. Threshold-parameterized: the classification threshold (default 0.5)
   is an explicit input, not a hardcoded assumption. In credit risk,
   threshold choice is a business decision (cost of false negatives
   vs false positives), not a modeling decision.

4. MLflow-aware but not MLflow-dependent: logs metrics if inside an
   active MLflow run, but does not require one. Evaluation can run
   locally without any MLflow context.

Primary metric: PR-AUC (Average Precision Score)
Rationale: The dataset has significant class imbalance (~80/20).
ROC-AUC is optimistic under imbalance because it accounts for true
negatives, which are abundant and easy to get right. PR-AUC focuses
only on the positive class (defaults), making it a more honest measure
of the model's ability to identify the minority class.

Usage (programmatic — from training scripts):
    from src.evaluation.evaluate import evaluate_model
    metrics = evaluate_model(model, X_test, y_test, threshold=0.5)

Usage (standalone — re-evaluate a saved model):
    uv run python -m src.evaluation.evaluate \
        --model-path models/xgboost_tuned_phase5.joblib \
        --test-data data/processed/test_transformed.parquet \
        --feature-yaml reports/shap/pruned_feature_set.yaml \
        --threshold 0.5
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Protocol

import joblib
import mlflow
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Protocol — defines the interface any model must satisfy to be evaluable
# without importing any specific model class. This is how you write
# model-agnostic code in Python: define the interface, not the type.
# ---------------------------------------------------------------------------

class ProbabilisticClassifier(Protocol):
    """Any sklearn-compatible classifier with predict_proba support."""
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray: ...
    def predict(self, X: pd.DataFrame) -> np.ndarray: ...


# ---------------------------------------------------------------------------
# Core evaluation function
# ---------------------------------------------------------------------------

def evaluate_model(
    model: ProbabilisticClassifier,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float = 0.5,
    model_name: str = "model",
    log_to_mlflow: bool = True,
) -> dict[str, float]:
    """
    Evaluate a fitted probabilistic classifier on a held-out test set.

    Computes a standard suite of metrics consistent across all four
    model families in this project:
    - PR-AUC (primary): threshold-independent, imbalance-robust
    - ROC-AUC (secondary): standard benchmark, easier to compare
      across literature
    - Precision, Recall, F1 at the specified threshold: business-
      interpretable, threshold-dependent

    Parameters
    ----------
    model : ProbabilisticClassifier
        Any fitted sklearn-compatible classifier.
    X_test : pd.DataFrame
        Feature matrix for the held-out test set.
    y_test : pd.Series
        True binary labels (0=Fully Paid, 1=Default).
    threshold : float
        Classification threshold for converting probabilities to
        binary predictions. Default 0.5 — caller should tune this
        based on business cost tradeoffs, not model training.
    model_name : str
        Name tag for logging clarity (e.g. 'xgboost_tuned').
    log_to_mlflow : bool
        If True and an MLflow run is active, log all metrics.
        If False or no active run exists, skip MLflow logging.

    Returns
    -------
    dict[str, float]
        All computed metrics, keyed by name. Always returned regardless
        of MLflow logging status — caller can use these programmatically.
    """
    if len(X_test) == 0:
        raise ValueError("X_test is empty — cannot evaluate on zero rows.")
    if y_test.nunique() < 2:
        raise ValueError(
            "y_test contains only one class — PR-AUC and ROC-AUC are "
            "undefined with a single class in the test set."
        )

    # --- Predictions ---
    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= threshold).astype(int)

    # --- Threshold-independent metrics ---
    pr_auc = float(average_precision_score(y_test, probs))
    roc_auc = float(roc_auc_score(y_test, probs))

    # --- Threshold-dependent metrics ---
    report = classification_report(y_test, preds, output_dict=True, zero_division=0)
    # Support both int (1) and float (1.0) keys depending on sklearn version
    default_cls = report.get("1", report.get("1.0", {}))

    precision = float(default_cls.get("precision", float("nan")))
    recall = float(default_cls.get("recall", float("nan")))
    f1 = float(default_cls.get("f1-score", float("nan")))

    # --- Confusion matrix for false-positive/false-negative visibility ---
    cm = confusion_matrix(y_test, preds)
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)

    metrics = {
        "test_pr_auc": pr_auc,
        "test_roc_auc": roc_auc,
        "test_precision": precision,
        "test_recall": recall,
        "test_f1": f1,
        "test_threshold": threshold,
        "test_true_positives": float(tp),
        "test_false_positives": float(fp),
        "test_true_negatives": float(tn),
        "test_false_negatives": float(fn),
    }

    # --- Human-readable report ---
    logger.info("=" * 60)
    logger.info("Evaluation: %s", model_name)
    logger.info("  Test PR-AUC  : %.4f  (primary metric)", pr_auc)
    logger.info("  Test ROC-AUC : %.4f", roc_auc)
    logger.info("  Threshold    : %.2f", threshold)
    logger.info("  Precision    : %.4f", precision)
    logger.info("  Recall       : %.4f", recall)
    logger.info("  F1           : %.4f", f1)
    logger.info("  TP=%d  FP=%d  TN=%d  FN=%d", tp, fp, tn, fn)
    logger.info("=" * 60)
    logger.info(
        "\n%s",
        classification_report(
            y_test,
            preds,
            target_names=["Fully Paid", "Default"],
            zero_division=0,
        ),
    )

    # --- MLflow logging (only if inside an active run) ---
    if log_to_mlflow:
        active_run = mlflow.active_run()
        if active_run is not None:
            mlflow.log_metrics(metrics)
            mlflow.set_tag("evaluation_model", model_name)
            logger.info("Metrics logged to MLflow run: %s", active_run.info.run_id)
        else:
            logger.warning(
                "log_to_mlflow=True but no active MLflow run found. "
                "Metrics will not be logged. Start an mlflow.start_run() "
                "context before calling evaluate_model() to enable logging."
            )

    return metrics


# ---------------------------------------------------------------------------
# Baseline comparison utility
# ---------------------------------------------------------------------------

def compare_to_baseline(
    metrics: dict[str, float],
    baseline_pr_auc: float = 0.4016,
    baseline_recall: float = 0.668,
) -> None:
    """
    Print a clear comparison between current model metrics and the
    Phase 3 XGBoost baseline. Purely informational — does not affect
    metrics or MLflow logging.

    Baseline values (Phase 3, 131 features, no tuning):
        PR-AUC : 0.4016
        Recall  : 0.668
    """
    pr_auc = metrics.get("test_pr_auc", float("nan"))
    recall = metrics.get("test_recall", float("nan"))

    pr_delta = pr_auc - baseline_pr_auc
    recall_delta = recall - baseline_recall

    logger.info("Comparison to Phase 3 baseline:")
    logger.info(
        "  PR-AUC  : %.4f → %.4f  (%+.4f)",
        baseline_pr_auc, pr_auc, pr_delta,
    )
    logger.info(
        "  Recall  : %.4f → %.4f  (%+.4f)",
        baseline_recall, recall, recall_delta,
    )
    if pr_delta > 0:
        logger.info("  ✓ Tuning improved PR-AUC over the baseline.")
    else:
        logger.info(
            "  ✗ Tuning did not improve PR-AUC over the baseline. "
            "Investigate whether CV-to-test gap widened, or whether "
            "the baseline was already near the optimum for this feature set."
        )


# ---------------------------------------------------------------------------
# Standalone entry point
# ---------------------------------------------------------------------------

def load_pruned_feature_list(yaml_path: str) -> list[str]:
    path = Path(yaml_path)
    if not path.exists():
        raise FileNotFoundError(f"Feature YAML not found at {path.resolve()}")
    with path.open("r") as f:
        data = yaml.safe_load(f)
    features = data.get("retained_features")
    if not features:
        raise ValueError(f"'retained_features' key missing or empty in {path}")
    return features


def main() -> None:
    """
    Standalone evaluation — load a saved model and evaluate it on the
    test set without retraining. Useful for re-evaluating saved models
    with different thresholds or on updated test data.
    """
    parser = argparse.ArgumentParser(
        description="Standalone model evaluation for loan-risk-platform."
    )
    parser.add_argument(
        "--model-path",
        type=str,
        required=True,
        help="Path to saved model (.joblib).",
    )
    parser.add_argument(
        "--test-data",
        type=str,
        default="data/processed/test_transformed.parquet",
        help="Path to transformed test parquet.",
    )
    parser.add_argument(
        "--feature-yaml",
        type=str,
        default="reports/shap/pruned_feature_set.yaml",
        help="Path to pruned feature YAML.",
    )
    parser.add_argument(
        "--target-col",
        type=str,
        default="default",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Classification threshold for binary predictions.",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="",
        help="Human-readable model name for logging.",
    )
    args = parser.parse_args()

    model_path = Path(args.model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path.resolve()}")

    feature_cols = load_pruned_feature_list(args.feature_yaml)

    test_df = pd.read_parquet(args.test_data)
    missing = set(feature_cols) - set(test_df.columns)
    if missing:
        raise ValueError(
            f"{len(missing)} features missing from test data: "
            f"{sorted(missing)[:10]}..."
        )

    X_test = test_df[feature_cols]
    y_test = test_df[args.target_col]

    logger.info("Loading model from %s", model_path)
    model = joblib.load(model_path)

    model_name = args.model_name or model_path.stem

    # Standalone run logs to its own MLflow run if tracking URI is configured
    metrics = evaluate_model(
        model,
        X_test,
        y_test,
        threshold=args.threshold,
        model_name=model_name,
        log_to_mlflow=False,   # standalone run: no MLflow context by default
    )

    compare_to_baseline(metrics)


if __name__ == "__main__":
    main()