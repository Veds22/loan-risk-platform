"""
Phase 5 final step: fit one XGBoost model on the FULL training set using
the best hyperparameters from the Optuna study, evaluate ONCE on the
held-out test set, and log everything to MLflow as a clean, properly
tagged run.
"""

from __future__ import annotations
 
import argparse
import logging
from pathlib import Path
from typing import Any
 
import joblib
import mlflow
import mlflow.xgboost
import pandas as pd
import yaml
from xgboost import XGBClassifier
 
from src.evaluation.evaluate import compare_to_baseline, evaluate_model
from utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Config + artifact loaders
# ---------------------------------------------------------------------------
 
def load_config(config_path: str) -> dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found at {path.resolve()}")
    with path.open("r") as f:
        return yaml.safe_load(f)
 
 
def load_best_params(best_params_path: str) -> dict[str, Any]:
    path = Path(best_params_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Best params file not found at {path.resolve()}. "
            "Run src/tuning/optuna_xgboost.py first."
        )
    with path.open("r") as f:
        data = yaml.safe_load(f)
    logger.info(
        "Loaded best params (CV PR-AUC=%.4f): %s",
        data["best_mean_pr_auc"],
        data["best_params"],
    )
    return data
 
 
def load_pruned_feature_list(yaml_path: str) -> list[str]:
    path = Path(yaml_path)
    if not path.exists():
        raise FileNotFoundError(f"Pruned feature YAML not found at {path.resolve()}")
    with path.open("r") as f:
        data = yaml.safe_load(f)
    features = data.get("retained_features")
    if not features:
        raise ValueError(f"'retained_features' key missing or empty in {path}")
    return features
 
 
def load_split(
    parquet_path: str,
    feature_cols: list[str],
    target_col: str,
) -> tuple[pd.DataFrame, pd.Series]:
    path = Path(parquet_path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found at {path.resolve()}")
    df = pd.read_parquet(path)
    missing = set(feature_cols) - set(df.columns)
    if missing:
        raise ValueError(
            f"{len(missing)} pruned features missing from {path.name}: "
            f"{sorted(missing)[:10]}..."
        )
    X = df[feature_cols]
    y = df[target_col]
    logger.info(
        "Loaded %s: %d rows, positive rate=%.4f",
        path.name, len(df), y.mean(),
    )
    return X, y
 
 
# ---------------------------------------------------------------------------
# scale_pos_weight
# ---------------------------------------------------------------------------
 
def compute_scale_pos_weight(y: pd.Series) -> float:
    """
    Compute from the FULL training set class ratio.
    Fixed (not tuned) — consistent with locked class-weighting decision.
    Recomputed here (not read from Optuna output) because the Optuna
    study computed it per-fold; here we use the full training set.
    """
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0:
        raise ValueError("Training set has zero positive examples.")
    spw = n_neg / n_pos
    logger.info(
        "Class ratio — neg=%d pos=%d scale_pos_weight=%.4f",
        n_neg, n_pos, spw,
    )
    return spw
 
 
# ---------------------------------------------------------------------------
# Model build + train
# ---------------------------------------------------------------------------
 
def build_and_train(
    best_params_data: dict[str, Any],
    fixed_params: dict[str, Any],
    scale_pos_weight: float,
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> XGBClassifier:
    """
    Merge fixed + Optuna best params, fit on full training set.
 
    early_stopping_rounds is removed: only valid when an eval_set is
    passed to .fit(). On a full-training-set fit with no holdout, it
    raises a ValueError. The low learning rate (0.027) and strong L2
    regularization (reg_lambda~8) from the best params act as the
    overfitting control instead.
    """
    merged = {
        **fixed_params,
        **best_params_data["best_params"],
        "scale_pos_weight": scale_pos_weight,
    }
    merged.pop("early_stopping_rounds", None)
 
    model = XGBClassifier(**merged)
    logger.info("Training XGBoost on full training set (%d rows)...", len(X_train))
    model.fit(X_train, y_train)
    logger.info("Training complete.")
    return model
 
 
# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------
 
def save_model(
    model: XGBClassifier,
    output_path: str = "models/xgboost_tuned_phase5.joblib",
) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    logger.info("Model saved to %s", path)
 
 
# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
 
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 5: Train final XGBoost using Optuna best params."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/tuning_config.yaml",
    )
    args = parser.parse_args()
 
    cfg = load_config(args.config)
 
    # Confirm CWD is project root — MLflow SQLite URI silently creates a
    # stray database if CWD is wrong (known silent failure mode, Phase 4).
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])
 
    # --- Load ---
    feature_cols = load_pruned_feature_list(cfg["data"]["pruned_feature_yaml"])
    best_params_data = load_best_params(cfg["output"]["best_params_path"])
    X_train, y_train = load_split(
        cfg["data"]["train_path"], feature_cols, cfg["data"]["target_col"]
    )
    X_test, y_test = load_split(
        cfg["data"]["test_path"], feature_cols, cfg["data"]["target_col"]
    )
 
    # --- Train ---
    spw = compute_scale_pos_weight(y_train)
    model = build_and_train(
        best_params_data, cfg["xgboost"]["fixed_params"], spw, X_train, y_train
    )
 
    # --- Evaluate + Log (inside one clean MLflow run) ---
    with mlflow.start_run(run_name="xgboost_tuned_phase5_final"):
        mlflow.set_tag("model_type", "xgboost")
        mlflow.set_tag("phase", "5_final")
        mlflow.set_tag("role", "final_model")
        mlflow.set_tag("feature_set", "shap_pruned_116")
 
        mlflow.log_params(best_params_data["best_params"])
        mlflow.log_params(cfg["xgboost"]["fixed_params"])
        mlflow.log_param("scale_pos_weight", round(spw, 4))
        mlflow.log_param("n_features", len(feature_cols))
        mlflow.log_param("optuna_cv_pr_auc", best_params_data["best_mean_pr_auc"])
 
        # Evaluation delegated entirely to evaluate.py — single source of
        # truth for metric computation across all models in the project
        metrics = evaluate_model(
            model,
            X_test,
            y_test,
            threshold=0.5,
            model_name="xgboost_tuned_phase5",
            log_to_mlflow=True,
        )
 
        mlflow.xgboost.log_model(
            model.get_booster(),
            artifact_path="model",
            registered_model_name="loan_default_xgboost_tuned",
        )
 
    # --- Save locally ---
    save_model(model)
 
    # --- Baseline comparison (outside MLflow context — informational only) ---
    compare_to_baseline(metrics)
 
 
if __name__ == "__main__":
    main()