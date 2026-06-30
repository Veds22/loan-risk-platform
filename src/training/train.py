from utils.logger import get_logger

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit
from src.training.model_factory import build_model, load_model_config
import mlflow.xgboost

logger = get_logger(__name__)

# --- Configuration constants  ---
TRAIN_PATH = "data/processed/train_transformed.parquet"
TEST_PATH = "data/processed/test_transformed.parquet"
MODEL_CONFIG_PATH = "config/model_params.yaml"
TARGET_COL = "default"
MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"  
EXPERIMENT_NAME = "loan_default_baseline"
N_CV_SPLITS = 3
CV_SAMPLE_FRAC = 0.25
RANDOM_STATE = 42
ID_COL = "id"

def load_data() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Load transformed train/test sets and split features from target.

    Drops ID_COL as well as TARGET_COL — id is intentionally retained through
    every upstream pipeline stage for traceability (joining back to raw data),
    but must never reach the model as a feature.
    """
    train_df = pd.read_parquet(TRAIN_PATH)
    test_df = pd.read_parquet(TEST_PATH)

    drop_cols = [TARGET_COL, ID_COL]
    X_train = train_df.drop(columns=drop_cols)
    y_train = train_df[TARGET_COL]
    X_test = test_df.drop(columns=drop_cols)
    y_test = test_df[TARGET_COL]

    logger.info(f"Train: {X_train.shape}, Test: {X_test.shape}")
    return X_train, y_train, X_test, y_test

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray) -> dict[str, float]:
    """Compute the metric set we report consistently across every model/fold.

    PR-AUC and ROC-AUC use predicted probabilities (threshold-independent).
    Precision/Recall/F1 use the hard 0/1 prediction at the default 0.5 threshold —
    a known simplification; threshold tuning is a deliberate future step, not done here.
    """
    return {
        "roc_auc": roc_auc_score(y_true, y_proba),
        "pr_auc": average_precision_score(y_true, y_proba),
        "f1": f1_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
    }


def run_cv(model_name: str, model_config: dict, X_train: pd.DataFrame, y_train: pd.Series) -> dict[str, float]:
    """Run TimeSeriesSplit cross-validation for one model, return mean+std PR-AUC.

    Runs on a random CV_SAMPLE_FRAC subsample of training data for speed —
    this is a diagnostic/stability check only. The final reported model
    is still fit on 100% of training data and scored on the full test set
    in train_and_evaluate(), so this subsampling never touches the real
    reported performance numbers.
    """
    # Sample a fraction of row indices, then sort them back into original
    # chronological order — TimeSeriesSplit requires time-ordered input,
    # and random sampling alone would shuffle that order.
    sample_idx = (
        X_train.sample(frac=CV_SAMPLE_FRAC, random_state=RANDOM_STATE)
        .index.sort_values()
    )
    X_sample = X_train.loc[sample_idx].reset_index(drop=True)
    y_sample = y_train.loc[sample_idx].reset_index(drop=True)
    logger.info(f"  [{model_name}] CV running on {len(X_sample)} rows ({CV_SAMPLE_FRAC:.0%} sample)")

    tscv = TimeSeriesSplit(n_splits=N_CV_SPLITS)
    fold_pr_aucs = []

    for fold_idx, (train_idx, val_idx) in enumerate(tscv.split(X_sample)):
        X_tr, X_val = X_sample.iloc[train_idx], X_sample.iloc[val_idx]
        y_tr, y_val = y_sample.iloc[train_idx], y_sample.iloc[val_idx]

        model = build_model(model_name, model_config)
        model.fit(X_tr, y_tr)
        y_proba = model.predict_proba(X_val)[:, 1]
        fold_pr_auc = average_precision_score(y_val, y_proba)
        fold_pr_aucs.append(fold_pr_auc)
        logger.info(f"  [{model_name}] fold {fold_idx + 1}/{N_CV_SPLITS} PR-AUC: {fold_pr_auc:.4f}")

    return {
        "cv_pr_auc_mean": float(np.mean(fold_pr_aucs)),
        "cv_pr_auc_std": float(np.std(fold_pr_aucs)),
    }


def train_and_evaluate(
    model_name: str,
    model_config: dict,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> None:
    """Full pipeline for one model: CV -> final fit on all train data -> test eval -> MLflow log."""
    with mlflow.start_run(run_name=model_name):
        logger.info(f"=== Training {model_name} ===")

        # Log hyperparameters up front — these define "how was this run configured"
        mlflow.log_params(model_config[model_name])
        mlflow.log_param("cv_strategy", "TimeSeriesSplit")
        mlflow.log_param("n_cv_splits", N_CV_SPLITS)

        # Step 1: CV for a stable performance estimate (not used for final model selection alone)
        cv_metrics = run_cv(model_name, model_config, X_train, y_train)
        mlflow.log_metrics(cv_metrics)
        logger.info(f"[{model_name}] CV PR-AUC: {cv_metrics['cv_pr_auc_mean']:.4f} (+/- {cv_metrics['cv_pr_auc_std']:.4f})")

        # Step 2: final fit on ALL training data, evaluate once on the untouched test set
        final_model = build_model(model_name, model_config)
        final_model.fit(X_train, y_train)

        y_pred = final_model.predict(X_test)
        y_proba = final_model.predict_proba(X_test)[:, 1]
        test_metrics = compute_metrics(y_test, y_pred, y_proba)
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        logger.info(f"[{model_name}] TEST metrics: {test_metrics}")

        # Step 3: persist the fitted model as an MLflow artifact
        if model_name == "xgboost":
            mlflow.xgboost.log_model(final_model, name="model")
        elif model_name == "mlp":
            mlflow.sklearn.log_model(
                final_model,
                name="model",
                skops_trusted_types=["sklearn.neural_network._stochastic_optimizers.AdamOptimizer"],
            )
        else:
            mlflow.sklearn.log_model(final_model, name="model")
        mlflow.set_tag("model_type", model_name)

def main() -> None:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    model_config = load_model_config(MODEL_CONFIG_PATH)
    X_train, y_train, X_test, y_test = load_data()

    for model_name in model_config.keys():
        train_and_evaluate(model_name, model_config, X_train, y_train, X_test, y_test)

    logger.info("All models trained. Run `uv run mlflow ui` to inspect results.")


if __name__ == "__main__":
    main()