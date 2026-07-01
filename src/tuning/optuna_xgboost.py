"""
Phase 5: Hyperparameter tuning for XGBoost using Optuna, evaluated via
chronological (TimeSeriesSplit) cross-validation on the SHAP-pruned
116-feature set, with every trial logged to MLflow as a nested child run.

Design decisions (see docs/phase5_notes.md for full reasoning):
- Tuning is scoped to XGBoost only (current best baseline model).
- CV uses TimeSeriesSplit, not StratifiedKFold, to avoid leaking
  future-dated rows into earlier validation folds.
- scale_pos_weight is computed per-fold from the training portion and
  held FIXED (not tuned) to stay consistent with the project's locked
  class-weighting strategy.
- n_estimators is capped high and controlled via early stopping rather
  than tuned directly.
- Objective: mean PR-AUC across CV folds (no variance penalty, v1).

Usage:
    uv run python -m src.tuning.optuna_xgboost --config configs/tuning_config.yaml
"""


from __future__ import annotations
 
import argparse
import logging
from pathlib import Path
from typing import Any
 
import mlflow
import numpy as np
import optuna
import pandas as pd
import yaml
from sklearn.metrics import average_precision_score
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBClassifier
 
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)
 
 
def load_config(config_path: str) -> dict[str, Any]:
    """Load the Phase 5 tuning config from YAML."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found at {path.resolve()}")
    with path.open("r") as f:
        return yaml.safe_load(f)
 
 
def load_pruned_feature_list(yaml_path: str) -> list[str]:
    """Load the SHAP-pruned retained_features list from Phase 4 output."""
    path = Path(yaml_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Pruned feature YAML not found at {path.resolve()}. "
            "Run Phase 4 (src/explainability/prune_features.py) first."
        )
    with path.open("r") as f:
        data = yaml.safe_load(f)
    features = data.get("retained_features")
    if not features:
        raise ValueError(f"'retained_features' key missing or empty in {path}")
    return features
 
 
def load_training_data(
    train_path: str,
    feature_cols: list[str],
    target_col: str,
    date_col: str,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Load transformed training data, restrict to the pruned feature set,
    and sort chronologically by date_col.
 
    Sorting here is non-negotiable: TimeSeriesSplit assumes row order
    IS chronological order. Silently skipping this sort reproduces the
    same class of bug that affected split.py in Phase 1.
    """
    path = Path(train_path)
    if not path.exists():
        raise FileNotFoundError(f"Training data not found at {path.resolve()}")
 
    df = pd.read_parquet(path)
 
    missing = set(feature_cols) - set(df.columns)
    if missing:
        raise ValueError(
            f"{len(missing)} pruned features missing from training data: "
            f"{sorted(missing)[:10]}..."
        )
    if date_col not in df.columns:
        raise ValueError(
            f"date_col '{date_col}' not found in training data — cannot "
            "guarantee chronological ordering for TimeSeriesSplit."
        )
 
    # issue_d is stored as 'Mon-YYYY' strings (e.g. 'Apr-2008'), which sort
    # alphabetically, NOT chronologically, if compared as plain strings
    # (e.g. 'Apr' < 'Aug' < 'Dec' < 'Feb' < 'Jan' ...). Parsing to a real
    # datetime is required before sorting — silently sorting on the raw
    # string would scramble row order with no error raised, corrupting
    # every downstream TimeSeriesSplit fold.
    parsed_dates = pd.to_datetime(df[date_col], format="%b-%Y", errors="coerce")
    n_unparsed = parsed_dates.isna().sum()
    if n_unparsed > 0:
        raise ValueError(
            f"{n_unparsed} rows in '{date_col}' failed to parse with format "
            "'%b-%Y' (e.g. 'Apr-2008'). Inspect the raw values — the date "
            "format may differ from what's expected."
        )
    df = df.assign(**{date_col: parsed_dates})
 
    df = df.sort_values(date_col).reset_index(drop=True)
    X = df[feature_cols]
    y = df[target_col]
    logger.info(
        "Loaded training data: %d rows, %d pruned features, "
        "positive rate=%.4f",
        len(df),
        len(feature_cols),
        y.mean(),
    )
    return X, y
 
 
def compute_scale_pos_weight(y_train_fold: pd.Series) -> float:
    """
    Compute scale_pos_weight as (negatives / positives) on the fold's
    TRAINING portion only.
 
    This is recomputed per-fold (not once globally) because each
    TimeSeriesSplit fold has a different, growing training window, and
    the class ratio can drift over time — recomputing keeps the weight
    consistent with what each fold's model actually trains on.
 
    Held fixed (not exposed to Optuna) so tuning cannot quietly undo the
    project's locked imbalance-handling decision.
    """
    n_pos = int((y_train_fold == 1).sum())
    n_neg = int((y_train_fold == 0).sum())
    if n_pos == 0:
        raise ValueError("Fold has zero positive examples — cannot compute scale_pos_weight.")
    return n_neg / n_pos
 
 
def suggest_params(trial: optuna.Trial, search_space: dict[str, dict]) -> dict[str, Any]:
    """Translate the YAML-defined search space into Optuna suggest_* calls."""
    params: dict[str, Any] = {}
    for name, spec in search_space.items():
        if spec["type"] == "int":
            params[name] = trial.suggest_int(name, spec["low"], spec["high"])
        elif spec["type"] == "float":
            params[name] = trial.suggest_float(
                name, spec["low"], spec["high"], log=spec.get("log", False)
            )
        else:
            raise ValueError(f"Unsupported search space type for '{name}': {spec['type']}")
    return params
 
 
def run_cv_for_trial(
    trial_params: dict[str, Any],
    fixed_params: dict[str, Any],
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int,
) -> list[float]:
    """
    Run TimeSeriesSplit CV for one Optuna trial's hyperparameters.
 
    Each fold gets its own scale_pos_weight (computed from that fold's
    training portion) and uses an internal validation slice (last 10% of
    the fold's training window) purely for early stopping — kept
    separate from the fold's actual validation set to avoid early
    stopping on the same data the score is computed from.
 
    Returns the list of per-fold PR-AUC scores.
    """
    tscv = TimeSeriesSplit(n_splits=n_splits)
    fold_scores: list[float] = []
 
    for fold_idx, (train_idx, val_idx) in enumerate(tscv.split(X)):
        X_train_full, y_train_full = X.iloc[train_idx], y.iloc[train_idx]
        X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]
 
        # Carve out a small chronological tail of the training window for
        # early stopping, so we never early-stop using the fold's actual
        # validation data (that would itself be a mild leakage path).
        es_cut = int(len(X_train_full) * 0.9)
        X_tr, y_tr = X_train_full.iloc[:es_cut], y_train_full.iloc[:es_cut]
        X_es, y_es = X_train_full.iloc[es_cut:], y_train_full.iloc[es_cut:]
 
        spw = compute_scale_pos_weight(y_tr)
 
        model = XGBClassifier(
            **fixed_params,
            **trial_params,
            scale_pos_weight=spw,
        )
        model.fit(
            X_tr,
            y_tr,
            eval_set=[(X_es, y_es)],
            verbose=False,
        )
 
        val_probs = model.predict_proba(X_val)[:, 1]
        pr_auc = average_precision_score(y_val, val_probs)
        fold_scores.append(pr_auc)
 
        logger.debug(
            "  fold %d: train=%d, val=%d, best_iter=%s, pr_auc=%.4f",
            fold_idx,
            len(X_tr),
            len(X_val),
            getattr(model, "best_iteration", "n/a"),
            pr_auc,
        )
 
    return fold_scores
 
 
def make_objective(
    X: pd.DataFrame,
    y: pd.Series,
    cfg: dict[str, Any],
):
    """Build the Optuna objective closure, with nested MLflow logging per trial."""
 
    def objective(trial: optuna.Trial) -> float:
        trial_params = suggest_params(trial, cfg["xgboost"]["search_space"])
        fixed_params = cfg["xgboost"]["fixed_params"]
 
        with mlflow.start_run(run_name=f"trial_{trial.number}", nested=True):
            mlflow.log_params(trial_params)
            mlflow.set_tag("model_type", "xgboost")
            mlflow.set_tag("phase", "5_optuna_tuning")
 
            fold_scores = run_cv_for_trial(
                trial_params, fixed_params, X, y, cfg["cv"]["n_splits"]
            )
            mean_pr_auc = float(np.mean(fold_scores))
            std_pr_auc = float(np.std(fold_scores))
 
            mlflow.log_metric("mean_pr_auc", mean_pr_auc)
            mlflow.log_metric("std_pr_auc", std_pr_auc)
            for i, score in enumerate(fold_scores):
                mlflow.log_metric(f"fold_{i}_pr_auc", score)
 
        logger.info(
            "Trial %d: mean_pr_auc=%.4f (+/-%.4f) params=%s",
            trial.number,
            mean_pr_auc,
            std_pr_auc,
            trial_params,
        )
        return mean_pr_auc
 
    return objective
 
 
def run_study(cfg: dict[str, Any]) -> optuna.Study:
    """Set up MLflow + load data, then run the Optuna study end to end."""
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])
 
    feature_cols = load_pruned_feature_list(cfg["data"]["pruned_feature_yaml"])
    X, y = load_training_data(
        cfg["data"]["train_path"],
        feature_cols,
        cfg["data"]["target_col"],
        cfg["data"]["date_col"],
    )
 
    sampler = optuna.samplers.TPESampler(seed=42)
    study = optuna.create_study(
        study_name=cfg["optuna"]["study_name"],
        direction=cfg["optuna"]["direction"],
        sampler=sampler,
        storage=cfg["optuna"].get("storage"),
        load_if_exists=cfg["optuna"].get("storage") is not None,
    )
 
    objective = make_objective(X, y, cfg)
 
    with mlflow.start_run(run_name=cfg["mlflow"]["parent_run_name"]) as parent_run:
        mlflow.set_tag("model_type", "xgboost")
        mlflow.set_tag("phase", "5_optuna_tuning")
        mlflow.set_tag("role", "optuna_parent")
        mlflow.log_param("n_trials", cfg["optuna"]["n_trials"])
        mlflow.log_param("cv_n_splits", cfg["cv"]["n_splits"])
        mlflow.log_param("n_features", len(feature_cols))
 
        study.optimize(objective, n_trials=cfg["optuna"]["n_trials"])
 
        mlflow.log_metric("best_mean_pr_auc", study.best_value)
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        logger.info("Parent MLflow run id: %s", parent_run.info.run_id)
 
    logger.info("Study complete. Best mean_pr_auc=%.4f", study.best_value)
    logger.info("Best params: %s", study.best_params)
    return study
 
 
def save_outputs(study: optuna.Study, cfg: dict[str, Any]) -> None:
    """Persist best params (YAML) and full trial history (CSV) for review."""
    best_params_path = Path(cfg["output"]["best_params_path"])
    best_params_path.parent.mkdir(parents=True, exist_ok=True)
    with best_params_path.open("w") as f:
        yaml.safe_dump(
            {
                "best_mean_pr_auc": study.best_value,
                "best_params": study.best_params,
                "fixed_params": cfg["xgboost"]["fixed_params"],
            },
            f,
        )
    logger.info("Best params written to %s", best_params_path)
 
    trials_csv_path = Path(cfg["output"]["trials_csv_path"])
    trials_csv_path.parent.mkdir(parents=True, exist_ok=True)
    study.trials_dataframe().to_csv(trials_csv_path, index=False)
    logger.info("Trial history written to %s", trials_csv_path)
 
 
def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 5: Optuna tuning for XGBoost")
    parser.add_argument(
        "--config",
        type=str,
        default="config/tuning_config.yaml",
        help="Path to the Phase 5 tuning config YAML.",
    )
    args = parser.parse_args()
 
    cfg = load_config(args.config)
    study = run_study(cfg)
    save_outputs(study, cfg)
 
 
if __name__ == "__main__":
    main()