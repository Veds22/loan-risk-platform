"""
Phase 4 — Global SHAP feature importance for conservative feature pruning.

Design:
    - Loads the registered XGBoost model from MLflow (no patching of SHAP internals).
    - Normalizes the booster's serialized config BEFORE constructing the SHAP explainer,
      to avoid SHAP choking on a malformed base_score string.
    - Computes global SHAP importance on a stratified sample of the training
      set (full-data SHAP on ~1M+ rows is unnecessary for ranking purposes
      and expensive; sampling is a documented, defensible tradeoff).
    - Writes ranked importances to CSV (for inspection) and YAML (for the
      pruning step to consume programmatically).

This module does NOT decide which features to drop. It only produces the
ranked evidence. Pruning thresholds are applied in a separate, explicit step
so the decision is auditable and not buried inside this script.
"""


import json
import logging
import re
from pathlib import Path
 
import mlflow
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
import yaml
 
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)
 
# --------------------------------------------------------------------------- #
# CONFIG — edit these for your setup
# --------------------------------------------------------------------------- #
MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"   # run this script from project root
EXPERIMENT_NAME = "loan_default_baseline"
RUN_ID = "e694344eb4a643aab5b409b0670550ac"
TRAIN_DATA_PATH = "data/processed/train_transformed.parquet"
TARGET_COL = "default"
ID_COL = "id"
SAMPLE_SIZE = 50_000
RANDOM_STATE = 42
 
OUTPUT_DIR = Path("reports/shap")
OUTPUT_CSV = OUTPUT_DIR / "shap_global_importance.csv"
OUTPUT_YAML = OUTPUT_DIR / "shap_global_importance.yaml"
 
 
# --------------------------------------------------------------------------- #
def get_run_id() -> str:
    if RUN_ID:
        return RUN_ID
 
    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        raise RuntimeError(f"Experiment '{EXPERIMENT_NAME}' not found. Check MLFLOW_TRACKING_URI / CWD.")
 
    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["start_time DESC"],
        max_results=5,
    )
    if runs.empty:
        raise RuntimeError(f"No runs found in experiment '{EXPERIMENT_NAME}'.")
 
    # If you tagged runs with model_type='xgboost', prefer that; otherwise
    # just take the most recent run and confirm manually it's the right one.
    if "tags.model_type" in runs.columns:
        xgb_runs = runs[runs["tags.model_type"] == "xgboost"]
        if not xgb_runs.empty:
            run_id = xgb_runs.iloc[0]["run_id"]
            logger.info("Resolved XGBoost run_id=%s via tag", run_id)
            return run_id
 
    run_id = runs.iloc[0]["run_id"]
    logger.warning("No model_type tag found; using most recent run_id=%s. Verify this is correct.", run_id)
    return run_id
 
 
def _fix_base_score_string(config_str: str) -> tuple[str, int]:
    """Patch any 'base_score' occurrence that holds a malformed array-like
    value, operating directly on the raw JSON text rather than a parsed
    dict structure.
 
    Why string-level instead of structural (dict-walk) patching:
        XGBoost's internal config layout for this field isn't guaranteed to
        be a simple nested dict key across versions -- it can appear inside
        list-of-{name,value} structures depending on serialization path. A
        dict-walk that checks `key == "base_score"` can miss it entirely if
        the actual shape differs, which is what happened here. Regexing the
        raw string sidesteps any assumption about structure and just fixes
        the literal malformed pattern wherever it appears.
    """
    pattern = r'"base_score"\s*:\s*"\[\s*([\d.eE+-]+)\s*\]"'
    fixed_str, n_subs = re.subn(pattern, r'"base_score":"\1"', config_str)
    return fixed_str, n_subs
 
 
def load_normalized_booster(run_id: str) -> xgb.Booster:
    """Load the model and fix the base_score serialization bug if present.
 
    The model may have been logged with the native 'xgboost' flavor or the
    generic 'sklearn' flavor (common when one logging code path is shared
    across LR/RF/XGBoost/MLP in the same training loop). Try xgboost first,
    fall back to sklearn, then pull the underlying Booster out either way.
    """
    model_uri = f"runs:/{run_id}/model"
    logger.info("Loading model from %s", model_uri)
 
    try:
        sk_model = mlflow.xgboost.load_model(model_uri)
        logger.info("Loaded via native xgboost flavor.")
    except mlflow.exceptions.MlflowException:
        logger.info("Model is not logged with xgboost flavor; trying sklearn flavor.")
        sk_model = mlflow.sklearn.load_model(model_uri)
        logger.info("Loaded via sklearn flavor.")
 
    if not hasattr(sk_model, "get_booster"):
        raise TypeError(
            f"Loaded model is type {type(sk_model)}, which has no get_booster(). "
            f"Confirm RUN_ID actually points to the XGBoost run, not LR/RF/MLP."
        )
    booster = sk_model.get_booster()
 
    # Round-trip through save_model/load_model (not save_config/load_config)
    # to force XGBoost to rewrite base_score cleanly. Often insufficient on
    # its own, so we always follow up with an explicit string-level patch.
    tmp_path = "_tmp_normalized_model.json"
    booster.save_model(tmp_path)
    booster = xgb.Booster()
    booster.load_model(tmp_path)
    Path(tmp_path).unlink(missing_ok=True)
 
    config_str = booster.save_config()
    fixed_str, n_subs = _fix_base_score_string(config_str)
    if n_subs == 0:
        if '"base_score"' in config_str and "[" in config_str:
            logger.warning(
                "base_score key present with brackets nearby but regex found no match. "
                "Raw snippet around base_score: %s",
                config_str[max(0, config_str.find('"base_score"') - 20):config_str.find('"base_score"') + 60],
            )
        else:
            logger.info("No malformed base_score pattern found; config may already be clean.")
    else:
        logger.info("Patched %d malformed base_score occurrence(s).", n_subs)
        booster.load_config(fixed_str)
 
    # Verify the fix actually landed before handing this off to SHAP.
    verify_str = booster.save_config()
    if re.search(r'"base_score"\s*:\s*"\[', verify_str):
        snippet = verify_str[max(0, verify_str.find('"base_score"') - 20):verify_str.find('"base_score"') + 60]
        raise RuntimeError(
            f"base_score is still malformed after string-level patch. "
            f"Raw snippet: {snippet} -- Pin xgboost==2.0.3 as a workaround "
            f"(known-compatible with shap==0.49.1)."
        )
    logger.info("base_score confirmed clean after patch.")
 
    return booster
 
 
def load_stratified_sample() -> pd.DataFrame:
    """Load the ALREADY-TRANSFORMED training data (post-preprocessing
    numeric/encoded features), not raw parquet. This file is produced by
    preprocess.py's fit_and_transform() and is exactly what the model was
    trained on -- using it directly avoids duplicating preprocess.py's
    string-numeric parsing logic (term, emp_length) in this script, which
    is what caused the previous error.
    """
    df = pd.read_parquet(TRAIN_DATA_PATH)
    logger.info("Loaded transformed training data: shape=%s", df.shape)
 
    if SAMPLE_SIZE >= len(df):
        sample = df
    else:
        frac = SAMPLE_SIZE / len(df)
        sample = (
            df.groupby(TARGET_COL, group_keys=False)
            .apply(lambda g: g.sample(frac=frac, random_state=RANDOM_STATE))
            .reset_index(drop=True)
        )
    logger.info("Sample shape=%s", sample.shape)
 
    drop_cols = [c for c in (ID_COL, TARGET_COL) if c in sample.columns]
    return sample.drop(columns=drop_cols)
 
 
def compute_global_importance(booster: xgb.Booster, X: pd.DataFrame) -> pd.DataFrame:
    explainer = shap.TreeExplainer(booster, model_output="raw")
    logger.info("Computing SHAP values for %d rows x %d features", *X.shape)
    shap_values = explainer.shap_values(X)
 
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    importance_df = (
        pd.DataFrame({"feature": X.columns, "mean_abs_shap": mean_abs_shap})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    importance_df["rank"] = importance_df.index + 1
    importance_df["pct_of_total_importance"] = (
        importance_df["mean_abs_shap"] / importance_df["mean_abs_shap"].sum() * 100
    )
    return importance_df
 
 
def main():
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    logger.info("MLflow tracking URI: %s", MLFLOW_TRACKING_URI)
 
    run_id = get_run_id()
    booster = load_normalized_booster(run_id)
    X = load_stratified_sample()
 
    importance_df = compute_global_importance(booster, X)
 
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    importance_df.to_csv(OUTPUT_CSV, index=False)
    with open(OUTPUT_YAML, "w") as f:
        yaml.safe_dump(
            {"ranked_features": importance_df.to_dict(orient="records")},
            f,
            sort_keys=False,
        )
 
    logger.info("Wrote %s and %s", OUTPUT_CSV, OUTPUT_YAML)
    print(importance_df.head(15))
 
 
if __name__ == "__main__":
    main()