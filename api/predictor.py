"""
Core inference logic: raw LoanApplication input → prediction response.

Responsibility of this module:
    1. Convert Pydantic input to a DataFrame the preprocessor accepts
    2. Apply preprocessing (via ModelStore.transform)
    3. Run inference (via ModelStore.predict_proba)
    4. Build and return the typed PredictionResponse

Train/Serve Consistency:
    The preprocessing applied here MUST match training exactly.
    The ColumnTransformer in ModelStore.transform() is the exact
    fitted object from preprocess.py — same imputation values,
    same scaling parameters, same encoding categories. This is
    enforced by loading the persisted artifact, not by re-fitting.
"""

from __future__ import annotations
 
import logging
 
import numpy as np
import pandas as pd
 
from api.config import settings
from api.model_loader import model_store
from api.schema import LoanApplication, PredictionResponse
from src.feature_engineering.preprocess import apply_string_numeric_parsing

logger = logging.getLogger(__name__)
 
 
def _input_to_dataframe(application: LoanApplication) -> pd.DataFrame:
    """
    Convert validated Pydantic input to a single-row DataFrame.
    model_dump() includes all fields, with None for missing optional fields.
    None values are the correct representation of missing data — the
    preprocessor's SimpleImputer handles them via median/most_frequent
    imputation, same as during training.
    """
    raw_df = pd.DataFrame([application.model_dump()])
    return apply_string_numeric_parsing(raw_df)
 
def _align_to_preprocessor(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Align the raw input DataFrame to exactly the columns the
    ColumnTransformer was fitted on, in the correct order.
 
    This is the train/serve consistency enforcement step:
    - Columns present in the preprocessor but missing from the schema
      input get filled with None (imputer handles them)
    - Columns present in the schema but not in the preprocessor get
      silently dropped (they were not part of training)
    - Column order is enforced to match the fitted transformer
 
    The authoritative column list comes from preprocessor.feature_names_in_,
    not from any hardcoded list — so this automatically stays in sync
    with whatever the preprocessor was fitted on, even if preprocess.py
    changes in the future.
 
    Parameters
    ----------
    raw_df : pd.DataFrame
        Single-row DataFrame from _input_to_dataframe (Pydantic fields).
 
    Returns
    -------
    pd.DataFrame
        Single-row DataFrame with exactly the columns and order the
        ColumnTransformer expects.
    """
    expected_cols = model_store.input_feature_names
 
    if not expected_cols:
        raise RuntimeError(
            "Preprocessor has no feature_names_in_ — it may have been "
            "fitted with an older sklearn version or the artifact is corrupt."
        )
 
    aligned = pd.DataFrame(index=raw_df.index)
    for col in expected_cols:
        if col in raw_df.columns:
            aligned[col] = raw_df[col].values
        else:
            # Column expected by preprocessor but not in API schema —
            # fill with None so the imputer handles it, same as training
            aligned[col] = None
            logger.debug(
                "Column '%s' expected by preprocessor but not in API input — "
                "filling with None for imputation.", col
            )
 
    dropped = set(raw_df.columns) - set(expected_cols)
    if dropped:
        logger.debug(
            "%d schema columns not in preprocessor (dropped): %s",
            len(dropped), sorted(dropped)[:5],
        )
 
    return aligned
 
 
def predict(application: LoanApplication) -> PredictionResponse:
    """
    Full inference pipeline for a single loan application.
 
    Steps:
        1. Convert Pydantic model to raw DataFrame
        2. Align columns to what the ColumnTransformer expects
        3. Apply fitted ColumnTransformer (train/serve consistency)
        4. Run XGBoost inference
        5. Apply threshold + risk tier bucketing
        6. Return typed PredictionResponse
 
    Parameters
    ----------
    application : LoanApplication
        Validated raw loan application from the API request.
 
    Returns
    -------
    PredictionResponse
        Typed response with probability, risk tier, binary prediction,
        and model metadata for the caller's audit trail.
    """
    # Step 1: Pydantic → raw DataFrame
    raw_df = _input_to_dataframe(application)
    logger.debug("Raw input: %d columns", raw_df.shape[1])
 
    # Step 2: Align to preprocessor's expected columns
    # This is the step that was missing — passing raw_df directly to
    # transform() would fail because column names/order don't match.
    try:
        aligned_df = _align_to_preprocessor(raw_df)
        logger.debug(
            "Aligned to %d preprocessor columns.", aligned_df.shape[1]
        )
    except Exception as e:
        logger.error("Column alignment failed: %s", e)
        raise RuntimeError(f"Feature alignment failed: {e}") from e
 
    # Step 3: Preprocessing — exact fitted ColumnTransformer from training
    try:
        transformed_df = model_store.transform(aligned_df)
        transformed_df = model_store.select_pruned_features(transformed_df)
        logger.debug("Transformed shape: %s", transformed_df.shape)
    except Exception as e:
        logger.error("Preprocessing failed: %s", e)
        raise RuntimeError(
            f"Preprocessing failed. This may indicate a mismatch between "
            f"the API schema and the fitted preprocessor. Error: {e}"
        ) from e
 
    # Step 4: Inference
    try:
        raw_output = model_store.predict_proba(transformed_df)
        logger.debug("Raw model output: %s", raw_output)
    except Exception as e:
        logger.error("Inference failed: %s", e)
        raise RuntimeError(f"Model inference failed: {e}") from e
 
    # Step 5: Extract scalar probability
    # XGBoost with objective=binary:logistic outputs probabilities in [0,1]
    # after the sigmoid transform — raw_output should already be a
    # probability, not a logit. Clamp defensively for floating point edge cases.
    try:
        probability = float(np.array(raw_output).flatten()[0])
        probability = float(np.clip(probability, 0.0, 1.0))
    except (IndexError, ValueError, TypeError) as e:
        raise RuntimeError(
            f"Could not extract scalar probability from model output "
            f"(type={type(raw_output)}, value={raw_output}): {e}"
        ) from e
 
    # Step 6: Threshold + risk tier
    prediction = int(probability >= settings.prediction_threshold)
    risk_tier = settings.get_risk_tier(probability)
 
    logger.info(
        "Prediction complete: prob=%.4f tier=%s prediction=%d",
        probability, risk_tier, prediction,
    )
 
    return PredictionResponse(
        default_probability=probability,
        risk_tier=risk_tier,
        prediction=prediction,
        model_name=settings.model_name,
        model_version=settings.model_version,
    )
 