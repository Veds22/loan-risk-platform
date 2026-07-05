"""
Loads and holds the model + preprocessor as module-level singletons.

The Singleton Pattern in ML Serving:
-------------------------------------
Loading a model from MLflow Registry involves network I/O, artifact
download, and deserialization — this takes 2-10 seconds depending on
model size. Loading the preprocessor from joblib involves disk I/O and
object reconstruction. Neither should happen per-request.

The singleton pattern solves this: load both artifacts once at API
startup, hold them in memory as module-level objects, and reuse them
across all requests. Every request gets the same already-loaded objects
at near-zero overhead.

The ModelStore class encapsulates both artifacts and provides a clean
interface for the rest of the API. The module-level `model_store`
instance is what gets imported by predictor.py and main.py.
"""

from __future__ import annotations

import yaml
from pathlib import Path
from typing import Optional
 
import joblib
import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
 
from api.config import settings
from utils.logger import get_logger 

logger = get_logger(__name__)
 
class ModelStore:
    """
    Holds the loaded model and preprocessor as a single cohesive artifact.
 
    Bundling both into one class makes it impossible to accidentally use
    one without the other — a common bug when model and preprocessor are
    managed separately and drift out of sync.
    """
 
    def __init__(self) -> None:
        self._model: Optional[mlflow.pyfunc.PyFuncModel] = None
        self._preprocessor: Optional[ColumnTransformer] = None
        self._model_uri: Optional[str] = None
        self._is_loaded: bool = False
        self._pruned_features: list[str] = []
 
    def load(self) -> None:
        """
        Load model from MLflow Registry and preprocessor from joblib.
        Called once at API startup via FastAPI lifespan.
        Raises clearly on failure so the API refuses to start rather
        than starting in a broken state that silently serves wrong results.
        """
        self._load_preprocessor()
        self._load_model()
        self._load_pruned_features()
        self._is_loaded = True
        logger.info(
            "ModelStore ready — model=%s v%s, preprocessor=%s, "
            "input_features=%d",
            settings.model_name,
            settings.model_version,
            settings.preprocessor_path,
            len(self.input_feature_names),
        )
 
    def _load_model(self) -> None:
        """Load XGBoost from MLflow Registry by name + version."""
        export_path = Path(settings.model_export_path)
        if not export_path.exists():
            raise RuntimeError(
                f"Exported model not found at {export_path.resolve()}. "
                "Run scripts/export_model_for_deployment.py after registering "
                "a new model version."
            )
        self._model_uri = str(export_path)
        logger.info("Loading model from exported local path: %s", export_path)
        try:
            self._model = mlflow.pyfunc.load_model(str(export_path))
            logger.info("Model loaded successfully.")
        except Exception as e:
            raise RuntimeError(
                f"Failed to load model from exported path '{export_path}'. "
                f"Original error: {e}"
            ) from e
    
    def _load_preprocessor(self) -> None:
        """Load fitted ColumnTransformer from joblib artifact."""
        path = Path(settings.preprocessor_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Preprocessor not found at {path.resolve()}. "
                "Run src/feature_engineering/preprocess.py first."
            )
        logger.info("Loading preprocessor from %s", path)
        self._preprocessor = joblib.load(path)
        logger.info(
            "Preprocessor loaded — expects %d input columns.",
            len(self.input_feature_names),
        )
        
    def _load_pruned_features(self) -> None:
        """
        Load the SHAP-pruned feature list (Phase 4) — the exact 116
        columns the registered model was trained on, out of the 131
        the ColumnTransformer produces. This is the authoritative
        second-stage contract; without it, transform() output and
        the model's expected input silently diverge.
        """
        path = Path(settings.pruned_features_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Pruned feature list not found at {path.resolve()}. "
                "Run src/explainability/prune_features.py first, or "
                "check configs/api_config.yaml:model.pruned_features_path."
            )
        with path.open("r") as f:
            data = yaml.safe_load(f)
        # adjust key name to match your actual yaml structure
        self._pruned_features = data["retained_features"] if isinstance(data, dict) else data
        logger.info("Loaded %d SHAP-pruned features for model input.", len(self._pruned_features))

    def select_pruned_features(self, transformed_df: pd.DataFrame) -> pd.DataFrame:
        """
        Reduce the full ColumnTransformer output (131 cols) down to
        exactly the SHAP-pruned feature set (116 cols) the model was
        trained on, in the correct order. This mirrors what happened
        at training time between preprocess.py and train_tuned_xgboost.py.
        """
        missing = set(self._pruned_features) - set(transformed_df.columns)
        if missing:
            raise RuntimeError(
                f"Pruned features missing from transform output: {missing}. "
                "This means the fitted preprocessor no longer matches the "
                "pruned feature list — likely a stale preprocessor.joblib "
                "or pruned_feature_set.yaml."
            )
        return transformed_df[self._pruned_features]
 
    @property
    def input_feature_names(self) -> list[str]:
        """
        Exact column names the ColumnTransformer expects as input, in
        the order it was fitted on.
 
        Sklearn stores this automatically in `feature_names_in_` during
        fit_transform. This is the authoritative source for what columns
        the preprocessor needs — used by predictor.py to align the raw
        input DataFrame before calling transform(), preventing column
        mismatch errors.
 
        This is the key to train/serve consistency: the API doesn't
        define what features to use — the fitted preprocessor artifact
        does.
        """
        if self._preprocessor is None:
            return []
        return list(self._preprocessor.feature_names_in_)
 
    def transform(self, aligned_df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply the fitted ColumnTransformer to an already-aligned DataFrame.
 
        Expects `aligned_df` to have exactly the columns in
        `input_feature_names`, in the correct order. The alignment is
        the caller's responsibility (see predictor.py:_align_to_preprocessor).
 
        This is the train/serve consistency guarantee: same fitted
        transformer, same imputation values, same scaling parameters,
        same encoding categories as training.
        """
        if not self._is_loaded:
            raise RuntimeError("ModelStore not loaded. Call load() first.")
        transformed = self._preprocessor.transform(aligned_df)
        feature_names = self._preprocessor.get_feature_names_out()
        return pd.DataFrame(transformed, columns=feature_names)
 
    def predict_proba(self, feature_df: pd.DataFrame) -> np.ndarray:
        """
        Run inference on a preprocessed feature DataFrame.
        Returns raw scores — for objective=binary:logistic these are
        sigmoid-transformed probabilities in [0, 1].
        """
        if not self._is_loaded:
            raise RuntimeError("ModelStore not loaded. Call load() first.")
        raw = self._model.predict(feature_df)
        return np.array(raw).flatten()
 
    @property
    def is_loaded(self) -> bool:
        return self._is_loaded
 
    @property
    def model_uri(self) -> str:
        return self._model_uri or settings.get_model_uri()
 
    @property
    def n_features(self) -> int:
        return len(self.input_feature_names)
    
    @property
    def pruned_features(self) -> list[str]:
        return self._pruned_features
 
 
# Module-level singleton — loaded explicitly in FastAPI lifespan, not at import.
model_store = ModelStore()
 