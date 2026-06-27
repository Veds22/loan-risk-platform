from utils.logger import get_logger
from typing import Any

import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

logger = get_logger(__name__)

# Registry: maps a config key to the actual estimator class.
# Adding a 5th model later = one new entry here + one new block in model_params.yaml.
# No other code in this file or in train.py needs to change.
MODEL_REGISTRY: dict[str, type] = {
    "logistic_regression": LogisticRegression,
    "random_forest": RandomForestClassifier,
    "xgboost": XGBClassifier,
    "mlp": MLPClassifier,
}


def load_model_config(config_path: str) -> dict[str, dict[str, Any]]:
    """Load hyperparameter config for all registered models from YAML.

    Args:
        config_path: Path to model_params.yaml.

    Returns:
        Dict mapping model name -> its hyperparameter dict.
    """
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    logger.info(f"Loaded model config for {list(config.keys())} from {config_path}")
    return config


def build_model(model_name: str, config: dict[str, dict[str, Any]]) -> Any:
    """Instantiate a model from the registry using its YAML-defined hyperparameters.

    Args:
        model_name: Key into MODEL_REGISTRY (e.g. "xgboost").
        config: Full parsed model_params.yaml dict.

    Returns:
        An unfitted estimator instance, ready for .fit().

    Raises:
        ValueError: If model_name isn't in the registry, or has no config entry.
            Fails loudly rather than defaulting silently — consistent with the
            preprocessing pipeline's unhandled-column safety net.
    """
    if model_name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{model_name}'. Registered models: {list(MODEL_REGISTRY.keys())}"
        )
    if model_name not in config:
        raise ValueError(
            f"No hyperparameter config found for '{model_name}' in model_params.yaml"
        )

    model_class = MODEL_REGISTRY[model_name]
    params = config[model_name]
    logger.info(f"Building {model_name} with params: {params}")
    return model_class(**params)