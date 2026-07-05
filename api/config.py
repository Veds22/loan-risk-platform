"""
Loads and validates API configuration from configs/api_config.yaml.

Design decision: configuration is loaded once at module import time and
held as a module-level singleton. This means every other api/ module
imports `settings` from here — one import, one YAML parse, zero
duplication. This is the same pattern used in FastAPI's own docs and
in production services like pydantic-settings.

- Centralizes validation: if api_config.yaml is malformed or missing
  a required key, it fails at startup with a clear error, not mid-
  request with a KeyError.
- Single import point: api/main.py, model_loader.py, and predictor.py
  all need config values. Without this module, each would need to
  open and parse the YAML independently.
- Testable: tests can mock `api.config.settings` without touching disk.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def _load_config(config_path: str = "config/api_config.yaml") -> dict[str, Any]:
    """
    Load and return the raw config dict from YAML.
    Raises clearly if the file is missing — common mistake is running
    the API from the wrong working directory.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(
            f"API config not found at {path.resolve()}. "
            "Ensure you are running from the project root: "
            "uv run python -m api.main"
        )
    with path.open("r") as f:
        return yaml.safe_load(f)


def _build_settings(cfg: dict[str, Any]) -> "Settings":
    return Settings(
        mlflow_tracking_uri=cfg["mlflow"]["tracking_uri"],
        model_name=cfg["mlflow"]["model_name"],
        model_version=cfg["mlflow"]["model_version"],
        preprocessor_path=cfg["model"]["preprocessor_path"],
        pruned_features_path=cfg["model"]["pruned_features_path"],
        prediction_threshold=cfg["model"]["prediction_threshold"],
        model_export_path=cfg["model"]["model_export_path"], 
        risk_tiers=cfg["risk_tiers"],
        api_host=cfg["api"]["host"],
        api_port=cfg["api"]["port"],
        api_title=cfg["api"]["title"],
        api_description=cfg["api"]["description"],
        api_version=cfg["api"]["version"],
        rate_limit_predict=cfg["rate_limit"]["predict"],       
        rate_limit_model_info=cfg["rate_limit"]["model_info"], 
        allowed_origins=cfg["api"].get("allowed_origins", []),  # default to empty list if not provided
    )


class Settings:
    """
    Typed container for all API configuration values.
    Accessing config via typed attributes (settings.model_name) is
    safer than dict access (cfg["mlflow"]["model_name"]) — typos
    raise AttributeError immediately, not KeyError mid-request.
    """

    def __init__(
        self,
        mlflow_tracking_uri: str,
        model_name: str,
        model_version: str,
        preprocessor_path: str,
        pruned_features_path: str,
        prediction_threshold: float,
        model_export_path: str, 
        risk_tiers: dict[str, Any],
        api_host: str,
        api_port: int,
        api_title: str,
        api_description: str,
        api_version: str,
        rate_limit_predict: int,
        rate_limit_model_info: int,
        allowed_origins: list[str] = None,
    ) -> None:
        self.mlflow_tracking_uri = mlflow_tracking_uri
        self.model_name = model_name
        self.model_version = model_version
        self.preprocessor_path = preprocessor_path
        self.pruned_features_path = pruned_features_path
        self.prediction_threshold = prediction_threshold
        self.model_export_path = model_export_path
        self.risk_tiers = risk_tiers
        self.api_host = api_host
        self.api_port = api_port
        self.api_title = api_title
        self.api_description = api_description
        self.api_version = api_version
        self.rate_limit_predict = rate_limit_predict
        self.rate_limit_model_info = rate_limit_model_info
        self.allowed_origins = allowed_origins
    def get_model_uri(self) -> str:
        """
        Build the MLflow model URI for loading from the registry.
        Format: models:/<model_name>/<version>
        This loads by version number since the registered model is at
        stage='None'. If/when promoted to Production, change to:
        f"models:/{self.model_name}/Production"
        """
        return f"models:/{self.model_name}/{self.model_version}"

    def get_risk_tier(self, probability: float) -> str:
        """
        Map a raw default probability to a business-readable risk tier.
        Thresholds are read from config, not hardcoded here, so the
        business can adjust risk bucketing without touching code.
        """
        for tier_name, tier_cfg in self.risk_tiers.items():
            if probability <= tier_cfg["max"]:
                return tier_cfg["label"]
        return "high"   # fallback — probability > all configured maxes


# Module-level singleton — imported by all other api/ modules.
# Loaded once at import time; fails fast if config is missing/malformed.
settings = _build_settings(_load_config())