"""
Phase 4 — Conservative feature pruning based on SHAP global importance.

Drops ONLY features with exact-zero mean |SHAP value| from compute_shap_simple.py's
output. This is deliberately conservative (not a percentile or top-N cutoff):

    Why exact-zero, not a small-but-nonzero threshold:
        XGBoost's 200 trees found literally no useful split on these features
        across the entire sampled training set. That's the strongest possible
        signal a feature is dead weight FOR THIS MODEL. A fuzzy threshold
        (e.g. "drop anything below 0.05%") would also catch features that
        contributed *something*, however marginal -- and since the pruned
        feature set will also be consumed by Logistic Regression, Random
        Forest, and MLP (not just XGBoost), a feature with near-zero signal
        for trees could still carry real linear signal for LR. Pruning only
        the exact-zero set avoids overfitting the feature set to XGBoost's
        specific inductive biases.

This script does NOT retrain anything or touch the model. It only reads the
SHAP importance CSV and produces an explicit, auditable pruned feature list.
"""

import logging
from pathlib import Path

import pandas as pd
import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# CONFIG
# --------------------------------------------------------------------------- #
SHAP_DIR = Path("reports/shap")
SHAP_IMPORTANCE_CSV = SHAP_DIR / "shap_global_importance.csv"
OUTPUT_YAML = SHAP_DIR / "pruned_feature_set.yaml"
DROP_THRESHOLD = 0.0  # exact-zero only; conservative by design, see docstring above


def main():
    if not SHAP_IMPORTANCE_CSV.exists():
        raise FileNotFoundError(
            f"{SHAP_IMPORTANCE_CSV} not found. Run compute_shap.py first to "
            f"generate it -- this script only reads existing SHAP output, "
            f"it doesn't compute SHAP values itself."
        )

    df = pd.read_csv(SHAP_IMPORTANCE_CSV)
    logger.info("Loaded SHAP importance for %d features", len(df))

    to_drop = df[df["mean_abs_shap"] <= DROP_THRESHOLD]["feature"].tolist()
    to_keep = df[df["mean_abs_shap"] > DROP_THRESHOLD]["feature"].tolist()

    logger.info("Dropping %d exact-zero-importance features:", len(to_drop))
    for f in to_drop:
        logger.info("  - %s", f)

    logger.info("Keeping %d features for Phase 5 (Optuna tuning across all 4 models)", len(to_keep))

    output = {
        "pruning_method": "shap_exact_zero",
        "reference_model": "xgboost",
        "threshold": DROP_THRESHOLD,
        "n_original_features": len(df),
        "n_dropped": len(to_drop),
        "n_retained": len(to_keep),
        "dropped_features": sorted(to_drop),
        "retained_features": sorted(to_keep),
    }

    SHAP_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_YAML, "w") as f:
        yaml.safe_dump(output, f, sort_keys=False)

    logger.info("Wrote pruned feature set to %s", OUTPUT_YAML)
    print(f"\nSummary: {len(df)} -> {len(to_keep)} features ({len(to_drop)} dropped)")


if __name__ == "__main__":
    main()