"""
Sanity check: compare CV PR-AUC (mean/std) against held-out test PR-AUC
for each model, queried directly from MLflow's tracking store.

Why this exists: train.py logs cv_pr_auc_mean/std and test_pr_auc as separate
metrics per run. Before trusting CV score as Optuna's optimization target in
Phase 5, we need to confirm CV is actually predictive of real test performance.
"""

import mlflow
from mlflow.tracking import MlflowClient

TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT_NAME = "loan_default_baseline"


def main() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()

    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        raise ValueError(f"Experiment '{EXPERIMENT_NAME}' not found.")

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["start_time DESC"],
    )

    print(f"{'Model':<20}{'CV PR-AUC mean':<18}{'CV PR-AUC std':<18}{'Test PR-AUC':<14}{'Gap':<10}")
    print("-" * 80)

    seen_models = set()
    for run in runs:
        params = run.data.params
        metrics = run.data.metrics
        model_name = params.get("model_name") or run.data.tags.get("mlflow.runName", "unknown")

        # Only show the most recent run per model (skip older duplicate runs)
        if model_name in seen_models:
            continue
        seen_models.add(model_name)

        cv_mean = metrics.get("cv_pr_auc_mean")
        cv_std = metrics.get("cv_pr_auc_std")
        test_pr_auc = metrics.get("test_pr_auc") or metrics.get("pr_auc")

        if cv_mean is None or test_pr_auc is None:
            print(f"{model_name:<20}MISSING METRICS — check metric key names in train.py")
            continue

        gap = test_pr_auc - cv_mean
        print(f"{model_name:<20}{cv_mean:<18.4f}{cv_std or 0:<18.4f}{test_pr_auc:<14.4f}{gap:+.4f}")


if __name__ == "__main__":
    main()