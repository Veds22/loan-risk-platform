def main():
    import mlflow
    from pathlib import Path

    # Use absolute path so it works regardless of CWD
    db_path = Path("mlflow.db").resolve()
    print(f"Looking for MLflow DB at: {db_path}")
    print(f"Exists: {db_path.exists()}")

    mlflow.set_tracking_uri(f"sqlite:///{db_path}")
    client = mlflow.MlflowClient()
    for mv in client.search_model_versions("name='loan_default_xgboost_tuned'"):
        print(dict(mv))


if __name__ == "__main__":
    main()
