"""Финальная модель из DVC-пайплайна -> MLflow Model Registry.

Запуск (после dvc repro): python -m src.register
"""
import json
from pathlib import Path

import joblib
import mlflow
import pandas as pd
import yaml
from mlflow.models import infer_signature

from src.experiments import EXPERIMENT, TRACKING_URI, data_version
from src.features import TARGET

MODEL_NAME = "churn-model"


def main():
    params = yaml.safe_load(Path("params.yaml").read_text(encoding="utf-8"))
    metrics = json.loads(Path("reports/metrics.json").read_text(encoding="utf-8"))
    bundle = joblib.load("models/model.joblib")
    pipeline, threshold = bundle["pipeline"], bundle["threshold"]
    X = pd.read_csv("data/processed/test.csv").drop(columns=TARGET).head(50)

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name="final"):
        mlflow.log_params({"algorithm": type(pipeline[-1]).__name__, **params["train"]["model"]})
        mlflow.log_metrics({f"test_{k}": v for k, v in metrics.items()})
        mlflow.set_tag("data_md5", data_version())
        for path in ["params.yaml", "dvc.lock", "reports/metrics.json"]:
            mlflow.log_artifact(path)

        info = mlflow.sklearn.log_model(
            pipeline,
            name="model",
            signature=infer_signature(X, pipeline.predict_proba(X)),
            registered_model_name=MODEL_NAME,
            serialization_format="cloudpickle",  # внутри есть наш класс FeatureBuilder
            code_paths=["src"],
            pip_requirements="requirements.txt",
            pyfunc_predict_fn="predict_proba",
        )

    # Порог - часть модели, поэтому храним его вместе с версией.
    # Псевдоним champion указывает на версию, которая должна работать в сервисе.
    client = mlflow.MlflowClient()
    version = info.registered_model_version
    client.set_model_version_tag(MODEL_NAME, version, "threshold", str(threshold))
    client.set_registered_model_alias(MODEL_NAME, "champion", version)
    print(f"{MODEL_NAME}, версия {version} -> champion (порог {threshold:.3f}, F1 {metrics['f1']})")


if __name__ == "__main__":
    main()
