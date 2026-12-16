"""Финальная модель из DVC-пайплайна -> MLflow Model Registry.

После dvc repro:          python -m src.register
Вернуть прошлую версию:   python -m src.register --rollback
"""
import argparse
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


def alias_version(client, alias):
    try:
        return client.get_model_version_by_alias(MODEL_NAME, alias).version
    except mlflow.MlflowException:
        return None  # модели или псевдонима ещё нет


def rollback():
    client = mlflow.MlflowClient()
    champion, previous = alias_version(client, "champion"), alias_version(client, "previous")
    if previous is None:
        raise SystemExit("Предыдущей версии нет, откатывать не на что")
    client.set_registered_model_alias(MODEL_NAME, "champion", previous)
    client.set_registered_model_alias(MODEL_NAME, "previous", champion)
    print(f"Откат: champion теперь версия {previous} (была {champion})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollback", action="store_true")
    args = parser.parse_args()
    mlflow.set_tracking_uri(TRACKING_URI)
    if args.rollback:
        return rollback()

    params = yaml.safe_load(Path("params.yaml").read_text(encoding="utf-8"))
    metrics = json.loads(Path("reports/metrics.json").read_text(encoding="utf-8"))
    bundle = joblib.load("models/model.joblib")
    pipeline, threshold = bundle["pipeline"], bundle["threshold"]
    X = pd.read_csv("data/processed/test.csv").drop(columns=TARGET).head(50)

    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name="final"):
        mlflow.log_params({"algorithm": type(pipeline[-1]).__name__,
                           "data_mode": params["train"]["data_mode"], **params["train"]["model"]})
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
    # champion - версия, которая должна работать в сервисе, previous - куда откатываться.
    client = mlflow.MlflowClient()
    old = alias_version(client, "champion")
    if old is not None:
        client.set_registered_model_alias(MODEL_NAME, "previous", old)
    version = info.registered_model_version
    client.set_model_version_tag(MODEL_NAME, version, "threshold", str(threshold))
    client.set_registered_model_alias(MODEL_NAME, "champion", version)
    print(f"{MODEL_NAME}, версия {version} -> champion (порог {threshold:.3f}, F1 {metrics['f1']})")


if __name__ == "__main__":
    main()
