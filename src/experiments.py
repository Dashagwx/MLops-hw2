"""Эксперименты: перебор моделей с логированием в MLflow.

Сравниваем только по кросс-валидации на train. Тест здесь не трогаем,
иначе финальная оценка перестанет быть честной.

Запуск: python -m src.experiments --n-iter 10
"""
import argparse
from pathlib import Path

import mlflow
import pandas as pd
import yaml
from scipy.stats import randint
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import ParameterSampler, StratifiedKFold, cross_val_predict

from src.features import TARGET
from src.train import best_threshold, build_pipeline

TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT = "churn"

# Пространство поиска RandomForest из ДЗ 1
RF_SPACE = {
    "n_estimators": randint(100, 500),
    "max_depth": [None, 5, 8, 12, 20],
    "min_samples_leaf": randint(1, 20),
    "max_features": ["sqrt", "log2", 0.5],
}


def data_version():
    """Хеш датасета из DVC: по нему видно, на каких данных шёл эксперимент."""
    return yaml.safe_load(Path("data/raw/telco.csv.dvc").read_text(encoding="utf-8"))["outs"][0]["md5"]


def run_experiment(name, model, model_params, X, y, cv, seed):
    """Один эксперимент = один вложенный запуск MLflow."""
    with mlflow.start_run(run_name=name, nested=True):
        pipe = build_pipeline(model, seed)
        oof = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]
        threshold, _ = best_threshold(y, oof)
        pred = (oof >= threshold).astype(int)

        # Разброс F1 по фолдам показывает, какая разница между моделями - просто шум
        fold_f1 = pd.Series([f1_score(y.iloc[va], pred[va]) for _, va in cv.split(X, y)])
        metrics = {
            "cv_f1": f1_score(y, pred),
            "cv_f1_std": fold_f1.std(),
            "cv_roc_auc": roc_auc_score(y, oof),
            "cv_precision": precision_score(y, pred),
            "cv_recall": recall_score(y, pred),
            "threshold": threshold,
        }
        metrics = {k: float(v) for k, v in metrics.items()}

        mlflow.log_params({"algorithm": type(model).__name__, **model_params})
        mlflow.log_metrics(metrics)
        mlflow.set_tag("data_md5", data_version())

    print(f"{name:<18} F1={metrics['cv_f1']:.3f} ± {metrics['cv_f1_std']:.3f}  "
          f"ROC-AUC={metrics['cv_roc_auc']:.3f}")
    return {"name": name, **metrics, "params": model_params}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-iter", type=int, default=10, help="сколько случайных RandomForest проверить")
    args = parser.parse_args()

    params = yaml.safe_load(Path("params.yaml").read_text(encoding="utf-8"))
    seed = params["random_state"]
    train = pd.read_csv("data/processed/train.csv")
    X, y = train.drop(columns=TARGET), train[TARGET]
    cv = StratifiedKFold(params["train"]["cv_folds"], shuffle=True, random_state=seed)

    def forest(p):
        return RandomForestClassifier(**p, random_state=seed, n_jobs=-1)

    current = params["train"]["model"]
    logreg = {"C": 0.006}
    experiments = [
        ("rf-current", forest(current), current),
        ("logreg-baseline", LogisticRegression(**logreg, max_iter=1000, random_state=seed), logreg),
    ]
    for i, p in enumerate(ParameterSampler(RF_SPACE, n_iter=args.n_iter, random_state=seed), 1):
        experiments.append((f"rf-random-{i:02d}", forest(p), p))

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name="search"):
        mlflow.log_params({"n_iter": args.n_iter, "cv_folds": params["train"]["cv_folds"],
                           "random_state": seed})
        results = [run_experiment(name, model, p, X, y, cv, seed) for name, model, p in experiments]
        best = max(results, key=lambda r: r["cv_f1"])
        mlflow.log_metric("best_cv_f1", best["cv_f1"])
        mlflow.set_tag("best_run", best["name"])

    gain = best["cv_f1"] - results[0]["cv_f1"]
    print(f"\nЛучший: {best['name']}, F1={best['cv_f1']:.3f} (к текущей модели {gain:+.3f})")
    print("Параметры:", best["params"])


if __name__ == "__main__":
    main()
