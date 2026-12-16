"""Финальные метрики -> reports/metrics.json.

Первая версия оценивается на test.csv. После переобучения - на свежих клиентах
из data/feedback/holdout.csv: по ним и принималось решение о выпуске.
"""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

from src.features import TARGET


def compute_metrics(y, proba, threshold):
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel().tolist()
    return {
        "f1": round(float(f1_score(y, pred)), 4),
        "roc_auc": round(float(roc_auc_score(y, proba)), 4),
        "precision": round(float(precision_score(y, pred)), 4),
        "recall": round(float(recall_score(y, pred)), 4),
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "threshold": round(float(threshold), 4),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def main():
    test = pd.read_csv("data/feedback/holdout.csv")
    if test.empty:
        test = pd.read_csv("data/processed/test.csv")
    bundle = joblib.load("models/model.joblib")
    proba = bundle["pipeline"].predict_proba(test.drop(columns=TARGET))[:, 1]
    metrics = compute_metrics(test[TARGET], proba, bundle["threshold"])

    Path("reports").mkdir(exist_ok=True)
    Path("reports/metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
