"""Отслеживание дрейфа данных и качества по логам сервиса.

Разовый отчёт:     python -m monitoring.drift
Служба для Docker: python -m monitoring.drift --serve
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import f1_score

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
SCORE = "churn_probability"
RULES = yaml.safe_load(Path("monitoring/rules.yaml").read_text(encoding="utf-8"))


def psi(reference, current, numeric):
    """Population Stability Index: 0 - распределения одинаковы, больше 0.2 - заметный сдвиг."""
    if numeric:
        edges = np.unique(np.quantile(reference, np.linspace(0, 1, 11)))[1:-1]
        ref = np.bincount(np.searchsorted(edges, reference, side="right"), minlength=len(edges) + 1)
        cur = np.bincount(np.searchsorted(edges, current, side="right"), minlength=len(edges) + 1)
    else:
        categories = sorted(set(reference) | set(current))
        ref = reference.value_counts().reindex(categories, fill_value=0).to_numpy()
        cur = current.value_counts().reindex(categories, fill_value=0).to_numpy()
    ref = np.clip(ref / ref.sum(), 1e-4, None)
    cur = np.clip(cur / cur.sum(), 1e-4, None)
    return float(((cur - ref) * np.log(cur / ref)).sum())


def load_reference():
    """Эталон: данные, на которых приняли текущую версию модели."""
    features = scored = pd.read_csv("data/feedback/holdout.csv")
    if features.empty:
        # Первая версия: признаки из train, оценки с теста (на train они слишком уверенные)
        features = pd.read_csv("data/processed/train.csv")
        scored = pd.read_csv("data/processed/test.csv")
    pipeline = joblib.load("models/model.joblib")["pipeline"]
    scores = pipeline.predict_proba(scored.drop(columns="Churn"))[:, 1]
    return features.drop(columns="Churn"), pd.Series(scores)


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # последняя строка могла записаться не до конца
    return rows


def analyze(reference, scores):
    predictions = read_jsonl("logs/predictions.jsonl")
    if not predictions:
        return {"window": 0, "labels": 0, "psi": {}, "f1": None, "reasons": []}
    # Смотрим только на прогнозы той версии, которая работает сейчас
    version = predictions[-1]["version"]
    predictions = [p for p in predictions if p["version"] == version]

    rules, reasons = RULES["drift"], []
    window = predictions[-rules["window"]:]
    values = {}
    if len(window) == rules["window"]:
        current = pd.DataFrame([p["features"] for p in window])
        values = {c: psi(reference[c], current[c], c in NUMERIC) for c in reference.columns}
        values[SCORE] = psi(scores, pd.Series([p[SCORE] for p in window]), True)
        shifted = [c for c, v in values.items() if c != SCORE and v > rules["psi_threshold"]]
        if len(shifted) >= rules["min_features"]:
            reasons.append("drift")

    rules = RULES["quality"]
    answers = {f["request_id"]: f["churn"] for f in read_jsonl("logs/feedback.jsonl")}
    labeled = [(answers[p["request_id"]], p["churn"]) for p in predictions if p["request_id"] in answers]
    labeled = labeled[-rules["min_labels"]:]
    f1 = None
    if len(labeled) == rules["min_labels"]:
        f1 = float(f1_score(*zip(*labeled)))
        if f1 < rules["f1_min"]:
            reasons.append("quality")

    return {"version": version, "window": len(window), "labels": len(labeled),
            "psi": dict(sorted(values.items(), key=lambda kv: -kv[1])), "f1": f1, "reasons": reasons}


def print_report(result):
    print(f"Прогнозов в окне: {result['window']} из {RULES['drift']['window']}")
    for name, value in result["psi"].items():
        mark = "  <-- сдвиг" if value > RULES["drift"]["psi_threshold"] else ""
        print(f"  {name:<18} PSI={value:.3f}{mark}")
    f1 = "мало ответов" if result["f1"] is None else f"{result['f1']:.3f}"
    print(f"Ответов: {result['labels']} из {RULES['quality']['min_labels']}, F1: {f1}")
    print("Переобучение:", "нужно, причина: " + ", ".join(result["reasons"]) if result["reasons"] else "не нужно")


def serve(reference, scores):
    """Пересчёт раз в 15 секунд и отдача метрик в Prometheus."""
    from prometheus_client import Gauge, start_http_server

    psi_gauge = Gauge("drift_psi", "PSI относительно обучающих данных", ["feature"])
    window_gauge = Gauge("drift_window_size", "Прогнозов в окне")
    labels_gauge = Gauge("quality_labels", "Ответов в окне")
    f1_gauge = Gauge("quality_f1", "F1 по обратной связи")
    retrain_gauge = Gauge("retrain_needed", "1 - сработало условие переобучения", ["reason"])
    start_http_server(9100)
    while True:
        result = analyze(reference, scores)
        psi_gauge.clear()
        for name, value in result["psi"].items():
            psi_gauge.labels(name).set(value)
        window_gauge.set(result["window"])
        labels_gauge.set(result["labels"])
        f1_gauge.set(float("nan") if result["f1"] is None else result["f1"])
        for reason in ("drift", "quality"):
            retrain_gauge.labels(reason).set(int(reason in result["reasons"]))
        time.sleep(15)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--serve", action="store_true")
    args = parser.parse_args()
    reference, scores = load_reference()
    if args.serve:
        serve(reference, scores)
    result = analyze(reference, scores)
    print_report(result)
    Path("reports").mkdir(exist_ok=True)
    Path("reports/drift.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
