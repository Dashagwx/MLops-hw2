"""Переобучение по обратной связи: проверка условий, новая модель, сравнение со старой.

Запуск: python -m src.retrain
Сервис не меняется: скрипт только готовит данные, выпускает новую версию человек.
"""
import hashlib
import json
import re
import time
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import f1_score, roc_auc_score

from monitoring.drift import RULES, analyze, load_reference, print_report, read_jsonl
from src.experiments import EXPERIMENT, TRACKING_URI
from src.features import TARGET
from src.register import MODEL_NAME
from src.train import fit_model

FEEDBACK = Path("data/feedback")


def champion_age_days():
    version = mlflow.MlflowClient().get_model_version_by_alias(MODEL_NAME, "champion")
    return (time.time() - version.creation_timestamp / 1000) / 86400


def customer_key(df):
    """Клиент без учёта сумм. ID в логах нет, а повторно встретиться он может с новым тарифом."""
    columns = [c for c in df.columns if c not in ("MonthlyCharges", "TotalCharges", TARGET)]
    return df[columns].astype(str).agg("|".join, axis=1)


def load_labeled(version):
    """Прогнозы текущей версии, для которых уже известен исход. Порядок - по времени."""
    answers = {f["request_id"]: int(f["churn"]) for f in read_jsonl("logs/feedback.jsonl")}
    rows = [{**p["features"], TARGET: answers[p["request_id"]]}
            for p in read_jsonl("logs/predictions.jsonl")
            if p["version"] == version and p["request_id"] in answers]
    df = pd.DataFrame(rows)
    # Один клиент - одна строка, самая свежая. Так он не попадёт и в обучение, и в сравнение
    df = df[~customer_key(df).duplicated(keep="last")]
    return df.tail(RULES["retrain"]["max_rows"]).reset_index(drop=True)


def compare(old, new, holdout):
    """Обе модели на одних и тех же свежих клиентах, которых не видела ни одна."""
    X, y = holdout.drop(columns=TARGET), holdout[TARGET].to_numpy()
    result, preds = {}, {}
    for name, bundle in (("old", old), ("new", new)):
        proba = bundle["pipeline"].predict_proba(X)[:, 1]
        preds[name] = (proba >= bundle["threshold"]).astype(int)
        result[f"{name}_f1"] = float(f1_score(y, preds[name]))
        result[f"{name}_roc_auc"] = float(roc_auc_score(y, proba))

    # Бутстреп: как часто новая модель лучше, если клиенты были бы чуть другими
    rng = np.random.default_rng(0)
    wins = 0
    for _ in range(1000):
        i = rng.integers(0, len(y), len(y))
        wins += f1_score(y[i], preds["new"][i]) > f1_score(y[i], preds["old"][i])
    result["confidence"] = wins / 1000
    return result


def main():
    params_path = Path("params.yaml")
    params = yaml.safe_load(params_path.read_text(encoding="utf-8"))
    mlflow.set_tracking_uri(TRACKING_URI)

    # 1. Нужно ли переобучение
    status = analyze(*load_reference())
    print_report(status)
    reasons = list(status["reasons"])
    if champion_age_days() > RULES["schedule"]["max_age_days"]:
        reasons.append("schedule")
    if not reasons:
        return print("\nНи одно условие не сработало, переобучение не нужно")

    local = hashlib.md5(Path("models/model.joblib").read_bytes()).hexdigest()[:8]
    if status["version"] != local:
        raise SystemExit(f"В сервисе версия {status['version']}, а в models/ - {local}. "
                         "Сначала обнови сервис: docker compose up -d --build")

    # 2. Свежие данные: старшая половина - в обучение, новая - только для сравнения
    labeled = load_labeled(status["version"])
    if len(labeled) < RULES["quality"]["min_labels"]:
        raise SystemExit(f"Размечено клиентов: {len(labeled)}, нужно {RULES['quality']['min_labels']}")
    split = int(len(labeled) * (1 - RULES["retrain"]["holdout_share"]))
    fresh, holdout = labeled.iloc[:split], labeled.iloc[split:]

    # 3. Изменилось поведение клиентов - старые данные мешают, учимся только на свежих.
    #    Изменился лишь состав клиентов - дополняем старые данные новыми
    mode = "fresh" if "quality" in reasons or params["train"]["data_mode"] == "fresh" else "all"
    if "quality" in reasons:
        feedback = fresh
    else:
        past = [pd.read_csv(FEEDBACK / name) for name in ("train.csv", "holdout.csv")]
        past = pd.concat([df for df in past if len(df)] + [fresh], ignore_index=True)
        feedback = past[~customer_key(past).isin(customer_key(holdout))]
    train = feedback if mode == "fresh" else pd.concat(
        [pd.read_csv("data/processed/train.csv"), feedback], ignore_index=True)

    # 4. Новая модель против старой
    new, _ = fit_model(train, params)
    result = compare(joblib.load("models/model.joblib"), new, holdout)
    accepted = result["confidence"] >= RULES["retrain"]["min_confidence"]

    print(f"\nПричина: {', '.join(reasons)}. Обучение: {len(train)} строк ({mode}), "
          f"сравнение: {len(holdout)} свежих клиентов")
    print(f"  старая модель: F1={result['old_f1']:.3f}, ROC-AUC={result['old_roc_auc']:.3f}")
    print(f"  новая модель:  F1={result['new_f1']:.3f}, ROC-AUC={result['new_roc_auc']:.3f}")
    print(f"  новая лучше с вероятностью {result['confidence']:.0%}, "
          f"нужно {RULES['retrain']['min_confidence']:.0%}")

    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name="retrain"):
        mlflow.log_params({"reasons": ",".join(reasons), "data_mode": mode,
                           "train_rows": len(train), "holdout_rows": len(holdout)})
        mlflow.log_metrics(result)
        mlflow.set_tag("decision", "accepted" if accepted else "rejected")
    Path("reports/retrain.json").write_text(
        json.dumps({"reasons": reasons, "data_mode": mode, "accepted": accepted, **result},
                   indent=2), encoding="utf-8")

    # 5. Решение
    if not accepted:
        return print("\nОТКЛОНЕНО: оставляем старую модель")
    feedback.to_csv(FEEDBACK / "train.csv", index=False)
    holdout.to_csv(FEEDBACK / "holdout.csv", index=False)
    text = params_path.read_text(encoding="utf-8")
    params_path.write_text(re.sub(r"data_mode: \w+", f"data_mode: {mode}", text), encoding="utf-8")
    print("\nПРИНЯТО: данные для новой версии записаны в data/feedback. Выпуск:\n"
          "  dvc add data/feedback && dvc repro\n"
          "  python -m src.register\n"
          "  docker compose up -d --build --force-recreate api drift")


if __name__ == "__main__":
    main()
