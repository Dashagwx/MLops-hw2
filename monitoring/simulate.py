"""Имитация клиентов для проверки мониторинга. Берём только тестовую выборку.

Обычный поток:      python -m monitoring.simulate normal
Сдвиг данных:       python -m monitoring.simulate drift
Новое поведение:    python -m monitoring.simulate behavior --n 1200
Неверные запросы:   python -m monitoring.simulate errors
"""
import argparse
import json
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

URL = "http://localhost:8000"


def post(path, payload):
    request = urllib.request.Request(URL + path, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        return error.code, None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scenario", choices=["normal", "drift", "behavior", "errors"])
    parser.add_argument("--n", type=int, default=600)
    args = parser.parse_args()

    test = pd.read_csv("data/processed/test.csv")
    test["SeniorCitizen"] = (test["SeniorCitizen"] == "Yes").astype(int)
    if args.scenario == "drift":
        # Пришла волна новых клиентов, а тарифы выросли на 25%
        test = test[test["tenure"] <= 12].copy()
        test["MonthlyCharges"] = (test["MonthlyCharges"] * 1.25).round(2)
        test["TotalCharges"] = (test["TotalCharges"] * 1.25).round(2)
    if args.scenario == "behavior":
        # Сами клиенты прежние, но конкурент переманивает тех, кто с контрактом и без техподдержки
        target = (test["Contract"] != "Month-to-month") & (test["TechSupport"] == "No")
        leaves = np.random.default_rng(1).random(len(test)) < 0.75
        test["Churn"] = test["Churn"].where(~target, leaves.astype(int))
    rows = test.sample(args.n, replace=args.n > len(test), random_state=0)

    statuses = {}
    for i, row in enumerate(json.loads(rows.to_json(orient="records"))):
        churn = bool(row.pop("Churn"))
        if args.scenario == "errors" and i % 4 == 0:
            row["tenure"] = -1
        status, answer = post("/predict", row)
        statuses[status] = statuses.get(status, 0) + 1
        if answer:
            post("/feedback", {"request_id": answer["request_id"], "churn": churn})
        if (i + 1) % 100 == 0:
            print(f"отправлено {i + 1} из {args.n}")
    print("Коды ответов:", statuses)


if __name__ == "__main__":
    main()
