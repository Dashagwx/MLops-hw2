"""Проверка развёрнутого сервиса: его ответы должны совпасть с локальной моделью.

Запуск: python -m service.check
"""
import json
import urllib.error
import urllib.request

import joblib
import pandas as pd

from src.features import clean

URL = "http://localhost:8000"


def post(payload):
    request = urllib.request.Request(f"{URL}/predict", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.load(response)


def main():
    raw = pd.read_csv("data/raw/telco.csv").drop(columns=["customerID", "Churn"])
    # 50 случайных клиентов и все новые клиенты с пустым TotalCharges
    sample = pd.concat([raw.sample(50, random_state=42), raw[raw["tenure"] == 0]])
    sample["TotalCharges"] = pd.to_numeric(sample["TotalCharges"], errors="coerce").fillna(0)

    expected = joblib.load("models/model.joblib")["pipeline"].predict_proba(clean(sample))[:, 1]
    actual = [post(row)["churn_probability"] for row in json.loads(sample.to_json(orient="records"))]
    diff = max(abs(e - a) for e, a in zip(expected, actual))
    print(f"Клиентов: {len(sample)}, максимальное расхождение: {diff:.6f}")
    assert diff < 1e-3, "сервис отвечает не так, как локальная модель"

    try:
        post({"tenure": -1})
        raise AssertionError("сервис принял неверный запрос")
    except urllib.error.HTTPError as error:
        assert error.code == 422, error.code
    print("Неверный запрос отклонён с кодом 422")
    print("OK")


if __name__ == "__main__":
    main()
