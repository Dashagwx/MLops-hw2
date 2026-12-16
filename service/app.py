"""Сервис прогноза оттока. Документация и пробные запросы: http://localhost:8000/docs"""
import hashlib
import json
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field
from starlette.middleware.base import BaseHTTPMiddleware

from src.features import clean

MODEL_PATH = Path("models/model.joblib")

bundle = joblib.load(MODEL_PATH)
pipeline, threshold = bundle["pipeline"], bundle["threshold"]
pipeline[-1].n_jobs = 1  # для одного клиента параллельность только добавляет задержку
# Начало md5 файла модели. Тот же хеш записан в dvc.lock, по нему находится версия
model_version = hashlib.md5(MODEL_PATH.read_bytes()).hexdigest()[:8]

LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)
log_lock = threading.Lock()

REQUESTS = Counter("http_requests", "Число запросов", ["path", "status"])
LATENCY = Histogram("http_request_duration_seconds", "Время ответа", ["path"],
                    buckets=(0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.2, 0.3, 0.5, 1, 2.5))
PREDICTIONS = Counter("predictions", "Число прогнозов", ["churn"])

YesNo = Literal["Yes", "No"]
Internet = Literal["Yes", "No", "No internet service"]


class Customer(BaseModel):
    """Один клиент в том же формате, что и в исходном датасете."""
    gender: Literal["Female", "Male"]
    SeniorCitizen: Literal[0, 1]
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0)
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Internet
    OnlineBackup: Internet
    DeviceProtection: Internet
    TechSupport: Internet
    StreamingTV: Internet
    StreamingMovies: Internet
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal["Electronic check", "Mailed check",
                           "Bank transfer (automatic)", "Credit card (automatic)"]
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)


class Prediction(BaseModel):
    request_id: str
    churn_probability: float
    churn: bool
    threshold: float
    version: str


class Feedback(BaseModel):
    """Что произошло с клиентом на самом деле."""
    request_id: uuid.UUID
    churn: bool


def write_log(name, record):
    """Одна строка JSON на событие."""
    record = {"ts": datetime.now(timezone.utc).isoformat(), **record}
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with log_lock, open(LOG_DIR / name, "a", encoding="utf-8") as file:
        file.write(line)


async def collect_metrics(request, call_next):
    known = {"/predict", "/feedback", "/health", "/metrics"}
    path = request.url.path if request.url.path in known else "other"
    start, status = time.perf_counter(), 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        REQUESTS.labels(path, str(status)).inc()
        LATENCY.labels(path).observe(time.perf_counter() - start)


app = FastAPI(title="Churn API")
app.add_middleware(BaseHTTPMiddleware, dispatch=collect_metrics)


@app.get("/health")
def health():
    return {"status": "ok", "version": model_version}


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer):
    X = clean(pd.DataFrame([customer.model_dump()]))
    proba = float(pipeline.predict_proba(X)[0, 1])
    result = Prediction(
        request_id=str(uuid.uuid4()),
        churn_probability=round(proba, 4),
        churn=proba >= threshold,
        threshold=round(threshold, 4),
        version=model_version,
    )
    write_log("predictions.jsonl", {**result.model_dump(), "features": X.to_dict("records")[0]})
    PREDICTIONS.labels(str(result.churn).lower()).inc()
    return result


@app.post("/feedback")
def feedback(answer: Feedback):
    write_log("feedback.jsonl", {"request_id": str(answer.request_id), "churn": answer.churn})
    return {"status": "saved"}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
