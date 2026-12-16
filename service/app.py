"""Сервис прогноза оттока. Документация и пробные запросы: http://localhost:8000/docs"""
import hashlib
import uuid
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.features import clean

MODEL_PATH = Path("models/model.joblib")

bundle = joblib.load(MODEL_PATH)
pipeline, threshold = bundle["pipeline"], bundle["threshold"]
pipeline[-1].n_jobs = 1  # для одного клиента параллельность только добавляет задержку
# Начало md5 файла модели. Тот же хеш записан в dvc.lock, по нему находится версия
model_version = hashlib.md5(MODEL_PATH.read_bytes()).hexdigest()[:8]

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


app = FastAPI(title="Churn API")


@app.get("/health")
def health():
    return {"status": "ok", "version": model_version}


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer):
    X = clean(pd.DataFrame([customer.model_dump()]))
    proba = float(pipeline.predict_proba(X)[0, 1])
    return Prediction(
        request_id=str(uuid.uuid4()),
        churn_probability=round(proba, 4),
        churn=proba >= threshold,
        threshold=round(threshold, 4),
        version=model_version,
    )
