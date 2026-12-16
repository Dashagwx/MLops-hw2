"""Очистка и признаки. Один и тот же код работает и при обучении, и в сервисе."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

TARGET = "Churn"
SERVICES = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
            "TechSupport", "StreamingTV", "StreamingMovies"]
NUM_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges", "n_services"]
CAT_FEATURES = ["gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
                "MultipleLines", "InternetService", *SERVICES, "Contract",
                "PaperlessBilling", "PaymentMethod", "tenure_group", "charges_group"]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Очистка из ДЗ 1 (без удаления дубликатов - оно нужно только при обучении)."""
    df = df.drop(columns="customerID", errors="ignore").copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df.loc[df["tenure"] == 0, "TotalCharges"] = 0
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    return df.replace({"No internet service": "No", "No phone service": "No"})


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Добавляет tenure_group, charges_group и n_services.

    Границы charges_group считаются в fit, то есть только на train, и хранятся
    внутри модели. Поэтому признак можно посчитать даже для одного клиента.
    """

    def fit(self, X, y=None):
        self.charges_edges_ = X["MonthlyCharges"].quantile([0.25, 0.5, 0.75]).tolist()
        return self

    def transform(self, X):
        X = X.copy()
        X["tenure_group"] = pd.cut(
            X["tenure"], bins=[-1, 12, 24, 48, np.inf],
            labels=["0-12", "13-24", "25-48", "49-72"]).astype(str)
        X["charges_group"] = pd.cut(
            X["MonthlyCharges"], bins=[-np.inf, *self.charges_edges_, np.inf],
            labels=["low", "mid", "high", "very_high"]).astype(str)
        X["n_services"] = (X[SERVICES] == "Yes").sum(axis=1)
        return X[NUM_FEATURES + CAT_FEATURES]
