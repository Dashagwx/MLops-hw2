"""Обучение модели и подбор порога. Тестовая выборка здесь не используется."""
from pathlib import Path

import joblib
import pandas as pd
import yaml
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import CAT_FEATURES, NUM_FEATURES, TARGET, FeatureBuilder


def build_pipeline(model, seed):
    return ImbPipeline([
        ("features", FeatureBuilder()),
        ("prep", ColumnTransformer([
            ("num", StandardScaler(), NUM_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), CAT_FEATURES),
        ])),
        ("smote", SMOTE(random_state=seed)),
        ("model", model),
    ])


def best_threshold(y, proba):
    """Порог с максимальным F1."""
    p, r, t = precision_recall_curve(y, proba)
    f1 = 2 * p[:-1] * r[:-1] / (p[:-1] + r[:-1] + 1e-12)
    return float(t[f1.argmax()]), float(f1.max())


def load_train(mode):
    """Исходный train и размеченные данные из сервиса."""
    feedback = pd.read_csv("data/feedback/train.csv")
    if mode == "fresh":
        return feedback
    base = pd.read_csv("data/processed/train.csv")
    return pd.concat([base, feedback], ignore_index=True) if len(feedback) else base


def fit_model(train, params):
    """Возвращает готовую модель с порогом и её F1 на кросс-валидации."""
    seed = params["random_state"]
    X, y = train.drop(columns=TARGET), train[TARGET]
    model = RandomForestClassifier(**params["train"]["model"], random_state=seed, n_jobs=-1)
    pipe = build_pipeline(model, seed)

    # Порог подбираем по out-of-fold вероятностям на train
    cv = StratifiedKFold(params["train"]["cv_folds"], shuffle=True, random_state=seed)
    oof = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]
    threshold, oof_f1 = best_threshold(y, oof)

    pipe.fit(X, y)

    # SMOTE нужен только при обучении: сохраняем пайплайн без него,
    # чтобы в контейнер не тащить imbalanced-learn
    steps = [(name, step) for name, step in pipe.steps if name != "smote"]
    return {"pipeline": Pipeline(steps), "threshold": threshold}, oof_f1


def main():
    params = yaml.safe_load(Path("params.yaml").read_text(encoding="utf-8"))
    train = load_train(params["train"]["data_mode"])
    bundle, oof_f1 = fit_model(train, params)
    Path("models").mkdir(exist_ok=True)
    joblib.dump(bundle, "models/model.joblib", compress=3)
    print(f"строк: {len(train)}, порог: {bundle['threshold']:.3f}, OOF F1: {oof_f1:.3f}")


if __name__ == "__main__":
    main()
