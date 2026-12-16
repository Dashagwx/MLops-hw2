"""Сырые данные -> очищенные train.csv и test.csv."""
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from src.features import TARGET, clean


def main():
    params = yaml.safe_load(Path("params.yaml").read_text(encoding="utf-8"))

    df = clean(pd.read_csv("data/raw/telco.csv"))
    df[TARGET] = df[TARGET].map({"No": 0, "Yes": 1})
    df = df.drop_duplicates().reset_index(drop=True)

    train, test = train_test_split(
        df, test_size=params["prepare"]["test_size"],
        stratify=df[TARGET], random_state=params["random_state"])

    out = Path("data/processed")
    out.mkdir(parents=True, exist_ok=True)
    train.to_csv(out / "train.csv", index=False)
    test.to_csv(out / "test.csv", index=False)
    print(f"train: {train.shape}, test: {test.shape}")


if __name__ == "__main__":
    main()
