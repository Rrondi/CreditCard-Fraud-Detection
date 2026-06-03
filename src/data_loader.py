"""Load credit card transaction data."""

from pathlib import Path

import pandas as pd


def load_dataset(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path.resolve()}\n"
            "Download creditcard.csv from Kaggle and place it in data/.\n"
            "See README.md for links and instructions."
        )
    df = pd.read_csv(path)
    return df


def split_features_target(df: pd.DataFrame, target: str = "Class"):
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not in dataset. Columns: {list(df.columns)}")
    X = df.drop(columns=[target])
    y = df[target]
    return X, y
