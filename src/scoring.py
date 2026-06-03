"""Load models and score transaction batches."""

from pathlib import Path

import joblib
import pandas as pd

from src.models import anomaly_scores

FEATURE_COLUMNS = ["Time", "Amount"] + [f"V{i}" for i in range(1, 29)]


class ModelNotFoundError(FileNotFoundError):
    pass


def models_available(models_dir: str | Path = "outputs") -> bool:
    models_dir = Path(models_dir)
    required = ("supervised_model.joblib", "anomaly_model.joblib", "scaler.joblib")
    return all((models_dir / name).exists() for name in required)


def load_models(models_dir: str | Path = "outputs"):
    models_dir = Path(models_dir)
    if not models_available(models_dir):
        raise ModelNotFoundError(
            f"Trained models not found in {models_dir.resolve()}. "
            "Run `python main.py` first to train and save models."
        )
    clf = joblib.load(models_dir / "supervised_model.joblib")
    iso = joblib.load(models_dir / "anomaly_model.joblib")
    scaler = joblib.load(models_dir / "scaler.joblib")
    return clf, iso, scaler


def validate_features(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"CSV is missing required columns: {missing[:5]}"
            + (" ..." if len(missing) > 5 else "")
            + f"\nExpected: {', '.join(FEATURE_COLUMNS)}"
        )
    return df[FEATURE_COLUMNS].copy()


def score_transactions(
    df: pd.DataFrame,
    models_dir: str | Path = "outputs",
    threshold: float = 0.5,
):
    clf, iso, scaler = load_models(models_dir)

    features = validate_features(df)
    has_labels = "Class" in df.columns
    labels = df["Class"].copy() if has_labels else None

    X = scaler.transform(features.values)
    p_sup = clf.predict_proba(X)[:, 1]
    p_iso = anomaly_scores(iso, X)
    p_iso = (p_iso - p_iso.min()) / (p_iso.max() - p_iso.min() + 1e-12)
    p_ens = 0.5 * p_sup + 0.5 * p_iso

    result = df.copy()
    if has_labels:
        result = result.drop(columns=["Class"])
    result["fraud_probability_supervised"] = p_sup
    result["fraud_probability_anomaly"] = p_iso
    result["fraud_probability"] = p_ens
    result["fraud_prediction"] = (p_ens >= threshold).astype(int)

    summary = {
        "total": int(len(result)),
        "flagged": int(result["fraud_prediction"].sum()),
        "threshold": float(threshold),
        "has_labels": bool(has_labels),
    }
    if has_labels and labels is not None:
        y = labels.reset_index(drop=True).astype(int)
        pred = result["fraud_prediction"].reset_index(drop=True)
        summary["actual_fraud"] = int(y.sum())
        summary["true_positives"] = int(((pred == 1) & (y == 1)).sum())
        summary["false_positives"] = int(((pred == 1) & (y == 0)).sum())
        summary["false_negatives"] = int(((pred == 0) & (y == 1)).sum())

    return result, summary
