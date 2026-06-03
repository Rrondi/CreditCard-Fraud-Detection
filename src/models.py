"""Supervised classifiers and unsupervised anomaly detectors."""

from sklearn.ensemble import IsolationForest, RandomForestClassifier
from xgboost import XGBClassifier


def build_supervised(name: str = "xgboost", random_state: int = 42, scale_pos_weight: float | None = None):
    name = name.lower().strip()
    if name == "xgboost":
        kwargs = dict(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=-1,
        )
        if scale_pos_weight is not None:
            kwargs["scale_pos_weight"] = scale_pos_weight
        return XGBClassifier(**kwargs)
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        )
    raise ValueError(f"Unknown supervised model: {name}")


def build_anomaly_detector(random_state: int = 42):
    """Isolation Forest: trained on normal transactions only."""
    return IsolationForest(
        n_estimators=200,
        contamination="auto",
        random_state=random_state,
        n_jobs=-1,
    )


def fit_anomaly_on_normal(X_train, y_train, model):
    """Fit anomaly detector using only non-fraud (Class=0) samples."""
    normal_mask = y_train == 0
    model.fit(X_train[normal_mask])
    return model


def anomaly_scores(model, X):
    """Higher score => more anomalous (fraud-like)."""
    raw = model.decision_function(X)
    return -raw
