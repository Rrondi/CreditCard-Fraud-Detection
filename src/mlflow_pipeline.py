"""Train fraud models and log to MLflow (local or Databricks)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from src.data_loader import split_features_target
from src.evaluation import find_optimal_threshold, plot_precision_recall
from src.models import (
    anomaly_scores,
    build_anomaly_detector,
    build_supervised,
    fit_anomaly_on_normal,
)
from src.preprocessing import scale_features, stratified_split
from src.sampling import apply_sampling
from src.train import class_balance_ratio, load_config


def _metrics_dict(y_true, y_proba, threshold: float, prefix: str) -> dict:
    y_pred = (y_proba >= threshold).astype(int)
    ap = average_precision_score(y_true, y_proba)
    try:
        roc = roc_auc_score(y_true, y_proba)
    except ValueError:
        roc = float("nan")
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    return {
        f"{prefix}_pr_auc": float(ap),
        f"{prefix}_roc_auc": float(roc),
        f"{prefix}_threshold": float(threshold),
        f"{prefix}_precision": float(prec),
        f"{prefix}_recall": float(rec),
        f"{prefix}_f1": float(f1),
    }


def train_models(df, cfg: dict):
    """Train supervised + anomaly models; return artifacts and ensemble threshold."""
    rs = cfg["data"]["random_state"]
    X, y = split_features_target(df, cfg["data"]["target"])

    X_train, X_test, y_train, y_test = stratified_split(
        X.values, y.values,
        test_size=cfg["data"]["test_size"],
        random_state=rs,
    )
    X_train_s, X_test_s, scaler = scale_features(X_train, X_test)

    X_train_res, y_train_res = apply_sampling(
        X_train_s, y_train,
        strategy=cfg["sampling"]["strategy"],
        random_state=rs,
    )

    clf = build_supervised(
        cfg["models"]["supervised"],
        random_state=rs,
        scale_pos_weight=class_balance_ratio(y_train),
    )
    clf.fit(X_train_res, y_train_res)
    proba_sup = clf.predict_proba(X_test_s)[:, 1]

    iso = build_anomaly_detector(random_state=rs)
    fit_anomaly_on_normal(X_train_s, y_train, iso)
    proba_iso = anomaly_scores(iso, X_test_s)
    proba_iso = (proba_iso - proba_iso.min()) / (proba_iso.max() - proba_iso.min() + 1e-12)

    proba_ens = 0.5 * proba_sup + 0.5 * proba_iso

    min_recall = cfg["evaluation"].get("min_recall")
    metric = cfg["evaluation"]["threshold_metric"]
    threshold, _, _ = find_optimal_threshold(
        y_test, proba_ens, metric=metric, min_recall=min_recall
    )

    metrics = {}
    for name, proba in [
        ("supervised", proba_sup),
        ("anomaly", proba_iso),
        ("ensemble", proba_ens),
    ]:
        thr, _, _ = find_optimal_threshold(
            y_test, proba, metric=metric, min_recall=min_recall
        )
        metrics.update(_metrics_dict(y_test, proba, thr, name))

    metrics["ensemble_production_threshold"] = float(threshold)

    return {
        "clf": clf,
        "iso": iso,
        "scaler": scaler,
        "metrics": metrics,
        "ensemble_threshold": threshold,
        "y_test": y_test,
        "proba_ens": proba_ens,
    }


def log_run(df, cfg: dict, experiment_name: str | None = None, register_model: bool = False):
    """Train and log to MLflow. Returns run_id and ensemble threshold."""
    if experiment_name:
        mlflow.set_experiment(experiment_name)

    params = {
        "sampling": cfg["sampling"]["strategy"],
        "supervised_model": cfg["models"]["supervised"],
        "test_size": cfg["data"]["test_size"],
        "threshold_metric": cfg["evaluation"]["threshold_metric"],
    }

    with mlflow.start_run() as run:
        mlflow.log_params(params)
        artifacts = train_models(df, cfg)
        mlflow.log_metrics(artifacts["metrics"])

        mlflow.sklearn.log_model(artifacts["clf"], artifact_path="supervised")
        mlflow.sklearn.log_model(artifacts["iso"], artifact_path="anomaly")
        mlflow.sklearn.log_model(artifacts["scaler"], artifact_path="scaler")
        mlflow.log_param("ensemble_threshold", artifacts["ensemble_threshold"])

        with tempfile.TemporaryDirectory() as tmp:
            pr_path = Path(tmp) / "pr_curve_ensemble.png"
            plot_precision_recall(
                artifacts["y_test"],
                artifacts["proba_ens"],
                output_path=pr_path,
                title="Ensemble PR Curve",
            )
            mlflow.log_artifact(str(pr_path))

        registered_name = None
        if register_model:
            registered_name = _register_models(run.info.run_id, cfg)

        return {
            "run_id": run.info.run_id,
            "ensemble_threshold": artifacts["ensemble_threshold"],
            "registered_name": registered_name,
        }


def _register_models(run_id: str, cfg: dict) -> str | None:
    """Register ensemble components to Unity Catalog (Databricks) or workspace registry."""
    uc = cfg.get("databricks", {}).get("registered_model_prefix")
    if not uc:
        return None

    for artifact in ("supervised", "anomaly", "scaler"):
        src = f"runs:/{run_id}/{artifact}"
        name = f"{uc}.{artifact}"
        mlflow.register_model(src, name)
    return uc


def run_from_config(
    config_path: str = "config.yaml",
    experiment_name: str | None = None,
    data_path: str | None = None,
    register_model: bool = False,
):
    cfg = load_config(config_path)
    if data_path:
        import pandas as pd
        df = pd.read_csv(data_path)
    else:
        from src.data_loader import load_dataset
        df = load_dataset(cfg["data"]["path"])
    return log_run(df, cfg, experiment_name=experiment_name, register_model=register_model)
