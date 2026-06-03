"""End-to-end training pipeline."""

from pathlib import Path

import joblib
import numpy as np
import yaml

from src.data_loader import load_dataset, split_features_target
from src.evaluation import find_optimal_threshold, plot_precision_recall, print_metrics
from src.models import (
    anomaly_scores,
    build_anomaly_detector,
    build_supervised,
    fit_anomaly_on_normal,
)
from src.preprocessing import scale_features, stratified_split
from src.sampling import apply_sampling


def load_config(path: str = "config.yaml"):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def class_balance_ratio(y):
    fraud = int((y == 1).sum())
    legit = int((y == 0).sum())
    return legit / max(fraud, 1)


def run_pipeline(config_path: str = "config.yaml"):
    cfg = load_config(config_path)
    rs = cfg["data"]["random_state"]
    out_dir = Path(cfg["output"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    df = load_dataset(cfg["data"]["path"])
    X, y = split_features_target(df, cfg["data"]["target"])
    print(f"Samples: {len(df):,} | Fraud rate: {y.mean():.4%}")

    X_train, X_test, y_train, y_test = stratified_split(
        X.values, y.values,
        test_size=cfg["data"]["test_size"],
        random_state=rs,
    )

    X_train_s, X_test_s, scaler = scale_features(X_train, X_test)

    print(f"\nApplying sampling: {cfg['sampling']['strategy']}")
    X_train_res, y_train_res = apply_sampling(
        X_train_s, y_train,
        strategy=cfg["sampling"]["strategy"],
        random_state=rs,
    )
    print(f"Train size after sampling: {len(y_train_res):,} | Fraud rate: {y_train_res.mean():.2%}")

    scale_pos_weight = class_balance_ratio(y_train)
    print(f"\nTraining supervised model: {cfg['models']['supervised']}")
    clf = build_supervised(
        cfg["models"]["supervised"],
        random_state=rs,
        scale_pos_weight=scale_pos_weight,
    )
    clf.fit(X_train_res, y_train_res)
    proba_sup = clf.predict_proba(X_test_s)[:, 1]

    print("\nTraining anomaly detector (Isolation Forest on normal transactions)...")
    iso = build_anomaly_detector(random_state=rs)
    fit_anomaly_on_normal(X_train_s, y_train, iso)
    proba_iso = anomaly_scores(iso, X_test_s)
    proba_iso = (proba_iso - proba_iso.min()) / (proba_iso.max() - proba_iso.min() + 1e-12)

    # Ensemble: average calibrated scores
    proba_ens = 0.5 * proba_sup + 0.5 * proba_iso

    min_recall = cfg["evaluation"].get("min_recall")
    metric = cfg["evaluation"]["threshold_metric"]

    results = {}
    for name, proba in [
        ("Supervised", proba_sup),
        ("Anomaly (Isolation Forest)", proba_iso),
        ("Ensemble", proba_ens),
    ]:
        thr, prec, rec = find_optimal_threshold(
            y_test, proba, metric=metric, min_recall=min_recall
        )
        print(f"\nOptimal threshold for {name}: {thr:.4f} (P={prec:.4f}, R={rec:.4f})")
        results[name] = print_metrics(y_test, proba, thr, title=name)
        plot_precision_recall(
            y_test, proba,
            output_path=out_dir / f"pr_curve_{name.lower().replace(' ', '_')}.png",
            title=f"PR Curve — {name}",
        )

    if cfg["output"]["save_models"]:
        joblib.dump(clf, out_dir / "supervised_model.joblib")
        joblib.dump(iso, out_dir / "anomaly_model.joblib")
        joblib.dump(scaler, out_dir / "scaler.joblib")
        print(f"\nModels saved to {out_dir.resolve()}")

    return clf, iso, scaler, results


if __name__ == "__main__":
    run_pipeline()
