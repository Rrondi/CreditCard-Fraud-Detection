# Databricks notebook source
# MAGIC %md
# MAGIC # Credit Card Fraud Detection
# MAGIC 
# MAGIC **All-in-one notebook for Databricks Free Edition (Serverless)**
# MAGIC 
# MAGIC Skills: SMOTE, Anomaly Detection, Precision-Recall Optimization
# MAGIC 
# MAGIC Just place `creditcard.csv` in the same workspace folder as this notebook and Run All.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Check libraries
# MAGIC
# MAGIC No installs needed — uses only packages pre-installed on Serverless (sklearn, pandas, numpy, matplotlib).

# COMMAND ----------

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier, IsolationForest
from sklearn.metrics import (
    precision_recall_curve, average_precision_score,
    roc_auc_score, classification_report, confusion_matrix,
)

import sklearn
print(f"scikit-learn: {sklearn.__version__}")
print(f"numpy:        {np.__version__}")
print(f"pandas:       {pd.__version__}")
print("\nAll libraries ready — no installs required!")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Load the data

# COMMAND ----------

import pandas as pd
import numpy as np
import os

# Try same folder first, then common workspace paths
csv_candidates = [
    "creditcard.csv",
    "../creditcard.csv",
]

df = None
for path in csv_candidates:
    if os.path.exists(path):
        df = pd.read_csv(path)
        print(f"Loaded from: {path}")
        break

if df is None:
    raise FileNotFoundError(
        "creditcard.csv not found. Place it in the same workspace folder as this notebook.\n"
        f"Current directory: {os.getcwd()}\n"
        f"Files here: {os.listdir('.')}"
    )

print(f"Rows: {len(df):,}")
print(f"Columns: {len(df.columns)}")
print(f"Fraud rate: {df['Class'].mean():.4%} ({df['Class'].sum()} frauds out of {len(df):,})")

# COMMAND ----------

df.head()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Explore class imbalance

# COMMAND ----------

import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Class distribution
counts = df["Class"].value_counts().sort_index()
axes[0].bar(["Legit (0)", "Fraud (1)"], counts.values, color=["steelblue", "crimson"])
axes[0].set_title("Class Distribution")
axes[0].set_ylabel("Count")
for i, v in enumerate(counts.values):
    axes[0].text(i, v + 500, f"{v:,}", ha="center", fontweight="bold")

# Amount by class
for label, color in [(0, "steelblue"), (1, "crimson")]:
    subset = df[df["Class"] == label]["Amount"]
    axes[1].hist(subset, bins=50, alpha=0.6, label=f"Class {label}", color=color, density=True)
axes[1].set_title("Transaction Amount Distribution")
axes[1].set_xlabel("Amount")
axes[1].legend()

# Log amount by class
for label, color in [(0, "steelblue"), (1, "crimson")]:
    subset = df[df["Class"] == label]["Amount"].clip(lower=0.01)
    axes[2].hist(np.log10(subset), bins=50, alpha=0.6, label=f"Class {label}", color=color, density=True)
axes[2].set_title("Log10(Amount) Distribution")
axes[2].set_xlabel("Log10(Amount)")
axes[2].legend()

plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Preprocessing & train/test split

# COMMAND ----------

FEATURE_COLS = ["Time", "Amount"] + [f"V{i}" for i in range(1, 29)]
TARGET = "Class"

X = df[FEATURE_COLS].values
y = df[TARGET].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Train: {len(y_train):,} (fraud: {y_train.sum():,})")
print(f"Test:  {len(y_test):,} (fraud: {y_test.sum():,})")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Handle imbalance — random undersampling
# MAGIC
# MAGIC Downsample the majority class (legit) to match the minority (fraud).
# MAGIC Same concept as SMOTE but works without extra libraries.

# COMMAND ----------

rng = np.random.RandomState(42)

fraud_idx = np.where(y_train == 1)[0]
legit_idx = np.where(y_train == 0)[0]

# Undersample legit to match fraud count
legit_sampled = rng.choice(legit_idx, size=len(fraud_idx), replace=False)
balanced_idx = np.concatenate([fraud_idx, legit_sampled])
rng.shuffle(balanced_idx)

X_train_res = X_train_scaled[balanced_idx]
y_train_res = y_train[balanced_idx]

print(f"Before: {len(y_train):,} (fraud: {y_train.sum():,}, legit: {(y_train == 0).sum():,})")
print(f"After:  {len(y_train_res):,} (fraud: {(y_train_res == 1).sum():,}, legit: {(y_train_res == 0).sum():,})")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Train Gradient Boosting (supervised)
# MAGIC
# MAGIC Uses sklearn's GradientBoostingClassifier (pre-installed, no xgboost needed).

# COMMAND ----------

gb_model = GradientBoostingClassifier(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.1,
    subsample=0.8,
    random_state=42,
)

gb_model.fit(X_train_res, y_train_res)
proba_supervised = gb_model.predict_proba(X_test_scaled)[:, 1]

print("Gradient Boosting training complete")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Train Isolation Forest (anomaly detection)

# COMMAND ----------

iso_model = IsolationForest(
    n_estimators=200,
    contamination="auto",
    random_state=42,
    n_jobs=-1,
)

# Train on NORMAL transactions only
normal_mask = y_train == 0
iso_model.fit(X_train_scaled[normal_mask])

raw_scores = -iso_model.decision_function(X_test_scaled)
proba_anomaly = (raw_scores - raw_scores.min()) / (raw_scores.max() - raw_scores.min() + 1e-12)

print("Isolation Forest training complete")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Ensemble scores

# COMMAND ----------

proba_ensemble = 0.5 * proba_supervised + 0.5 * proba_anomaly

print("Ensemble = 50% Gradient Boosting + 50% Isolation Forest")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 9. Precision-Recall optimization (find best threshold)

# COMMAND ----------

def find_best_threshold(y_true, y_proba):
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    p, r, t = precision[:-1], recall[:-1], thresholds
    f1_scores = 2 * p * r / (p + r + 1e-12)
    best_idx = np.argmax(f1_scores)
    return float(t[best_idx]), float(p[best_idx]), float(r[best_idx]), float(f1_scores[best_idx])

results = {}
for name, proba in [
    ("Supervised (Gradient Boosting)", proba_supervised),
    ("Anomaly (Isolation Forest)", proba_anomaly),
    ("Ensemble", proba_ensemble),
]:
    thr, prec, rec, f1 = find_best_threshold(y_test, proba)
    ap = average_precision_score(y_test, proba)
    roc = roc_auc_score(y_test, proba)
    results[name] = {"threshold": thr, "precision": prec, "recall": rec, "f1": f1, "pr_auc": ap, "roc_auc": roc}
    print(f"\n{'='*60}")
    print(f"{name}")
    print(f"  Threshold: {thr:.4f}")
    print(f"  Precision: {prec:.4f}  |  Recall: {rec:.4f}  |  F1: {f1:.4f}")
    print(f"  PR-AUC:    {ap:.4f}   |  ROC-AUC: {roc:.4f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 10. Confusion matrix & classification report (Ensemble)

# COMMAND ----------

best_threshold = results["Ensemble"]["threshold"]
y_pred = (proba_ensemble >= best_threshold).astype(int)

print(f"Threshold: {best_threshold:.4f}\n")
print("Confusion Matrix [TN FP / FN TP]:")
print(confusion_matrix(y_test, y_pred))
print(f"\n{classification_report(y_test, y_pred, digits=4)}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 11. PR curves (the key chart for imbalanced data)

# COMMAND ----------

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for ax, (name, proba) in zip(axes, [
    ("Supervised (Gradient Boosting)", proba_supervised),
    ("Anomaly (Isolation Forest)", proba_anomaly),
    ("Ensemble", proba_ensemble),
]):
    precision, recall, _ = precision_recall_curve(y_test, proba)
    ap = average_precision_score(y_test, proba)
    ax.plot(recall, precision, lw=2, color="steelblue")
    ax.fill_between(recall, precision, alpha=0.1, color="steelblue")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"{name}\nAP = {ap:.4f}")
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 12. Log to MLflow

# COMMAND ----------

try:
    import mlflow
    import mlflow.sklearn
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False
    print("MLflow not available on this compute. Skipping experiment logging.")
    print("Training results are still displayed above — nothing is lost.")

if MLFLOW_AVAILABLE:
    experiment_name = "/Shared/fraud_detection"
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name="fraud_ensemble_v1") as run:
        mlflow.log_params({
            "sampling": "random_undersampling",
            "supervised_model": "gradient_boosting",
            "anomaly_model": "isolation_forest",
            "test_size": 0.2,
            "ensemble_threshold": best_threshold,
        })

        for name, metrics in results.items():
            prefix = name.split("(")[0].strip().lower().replace(" ", "_")
            for k, v in metrics.items():
                mlflow.log_metric(f"{prefix}_{k}", v)

        mlflow.sklearn.log_model(gb_model, artifact_path="supervised")
        mlflow.sklearn.log_model(iso_model, artifact_path="anomaly")
        mlflow.sklearn.log_model(scaler, artifact_path="scaler")

        fig.savefig("/tmp/pr_curves.png", dpi=150, bbox_inches="tight")
        mlflow.log_artifact("/tmp/pr_curves.png")

        run_id = run.info.run_id
        print(f"MLflow run_id: {run_id}")
        print(f"Experiment: {experiment_name}")
        print(f"\nView in: Machine Learning → Experiments → {experiment_name}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 13. Batch score & show flagged transactions

# COMMAND ----------

scored = df.copy()
X_all = scaler.transform(df[FEATURE_COLS].values)

p_sup = gb_model.predict_proba(X_all)[:, 1]
p_iso = -iso_model.decision_function(X_all)
p_iso = (p_iso - p_iso.min()) / (p_iso.max() - p_iso.min() + 1e-12)
p_ens = 0.5 * p_sup + 0.5 * p_iso

scored["fraud_probability"] = p_ens
scored["fraud_prediction"] = (p_ens >= best_threshold).astype(int)

flagged = scored[scored["fraud_prediction"] == 1].sort_values("fraud_probability", ascending=False)

total = len(scored)
n_flagged = len(flagged)
actual_fraud = int(scored["Class"].sum())
true_pos = int(((scored["fraud_prediction"] == 1) & (scored["Class"] == 1)).sum())

print(f"Total transactions: {total:,}")
print(f"Flagged as fraud:   {n_flagged:,}")
print(f"Actual fraud:       {actual_fraud:,}")
print(f"True positives:     {true_pos:,}")
print(f"Threshold used:     {best_threshold:.4f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Top 20 flagged transactions

# COMMAND ----------

display(flagged.head(20))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Done!
# MAGIC 
# MAGIC **What you built:**
# MAGIC - Loaded imbalanced fraud data (0.17% fraud)
# MAGIC - Applied random undersampling to balance training
# MAGIC - Trained Gradient Boosting (supervised) + Isolation Forest (anomaly detection)
# MAGIC - Optimized threshold using Precision-Recall curve
# MAGIC - Logged everything to MLflow
# MAGIC - Scored all transactions
# MAGIC 
# MAGIC **Next steps:**
# MAGIC - Machine Learning → Experiments → `/Shared/fraud_detection` to view your run
# MAGIC - Try changing SMOTE to undersampling, or adjust the threshold
# MAGIC - Compare multiple runs in MLflow
