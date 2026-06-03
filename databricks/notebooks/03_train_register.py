# Databricks notebook source
# MAGIC %md
# MAGIC # 03 — Train models & log to MLflow
# MAGIC
# MAGIC Trains:
# MAGIC - XGBoost (with SMOTE / config sampling)
# MAGIC - Isolation Forest (anomaly detection on normal txns)
# MAGIC - Ensemble + PR-optimized threshold
# MAGIC
# MAGIC Models are logged to MLflow. Optionally register to Unity Catalog.

# COMMAND ----------

# MAGIC %pip install pyyaml imbalanced-learn xgboost -q

# COMMAND ----------

dbutils.widgets.text("catalog", "main")
dbutils.widgets.text("schema", "fraud_detection")
dbutils.widgets.text("experiment_name", "/Shared/fraud_detection")
dbutils.widgets.dropdown("register_to_uc", "false", ["true", "false"])
dbutils.widgets.text("registered_model_prefix", "main.fraud_detection")
dbutils.widgets.text("repo_path", "")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
experiment_name = dbutils.widgets.get("experiment_name")
register_to_uc = dbutils.widgets.get("register_to_uc") == "true"
registered_model_prefix = dbutils.widgets.get("registered_model_prefix")
table_name = f"{catalog}.{schema}.creditcard"

# COMMAND ----------

from src.databricks_setup import add_repo_to_path
from src.mlflow_pipeline import log_run
from src.train import load_config

root = add_repo_to_path(dbutils.widgets.get("repo_path") or None)
print(f"Repo root: {root}")

# COMMAND ----------

import pandas as pd

pdf = spark.table(table_name).toPandas()
print(f"Training rows: {len(pdf):,} | Fraud rate: {pdf['Class'].mean():.4%}")

# COMMAND ----------

cfg = load_config("config.yaml")
if register_to_uc:
    cfg.setdefault("databricks", {})["registered_model_prefix"] = registered_model_prefix

result = log_run(
    pdf,
    cfg,
    experiment_name=experiment_name,
    register_model=register_to_uc,
)

run_id = result["run_id"]
threshold = result["ensemble_threshold"]
print(f"MLflow run_id: {run_id}")
print(f"Ensemble threshold (production default): {threshold:.4f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### View run in MLflow UI
# MAGIC Open **Experiments** → `/Shared/fraud_detection` (or your experiment path).

# COMMAND ----------

displayHTML(
    f'<p>Run ID: <code>{run_id}</code></p>'
    f'<p>Ensemble threshold: <b>{threshold:.4f}</b></p>'
)

# Save run id for Job workflows (optional in interactive notebooks)
try:
    dbutils.jobs.taskValues.set(key="mlflow_run_id", value=run_id)
    dbutils.jobs.taskValues.set(key="ensemble_threshold", value=str(threshold))
except Exception:
    print("Tip: copy run_id into notebook 04 widget mlflow_run_id")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Optional: register alias (run after UC registration)
# MAGIC ```python
# MAGIC # client = MlflowClient()
# MAGIC # client.set_registered_model_alias("main.fraud_detection.supervised", "champion", version)
# MAGIC ```
