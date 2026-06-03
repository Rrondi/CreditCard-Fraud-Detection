# Databricks notebook source
# MAGIC %md
# MAGIC # 04 — Batch score transactions (Delta → Delta)
# MAGIC
# MAGIC Loads models from an MLflow run, scores the creditcard table, writes `transactions_scored`.

# COMMAND ----------

dbutils.widgets.text("catalog", "main")
dbutils.widgets.text("schema", "fraud_detection")
dbutils.widgets.text("mlflow_run_id", "")
dbutils.widgets.text("threshold", "0.35")
dbutils.widgets.text("repo_path", "")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
run_id = dbutils.widgets.get("mlflow_run_id")
threshold = float(dbutils.widgets.get("threshold"))
source_table = f"{catalog}.{schema}.creditcard"
target_table = f"{catalog}.{schema}.transactions_scored"

# COMMAND ----------

from src.databricks_setup import add_repo_to_path

add_repo_to_path(dbutils.widgets.get("repo_path") or None)

# COMMAND ----------

import mlflow
import pandas as pd
from pyspark.sql import functions as F

from src.models import anomaly_scores
from src.scoring import FEATURE_COLUMNS

if not run_id:
    # Use latest run from experiment if run_id not set
    experiment_name = "/Shared/fraud_detection"
    exp = mlflow.get_experiment_by_name(experiment_name)
    if exp is None:
        raise ValueError("Set mlflow_run_id widget or create experiment /Shared/fraud_detection")
    runs = mlflow.search_runs(experiment_ids=[exp.experiment_id], order_by=["start_time DESC"], max_results=1)
    if runs.empty:
        raise ValueError("No MLflow runs found. Run notebook 03 first.")
    run_id = runs.iloc[0]["run_id"]
    print(f"Using latest run_id: {run_id}")

clf = mlflow.sklearn.load_model(f"runs:/{run_id}/supervised")
iso = mlflow.sklearn.load_model(f"runs:/{run_id}/anomaly")
scaler = mlflow.sklearn.load_model(f"runs:/{run_id}/scaler")

# COMMAND ----------

pdf = spark.table(source_table).toPandas()
features = pdf[FEATURE_COLUMNS]
X = scaler.transform(features.values)

p_sup = clf.predict_proba(X)[:, 1]
p_iso = anomaly_scores(iso, X)
p_iso = (p_iso - p_iso.min()) / (p_iso.max() - p_iso.min() + 1e-12)
p_ens = 0.5 * p_sup + 0.5 * p_iso

pdf["fraud_probability_supervised"] = p_sup
pdf["fraud_probability_anomaly"] = p_iso
pdf["fraud_probability"] = p_ens
pdf["fraud_prediction"] = (p_ens >= threshold).astype(int)

flagged = int(pdf["fraud_prediction"].sum())
print(f"Scored {len(pdf):,} rows | Flagged fraud: {flagged:,} (threshold={threshold})")

# COMMAND ----------

scored = spark.createDataFrame(pdf)
(
    scored.write.format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(target_table)
)

print(f"Wrote: {target_table}")
display(spark.table(target_table).filter("fraud_prediction = 1").orderBy(F.desc("fraud_probability")).limit(20))

# COMMAND ----------

spark.sql(
    f"""
    SELECT fraud_prediction, Class, COUNT(*) AS n
    FROM {target_table}
    GROUP BY fraud_prediction, Class
    ORDER BY fraud_prediction, Class
    """
).display()
