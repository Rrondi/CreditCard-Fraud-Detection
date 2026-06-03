# Databricks notebook source
# MAGIC %md
# MAGIC # 01 — Ingest credit card data to Delta
# MAGIC
# MAGIC Upload `creditcard.csv` to a **Volume** (recommended) or DBFS, then run this notebook.
# MAGIC
# MAGIC **Steps**
# MAGIC 1. Catalog Explorer → your catalog → Create schema `fraud_detection`
# MAGIC 2. Create Volume `raw` and upload `creditcard.csv`
# MAGIC 3. Set widgets below and run all cells

# COMMAND ----------

# MAGIC %pip install pyyaml imbalanced-learn xgboost -q

# COMMAND ----------

dbutils.widgets.text("catalog", "main")
dbutils.widgets.text("schema", "fraud_detection")
dbutils.widgets.text("raw_csv_path", "/Volumes/main/fraud_detection/raw/creditcard.csv")
dbutils.widgets.text("repo_path", "")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
raw_csv_path = dbutils.widgets.get("raw_csv_path")
repo_path = dbutils.widgets.get("repo_path") or None

# COMMAND ----------

from src.databricks_setup import add_repo_to_path

root = add_repo_to_path(repo_path)
print(f"Repo root: {root}")

# COMMAND ----------

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {catalog}.{schema}")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {catalog}.{schema}.raw")

table_name = f"{catalog}.{schema}.creditcard"
print(f"Loading CSV from: {raw_csv_path}")
print(f"Target table: {table_name}")

# COMMAND ----------

df = (
    spark.read.option("header", True)
    .option("inferSchema", True)
    .csv(raw_csv_path)
)

# Ensure Class is numeric
from pyspark.sql.functions import col

if "Class" in df.columns:
    df = df.withColumn("Class", col("Class").cast("int"))

display(df.limit(5))
print(f"Row count: {df.count():,}")

# COMMAND ----------

(
    df.write.format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(table_name)
)

print(f"Wrote Delta table: {table_name}")
spark.sql(f"DESCRIBE EXTENDED {table_name}").display()
