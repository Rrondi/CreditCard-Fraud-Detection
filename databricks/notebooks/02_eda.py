# Databricks notebook source
# MAGIC %md
# MAGIC # 02 — Exploratory analysis (imbalanced fraud data)

# COMMAND ----------

dbutils.widgets.text("catalog", "main")
dbutils.widgets.text("schema", "fraud_detection")
dbutils.widgets.text("repo_path", "")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
table_name = f"{catalog}.{schema}.creditcard"

# COMMAND ----------

from src.databricks_setup import add_repo_to_path

add_repo_to_path(dbutils.widgets.get("repo_path") or None)

# COMMAND ----------

df = spark.table(table_name)
display(df.summary())

# COMMAND ----------

spark.sql(
    f"""
    SELECT
      Class,
      COUNT(*) AS n,
      ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 4) AS pct
    FROM {table_name}
    GROUP BY Class
    ORDER BY Class
    """
).display()

# COMMAND ----------

stats = df.groupBy("Class").count().orderBy("Class")
display(stats)

total = df.count()
fraud = df.filter("Class = 1").count()
print(f"Total transactions: {total:,}")
print(f"Fraudulent: {fraud:,} ({100 * fraud / total:.4f}%)")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Amount distribution by class

# COMMAND ----------

display(
    df.select("Class", "Amount")
    .groupBy("Class")
    .avg("Amount")
)

# COMMAND ----------

import matplotlib.pyplot as plt
import pandas as pd

sample = df.select("Amount", "Class").sample(fraction=0.01, seed=42).toPandas()
for label, grp in sample.groupby("Class"):
    plt.hist(grp["Amount"], bins=50, alpha=0.5, label=f"Class={label}", density=True)
plt.xlabel("Amount")
plt.ylabel("Density")
plt.legend()
plt.title("Transaction amount by class (1% sample)")
plt.show()
