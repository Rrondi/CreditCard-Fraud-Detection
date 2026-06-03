# Databricks — Credit Card Fraud Detection

Translate the local project into a **Lakehouse + MLflow** workflow on Databricks.

## Architecture

```
creditcard.csv (Volume)
        ↓
01_ingest  →  Delta: catalog.fraud_detection.creditcard
        ↓
02_eda     →  fraud rate, amount plots
        ↓
03_train   →  MLflow run (XGBoost + Isolation Forest + metrics)
        ↓
04_batch_score  →  Delta: catalog.fraud_detection.transactions_scored
```

Same ML logic as `main.py`, reused from `src/`.

## Prerequisites

- Databricks workspace (Community or Premium)
- Cluster: **ML Runtime** 14.x+ (CPU is fine for this dataset)
- Unity Catalog enabled (recommended; `main` catalog or your catalog name)

## Step 1 — Get code into Databricks

**Option A — Repos (recommended)**

1. Push this project to GitHub / Azure DevOps.
2. Databricks → **Repos** → Add Repo → clone `CreditCardFraudDetection`.
3. Open notebooks under `databricks/notebooks/`.

**Option B — Import notebooks**

1. Workspace → Import → import each `.py` file from `databricks/notebooks/`.
2. Upload the whole `src/` folder or clone repo to a known path.

Set the **`repo_path`** widget if imports fail, e.g.:

`/Workspace/Repos/your.email@company.com/CreditCardFraudDetection`

## Step 2 — Upload data

1. Create schema: `main.fraud_detection` (or edit widgets).
2. Create Volume: `main.fraud_detection.raw`.
3. Upload Kaggle **`creditcard.csv`** to the Volume as:

   `/Volumes/main/fraud_detection/raw/creditcard.csv`

Update the **`raw_csv_path`** widget in `01_ingest` if your paths differ.

## Step 3 — Run notebooks in order

| Notebook | Purpose |
|----------|---------|
| `01_ingest.py` | CSV → Delta table `creditcard` |
| `02_eda.py` | Class imbalance, amount distributions |
| `03_train_register.py` | Train + MLflow log (+ optional UC registry) |
| `04_batch_score.py` | Batch predictions → `transactions_scored` |

### Widgets (typical values)

| Widget | Example |
|--------|---------|
| `catalog` | `main` |
| `schema` | `fraud_detection` |
| `experiment_name` | `/Shared/fraud_detection` |
| `mlflow_run_id` | *(paste from notebook 03 output)* |
| `threshold` | `0.35` or threshold printed in notebook 03 |

## Step 4 — MLflow & models

After notebook **03**:

- Open **Machine Learning → Experiments** → `/Shared/fraud_detection`.
- Compare runs: `ensemble_pr_auc`, `ensemble_f1`, etc.
- Artifacts: `supervised`, `anomaly`, `scaler`, PR curve PNG.

To register in **Unity Catalog**, set widget `register_to_uc` = `true` and `registered_model_prefix` = `main.fraud_detection` (requires `CREATE MODEL` on schema).

## Step 5 — Production-style workflow (optional)

Create a **Databricks Job** with 4 tasks:

1. Ingest → 2. Train → 3. Score (chain `mlflow_run_id` via task values from notebook 03).

Cluster spec: same ML runtime, single-node is OK for ~285k rows.

## Local vs Databricks mapping

| Local | Databricks |
|-------|------------|
| `data/creditcard.csv` | Volume + Delta `creditcard` |
| `python main.py` | Notebook `03_train_register` |
| `outputs/*.joblib` | MLflow artifacts |
| `app.py` / Streamlit | Notebook `04` or Model Serving (advanced) |
| `config.yaml` | Same file + `config.databricks.yaml` reference |

## Cluster libraries

Notebooks run:

```python
%pip install pyyaml imbalanced-learn xgboost
```

Install once on the cluster or use a cluster policy / init script for repeatability.

## Troubleshooting

| Issue | Fix |
|-------|-----|
| `ModuleNotFoundError: src` | Set `repo_path` widget to Repos root |
| Volume path not found | Create Volume and upload CSV; check path in Catalog UI |
| No MLflow runs | Run notebook 03 before 04; or paste `run_id` |
| UC register fails | Set `register_to_uc` = false first; fix catalog permissions later |

## Next learning steps on Databricks

- Add **Feature Store** for rolling transaction features
- Schedule **Jobs** for nightly retrain
- **Model Serving** endpoint for real-time fraud API
- Scale scoring with **Spark Pandas UDF** on larger data
