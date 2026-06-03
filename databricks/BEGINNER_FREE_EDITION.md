# Beginner guide — Databricks Free (Community Edition)

Do these steps **in order**. Only move on when each step works.

---

## Step 1 — Compute (read this if Compute only shows SQL warehouses)

On **Databricks Free Edition**, the **Compute** page often shows **only SQL warehouses** — no “Create cluster” button. That is expected.

| Page | Use for fraud ML project? |
|------|---------------------------|
| **SQL warehouses** | No — SQL only, not Python training |
| **Notebook → Serverless** | **Yes** — this is what you use |

### Your real first step: create a notebook with Serverless

1. Log in to your workspace (Free or Community)
2. Left menu → **+ New** → **Notebook** (or **Workspace** → your folder → **Create** → **Notebook**)
3. Name it: `fraud_test`
4. At the **top right** of the notebook, open the **compute** dropdown (may say “Connect” or show a compute name)
5. Select **Serverless** (not a SQL warehouse)
6. Run one cell to test:

   ```python
   print("Hello from Databricks")
   ```

If it runs, your compute is ready. You do **not** need to create a cluster from the Compute menu.

### If you do not see “Serverless”

- Try **Environment** (top right) → pick a newer **Environment version** (e.g. v2 or v4)
- Or sign up for **Community Edition**: [community.cloud.databricks.com](https://community.cloud.databricks.com) — some accounts get a small cluster option in the notebook dropdown
- **Paid trial** (14 days): unlocks classic **all-purpose** ML clusters if you need full ML Runtime

### Community Edition vs Free Edition

| | Free Edition (Try Databricks) | Community Edition |
|--|-------------------------------|-------------------|
| Compute page | Usually SQL warehouses only | Sometimes limited cluster |
| Notebooks | Serverless | Serverless or small cluster |
| ML Runtime | Not officially supported | More likely to work with `%pip install` |

Free Edition may block some ML features; `pip install xgboost imbalanced-learn` in the notebook often still works for this project.

---

## Step 2 — Upload your CSV to DBFS

Free edition uses **DBFS** (simple file storage), not Volumes.

1. Left menu → **Add** → **Upload data to volume**  
   *or* **Data** → **Create table** → **Upload File**
2. Upload `creditcard.csv` from your PC (same file you used locally)
3. Note the path. Often it becomes:

   `/FileStore/creditcard.csv`

   or `/FileStore/tables/.../creditcard.csv`

4. To confirm, create a tiny notebook, attach cluster, run:

   ```python
   display(dbutils.fs.ls("/FileStore"))
   ```

   Find your file and copy the full path.

---

## Step 3 — Get the project into Databricks

Pick **one** method.

### Option A — GitHub + Repos (best if you use Git)

1. Push this folder to GitHub (can be a private repo)
2. Databricks → **Repos** → **Add Repo** → paste Git URL
3. Open repo folder: `CreditCardFraudDetection`

### Option B — No Git (simplest for many beginners)

1. **Import notebooks**: Workspace → **Import** → import each file from  
   `databricks/notebooks/` (`01_ingest.py`, `02_eda.py`, etc.)
2. **Upload `src` folder**: In your user folder, create  
   `/Workspace/Users/your.email@.../CreditCardFraudDetection/src`  
   and upload all `.py` files from local `src/` (drag and drop in the UI)
3. Also upload `config.yaml` to the same project folder

Set widget **`repo_path`** to that folder, e.g.:

`/Workspace/Users/you@email.com/CreditCardFraudDetection`

---

## Step 4 — Run notebook `01_ingest` (first notebook)

1. Open **`01_ingest`**
2. Top right: attach cluster **`fraud-ml`**
3. Set widgets for **Community Edition**:

   | Widget | Value |
   |--------|--------|
   | `catalog` | `hive_metastore` |
   | `schema` | `fraud_detection` |
   | `raw_csv_path` | `/FileStore/creditcard.csv` *(your actual path)* |
   | `repo_path` | `/Workspace/Users/.../CreditCardFraudDetection` |

4. Menu → **Run all**

If ingest works, you will see a message like: `Wrote Delta table: hive_metastore.fraud_detection.creditcard`

---

## Step 5 — Run the rest (in order)

| Order | Notebook | What it does |
|-------|----------|----------------|
| 2 | `02_eda` | Charts and fraud % |
| 3 | `03_train_register` | Trains models, logs to MLflow |
| 4 | `04_batch_score` | Writes scored table |

**Notebook 03 widgets (beginner):**

- `experiment_name`: `/Shared/fraud_detection`
- `register_to_uc`: **`false`** (Unity Catalog is limited on free tier)

**Notebook 04:**

- Copy **run_id** printed at the end of notebook 03 into widget `mlflow_run_id`
- Or leave blank to use the latest run

---

## Common beginner mistakes

| Problem | Fix |
|---------|-----|
| Cluster not running | Start cluster on **Compute** page |
| File not found | Fix `raw_csv_path` — list `/FileStore` |
| `No module named src` | Set `repo_path` widget; upload `src/` folder |
| Volume / UC errors | Use DBFS path + `hive_metastore` catalog |
| SMOTE error | Use full `creditcard.csv`, not a tiny slice |

---

## What you are learning

1. **Cluster** = computer that runs your code  
2. **DBFS** = where files live  
3. **Delta table** = structured data (replaces CSV in the lake)  
4. **MLflow** = experiment tracking (notebook 03)  
5. **Batch score** = apply model to every row (notebook 04)

---

## After you finish

- **MLflow**: Machine Learning → Experiments → `/Shared/fraud_detection`
- **Data**: Data → search table `creditcard` or `transactions_scored`

Next level (later): Git Repos, Jobs, Model Serving — not needed for day one.
