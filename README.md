# Credit Card Fraud Detection

Machine learning pipeline to detect fraudulent transactions from **highly imbalanced** credit card data.

## Skills demonstrated

| Skill | Implementation |
|--------|----------------|
| **Imbalanced classification** | Stratified splits, `scale_pos_weight` on XGBoost |
| **SMOTE / undersampling** | `smote`, `random_under`, `smote_tomek` via `config.yaml` |
| **Anomaly detection** | Isolation Forest trained on **normal** transactions only |
| **Precision–recall optimization** | Threshold tuned on validation PR curve (F1 or min-recall) |

## Do you need to provide data?

**For real results — yes.** The project expects the public **Credit Card Fraud Detection** dataset:

1. Download **`creditcard.csv`** from [Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (free account required), **or** [Zenodo mirror](https://zenodo.org/records/7395559).
2. Place the file at: `data/creditcard.csv`

**For a quick demo without Kaggle** — no. Generate a small synthetic file:

```bash
python scripts/generate_sample_data.py
```

That creates `data/creditcard.csv` (~10k rows) so you can run the pipeline immediately. Replace it with the real Kaggle file when you are ready.

## Setup

```bash
cd CreditCardFraudDetection
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Train

```bash
python main.py
```

Edit `config.yaml` to change sampling (`smote`, `random_under`, `smote_tomek`, `none`) or models.

Outputs (metrics, PR curves, saved models) go to `outputs/`.

## Web app (upload CSV in browser)

After training (`python main.py`):

```bash
pip install streamlit
streamlit run app.py
```

Opens a local site (usually http://localhost:8501). Upload a CSV with `Time`, `Amount`, `V1`–`V28`, adjust the fraud threshold, and download scored results.

## Predict on new transactions (CLI)

After training:

```bash
python scripts/predict.py path/to/transactions.csv --threshold 0.35
```

## Databricks

See **[databricks/README.md](databricks/README.md)** for Lakehouse ingest, MLflow training, and batch scoring notebooks.

## Project layout

```
├── config.yaml          # sampling, models, evaluation settings
├── main.py              # entry point
├── data/
│   └── creditcard.csv   # you provide (or generate sample)
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── sampling.py      # SMOTE / undersampling
│   ├── models.py        # XGBoost + Isolation Forest
│   ├── evaluation.py    # PR-AUC, threshold tuning
│   └── train.py
├── scripts/
│   ├── generate_sample_data.py
│   └── predict.py
├── databricks/
│   ├── README.md
│   └── notebooks/       # 01 ingest → 04 batch score
├── src/mlflow_pipeline.py
└── outputs/             # models & plots after training
```

## Dataset (reference)

~284k transactions, **0.17%** fraud, features `Time`, `Amount`, `V1`–`V28`, label `Class` (0=legit, 1=fraud).
