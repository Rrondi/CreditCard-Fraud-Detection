"""Web UI: upload transactions and detect fraud."""

import pandas as pd
import streamlit as st

from src.scoring import FEATURE_COLUMNS, models_available, score_transactions

st.set_page_config(
    page_title="Fraud Detection",
    page_icon="💳",
    layout="wide",
)

st.title("Credit Card Fraud Detection")
st.caption(
    "Upload a CSV with transaction features. The ensemble model flags likely fraud."
)

with st.sidebar:
    st.header("Settings")
    models_dir = st.text_input("Models folder", value="outputs")
    threshold = st.slider(
        "Fraud threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.35,
        step=0.01,
        help="Higher = fewer alerts. Lower = catch more fraud.",
    )
    max_display = st.number_input(
        "Max rows to display",
        min_value=100,
        max_value=50000,
        value=5000,
        step=100,
    )
    st.divider()
    st.markdown("**Required CSV columns**")
    st.code(", ".join(FEATURE_COLUMNS[:4]) + ", V1 … V28")
    st.markdown("Optional: `Class` (0/1) if you have labels.")

if not models_available(models_dir):
    st.error(
        f"No trained models in `{models_dir}/`. "
        "Run `python main.py` first, then refresh this page."
    )
    st.stop()

uploaded = st.file_uploader("Upload transactions (CSV)", type=["csv"])

if uploaded is None:
    st.info("Choose a CSV file to score.")
    st.stop()

file_id = f"{uploaded.name}_{uploaded.size}"
if (
    "scored_file_id" not in st.session_state
    or st.session_state.scored_file_id != file_id
    or st.session_state.get("threshold") != threshold
    or st.session_state.get("models_dir") != models_dir
):
    try:
        df = pd.read_csv(uploaded)
        if df.empty:
            st.error("The uploaded CSV has no rows.")
            st.stop()
        result, summary = score_transactions(
            df,
            models_dir=models_dir,
            threshold=threshold,
        )
    except Exception as e:
        st.error(f"Could not score file: {e}")
        st.exception(e)
        st.stop()

    st.session_state.scored_file_id = file_id
    st.session_state.threshold = threshold
    st.session_state.models_dir = models_dir
    st.session_state.result = result
    st.session_state.summary = summary

result = st.session_state.result
summary = st.session_state.summary

total = int(summary["total"])
flagged = int(summary["flagged"])
fraud_pct = 100.0 * flagged / max(total, 1)
thr = float(summary["threshold"])

col1, col2, col3, col4 = st.columns(4)
col1.metric("Transactions", total)
col2.metric("Flagged as fraud", flagged)
col3.metric("Fraud rate (predicted)", f"{fraud_pct:.2f}%")
col4.metric("Threshold", f"{thr:.2f}")

if summary.get("has_labels"):
    st.subheader("Evaluation (Class column present)")
    ec1, ec2, ec3, ec4 = st.columns(4)
    ec1.metric("Actual fraud", int(summary["actual_fraud"]))
    ec2.metric("True positives", int(summary["true_positives"]))
    ec3.metric("False positives", int(summary["false_positives"]))
    ec4.metric("False negatives", int(summary["false_negatives"]))

if total > max_display:
    st.warning(
        f"Scored {total:,} rows (all included in download). "
        f"Showing first {max_display:,} rows in the table below."
    )

display = result.head(int(max_display))

tab_all, tab_fraud = st.tabs(["All transactions", "Flagged only"])

with tab_all:
    st.dataframe(
        display,
        use_container_width=True,
        height=400,
    )

with tab_fraud:
    flagged_df = result[result["fraud_prediction"] == 1].sort_values(
        "fraud_probability", ascending=False
    )
    if flagged_df.empty:
        st.success("No transactions flagged at this threshold.")
    else:
        st.dataframe(
            flagged_df.head(int(max_display)),
            use_container_width=True,
            height=400,
        )

csv_bytes = result.to_csv(index=False).encode("utf-8")
st.download_button(
    label="Download scored CSV",
    data=csv_bytes,
    file_name="transactions_scored.csv",
    mime="text/csv",
)
