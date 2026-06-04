"""Flask web app — HTML UI for fraud detection (AWS-deployable)."""

import os
from io import BytesIO
from pathlib import Path

import pandas as pd
from flask import (
    Flask,
    flash,
    redirect,
    render_template,
    request,
    send_file,
    url_for,
)

from src.scoring import FEATURE_COLUMNS, models_available, score_transactions

MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "50"))
MODELS_DIR = os.environ.get("MODELS_DIR", "outputs")


def create_app():
    app = Flask(__name__)
    app.secret_key = os.environ.get("SECRET_KEY", "dev-change-me-in-production")
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024

    @app.context_processor
    def inject_globals():
        return {
            "models_ready": models_available(MODELS_DIR),
            "feature_columns": FEATURE_COLUMNS,
        }

    @app.route("/")
    def index():
        default_threshold = float(os.environ.get("DEFAULT_THRESHOLD", "0.35"))
        return render_template(
            "index.html",
            default_threshold=default_threshold,
            models_dir=MODELS_DIR,
        )

    @app.route("/health")
    def health():
        return {"status": "ok", "models_loaded": models_available(MODELS_DIR)}, 200

    @app.route("/score", methods=["POST"])
    def score():
        if not models_available(MODELS_DIR):
            flash("Models not found. Train with `python main.py` and deploy the outputs/ folder.", "error")
            return redirect(url_for("index"))

        uploaded = request.files.get("csv_file")
        if not uploaded or uploaded.filename == "":
            flash("Please choose a CSV file.", "error")
            return redirect(url_for("index"))

        if not uploaded.filename.lower().endswith(".csv"):
            flash("Only CSV files are supported.", "error")
            return redirect(url_for("index"))

        try:
            threshold = float(request.form.get("threshold", "0.35"))
        except ValueError:
            flash("Invalid threshold.", "error")
            return redirect(url_for("index"))

        threshold = max(0.0, min(1.0, threshold))

        try:
            df = pd.read_csv(uploaded)
            if df.empty:
                flash("The CSV file has no rows.", "error")
                return redirect(url_for("index"))

            result, summary = score_transactions(df, models_dir=MODELS_DIR, threshold=threshold)
        except Exception as e:
            flash(f"Scoring failed: {e}", "error")
            return redirect(url_for("index"))

        flagged = result[result["fraud_prediction"] == 1].sort_values(
            "fraud_probability", ascending=False
        )
        preview_cols = [c for c in ["Time", "Amount", "fraud_probability", "fraud_prediction"] if c in result.columns]

        return render_template(
            "results.html",
            summary=summary,
            preview_flagged=flagged.head(50)[preview_cols].to_dict("records"),
            columns=preview_cols,
            threshold=threshold,
        )

    @app.route("/download", methods=["POST"])
    def download():
        if not models_available(MODELS_DIR):
            flash("Models not available.", "error")
            return redirect(url_for("index"))

        uploaded = request.files.get("csv_file")
        if not uploaded or uploaded.filename == "":
            flash("Please upload a CSV again to download results.", "error")
            return redirect(url_for("index"))

        try:
            threshold = float(request.form.get("threshold", "0.35"))
            threshold = max(0.0, min(1.0, threshold))
            df = pd.read_csv(uploaded)
            result, _ = score_transactions(df, models_dir=MODELS_DIR, threshold=threshold)
        except Exception as e:
            flash(f"Download failed: {e}", "error")
            return redirect(url_for("index"))

        buf = BytesIO()
        result.to_csv(buf, index=False)
        buf.seek(0)
        return send_file(
            buf,
            mimetype="text/csv",
            as_attachment=True,
            download_name="transactions_scored.csv",
        )

    return app
