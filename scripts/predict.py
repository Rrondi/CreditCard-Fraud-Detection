"""Score new transactions with saved models."""

import argparse
from pathlib import Path

import pandas as pd

from src.scoring import score_transactions


def main():
    parser = argparse.ArgumentParser(description="Predict fraud on a CSV batch")
    parser.add_argument("input_csv", help="CSV with same features as training (no Class column required)")
    parser.add_argument("--models-dir", default="outputs", help="Directory with saved .joblib files")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    df = pd.read_csv(args.input_csv)
    out, summary = score_transactions(df, models_dir=args.models_dir, threshold=args.threshold)

    out_path = Path(args.input_csv).with_name(Path(args.input_csv).stem + "_scored.csv")
    out.to_csv(out_path, index=False)
    print(f"Scored {summary['total']:,} rows -> {out_path}")
    print(f"Flagged fraud: {summary['flagged']:,} (threshold={args.threshold})")


if __name__ == "__main__":
    main()
