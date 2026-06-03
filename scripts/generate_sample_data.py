"""
Generate a small synthetic dataset for quick local testing (no Kaggle download).

Not representative of real fraud patterns — use creditcard.csv for real experiments.
"""

from pathlib import Path

import numpy as np
import pandas as pd

N = 10_000
FRAUD_RATE = 0.005
RNG = np.random.default_rng(42)


def main():
    n_fraud = int(N * FRAUD_RATE)
    n_legit = N - n_fraud

    def block(n, shift=0.0):
        return RNG.normal(shift, 1.0, size=(n, 28))

    legit = block(n_legit, shift=0.0)
    fraud = block(n_fraud, shift=2.5)

    V = np.vstack([legit, fraud])
    labels = np.array([0] * n_legit + [1] * n_fraud)
    RNG.shuffle(labels)
    idx = RNG.permutation(N)
    V, labels = V[idx], labels[idx]

    time = np.sort(RNG.uniform(0, 172_800, size=N))
    amount = RNG.exponential(scale=80, size=N)
    amount[labels == 1] *= RNG.uniform(1.5, 4.0, size=n_fraud)

    cols = {f"V{i}": V[:, i - 1] for i in range(1, 29)}
    df = pd.DataFrame({"Time": time, "Amount": amount, **cols, "Class": labels})

    out = Path(__file__).resolve().parents[1] / "data" / "creditcard.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote synthetic sample ({N:,} rows) to {out}")
    print(f"Fraud rate: {labels.mean():.4%}")


if __name__ == "__main__":
    main()
