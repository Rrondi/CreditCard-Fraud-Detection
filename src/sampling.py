"""Resampling strategies for imbalanced fraud data."""

from imblearn.combine import SMOTETomek
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler


def apply_sampling(X, y, strategy: str = "smote", random_state: int = 42):
    """
    Apply resampling on training data only.

    Strategies:
      - none: no resampling
      - smote: synthetic minority oversampling
      - random_under: majority undersampling
      - smote_tomek: SMOTE + Tomek links cleaning
    """
    strategy = strategy.lower().strip()
    if strategy == "none":
        return X, y

    classes = set(y)
    if len(classes) < 2:
        raise ValueError(
            f"Sampling '{strategy}' requires both classes in training data. "
            f"Found only: {classes}. Use more rows or sampling.strategy: none."
        )

    if strategy == "smote":
        sampler = SMOTE(random_state=random_state)
    elif strategy == "random_under":
        sampler = RandomUnderSampler(random_state=random_state)
    elif strategy == "smote_tomek":
        sampler = SMOTETomek(random_state=random_state)
    else:
        raise ValueError(f"Unknown sampling strategy: {strategy}")

    X_res, y_res = sampler.fit_resample(X, y)
    return X_res, y_res
