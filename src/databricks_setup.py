"""Helpers for running repo code inside Databricks notebooks."""

from __future__ import annotations

import sys
from pathlib import Path


def add_repo_to_path(repo_path: str | None = None) -> Path:
    """
    Ensure project root is on sys.path so `from src...` imports work.

    In Databricks Repos, `cwd` is usually the repo root when notebooks live under it.
    Pass repo_path via widget if imports fail.
    """
    candidates: list[Path] = []
    if repo_path:
        candidates.append(Path(repo_path))
    candidates.append(Path.cwd())
    candidates.append(Path.cwd().parent)

    for root in candidates:
        if (root / "src" / "train.py").exists():
            root_str = str(root.resolve())
            if root_str not in sys.path:
                sys.path.insert(0, root_str)
            return root
    raise FileNotFoundError(
        "Could not find project root (folder containing src/). "
        "Set the repo_path widget to your Repos clone path, e.g. "
        "/Workspace/Repos/you@company.com/CreditCardFraudDetection"
    )
