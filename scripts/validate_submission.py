#!/usr/bin/env python3
"""Validate an Award B submission file against sample_submission.csv."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd


ID_LIKE = {"row_id", "id", "index"}


def infer_target_column(sample: pd.DataFrame) -> str:
    non_id = [c for c in sample.columns if c.lower() not in ID_LIKE]
    numeric = [c for c in non_id if pd.api.types.is_numeric_dtype(sample[c])]
    if numeric:
        return numeric[-1]
    if non_id:
        return non_id[-1]
    raise ValueError("Could not infer target column from sample submission")


def validate(submission_path: Path, sample_path: Path) -> None:
    submission = pd.read_csv(submission_path)
    sample = pd.read_csv(sample_path)

    if "row_id" not in sample.columns:
        raise ValueError("Sample submission must contain a row_id column")

    target_col = infer_target_column(sample)
    expected_cols = ["row_id", target_col]
    if list(submission.columns) != expected_cols:
        raise ValueError(f"Submission columns must be {expected_cols}, got {list(submission.columns)}")

    if len(submission) != len(sample):
        raise ValueError(f"Submission has {len(submission)} rows; expected {len(sample)}")

    if not submission["row_id"].is_unique:
        raise ValueError("Submission row_id values are not unique")

    missing = set(sample["row_id"]) - set(submission["row_id"])
    extra = set(submission["row_id"]) - set(sample["row_id"])
    if missing or extra:
        raise ValueError(f"row_id mismatch: missing={len(missing)}, extra={len(extra)}")

    preds = submission[target_col]
    if preds.isna().any():
        raise ValueError("Predictions contain NaN values")

    if not np.isfinite(preds.to_numpy(dtype=float)).all():
        raise ValueError("Predictions contain non-finite values")

    print(f"OK: {submission_path} matches {sample_path}")
    print(preds.describe().round(4).to_string())


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print("Usage: validate_submission.py SUBMISSION_CSV SAMPLE_SUBMISSION_CSV", file=sys.stderr)
        return 2
    validate(Path(argv[1]), Path(argv[2]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
