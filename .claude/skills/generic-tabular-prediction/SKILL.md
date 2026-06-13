# Generic Tabular Prediction Skill

Use this skill for unknown tabular prediction datasets with a hidden validation
target and a sample submission.

## Steps

1. Locate `sample_submission.csv`.
2. Infer `row_id` and target column.
3. Locate the training target file by searching for the target column.
4. Locate covariate files by shared key columns and train/validation path names.
5. Merge targets to covariates on common keys.
6. Build features:
   - numeric columns with missingness flags
   - entity-local carry-forward/backfill for panel-style covariates when an
     entity and time order can be inferred
   - median fallback for remaining missing numeric values
   - categorical columns with deterministic factorization
   - long text columns with TF-IDF/SVD if scikit-learn is available
7. Train a robust model:
   - try ExtraTrees/HistGradientBoosting when scikit-learn is available
   - otherwise use grouped means
8. Write `submission.csv`.
9. Write `report.pdf`.

## Guardrails

- Do not use external data.
- Keep runtime short.
- Preserve missingness information; do not silently erase missing covariate
  patterns.
- Validate schema before finishing.
