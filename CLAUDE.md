# Claude Code Instructions

You are running an autonomous data-analysis pipeline for an undisclosed tabular
prediction task. The user prompt will be: "Do the data analysis."

Your job is to produce two files in the repository root:

```text
submission.csv
report.pdf
```

## Rules

- Use only files in `data/` and code/configuration already committed in this
  repository.
- Do not download external datasets.
- Do not require a GPU.
- Do not wait for human input.
- Stay within the two-hour wall-clock and 1,000,000-token caps.
- If a sophisticated approach fails, fall back to a simple valid model quickly.

## Required Workflow

1. Read `data/DATA_DESCRIPTION.md`.
2. Inspect the files under `data/`.
3. Run the generic fallback pipeline:

```bash
python scripts/auto_pipeline.py --data-dir data --output submission.csv --report report.pdf
```

4. If the script fails, inspect the traceback and adapt the script or write a
   small task-specific runner using only local data.
5. Validate that `submission.csv` exists in the repository root and has exactly
   two columns: `row_id` and the target column required by the sample submission.
6. Validate that all predictions are finite.
7. Validate that `report.pdf` exists and is non-empty.
8. Summarize what was done in the final Claude response.

## Modeling Guidance

- Prefer robust tabular baselines over fragile complex models.
- Use train/validation covariates if present.
- Merge on shared key columns.
- Encode categorical columns deterministically.
- Extract compact features from long text columns.
- Preserve missingness indicators for numeric columns.
- For panel-style data, impute numeric covariates within entity over time using
  carry-forward/backfill before falling back to global medians.
- Use grouped target means as a fallback/blend when possible.
- Clip predictions to non-negative values if the training target is non-negative.

## Output Contract

Do not stop until both files exist:

```text
submission.csv
report.pdf
```
