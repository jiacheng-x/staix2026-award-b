# Output Review Checklist

Use this checklist before ending an Award B run.

## Data and Paths

- `data/DATA_DESCRIPTION.md` was read.
- All modeling inputs came from `data/`.
- No external datasets, private files, or GPU-only assets are required.

## Model

- The target column was inferred from the sample submission or data description.
- The training target file was identified by the target column.
- Train and validation covariates were merged only on shared key columns.
- Numeric covariate missingness flags are preserved.
- Panel-style numeric covariates use entity-local carry-forward/backfill before
  median fallback where applicable.
- The model trains from scratch during the run.
- A simple grouped/global-mean fallback exists.

## Output

- `submission.csv` exists in the repository root.
- Output columns are exactly:

```text
row_id,<target_column_name>
```

- Row IDs match the sample submission.
- Predictions are numeric and finite.
- Row count matches the sample submission.
- `report.pdf` exists in the repository root and is non-empty.

## Repository

- `data/` is empty before pushing the final repository.
- Team name and member info are filled in the Award A notebook's first cell.
- GitHub repository URL is filled in the Award A notebook's first cell.
- Repository commit is tagged `award-b-submission` if the team wants a stable
  final reference.
