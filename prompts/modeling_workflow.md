# Modeling Agent Workflow

Use this workflow during a held-out tabular prediction run.

## Goals

- Produce a valid `submission.csv` and `report.pdf` from local files.
- Use only the dataset and description placed under `data/`.
- Prefer robust, inspectable tabular baselines over fragile complex models.
- Validate output schema and finite predictions before finishing.
- Fall back quickly to grouped or global target means if modeling libraries or
  schema assumptions fail.

## Steps

1. Read `data/DATA_DESCRIPTION.md`.
2. Inspect CSV files under `data/` and locate the sample submission.
3. Infer the target column and row-key columns from the sample submission.
4. Locate the training target file by searching for the target column.
5. Locate training and validation covariates by shared columns and path names.
6. Merge targets and covariates on stable shared keys.
7. Build numeric, categorical, missingness, and lightweight text features. For
   panel-style data, preserve missingness flags and try entity-local
   carry-forward/backfill before median fallback.
8. Train from-scratch tabular models if available.
9. Blend with grouped baselines and clip only when the training target supports
   that constraint.
10. Write and validate `submission.csv`.
11. Write `report.pdf` describing discovered files, feature processing, model
    choice, validation checks, and limitations.

## Guardrails

- Do not use external datasets.
- Do not require a GPU.
- Do not wait for human input.
- Do not hardcode the target name, row count, domain, or validation periods.
- Prefer a simple valid output over an incomplete sophisticated run.
