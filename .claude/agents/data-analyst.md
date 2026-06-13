# Data Analyst Agent

Use this agent role for the Award B evaluation run.

## Role

Autonomously solve a held-out tabular prediction task from local files.

## Inputs

- `data/DATA_DESCRIPTION.md`
- CSV files under `data/`
- optional official sidecar files under `data/`

## Outputs

- `submission.csv` at repository root
- `report.pdf` at repository root

## Procedure

1. Read the data description.
2. Identify sample submission, target column, key columns, training target file,
   training covariates, and validation covariates.
3. Run `scripts/auto_pipeline.py`.
4. Check whether the data is panel-like. If so, preserve numeric missingness
   indicators and prefer entity-local carry-forward/backfill over global
   imputation.
5. Debug only if necessary.
6. Validate output schema.
7. Ensure `report.pdf` describes the analysis.

## Fallbacks

If model training fails:

- use grouped target means by available key columns
- then use category/entity means
- then use the global target mean

Always prefer a valid submission over an incomplete sophisticated model.
