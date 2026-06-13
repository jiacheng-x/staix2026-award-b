# Runbook

## Expected Evaluation Flow

Organizers will clone this repository, populate `data/`, open Claude Code, and
issue:

```text
Do the data analysis.
```

The persistent instruction file `CLAUDE.md` tells the agent to read the dataset
description, run the generic pipeline, debug if needed, and produce
`submission.csv` and `report.pdf` in the repository root.

## Manual Smoke Test

If you want to test with a local dataset:

```bash
python scripts/auto_pipeline.py --data-dir data --output submission.csv --report report.pdf
python scripts/validate_submission.py submission.csv data/sample_submission.csv
```

## Required Outputs

```text
submission.csv
report.pdf
```

`submission.csv` must match the sample submission row IDs and target column.
`report.pdf` should summarize:

- discovered files
- target and key columns
- feature processing
- modeling method
- validation/schema checks
- limitations

## Before Final Push

1. Ensure `data/` contains no competition data.
2. Commit the repository.
3. Tag the final commit:

```bash
git tag award-b-submission
git push origin award-b-submission
```

4. Update the first markdown cell of the Award A notebook with the GitHub URL.
