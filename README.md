# Autonomous Tabular Prediction Pipeline

This repository is a scaffold for a general-purpose
AI-driven data-analysis pipeline. It is designed to be opened in Claude Code and
run with the single prompt:

```text
Do the data analysis.
```

The pipeline is intentionally not hardcoded to any specific domain. It expects
organizers to populate `data/` with a held-out tabular prediction task and a
`data/DATA_DESCRIPTION.md` file. The agent then inspects the schema, builds a
valid prediction workflow, writes `submission.csv` to the repository root, and
creates `report.pdf`.

## Repository Layout

```text
award_b_submission/
├── data/                         # empty at submission time; organizers populate
├── CLAUDE.md                     # persistent guidance for Claude Code
├── .claude/
│   ├── agents/data-analyst.md
│   └── skills/generic-tabular-prediction/SKILL.md
├── scripts/
│   ├── auto_pipeline.py          # generic fallback analysis pipeline
│   └── validate_submission.py    # output-schema validator
├── prompts/
│   ├── modeling_workflow.md
│   └── notebook_review_checklist.md
├── ARCHITECTURE.md
├── RUNBOOK.md
└── EXPERIMENT_SUMMARY.md
```

## What the Agent Does

1. Reads `data/DATA_DESCRIPTION.md`.
2. Locates training target, covariate, validation, and sample-submission files.
3. Infers the target column and key columns from `sample_submission.csv`.
4. Builds generic tabular features from numeric, categorical, and text columns.
   For panel-style covariates, it preserves missingness flags and tries
   entity-local carry-forward/backfill before median fallback.
5. Trains a from-scratch model using only files in `data/`.
6. Writes `submission.csv` in the exact required two-column schema.
7. Writes `report.pdf` describing the data, features, model, validation checks,
   and output files.

The included `scripts/auto_pipeline.py` is a robust fallback implementation. The
Claude agent can improve or debug it during the evaluation run if the held-out
schema requires adaptation.

## How to Run Locally

Place a task dataset in `data/` with a `DATA_DESCRIPTION.md` file, then run:

```bash
python scripts/auto_pipeline.py --data-dir data --output submission.csv --report report.pdf
```

Validate the output against the sample submission:

```bash
python scripts/validate_submission.py submission.csv data/sample_submission.csv
```

## Repository Submission Steps

1. Keep `data/` empty when pushing the final repository.
2. Push this repository to GitHub.
3. Tag the final commit:

```bash
git tag award-b-submission
git push origin award-b-submission
```

4. Put this GitHub URL wherever the evaluation registration asks for the repository.

## Design Notes

The development case study selected a state-local
impute basic model. This repository generalizes the useful part of that result: keep missingness
information and prefer entity-local covariate imputation over a global fill when
the held-out data has panel structure.
