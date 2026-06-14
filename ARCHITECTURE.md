# Architecture

## Purpose

The evaluation checks whether an AI pipeline can ingest an undisclosed dataset,
perform a valid autonomous analysis, and produce both predictions and a report.
This repository provides persistent Claude Code guidance plus reusable helper
scripts for that setting.

## Agent Components

| Component | What it does |
|---|---|
| Brain / LLM | `claude-sonnet-4.6` in Claude Code, medium effort, as a single orchestrator. |
| Memory | Persistent repo files: `CLAUDE.md`, `.claude/` agent/skill guidance, scripts, and generated run artifacts. No hidden cross-run memory is required. |
| Planning | Reads `DATA_DESCRIPTION.md`, identifies files/schema, chooses a modeling path, runs or edits helper scripts, validates outputs, and writes the report. |
| Action | Uses Claude Code file tools and shell commands; primarily runs `scripts/auto_pipeline.py`, then debugs/adapts if needed. |
| Execution | CPU-only standard Claude Code environment, no local GPU, no human intervention after the initial prompt. |
| Observation | Inspects logs, dataframe summaries, output schema, prediction finiteness, and generated `report.pdf` / `submission.csv`. |

## Runtime Contract

At the end of a successful run, the repository root must contain:

```text
submission.csv
report.pdf
```

`submission.csv` must have exactly two columns:

```text
row_id,<target_column_name>
```

where `<target_column_name>` is inferred from the task's sample submission.

## Generalization Strategy

The helper script avoids assumptions about categories or domain-specific
features. It uses generic discovery:

- find `sample_submission.csv`
- infer target column from sample submission
- locate training target data containing the target column
- locate train/validation covariates by path/name and shared key columns
- merge by common keys
- preserve numeric missingness flags and use entity-local carry-forward/backfill
  for panel covariates before median fallback
- encode numeric, categorical, and text columns
- train from-scratch tabular models when available
- fall back to grouped/overall means if model libraries are unavailable

This gives the Claude agent a working baseline even if it does not write custom
model code during the two-hour run.

## Data Policy

The pipeline uses only files placed in `data/` by organizers. Network access is
not used to download external datasets. No external pretrained weights are
required.
