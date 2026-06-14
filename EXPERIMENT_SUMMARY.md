# Development Notes

This repository is not tuned to a specific domain. Earlier notebooks were
used only as a development case study for building an autonomous workflow that
can inspect local data, infer a prediction target, generate a valid submission,
and write a report.

## Lessons Applied To This Pipeline

| Lesson | How it is handled here |
|---|---|
| Reproducibility matters more than cleverness. | The committed fallback script writes both required files from local data. |
| Hidden validation schemas can differ. | File discovery and target inference are based on sample submission and column overlap, not domain-specific names. |
| State/entity-local imputation helped in the development case study. | Numeric covariates preserve missingness flags and use entity-local carry-forward/backfill before median fallback when panel structure is detected. |
| Complex models may fail under runtime limits. | The workflow falls back to grouped means and then a global mean. |
| Text can be useful but optional. | Long text columns get simple length/count features and TF-IDF/SVD only when scikit-learn is available. |
| Reports are part of the deliverable. | `report.pdf` is created even if modeling falls back to a simple baseline. |

## Runtime Philosophy

The Claude Code agent should first run the generic pipeline, then adapt only if
the held-out schema requires it. A valid submission with a transparent report is
preferred over an incomplete attempt at a specialized model.
