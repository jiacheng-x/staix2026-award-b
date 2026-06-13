#!/usr/bin/env python3
"""Generic Award B tabular prediction pipeline.

This script is intentionally domain-agnostic. It discovers the sample
submission, target file, covariate files, trains a simple from-scratch model, and
writes both submission.csv and report.pdf.
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


ID_LIKE = {"row_id", "id", "index"}
ENTITY_HINTS = (
    "jurisdiction", "state", "county", "region", "location", "site", "area",
    "entity", "geo", "store", "customer", "subject", "patient", "unit",
)
TIME_HINTS = ("date", "period", "month", "time", "year", "week", "day")


@dataclass
class DiscoveredFiles:
    sample_submission: Path
    train_target: Path
    train_covariates: Path | None
    validation_covariates: Path | None
    target_column: str
    key_columns: list[str]


def read_csv_header(path: Path) -> list[str]:
    return list(pd.read_csv(path, nrows=0).columns)


def normalize_name(path: Path) -> str:
    return str(path).lower().replace("\\", "/")


def score_path(path: Path, includes: Iterable[str], excludes: Iterable[str] = ()) -> int:
    name = normalize_name(path)
    score = 0
    for token in includes:
        if token in name:
            score += 10
    for token in excludes:
        if token in name:
            score -= 10
    return score


def locate_sample_submission(csv_paths: list[Path]) -> Path:
    candidates = [p for p in csv_paths if "sample" in p.name.lower() and "submission" in p.name.lower()]
    if candidates:
        return sorted(candidates, key=lambda p: (len(p.parts), str(p)))[0]
    candidates = [p for p in csv_paths if "submission" in p.name.lower()]
    if candidates:
        return sorted(candidates, key=lambda p: (len(p.parts), str(p)))[0]
    raise FileNotFoundError("Could not locate sample_submission.csv or equivalent submission template")


def infer_target_column(sample: pd.DataFrame) -> str:
    non_id = [c for c in sample.columns if c.lower() not in ID_LIKE]
    numeric = [
        c for c in non_id
        if pd.api.types.is_numeric_dtype(sample[c]) and c.lower() != "row_id"
    ]
    if numeric:
        return numeric[-1]
    if non_id:
        return non_id[-1]
    raise ValueError("Could not infer target column from sample submission")


def discover_files(data_dir: Path) -> DiscoveredFiles:
    csv_paths = sorted(data_dir.rglob("*.csv"))
    if not csv_paths:
        raise FileNotFoundError(f"No CSV files found under {data_dir}")

    sample_path = locate_sample_submission(csv_paths)
    sample = pd.read_csv(sample_path)
    target_col = infer_target_column(sample)
    key_cols = [c for c in sample.columns if c not in {"row_id", target_col}]

    headers = {p: read_csv_header(p) for p in csv_paths}
    target_candidates = [
        p for p, cols in headers.items()
        if p != sample_path and target_col in cols
    ]
    if not target_candidates:
        raise FileNotFoundError(f"Could not find a training target file containing {target_col!r}")
    train_target = sorted(
        target_candidates,
        key=lambda p: (
            -score_path(p, ["train", "target", "label"], ["sample", "submission", "val", "valid"]),
            str(p),
        ),
    )[0]

    cov_candidates = [p for p in csv_paths if p not in {sample_path, train_target}]
    no_target_covs = [p for p in cov_candidates if target_col not in headers[p]]
    shared_with_sample = [
        p for p in no_target_covs
        if len(set(headers[p]).intersection(key_cols)) >= max(1, min(2, len(key_cols)))
    ]
    if not shared_with_sample:
        shared_with_sample = no_target_covs

    val_cov = None
    train_cov = None
    if shared_with_sample:
        val_sorted = sorted(
            shared_with_sample,
            key=lambda p: (-score_path(p, ["val", "valid", "test", "future"], ["train"]), str(p)),
        )
        val_cov = val_sorted[0]
        train_pool = [p for p in shared_with_sample if p != val_cov]
        if train_pool:
            train_cov = sorted(
                train_pool,
                key=lambda p: (-score_path(p, ["train", "covariate", "feature"], ["val", "valid", "test"]), str(p)),
            )[0]

    return DiscoveredFiles(sample_path, train_target, train_cov, val_cov, target_col, key_cols)


def looks_like_text(series: pd.Series) -> bool:
    values = series.dropna().astype(str).head(200)
    if values.empty:
        return False
    avg_len = values.str.len().mean()
    avg_words = values.str.split().str.len().mean()
    return bool(avg_len >= 40 or avg_words >= 6)


def add_simple_time_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        lower = col.lower()
        if "date" in lower or lower in {"month", "time"}:
            parsed = pd.to_datetime(out[col], errors="coerce", format="mixed")
            if parsed.notna().mean() > 0.5:
                out[f"{col}_year"] = parsed.dt.year
                out[f"{col}_month"] = parsed.dt.month
                out[f"{col}_quarter"] = parsed.dt.quarter
    return out


def is_time_like_column(col: str) -> bool:
    lower = col.lower()
    return any(token in lower for token in TIME_HINTS)


def local_panel_impute(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Carry numeric covariates within detected entities while preserving missingness.

    This mirrors the strongest Award A lesson in a domain-agnostic way: future
    covariates in panel data are often missing by entity, and local
    carry-forward/backfill is less destructive than global median imputation.
    """
    out = df.copy()
    numeric_cols = [
        c for c in out.columns
        if c != "_is_train" and c.lower() not in ID_LIKE and pd.api.types.is_numeric_dtype(out[c])
    ]
    object_cols = [
        c for c in out.columns
        if c != "_is_train" and c.lower() not in ID_LIKE and not pd.api.types.is_numeric_dtype(out[c])
    ]
    entity_cols = [
        c for c in object_cols
        if not is_time_like_column(c) and any(token in c.lower() for token in ENTITY_HINTS)
    ]
    if not entity_cols:
        entity_cols = [c for c in object_cols if not is_time_like_column(c) and not looks_like_text(out[c])][:2]

    time_cols = [
        c for c in out.columns
        if c != "_is_train" and c.lower() not in ID_LIKE and is_time_like_column(c)
    ][:2]

    if not numeric_cols:
        return out, entity_cols, []

    imputed_cols: list[str] = []
    for col in numeric_cols:
        missing_col = f"{col}_was_missing"
        if missing_col not in out.columns:
            out[missing_col] = out[col].isna().astype(float)

    if entity_cols:
        sort_cols = entity_cols + time_cols
        ordered = out.sort_values(sort_cols, kind="mergesort") if sort_cols else out.copy()
        for col in numeric_cols:
            before = ordered[col].isna().sum()
            ordered[col] = ordered.groupby(entity_cols, dropna=False)[col].transform(lambda s: s.ffill().bfill())
            if ordered[col].isna().sum() < before:
                imputed_cols.append(col)
        out = ordered.sort_index()

    return out, entity_cols, imputed_cols


def build_feature_matrix(train_df: pd.DataFrame, pred_df: pd.DataFrame, target_col: str):
    y = train_df[target_col].astype(float).to_numpy()
    train_x = train_df.drop(columns=[target_col], errors="ignore").copy()
    pred_x = pred_df.copy()
    train_x["_is_train"] = 1
    pred_x["_is_train"] = 0
    combined = pd.concat([train_x, pred_x], ignore_index=True, sort=False)
    combined, entity_cols, imputed_cols = local_panel_impute(combined)
    combined = add_simple_time_features(combined)

    features: list[pd.Series] = []
    feature_names: list[str] = []

    # Numeric columns.
    for col in combined.columns:
        if col == "_is_train" or col.lower() in ID_LIKE:
            continue
        if pd.api.types.is_numeric_dtype(combined[col]):
            values = pd.to_numeric(combined[col], errors="coerce")
            median = values.iloc[:len(train_df)].median()
            if pd.isna(median):
                median = 0.0
            features.append(values.fillna(median).astype(float))
            feature_names.append(col)
            features.append(values.isna().astype(float))
            feature_names.append(f"{col}_missing")

    # Categorical and short text columns.
    object_cols = [
        c for c in combined.columns
        if c != "_is_train" and c.lower() not in ID_LIKE and not pd.api.types.is_numeric_dtype(combined[c])
    ]
    text_cols = [c for c in object_cols if looks_like_text(combined[c])]
    cat_cols = [c for c in object_cols if c not in text_cols]

    for col in cat_cols:
        vals = combined[col].fillna("__MISSING__").astype(str)
        codes, _ = pd.factorize(vals, sort=True)
        features.append(pd.Series(codes.astype(float), index=combined.index))
        feature_names.append(f"{col}_code")
        freq = vals.map(vals.iloc[:len(train_df)].value_counts(normalize=True)).fillna(0.0)
        features.append(freq.astype(float))
        feature_names.append(f"{col}_freq")

    # Lightweight text features always available.
    for col in text_cols:
        vals = combined[col].fillna("").astype(str)
        features.append(vals.str.len().astype(float))
        feature_names.append(f"{col}_char_len")
        features.append(vals.str.split().str.len().astype(float))
        feature_names.append(f"{col}_word_len")
        features.append(vals.str.count(r"\d").astype(float))
        feature_names.append(f"{col}_digit_count")

    x_base = pd.concat(features, axis=1) if features else pd.DataFrame(index=combined.index)
    x_base.columns = feature_names
    x_base = x_base.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # TF-IDF/SVD text features if scikit-learn is available.
    try:
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        svd_parts = []
        for col in text_cols[:3]:
            vals = combined[col].fillna("").astype(str)
            n_train_nonempty = vals.iloc[:len(train_df)].str.strip().ne("").sum()
            if n_train_nonempty < 3:
                continue
            tfidf = TfidfVectorizer(max_features=500, ngram_range=(1, 2), min_df=1)
            mat = tfidf.fit_transform(vals)
            n_comp = int(min(20, max(1, mat.shape[1] - 1), max(1, mat.shape[0] - 1)))
            if n_comp >= 1:
                svd = TruncatedSVD(n_components=n_comp, random_state=42)
                arr = svd.fit_transform(mat)
                svd_parts.append(pd.DataFrame(arr, columns=[f"{col}_svd_{i}" for i in range(arr.shape[1])]))
        if svd_parts:
            x_base = pd.concat([x_base.reset_index(drop=True), *svd_parts], axis=1)
    except Exception:
        pass

    x_train = x_base.iloc[:len(train_df)].to_numpy(dtype=float)
    x_pred = x_base.iloc[len(train_df):].to_numpy(dtype=float)
    return x_train, y, x_pred, list(x_base.columns), entity_cols, imputed_cols


def grouped_baseline(train_df: pd.DataFrame, pred_df: pd.DataFrame, target_col: str, key_cols: list[str]) -> np.ndarray:
    global_mean = float(train_df[target_col].mean())
    pred = np.full(len(pred_df), global_mean, dtype=float)
    filled = np.zeros(len(pred_df), dtype=bool)
    usable_keys = [c for c in key_cols if c in train_df.columns and c in pred_df.columns]
    for n in range(min(3, len(usable_keys)), 0, -1):
        keys = usable_keys[-n:]
        means = train_df.groupby(keys)[target_col].mean()
        matched = pred_df[keys].merge(means.rename("_mean"), left_on=keys, right_index=True, how="left")["_mean"]
        mask = matched.notna().to_numpy() & ~filled
        pred[mask] = matched[mask].to_numpy(dtype=float)
        filled |= mask
    return pred


def train_predict(x_train: np.ndarray, y: np.ndarray, x_pred: np.ndarray) -> tuple[np.ndarray, str]:
    try:
        from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor

        models = []
        if len(y) >= 50:
            models.append(ExtraTreesRegressor(n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=-1))
            models.append(RandomForestRegressor(n_estimators=250, min_samples_leaf=3, random_state=43, n_jobs=-1))
        models.append(HistGradientBoostingRegressor(loss="absolute_error", max_iter=250, random_state=44))

        preds = []
        used = []
        for model in models:
            try:
                model.fit(x_train, y)
                preds.append(model.predict(x_pred))
                used.append(model.__class__.__name__)
            except Exception:
                continue
        if preds:
            return np.mean(np.vstack(preds), axis=0), " + ".join(used)
    except Exception:
        pass
    return np.full(len(x_pred), float(np.mean(y)), dtype=float), "global_mean_fallback"


def make_minimal_pdf(path: Path, lines: list[str]) -> None:
    try:
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_pdf import PdfPages

        with PdfPages(path) as pdf:
            fig = plt.figure(figsize=(8.5, 11))
            fig.text(0.08, 0.95, "Automated Data Analysis Report", fontsize=16, weight="bold")
            y = 0.90
            for line in lines:
                wrapped = [line[i:i + 95] for i in range(0, len(line), 95)] or [""]
                for piece in wrapped:
                    fig.text(0.08, y, piece, fontsize=9, va="top")
                    y -= 0.025
                    if y < 0.08:
                        pdf.savefig(fig)
                        plt.close(fig)
                        fig = plt.figure(figsize=(8.5, 11))
                        y = 0.95
            pdf.savefig(fig)
            plt.close(fig)
    except Exception:
        # Valid one-page PDF with simple text fallback.
        text = "\\n".join(lines).replace("(", "[").replace(")", "]")
        content = f"BT /F1 10 Tf 50 760 Td ({text[:1200]}) Tj ET"
        objects = [
            "1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj",
            "2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj",
            "3 0 obj << /Type /Page /Parent 2 0 R /Resources << /Font << /F1 4 0 R >> >> /MediaBox [0 0 612 792] /Contents 5 0 R >> endobj",
            "4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj",
            f"5 0 obj << /Length {len(content)} >> stream\\n{content}\\nendstream endobj",
        ]
        body = "%PDF-1.4\\n" + "\\n".join(objects) + "\\ntrailer << /Root 1 0 R >>\\n%%EOF\\n"
        path.write_bytes(body.encode("latin-1", errors="ignore"))


def run(data_dir: Path, output_path: Path, report_path: Path) -> None:
    description = data_dir / "DATA_DESCRIPTION.md"
    description_text = description.read_text(errors="ignore") if description.exists() else ""
    discovered = discover_files(data_dir)

    sample = pd.read_csv(discovered.sample_submission)
    train_y = pd.read_csv(discovered.train_target)
    train_df = train_y.copy()
    pred_df = sample.drop(columns=[discovered.target_column], errors="ignore").copy()

    if discovered.train_covariates is not None:
        train_x = pd.read_csv(discovered.train_covariates)
        merge_keys = [c for c in train_df.columns if c in train_x.columns and c != discovered.target_column]
        if merge_keys:
            train_df = train_df.merge(train_x, on=merge_keys, how="left", suffixes=("", "_cov"))

    if discovered.validation_covariates is not None:
        val_x = pd.read_csv(discovered.validation_covariates)
        merge_keys = [c for c in pred_df.columns if c in val_x.columns and c != "row_id"]
        if merge_keys:
            pred_df = pred_df.merge(val_x, on=merge_keys, how="left", suffixes=("", "_cov"))

    train_df = train_df.dropna(subset=[discovered.target_column]).copy()
    x_train, y, x_pred, feature_names, entity_cols, imputed_cols = build_feature_matrix(
        train_df, pred_df, discovered.target_column
    )
    model_pred, model_name = train_predict(x_train, y, x_pred)
    base_pred = grouped_baseline(train_df, pred_df, discovered.target_column, discovered.key_columns)

    pred = 0.75 * model_pred + 0.25 * base_pred
    if np.nanmin(y) >= 0:
        pred = np.clip(pred, 0, None)
    pred = np.where(np.isfinite(pred), pred, float(np.nanmean(y)))

    submission = sample[["row_id"]].copy()
    submission[discovered.target_column] = pred.astype(float)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_path, index=False)

    report_lines = [
        f"Data directory: {data_dir}",
        f"Description present: {description.exists()}",
        f"Sample submission: {discovered.sample_submission}",
        f"Training target: {discovered.train_target}",
        f"Training covariates: {discovered.train_covariates}",
        f"Validation covariates: {discovered.validation_covariates}",
        f"Target column: {discovered.target_column}",
        f"Key columns: {discovered.key_columns}",
        f"Training rows: {len(train_df)}",
        f"Prediction rows: {len(pred_df)}",
        f"Feature count: {len(feature_names)}",
        f"Entity columns for local imputation: {entity_cols}",
        f"Numeric columns improved by local carry-forward/backfill: {imputed_cols}",
        f"Model: {model_name}",
        f"Target mean/std/min/max: {np.mean(y):.4f} / {np.std(y):.4f} / {np.min(y):.4f} / {np.max(y):.4f}",
        f"Prediction mean/std/min/max: {np.mean(pred):.4f} / {np.std(pred):.4f} / {np.min(pred):.4f} / {np.max(pred):.4f}",
        "Method: generic tabular features from numeric, categorical, and text columns; numeric covariates keep missingness flags and use entity-local carry-forward/backfill before median fallback; model predictions are blended with grouped target means.",
        "Validation: output row IDs follow sample_submission.csv and predictions are finite.",
    ]
    if description_text:
        report_lines.append("DATA_DESCRIPTION excerpt: " + re.sub(r"\\s+", " ", description_text[:700]))
    make_minimal_pdf(report_path, report_lines)

    if list(submission.columns) != ["row_id", discovered.target_column]:
        raise ValueError("Submission schema is not exactly row_id plus target column")
    if len(submission) != len(sample):
        raise ValueError("Submission row count mismatch")
    if not np.isfinite(submission[discovered.target_column].to_numpy(dtype=float)).all():
        raise ValueError("Submission contains non-finite predictions")
    if not report_path.exists() or report_path.stat().st_size == 0:
        raise ValueError("report.pdf was not created")

    print(f"Wrote {output_path} ({submission.shape[0]} rows)")
    print(f"Wrote {report_path} ({report_path.stat().st_size} bytes)")
    print(f"Model: {model_name}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("submission.csv"))
    parser.add_argument("--report", type=Path, default=Path("report.pdf"))
    args = parser.parse_args(argv)
    run(args.data_dir, args.output, args.report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
