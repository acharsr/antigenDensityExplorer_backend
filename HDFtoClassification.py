#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
HDFtoClassification.py

Build cell-type / marker class+density calls from:
1) A pickle file containing 1D distributions (Intensity, Density)
2) Expert labels for a training subset (CD1-10.xlsx)

Outputs:
- output/cellTypeSpecificClassDensities_final.csv
- output/patrickTrainingData.csv
- output/hdf_classifier.joblib

Notes:
- This script keeps the same core algorithmic settings as the notebook-derived
  version (weighted summary features, logistic regression config, class/density
  post-processing rules).
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler


TRAIN_BATCH_CANDIDATES = ("CD1-10", "CD1-CD10")
LABEL_COL = "PatrickClass"
K_FOLDS = 5

# Keep original post-processing thresholds/rules unchanged.
LEFT_TAIL_RATIO_2SD_TO_CLASS2_THRESHOLD = 1.0
Q95_LOW_THRESHOLD = 0.52
Q95_INT_THRESHOLD = 1.42
LOGREG_MAX_ITER = 1000
LOGREG_SOLVER = "lbfgs"


def weighted_stats(values: np.ndarray, weights: np.ndarray) -> Dict[str, float]:
    """Compute weighted summary statistics for one distribution."""
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)

    w_sum = float(weights.sum())
    if w_sum <= 0:
        w_sum = 1e-12

    mean = float(np.dot(weights, values) / w_sum)
    centered = values - mean
    var = float(np.dot(weights, centered ** 2) / w_sum)
    std = math.sqrt(var)
    if std == 0:
        std = 1e-12

    skew = float(np.dot(weights, centered ** 3) / w_sum / (std ** 3))
    kurtosis = float(np.dot(weights, centered ** 4) / w_sum / (std ** 4) - 3)

    order = np.argsort(values)
    vals_sorted = values[order]
    w_sorted = weights[order]
    cw = np.cumsum(w_sorted)

    def q(p: float) -> float:
        return float(np.interp(p * w_sum, cw, vals_sorted))

    median = q(0.5)
    q25, q75 = q(0.25), q(0.75)
    q05, q95 = q(0.05), q(0.95)

    iqr = q75 - q25
    mode_val = float(values[np.argmax(weights)])
    entropy = float(-np.sum((weights / w_sum) * np.log((weights + 1e-20) / w_sum)))
    lt1 = float((weights[values < mean - std].sum() + 1e-12) / (weights[values > mean + std].sum() + 1e-12))
    lt2 = float((weights[values < mean - 2 * std].sum() + 1e-12) / (weights[values > mean + 2 * std].sum() + 1e-12))
    perc_left_mean = float(weights[values < mean].sum() / w_sum)
    mad = float(np.dot(weights, np.abs(centered)) / w_sum)
    gini = float(1 - np.sum((weights / w_sum) ** 2))
    data_range = float(values.max() - values.min())

    return {
        "weight_sum": w_sum,
        "mean": mean,
        "std": std,
        "cv": (std / mean) if mean != 0 else np.nan,
        "skew": skew,
        "kurtosis": kurtosis,
        "median": median,
        "q25": q25,
        "q75": q75,
        "q05": q05,
        "q95": q95,
        "iqr": iqr,
        "mode": mode_val,
        "entropy": entropy,
        "left_tail_ratio_1sd": lt1,
        "left_tail_ratio_2sd": lt2,
        "percent_below_mean": perc_left_mean,
        "mad": mad,
        "gini": gini,
        "range": data_range,
    }


def require_columns(df: pd.DataFrame, required: List[str], name: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def load_benchmark_labels(path: Path) -> pd.DataFrame:
    """
    Parse benchmark sheet:
    - index: Marker
    - columns: CellType
    - value: 'Class,Density'
    Returns long table indexed by (CellType, Marker) with PatrickClass/PatrickDensity.
    """
    bench = pd.read_excel(path, index_col=0)
    bench.index.name = "Marker"
    bench.columns.name = "CellType"

    long_df = bench.stack().to_frame("Class,Density")
    long_df["PatrickClass"] = [str(x).split(",")[0] for x in long_df["Class,Density"]]
    long_df["PatrickDensity"] = [str(x).split(",")[1] for x in long_df["Class,Density"]]
    long_df = long_df.iloc[:, 1:].swaplevel(0, 1)
    long_df.index.names = ["CellType", "Marker"]
    return long_df


def pick_training_batch(pdf_long: pd.DataFrame) -> str:
    batches = [str(x) for x in pd.unique(pdf_long["Batch"].astype(str))]
    for b in TRAIN_BATCH_CANDIDATES:
        if b in batches:
            return b
    # Fallback for custom naming conventions.
    for b in batches:
        if re.match(r"^CD1[-_]?CD?10$", b, flags=re.IGNORECASE):
            return b
    raise ValueError(
        "Could not locate a training batch. "
        f"Expected one of {TRAIN_BATCH_CANDIDATES}, found: {sorted(batches)}"
    )


def _normalized_key(text: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(text or "").strip().lower())


_CELLTYPE_KEY_TO_CANONICAL = {
    "b": "B",
    "bcell": "B",
    "bcells": "B",
    "basophil": "Basophils",
    "basophils": "Basophils",
    "cd4": "CD4",
    "cd8": "CD8",
    "classical": "Classical",
    "classicalmonocyte": "Classical",
    "classicalmonocytes": "Classical",
    "eosinophil": "Eosinophils",
    "eosinophils": "Eosinophils",
    "neutrophil": "Neutrophils",
    "neutrophils": "Neutrophils",
    "nk": "NK",
    "nkcell": "NK",
    "nkt": "NKT",
    "nktcell": "NKT",
    "nonclassical": "NonClassical",
    "nonclassicalmonocyte": "NonClassical",
    "nonclassicalmonocytes": "NonClassical",
    "pdc": "pDC",
    "transitional": "Transitional",
    "transitionalmonocyte": "Transitional",
    "transitionalmonocytes": "Transitional",
}


def _canonicalize_celltype(celltype: object) -> str:
    raw = str(celltype or "").strip()
    if not raw:
        return raw
    key = _normalized_key(raw)
    return _CELLTYPE_KEY_TO_CANONICAL.get(key, raw)


def _canonicalize_marker(marker: object) -> str:
    raw = str(marker or "").strip()
    if not raw:
        return raw
    if raw.upper() == "FMO":
        return "FMO"

    m = re.search(r"(CD\d+[A-Za-z]*)", raw, flags=re.IGNORECASE)
    if m:
        token = m.group(1)
        return "CD" + token[2:]

    head = re.split(r"[\s_]+", raw, maxsplit=1)[0]
    return head.strip() if head else raw


def build_training_table(pdf_long: pd.DataFrame, benchmark_labels: pd.DataFrame, training_batch: str) -> pd.DataFrame:
    training = pdf_long.loc[(pdf_long["Batch"] == training_batch) & (pdf_long["Marker"] != "FMO")].copy()
    require_columns(training, ["CellType", "Marker", "Intensity", "Density"], "Training subset")

    benchmark_reset = benchmark_labels.reset_index().copy()
    training = training.merge(benchmark_reset, on=["CellType", "Marker"], how="left")
    direct_labeled = int(training["PatrickClass"].notna().sum())

    # Fallback merge on canonicalized names if exact-name matching missed rows.
    if int(training["PatrickClass"].isna().sum()) > 0:
        benchmark_norm = benchmark_reset.copy()
        benchmark_norm["_celltype_canon"] = benchmark_norm["CellType"].map(_canonicalize_celltype)
        benchmark_norm["_marker_canon"] = benchmark_norm["Marker"].map(_canonicalize_marker)
        benchmark_norm = benchmark_norm.drop_duplicates(["_celltype_canon", "_marker_canon"], keep="first")

        training["_celltype_canon"] = training["CellType"].map(_canonicalize_celltype)
        training["_marker_canon"] = training["Marker"].map(_canonicalize_marker)
        training = training.merge(
            benchmark_norm[["_celltype_canon", "_marker_canon", "PatrickClass", "PatrickDensity"]],
            on=["_celltype_canon", "_marker_canon"],
            how="left",
            suffixes=("", "_norm"),
        )
        training["PatrickClass"] = training["PatrickClass"].combine_first(training["PatrickClass_norm"])
        training["PatrickDensity"] = training["PatrickDensity"].combine_first(training["PatrickDensity_norm"])
        training = training.drop(columns=["PatrickClass_norm", "PatrickDensity_norm"])

        recovered = int(training["PatrickClass"].notna().sum()) - int(direct_labeled)
        if recovered > 0:
            print(
                "Info: recovered "
                f"{recovered} training rows by canonicalizing CellType/Marker names before label merge."
            )

    pre_drop = training.copy()
    missing = training.loc[training["PatrickClass"].isna(), ["CellType", "Marker"]].drop_duplicates()
    if not missing.empty:
        preview = missing.head(12).to_dict(orient="records")
        print(
            "Warning: dropping unlabeled training pairs not present in benchmark. "
            f"Examples: {preview}"
        )
        training = training.loc[~training["PatrickClass"].isna()].copy()

    if training.empty:
        examples = (
            pre_drop.loc[:, ["CellType", "Marker"]]
            .drop_duplicates()
            .head(12)
            .to_dict(orient="records")
        )
        raise ValueError(
            "Training table is empty after dropping unlabeled pairs. "
            "No overlap was found between training (CellType, Marker) pairs and benchmark labels. "
            f"Example training pairs: {examples}"
        )

    # Preserve original model labeling behavior: NA -> -1, otherwise keep as string number.
    training["PatrickClassModel"] = training["PatrickClass"].astype(str).replace({"NA": "-1"})
    return training


def build_training_features(training: pd.DataFrame) -> pd.DataFrame:
    records: List[Dict[str, object]] = []
    for (cell_type, marker), sub in training.groupby(["CellType", "Marker"], sort=True):
        rec = weighted_stats(
            sub["Intensity"].to_numpy(dtype=float),
            sub["Density"].to_numpy(dtype=float),
        )
        rec["CellType"] = str(cell_type)
        rec["Marker"] = str(marker)
        rec["CellType_Marker"] = f"{cell_type}_{marker}"
        rec[LABEL_COL] = str(sub["PatrickClassModel"].iloc[0])
        records.append(rec)

    out = pd.DataFrame(records)
    out = out.set_index("CellType_Marker")
    return out


def build_all_features(pdf_long: pd.DataFrame) -> pd.DataFrame:
    non_fmo = pdf_long.loc[pdf_long["Marker"] != "FMO"].copy()
    require_columns(non_fmo, ["Batch", "CellType", "Marker", "Intensity", "Density"], "Full distribution table")

    records: List[Dict[str, object]] = []
    grouped = non_fmo.groupby(["Batch", "CellType", "Marker"], sort=True)
    for (batch, cell_type, marker), sub in grouped:
        rec = weighted_stats(
            sub["Intensity"].to_numpy(dtype=float),
            sub["Density"].to_numpy(dtype=float),
        )
        rec["Batch"] = str(batch)
        rec["CellType"] = str(cell_type)
        rec["Marker"] = str(marker)
        rec["CellType_Marker"] = f"{cell_type}_{marker}"
        records.append(rec)

    out = pd.DataFrame(records)
    out = out.set_index(["Batch", "CellType_Marker"])
    return out


def train_model(
    training_features: pd.DataFrame,
    *,
    k_folds: int,
    logreg_max_iter: int,
    logreg_solver: str,
    exclude_nonclassical_cd9: bool,
) -> Dict[str, object]:
    df = training_features.reset_index().copy()

    # Preserve original exclusion by default.
    if exclude_nonclassical_cd9:
        df = df.loc[df["CellType_Marker"] != "NonClassical_CD9"].copy()
    if df.empty:
        raise ValueError("Training feature table is empty after filtering.")

    y_raw = df[LABEL_COL].astype(str)
    drop_cols = [LABEL_COL, "CellType_Marker", "CellType", "Marker"]
    X = df.drop(columns=[c for c in drop_cols if c in df.columns]).fillna(0.0)

    le = LabelEncoder()
    y = le.fit_transform(y_raw)

    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=int(logreg_max_iter), solver=str(logreg_solver))),
        ]
    )

    skf = StratifiedKFold(n_splits=int(k_folds), shuffle=True, random_state=42)
    fold_scores = cross_val_score(pipe, X, y, cv=skf, scoring="accuracy")
    y_pred_cv = cross_val_predict(pipe, X, y, cv=skf)
    overall_acc = accuracy_score(y, y_pred_cv)
    cm = confusion_matrix(y, y_pred_cv, labels=np.arange(len(le.classes_)))
    report = classification_report(
        y,
        y_pred_cv,
        target_names=le.classes_,
        output_dict=True,
        zero_division=0,
    )

    # Fit on all training data for final inference.
    pipe.fit(X, y)

    return {
        "pipeline": pipe,
        "label_encoder": le,
        "feature_columns": list(X.columns),
        "fold_scores": fold_scores,
        "overall_acc": overall_acc,
        "confusion_matrix": cm,
        "classification_report": report,
    }


def load_model_artifact(path: Path) -> Dict[str, object]:
    """
    Load a previously saved classifier artifact and return a model dict
    compatible with predict_classes().
    """
    obj = joblib.load(path)
    if not isinstance(obj, dict):
        raise ValueError(
            f"Model artifact must be a dict with keys "
            f"'pipeline', 'label_encoder', and 'feature_columns': {path}"
        )

    required = ["pipeline", "label_encoder", "feature_columns"]
    missing = [k for k in required if k not in obj]
    if missing:
        raise ValueError(f"Model artifact missing required keys {missing}: {path}")

    pipe = obj["pipeline"]
    le = obj["label_encoder"]
    feature_cols = obj["feature_columns"]

    if not isinstance(pipe, Pipeline):
        raise ValueError(f"Artifact 'pipeline' is not an sklearn Pipeline: {path}")
    if not isinstance(le, LabelEncoder):
        raise ValueError(f"Artifact 'label_encoder' is not a LabelEncoder: {path}")
    if not isinstance(feature_cols, (list, tuple)) or not feature_cols:
        raise ValueError(f"Artifact 'feature_columns' must be a non-empty list: {path}")

    return {
        "pipeline": pipe,
        "label_encoder": le,
        "feature_columns": [str(x) for x in feature_cols],
        "metrics": obj.get("metrics", {}),
        "settings": obj.get("settings", {}),
    }


def predict_classes(all_features: pd.DataFrame, model: Dict[str, object]) -> pd.DataFrame:
    pipe: Pipeline = model["pipeline"]  # type: ignore[assignment]
    le: LabelEncoder = model["label_encoder"]  # type: ignore[assignment]
    feature_cols: List[str] = model["feature_columns"]  # type: ignore[assignment]

    # Preserve original notebook behavior:
    # - Predict with pipeline on per-batch feature matrices.
    # - Then standardize each batch matrix independently and use those scaled
    #   feature values for downstream Class2/Density threshold rules.
    batches = list(all_features.index.unique("Batch"))
    scaled_parts: List[pd.DataFrame] = []

    for batch in batches:
        batch_df = all_features.xs(batch, level="Batch")
        X_new_batch = batch_df[feature_cols].fillna(0.0).copy()

        proba = pipe.predict_proba(X_new_batch)
        pred_int = proba.argmax(axis=1)
        pred_label = le.inverse_transform(pred_int)

        X_scaled = pd.DataFrame(
            StandardScaler().fit_transform(X_new_batch.values),
            index=X_new_batch.index,
            columns=feature_cols,
        )
        X_scaled["Class"] = pred_label.astype(str)
        X_scaled["CellType_Marker"] = X_new_batch.index.astype(str)
        X_scaled["Batch"] = str(batch)
        scaled_parts.append(X_scaled.reset_index(drop=True))

    return pd.concat(scaled_parts, ignore_index=True)


def apply_post_rules(
    pred_df: pd.DataFrame,
    *,
    left_tail_ratio_2sd_to_class2_threshold: float,
    q95_low_threshold: float,
    q95_int_threshold: float,
) -> pd.DataFrame:
    out = pred_df.copy()

    # Original rule: Class2 forced to '2' when left_tail_ratio_2sd > 1.
    out["Class2"] = [
        "2" if x > float(left_tail_ratio_2sd_to_class2_threshold) else y
        for x, y in zip(out["left_tail_ratio_2sd"].values, out["Class"].astype(str).values)
    ]

    density_list: List[str] = []
    for q95, ag_class in zip(out["q95"].values, out["Class2"].astype(str).values):
        if ag_class == "-1":
            density = "-1"
        else:
            if q95 < float(q95_low_threshold):
                density = "Low"
            elif q95 < float(q95_int_threshold):
                density = "Int"
            else:
                density = "High"
        density_list.append(density)
    out["Density"] = density_list

    out["Class"] = out["Class2"].astype(str)
    out = out.drop(columns=["Class2"])

    # Match original semantics where '-1' is rendered as 'NA' in final export.
    out["Class"] = out["Class"].replace({"-1": "NA"})
    out["Density"] = out["Density"].replace({"-1": "NA"})

    return out


def build_export_table(post_df: pd.DataFrame) -> pd.DataFrame:
    export_df = post_df.loc[:, ["Batch", "CellType_Marker", "Class", "Density"]].copy()
    split_pairs = [str(x).split("_", 1) for x in export_df["CellType_Marker"]]
    export_df["CellType"] = [p[0] if len(p) >= 1 else "" for p in split_pairs]
    export_df["Marker"] = [p[1] if len(p) >= 2 else "" for p in split_pairs]
    export_df = export_df.loc[:, ["CellType", "Batch", "Marker", "Class", "Density"]]
    # Keep deterministic ordering.
    export_df = export_df.sort_values(["CellType", "Batch", "Marker"], kind="mergesort").reset_index(drop=True)
    return export_df


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run class+density inference from combined 1D distributions.")
    ap.add_argument("--pdf-pkl", default="data/pdfDf_fmo.pkl", help="Path to pdfDf_fmo.pkl")
    ap.add_argument(
        "--benchmark-xlsx",
        default="data/CD1-10.xlsx",
        help="Path to CD1-10.xlsx (used when training a new model).",
    )
    ap.add_argument(
        "--load-model-artifact",
        default="",
        help="Optional path to an existing classifier .joblib. When provided, training is skipped.",
    )
    ap.add_argument("--out-csv", default="output/cellTypeSpecificClassDensities_final.csv", help="Output CSV path")
    ap.add_argument("--training-csv", default="output/patrickTrainingData.csv", help="Optional dump of training table")
    ap.add_argument(
        "--model-artifact",
        default="output/hdf_classifier.joblib",
        help="Path to save fitted model artifact (or a copy of the loaded artifact in inference-only mode).",
    )
    ap.add_argument("--k-folds", type=int, default=K_FOLDS, help="Cross-validation folds for training metrics.")
    ap.add_argument(
        "--left-tail-ratio-2sd-threshold",
        type=float,
        default=LEFT_TAIL_RATIO_2SD_TO_CLASS2_THRESHOLD,
        help="Class-2 override threshold on left_tail_ratio_2sd.",
    )
    ap.add_argument(
        "--q95-low-threshold",
        type=float,
        default=Q95_LOW_THRESHOLD,
        help="Density='Low' threshold on q95 (scaled feature space).",
    )
    ap.add_argument(
        "--q95-int-threshold",
        type=float,
        default=Q95_INT_THRESHOLD,
        help="Density='Int' upper threshold on q95 (values above become 'High').",
    )
    ap.add_argument("--logreg-max-iter", type=int, default=LOGREG_MAX_ITER, help="LogisticRegression max_iter.")
    ap.add_argument("--logreg-solver", default=LOGREG_SOLVER, help="LogisticRegression solver (e.g., lbfgs, saga).")
    ap.add_argument(
        "--include-nonclassical-cd9",
        action="store_true",
        help="Include NonClassical_CD9 in training (default behavior excludes it).",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    k_folds = max(2, int(args.k_folds))
    logreg_max_iter = max(1, int(args.logreg_max_iter))
    q95_low_threshold = float(args.q95_low_threshold)
    q95_int_threshold = float(args.q95_int_threshold)
    if q95_int_threshold < q95_low_threshold:
        raise ValueError(
            f"--q95-int-threshold ({q95_int_threshold}) must be >= "
            f"--q95-low-threshold ({q95_low_threshold})."
        )

    pdf_path = Path(args.pdf_pkl)
    benchmark_path = Path(args.benchmark_xlsx)
    load_model_artifact_path = Path(str(args.load_model_artifact).strip()) if str(args.load_model_artifact).strip() else None
    out_csv_path = Path(args.out_csv)
    training_csv_path = Path(args.training_csv)
    model_artifact_path = Path(args.model_artifact)

    if not pdf_path.exists():
        raise FileNotFoundError(f"Distribution pickle not found: {pdf_path}")
    if load_model_artifact_path is None and not benchmark_path.exists():
        raise FileNotFoundError(f"Benchmark XLSX not found: {benchmark_path}")
    if load_model_artifact_path is not None and not load_model_artifact_path.exists():
        raise FileNotFoundError(f"Model artifact not found: {load_model_artifact_path}")

    out_csv_path.parent.mkdir(parents=True, exist_ok=True)
    training_csv_path.parent.mkdir(parents=True, exist_ok=True)
    model_artifact_path.parent.mkdir(parents=True, exist_ok=True)

    pdf_df = pd.read_pickle(pdf_path)
    pdf_long = pdf_df.reset_index()
    require_columns(pdf_long, ["Batch", "CellType", "Marker", "Intensity", "Density"], "pdfDf_fmo.pkl table")

    trained_new_model = False
    if load_model_artifact_path is not None:
        print(f"Using pre-trained model artifact: {load_model_artifact_path}")
        model = load_model_artifact(load_model_artifact_path)
        print("Classes loaded:", list(model["label_encoder"].classes_))

        # Keep output contract stable by writing the model artifact path for this run.
        # In inference-only mode this is a copy of the loaded model plus run settings.
        joblib.dump(
            {
                "pipeline": model["pipeline"],
                "label_encoder": model["label_encoder"],
                "feature_columns": model["feature_columns"],
                "metrics": model.get("metrics", {}),
                "settings": {
                    **(model.get("settings", {}) if isinstance(model.get("settings", {}), dict) else {}),
                    "left_tail_ratio_2sd_threshold": float(args.left_tail_ratio_2sd_threshold),
                    "q95_low_threshold": q95_low_threshold,
                    "q95_int_threshold": q95_int_threshold,
                    "inference_only": True,
                    "loaded_model_artifact": str(load_model_artifact_path),
                },
            },
            model_artifact_path,
        )
    else:
        benchmark_labels = load_benchmark_labels(benchmark_path)
        training_batch = pick_training_batch(pdf_long)
        print(f"Using training batch: {training_batch}")
        training_table = build_training_table(pdf_long, benchmark_labels, training_batch)
        training_table.to_csv(training_csv_path, index=False)

        training_features = build_training_features(training_table)
        model = train_model(
            training_features,
            k_folds=k_folds,
            logreg_max_iter=logreg_max_iter,
            logreg_solver=str(args.logreg_solver),
            exclude_nonclassical_cd9=not bool(args.include_nonclassical_cd9),
        )
        trained_new_model = True

        print(
            f"{k_folds}-fold cross-validated accuracy: {model['overall_acc']:.2%} "
            f"(mean +/- std = {model['fold_scores'].mean():.2%} +/- {model['fold_scores'].std():.2%})"
        )
        print("Classes learned:", list(model["label_encoder"].classes_))

        joblib.dump(
            {
                "pipeline": model["pipeline"],
                "label_encoder": model["label_encoder"],
                "feature_columns": model["feature_columns"],
                "metrics": {
                    "overall_acc": float(model["overall_acc"]),
                    "fold_scores": np.asarray(model["fold_scores"], dtype=float),
                    "confusion_matrix": np.asarray(model["confusion_matrix"], dtype=int),
                    "classification_report": model["classification_report"],
                },
                "settings": {
                    "k_folds": k_folds,
                    "left_tail_ratio_2sd_threshold": float(args.left_tail_ratio_2sd_threshold),
                    "q95_low_threshold": q95_low_threshold,
                    "q95_int_threshold": q95_int_threshold,
                    "logreg_max_iter": logreg_max_iter,
                    "logreg_solver": str(args.logreg_solver),
                    "include_nonclassical_cd9": bool(args.include_nonclassical_cd9),
                    "inference_only": False,
                },
            },
            model_artifact_path,
        )

    all_features = build_all_features(pdf_long)
    predicted = predict_classes(all_features, model)
    post = apply_post_rules(
        predicted,
        left_tail_ratio_2sd_to_class2_threshold=float(args.left_tail_ratio_2sd_threshold),
        q95_low_threshold=q95_low_threshold,
        q95_int_threshold=q95_int_threshold,
    )
    export_df = build_export_table(post)
    export_df.to_csv(out_csv_path, index=False)

    print(f"Wrote final CSV: {out_csv_path}")
    if trained_new_model:
        print(f"Wrote training dump: {training_csv_path}")
    else:
        print("Skipped training dump: inference-only mode using pre-trained model.")
    print(f"Wrote model artifact: {model_artifact_path}")
    print(f"Rows in final CSV: {len(export_df)}")


if __name__ == "__main__":
    main()
