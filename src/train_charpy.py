"""Baseline model for the bundled Charpy impact-energy dataset.

Treats Charpy absorbed energy (J) as its own regression target,
separate from the fracture-toughness workflow.  Reuses the existing
composition parsing and physics descriptors.  Evaluates with
deterministic, group-aware splits and compares the chosen regressor
against constant and linear baselines.

Usage:
    python -m src.train_charpy
    python -m src.train_charpy --config configs/charpy_impact_energy.yaml
    python -m src.train_charpy --csv assets/hea_impact_energy.csv --out runs/charpy_metrics.json
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import RobustScaler

from src.prepare_data import prepare_dataframe
from src.utils import ensure_dir, save_json, set_seed, timestamp

TARGET = "impact_energy_j"

METADATA_COLS = ["composition_at_percent", "reference", "test_type", "standard_followed"]


def _build_group_key(df: pd.DataFrame) -> np.ndarray:
    """Group rows by processing history + phase + material condition."""
    cols = ["processing_history", "phase", "material_condition"]
    present = [c for c in cols if c in df.columns]
    if not present:
        return np.arange(len(df)).astype(str)
    key = df[present].astype(str).fillna("UNK").agg("|".join, axis=1)
    return key.to_numpy()


def _categorical_encode(series: pd.Series) -> Tuple[np.ndarray, Dict[str, int]]:
    """Integer-encode a categorical column; UNK=0."""
    values = series.fillna("UNK").astype(str).unique().tolist()
    mapping = {"UNK": 0}
    for v in values:
        if v not in mapping:
            mapping[v] = len(mapping)
    encoded = series.fillna("UNK").astype(str).map(lambda x: mapping.get(x, 0)).to_numpy()
    return encoded.astype(np.int64), mapping


def _load_and_prepare(
    csv_path: str, target: str
) -> Tuple[pd.DataFrame, np.ndarray, List[str], List[str], np.ndarray]:
    """Load the Charpy CSV, featurize, and return ready-to-use arrays."""
    raw = pd.read_csv(csv_path, skip_blank_lines=True)
    df, elem_cols, phys_cols = prepare_dataframe(raw, target, [], physics=True)

    num_features = sorted([
        c
        for c in df.columns
        if c not in METADATA_COLS + [target]
        and (
            c.startswith("elem_")
            or c.startswith("phys_")
            or any(x in c for x in ["_um", "_g_cm3", "_gpa", "_mpa", "_percent", "_k"])
        )
    ])
    cat_features = sorted([
        c
        for c in df.columns
        if c not in num_features + METADATA_COLS + [target]
        and c in raw.columns
    ])

    y = df[target].to_numpy(dtype=np.float64)
    groups = _build_group_key(df)
    return df, y, num_features, cat_features, groups


def _fit_preprocess(
    df: pd.DataFrame,
    num_features: List[str],
    cat_features: List[str],
) -> Tuple[RobustScaler, np.ndarray, List[Dict[str, int]], np.ndarray]:
    """Fit scaler and encoders, return artifacts and imputation medians."""
    if num_features:
        medians = df[num_features].median(axis=0, numeric_only=True).to_numpy()
        medians = np.nan_to_num(medians, nan=0.0)
        filled = df[num_features].fillna(pd.Series(medians, index=num_features))
    else:
        medians = np.zeros((1,), dtype=np.float32)
        filled = pd.DataFrame()

    scaler = RobustScaler()
    if num_features:
        scaler.fit(filled)
    else:
        scaler.fit(np.zeros((len(df), 1)))

    encoders = []
    for col in cat_features:
        _, mapping = _categorical_encode(df[col])
        encoders.append(mapping)

    return scaler, medians, encoders, np.zeros((1,), dtype=np.float32)


def _transform_to_matrix(
    df: pd.DataFrame,
    num_features: List[str],
    cat_features: List[str],
    scaler: RobustScaler,
    medians: np.ndarray,
    encoders: List[Dict[str, int]],
) -> np.ndarray:
    """Transform dataframe into the feature matrix [num | mask | cat]."""
    if num_features:
        num_df = df[num_features]
        mask = (~num_df.isna()).to_numpy(dtype=np.float32)
        filled = num_df.fillna(pd.Series(medians, index=num_features))
        x_num = scaler.transform(filled).astype(np.float32)
    else:
        x_num = np.zeros((len(df), 0), dtype=np.float32)
        mask = np.zeros((len(df), 0), dtype=np.float32)

    cat_arrays = []
    for col, mapping in zip(cat_features, encoders):
        encoded = df[col].fillna("UNK").astype(str).map(lambda x, m=mapping: m.get(x, 0))
        cat_arrays.append(encoded.to_numpy().astype(np.int64))

    if cat_arrays:
        x_cat = np.stack(cat_arrays, axis=1).astype(np.float32)
    else:
        x_cat = np.zeros((len(df), 0), dtype=np.float32)

    X = np.concatenate([x_num, mask, x_cat], axis=1)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X


def _log1p_transform(y: np.ndarray) -> np.ndarray:
    return np.log1p(np.clip(y, 0, None))


def _standardize_fit(y: np.ndarray) -> Tuple[float, float]:
    mean = float(np.mean(y))
    std = float(np.std(y) + 1e-8)
    return mean, std


def _standardize(y: np.ndarray, mean: float, std: float) -> np.ndarray:
    return (y - mean) / std


def _constant_baseline(y: np.ndarray) -> Dict[str, float]:
    """Predict the training mean for every row."""
    return {"mean": float(np.mean(y))}


def _linear_baseline(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> Dict[str, float]:
    """Ridge regression evaluated via GroupKFold."""
    alphas = [0.1, 1.0, 10.0, 100.0]
    best_mae = float("inf")
    best_alpha = 1.0
    n_groups = len(np.unique(groups))
    n_splits = min(5, n_groups)
    for a in alphas:
        maes = []
        for train_idx, test_idx in GroupKFold(n_splits=n_splits).split(X, y, groups):
            model = Ridge(alpha=a)
            model.fit(X[train_idx], y[train_idx])
            preds = model.predict(X[test_idx])
            maes.append(mean_absolute_error(y[test_idx], preds))
        mae = float(np.mean(maes))
        if mae < best_mae:
            best_mae = mae
            best_alpha = a
    return {"alpha": best_alpha}


def _group_kfold_evaluate(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    model_factory,
    n_folds: int = 5,
) -> Dict[str, object]:
    """Group-aware CV evaluation returning per-fold and pooled metrics."""
    unique_groups = np.unique(groups)
    n_splits = min(n_folds, len(unique_groups))
    if n_splits < 2:
        raise ValueError(f"Need at least 2 unique groups for CV, got {len(unique_groups)}")

    fold_metrics: List[Dict[str, float]] = []
    all_true: List[np.ndarray] = []
    all_pred: List[np.ndarray] = []

    gkf = GroupKFold(n_splits=n_splits)
    for fold_idx, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups)):
        model = model_factory()
        model.fit(X[train_idx], y[train_idx])
        preds = model.predict(X[test_idx])

        fold_metrics.append({
            "fold": fold_idx,
            "n_train": int(len(train_idx)),
            "n_test": int(len(test_idx)),
            "n_groups_train": int(len(np.unique(groups[train_idx]))),
            "n_groups_test": int(len(np.unique(groups[test_idx]))),
            "mae": float(mean_absolute_error(y[test_idx], preds)),
            "rmse": float(np.sqrt(mean_squared_error(y[test_idx], preds))),
            "r2": float(r2_score(y[test_idx], preds)) if len(test_idx) > 1 else float("nan"),
        })
        all_true.append(y[test_idx])
        all_pred.append(preds)

    y_cat = np.concatenate(all_true)
    p_cat = np.concatenate(all_pred)

    return {
        "per_fold": fold_metrics,
        "pooled": {
            "n_rows": int(len(y_cat)),
            "mae": float(mean_absolute_error(y_cat, p_cat)),
            "rmse": float(np.sqrt(mean_squared_error(y_cat, p_cat))),
            "r2": float(r2_score(y_cat, p_cat)) if len(y_cat) > 1 else float("nan"),
            "median_absolute_error": float(np.median(np.abs(y_cat - p_cat))),
        },
    }


def train_charpy(csv_path: str, config_path: str | None = None, out_path: str | None = None) -> str:
    """Full training pipeline: load, featurize, evaluate, write metrics."""
    set_seed(42)

    df, y, num_features, cat_features, groups = _load_and_prepare(csv_path, TARGET)

    if len(df) < 10:
        raise ValueError(f"Dataset too small: {len(df)} rows")

    scaler, medians, encoders, _ = _fit_preprocess(df, num_features, cat_features)
    X = _transform_to_matrix(df, num_features, cat_features, scaler, medians, encoders)

    y_log = _log1p_transform(y)
    y_mean, y_std = _standardize_fit(y_log)
    y_t = _standardize(y_log, y_mean, y_std)

    n_groups = len(np.unique(groups))
    n_rows = len(df)
    y_min, y_max, y_median = float(np.min(y)), float(np.max(y)), float(np.median(y))

    # --- constant baseline ---
    const_pred = np.full_like(y, fill_value=float(np.mean(y)))
    const_mae = float(mean_absolute_error(y, const_pred))
    const_rmse = float(np.sqrt(mean_squared_error(y, const_pred)))

    # --- linear baseline ---
    linear_result = _linear_baseline(X, y, groups)

    # --- model selection among gbdt, extra_trees, ridge ---
    candidates = {
        "gbdt": lambda: HistGradientBoostingRegressor(
            learning_rate=0.05, max_depth=3, max_leaf_nodes=63,
            min_samples_leaf=10, max_iter=300, early_stopping=False,
            random_state=42,
        ),
        "extra_trees": lambda: ExtraTreesRegressor(
            n_estimators=300, min_samples_leaf=5, random_state=42, n_jobs=-1,
        ),
        "ridge": lambda: Ridge(alpha=1.0),
    }

    candidate_results: Dict[str, Dict[str, float]] = {}
    for name, factory in candidates.items():
        result = _group_kfold_evaluate(X, y_t, groups, factory, n_folds=5)
        candidate_results[name] = result["pooled"]

    best_name = min(candidate_results, key=lambda k: candidate_results[k]["mae"])
    best_factory = candidates[best_name]

    # --- full evaluation of best model ---
    best_result = _group_kfold_evaluate(X, y_t, groups, best_factory, n_folds=5)

    # --- fit final model on all data for reference ---
    final_model = best_factory()
    final_model.fit(X, y_t)

    # --- feature importance (extra_trees only) ---
    feature_importance: Dict[str, float] = {}
    if best_name == "extra_trees" and hasattr(final_model, "feature_importances_"):
        importances = final_model.feature_importances_
        n_num = len(num_features)
        for i, name in enumerate(num_features):
            idx_val = i
            idx_mask = n_num + i
            if idx_mask < len(importances):
                feature_importance[name] = float(importances[idx_val] + importances[idx_mask])
            else:
                feature_importance[name] = float(importances[idx_val])
        for i, name in enumerate(cat_features):
            idx = 2 * n_num + i
            if idx < len(importances):
                feature_importance[name] = float(importances[idx])
        feature_importance = dict(sorted(feature_importance.items(), key=lambda kv: kv[1], reverse=True)[:10])

    metrics = {
        "tool": "FTQS Charpy Impact-Energy Baseline",
        "created": timestamp(),
        "dataset": {
            "path": csv_path,
            "n_rows": n_rows,
            "n_groups": n_groups,
            "target": TARGET,
            "target_unit": "J",
            "target_range": [y_min, y_max],
            "target_median": y_median,
        },
        "baselines": {
            "constant": {
                "description": "predict training mean for all rows",
                "mae": const_mae,
                "rmse": const_rmse,
            },
            "linear_ridge": {
                "description": "Ridge regression with GroupKFold-selected alpha",
                "alpha": linear_result["alpha"],
            },
        },
        "model_selection": {
            "candidates": candidate_results,
            "selected": best_name,
        },
        "best_model": {
            "name": best_name,
            "group_kfold_cv": best_result,
            "feature_importance": feature_importance,
        },
        "limitations": {
            "n_rows": n_rows,
            "n_groups": n_groups,
            "note": (
                f"With only {n_rows} rows in {n_groups} groups, any learned "
                "model should be treated as a screening baseline, not a "
                "production predictor. The constant and linear baselines "
                "provide a lower bound on what a model must beat to add value."
            ),
        },
        "seed": 42,
    }

    if out_path:
        ensure_dir(os.path.dirname(out_path))
        save_json(metrics, out_path)
    else:
        ensure_dir("runs")
        out_path = os.path.join("runs", f"charpy_metrics_{timestamp()}.json")
        save_json(metrics, out_path)

    return json.dumps(metrics, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=str, default="assets/hea_impact_energy.csv")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()
    result = train_charpy(args.csv, args.config, args.out)
    print(result)


if __name__ == "__main__":
    main()
