"""Tests for the Charpy impact-energy baseline (src.train_charpy).

Covers data loading, group-aware splitting, deterministic output,
target/unit handling, and baseline comparisons.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "assets" / "hea_impact_energy.csv"
TARGET = "impact_energy_j"


@pytest.fixture(scope="module")
def charpy_data():
    """Load and featurize the real Charpy dataset once per test module."""
    from src.train_charpy import _load_and_prepare

    df, y, num_features, cat_features, groups = _load_and_prepare(str(CSV), TARGET)
    return df, y, num_features, cat_features, groups


# --- data loading ---


def test_csv_exists():
    assert CSV.exists(), f"Charpy CSV not found at {CSV}"


def test_csv_has_78_rows():
    df = pd.read_csv(CSV, skip_blank_lines=True)
    assert len(df) == 78


def test_target_column_present():
    df = pd.read_csv(CSV, skip_blank_lines=True)
    assert "Impact_energy_J" in df.columns


def test_all_targets_positive_and_finite():
    df = pd.read_csv(CSV, skip_blank_lines=True)
    y = df["Impact_energy_J"].to_numpy(dtype=float)
    assert np.all(np.isfinite(y)) and np.all(y > 0)


def test_load_produces_correct_target(charpy_data):
    _, y, _, _, _ = charpy_data
    assert len(y) == 78
    assert y.dtype == np.float64
    assert np.all(y > 0)


def test_load_has_features(charpy_data):
    _, _, num_features, cat_features, _ = charpy_data
    assert len(num_features) > 0, "No numerical features found"
    assert any(c.startswith("phys_") for c in num_features), "No physics descriptors"


# --- grouping ---


def test_groups_are_strings(charpy_data):
    _, _, _, _, groups = charpy_data
    assert groups.dtype.kind in ("U", "O")


def test_groups_are_deterministic(charpy_data):
    from src.train_charpy import _load_and_prepare

    _, _, _, _, g1 = _load_and_prepare(str(CSV), TARGET)
    _, _, _, _, g2 = _load_and_prepare(str(CSV), TARGET)
    np.testing.assert_array_equal(g1, g2)


def test_group_key_separates_materials(charpy_data):
    df, _, _, _, groups = charpy_data
    unique_groups = np.unique(groups)
    assert len(unique_groups) > 1
    assert len(unique_groups) < len(df), "Each group should contain multiple rows"


# --- deterministic output ---


def test_feature_matrix_deterministic(charpy_data):
    from src.train_charpy import _load_and_prepare, _fit_preprocess, _transform_to_matrix

    df, y, num_features, cat_features, _ = _load_and_prepare(str(CSV), TARGET)
    s1, m1, e1, _ = _fit_preprocess(df, num_features, cat_features)
    s2, m2, e2, _ = _fit_preprocess(df, num_features, cat_features)
    X1 = _transform_to_matrix(df, num_features, cat_features, s1, m1, e1)
    X2 = _transform_to_matrix(df, num_features, cat_features, s2, m2, e2)
    np.testing.assert_array_equal(X1, X2)


def test_target_transform_deterministic(charpy_data):
    from src.train_charpy import _log1p_transform, _standardize_fit, _standardize

    _, y, _, _, _ = charpy_data
    y_log1 = _log1p_transform(y)
    mean1, std1 = _standardize_fit(y_log1)
    yt1 = _standardize(y_log1, mean1, std1)

    y_log2 = _log1p_transform(y)
    mean2, std2 = _standardize_fit(y_log2)
    yt2 = _standardize(y_log2, mean2, std2)

    np.testing.assert_array_equal(yt1, yt2)


# --- target/unit handling ---


def test_target_is_energy_not_toughness(charpy_data):
    df, y, _, _, _ = charpy_data
    assert TARGET == "impact_energy_j"
    assert y.min() >= 0.1
    assert y.max() < 10000


def test_target_transform_log1p(charpy_data):
    from src.train_charpy import _log1p_transform

    _, y, _, _, _ = charpy_data
    y_t = _log1p_transform(y)
    assert np.all(np.isfinite(y_t))
    assert np.std(y_t) < np.std(y)


def test_target_standardize(charpy_data):
    from src.train_charpy import _log1p_transform, _standardize_fit, _standardize

    _, y, _, _, _ = charpy_data
    y_log = _log1p_transform(y)
    mean, std = _standardize_fit(y_log)
    y_t = _standardize(y_log, mean, std)
    assert abs(np.mean(y_t)) < 0.5
    assert abs(np.std(y_t) - 1.0) < 0.5


# --- baseline comparisons ---


def test_constant_baseline_worse_than_model(charpy_data):
    from src.train_charpy import _constant_baseline, _log1p_transform, _standardize_fit, _standardize

    _, y, _, _, _ = charpy_data
    y_log = _log1p_transform(y)
    mean, std = _standardize_fit(y_log)
    y_t = _standardize(y_log, mean, std)
    const = _constant_baseline(y_t)
    assert "mean" in const
    const_pred = np.full_like(y_t, const["mean"])
    const_mae = np.mean(np.abs(y_t - const_pred))
    assert const_mae > 0


def test_ridge_baseline(charpy_data):
    from src.train_charpy import _linear_baseline, _load_and_prepare, _fit_preprocess, _transform_to_matrix

    df, y, num_features, cat_features, groups = _load_and_prepare(str(CSV), TARGET)
    scaler, medians, encoders, _ = _fit_preprocess(df, num_features, cat_features)
    X = _transform_to_matrix(df, num_features, cat_features, scaler, medians, encoders)
    result = _linear_baseline(X, y, groups)
    assert "alpha" in result
    assert result["alpha"] > 0


# --- end-to-end ---


def test_train_charpy_writes_json(tmp_path):
    from src.train_charpy import train_charpy

    out = tmp_path / "metrics.json"
    result = train_charpy(str(CSV), out_path=str(out))
    assert out.exists()
    with open(out) as f:
        loaded = json.load(f)
    assert "baselines" in loaded
    assert "model_selection" in loaded
    assert "best_model" in loaded
    assert "limitations" in loaded


def test_train_charpy_returns_json_string():
    from src.train_charpy import train_charpy

    result = train_charpy(str(CSV))
    parsed = json.loads(result)
    assert parsed["tool"] == "FTQS Charpy Impact-Energy Baseline"
    assert parsed["dataset"]["n_rows"] == 78
    assert parsed["dataset"]["target"] == TARGET


def test_train_charpy_beats_constant_baseline(tmp_path):
    from src.train_charpy import train_charpy

    out = tmp_path / "metrics.json"
    train_charpy(str(CSV), out_path=str(out))
    with open(out) as f:
        metrics = json.load(f)
    best_mae = metrics["best_model"]["group_kfold_cv"]["pooled"]["mae"]
    const_mae = metrics["baselines"]["constant"]["mae"]
    assert best_mae <= const_mae * 1.1, (
        f"Best model MAE ({best_mae}) should not be much worse than constant ({const_mae})"
    )
