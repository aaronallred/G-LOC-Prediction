import numpy as np
import pytest
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

import src.Data_Pipeline.data_pipeline as dp_mod
from src.Data_Pipeline.data_pipeline import (
    DataPipeline,
    drop_nan_columns_and_rows,
    knn_impute_train_test,
    parse_impute_phase,
)
from src.model_type import ModelType


class _DummyAdvancedModel:
    is_traditional_model = False
    name = "LSTM"
    data_pipeline_hyperparameters = {}


def _make_config(impute_phase: str | None) -> dict:
    return {
        "data_path": "/tmp",
        "shared_data_parameters": {
            "subject_to_analyze": None,
            "trial_to_analyze": None,
            "analysis_type": 2,
            "remove_NaN_trials": True,
            "impute_file_name": "imputed.pkl",
            "save_impute": False,
            "load_impute": False,
            "impute_phase": impute_phase,
            "output_feature_dtype": "float32",
        },
        "advanced_data_parameters": {
            "n_neighbors": 2,
            "baseline_window": 32.5,
            "horizon": 0,
        },
        "traditional_data_parameters": {
            "backstep": 0,
            "data_rate": 25,
            "offset": 0,
            "time_start": 0,
            "standardize_s1": True,
        },
    }


def _stub_advanced_inputs(
    monkeypatch,
    pipeline: DataPipeline,
    *,
    per_trial_rows: dict[str, tuple[np.ndarray, np.ndarray, int]],
) -> None:
    """Stub _load_base_arrays and _compute_combined_baselines with synthetic multi-trial data."""
    trial_ids = []
    trial_ints = []
    labels = []
    afe_vals = []
    raw_blocks = []
    for tidx, (tid, (feats, lbls, afe)) in enumerate(per_trial_rows.items(), start=1):
        n = len(lbls)
        trial_ids.extend([tid] * n)
        trial_ints.extend([tidx] * n)
        labels.append(lbls)
        afe_vals.extend([afe] * n)
        raw_blocks.append(feats)

    x_raw = np.vstack(raw_blocks).astype(np.float32)
    y_labels = np.concatenate(labels).astype(np.bool_)
    trial_id_arr = np.array(trial_ids, dtype=object)
    trial_int_arr = np.array(trial_ints, dtype=np.uint8)
    metadata = {
        "trial_id": trial_id_arr,
        "trial_ints": trial_int_arr,
        "Time (s)": np.arange(len(y_labels), dtype=np.float32),
        "event_validated": np.array(["none"] * len(y_labels), dtype=str),
        "subject": np.array([tid.split("-")[0] for tid in trial_ids], dtype=str),
        "AFE_indicator": np.array(afe_vals, dtype=np.bool_).reshape(-1, 1),
    }
    feat_names = ["HR (bpm) - Equivital", "BR (rpm) - Equivital"]
    features = {
        "All": list(feat_names),
        "Phys": list(feat_names),
        "ECG": ["HR (bpm) - Equivital"],
        "EEG": [],
    }

    monkeypatch.setattr(
        pipeline,
        "_load_base_arrays",
        lambda *a, **kw: (x_raw, y_labels, metadata, features, {}, list(feat_names)),
    )

    def fake_baselines(x_in, meta_in, *_args, **_kwargs):
        trial_order = np.unique(meta_in["trial_id"])
        combined = {}
        start = 0
        for tid in trial_order:
            n = int(np.sum(meta_in["trial_id"] == tid))
            combined[tid] = x_in[start : start + n]
            start += n
        v0_names = [f"{n}_v0" for n in feat_names]
        return combined, v0_names, combined, v0_names, trial_order

    monkeypatch.setattr(pipeline, "_compute_combined_baselines", fake_baselines)


def test_parse_impute_phase_valid_and_invalid():
    assert parse_impute_phase(None) == "pre_feature"
    assert parse_impute_phase("none") == "none"
    assert parse_impute_phase("PRE_FEATURE") == "pre_feature"
    assert parse_impute_phase("post_feature_remove_rows") == "post_feature_remove_rows"
    assert parse_impute_phase("post_feature_knn") == "post_feature_knn"

    with pytest.raises(ValueError, match="Unknown impute_phase"):
        parse_impute_phase("invalid_phase")


def test_pre_feature_imputation_called(monkeypatch):
    pipeline = DataPipeline(_make_config("pre_feature"))
    pipeline.set_model_type(ModelType("Complete", "Explicit"))
    pipeline.set_random_seed(42)

    _stub_advanced_inputs(
        monkeypatch,
        pipeline,
        per_trial_rows={
            "01-01": (np.array([[np.nan, 1.0], [1.0, 2.0], [2.0, 3.0]]), np.array([0, 1, 0]), 0),
            "01-02": (np.array([[3.0, 4.0], [4.0, 5.0], [5.0, 6.0]]), np.array([0, 0, 0]), 1),
            "02-01": (np.array([[6.0, 7.0], [7.0, 8.0], [8.0, 9.0]]), np.array([0, 1, 0]), 0),
            "02-02": (np.array([[9.0, 10.0], [10.0, 11.0], [11.0, 12.0]]), np.array([0, 0, 0]), 1),
        },
    )

    calls = []
    real_knn = knn_impute_train_test

    def spy_knn(x, train_idx, test_idx, n_neighbors, random_seed):
        calls.append((x.shape, len(train_idx), len(test_idx), n_neighbors, random_seed))
        return real_knn(x, train_idx, test_idx, n_neighbors, random_seed)

    monkeypatch.setattr(dp_mod, "knn_impute_train_test", spy_knn)

    x_train, x_test, y_train, y_test, feature_names = pipeline.get_data(
        model=_DummyAdvancedModel(), kfold_id=0, num_splits=2
    )

    assert len(calls) == 1
    assert np.isfinite(x_train).all()
    assert np.isfinite(x_test).all()
    assert feature_names == ["HR (bpm) - Equivital_v0", "BR (rpm) - Equivital_v0"]


def test_post_feature_remove_rows_invokes_drop_nan_columns_and_rows(monkeypatch):
    pipeline = DataPipeline(_make_config("post_feature_remove_rows"))
    pipeline.set_model_type(ModelType("Complete", "Explicit"))
    pipeline.set_random_seed(42)

    _stub_advanced_inputs(
        monkeypatch,
        pipeline,
        per_trial_rows={
            "01-01": (np.array([[1.0, np.nan], [2.0, 3.0], [3.0, 4.0]]), np.array([0, 1, 0]), 0),
            "01-02": (np.array([[4.0, 5.0], [np.nan, 6.0], [6.0, 7.0]]), np.array([0, 0, 0]), 1),
            "02-01": (np.array([[7.0, 8.0], [8.0, 9.0], [9.0, 10.0]]), np.array([0, 1, 0]), 0),
            "02-02": (np.array([[10.0, 11.0], [11.0, 12.0], [12.0, 13.0]]), np.array([0, 0, 0]), 1),
        },
    )

    calls = {"drop": 0}
    real_drop = drop_nan_columns_and_rows

    def spy_drop(x, y, feature_names):
        calls["drop"] += 1
        return real_drop(x, y, feature_names)

    monkeypatch.setattr(dp_mod, "drop_nan_columns_and_rows", spy_drop)

    x_train, x_test, y_train, y_test, _ = pipeline.get_data(
        model=_DummyAdvancedModel(), kfold_id=0, num_splits=2
    )

    assert calls["drop"] == 1
    # 12 total rows minus 2 rows containing NaNs = 10 surviving rows
    assert x_train.shape[0] + x_test.shape[0] == 10
    assert np.isfinite(x_train).all()
    assert np.isfinite(x_test).all()


def test_post_feature_knn_calls_knn_imputer(monkeypatch):
    pipeline = DataPipeline(_make_config("post_feature_knn"))
    pipeline.set_model_type(ModelType("Complete", "Explicit"))
    pipeline.set_random_seed(42)

    _stub_advanced_inputs(
        monkeypatch,
        pipeline,
        per_trial_rows={
            "01-01": (np.array([[1.0, 2.0], [2.0, np.nan], [3.0, 4.0]]), np.array([0, 1, 0]), 0),
            "01-02": (np.array([[4.0, 5.0], [5.0, 6.0], [6.0, 7.0]]), np.array([0, 0, 0]), 1),
            "02-01": (np.array([[7.0, 8.0], [8.0, 9.0], [9.0, 10.0]]), np.array([0, 1, 0]), 0),
            "02-02": (np.array([[10.0, 11.0], [11.0, 12.0], [12.0, 13.0]]), np.array([0, 0, 0]), 1),
        },
    )

    calls = []
    real_knn = knn_impute_train_test

    def spy_knn(x, train_idx, test_idx, n_neighbors, random_seed):
        calls.append((x.shape, train_idx, test_idx, n_neighbors, random_seed))
        return real_knn(x, train_idx, test_idx, n_neighbors, random_seed)

    monkeypatch.setattr(dp_mod, "knn_impute_train_test", spy_knn)

    pipeline.get_data(model=_DummyAdvancedModel(), kfold_id=0, num_splits=2)

    assert len(calls) == 1
    # Features + AFE_indicator (3 cols), without trailing trial_ints column
    assert calls[0][0] == (12, 3)


def test_post_feature_knn_imputes_before_standardize_and_returns_finite_splits(monkeypatch):
    """Verify post_feature_knn writes imputed values before StandardScaler with zero test leakage."""
    pipeline = DataPipeline(_make_config("post_feature_knn"))
    pipeline.set_model_type(ModelType("noAFE", "Explicit"))
    pipeline.set_random_seed(42)

    # Fold split on 4 trials puts {01-01, 01-02} in one fold and {02-01, 02-02} in the other.
    # Test rows have an extreme outlier (1000.0) in clean rows and a NaN in feature 0;
    # zero-leakage KNN must impute from train rows (~10-12), not from test rows (~1000).
    per_trial = {
        "01-01": (
            np.array([[10.0, 1.0], [10.0, 1.0], [10.0, 1.0], [np.nan, 1.0]]),
            np.array([0, 1, 0, 0]),
            0,
        ),
        "01-02": (
            np.array([[12.0, 2.0], [12.0, 2.0], [12.0, 2.0], [12.0, 2.0]]),
            np.array([0, 0, 0, 0]),
            0,
        ),
        "02-01": (
            np.array([[1000.0, 1.0], [1000.0, 1.0], [1000.0, 1.0], [np.nan, 1.0]]),
            np.array([0, 1, 0, 0]),
            0,
        ),
        "02-02": (
            np.array([[1000.0, 2.0], [1000.0, 2.0], [1000.0, 2.0], [1000.0, 2.0]]),
            np.array([0, 0, 0, 0]),
            0,
        ),
    }
    _stub_advanced_inputs(monkeypatch, pipeline, per_trial_rows=per_trial)

    raw_all = np.vstack([v[0] for v in per_trial.values()]).astype(np.float32)
    y_all = np.concatenate([v[1] for v in per_trial.values()]).astype(np.bool_)
    trial_ints = np.repeat(np.arange(1, 5, dtype=np.uint8), 4)
    gkf = StratifiedGroupKFold(n_splits=2, shuffle=False)
    folds = list(gkf.split(raw_all, y_all, trial_ints))

    for fold_id, (train_idx, test_idx) in enumerate(folds):
        x_train, x_test, y_train, y_test, feature_names = pipeline.get_data(
            model=_DummyAdvancedModel(), kfold_id=fold_id, num_splits=2
        )

        assert np.isfinite(x_train).all()
        assert np.isfinite(x_test).all()
        assert feature_names == ["HR (bpm) - Equivital_v0", "BR (rpm) - Equivital_v0"]
        assert x_train.shape[1] == 3
        assert x_test.shape[1] == 3

        imputed = knn_impute_train_test(raw_all, train_idx, test_idx, n_neighbors=2, random_seed=42)
        scaler = StandardScaler()
        expected_train_feats = scaler.fit_transform(imputed[train_idx])
        expected_test_feats = scaler.transform(imputed[test_idx])

        np.testing.assert_allclose(x_train[:, :-1], expected_train_feats, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(x_test[:, :-1], expected_test_feats, rtol=1e-6, atol=1e-6)
        np.testing.assert_array_equal(x_train[:, -1], trial_ints[train_idx])
        np.testing.assert_array_equal(x_test[:, -1], trial_ints[test_idx])

        # Verify zero leakage from test rows: the NaN row in test is imputed solely from train
        # neighbors, so its value stays near the train distribution (~0 after z-scoring) rather
        # than drifting toward test-only values on the other scale.
        test_nan_mask = np.isnan(raw_all[test_idx, 0])
        assert test_nan_mask.any()
        assert np.all(np.abs(x_test[test_nan_mask, 0]) < 10.0)
        assert not np.allclose(x_test[test_nan_mask, 0], x_test[~test_nan_mask, 0])
