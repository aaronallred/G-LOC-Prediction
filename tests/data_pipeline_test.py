import inspect
import json

import numpy as np
import pandas as pd
import pytest

import src.Data_Pipeline.data_pipeline as dp_mod
from src.Data_Pipeline.baseline import compute_baselines
from src.Data_Pipeline.data_pipeline import (
	DataPipeline,
	apply_sensor_ablation,
	drop_nan_columns_and_rows,
	shift_labels_by_samples,
	standardize_raw_features,
	window_labels,
	window_trial_features,
)
from src.Data_Pipeline.features import (
	DEMOGRAPHIC_NAMES,
	DEMOGRAPHIC_SOURCE_COLUMNS,
	FEATURE_GROUPS_BY_MODEL_TYPE,
	RAW_EEG_CHANNELS,
	apply_feature_processing,
	get_feature_names,
)
from src.Data_Pipeline.fold_standardizer import GlobalStandardizer, TrialAwareStandardizer
from src.model_type import ModelType


class DummyModel:
	def __init__(self, *, is_traditional: bool, name: str) -> None:
		self.is_traditional = is_traditional
		self.is_traditional_model = is_traditional
		self.name = name
		self._name = name

	def get_name(self) -> str:
		return self._name


def _make_config() -> dict:
	return {
		"data_path": "/tmp/data",
		"shared_data_parameters": {
			"subject_to_analyze": None,
			"trial_to_analyze": None,
			"analysis_type": 2,
			"remove_NaN_trials": True,
			"impute_file_name": "imputed.pkl",
			"save_impute": False,
			"load_impute": False,
			"impute_phase": "pre_feature",
			"output_feature_dtype": "float32",
		},
		"advanced_data_parameters": {"n_neighbors": 4, "baseline_window": 32.5, "horizon": 0},
		"traditional_data_parameters": {
			"backstep": 0,
			"data_rate": 25,
			"offset": 0,
			"time_start": 0,
			"standardize_s1": True,
		},
		"sensor_ablation": {"training": {"median_hyperparameters_folder": "ModelSave/CV"}},
	}


def test_get_data_routes_traditional_vs_advanced(monkeypatch):
	pipeline = DataPipeline(_make_config())
	pipeline.set_model_type(ModelType("Complete", "Explicit"))

	calls = []
	monkeypatch.setattr(
		pipeline,
		"_prepare_traditional",
		lambda **kw: (
			calls.append(("traditional", kw)),
			("x_tr", "x_te", "y_tr", "y_te", ["f1"])
			if kw["return_feature_names"]
			else ("x_tr", "x_te", "y_tr", "y_te"),
		)[1],
	)
	monkeypatch.setattr(
		pipeline,
		"_prepare_advanced",
		lambda **kw: (calls.append(("advanced", kw)), ("x_tr", "x_te", "y_tr", "y_te", ["f1"]))[1],
	)

	assert pipeline.get_data(
		model=DummyModel(is_traditional=True, name="RF"),
		kfold_id=0,
		num_splits=2,
		return_feature_names=False,
	) == ("x_tr", "x_te", "y_tr", "y_te")
	assert pipeline.get_data(
		model=DummyModel(is_traditional=True, name="RF"),
		kfold_id=0,
		num_splits=2,
		return_feature_names=True,
	) == ("x_tr", "x_te", "y_tr", "y_te", ["f1"])
	assert pipeline.get_data(
		model=DummyModel(is_traditional=False, name="Trans"),
		kfold_id=0,
		num_splits=2,
		return_feature_names=False,
	) == ("x_tr", "x_te", "y_tr", "y_te", ["f1"])
	assert [kind for kind, _ in calls] == ["traditional", "traditional", "advanced"]


def test_get_data_requires_model_type():
	pipeline = DataPipeline(_make_config())
	with pytest.raises(ValueError, match="model_type must be set"):
		pipeline.get_data(model=DummyModel(is_traditional=True, name="RF"))


def test_get_data_for_advanced_model_forwards_fold_arguments(monkeypatch):
	pipeline = DataPipeline(_make_config())
	pipeline.set_model_type(ModelType("Complete", "Explicit"))
	pipeline.set_random_seed(7)

	captured = []
	monkeypatch.setattr(
		pipeline,
		"_prepare_advanced",
		lambda **kwargs: (captured.append(kwargs), "advanced-ok")[1],
	)

	result = pipeline.get_data(
		model=DummyModel(is_traditional=False, name="Trans"), kfold_id=3, num_splits=5
	)

	assert result == "advanced-ok"
	assert len(captured) == 1
	assert captured[0]["model"].name == "Trans"
	assert captured[0]["kfold_id"] == 3
	assert captured[0]["num_splits"] == 5
	assert captured[0]["feature_streams"] is None
	assert captured[0]["horizons"] is None


def test_get_data_for_traditional_model_applies_sensor_ablation(monkeypatch, tmp_path):
	cfg = _make_config()
	cache_dir = tmp_path / "Complete_Explicit" / "RF"
	cache_dir.mkdir(parents=True)
	selected = [
		"HR (bpm) - Equivital",
		"Pupil diameter left [mm] - Tobii",
		"magnitude - Centrifuge",
		"participant_age",
		"Fz_alpha - EEG",
	]
	(cache_dir / "median_hyperparameters.json").write_text(
		json.dumps({"selected_features": selected})
	)
	cfg["sensor_ablation"]["training"]["median_hyperparameters_folder"] = str(tmp_path)

	pipeline = DataPipeline(cfg)
	pipeline.set_model_type(ModelType("Complete", "Explicit"))

	captured = []
	monkeypatch.setattr(
		pipeline,
		"_prepare_traditional",
		lambda **kwargs: (captured.append(kwargs), "traditional-ok")[1],
	)

	result = pipeline.get_data(
		model=DummyModel(is_traditional=True, name="RF"),
		kfold_id=0,
		num_splits=5,
		feature_streams=["g force", "participant", "EEG"],
	)

	assert result == "traditional-ok"
	assert captured[0]["model"].get_name() == "RF"
	assert captured[0]["traditional_feature_selection"] == "cache"
	assert captured[0]["feature_streams"] == ["g force", "participant", "EEG"]
	assert pipeline._resolve_select_features(ModelType("Complete", "Explicit"), "RF") == selected


def test_get_data_for_traditional_model_can_return_raw_features_without_cache_lookup(monkeypatch):
	pipeline = DataPipeline(_make_config())
	pipeline.set_model_type(ModelType("Complete", "Explicit"))

	captured = []
	monkeypatch.setattr(
		pipeline,
		"_prepare_traditional",
		lambda **kwargs: (captured.append(kwargs), ("raw-ok", ["f1", "f2", "f3"]))[1],
	)
	monkeypatch.setattr(
		pipeline,
		"_resolve_select_features",
		lambda *_a, **_kw: pytest.fail("traditional CV should not read cached median hyperparameters"),
	)

	result = pipeline.get_data(
		model=DummyModel(is_traditional=True, name="RF"),
		kfold_id=0,
		num_splits=5,
		traditional_feature_selection="raw",
		return_feature_names=True,
	)

	assert result == ("raw-ok", ["f1", "f2", "f3"])
	assert captured[0]["model"].name == "RF"
	assert captured[0]["traditional_feature_selection"] == "raw"
	assert captured[0]["return_feature_names"] is True


def test_apply_sensor_ablation_passthrough_when_none_or_empty():
	features = ["ECG Lead 1", "Fz_alpha - EEG", "magnitude - Centrifuge"]
	assert apply_sensor_ablation(features, None) == features
	assert apply_sensor_ablation(features, []) == features


def test_apply_sensor_ablation_rejects_unknown_stream():
	with pytest.raises(ValueError, match="Unknown stream\\(s\\)"):
		apply_sensor_ablation(["Fz_alpha - EEG"], ["mystery-stream"])


def test_apply_sensor_ablation_single_and_multi_stream():
	features = [
		"ECG Lead 1_v0_mean_s1",
		"HR (bpm) - Equivital_v0_mean_s1",
		"HRV (SDNN)_s1",
		"BR (rpm) - Equivital_v0_mean_s1",
		"Skin Temperature - Equivital_v0_mean_s1",
		"Pupil diameter left [mm] - Tobii_v0_mean_s1",
		"magnitude - Centrifuge_v0_mean_s1",
		"Fz_alpha - EEG_v0_mean_s1",
		"participant_age_v0_mean_s1",
		"participant_HR_seated_v0_mean_s1",
		"AFE_indicator_windowed",
	]
	# ECG alone keeps only ECG Lead (not HR, HRV, BR, Temp)
	ecg_res = apply_sensor_ablation(features, ["ECG"])
	assert ecg_res == ["ECG Lead 1_v0_mean_s1"]

	# HR alone keeps HR, HRV, and participant_HR
	hr_res = apply_sensor_ablation(features, ["HR"])
	assert hr_res == [
		"HR (bpm) - Equivital_v0_mean_s1",
		"HRV (SDNN)_s1",
		"participant_HR_seated_v0_mean_s1",
	]

	# ECG + HR union
	ecg_hr_res = apply_sensor_ablation(features, ["ECG", "HR"])
	assert ecg_hr_res == [
		"ECG Lead 1_v0_mean_s1",
		"HR (bpm) - Equivital_v0_mean_s1",
		"HRV (SDNN)_s1",
		"participant_HR_seated_v0_mean_s1",
	]

	# Aliases: demographics -> participant_, g force -> centrifuge
	alias_res = apply_sensor_ablation(features, ["demographics", "g force"])
	assert alias_res == [
		"magnitude - Centrifuge_v0_mean_s1",
		"participant_age_v0_mean_s1",
		"participant_HR_seated_v0_mean_s1",
	]


def test_advanced_sensor_ablation_filters_at_end():
	all_features = [
		"ECG Lead 1_v0_mean",
		"HR (bpm) - Equivital_v0_mean",
		"Pupil diameter left [mm] - Tobii_v0_mean",
		"magnitude - Centrifuge_v0_mean",
	]
	# Simulate matrix with 4 features + 1 trial id column
	x_dummy = np.arange(10 * 5).reshape(10, 5)
	filtered_features = apply_sensor_ablation(all_features, ["Pupil", "Centrifuge"])
	col_indices = [all_features.index(name) for name in filtered_features]
	x_ablated = np.hstack([x_dummy[:, col_indices], x_dummy[:, -1:]])

	assert filtered_features == [
		"Pupil diameter left [mm] - Tobii_v0_mean",
		"magnitude - Centrifuge_v0_mean",
	]
	assert x_ablated.shape == (10, 3)


def test_traditional_sensor_ablation_consistent_row_counts():
	"""Verify that get_data produces identical train and test row counts across all sensor streams."""
	from src.config_loader import load_experiment_config
	from src.Data_Pipeline.data_pipeline import DataPipeline
	from src.models.model_factory import ModelFactory
	from src.model_type import ModelType

	cfg = load_experiment_config("configs/test.yaml")
	pipeline = DataPipeline(cfg)
	pipeline.set_model_type(ModelType("Complete", "Explicit"))
	pipeline.set_random_seed(42)

	model = ModelFactory.create_model("KNN")

	# Full data (no ablation)
	X_tr_full, X_te_full, y_tr_full, y_te_full = pipeline.get_data(
		model=model, kfold_id=0, num_splits=2, traditional_feature_selection="raw"
	)
	expected_tr_rows = X_tr_full.shape[0]
	expected_te_rows = X_te_full.shape[0]

	# Test individual stream groups
	for streams in [["EEG"], ["Pupil"], ["Centrifuge"], ["ECG"]]:
		X_tr, X_te, y_tr, y_te = pipeline.get_data(
			model=model,
			kfold_id=0,
			num_splits=2,
			feature_streams=streams,
			traditional_feature_selection="raw",
		)
		assert X_tr.shape[0] == expected_tr_rows, (
			f"Stream {streams} train rows {X_tr.shape[0]} != expected {expected_tr_rows}"
		)
		assert X_te.shape[0] == expected_te_rows, (
			f"Stream {streams} test rows {X_te.shape[0]} != expected {expected_te_rows}"
		)


# ---------------------------------------------------------------------------
# Stream-substring parity test: NEW FEATURE_GROUPS-pre-filter + union-substring
# post-filter vs OLD restrict_feature_space substring matcher.
# Verifies every supported stream keyword produces the same column set.
# ---------------------------------------------------------------------------

# Enumerate the engineered variant suffixes applied by the sliding-window feature
# generation step. Mirrors ``_feature_generation`` / ``_sliding_window_other_features``
# behavior: every raw column produces 5 (v-methods) x 12 (stats) x 2 (planes) = 120
# engineered variants.
_V_METHODS = ("v0", "v1", "v2", "v5", "v6")
_STATS = (
	"mean",
	"stddev",
	"max",
	"range",
	"derivative_mean",
	"derivative_stddev",
	"derivative_max",
	"derivative_range",
	"2derivative_mean",
	"2derivative_stddev",
	"2derivative_max",
	"2derivative_range",
)
_PLANES = ("s1", "s2")

# Eye-tracking special-case features emitted by ``_sliding_window_other_features``.
# All eight names contain "pupil" so they survive the substring filter for
# `["Pupil"]` requests.
_EYETRACKING_SPECIAL_FEATURES = (
	"Left Pupil Integral (Non-Baseline)",
	"Right Pupil Integral (Non-Baseline)",
	"Left Pupil Mean of Consecutive Difference (Non-Baseline)",
	"Right Pupil Mean of Consecutive Difference (Non-Baseline)",
	"Left Pupil Max of Consecutive Difference (Non-Baseline)",
	"Right Pupil Max of Consecutive Difference (Non-Baseline)",
	"Left Pupil Sum of Consecutive Difference (Non-Baseline)",
	"Right Pupil Sum of Consecutive Difference (Non-Baseline)",
)

# ECG-group special-case features emitted by ``_sliding_window_other_features``.
# Both names contain "hr" so they survive the substring filter for `["HR"]` and
# `["ECG","HR"]` requests but NOT `["ECG"]` alone (matches legacy matcher).
_ECG_HRV_FEATURES = ("HRV (SDNN)", "HRV (RMSSD)")


def _expand_engineered(raw_names, groups_present):
	"""Build the full set of engineered column names from raw names.

	Mirrors the sliding-window feature generation: each raw column
	produces ``<raw>_<vN>_<stat>_<plane>`` variants (5 x 12 x 2 = 120 per
	raw column). Eye-tracking and ECG groups additionally emit per-plane
	special-case columns whose base names contain no ``_vN_`` infix.
	"""
	out = []
	for raw in raw_names:
		for v in _V_METHODS:
			for st in _STATS:
				for pl in _PLANES:
					out.append(f"{raw}_{v}_{st}_{pl}")
	if "eyetracking" in groups_present:
		for n in _EYETRACKING_SPECIAL_FEATURES:
			for pl in _PLANES:
				out.append(f"{n}_{pl}")
	if "ECG" in groups_present:
		for n in _ECG_HRV_FEATURES:
			for pl in _PLANES:
				out.append(f"{n}_{pl}")
	return out


def _get_group_names(group, model_type):
	"""Get a feature group's raw feature names via the stateless helper."""
	return get_feature_names(group, model_type)


def _legacy_restrict_feature_space(streams, universe):
	"""Reference implementation of the OLD substring matcher (case-insensitive
	union of stream keywords). Mirrors ``legacy-codebase/feature_study_main.py``
	restrict_feature_space at commit 88c9f07."""
	sl = [s.lower() for s in streams]
	return {n for n in universe if any(s in n.lower() for s in sl)}


# Every supported single-stream keyword used in shipped configs +
# canonical MISPELL aliases. The parity test covers each individually to
# guard against regressions in the FEATURE_GROUPS pre-filter or the
# substring post-filter.
_SINGLE_STREAMS = (
	"ECG",
	"HR",
	"BR",
	"Temperature",
	"Pupil",
	"Centrifuge",
	"EEG",
	"Strain",
	"Participant",
)

# Multi-stream combos — covers shipped configs (sensor_ablation_review.yaml,
# shap_generate.yaml, master.yaml) plus the tricky `['ECG','HR']` / `['HR','ECG']`
# union cases that motivated the substring-union filter design.
_MULTI_STREAMS = (
	("ECG", "HR"),
	("HR", "ECG"),
	("ECG", "BR"),
	("ECG", "Temperature"),
	("EEG", "Pupil"),
	("EEG", "Pupil", "Participant"),
	("EEG", "HR"),
	("EEG", "ECG"),
	("EEG", "ECG", "HR"),
	("EEG", "Pupil", "ECG"),
	("ECG", "EEG", "Centrifuge", "Participant", "Pupil"),
)


def _build_full_universe(default_groups, model_type):
	"""Build the FULL engineered-variant universe across the default feature
	groups (the universe the legacy substring matcher operated over)."""
	all_raw = []
	for g in default_groups:
		all_raw.extend(_get_group_names(g, model_type))
	universe = set(_expand_engineered(all_raw, default_groups))
	# ``AFE_indicator_windowed`` auto-appended for Complete+Explicit model
	# types by both pipelines; no stream keyword contains "afe" so the legacy
	# matcher dropped it for any stream ablation request.
	universe.add("AFE_indicator_windowed")
	return universe


@pytest.mark.parametrize("stream", _SINGLE_STREAMS, ids=lambda s: f"stream={s}")
def test_each_sensor_stream_matches_legacy_substring(stream):
	"""Per-stream parity: apply_sensor_ablation must select exactly the same
	column set as the legacy restrict_feature_space substring matcher.
	"""
	mt = ModelType("Complete", "Explicit")
	default_groups = FEATURE_GROUPS_BY_MODEL_TYPE[mt]
	universe = _build_full_universe(default_groups, mt)

	old = _legacy_restrict_feature_space([stream], universe)
	new = set(apply_sensor_ablation(list(universe), [stream]))

	assert new == old, (
		f"stream={stream!r} parity mismatch: "
		f"OLD={len(old)}, NEW={len(new)}, "
		f"OLD-only[:3]={sorted(old - new)[:3]}, "
		f"NEW-only[:3]={sorted(new - old)[:3]}"
	)


@pytest.mark.parametrize("streams", _MULTI_STREAMS, ids=lambda s: "+".join(s))
def test_multi_stream_combos_match_legacy_substring_union(streams):
	"""Multi-stream parity: apply_sensor_ablation reproduces the legacy
	restrict_feature_space union semantics (any column whose name contains
	ANY requested stream keyword).
	"""
	mt = ModelType("Complete", "Explicit")
	default_groups = FEATURE_GROUPS_BY_MODEL_TYPE[mt]
	universe = _build_full_universe(default_groups, mt)

	old = _legacy_restrict_feature_space(list(streams), universe)
	new = set(apply_sensor_ablation(list(universe), list(streams)))

	assert new == old, (
		f"streams={list(streams)} parity mismatch: "
		f"OLD={len(old)}, NEW={len(new)}, "
		f"OLD-only[:3]={sorted(old - new)[:3]}, "
		f"NEW-only[:3]={sorted(new - old)[:3]}"
	)


# ---------------------------------------------------------------------------
# Fold-aware standardization tests
# ---------------------------------------------------------------------------


class TestGlobalStandardizer:
	"""Tests for src.Data_Pipeline.fold_standardizer.GlobalStandardizer."""

	def test_fit_transform_matches_sklearn_normalization(self):
		rng = np.random.default_rng(0)
		X = rng.normal(size=(100, 4))
		std = GlobalStandardizer().fit(X).transform(X)
		# StandardScaler-equivalent z-score; per-column zero mean and unit std.
		np.testing.assert_allclose(std.mean(axis=0), np.zeros(4), atol=1e-9)
		np.testing.assert_allclose(std.std(axis=0), np.ones(4), atol=1e-9)

	def test_train_only_statistics_exclude_test_rows(self):
		"""Fitting on a subset must not see test rows."""
		X = np.array([[1.0], [2.0], [3.0], [100.0]])  # last row is the "test outlier"
		std = GlobalStandardizer().fit(X[:3]).transform(X)
		# First three rows z-scored using μ=2,σ≈0.816
		np.testing.assert_allclose(std[0], [-1.2247], atol=1e-3)
		np.testing.assert_allclose(std[1], [0.0], atol=1e-6)
		np.testing.assert_allclose(std[2], [1.2247], atol=1e-3)
		# The outlier test row should yield a large magnitude z-score; NOT zero.
		assert abs(std[3, 0]) > 50.0

	def test_zero_std_columns_remain_zero_after_transform(self):
		X = np.array([[1.0, 5.0], [1.0, 6.0], [1.0, 7.0]])
		std = GlobalStandardizer().fit(X).transform(X)
		# Column 0 has zero σ → should stay zero (no NaNs from divide-by-zero).
		np.testing.assert_array_equal(std[:, 0], np.zeros(3))
		np.testing.assert_allclose(std[:, 1].mean(), 0.0, atol=1e-9)

	def test_transform_without_fit_raises(self):
		with pytest.raises(RuntimeError, match="transform called before fit"):
			GlobalStandardizer().transform(np.zeros((2, 2)))


class TestTrialAwareStandardizer:
	"""Tests for src.Data_Pipeline.fold_standardizer.TrialAwareStandardizer."""

	def test_straddling_trial_z_scored_against_its_own_train_rows(self):
		"""A trial whose windows are split into train/test must use its own train-window μ/σ for test rows."""
		X = np.array(
			[
				[1.0],  # t1 train
				[3.0],  # t1 train
				[5.0],  # t1 test   -> should be z-scored using t1 train mean=2, std=1
				[100.0],  # t2 train
				[200.0],  # t2 train  -> μ_t2=150, std=50
			]
		)
		trial = np.array(["t1", "t1", "t1", "t2", "t2"])
		train_mask = np.array([True, True, False, True, True])
		std = TrialAwareStandardizer().fit(X, trial, train_mask).transform(X, trial)
		# t1 test row: (5-2)/1 = 3
		np.testing.assert_allclose(std[2, 0], [3.0])
		# t1 train rows: (1-2)/1=-1, (3-2)/1=1
		np.testing.assert_allclose(std[0, 0], [-1.0])
		np.testing.assert_allclose(std[1, 0], [1.0])
		# t2: z-scored with t2 μ=150, σ=50
		np.testing.assert_allclose(std[3, 0], [-1.0])
		np.testing.assert_allclose(std[4, 0], [1.0])

	def test_fully_test_trial_uses_pooled_training_statistics(self):
		"""A trial entirely in the test fold must be z-scored using pooled training μ/σ across all trials."""
		X = np.array(
			[
				[1.0],  # t1 train
				[3.0],  # t1 train  (μ_t1=2, σ_t1=1, μ_pooled=2, σ_pooled=1)
				[
					10.0
				],  # t2 test   -> only this row exists for t2, so it has NO train rows of its own
				[100.0],  # t3 train  (μ_t3=100, σ_t3=0, falls back to σ=0 guard)
			]
		)
		trial = np.array(["t1", "t1", "t2", "t3"])
		train_mask = np.array([True, True, False, True])
		std = TrialAwareStandardizer().fit(X, trial, train_mask).transform(X, trial)

		# t2 has no training rows of its own → use pooled training μ/σ.
		# Pooled training rows are [1, 3, 100] → μ=34.667, σ=46.187.
		# Test row (10) → (10-34.667)/46.187 ≈ -0.534
		assert abs(std[2, 0] - (-0.534)) < 0.01

		# t3's training row has σ=0 → zero the z-score (legacy NaN guard).
		np.testing.assert_allclose(std[3, 0], [0.0])

	def test_zero_std_columns_remain_zero(self):
		X = np.array([[1.0, 5.0], [1.0, 6.0], [1.0, 7.0]])
		trial = np.array(["t", "t", "t"])
		train_mask = np.array([True, False, True])
		std = TrialAwareStandardizer().fit(X, trial, train_mask).transform(X, trial)
		# Column 0 has zero σ.
		np.testing.assert_array_equal(std[:, 0], np.zeros(3))


def test_traditional_get_data_requires_fold_info():
	"""DataPipeline must raise ValueError for traditional models when fold info is missing."""
	pipeline = DataPipeline(_make_config())
	pipeline.set_model_type(ModelType("Complete", "Explicit"))

	with pytest.raises(ValueError, match="kfold_id and num_splits"):
		pipeline.get_data(model=DummyModel(is_traditional=True, name="KNN"))

	with pytest.raises(ValueError, match="kfold_id and num_splits"):
		pipeline.get_data(model=DummyModel(is_traditional=True, name="KNN"), kfold_id=0)


def test_traditional_get_data_forwards_fold_kwargs(monkeypatch):
	"""When correctly populated, DataPipeline forwards kfold_id and num_splits to _prepare_traditional."""
	pipeline = DataPipeline(_make_config())
	pipeline.set_model_type(ModelType("Complete", "Explicit"))

	received = None

	def fake_prepare_traditional(**kwargs):
		nonlocal received
		received = kwargs
		return "ok"

	monkeypatch.setattr(pipeline, "_prepare_traditional", fake_prepare_traditional)
	monkeypatch.setattr(pipeline, "_resolve_select_features", lambda *_a, **_kw: [])

	pipeline.get_data(
		model=DummyModel(is_traditional=True, name="KNN"),
		kfold_id=2,
		num_splits=5,
		traditional_feature_selection="raw",
	)
	assert received is not None
	assert received["kfold_id"] == 2
	assert received["num_splits"] == 5


def test_traditional_get_data_forwards_standardize_s1(monkeypatch):
	"""DataPipeline forwards standardize_s1 from traditional_data_parameters to _prepare_traditional."""
	cfg = _make_config()
	cfg["traditional_data_parameters"]["standardize_s1"] = False
	pipeline = DataPipeline(cfg)
	pipeline.set_model_type(ModelType("Complete", "Explicit"))

	received_kwargs = None

	def fake_prepare_traditional(**kwargs):
		nonlocal received_kwargs
		received_kwargs = kwargs
		return "ok"

	monkeypatch.setattr(pipeline, "_prepare_traditional", fake_prepare_traditional)
	pipeline.get_data(
		model=DummyModel(is_traditional=True, name="KNN"),
		kfold_id=0,
		num_splits=2,
		traditional_feature_selection="raw",
	)
	assert received_kwargs is not None
	assert received_kwargs["standardize_s1"] is False


def test_traditional_get_data_defaults_standardize_s1_to_true(monkeypatch):
	"""When standardize_s1 is omitted, DataPipeline defaults it to True."""
	cfg = _make_config()
	del cfg["traditional_data_parameters"]["standardize_s1"]
	pipeline = DataPipeline(cfg)
	pipeline.set_model_type(ModelType("Complete", "Explicit"))

	received_kwargs = None

	def fake_prepare_traditional(**kwargs):
		nonlocal received_kwargs
		received_kwargs = kwargs
		return "ok"

	monkeypatch.setattr(pipeline, "_prepare_traditional", fake_prepare_traditional)
	pipeline.get_data(
		model=DummyModel(is_traditional=True, name="KNN"),
		kfold_id=0,
		num_splits=2,
		traditional_feature_selection="raw",
	)
	assert received_kwargs is not None
	assert received_kwargs["standardize_s1"] is True


class TestStandardizeRawBehavior:
	"""Unit tests for standardize_raw_features and window_trial_features with standardize_s1 flag."""

	def test_standardize_raw_s1_enabled_produces_s1_and_s2(self):
		X_raw = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]])
		trial_id = np.array(["t1", "t1", "t2", "t2"])
		train_mask = np.array([True, True, True, False])

		out, global_std, trial_std = standardize_raw_features(
			X_raw, trial_id, train_mask, standardize_s1=True
		)
		assert out.shape == (4, 4)
		assert trial_std is not None
		assert global_std is not None

		s1_expected = (
			TrialAwareStandardizer().fit(X_raw, trial_id, train_mask).transform(X_raw, trial_id)
		)
		s2_expected = GlobalStandardizer().fit(X_raw[train_mask]).transform(X_raw)
		np.testing.assert_allclose(out[:, :2], s1_expected)
		np.testing.assert_allclose(out[:, 2:], s2_expected)

	def test_standardize_raw_s1_disabled_produces_only_s2(self):
		X_raw = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]])
		trial_id = np.array(["t1", "t1", "t2", "t2"])
		train_mask = np.array([True, True, True, False])

		out, global_std, trial_std = standardize_raw_features(
			X_raw, trial_id, train_mask, standardize_s1=False
		)
		assert out.shape == (4, 2)
		assert trial_std is None
		assert global_std is not None

		s2_expected = GlobalStandardizer().fit(X_raw[train_mask]).transform(X_raw)
		np.testing.assert_allclose(out, s2_expected)

	def test_feature_generation_returns_only_s2_when_standardize_s1_false(self):
		time_start = 0.0
		offset = 0.0
		stride = 1.0
		window_size = 2.0
		n_samples = 100
		combined_baseline = {"t1": np.ones((n_samples, 2))}
		gloc = np.zeros(n_samples)
		trial_column = np.array(["t1"] * n_samples)
		time_column = np.arange(0, n_samples * 0.1, 0.1)
		combined_baseline_names = ["featA", "featB"]

		y_labels, X_raw, base_names, trial_ids = window_trial_features(
			time_start=time_start,
			offset=offset,
			stride=stride,
			window_size=window_size,
			combined_baseline=combined_baseline,
			gloc=gloc,
			trial_column=trial_column,
			time_column=time_column,
			combined_baseline_names=combined_baseline_names,
			baseline_names_v0=combined_baseline_names,
			baseline_v0=combined_baseline,
			feature_groups=[],
		)
		train_mask = np.ones(len(y_labels), dtype=bool)
		X_feat, _, _ = standardize_raw_features(
			X_raw, trial_ids, train_mask, standardize_s1=False
		)
		all_feats = [f"{name}_s2" for name in base_names]

		assert len(all_feats) == X_feat.shape[1]
		assert len(all_feats) > 0
		assert all(f.endswith("_s2") for f in all_feats)
		assert not any(f.endswith("_s1") for f in all_feats)

	def test_feature_generation_returns_s1_and_s2_when_standardize_s1_true(self):
		time_start = 0.0
		offset = 0.0
		stride = 1.0
		window_size = 2.0
		n_samples = 100
		combined_baseline = {"t1": np.ones((n_samples, 2))}
		gloc = np.zeros(n_samples)
		trial_column = np.array(["t1"] * n_samples)
		time_column = np.arange(0, n_samples * 0.1, 0.1)
		combined_baseline_names = ["featA", "featB"]

		y_labels, X_raw, base_names, trial_ids = window_trial_features(
			time_start=time_start,
			offset=offset,
			stride=stride,
			window_size=window_size,
			combined_baseline=combined_baseline,
			gloc=gloc,
			trial_column=trial_column,
			time_column=time_column,
			combined_baseline_names=combined_baseline_names,
			baseline_names_v0=combined_baseline_names,
			baseline_v0=combined_baseline,
			feature_groups=[],
		)
		train_mask = np.ones(len(y_labels), dtype=bool)
		X_feat, _, _ = standardize_raw_features(
			X_raw, trial_ids, train_mask, standardize_s1=True
		)
		all_feats = [f"{name}_s1" for name in base_names] + [f"{name}_s2" for name in base_names]

		assert len(all_feats) == X_feat.shape[1]
		assert any(f.endswith("_s1") for f in all_feats)
		assert any(f.endswith("_s2") for f in all_feats)


def test_traditional_pipeline_does_not_use_knn_impute():
	assert not hasattr(DataPipeline, "_faster_knn_impute")
	assert not hasattr(DataPipeline, "_resolve_traditional_impute_path")
	assert "knn_impute_train_test" not in inspect.getsource(DataPipeline._prepare_traditional)


def test_traditional_preprocessing_artifacts_contain_no_knn_imputer(tmp_path, monkeypatch):
	from src.models.model_factory import ModelFactory

	cfg = _make_config()
	cfg["traditional_data_parameters"]["offset"] = 0.0
	cfg["traditional_data_parameters"]["time_start"] = 0.0
	pipeline = DataPipeline(cfg)
	pipeline.set_model_type(ModelType("noAFE", "Explicit"))
	pipeline.set_random_seed(42)

	n_samples = 60 * 25
	trial_ids = np.repeat(["t1", "t2"], n_samples)
	time_arr = np.tile(np.arange(n_samples, dtype=np.float32) / 25.0, 2)
	y_raw = np.zeros(len(trial_ids), dtype=np.bool_)
	y_raw[35 * 25 : 42 * 25] = True
	y_raw[n_samples + 35 * 25 : n_samples + 42 * 25] = True

	rng = np.random.default_rng(1)
	x_raw = np.column_stack(
		[
			70.0 + rng.normal(size=len(trial_ids)),
			4.0 + 0.2 * rng.normal(size=len(trial_ids)),
			4.0 + 0.2 * rng.normal(size=len(trial_ids)),
		]
	).astype(np.float32)
	feat_names = [
		"HR (bpm) - Equivital",
		"Pupil diameter left [mm] - Tobii",
		"Pupil diameter right [mm] - Tobii",
	]
	v0_names = [f"{name}_v0" for name in feat_names]
	metadata = {
		"trial_id": trial_ids,
		"trial_ints": np.repeat(np.array([1, 2], dtype=np.uint8), n_samples),
		"Time (s)": time_arr,
		"event_validated": np.array(["none"] * len(trial_ids), dtype=str),
		"subject": np.repeat(["01", "01"], n_samples),
		"AFE_indicator": np.zeros((len(trial_ids), 1), dtype=np.bool_),
	}
	features = {"All": list(feat_names), "Phys": list(feat_names), "ECG": [feat_names[0]], "EEG": []}

	monkeypatch.setattr(
		pipeline,
		"_load_base_arrays",
		lambda *a, **kw: (x_raw, y_raw, metadata, features, {}, list(feat_names)),
	)
	monkeypatch.setattr(
		pipeline,
		"_compute_combined_baselines",
		lambda x_in, *_a, **_kw: (
			{"t1": x_in[:n_samples], "t2": x_in[n_samples:]},
			v0_names,
			{"t1": x_in[:n_samples], "t2": x_in[n_samples:]},
			v0_names,
			np.array(["t1", "t2"], dtype=object),
		),
	)
	monkeypatch.setattr(
		dp_mod,
		"knn_impute_train_test",
		lambda *_a, **_kw: pytest.fail("traditional pipeline must never call knn_impute_train_test"),
	)

	artifact_path = tmp_path / "preprocessing_artifacts.json"
	pipeline.get_data(
		model=ModelFactory.create_model("KNN"),
		kfold_id=0,
		num_splits=2,
		traditional_feature_selection="raw",
		save_preprocessing_artifacts_path=str(artifact_path),
	)

	with open(artifact_path) as f:
		artifacts = json.load(f)

	assert "knn_imputer" not in artifacts
	assert "s1_pooled_mean" in artifacts
	assert "s2_global_mean" in artifacts
	assert "active_feature_names" in artifacts


def test_get_data_forwards_traditional_horizons(monkeypatch):
	pipeline = DataPipeline(_make_config())
	pipeline.set_model_type(ModelType("Complete", "Explicit"))
	captured = []
	monkeypatch.setattr(
		pipeline,
		"_prepare_traditional",
		lambda **kwargs: (captured.append(kwargs), "temporal-ok")[1],
	)

	pipeline.get_data(
		model=DummyModel(is_traditional=True, name="RF"),
		kfold_id=0,
		num_splits=5,
		traditional_feature_selection="raw",
		horizons={0: 0, 2: 50},
	)

	assert captured[0]["horizons"] == {0: 0, 2: 50}


def test_get_data_forwards_advanced_horizons(monkeypatch):
	pipeline = DataPipeline(_make_config())
	pipeline.set_model_type(ModelType("Complete", "Explicit"))
	captured = []
	monkeypatch.setattr(
		pipeline,
		"_prepare_advanced",
		lambda **kwargs: (captured.append(kwargs), "advanced-ok")[1],
	)

	pipeline.get_data(
		model=DummyModel(is_traditional=False, name="LSTM"),
		kfold_id=0,
		num_splits=5,
		horizons={0: 0, 1.5: 37},
	)

	assert captured[0]["horizons"] == {0: 0, 1.5: 37}


def test_window_labels_matches_window_trial_features():
	data_rate, seconds = 25, 60
	n = data_rate * seconds
	trial_ids = ["01-01", "01-02"]
	trial_column = np.repeat(trial_ids, n)
	time_column = np.tile(np.arange(n) / data_rate, len(trial_ids))
	rng = np.random.default_rng(0)
	combined_baseline = {trial_id: rng.normal(size=(n, 3)) for trial_id in trial_ids}
	gloc = np.zeros(n * len(trial_ids))
	gloc[40 * data_rate : 45 * data_rate] = 1
	gloc[n + 30 * data_rate : n + 33 * data_rate] = 1
	shifted = shift_labels_by_samples(gloc, trial_column, 2 * data_rate)

	for labels in (gloc, shifted):
		expected, _, _, _ = window_trial_features(
			0.0,
			0.0,
			0.25,
			12.5,
			combined_baseline,
			labels,
			trial_column,
			time_column,
			["a", "b", "c"],
			["a", "b", "c"],
			combined_baseline,
			[],
		)
		actual = window_labels(0.0, 0.0, 0.25, 12.5, labels, trial_column, time_column)
		np.testing.assert_array_equal(actual, expected)

	assert not np.array_equal(
		window_labels(0.0, 0.0, 0.25, 12.5, gloc, trial_column, time_column),
		window_labels(0.0, 0.0, 0.25, 12.5, shifted, trial_column, time_column),
	)


def test_get_feature_names_stateless_and_warnings():
    assert len(RAW_EEG_CHANNELS) == 32
    assert ModelType("Complete", "Explicit") in FEATURE_GROUPS_BY_MODEL_TYPE
    assert ModelType("noAFE", "Implicit") in FEATURE_GROUPS_BY_MODEL_TYPE

    explicit_complete = ModelType("Complete", "Explicit")
    implicit_no_afe = ModelType("noAFE", "Implicit")
    explicit_afe = ModelType("AFE", "Explicit")

    assert get_feature_names("G", explicit_complete) == ["magnitude - Centrifuge"]
    assert get_feature_names("strain", explicit_complete) == ["Strain [0/1]"]
    assert get_feature_names("demographics", explicit_complete) == list(DEMOGRAPHIC_NAMES)

    for group in ("G", "strain", "demographics"):
        with pytest.warns(UserWarning):
            assert get_feature_names(group, implicit_no_afe) == []

    raw_afe = get_feature_names("rawEEG", explicit_afe)
    raw_no_afe = get_feature_names("rawEEG", implicit_no_afe)
    raw_complete = get_feature_names("rawEEG", explicit_complete)
    assert len(raw_complete) == 11
    assert len(raw_afe) == 15
    assert len(raw_no_afe) == 32
    assert set(raw_no_afe) == {f"{ch} - EEG" for ch in RAW_EEG_CHANNELS}

    proc_afe = get_feature_names("processedEEG", explicit_afe)
    assert len(proc_afe) == 15 * 4
    assert proc_afe[:4] == [
        "Fz_delta - EEG",
        "Fz_theta - EEG",
        "Fz_alpha - EEG",
        "Fz_beta - EEG",
    ]

    with pytest.raises(ValueError, match="Unknown feature group"):
        get_feature_names("nonexistent_group", explicit_complete)


def test_apply_feature_processing_demographics_single_subject(tmp_path):
    n_cols = len(DEMOGRAPHIC_SOURCE_COLUMNS)
    # Build 2-participant CSV ("01" row 0, "02" row 1) with float64 values to check float32 precision
    row_01 = [float(i + 1) + 0.123456789 for i in range(n_cols)]
    row_02 = [float(i + 101) + 0.987654321 for i in range(n_cols)]
    # Make column 0 an int-like value (Gender code) to verify mixed dtype handling
    row_01[0] = 1
    row_02[0] = 0

    csv_path = tmp_path / "GLOC_Effectiveness_Final.csv"
    # DEMOGRAPHIC_SOURCE_COLUMNS contains duplicate "thigh avg", which read_csv deduplicates
    # to "thigh avg.1"; re-read the CSV with the same float32 cast for expected values.
    pd.DataFrame([row_01, row_02], columns=DEMOGRAPHIC_SOURCE_COLUMNS).to_csv(csv_path, index=False)

    expected_df = pd.read_csv(csv_path)
    float64_cols = expected_df.select_dtypes(include="float64").columns
    if len(float64_cols) > 0:
        expected_df = expected_df.astype({col: "float32" for col in float64_cols})
    expected_02 = expected_df[DEMOGRAPHIC_SOURCE_COLUMNS].iloc[1].to_numpy()
    expected_01 = expected_df[DEMOGRAPHIC_SOURCE_COLUMNS].iloc[0].to_numpy()

    # Non-contiguous, non-zero-based index simulating analysis_type 0/1 subsetting without reset_index
    subset_df = pd.DataFrame(
        {"subject": ["02", "02", "02"], "signal": [10.0, 20.0, 30.0]},
        index=[10, 15, 22],
    )
    out = apply_feature_processing(subset_df, ["demographics"], {"demographic": str(csv_path)})

    assert list(out.index) == [10, 15, 22]
    assert len(out) == 3
    assert out[DEMOGRAPHIC_NAMES].isna().sum().sum() == 0
    for row_idx in range(3):
        np.testing.assert_allclose(out[DEMOGRAPHIC_NAMES].iloc[row_idx].to_numpy(), expected_02)

    # Also verify out-of-order interleaved subjects map by subject key rather than position
    interleaved_df = pd.DataFrame(
        {"subject": ["02", "01", "02"], "signal": [1.0, 2.0, 3.0]},
        index=[5, 8, 12],
    )
    out_interleaved = apply_feature_processing(
        interleaved_df, ["demographics"], {"demographic": str(csv_path)}
    )
    np.testing.assert_allclose(out_interleaved[DEMOGRAPHIC_NAMES].iloc[0].to_numpy(), expected_02)
    np.testing.assert_allclose(out_interleaved[DEMOGRAPHIC_NAMES].iloc[1].to_numpy(), expected_01)
    np.testing.assert_allclose(out_interleaved[DEMOGRAPHIC_NAMES].iloc[2].to_numpy(), expected_02)


def test_apply_feature_processing_transforms_and_strain_rules():
    df = pd.DataFrame(
        {
            "trial_id": ["01-01", "01-01", "01-01", "01-01", "01-02", "01-02"],
            "Pupil diameter left [mm] - Tobii": [4.0, 4.5, 5.0, 4.2, 3.0, 3.5],
            "Pupil diameter right [mm] - Tobii": [3.5, 4.0, 4.0, 4.2, 2.5, 3.0],
            "magnitude - Centrifuge": [np.nan, 2.0, 3.0, 1.2, np.nan, 1.5],
            "Correct - Cog": ["correct", "no response", "incorrect", "NO VALUE", "correct", "incorrect"],
            "event": ["none", "strain during GOR", "none", "none", "none", "none"],
            "event_validated": ["none", "none", "none", "end GOR", "none", "none"],
        },
        index=[100, 101, 102, 103, 200, 201],
    )

    with pytest.warns(UserWarning, match="Cognitive data"):
        out = apply_feature_processing(
            df.copy(),
            ["eyetracking", "G", "cognitive", "strain"],
            {"main": "data_reduced.csv"},
        )

    np.testing.assert_allclose(out["Pupil Difference [mm]"].to_numpy(), [0.5, 0.5, 1.0, 0.0, 0.5, 0.5])
    np.testing.assert_allclose(out["magnitude - Centrifuge"].to_numpy(), [1.2, 2.0, 3.0, 1.2, 1.2, 1.5])
    np.testing.assert_allclose(
        out["Correct - Cog"].to_numpy(), [1.0, 0.0, -1.0, np.nan, 1.0, -1.0], equal_nan=True
    )
    np.testing.assert_allclose(out["Strain [0/1]"].to_numpy(), [0.0, 1.0, 1.0, 0.0, 0.0, 0.0])


def test_compute_baselines_v0_to_v8_div_and_sub_math():
    trial_column = np.array(["t2", "t2", "t2", "t2", "t1", "t1", "t1", "t1"])
    time_column = np.array([0.0, 1.0, 2.0, 3.0, 0.0, 1.0, 2.0, 3.0], dtype=np.float32)
    event_validated = np.array(["none"] * 8)
    subject_column = np.array(["02", "02", "02", "02", "01", "01", "01", "01"])

    all_features = [
        "HR (bpm) - Equivital",
        "Fz_delta - EEG",
        "Fz_theta - EEG",
        "Fz_alpha - EEG",
        "Fz_beta - EEG",
        "ZeroCol",
    ]
    phys_features = ["HR (bpm) - Equivital", "ZeroCol"]
    ecg_features = ["HR (bpm) - Equivital"]
    eeg_features = ["Fz_delta - EEG", "Fz_theta - EEG", "Fz_alpha - EEG", "Fz_beta - EEG"]

    all_data = np.array(
        [
            # t2 (subject 02)
            [60.0, 4.0, 6.0, 10.0, 8.0, 0.0],
            [80.0, 8.0, 12.0, 20.0, 16.0, 0.0],
            [100.0, 12.0, 18.0, 30.0, 24.0, 5.0],
            [120.0, 16.0, 24.0, 40.0, 32.0, 10.0],
            # t1 (subject 01)
            [50.0, 2.0, 3.0, 5.0, 4.0, 1.0],
            [70.0, 4.0, 6.0, 10.0, 8.0, 3.0],
            [90.0, 6.0, 9.0, 15.0, 12.0, 5.0],
            [110.0, 8.0, 12.0, 20.0, 16.0, 7.0],
        ],
        dtype=np.float64,
    )

    data_by_features = {
        "All": all_data,
        "Phys": all_data[:, [0, 5]],
        "ECG": all_data[:, [0]],
        "EEG": all_data[:, [1, 2, 3, 4]],
    }
    features = {
        "All": all_features,
        "Phys": phys_features,
        "ECG": ecg_features,
        "EEG": eeg_features,
    }

    seated_rhr = pd.Series([60.0, np.nan], index=["01", "02"])
    eeg_baseline_data = {
        "delta": pd.DataFrame({"F3": [99.0, 99.0], "Fz": [2.0, 4.0]}, index=["01", "02"]),
        "theta": pd.DataFrame({"F3": [99.0, 99.0], "Fz": [3.0, 0.0]}, index=["01", "02"]),
        "alpha": pd.DataFrame({"F3": [99.0, 99.0], "Fz": [5.0, 2.0]}, index=["01", "02"]),
        "beta": pd.DataFrame({"F3": [99.0, 99.0], "Fz": [4.0, 8.0]}, index=["01", "02"]),
    }

    methods = ["v0", "v1", "v2", "v5", "v6", "v7", "v8"]
    combined, combined_names, baseline_v0, baseline_names_v0, trial_order = compute_baselines(
        methods,
        trial_column=trial_column,
        time_column=time_column,
        event_validated_column=event_validated,
        subject_column=subject_column,
        data_by_features=data_by_features,
        features=features,
        baseline_window=2.0,
        model_type=ModelType("noAFE", "Explicit"),
        participant_seated_rhr=seated_rhr,
        eeg_baseline_data=eeg_baseline_data,
    )

    assert list(trial_order) == ["t2", "t1"]
    assert baseline_names_v0 == [f"{name}_v0" for name in all_features]
    np.testing.assert_allclose(baseline_v0["t2"], all_data[:4])
    np.testing.assert_allclose(baseline_v0["t1"], all_data[4:])

    expected_widths = [6, 2, 2, 1, 1, 4, 4]
    assert len(combined_names) == sum(w * 3 for w in expected_widths)
    assert combined["t2"].dtype == np.float32
    assert combined["t1"].dtype == np.float32
    assert combined["t2"].shape == (4, len(combined_names))

    # Build expected base blocks per trial
    t_grid = np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float32)

    def _check_block(trial_key, col_offset, expected_base):
        width = expected_base.shape[1]
        d1 = np.gradient(expected_base, t_grid, axis=0)
        d2 = np.gradient(d1, t_grid, axis=0)
        actual = combined[trial_key]
        np.testing.assert_allclose(actual[:, col_offset : col_offset + width], expected_base.astype(np.float32), rtol=1e-6)
        np.testing.assert_allclose(actual[:, col_offset + width : col_offset + 2 * width], d1.astype(np.float32), rtol=1e-6)
        np.testing.assert_allclose(actual[:, col_offset + 2 * width : col_offset + 3 * width], d2.astype(np.float32), rtol=1e-6)
        return col_offset + 3 * width

    # Trial t2 checks (v1 ZeroCol 0->1, v5 NaN->1, v6 NaN->0, v7/v8 theta=0->0)
    off = 0
    off = _check_block("t2", off, all_data[:4])
    off = _check_block("t2", off, np.column_stack([all_data[:4, 0] / 70.0, all_data[:4, 5] / 1.0]))
    off = _check_block("t2", off, np.column_stack([all_data[:4, 0] - 70.0, all_data[:4, 5] - 0.0]))
    off = _check_block("t2", off, all_data[:4, [0]] / 1.0)
    off = _check_block("t2", off, all_data[:4, [0]] - 0.0)
    off = _check_block(
        "t2",
        off,
        np.column_stack(
            [
                all_data[:4, 1] / 4.0,
                np.zeros(4),
                all_data[:4, 3] / 2.0,
                all_data[:4, 4] / 8.0,
            ]
        ),
    )
    off = _check_block(
        "t2",
        off,
        np.column_stack(
            [
                all_data[:4, 1] - 4.0,
                np.zeros(4),
                all_data[:4, 3] - 2.0,
                all_data[:4, 4] - 8.0,
            ]
        ),
    )
    assert off == combined["t2"].shape[1]

    # Trial t1 checks
    off = 0
    off = _check_block("t1", off, all_data[4:])
    off = _check_block("t1", off, np.column_stack([all_data[4:, 0] / 60.0, all_data[4:, 5] / 2.0]))
    off = _check_block("t1", off, np.column_stack([all_data[4:, 0] - 60.0, all_data[4:, 5] - 2.0]))
    off = _check_block("t1", off, all_data[4:, [0]] / 60.0)
    off = _check_block("t1", off, all_data[4:, [0]] - 60.0)
    off = _check_block(
        "t1",
        off,
        np.column_stack(
            [
                all_data[4:, 1] / 2.0,
                all_data[4:, 2] / 3.0,
                all_data[4:, 3] / 5.0,
                all_data[4:, 4] / 4.0,
            ]
        ),
    )
    off = _check_block(
        "t1",
        off,
        np.column_stack(
            [
                all_data[4:, 1] - 2.0,
                all_data[4:, 2] - 3.0,
                all_data[4:, 3] - 5.0,
                all_data[4:, 4] - 4.0,
            ]
        ),
    )

    # Verify AFE model_type skips v7/v8 even when requested
    _, names_afe, _, _, _ = compute_baselines(
        ["v0", "v7", "v8"],
        trial_column=trial_column,
        time_column=time_column,
        event_validated_column=event_validated,
        subject_column=subject_column,
        data_by_features=data_by_features,
        features=features,
        baseline_window=2.0,
        model_type=ModelType("AFE", "Explicit"),
        participant_seated_rhr=seated_rhr,
        eeg_baseline_data=eeg_baseline_data,
    )
    assert all("_v0" in n for n in names_afe)


def test_compute_baselines_v3_and_v4_ror_and_fallback():
    # Trial ror_t has begin ROR at time=3.0; baseline_window=1.5 -> period1 [0,1], period2 [2]
    # Trial no_ror_t has no begin ROR -> v4 preserves legacy '/' fallback
    trial_column = np.array(["ror_t"] * 5 + ["no_ror_t"] * 5)
    time_column = np.array([0.0, 1.0, 2.0, 3.0, 4.0] * 2, dtype=np.float32)
    event_validated = np.array(["none", "none", "none", "begin ROR", "none"] + ["none"] * 5)
    subject_column = np.array(["01"] * 10)
    phys = np.array([[2.0], [4.0], [10.0], [20.0], [30.0], [2.0], [4.0], [6.0], [8.0], [10.0]])

    combined, _, _, _, _ = compute_baselines(
        ["v3", "v4"],
        trial_column=trial_column,
        time_column=time_column,
        event_validated_column=event_validated,
        subject_column=subject_column,
        data_by_features={"All": phys, "Phys": phys, "ECG": phys, "EEG": phys[:, :0]},
        features={"All": ["f"], "Phys": ["f"], "ECG": ["f"], "EEG": []},
        baseline_window=1.5,
        model_type=ModelType("Complete", "Explicit"),
    )

    # period1_mean = (2+4)/2 = 3.0; for ror_t: time_ROR=3.0, window2=(1.5 < t < 3.0)->t=2.0->mean=10.0
    # split at time_ROR - baseline_window = 1.5 -> first=[0,1], second=[2,3,4]
    expected_v3_ror = np.array([2.0 / 3.0, 4.0 / 3.0, 10.0 / 10.0, 20.0 / 10.0, 30.0 / 10.0], dtype=np.float32)
    expected_v4_ror = np.array([2.0 - 3.0, 4.0 - 3.0, 10.0 - 10.0, 20.0 - 10.0, 30.0 - 10.0], dtype=np.float32)
    expected_no_ror_div = np.array([2.0, 4.0, 6.0, 8.0, 10.0], dtype=np.float32) / 3.0

    np.testing.assert_allclose(combined["ror_t"][:, 0], expected_v3_ror, rtol=1e-5)
    np.testing.assert_allclose(combined["ror_t"][:, 3], expected_v4_ror, rtol=1e-5)
    np.testing.assert_allclose(combined["no_ror_t"][:, 0], expected_no_ror_div, rtol=1e-5)
    # Legacy v4 non-ROR else branch uses '/' as well
    np.testing.assert_allclose(combined["no_ror_t"][:, 3], expected_no_ror_div, rtol=1e-5)


def test_traditional_single_pass_windowing_alignment_and_horizons(monkeypatch):
    from itertools import islice
    from sklearn.model_selection import StratifiedKFold
    from src.models.model_factory import ModelFactory

    cfg = _make_config()
    cfg["traditional_data_parameters"]["offset"] = 0.0
    cfg["traditional_data_parameters"]["time_start"] = 0.0
    cfg["traditional_data_parameters"]["data_rate"] = 25
    cfg["traditional_data_parameters"]["backstep"] = 0
    cfg["traditional_data_parameters"]["standardize_s1"] = True

    pipeline = DataPipeline(cfg)
    pipeline.set_model_type(ModelType("Complete", "Explicit"))
    pipeline.set_random_seed(42)

    data_rate = 25
    n_per_trial = 60 * data_rate
    t_grid = np.arange(n_per_trial, dtype=np.float32) / float(data_rate)
    trial_ids = np.repeat(["01-01", "01-02"], n_per_trial)
    time_arr = np.tile(t_grid, 2)

    rng = np.random.default_rng(7)
    x_raw = np.column_stack(
        [
            70.0 + 5.0 * rng.normal(size=2 * n_per_trial),
            16.0 + 2.0 * rng.normal(size=2 * n_per_trial),
            4.0 + 0.3 * rng.normal(size=2 * n_per_trial),
            4.0 + 0.3 * rng.normal(size=2 * n_per_trial),
        ]
    ).astype(np.float32)
    # Inject >15s contiguous NaN spans in BR so multiple windows in both trials become all-NaN and drop.
    x_raw[(10 * data_rate) : (30 * data_rate), 1] = np.nan
    x_raw[n_per_trial + (25 * data_rate) : n_per_trial + (45 * data_rate), 1] = np.nan

    y_raw = np.zeros(2 * n_per_trial, dtype=np.bool_)
    y_raw[45 * data_rate : 50 * data_rate] = True
    y_raw[n_per_trial + 42 * data_rate : n_per_trial + 48 * data_rate] = True

    afe_arr = np.zeros((2 * n_per_trial, 1), dtype=np.bool_)
    afe_arr[n_per_trial:, 0] = True

    metadata = {
        "trial_id": trial_ids,
        "trial_ints": np.repeat(np.array([1, 2], dtype=np.uint8), n_per_trial),
        "Time (s)": time_arr,
        "event_validated": np.array(["none"] * len(trial_ids), dtype=str),
        "subject": np.repeat(["01", "01"], n_per_trial),
        "AFE_indicator": afe_arr,
    }
    feat_names = [
        "HR (bpm) - Equivital",
        "BR (rpm) - Equivital",
        "Pupil diameter left [mm] - Tobii",
        "Pupil diameter right [mm] - Tobii",
    ]
    features = {
        "All": list(feat_names),
        "Phys": list(feat_names),
        "ECG": ["HR (bpm) - Equivital"],
        "EEG": [],
    }
    combined_baseline = {
        "01-01": x_raw[:n_per_trial],
        "01-02": x_raw[n_per_trial:],
    }
    combined_names = [f"{name}_v0" for name in feat_names]

    monkeypatch.setattr(
        pipeline,
        "_load_base_arrays",
        lambda *a, **kw: (x_raw, y_raw, metadata, features, {}, list(feat_names)),
    )
    monkeypatch.setattr(
        pipeline,
        "_compute_combined_baselines",
        lambda *_a, **_kw: (
            combined_baseline,
            combined_names,
            combined_baseline,
            combined_names,
            np.array(["01-01", "01-02"], dtype=object),
        ),
    )

    model = ModelFactory.create_model("KNN")
    horizons = {0: 0, 2: 50}
    X_train, X_test, y_train, y_test, feature_names = pipeline.get_data(
        model=model,
        kfold_id=0,
        num_splits=2,
        traditional_feature_selection="raw",
        return_feature_names=True,
        horizons=horizons,
    )

    # Verify NaN rows were dropped, outputs are finite, and row counts match across horizons
    assert X_train.shape[0] + X_test.shape[0] < 360
    assert np.isfinite(X_train).all()
    assert np.isfinite(X_test).all()
    assert set(y_train.keys()) == {0, 2}
    assert set(y_test.keys()) == {0, 2}
    for h in horizons:
        assert len(y_train[h]) == X_train.shape[0]
        assert len(y_test[h]) == X_test.shape[0]
    assert not np.array_equal(y_train[0], y_train[2]) or not np.array_equal(y_test[0], y_test[2])

    # Verify s1/s2 suffix order and trailing AFE_indicator_windowed
    assert feature_names[-1] == "AFE_indicator_windowed"
    non_afe_names = feature_names[:-1]
    mid = len(non_afe_names) // 2
    assert all(name.endswith("_s1") for name in non_afe_names[:mid])
    assert all(name.endswith("_s2") for name in non_afe_names[mid:])
    assert len(feature_names) == X_train.shape[1] == X_test.shape[1]

    # Independent verification of single-pass windowing -> StratifiedKFold -> standardize -> NaN drop -> horizons
    y_win, x_win_raw, base_names, trial_id_per_row = window_trial_features(
        0.0,
        0.0,
        0.25,
        15.0,
        combined_baseline,
        y_raw,
        trial_ids,
        time_arr,
        combined_names,
        combined_names,
        combined_baseline,
        FEATURE_GROUPS_BY_MODEL_TYPE[ModelType("Complete", "Explicit")],
    )
    skf = StratifiedKFold(n_splits=2, shuffle=True, random_state=42)
    train_idx_pre, _ = next(islice(skf.split(y_win, y_win.ravel()), 0, 1))
    train_mask_pre = np.zeros(y_win.shape[0], dtype=bool)
    train_mask_pre[train_idx_pre] = True

    x_std, _, _ = standardize_raw_features(x_win_raw, trial_id_per_row, train_mask_pre, True)
    x_std = x_std.astype(np.float32)
    afe_win = window_labels(0.0, 0.0, 0.25, 15.0, afe_arr[:, 0], trial_ids, time_arr).reshape(-1, 1)
    x_full = np.hstack([x_std, afe_win])
    full_names = [f"{n}_s1" for n in base_names] + [f"{n}_s2" for n in base_names] + [
        "AFE_indicator_windowed"
    ]
    x_clean, _, kept_names, keep_rows = drop_nan_columns_and_rows(x_full, y_win, full_names)
    train_mask_post = train_mask_pre[keep_rows]
    train_idx = np.where(train_mask_post)[0]
    test_idx = np.where(~train_mask_post)[0]

    assert kept_names == feature_names
    np.testing.assert_allclose(X_train, x_clean[train_idx])
    np.testing.assert_allclose(X_test, x_clean[test_idx])

    for h, n_samples in horizons.items():
        shifted = shift_labels_by_samples(y_raw, trial_ids, n_samples)
        y_h = np.ravel(window_labels(0.0, 0.0, 0.25, 15.0, shifted, trial_ids, time_arr)[keep_rows])
        np.testing.assert_array_equal(y_train[h], y_h[train_idx])
        np.testing.assert_array_equal(y_test[h], y_h[test_idx])


def test_traditional_standardize_s1_false_drops_s1_columns(monkeypatch):
    from src.models.model_factory import ModelFactory

    cfg = _make_config()
    cfg["traditional_data_parameters"]["offset"] = 0.0
    cfg["traditional_data_parameters"]["time_start"] = 0.0
    cfg["traditional_data_parameters"]["standardize_s1"] = False

    pipeline = DataPipeline(cfg)
    pipeline.set_model_type(ModelType("noAFE", "Explicit"))
    pipeline.set_random_seed(42)

    data_rate = 25
    n_per_trial = 60 * data_rate
    t_grid = np.arange(n_per_trial, dtype=np.float32) / float(data_rate)
    trial_ids = np.repeat(["01-01", "01-02"], n_per_trial)
    time_arr = np.tile(t_grid, 2)
    rng = np.random.default_rng(11)
    x_raw = np.column_stack(
        [
            70.0 + 5.0 * rng.normal(size=2 * n_per_trial),
            4.0 + 0.3 * rng.normal(size=2 * n_per_trial),
            4.0 + 0.3 * rng.normal(size=2 * n_per_trial),
        ]
    ).astype(np.float32)
    y_raw = np.zeros(2 * n_per_trial, dtype=np.bool_)
    y_raw[35 * data_rate : 42 * data_rate] = True
    y_raw[n_per_trial + 35 * data_rate : n_per_trial + 42 * data_rate] = True

    metadata = {
        "trial_id": trial_ids,
        "trial_ints": np.repeat(np.array([1, 2], dtype=np.uint8), n_per_trial),
        "Time (s)": time_arr,
        "event_validated": np.array(["none"] * len(trial_ids), dtype=str),
        "subject": np.repeat(["01", "01"], n_per_trial),
        "AFE_indicator": np.zeros((len(trial_ids), 1), dtype=np.bool_),
    }
    feat_names = [
        "HR (bpm) - Equivital",
        "Pupil diameter left [mm] - Tobii",
        "Pupil diameter right [mm] - Tobii",
    ]
    features = {"All": list(feat_names), "Phys": list(feat_names), "ECG": [feat_names[0]], "EEG": []}
    combined_baseline = {"01-01": x_raw[:n_per_trial], "01-02": x_raw[n_per_trial:]}
    combined_names = [f"{name}_v0" for name in feat_names]

    monkeypatch.setattr(
        pipeline,
        "_load_base_arrays",
        lambda *a, **kw: (x_raw, y_raw, metadata, features, {}, list(feat_names)),
    )
    monkeypatch.setattr(
        pipeline,
        "_compute_combined_baselines",
        lambda *_a, **_kw: (
            combined_baseline,
            combined_names,
            combined_baseline,
            combined_names,
            np.array(["01-01", "01-02"], dtype=object),
        ),
    )

    X_train, X_test, y_train, y_test, feature_names = pipeline.get_data(
        model=ModelFactory.create_model("KNN"),
        kfold_id=0,
        num_splits=2,
        traditional_feature_selection="raw",
        return_feature_names=True,
    )

    assert len(feature_names) == X_train.shape[1] == X_test.shape[1]
    assert len(feature_names) > 0
    assert all(f.endswith("_s2") for f in feature_names)
    assert not any(f.endswith("_s1") for f in feature_names)


def test_load_data_uses_config_main_data_file(tmp_path):
    custom_name = "custom_subset_trials.csv"
    csv_path = tmp_path / custom_name
    pd.DataFrame(
        {
            "trial_id": ["01-01", "01-01", "01-02"],
            "Time (s)": [0.0, 0.04, 0.0],
            "event_validated": ["none", "GLOC", "none"],
            "condition": ["N", "N", "AFE"],
            "HR (bpm) - Equivital": [70.0, 71.0, 72.0],
        }
    ).to_csv(csv_path, index=False)

    cfg = _make_config()
    cfg["data_path"] = str(tmp_path)
    cfg["main_data_file"] = custom_name

    pipeline = DataPipeline(cfg)
    locations = pipeline._get_data_locations()
    assert locations["main"] == str(csv_path)

    loaded = pipeline._load_data({**locations, "eeg_list": []})
    assert list(loaded["subject"]) == ["01", "01", "01"]
    assert list(loaded["trial"]) == ["01", "01", "02"]
    assert list(loaded["AFE_indicator"]) == [0, 0, 1]
    assert (tmp_path / "custom_subset_trials.pkl").is_file()

    cfg_default = _make_config()
    cfg_default["data_path"] = str(tmp_path)
    default_locations = DataPipeline(cfg_default)._get_data_locations()
    assert default_locations["main"] == str(
        tmp_path / "all_trials_25_hz_stacked_null_str_filled.csv"
    )


def test_traditional_afe_indicator_windowed_uses_feature_window_not_offset(monkeypatch):
    from itertools import islice
    from sklearn.model_selection import StratifiedKFold
    from src.Data_Pipeline.data_pipeline import iter_trial_windows
    from src.models.model_factory import ModelFactory

    cfg = _make_config()
    cfg["traditional_data_parameters"]["offset"] = 5.0
    cfg["traditional_data_parameters"]["time_start"] = 0.0
    cfg["traditional_data_parameters"]["data_rate"] = 25
    cfg["traditional_data_parameters"]["backstep"] = 0
    cfg["traditional_data_parameters"]["standardize_s1"] = False

    pipeline = DataPipeline(cfg)
    pipeline.set_model_type(ModelType("Complete", "Explicit"))
    pipeline.set_random_seed(42)

    data_rate = 25
    n_per_trial = 60 * data_rate
    t_grid = np.arange(n_per_trial, dtype=np.float32) / float(data_rate)
    trial_ids = np.repeat(["01-01", "01-02"], n_per_trial)
    time_arr = np.tile(t_grid, 2)

    rng = np.random.default_rng(19)
    x_raw = np.column_stack(
        [
            70.0 + 5.0 * rng.normal(size=2 * n_per_trial),
            4.0 + 0.3 * rng.normal(size=2 * n_per_trial),
            4.0 + 0.3 * rng.normal(size=2 * n_per_trial),
        ]
    ).astype(np.float32)
    y_raw = np.zeros(2 * n_per_trial, dtype=np.bool_)
    y_raw[40 * data_rate : 45 * data_rate] = True
    y_raw[n_per_trial + 40 * data_rate : n_per_trial + 45 * data_rate] = True

    # Mid-trial AFE transition in 01-01 at t=35.0s; 01-02 remains AFE=0.
    # With window_size=15.0 and offset=5.0, windows with t in (15.0, 20.0] have
    # feature window [t, t+15) strictly before 35.0s (AFE=0) while gloc window
    # [t+5, t+20) overlaps >=35.0s (AFE=1).
    afe_arr = np.zeros((2 * n_per_trial, 1), dtype=np.bool_)
    afe_arr[35 * data_rate : n_per_trial, 0] = True

    metadata = {
        "trial_id": trial_ids,
        "trial_ints": np.repeat(np.array([1, 2], dtype=np.uint8), n_per_trial),
        "Time (s)": time_arr,
        "event_validated": np.array(["none"] * len(trial_ids), dtype=str),
        "subject": np.repeat(["01", "01"], n_per_trial),
        "AFE_indicator": afe_arr,
    }
    feat_names = [
        "HR (bpm) - Equivital",
        "Pupil diameter left [mm] - Tobii",
        "Pupil diameter right [mm] - Tobii",
    ]
    features = {"All": list(feat_names), "Phys": list(feat_names), "ECG": [feat_names[0]], "EEG": []}
    combined_baseline = {"01-01": x_raw[:n_per_trial], "01-02": x_raw[n_per_trial:]}
    combined_names = [f"{name}_v0" for name in feat_names]

    monkeypatch.setattr(
        pipeline,
        "_load_base_arrays",
        lambda *a, **kw: (x_raw, y_raw, metadata, features, {}, list(feat_names)),
    )
    monkeypatch.setattr(
        pipeline,
        "_compute_combined_baselines",
        lambda *_a, **_kw: (
            combined_baseline,
            combined_names,
            combined_baseline,
            combined_names,
            np.array(["01-01", "01-02"], dtype=object),
        ),
    )

    X_train, X_test, _, _, feature_names = pipeline.get_data(
        model=ModelFactory.create_model("KNN"),
        kfold_id=0,
        num_splits=2,
        traditional_feature_selection="raw",
        return_feature_names=True,
    )

    afe_col = feature_names.index("AFE_indicator_windowed")

    expected_afe_blocks = []
    for tid in ("01-01", "01-02"):
        mask = trial_ids == tid
        feat_masks, _ = iter_trial_windows(time_arr[mask], 0.0, 0.25, 15.0, 5.0)
        trial_afe = afe_arr[mask, 0]
        expected_afe_blocks.extend(float(np.nanmax(trial_afe[fm])) for fm in feat_masks)
    expected_afe = np.array(expected_afe_blocks, dtype=np.float32)

    y_win = window_labels(0.0, 5.0, 0.25, 15.0, y_raw, trial_ids, time_arr)
    skf = StratifiedKFold(n_splits=2, shuffle=True, random_state=42)
    train_idx, test_idx = next(islice(skf.split(y_win, y_win.ravel()), 0, 1))

    np.testing.assert_array_equal(X_train[:, afe_col], expected_afe[train_idx])
    np.testing.assert_array_equal(X_test[:, afe_col], expected_afe[test_idx])


