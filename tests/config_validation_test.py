from __future__ import annotations

from pathlib import Path

import pytest

from src.config_loader import load_experiment_config
from src.model_type import ModelType
from src.models.advanced import ADVANCED_MODEL_CLASSES
from src.models.model_factory import ModelFactory


CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"
CONFIG_FILES = sorted(CONFIG_DIR.glob("*.yaml"))


def _is_portable_relative_path(path_value: str) -> bool:
	"""Return True if path_value is a non-empty relative path without Windows drive prefixes."""
	if not isinstance(path_value, str) or not path_value.strip():
		return False
	if ":\\" in path_value or ":/" in path_value:
		return False
	return not Path(path_value).is_absolute()


@pytest.mark.parametrize("config_path", CONFIG_FILES, ids=lambda p: p.name)
def test_config_parses_and_satisfies_schema(config_path: Path) -> None:
	"""Validate every shipped config YAML parses cleanly and matches src/ mode schemas."""
	cfg = load_experiment_config(config_path)
	assert isinstance(cfg, dict)

	# No dead top-level or legacy unused keys
	assert "runtime" not in cfg, f"{config_path.name}: dead 'runtime' block should be removed"

	if "data_path" in cfg:
		assert _is_portable_relative_path(cfg["data_path"]), (
			f"{config_path.name}: data_path must be a portable relative path, got {cfg['data_path']!r}"
		)

	if "traditional_data_parameters" in cfg:
		assert isinstance(cfg["traditional_data_parameters"].get("standardize_s1"), bool), (
			f"{config_path.name}: traditional_data_parameters.standardize_s1 must be explicitly set"
		)

	if "advanced_data_parameters" in cfg:
		assert "horizon" in cfg["advanced_data_parameters"], (
			f"{config_path.name}: advanced_data_parameters.horizon must be explicitly set"
		)

	# Check folder path fields for accidental newlines/control characters
	folder_candidates = [
		(cfg.get("cross_validation") or {}).get("save_results_folder"),
		((cfg.get("sensor_ablation") or {}).get("training") or {}).get("save_results_folder"),
		((cfg.get("sensor_ablation") or {}).get("training") or {}).get("median_hyperparameters_folder"),
		((cfg.get("sensor_ablation") or {}).get("review") or {}).get("save_results_folder"),
		(cfg.get("feature_space_review") or {}).get("median_hyperparameters_folder"),
		((cfg.get("temporal_evaluation") or {}).get("training") or {}).get("save_results_folder"),
		((cfg.get("temporal_evaluation") or {}).get("training") or {}).get("median_hyperparameters_folder"),
		((cfg.get("temporal_evaluation") or {}).get("review") or {}).get("save_results_folder"),
		(cfg.get("shap_analysis") or {}).get("save_results_folder"),
		(cfg.get("shap_analysis") or {}).get("save_plots_folder"),
		(cfg.get("shap_analysis") or {}).get("saved_models_folder"),
	]
	for folder in folder_candidates:
		if folder is not None:
			assert isinstance(folder, str) and "\n" not in folder and "\r" not in folder, (
				f"{config_path.name}: invalid folder path {folder!r}"
			)

	# Cross-validation checks
	cv_cfg = cfg.get("cross_validation") or {}
	assert "manual" not in cv_cfg, f"{config_path.name}: unused cross_validation.manual should be removed"
	assert "n_jobs" not in (cv_cfg.get("traditional_hpo") or {}), (
		f"{config_path.name}: dead traditional_hpo.n_jobs should be removed"
	)
	if cv_cfg.get("enabled") is True:
		for key in ("models", "model_type", "random_seed", "num_splits", "save_results_folder"):
			assert key in cv_cfg, f"{config_path.name}: cross_validation.{key} is required"
		assert isinstance(cv_cfg["model_type"], ModelType)
		assert cv_cfg["models"], f"{config_path.name}: cross_validation.models must be non-empty"

		has_advanced = False
		for model_name in cv_cfg["models"]:
			assert model_name in ModelFactory.MODEL_FACTORIES_BY_NAME, (
				f"{config_path.name}: unknown model {model_name!r}"
			)
			if model_name in ADVANCED_MODEL_CLASSES:
				has_advanced = True

		if has_advanced:
			adv_hpo = cv_cfg.get("advanced_hpo")
			assert isinstance(adv_hpo, dict), (
				f"{config_path.name}: cross_validation.advanced_hpo is required for advanced models"
			)
			for key in ("use_sampler", "final_early_stop", "objective_var", "trials"):
				assert key in adv_hpo, f"{config_path.name}: cross_validation.advanced_hpo.{key} is required"

	# Sensor ablation training checks
	sa_cfg = cfg.get("sensor_ablation") or {}
	sa_train = sa_cfg.get("training") or {}
	assert "save_models_folder" not in sa_train, (
		f"{config_path.name}: unused sensor_ablation.training.save_models_folder should be removed"
	)
	if sa_train.get("enabled") is True:
		for key in (
			"manual_ablation",
			"streams",
			"models",
			"num_splits",
			"model_type",
			"median_hyperparameters_folder",
			"save_results_folder",
			"random_seed",
		):
			assert key in sa_train, f"{config_path.name}: sensor_ablation.training.{key} is required"
		assert isinstance(sa_train["model_type"], ModelType)

	# Temporal evaluation consistency checks
	te_cfg = cfg.get("temporal_evaluation") or {}
	te_train = te_cfg.get("training") or {}
	te_review = te_cfg.get("review") or {}
	if te_train.get("enabled") is True and te_review.get("enabled") is True:
		assert te_train.get("save_results_folder") == te_review.get("save_results_folder"), (
			f"{config_path.name}: temporal_evaluation.training and review save_results_folder must match"
		)


def test_test_yaml_models_and_paths_aligned() -> None:
	"""configs/test.yaml should use portable ./data_reduced and consistent models across modes."""
	cfg = load_experiment_config(CONFIG_DIR / "test.yaml")
	assert cfg["data_path"] == "./data_reduced"
	expected_models = ["EGB", "LSTM"]
	assert cfg["cross_validation"]["models"] == expected_models
	assert cfg["sensor_ablation"]["training"]["models"] == expected_models
	assert cfg["sensor_ablation"]["review"]["models"] == expected_models
	assert cfg["feature_space_review"]["models"] == expected_models
	assert cfg["cross_validation"]["save_results_folder"] == "Results/Cross_Validation_TEST"
