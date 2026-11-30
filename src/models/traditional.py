import copy
from typing import Any, Dict, Optional

import joblib
import numpy as np
import torch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from skopt.space import Categorical, Integer, Real

from .base import BaseModel


def _build_xgb_estimator(model_hyperparameters: Optional[Dict[str, Any]]) -> Any:
	"""Lazily import XGBClassifier so non-XGB runs do not require xgboost."""
	from xgboost import XGBClassifier

	params = {
		"objective": "binary:logistic",
		"eval_metric": "logloss",
		"tree_method": "hist",
		"device": "cuda" if torch.cuda.is_available() else "cpu",
		"n_jobs": -1,
	}
	params.update(model_hyperparameters or {})
	return XGBClassifier(**params)


TRADITIONAL_MODEL_SPECS: Dict[str, Dict[str, Any]] = {
	"LogReg": {
		"estimator_fn": lambda params: LogisticRegression(**(params or {})),
		"data_pipeline_hyperparameters": {
			"baseline_window": 5,
			"window_size": 12.5,
			"stride": 0.25,
			"feature_reduction_type": "lasso",
			"baseline_methods_to_use": ["v0", "v1", "v2", "v5", "v6", "v7", "v8"],
			"imbalance_type": "none",
		},
		"hpo_search_space": {
			"penalty": Categorical(["elasticnet"]),
			"C": Real(0.01, 100, prior="log-uniform"),
			"solver": Categorical(["saga"]),
			"l1_ratio": Real(0.0, 1.0),
		},
	},
	"RF": {
		"estimator_fn": lambda params: RandomForestClassifier(**(params or {})),
		"data_pipeline_hyperparameters": {
			"baseline_window": 18.75,
			"window_size": 7.5,
			"stride": 0.25,
			"feature_reduction_type": "none",
			"baseline_methods_to_use": ["v0", "v1", "v2", "v5", "v6", "v7", "v8"],
			"imbalance_type": "none",
		},
		"hpo_search_space": {
			"n_estimators": Integer(10, 1000),
			"criterion": Categorical(["gini", "entropy", "log_loss"]),
			"max_depth": Integer(3, 100),
			"max_features": Categorical(["sqrt", "log2"]),
			"min_samples_leaf": Integer(1, 4),
			"min_samples_split": Integer(2, 10),
			"min_weight_fraction_leaf": Real(0.0, 0.5),
		},
	},
	"LDA": {
		"estimator_fn": lambda params: LinearDiscriminantAnalysis(**(params or {})),
		"data_pipeline_hyperparameters": {
			"baseline_window": 46.25,
			"window_size": 15,
			"stride": 0.25,
			"feature_reduction_type": "lasso",
			"baseline_methods_to_use": ["v0", "v1", "v2"],
			"imbalance_type": "none",
		},
		"hpo_search_space": [
			{
				"solver": Categorical(["svd"]),
				"tol": Real(1e-10, 1e-2, prior="log-uniform"),
			},
			{
				"solver": Categorical(["lsqr", "eigen"]),
				"shrinkage": Categorical([0.1, 0.2, 0.4, 0.6, 0.8, 1, "auto"]),
				"tol": Real(1e-10, 1e-2, prior="log-uniform"),
			},
		],
	},
	"SVM": {
		"estimator_fn": lambda params: SVC(**(params or {})),
		"data_pipeline_hyperparameters": {
			"baseline_window": 32.5,
			"window_size": 15,
			"stride": 0.25,
			"feature_reduction_type": "ridge",
			"baseline_methods_to_use": ["v0", "v1", "v2"],
			"imbalance_type": "none",
		},
		"hpo_search_space": [
			{
				"kernel": Categorical(["linear", "rbf", "sigmoid"]),
				"C": Real(0.1, 1000, prior="log-uniform"),
				"gamma": Categorical(["scale", 0.1, 0.01, 0.001, 0.0001]),
				"tol": Real(1e-6, 1e-2, prior="log-uniform"),
			},
			{
				"kernel": Categorical(["poly"]),
				"C": Real(0.1, 1000, prior="log-uniform"),
				"gamma": Categorical(["scale", 0.1, 0.01, 0.001]),
				"degree": Integer(2, 5),
				"tol": Real(1e-6, 1e-2, prior="log-uniform"),
			},
		],
	},
	"EGB": {
		"estimator_fn": lambda params: GradientBoostingClassifier(**(params or {})),
		"data_pipeline_hyperparameters": {
			"baseline_window": 46.25,
			"window_size": 12.5,
			"stride": 0.25,
			"feature_reduction_type": "lasso",
			"baseline_methods_to_use": ["v0", "v1", "v2", "v5", "v6", "v7", "v8"],
			"imbalance_type": "none",
		},
		"hpo_search_space": {
			"n_estimators": Integer(50, 1000),
			"learning_rate": Real(0.01, 1.0, prior="log-uniform"),
			"max_depth": Integer(3, 20),
			"max_features": Categorical(["sqrt", "log2", None]),
			"min_samples_leaf": Integer(1, 4),
			"min_samples_split": Integer(2, 4),
			"loss": Categorical(["log_loss"]),
			"min_weight_fraction_leaf": Real(0.0, 0.5),
		},
	},
	"KNN": {
		"estimator_fn": lambda params: KNeighborsClassifier(**(params or {})),
		"data_pipeline_hyperparameters": {
			"baseline_window": 32.5,
			"window_size": 15,
			"stride": 0.25,
			"feature_reduction_type": "performance",
			"baseline_methods_to_use": ["v0", "v1", "v2"],
			"imbalance_type": "ros",
		},
		"hpo_search_space": {
			"n_neighbors": Integer(3, 30),
			"weights": Categorical(["uniform", "distance"]),
			"algorithm": Categorical(["auto", "brute"]),
			"metric": Categorical(["minkowski"]),
			"p": Integer(1, 2),
		},
	},
	"XGB": {
		"estimator_fn": _build_xgb_estimator,
		"data_pipeline_hyperparameters": {
			"baseline_window": 46.25,
			"window_size": 12.5,
			"stride": 0.25,
			"feature_reduction_type": "ridge",
			"feature_reduction_top_percent": 50,
			"baseline_methods_to_use": ["v0", "v1", "v2", "v5", "v6", "v7", "v8"],
			"imbalance_type": "none",
		},
		"hpo_search_space": {
			"n_estimators": Integer(100, 500),
			"max_depth": Integer(2, 8),
			"learning_rate": Real(0.01, 0.3, prior="log-uniform"),
			"subsample": Real(0.6, 1.0),
			"colsample_bytree": Real(0.6, 1.0),
			"min_child_weight": Integer(1, 10),
		},
	},
}


class TraditionalModel(BaseModel):
	"""Unified wrapper for traditional sklearn/XGBoost classifiers."""

	def __init__(
		self,
		name: str,
		model_hyperparameters: Optional[Dict[str, Any]] = None,
		**_kwargs: Any,
	):
		if name not in TRADITIONAL_MODEL_SPECS:
			raise ValueError(f"Traditional model '{name}' is not supported.")
		self._name = name
		self._spec = TRADITIONAL_MODEL_SPECS[name]
		super().__init__(model_hyperparameters)

	@property
	def is_traditional_model(self) -> bool:
		return True

	@property
	def name(self) -> str:
		return self._name

	@property
	def data_pipeline_hyperparameters(self) -> Dict[str, Any]:
		return copy.deepcopy(self._spec["data_pipeline_hyperparameters"])

	@property
	def hpo_search_space(self) -> Any:
		return self._spec["hpo_search_space"]

	def get_hpo_search_space(self) -> Any:
		return self.hpo_search_space

	def _build_model(self, model_hyperparameters: Optional[Dict[str, Any]]) -> Any:
		return self._spec["estimator_fn"](model_hyperparameters)

	def train(self, X: np.ndarray, y: np.ndarray, params: Optional[Dict[str, Any]] = None) -> None:
		self.model.fit(X, y)

	def predict(self, X: np.ndarray) -> np.ndarray:
		return self.model.predict(X)

	def save_model(self, path: str) -> None:
		joblib.dump(self.model, path)

	def load_model(self, path: str) -> None:
		self.model = joblib.load(path)

	def get_model_parameters(self) -> Dict[str, Any]:
		return self.model.get_params()

	def set_model_parameters(self, model_hyperparameters: Dict[str, Any]) -> None:
		self.model.set_params(**model_hyperparameters)
