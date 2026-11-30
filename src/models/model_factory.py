from functools import partial
from typing import Any, Callable, Dict, Optional

from .advanced import ADVANCED_MODEL_CLASSES
from .base import BaseModel
from .traditional import TRADITIONAL_MODEL_SPECS, TraditionalModel


class ModelFactory:
	MODEL_FACTORIES_BY_NAME: Dict[str, Callable[..., BaseModel]] = {
		**{name: partial(TraditionalModel, name) for name in TRADITIONAL_MODEL_SPECS},
		**ADVANCED_MODEL_CLASSES,
	}

	@classmethod
	def create_model(
		cls,
		model_name: str,
		model_hyperparameters: Optional[Dict[str, Any]] = None,
	) -> BaseModel:
		model_factory = cls.MODEL_FACTORIES_BY_NAME.get(model_name)
		if model_factory is None:
			raise ValueError(f"Model '{model_name}' is not supported.")

		return model_factory(model_hyperparameters)
