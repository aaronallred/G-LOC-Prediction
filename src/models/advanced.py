import math
from typing import Any, Dict, Optional, Type

import numpy as np
import optuna
import torch
import torch.nn as nn

from src.experiment_utils import baseline_down_select
from src.models.base import AdvancedModel


class LSTM(nn.Module):
	"""Pure PyTorch LSTM sequence classification module."""

	def __init__(
		self,
		input_dim: int,
		hidden_dim: int,
		output_dim: int = 1,
		num_layers: int = 2,
		dropout: float = 0.3,
		bidirectional: bool = False,
	):
		super().__init__()
		self.num_directions = 2 if bidirectional else 1
		self.lstm = nn.LSTM(
			input_dim,
			hidden_dim,
			num_layers,
			batch_first=True,
			dropout=dropout if num_layers > 1 else 0,
			bidirectional=bidirectional,
		)
		self.fc = nn.Linear(hidden_dim * self.num_directions, output_dim)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		lstm_out, _ = self.lstm(x)
		return self.fc(lstm_out[:, -1, :])


class LSTMModel(AdvancedModel):
	"""Wrapper managing hyperparameter search space and lifecycle loops for LSTM."""

	@property
	def name(self) -> str:
		return "LSTM"

	def get_hpo_search_space(self):
		def _builder(trial: Any, X_train: np.ndarray, random_seed: int) -> Dict[str, Any]:
			return {
				"baseline_method": trial.suggest_categorical("baseline_method", [0, 1, 2, 3, 4, 5]),
				"batch_size": trial.suggest_categorical("batch_size", [64, 128]),
				"optimizer_type": trial.suggest_categorical("optimizer_type", ["AdamW"]),
				"hidden_dim": trial.suggest_categorical("hidden_dim", [64, 128, 256, 512]),
				"num_layers": trial.suggest_int("num_layers", 1, 3),
				"dropout": trial.suggest_float("dropout", 0.1, 0.5),
				"lr": trial.suggest_float("lr", 1e-5, 1e-2, log=True),
				"sequence_length": trial.suggest_int("sequence_length", 25, 250),
				"step_size": trial.suggest_int("step_size", 25, 75),
				"weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
				"bidirectional": trial.suggest_categorical("bidirectional", [False]),
				"threshold": trial.suggest_float("threshold", 0.1, 0.9),
			}

		return _builder

	def _build_model(
		self,
		model_hyperparameters: Optional[Dict[str, Any]] = None,
		*,
		input_dim: Optional[int] = None,
		**kwargs: Any,
	) -> Any:
		if model_hyperparameters is None or input_dim is None:
			return None
		return LSTM(
			input_dim=input_dim,
			hidden_dim=model_hyperparameters["hidden_dim"],
			output_dim=1,
			num_layers=model_hyperparameters["num_layers"],
			dropout=model_hyperparameters.get("dropout", 0.0),
			bidirectional=model_hyperparameters.get("bidirectional", False),
		)


class LogisticRegressionTS(nn.Module):
	"""Time Series Autoregressive Logistic Regression mapping a flattened sequence window to an output."""

	def __init__(self, input_dim: int, output_dim: int = 1):
		super().__init__()
		self.linear = nn.Linear(input_dim, output_dim)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		batch_size = x.size(0)
		x_flat = x.view(batch_size, -1)
		return self.linear(x_flat)


class LogRegTSModel(AdvancedModel):
	"""Wrapper managing hyperparameter spaces and lifecycle tracking for LogRegTS."""

	@property
	def name(self) -> str:
		return "LogRegTS"

	def get_hpo_search_space(self):
		def _builder(trial: Any, X_train: np.ndarray, random_seed: int) -> Dict[str, Any]:
			return {
				"baseline_method": trial.suggest_categorical("baseline_method", [0, 1, 2, 3, 4, 5]),
				"batch_size": trial.suggest_categorical("batch_size", [64, 128, 256]),
				"optimizer_type": trial.suggest_categorical("optimizer_type", ["AdamW"]),
				"weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
				"lr": trial.suggest_float("lr", 1e-5, 1e-2, log=True),
				"sequence_length": trial.suggest_int("sequence_length", 25, 250),
				"threshold": trial.suggest_float("threshold", 0.1, 0.9),
				"step_size": trial.suggest_int("step_size", 25, 75),
			}

		return _builder

	def _build_model(
		self,
		model_hyperparameters: Optional[Dict[str, Any]] = None,
		*,
		input_dim: Optional[int] = None,
		**kwargs: Any,
	) -> Any:
		if model_hyperparameters is None or input_dim is None:
			return None
		flattened_dim = model_hyperparameters["sequence_length"] * input_dim
		return LogisticRegressionTS(input_dim=flattened_dim, output_dim=1)


class TemporalBlock(nn.Module):
	def __init__(
		self,
		in_channels: int,
		out_channels: int,
		kernel_size: int,
		stride: int,
		dilation: int,
		padding: int,
		dropout: float,
	):
		super().__init__()
		self.conv1 = nn.Conv1d(
			in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation
		)
		self.relu1 = nn.ReLU()
		self.dropout1 = nn.Dropout(dropout)
		self.conv2 = nn.Conv1d(
			out_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation
		)
		self.relu2 = nn.ReLU()
		self.dropout2 = nn.Dropout(dropout)
		self.downsample = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else None
		self.init_weights()

	def init_weights(self):
		layers = [self.conv1, self.conv2]
		if self.downsample:
			layers.append(self.downsample)
		for layer in layers:
			nn.init.kaiming_normal_(layer.weight)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		out = self.dropout1(self.relu1(self.conv1(x)))
		out = self.dropout2(self.relu2(self.conv2(out)))
		res = x if self.downsample is None else self.downsample(x)

		if res.size(-1) != out.size(-1):
			min_len = min(res.size(-1), out.size(-1))
			res = res[:, :, -min_len:]
			out = out[:, :, -min_len:]
		return out + res


class TCNClassifier(nn.Module):
	def __init__(
		self,
		input_dim: int,
		hidden_dim: int,
		output_dim: int = 1,
		num_layers: int = 2,
		kernel_size: int = 3,
		dropout: float = 0.3,
	):
		super().__init__()
		layers = []
		for i in range(num_layers):
			dilation_size = 2 ** i
			in_channels = input_dim if i == 0 else hidden_dim
			layers.append(
				TemporalBlock(
					in_channels,
					hidden_dim,
					kernel_size,
					stride=1,
					dilation=dilation_size,
					padding=(kernel_size - 1) * dilation_size,
					dropout=dropout,
				)
			)
		self.network = nn.Sequential(*layers)
		self.fc = nn.Linear(hidden_dim, output_dim)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		x = x.permute(0, 2, 1)
		out = self.network(x).permute(0, 2, 1)
		return self.fc(out[:, -1, :])


class TCNModel(AdvancedModel):
	"""Wrapper managing hyperparameter optimization validation boundaries and execution for TCN."""

	@property
	def name(self) -> str:
		return "TCN"

	def get_hpo_search_space(self):
		def _builder(trial: Any, X_train: np.ndarray, random_seed: int) -> Dict[str, Any]:
			num_layers = trial.suggest_int("num_layers", 1, 3)
			kernel_size = trial.suggest_categorical("kernel_size", [3, 5])
			sequence_length = trial.suggest_int("sequence_length", 25, 250)

			min_length = (kernel_size - 1) * (2 ** (num_layers - 1)) + 1
			if sequence_length < min_length:
				raise optuna.exceptions.TrialPruned()

			return {
				"baseline_method": trial.suggest_categorical("baseline_method", [0, 1, 2, 3, 4, 5]),
				"batch_size": trial.suggest_categorical("batch_size", [64, 128]),
				"optimizer_type": trial.suggest_categorical("optimizer_type", ["AdamW"]),
				"lr": trial.suggest_float("lr", 1e-5, 1e-2, log=True),
				"weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
				"hidden_dim": trial.suggest_categorical("hidden_dim", [64, 128, 256, 512]),
				"num_layers": num_layers,
				"dropout": trial.suggest_float("dropout", 0.1, 0.5) if num_layers > 1 else 0.0,
				"sequence_length": sequence_length,
				"step_size": trial.suggest_int("step_size", 25, 75),
				"kernel_size": kernel_size,
				"threshold": trial.suggest_float("threshold", 0.1, 0.9),
			}

		return _builder

	def _build_model(
		self,
		model_hyperparameters: Optional[Dict[str, Any]] = None,
		*,
		input_dim: Optional[int] = None,
		**kwargs: Any,
	) -> Any:
		if model_hyperparameters is None or input_dim is None:
			return None
		return TCNClassifier(
			input_dim=input_dim,
			hidden_dim=model_hyperparameters["hidden_dim"],
			output_dim=1,
			num_layers=model_hyperparameters["num_layers"],
			kernel_size=model_hyperparameters["kernel_size"],
			dropout=model_hyperparameters.get("dropout", 0.0),
		)


class SinusoidalPositionalEncoding(nn.Module):
	"""Adds fixed sine/cosine position signals so attention can tell time steps apart (Vaswani et al., 2017)."""

	def __init__(self, d_model: int, dropout: float = 0.0):
		super().__init__()
		self.d_model = d_model
		self.dropout = nn.Dropout(dropout)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		seq_len = x.size(1)
		position = torch.arange(seq_len, device=x.device, dtype=x.dtype).unsqueeze(1)
		div_term = torch.exp(
			torch.arange(0, self.d_model, 2, device=x.device, dtype=x.dtype) * (-math.log(10000.0) / self.d_model)
		)
		encoding = torch.zeros(seq_len, self.d_model, device=x.device, dtype=x.dtype)
		encoding[:, 0::2] = torch.sin(position * div_term)
		encoding[:, 1::2] = torch.cos(position * div_term)
		return self.dropout(x + encoding.unsqueeze(0))


class TransformerClassifier(nn.Module):
	def __init__(
		self,
		input_dim: int,
		d_model: int = 64,
		nhead: int = 4,
		num_layers: int = 2,
		dim_feedforward: int = 128,
		dropout: float = 0.3,
		output_dim: int = 1,
	):
		super().__init__()
		self.input_proj = nn.Linear(input_dim, d_model)
		self.positional_encoding = SinusoidalPositionalEncoding(d_model, dropout)
		encoder_layer = nn.TransformerEncoderLayer(
			d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout, batch_first=True
		)
		self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
		self.fc = nn.Linear(d_model, output_dim)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		x = self.input_proj(x)
		x = self.positional_encoding(x)
		x = self.transformer_encoder(x)
		return self.fc(x[:, -1, :])


class TransformerModel(AdvancedModel):
	"""Wrapper managing hardware memory guardrails and execution loops for Transformer."""

	@property
	def name(self) -> str:
		return "Trans"

	def get_hpo_search_space(self):
		model = self

		def _builder(trial: Any, X_train: np.ndarray, random_seed: int) -> Dict[str, Any]:
			baseline_method = trial.suggest_categorical("baseline_method", [0, 1, 2, 3, 4, 5])
			batch_size = trial.suggest_categorical("batch_size", [64, 128, 256])
			sequence_length = trial.suggest_int("sequence_length", 25, 200)
			d_model = trial.suggest_categorical("d_model", [64, 128, 256])
			num_layers = trial.suggest_int("num_layers", 1, 3)

			if sequence_length > 125:
				batch_size = min(batch_size, 64)

			_, include_features = baseline_down_select(X_train, model.all_features, baseline_method)
			feature_count = len(include_features) + 1

			estimated_bytes = feature_count * batch_size * sequence_length * d_model * 4
			if estimated_bytes > 8 * 1024 ** 3:
				raise optuna.exceptions.TrialPruned()

			return {
				"baseline_method": baseline_method,
				"batch_size": batch_size,
				"optimizer_type": trial.suggest_categorical("optimizer_type", ["AdamW"]),
				"lr": trial.suggest_float("lr", 1e-5, 1e-2, log=True),
				"weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
				"d_model": d_model,
				"nhead": trial.suggest_categorical("nhead", [2, 4, 8]),
				"num_layers": num_layers,
				"dim_feedforward": trial.suggest_categorical("dim_feedforward", [128, 256, 512]),
				"dropout": trial.suggest_float("dropout", 0.1, 0.5) if num_layers > 1 else 0.0,
				"sequence_length": sequence_length,
				"step_size": trial.suggest_int("step_size", 25, 75),
				"threshold": trial.suggest_float("threshold", 0.1, 0.9),
			}

		return _builder

	def _build_model(
		self,
		model_hyperparameters: Optional[Dict[str, Any]] = None,
		*,
		input_dim: Optional[int] = None,
		**kwargs: Any,
	) -> Any:
		if model_hyperparameters is None or input_dim is None:
			return None
		return TransformerClassifier(
			input_dim=input_dim,
			d_model=model_hyperparameters["d_model"],
			nhead=model_hyperparameters["nhead"],
			num_layers=model_hyperparameters["num_layers"],
			dim_feedforward=model_hyperparameters["dim_feedforward"],
			dropout=model_hyperparameters.get("dropout", 0.0),
		)


ADVANCED_MODEL_CLASSES: Dict[str, Type[AdvancedModel]] = {
	"LSTM": LSTMModel,
	"LogRegTS": LogRegTSModel,
	"TCN": TCNModel,
	"Trans": TransformerModel,
}
