from collections import OrderedDict
from pathlib import Path
from typing import Any, Tuple
import ast
import json
import logging

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import yaml
from imblearn.metrics import geometric_mean_score
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn import metrics
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from src.model_type import ModelType

_BASELINE_METHOD_SUFFIXES: dict[int, tuple[str, ...]] = {
    0: (),
    1: ("v1",),
    2: ("v2",),
    3: ("v1", "v5", "v7"),
    4: ("v2", "v6", "v8"),
}


def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute binary classification metrics including specificity and geometric mean."""
    return {
        "accuracy": float(metrics.accuracy_score(y_true, y_pred)),
        "precision": float(metrics.precision_score(y_true, y_pred)),
        "recall": float(metrics.recall_score(y_true, y_pred)),
        "f1": float(metrics.f1_score(y_true, y_pred)),
        "specificity": float(metrics.recall_score(y_true, y_pred, pos_label=0)),
        "g_mean": float(geometric_mean_score(y_true, y_pred)),
    }


def save_run_config(config: dict[str, Any], dest_dir: Path) -> Path:
    """Save run configuration as YAML, representing custom objects via safe mappings."""

    class _SafeDumper(yaml.SafeDumper):
        pass

    def _represent_object(dumper, obj):
        if hasattr(obj, "__dict__"):
            return dumper.represent_mapping("tag:yaml.org,2002:map", obj.__dict__)
        return dumper.represent_str(str(obj))

    _SafeDumper.add_representer(None, _represent_object)

    dest_path = Path(dest_dir)
    dest_path.mkdir(parents=True, exist_ok=True)
    config_path = dest_path / "run_config.yaml"
    with open(config_path, "w") as handle:
        yaml.dump(config, handle, Dumper=_SafeDumper, sort_keys=False)
    return config_path


def apply_imbalance(imbalance_type: str, X_train: np.ndarray, y_train: np.ndarray, random_seed: int = 42):
    """Resample training data according to a model's imbalance_type. Only ever pass training data."""
    if imbalance_type == "none":
        return X_train, y_train
    if imbalance_type == "smote":
        return SMOTE(random_state=random_seed, k_neighbors=7).fit_resample(X_train, y_train)
    if imbalance_type == "ros":
        return RandomOverSampler(random_state=random_seed).fit_resample(X_train, y_train)
    if imbalance_type == "rus":
        return RandomUnderSampler(random_state=random_seed).fit_resample(X_train, y_train)
    raise ValueError(
        f"Unsupported imbalance_type '{imbalance_type}'. Supported: 'none', 'smote', 'ros', 'rus'."
    )


def get_hyperparameters_from_json(
    median_hyperparameters_folder: Path,
    model_type: ModelType,
    classifier_name: str,
):
    """Load cached best params, selected features, fold ID, and score from the modern CV JSON."""
    with open(
        median_hyperparameters_folder / model_type.get_folder_name() / classifier_name / "median_hyperparameters.json",
        "r",
    ) as f:
        data = json.load(f)

    best_params = OrderedDict(data.get("best_params", {}))
    selected_features = data.get("selected_features", [])
    score = data.get("f1_score", 0.0)
    fold_id = int(data.get("fold_id", 0))

    return best_params, selected_features, fold_id, score


def baseline_down_select(x: np.ndarray, all_features: list[str], method: int) -> tuple[np.ndarray, list[str]]:
    """Select baseline-normalized feature columns according to method while keeping trailing trial-id column."""
    if method not in _BASELINE_METHOD_SUFFIXES:
        include = list(all_features)
    else:
        selected_by_base: dict[str, str] = {}
        for suffix in ("v0", *_BASELINE_METHOD_SUFFIXES[method]):
            tag = f"_{suffix}"
            for feat in all_features:
                if feat.endswith(tag):
                    selected_by_base[feat[: -len(tag)]] = feat
        include_set = set(selected_by_base.values())
        include = [feat for feat in all_features if feat in include_set]

    include_lookup = set(include)
    indices = [i for i, f in enumerate(all_features) if f in include_lookup] + [x.shape[1] - 1]
    return x[:, indices], include


def train_test_split_trials(X, Y, window_size, step_size, test_ratio, random_state=42, end_label=False):
    """Split trial-indexed array into windowed TensorDatasets for training and evaluation."""
    unique_trials = np.unique(X[:, -1])
    if test_ratio is not None:
        train_trials, test_trials = train_test_split(unique_trials, test_size=test_ratio, random_state=random_state)
    else:
        train_trials, test_trials = unique_trials, []

    def make_set(trials, step):
        w_out, l_out = [], []
        n_skipped = 0
        for t in trials:
            seq = X[X[:, -1] == t, :-1]
            lbl = Y[X[:, -1] == t]
            # Running count of rows containing any NaN, so each window's NaN check is O(1)
            nan_rows_cumulative = np.concatenate([[0], np.cumsum(np.isnan(seq).any(axis=1))])
            for start in range(0, len(seq) - window_size + 1, step):
                end = start + window_size
                if nan_rows_cumulative[end] - nan_rows_cumulative[start] > 0:
                    n_skipped += 1
                    continue
                w_out.append(seq[start:end])
                l_out.append(lbl[end - 1] if end_label else lbl[start:end])
        if n_skipped:
            logging.info("Skipped %d of %d sequences containing NaN predictors.", n_skipped, n_skipped + len(w_out))
        if len(trials) > 0 and not w_out:
            raise ValueError(
                "Every sequence contains NaN predictors, so there is nothing to train or evaluate on. "
                "Use imputation or fewer feature streams."
            )
        return torch.tensor(np.array(w_out), dtype=torch.float32), torch.tensor(np.array(l_out), dtype=torch.float32)

    tr_w, tr_l = make_set(train_trials, step_size)
    te_w, te_l = make_set(test_trials, 10 if test_ratio is not None else step_size)
    return TensorDataset(tr_w, tr_l), TensorDataset(te_w, te_l), tr_w, tr_l, te_w, te_l


def build_training_components(model, weights, params, device):
    """Create loss criterion and optimizer for an advanced PyTorch model."""
    criterion = nn.BCEWithLogitsLoss(pos_weight=weights[1].to(device))
    if params["optimizer_type"] == "AdamW":
        optimizer = torch.optim.AdamW(model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
    else:
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=params["lr"],
            weight_decay=params["weight_decay"],
            momentum=0.9,
        )
    return criterion, optimizer


def build_sampler(labels, weights):
    """Build a WeightedRandomSampler balanced by sequence-level positive labels."""
    binary_labels = labels.long() if labels.dim() == 1 else (labels.float().mean(dim=1) > 0).long()
    sample_weights = weights[binary_labels]
    return torch.utils.data.WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)


def run_train_epoch(model, loader, criterion, optimizer, device):
    """Run one training epoch over the given DataLoader."""
    model.train()
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        loss = criterion(model(xb).reshape(-1), yb.reshape(-1))
        loss.backward()
        optimizer.step()


def train_with_early_stopping(
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    device,
    threshold,
    objective_var,
    patience=10,
    min_epochs=15,
):
    """Train model with validation-metric early stopping and return best checkpoint state."""
    best_metric, best_state, best_epoch, patience_counter = -1.0, None, 0, 0
    for epoch in range(100):
        run_train_epoch(model, train_loader, criterion, optimizer, device)
        model.eval()
        preds, targets = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                outputs = model(xb.to(device))
                preds.extend((torch.sigmoid(outputs.reshape(-1)) >= threshold).float().cpu().numpy())
                targets.extend(yb.reshape(-1).cpu().numpy())

        actual, predicted = np.array(targets), np.array(preds)
        objective = str(objective_var).lower()
        if objective == "f1":
            score = metrics.f1_score(actual, predicted, zero_division=0)
        elif objective in ("acc", "accuracy"):
            score = metrics.accuracy_score(actual, predicted)
        else:
            raise ValueError(f"Unsupported early-stopping metric '{objective_var}'. Supported: 'F1', 'Acc'.")

        if epoch + 1 >= min_epochs:
            if score > best_metric:
                best_metric, best_epoch, patience_counter = score, epoch + 1, 0
                best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            else:
                patience_counter += 1
            if patience_counter >= patience:
                break
    return best_state, best_epoch, best_metric


def get_advanced_predictions_and_targets(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    sequence_length: int,
    step_size: int,
    batch_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate windowed target and binary prediction arrays for an advanced model."""
    dataset, _, _, target_tensor, _, _ = train_test_split_trials(
        X, y, sequence_length, step_size=step_size, test_ratio=None, end_label=True
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    model.model.eval()
    predictions = []
    with torch.no_grad():
        for x_batch, _ in loader:
            outputs = model.model(x_batch.to(model.device))
            preds = (torch.sigmoid(outputs.reshape(-1)) >= model.best_params["threshold"]).float()
            predictions.extend(preds.cpu().numpy())

    return target_tensor.numpy(), np.array(predictions)


def plot_f1_violin_with_stream_matrix(
    f1_results_by_stream: dict,
    model: str,
    model_type: ModelType,
):
    """Plot F1 violins with a stream-component matrix for a single model."""
    STREAM_LABEL_ALIASES = {
        "ECG-HR-BR-Temperature": "Equivital",
        "Participant": "Demographics",
        "Centrifuge": "G Force",
    }

    def _apply_aliases(stream_iterable) -> list:
        """Finds subset matches of stream components and replaces them with aliases."""
        components = set(stream_iterable)
        for alias_key, alias_name in STREAM_LABEL_ALIASES.items():
            alias_parts = set(alias_key.split("-"))
            if alias_parts.issubset(components):
                components -= alias_parts
                components.add(alias_name)
        return sorted(list(components))

    records = []
    ordered_streams = []
    matrix_columns = []

    for i, (stream_group, scores) in enumerate(f1_results_by_stream.items()):
        # Normalize the dictionary key to an iterable of strings
        if isinstance(stream_group, str):
            try:
                parsed = ast.literal_eval(stream_group)
                stream_group = parsed if isinstance(parsed, list) else [stream_group]
            except (ValueError, SyntaxError):
                stream_group = [stream_group]

        display_components = _apply_aliases(stream_group)
        stream_id = f"Group_{i}"  # Unique ID to preserve exact dictionary order

        ordered_streams.append(stream_id)
        matrix_columns.append(display_components)

        for score in scores:
            records.append({"Stream": stream_id, "F1 Score": score})

    df = pd.DataFrame(records)
    if df.empty:
        raise ValueError("Cannot plot empty F1 results.")

    # Extract all unique components for the Y-axis of the matrix
    all_components = set(comp for comps in matrix_columns for comp in comps)
    sorted_components = sorted(list(all_components))

    # Build the binary matrix mapping
    matrix_rows = [
        [1 if comp in comps else 0 for comps in matrix_columns]
        for comp in sorted_components
    ]
    matrix_df = pd.DataFrame(matrix_rows, index=sorted_components, columns=ordered_streams)

    # Initialize Plot
    fig = plt.figure(figsize=(12, 8))
    title = (
        f"F1 Score Distributions by Feature Stream\n"
        f"Model: {model} | Model Type: {model_type.afe_filter} {model_type.feature_set}"
    )
    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.95)

    grid = gridspec.GridSpec(2, 1, height_ratios=[4, 1.5], hspace=0.05)
    ax_top = fig.add_subplot(grid[0])
    ax_bottom = fig.add_subplot(grid[1])

    # Top: Violin Plot
    sns.violinplot(
        data=df,
        x="Stream",
        y="F1 Score",
        order=ordered_streams,
        ax=ax_top,
        palette="Set2",
        inner="box",
        hue="Stream",
        legend=False,
    )

    ax_top.set_xlabel("")
    ax_top.set_xticklabels([])
    ax_top.set_ylabel("F1 Score", fontsize=12)

    # Bottom: Component Matrix Heatmap
    sns.heatmap(
        matrix_df,
        ax=ax_bottom,
        cbar=False,
        cmap="Greens",
        linewidths=1,
        linecolor="lightgray",
        vmin=0,
        vmax=1.5,
    )

    ax_bottom.set_xlabel("Data Stream Combination", fontsize=12)
    ax_bottom.set_xticklabels([])
    ax_bottom.tick_params(left=False, bottom=False)
    ax_bottom.set_yticklabels(sorted_components, rotation=0, fontsize=10)

    plt.show()
