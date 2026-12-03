"""
File: src/prediction_plots/tracking.py
Experiment-time bookkeeping for the prediction plots.
Everything the data pipeline and the training loop need to record for later plotting
lives here, so data_pipeline.py and sensor_ablation.py only contain short calls into
this module. It never imports matplotlib, so importing it during experiments is cheap.
Plotting happens afterwards, from the saved files, in prediction_plots.py.
"""
from __future__ import annotations
import logging
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
logger = logging.getLogger(__name__)
G_COLUMN_PREFIX = "magnitude - Centrifuge"
_logged_g_columns: set[str] = set()

def find_g_column_index(names: list[str]) -> int | None:
    """Index of the centrifuge G magnitude column in the baselined feature names."""
    if G_COLUMN_PREFIX in names:
        return names.index(G_COLUMN_PREFIX)
    for i, name in enumerate(names):
        if name.startswith(G_COLUMN_PREFIX):
            return i
    return None


def g_mean_per_row(window_means: dict[Any, np.ndarray], names: list[str]) -> np.ndarray:
    """Per-window mean G, in the same row order as the windowed feature matrix.

    ``window_means`` maps trial id -> (n_windows, n_columns) array of window means, in the
    same trial order the pipeline uses for its windowed rows. Only the G column is kept,
    so the big arrays can be freed right after this call.
    """
    n_rows = sum(arr.shape[0] for arr in window_means.values())
    if n_rows == 0:
        return np.zeros(0, dtype=np.float32)

    g_idx = find_g_column_index(names)
    if g_idx is None:
        logger.warning("No '%s' column found; the G trace in the plots will be empty.", G_COLUMN_PREFIX)
        return np.full(n_rows, np.nan, dtype=np.float32)

    if names[g_idx] not in _logged_g_columns:
        _logged_g_columns.add(names[g_idx])
        logger.info("G trace for the prediction plots uses column: %s", names[g_idx])

    return np.concatenate([arr[:, g_idx] for arr in window_means.values()]).astype(np.float32)

def build_split_metadata(
    trial_id_pre: np.ndarray,
    survivor_mask: np.ndarray,
    test_idx: np.ndarray,
    g_mean_pre: np.ndarray,
) -> dict[str, Any]:
    """What save_fold_predictions needs to label each test window.
    ``trial_id_pre`` / ``g_mean_pre`` are per window before NaN removal;
    ``survivor_mask`` marks the windows that survived it; ``test_idx`` indexes the
    surviving windows that are in the test set (same order as X_test / y_test).
    """
    trial_post = trial_id_pre[survivor_mask]
    window_idx_pre = pd.Series(trial_id_pre).groupby(trial_id_pre, sort=False).cumcount().to_numpy()
    trial_names, trial_counts = np.unique(trial_id_pre.astype(str), return_counts=True)
    return {
        "test_trial_id": trial_post[test_idx],
        "test_window_idx": window_idx_pre[survivor_mask][test_idx],
        "test_g_mean": g_mean_pre[survivor_mask][test_idx],
        "trial_order": [str(t) for t in pd.unique(trial_id_pre)],
        "trial_lengths": dict(zip(trial_names, trial_counts.astype(int))),
    }


def write_split_report(
    out_dir: str | Path,
    classifier_type: str,
    kfold_id: int,
    trial_id_pre: np.ndarray,
    y_pre: np.ndarray,
    survivor_mask: np.ndarray,
    train_mask_post: np.ndarray,
    test_idx: np.ndarray,
    time_start: float,
    stride: float,
    old_max_subject: int,
) -> pd.DataFrame:
    """Write one CSV describing which window went to train / test in this fold."""
    trial_post = trial_id_pre[survivor_mask]
    y_post = np.asarray(y_pre).ravel()[survivor_mask]
    win_post = (
        pd.Series(trial_id_pre).groupby(trial_id_pre, sort=False).cumcount().to_numpy()[survivor_mask]
    )
    subject_post = np.array([int(str(t).split("-")[0]) for t in trial_post])
    train_idx = np.flatnonzero(train_mask_post)
    report = pd.DataFrame(
        {
            "trial": trial_post.astype(str),
            "subject": subject_post,
            "is_new": subject_post > old_max_subject,
            "window_in_trial": win_post,
            "window_time_s": time_start + win_post * stride,
            "split": np.where(train_mask_post, "train", "test"),
            "GLOC": (y_post > 0).astype(int),
            "test_row": -1,
        }
    )
    report.loc[test_idx, "test_row"] = np.arange(len(test_idx))
    test_trials = sorted(set(trial_post[test_idx]))
    train_trials = sorted(set(trial_post[train_idx]))
    print(f"Test trials ({len(test_trials)}): {test_trials}")
    print(f"Train trials ({len(train_trials)}): {train_trials}")
    print(
        f"Test windows: {len(test_idx)} ({int(y_post[test_idx].sum())} GLOC) | "
        f"Train windows: {len(train_idx)} ({int(y_post[train_idx].sum())} GLOC)"
    )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report.to_csv(out_dir / f"{classifier_type}_fold{kfold_id}.csv", index=False)
    return report

def save_fold_predictions(
    output_dir: str | Path,
    kfold_id: int,
    metadata: dict[str, Any] | None,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Path | None:
    """Write one CSV of test-window predictions for a fold.
    ``metadata`` is ``pipeline.last_split_metadata`` from the same
    ``pipeline.get_data(...)`` call that produced ``y_true``.
    """
    if metadata is None:
        logger.warning("No split metadata available (advanced pipeline?) - predictions not saved.")
        return None
    if isinstance(y_true, dict) or isinstance(y_pred, dict):
        logger.warning("Per-horizon labels are not supported by the prediction plots - predictions not saved.")
        return None

    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    trial_ids = np.asarray(metadata["test_trial_id"]).astype(str)
    if not (len(trial_ids) == len(y_true) == len(y_pred)):
        raise ValueError(
            f"Row mismatch: metadata={len(trial_ids)}, y_true={len(y_true)}, y_pred={len(y_pred)}. "
            "Metadata must come from the same get_data() call as y_test."
        )

    rank = {str(t): i for i, t in enumerate(metadata["trial_order"])}
    lengths = {str(t): int(n) for t, n in metadata["trial_lengths"].items()}
    frame = pd.DataFrame(
        {
            "fold": kfold_id,
            "trial_id": trial_ids,
            "trial_rank": [rank[t] for t in trial_ids],
            "trial_length": [lengths[t] for t in trial_ids],
            "window_idx": np.asarray(metadata["test_window_idx"]).astype(int),
            "g_mean": np.asarray(metadata["test_g_mean"], dtype=float),
            "y_true": y_true.astype(int),
            "y_pred": y_pred.astype(int),
        }
    )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"predictions_fold_{kfold_id}.csv"
    frame.to_csv(path, index=False)
    return path