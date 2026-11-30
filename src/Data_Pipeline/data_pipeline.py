from __future__ import annotations

import json
import logging
import os
import pickle
import re
from collections.abc import Sequence
from itertools import islice
from pathlib import Path
from typing import Any, Literal

import faiss
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from src.Data_Pipeline.baseline import compute_baselines
from src.Data_Pipeline.features import (
    FEATURE_GROUPS_BY_MODEL_TYPE,
    RAW_EEG_CHANNELS,
    apply_feature_processing,
    get_feature_names,
)
from src.Data_Pipeline.fold_standardizer import GlobalStandardizer, TrialAwareStandardizer
from src.model_type import ModelType
from src.models.base import BaseModel

logger = logging.getLogger(__name__)
SOURCE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_MAIN_DATA_FILE = "all_trials_25_hz_stacked_null_str_filled.csv"

VALID_IMPUTE_PHASES = frozenset(
    {"none", "pre_feature", "post_feature_remove_rows", "post_feature_knn"}
)

BASELINING_CHARACTERISTICS_BY_MODEL_TYPE: dict[str, list[str]] = {
    "noAFE": ["v0", "v1", "v2", "v5", "v6", "v7", "v8"],
    "Complete": ["v0", "v1", "v2", "v5", "v6"],
}

_EEG_PARTICIPANT_TRIALS: dict[int, list[int]] = {
    1: [1, 2, 3],
    2: [1, 2, 3],
    3: [1, 2, 3],
    4: [1, 2, 3],
    5: [1, 2, 3],
    6: [1, 4, 6],
    7: [2, 4, 6],
    8: [1, 3],
    9: [2, 5, 6],
    10: [2, 4, 5],
    11: [1],
    12: [1, 5],
    13: [1, 3, 6],
}

_EEG_BASELINE_BANDS = ("delta", "theta", "alpha", "beta")

_PHYS_GROUPS = frozenset(
    {"ECG", "BR", "temp", "fnirs", "eyetracking", "rawEEG", "processedEEG"}
)

_EYETRACKING_WINDOW_FEATURES = (
    "Left Pupil Integral (Non-Baseline)",
    "Right Pupil Integral (Non-Baseline)",
    "Left Pupil Mean of Consecutive Difference (Non-Baseline)",
    "Right Pupil Mean of Consecutive Difference (Non-Baseline)",
    "Left Pupil Max of Consecutive Difference (Non-Baseline)",
    "Right Pupil Max of Consecutive Difference (Non-Baseline)",
    "Left Pupil Sum of Consecutive Difference (Non-Baseline)",
    "Right Pupil Sum of Consecutive Difference (Non-Baseline)",
)

_STREAM_ALIASES: dict[str, str] = {
    "demographic": "Demographics",
    "demographics": "Demographics",
    "participant": "Demographics",
    "temp": "Temperature",
    "temperature": "Temperature",
    "eyetracking": "Pupil",
    "pupil": "Pupil",
    "g": "Centrifuge",
    "gforce": "Centrifuge",
    "g force": "Centrifuge",
    "raweeg": "EEG",
    "processedeeg": "EEG",
    "eeg": "EEG",
    "br": "BR",
    "ecg": "ECG",
    "strain": "Strain",
    "hr": "HR",
}

_STREAM_KEYWORDS: dict[str, tuple[str, ...]] = {
    "ECG": ("ecg",),
    "HR": ("hr",),
    "BR": ("br",),
    "Temperature": ("temp", "temperature"),
    "Pupil": ("pupil",),
    "Centrifuge": ("centrifuge",),
    "EEG": ("eeg",),
    "Strain": ("strain",),
    "Participant": ("participant_",),
    "Demographics": ("participant_",),
}


def _build_unengineered_streams() -> frozenset[str]:
    explicit_complete = ModelType("Complete", "Explicit")
    streams: list[str] = []
    for group in ("ECG", "BR", "temp", "G", "strain", "demographics"):
        streams.extend(get_feature_names(group, explicit_complete))
    streams.extend(
        name
        for name in get_feature_names("eyetracking", explicit_complete)
        if name != "Pupil Difference [mm]"
    )
    streams.extend(f"{ch} - EEG" for ch in RAW_EEG_CHANNELS)
    streams.extend(
        f"{ch}_{band} - EEG" for ch in RAW_EEG_CHANNELS for band in _EEG_BASELINE_BANDS
    )
    return frozenset(streams)


_UNENGINEERED_STREAMS = _build_unengineered_streams()


def _resolve_from_source_dir(path_value: str) -> str:
    """Resolve relative paths against the repository root directory."""
    candidate = Path(path_value).expanduser()
    if candidate.is_absolute():
        return str(candidate)
    return str((SOURCE_DIR / candidate).resolve())


def parse_impute_phase(value: Any) -> str:
    """Validate and normalize an imputation phase value to its canonical string."""
    if value is None:
        return "pre_feature"
    normalized = str(value).lower()
    if normalized not in VALID_IMPUTE_PHASES:
        raise ValueError(
            f"Unknown impute_phase: {value}. Expected one of {sorted(VALID_IMPUTE_PHASES)}"
        )
    return normalized


def _is_baselined_stream(feature_name: str, baseline_suffixes: frozenset[str]) -> bool:
    """Return True if feature_name matches '{unengineered_stream}_{baseline_method}'."""
    if "_" not in feature_name:
        return False
    stream_candidate, suffix = feature_name.rsplit("_", 1)
    return suffix in baseline_suffixes and stream_candidate in _UNENGINEERED_STREAMS


def apply_sensor_ablation(
    selected_features: list[str], feature_streams: list[str] | None
) -> list[str]:
    """Restrict selected features to usable features for requested streams."""
    if not feature_streams:
        return selected_features

    normalized: list[str] = []
    for stream in feature_streams:
        if not isinstance(stream, str):
            continue
        candidate = stream.strip()
        if not candidate:
            continue
        normalized.append(_STREAM_ALIASES.get(candidate.lower(), candidate))
    requested_streams = list(dict.fromkeys(normalized))
    if not requested_streams:
        return selected_features

    unknown_streams = [s for s in requested_streams if s not in _STREAM_KEYWORDS]
    if unknown_streams:
        supported = ", ".join(sorted(_STREAM_KEYWORDS.keys()))
        raise ValueError(
            f"Unknown stream(s): {unknown_streams}. Supported streams: {supported}."
        )

    search_substrings = [
        kw for stream in requested_streams for kw in _STREAM_KEYWORDS[stream]
    ]
    matched_features = [
        feature_name
        for feature_name in selected_features
        if any(kw in feature_name.lower() for kw in search_substrings)
    ]
    if not matched_features:
        raise ValueError(
            "Stream filtering removed all selected features. "
            f"Requested streams={requested_streams}. "
            "Check stream names and feature naming conventions."
        )

    logger.info(
        "Applied sensor ablation for streams=%s. Selected features reduced from %d to %d.",
        requested_streams,
        len(selected_features),
        len(matched_features),
    )
    return matched_features


def remove_constant_columns(
    x: np.ndarray, feature_names: list[str]
) -> tuple[np.ndarray, list[str]]:
    """Remove zero-variance columns from a feature matrix."""
    if x.shape[0] == 0 or x.shape[1] == 0:
        return x, list(feature_names)
    constant_columns = np.all(x == x[0, :], axis=0)
    keep_columns = ~constant_columns
    return x[:, keep_columns], [f for f, keep in zip(feature_names, keep_columns) if keep]


def drop_nan_columns_and_rows(
    x: np.ndarray, y: np.ndarray, feature_names: list[str]
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    """Remove all-NaN columns and any rows containing NaN values."""
    nan_mask = np.isnan(x)
    keep_cols = ~nan_mask.all(axis=0)
    if not keep_cols.all():
        x = x[:, keep_cols]
        feature_names = [f for f, keep in zip(feature_names, keep_cols) if keep]
        nan_mask = nan_mask[:, keep_cols]

    keep_rows = ~nan_mask.any(axis=1)
    if not keep_rows.all():
        x = x[keep_rows]
        y = y[keep_rows]

    return x, y, list(feature_names), keep_rows


def shift_labels_by_samples(
    y: np.ndarray, trial_ids: np.ndarray, n_samples: int
) -> np.ndarray:
    """Shift labels left by ``n_samples`` within each trial, padding trailing samples with zeros."""
    y = np.asarray(y).copy()
    if n_samples <= 0:
        return y

    for trial in np.unique(trial_ids):
        trial_indices = np.nonzero(trial_ids == trial)[0]
        current_y = y[trial_indices]
        if not np.any(current_y):
            continue
        if n_samples >= current_y.shape[0]:
            y[trial_indices] = np.zeros_like(current_y)
            continue
        y_shifted = current_y[n_samples:]
        y[trial_indices] = np.concatenate(
            [y_shifted, np.zeros(n_samples, dtype=current_y.dtype)]
        )[: current_y.shape[0]]

    return y


def knn_impute_train_test(
    x: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    n_neighbors: int,
    random_seed: int,
    *,
    m: int = 32,
    ef_search: int = 64,
) -> np.ndarray:
    """Impute missing values via FAISS HNSW KNN fit exclusively on clean training rows."""
    x_train = x[train_idx]
    x_test = x[test_idx]
    mask_train = np.isnan(x_train)
    mask_test = np.isnan(x_test)

    clean_train_mask = ~mask_train.any(axis=1)
    x_train_clean = x_train[clean_train_mask]

    if x_train_clean.shape[0] == 0:
        mean_vals = np.nanmean(x_train, axis=0)
        x_imputed = x.copy()
        x_imputed[train_idx] = np.where(mask_train, mean_vals, x_train)
        x_imputed[test_idx] = np.where(mask_test, mean_vals, x_test)
        return x_imputed

    mean_vals = np.nanmean(x_train_clean, axis=0)
    x_train_clean32 = np.ascontiguousarray(
        np.nan_to_num(x_train_clean, nan=0.0, posinf=0.0, neginf=0.0).astype(
            np.float32, copy=False
        )
    )

    index = faiss.IndexHNSWFlat(x_train.shape[1], m)
    index.hnsw.efSearch = ef_search
    index.hnsw.rng = faiss.RandomGenerator(random_seed)
    index.add(x_train_clean32)
    k_search = min(n_neighbors, x_train_clean32.shape[0])

    def _impute_split(subset: np.ndarray, mask: np.ndarray) -> np.ndarray:
        imputed = subset.copy()
        nan_rows = np.flatnonzero(mask.any(axis=1))
        if len(nan_rows) == 0:
            return imputed
        query = np.where(mask[nan_rows], mean_vals, subset[nan_rows])
        query32 = np.ascontiguousarray(
            np.nan_to_num(query, nan=0.0, posinf=0.0, neginf=0.0).astype(
                np.float32, copy=False
            )
        )
        _, neighbor_indices = index.search(query32, k_search)
        for row_pos, orig_i in enumerate(nan_rows):
            missing_cols = np.flatnonzero(mask[orig_i])
            neighbors = neighbor_indices[row_pos]
            for col in missing_cols:
                imputed[orig_i, col] = np.mean(x_train_clean32[neighbors, col])
        return imputed

    x_imputed = x.copy()
    x_imputed[train_idx] = _impute_split(x_train, mask_train)
    x_imputed[test_idx] = _impute_split(x_test, mask_test)
    return x_imputed


def iter_trial_windows(
    time_arr: np.ndarray,
    time_start: float,
    stride: float,
    window_size: float,
    offset: float,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Return aligned per-window `(feature_masks, gloc_masks)` lists for one trial."""
    if time_arr.size == 0:
        return [], []
    time_end = float(np.max(time_arr))
    number_windows = int(((time_end - offset) // stride) - (window_size // stride - 1))
    if number_windows <= 0:
        return [], []

    feature_masks: list[np.ndarray] = []
    gloc_masks: list[np.ndarray] = []
    t = time_start
    for _ in range(number_windows):
        feature_masks.append((t <= time_arr) & (time_arr < (t + window_size)))
        gloc_masks.append(((t + offset) <= time_arr) & (time_arr < (t + offset + window_size)))
        t += stride
    return feature_masks, gloc_masks


def _reduce_trial_windows(
    time_start: float,
    offset: float,
    stride: float,
    window_size: float,
    values: np.ndarray,
    trial_column: np.ndarray,
    time_column: np.ndarray,
    reducer: Any,
    *,
    use_gloc_window: bool,
    output_feature_dtype: Any = np.float32,
) -> np.ndarray:
    """Reduce per-trial values across aligned `iter_trial_windows` feature or label masks."""
    dtype = np.dtype(output_feature_dtype)
    time_all = np.asarray(time_column)
    val_all = np.asarray(values)
    blocks: list[np.ndarray] = []

    for tid in pd.unique(trial_column):
        trial_mask = trial_column == tid
        feat_masks, gloc_masks = iter_trial_windows(
            time_all[trial_mask], time_start, stride, window_size, offset
        )
        masks = gloc_masks if use_gloc_window else feat_masks
        if not masks:
            continue
        trial_vals = val_all[trial_mask]
        blocks.append(np.array([[reducer(trial_vals[m])] for m in masks], dtype=dtype))

    if not blocks:
        return np.zeros((0, 1), dtype=dtype)
    return np.vstack(blocks).astype(dtype, copy=False)


def window_labels(
    time_start: float,
    offset: float,
    stride: float,
    window_size: float,
    gloc: np.ndarray,
    trial_column: np.ndarray,
    time_column: np.ndarray,
    output_feature_dtype: Any = np.float32,
) -> np.ndarray:
    """Compute windowed binary GLOC labels aligned with `window_trial_features`."""
    return _reduce_trial_windows(
        time_start,
        offset,
        stride,
        window_size,
        gloc,
        trial_column,
        time_column,
        np.any,
        use_gloc_window=True,
        output_feature_dtype=output_feature_dtype,
    )


def window_trial_features(
    time_start: float,
    offset: float,
    stride: float,
    window_size: float,
    combined_baseline: dict[Any, np.ndarray],
    gloc: np.ndarray,
    trial_column: np.ndarray,
    time_column: np.ndarray,
    combined_baseline_names: list[str],
    baseline_names_v0: list[str] | dict[str, list[str]],
    baseline_v0: dict[Any, np.ndarray],
    feature_groups: Sequence[str],
    output_feature_dtype: Any = np.float32,
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    """Window all per-trial baseline features and labels in a single pass."""
    dtype = np.dtype(output_feature_dtype)
    trial_ids = pd.unique(trial_column)
    if len(trial_ids) == 0 or not combined_baseline:
        return (
            np.zeros((0, 1), dtype=dtype),
            np.zeros((0, 0), dtype=dtype),
            [],
            np.array([], dtype=object),
        )

    if isinstance(baseline_names_v0, dict):
        baseline_names_v0 = baseline_names_v0.get("v0", [])

    base_names = (
        [f"{s}_mean" for s in combined_baseline_names]
        + [f"{s}_stddev" for s in combined_baseline_names]
        + [f"{s}_max" for s in combined_baseline_names]
        + [f"{s}_range" for s in combined_baseline_names]
    )

    has_eye = "eyetracking" in feature_groups
    has_ecg = "ECG" in feature_groups
    has_cog = "cognitive" in feature_groups
    if has_eye:
        idx_left = baseline_names_v0.index("Pupil diameter left [mm] - Tobii_v0")
        idx_right = baseline_names_v0.index("Pupil diameter right [mm] - Tobii_v0")
        base_names.extend(_EYETRACKING_WINDOW_FEATURES)
    if has_ecg:
        idx_hr = baseline_names_v0.index("HR (bpm) - Equivital_v0")
        base_names.extend(["HRV (SDNN)", "HRV (RMSSD)"])
    if has_cog:
        idx_rt = baseline_names_v0.index("RespTime - Cog_v0")
        idx_corr = baseline_names_v0.index("Correct - Cog_v0")
        base_names.append("Cognitive IES")

    n_base = len(combined_baseline_names)
    n_extra = (8 if has_eye else 0) + (2 if has_ecg else 0) + (1 if has_cog else 0)
    n_cols = 4 * n_base + n_extra
    time_all = np.asarray(time_column)
    gloc_all = np.asarray(gloc)

    y_blocks: list[np.ndarray] = []
    x_blocks: list[np.ndarray] = []
    trial_blocks: list[np.ndarray] = []

    for tid in trial_ids:
        trial_mask = trial_column == tid
        feat_masks, gloc_masks = iter_trial_windows(
            time_all[trial_mask], time_start, stride, window_size, offset
        )
        n_win = len(feat_masks)
        if n_win == 0:
            continue

        trial_base = combined_baseline[tid]
        trial_v0 = baseline_v0[tid] if (has_eye or has_ecg or has_cog) else None
        trial_gloc = gloc_all[trial_mask]

        x_trial = np.zeros((n_win, n_cols), dtype=np.float64)
        y_trial = np.zeros((n_win, 1), dtype=np.float64)

        for j, (f_mask, g_mask) in enumerate(zip(feat_masks, gloc_masks)):
            win = trial_base[f_mask]
            w_max = np.nanmax(win, axis=0)
            x_trial[j, :n_base] = np.nanmean(win, axis=0)
            x_trial[j, n_base : 2 * n_base] = np.nanstd(win, axis=0)
            x_trial[j, 2 * n_base : 3 * n_base] = w_max
            x_trial[j, 3 * n_base : 4 * n_base] = w_max - np.nanmin(win, axis=0)
            y_trial[j, 0] = np.any(trial_gloc[g_mask])

            if trial_v0 is not None:
                col_off = 4 * n_base
                v0_win = trial_v0[f_mask]
                if has_eye:
                    left = v0_win[:, idx_left]
                    right = v0_win[:, idx_right]
                    left_diff = np.append(np.diff(left), np.nan)
                    right_diff = np.append(np.diff(right), np.nan)
                    x_trial[j, col_off : col_off + 8] = [
                        (window_size / 2) * (left[-1] + left[0]),
                        (window_size / 2) * (right[-1] + right[0]),
                        np.nanmean(left_diff),
                        np.nanmean(right_diff),
                        np.nanmax(left_diff),
                        np.nanmax(right_diff),
                        np.nansum(left_diff),
                        np.nansum(right_diff),
                    ]
                    col_off += 8
                if has_ecg:
                    rr = 60000 / v0_win[:, idx_hr]
                    x_trial[j, col_off : col_off + 2] = [
                        np.nanstd(rr),
                        np.sqrt(np.nanmean(np.diff(rr) ** 2)),
                    ]
                    col_off += 2
                if has_cog:
                    x_trial[j, col_off] = np.nanmean(v0_win[:, idx_rt]) / np.nanmean(
                        v0_win[:, idx_corr]
                    )

        y_blocks.append(y_trial.astype(dtype))
        x_blocks.append(x_trial.astype(dtype))
        trial_blocks.append(np.full(n_win, tid, dtype=object))

    if not y_blocks:
        return (
            np.zeros((0, 1), dtype=dtype),
            np.zeros((0, 0), dtype=dtype),
            [],
            np.array([], dtype=object),
        )
    return (
        np.vstack(y_blocks),
        np.vstack(x_blocks),
        base_names,
        np.concatenate(trial_blocks),
    )


def standardize_raw_features(
    x_raw: np.ndarray,
    trial_id_per_row: np.ndarray,
    train_mask: np.ndarray,
    standardize_s1: bool = True,
) -> tuple[np.ndarray, GlobalStandardizer, TrialAwareStandardizer | None]:
    """Fit fold-aware global (s2) and optional trial-aware (s1) z-scorers on training rows."""
    x_raw_f64 = np.asarray(x_raw, dtype=np.float64)
    global_standardizer = GlobalStandardizer().fit(x_raw_f64[train_mask])
    s2_features = global_standardizer.transform(x_raw_f64)

    if standardize_s1:
        trial_standardizer = TrialAwareStandardizer().fit(
            x_raw_f64, trial_id_per_row, train_mask
        )
        s1_features = trial_standardizer.transform(x_raw_f64, trial_id_per_row)
        return np.hstack([s1_features, s2_features]), global_standardizer, trial_standardizer

    return s2_features, global_standardizer, None


class DataPipeline:
    """Single entry point for preparing fold-aware train/test splits for GLOC models."""

    def __init__(self, config: dict[str, Any]) -> None:
        self._config = config
        self._random_seed: int | None = None
        self._model_type: ModelType | None = None

    def set_random_seed(self, random_seed: int) -> None:
        """Set the random seed for splitting and imputation."""
        self._random_seed = random_seed

    def set_model_type(self, model_type: ModelType) -> None:
        """Set the ModelType (`afe_filter`, `feature_set`) before calling `get_data`."""
        self._model_type = model_type

    def _resolved_seed(self) -> int:
        return 0 if self._random_seed is None else self._random_seed

    def get_data(
        self,
        model: BaseModel,
        kfold_id: int | None = None,
        num_splits: int | None = None,
        feature_streams: list[str] | None = None,
        traditional_feature_selection: Literal["cache", "raw"] = "cache",
        return_feature_names: bool = False,
        save_preprocessing_artifacts_path: str | None = None,
        horizons: dict[float, int] | None = None,
    ) -> Any:
        """Prepare fold-aware train/test arrays for either traditional or advanced models."""
        if self._model_type is None:
            raise ValueError(
                "model_type must be set on DataPipeline before calling get_data(). "
                "Call pipeline.set_model_type() first."
            )
        if kfold_id is None or num_splits is None:
            kind = "Traditional" if model.is_traditional_model else "Advanced"
            raise ValueError(
                f"{kind} pipeline requires kfold_id and num_splits for fold-aware "
                f"standardization. Got kfold_id={kfold_id}, num_splits={num_splits}."
            )

        if model.is_traditional_model:
            standardize_s1 = self._config["traditional_data_parameters"].get(
                "standardize_s1", True
            )
            return self._prepare_traditional(
                model=model,
                kfold_id=kfold_id,
                num_splits=num_splits,
                feature_streams=feature_streams,
                traditional_feature_selection=traditional_feature_selection,
                return_feature_names=return_feature_names,
                save_preprocessing_artifacts_path=save_preprocessing_artifacts_path,
                horizons=horizons,
                standardize_s1=standardize_s1,
            )

        return self._prepare_advanced(
            model=model,
            kfold_id=kfold_id,
            num_splits=num_splits,
            feature_streams=feature_streams,
            horizons=horizons,
        )

    def _get_data_locations(self) -> dict[str, Any]:
        data_path = _resolve_from_source_dir(self._config["data_path"])
        main_data_file = self._config.get("main_data_file") or DEFAULT_MAIN_DATA_FILE
        eeg_dir = "GLOC_GOR_EEG_data_participants_1-13"
        eeg_list = [
            os.path.join(
                data_path, eeg_dir, f"GLOC_{p:02d}_DC{t}_25Hz_EEG_power_wMAR.xlsx"
            )
            for p, trials in _EEG_PARTICIPANT_TRIALS.items()
            for t in trials
        ]
        baseline_eeg_list = [
            os.path.join(data_path, f"GLOC_EEG_baseline_{band}_noAFE1.csv")
            for band in _EEG_BASELINE_BANDS
        ]
        return {
            "main": os.path.join(data_path, main_data_file),
            "baseline": os.path.join(data_path, "ParticipantBaseline.csv"),
            "demographic": os.path.join(data_path, "GLOC_Effectiveness_Final.csv"),
            "eeg_list": eeg_list,
            "baseline_eeg_processed_list": baseline_eeg_list,
        }

    def _load_data(
        self,
        file_paths: dict[str, Any],
        output_feature_dtype: Any = np.float32,
    ) -> pd.DataFrame:
        dtype = np.dtype(output_feature_dtype)
        main_path = Path(file_paths["main"])
        pickle_path = main_path.with_suffix(".pkl")

        if not pickle_path.is_file():
            logger.info("Pickle not found at %s. Loading from CSV and caching.", pickle_path)
            gloc_data = pd.read_csv(main_path)
            gloc_data.to_pickle(pickle_path)
        else:
            logger.info("Loading data from pickle at %s.", pickle_path)
            gloc_data = pd.read_pickle(pickle_path)

        gloc_data = self._slot_gor_eeg(file_paths["eeg_list"], gloc_data, dtype)
        gloc_data["condition"] = gloc_data["condition"].map({"N": 0, "AFE": 1})
        gloc_data = gloc_data.rename(columns={"condition": "AFE_indicator"})

        float64_cols = gloc_data.select_dtypes(include="float64").columns
        if len(float64_cols) > 0:
            gloc_data = gloc_data.astype({col: dtype for col in float64_cols}).copy()

        split_ids = gloc_data["trial_id"].astype(str).str.split("-", n=1, expand=True)
        gloc_data["subject"] = split_ids[0]
        gloc_data["trial"] = split_ids[1]
        return gloc_data

    def _slot_gor_eeg(
        self,
        eeg_files: list[str],
        gloc_data: pd.DataFrame,
        output_feature_dtype: np.dtype,
    ) -> pd.DataFrame:
        if not eeg_files:
            return gloc_data

        trial_indices_map = gloc_data.groupby("trial_id", sort=False).indices
        event_validated = gloc_data["event_validated"].to_numpy()
        trial_ids = gloc_data["trial_id"].to_numpy()
        begin_mask = event_validated == "begin GOR"
        begin_idx_map = (
            pd.Series(np.flatnonzero(begin_mask), index=trial_ids[begin_mask])
            .groupby(level=0, sort=False)
            .first()
            .to_dict()
        )

        for current_file in eeg_files:
            match = re.search(r"GLOC_(\d{2})_DC(\d+)", os.path.basename(current_file))
            if not match:
                logger.warning("Could not parse trial ID from filename: %s", current_file)
                continue
            corresponding_trial = f"{match.group(1)}-0{match.group(2)}"

            band_dfs = {
                band: pd.read_excel(current_file, sheet_name=band).iloc[:, :-1]
                for band in _EEG_BASELINE_BANDS
            }
            trial_indices = trial_indices_map.get(corresponding_trial)
            if trial_indices is None:
                logger.warning("Could not find trial %s in data.", corresponding_trial)
                continue
            index_begin_gor = begin_idx_map.get(corresponding_trial)
            if index_begin_gor is None:
                logger.warning("Could not find 'begin GOR' for trial %s.", corresponding_trial)
                continue

            start_pos = np.searchsorted(trial_indices, index_begin_gor)
            n_rows = len(band_dfs["delta"])
            trial_indexer = trial_indices[start_pos : start_pos + n_rows]
            column_names = band_dfs["delta"].columns
            for band in _EEG_BASELINE_BANDS:
                cols = [f"{c}_{band} - EEG" for c in column_names]
                gloc_data.loc[trial_indexer, cols] = band_dfs[band].to_numpy(
                    dtype=output_feature_dtype
                )

        return gloc_data

    def _load_base_arrays(
        self,
        model_type: ModelType,
        feature_groups: Sequence[str],
        output_feature_dtype: np.dtype,
        *,
        remove_nan_trials: bool,
        subject_to_analyze: str | None,
        trial_to_analyze: str | None,
        analysis_type: int,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        dict[str, Any],
        dict[str, list[str]],
        dict[str, Any],
        list[str],
    ]:
        file_paths = self._get_data_locations()
        gloc_data = self._load_data(file_paths, output_feature_dtype)

        if analysis_type == 0:
            mask = (gloc_data["subject"] == subject_to_analyze) & (
                gloc_data["trial"] == trial_to_analyze
            )
            gloc_data = gloc_data[mask]
        elif analysis_type == 1:
            gloc_data = gloc_data[gloc_data["subject"] == subject_to_analyze]

        gloc_data = apply_feature_processing(gloc_data, feature_groups, file_paths)
        features: dict[str, list[str]] = {"All": [], "Phys": [], "ECG": [], "EEG": []}
        for group_name in feature_groups:
            names = get_feature_names(group_name, model_type)
            features["All"].extend(names)
            if group_name in _PHYS_GROUPS:
                features["Phys"].extend(names)
            if group_name == "ECG":
                features["ECG"].extend(names)
            if group_name == "processedEEG":
                features["EEG"].extend(names)

        raw_unprocessed_features = [
            f for f in features["All"] if not f.startswith("participant_")
        ]

        event_vals = gloc_data["event_validated"].to_numpy()
        trial_ids_raw = gloc_data["trial_id"].to_numpy()
        gloc_labels = np.zeros(len(gloc_data))
        gloc_indices = np.where(event_vals == "GLOC")[0]
        rtc_indices = np.where(event_vals == "return to consciousness")[0]
        for start, end in zip(gloc_indices, rtc_indices):
            if trial_ids_raw[start] == trial_ids_raw[end]:
                gloc_labels[start:end] = 1

        if model_type.afe_filter != "Complete":
            trial_has_afe = gloc_data.groupby(["subject", "trial"])[
                "AFE_indicator"
            ].transform("max")
            keep_mask = trial_has_afe != 1
            gloc_data = gloc_data.loc[keep_mask].reset_index(drop=True)
            gloc_labels = gloc_labels[keep_mask]

        if remove_nan_trials:
            all_features = features["All"]
            grouped = (
                gloc_data[all_features]
                .isna()
                .groupby([gloc_data["subject"], gloc_data["trial"]], sort=False)
            )
            bad_trials = grouped.all().any(axis=1)
            group_ids = (
                gloc_data.groupby(["subject", "trial"], sort=False).ngroup().to_numpy()
            )
            keep_mask = ~bad_trials.to_numpy()[group_ids]
            gloc_data = gloc_data.loc[keep_mask].reset_index(drop=True)
            gloc_labels = gloc_labels[keep_mask]
            n_total = int(bad_trials.shape[0])
            n_bad = int(bad_trials.sum())
            logger.info(
                "%d trials with all NaNs for at least one feature out of %d trials. %d remaining.",
                n_bad,
                n_total,
                n_total - n_bad,
            )

        trial_id_arr = gloc_data["trial_id"].to_numpy()
        codes, _ = pd.factorize(trial_id_arr, sort=False)
        metadata: dict[str, Any] = {
            "trial_id": trial_id_arr,
            "trial_ints": (codes + 1).astype(np.uint8),
            "Time (s)": gloc_data["Time (s)"].to_numpy(dtype=output_feature_dtype),
            "event_validated": gloc_data["event_validated"].to_numpy(dtype=str),
            "subject": gloc_data["subject"].to_numpy(dtype=str),
            "AFE_indicator": gloc_data["AFE_indicator"]
            .to_numpy(dtype=np.bool_)
            .reshape(-1, 1),
        }
        x_raw = np.asarray(
            gloc_data[features["All"]].to_numpy(dtype=output_feature_dtype),
            dtype=output_feature_dtype,
        )
        y_labels = gloc_labels.astype(np.bool_)
        return x_raw, y_labels, metadata, features, file_paths, raw_unprocessed_features

    def _compute_combined_baselines(
        self,
        x_raw: np.ndarray,
        metadata: dict[str, Any],
        baseline_window: float,
        baseline_methods: list[str],
        features: dict[str, list[str]],
        file_paths: dict[str, Any],
        model_type: ModelType,
    ) -> tuple[
        dict[Any, np.ndarray],
        list[str],
        dict[Any, np.ndarray],
        list[str],
        np.ndarray,
    ]:
        participant_baseline = pd.read_csv(file_paths["baseline"])
        participant_rhr = participant_baseline["resting HR [seated]"][:-1]
        participant_rhr.index = [f"{i:02d}" for i in range(1, 14)]

        eeg_baseline_data: dict[str, pd.DataFrame] = {}
        for filepath in file_paths["baseline_eeg_processed_list"]:
            df = pd.read_csv(filepath)
            df.index = [f"{i:02d}" for i in range(1, 14)]
            band = os.path.basename(filepath).split("_")[3]
            eeg_baseline_data[band] = df

        phys_set, ecg_set, eeg_set = (
            set(features["Phys"]),
            set(features["ECG"]),
            set(features["EEG"]),
        )
        phys_indices = [i for i, f in enumerate(features["All"]) if f in phys_set]
        ecg_indices = [i for i, f in enumerate(features["All"]) if f in ecg_set]
        eeg_indices = [i for i, f in enumerate(features["All"]) if f in eeg_set]

        return compute_baselines(
            baseline_methods,
            trial_column=metadata["trial_id"],
            time_column=metadata["Time (s)"],
            event_validated_column=metadata["event_validated"],
            subject_column=metadata["subject"],
            data_by_features={
                "All": x_raw,
                "Phys": x_raw[:, phys_indices],
                "ECG": x_raw[:, ecg_indices],
                "EEG": x_raw[:, eeg_indices],
            },
            features=features,
            baseline_window=baseline_window,
            model_type=model_type,
            participant_seated_rhr=participant_rhr,
            eeg_baseline_data=eeg_baseline_data,
        )

    def _resolve_advanced_impute_path(self, impute_file_name: str, kfold_id: int) -> str:
        data_path = _resolve_from_source_dir(self._config["data_path"])
        processed_dir = Path(data_path) / "Processed Data"
        base_name = Path(impute_file_name)
        if base_name.suffix:
            file_name = f"advanced_{base_name.stem}_kfold_{kfold_id}{base_name.suffix}"
        else:
            file_name = f"advanced_{base_name.name}_kfold_{kfold_id}.pkl"
        return str((processed_dir / file_name).resolve())

    def _resolve_select_features(
        self, model_type: ModelType, classifier_name: str
    ) -> list[str]:
        root = self._config["sensor_ablation"]["training"]["median_hyperparameters_folder"]
        json_path = os.path.join(
            root,
            f"{model_type.afe_filter}_{model_type.feature_set}",
            classifier_name,
            "median_hyperparameters.json",
        )
        with open(json_path, "r") as f:
            return json.load(f)["selected_features"]

    def _prepare_advanced(
        self,
        *,
        model: BaseModel,
        kfold_id: int,
        num_splits: int,
        feature_streams: list[str] | None,
        horizons: dict[float, int] | None,
    ) -> tuple[np.ndarray, np.ndarray, Any, Any, list[str]]:
        del model  # model_type & config fully specify advanced data prep
        assert self._model_type is not None
        model_type = self._model_type

        if kfold_id < 0 or kfold_id >= num_splits:
            raise ValueError(
                f"Fold index {kfold_id} out of range (must be between 0 and {num_splits - 1})"
            )

        shared = self._config["shared_data_parameters"]
        adv = self._config["advanced_data_parameters"]
        output_dtype = np.dtype(shared["output_feature_dtype"])
        horizon = adv.get("horizon", 0)
        if horizon < 0:
            raise ValueError(f"horizon must be >= 0, got {horizon}")

        impute_phase = parse_impute_phase(shared.get("impute_phase", "none"))
        impute_file_name = shared.get("impute_file_name", "imputed_data.pkl")
        save_impute = shared.get("save_impute", False)
        load_impute = shared.get("load_impute", False)
        n_neighbors = adv["n_neighbors"]
        baseline_window = adv["baseline_window"]
        random_seed = self._resolved_seed()

        feature_groups = FEATURE_GROUPS_BY_MODEL_TYPE[model_type]
        baseline_methods = BASELINING_CHARACTERISTICS_BY_MODEL_TYPE[model_type.afe_filter]

        x_raw, y_labels, metadata, features, file_paths, _ = self._load_base_arrays(
            model_type,
            feature_groups,
            output_dtype,
            remove_nan_trials=shared["remove_NaN_trials"],
            subject_to_analyze=shared["subject_to_analyze"],
            trial_to_analyze=shared["trial_to_analyze"],
            analysis_type=shared["analysis_type"],
        )

        if impute_phase == "pre_feature":
            impute_path = self._resolve_advanced_impute_path(impute_file_name, kfold_id)
            if load_impute and os.path.exists(impute_path):
                with open(impute_path, "rb") as f:
                    x_raw = pickle.load(f)
                logger.info("Loaded imputed data from %s.", impute_path)
            else:
                gkf = StratifiedGroupKFold(n_splits=num_splits, shuffle=False)
                train_idx, test_idx = next(
                    islice(
                        gkf.split(x_raw, y_labels, metadata["trial_ints"]),
                        kfold_id,
                        kfold_id + 1,
                    )
                )
                x_raw = knn_impute_train_test(
                    x_raw, train_idx, test_idx, n_neighbors, random_seed
                )
                if save_impute:
                    impute_dir = os.path.dirname(impute_path)
                    if impute_dir:
                        os.makedirs(impute_dir, exist_ok=True)
                    with open(impute_path, "wb") as f:
                        pickle.dump(x_raw, f)
                    logger.info("Saved imputed data to %s.", impute_path)

        combined_baseline, combined_names, _, _, trial_order = (
            self._compute_combined_baselines(
                x_raw,
                metadata,
                baseline_window,
                baseline_methods,
                features,
                file_paths,
                model_type,
            )
        )

        x_mat = np.concatenate(
            [combined_baseline[tid] for tid in trial_order], axis=0
        ).astype(output_dtype)
        baseline_suffixes = frozenset(baseline_methods)
        ue_indices = [
            i
            for i, name in enumerate(combined_names)
            if name in _UNENGINEERED_STREAMS
            or _is_baselined_stream(name, baseline_suffixes)
        ]
        x_feats = x_mat[:, ue_indices]
        all_features = [combined_names[i] for i in ue_indices]

        trial_ids_for_rows = np.concatenate(
            [np.full(combined_baseline[tid].shape[0], tid, dtype=object) for tid in trial_order]
        )
        codes, _ = pd.factorize(trial_ids_for_rows, sort=False)
        trial_ints = (codes + 1).astype(np.uint8)

        x_feats, all_features = remove_constant_columns(x_feats, all_features)
        if model_type.afe_filter == "Complete" and model_type.feature_set == "Explicit":
            x_feats = np.hstack([x_feats, metadata["AFE_indicator"].reshape(-1, 1)])

        if impute_phase == "post_feature_remove_rows":
            x_feats, y_labels, all_features, keep_rows = drop_nan_columns_and_rows(
                x_feats, y_labels, all_features
            )
            trial_ints = trial_ints[keep_rows]

        gkf = StratifiedGroupKFold(n_splits=num_splits, shuffle=False)
        train_idx, test_idx = next(
            islice(gkf.split(x_feats, y_labels, trial_ints), kfold_id, kfold_id + 1)
        )

        if impute_phase == "post_feature_knn":
            x_feats = knn_impute_train_test(
                x_feats, train_idx, test_idx, n_neighbors, random_seed
            )

        scaler = StandardScaler()
        x_train_scaled = scaler.fit_transform(x_feats[train_idx])
        x_test_scaled = scaler.transform(x_feats[test_idx])

        x_train = np.hstack([x_train_scaled, trial_ints[train_idx].reshape(-1, 1)])
        x_test = np.hstack([x_test_scaled, trial_ints[test_idx].reshape(-1, 1)])
        y_train: Any = y_labels[train_idx]
        y_test: Any = y_labels[test_idx]

        if horizons is not None:
            if horizon > 0:
                logger.warning(
                    "advanced horizon=%d is ignored because horizons=%s were requested",
                    horizon,
                    horizons,
                )
            train_trial_ids = x_train[:, -1]
            test_trial_ids = x_test[:, -1]
            y_train = {
                h: shift_labels_by_samples(y_train, train_trial_ids, n_samples)
                for h, n_samples in horizons.items()
            }
            y_test = {
                h: shift_labels_by_samples(y_test, test_trial_ids, n_samples)
                for h, n_samples in horizons.items()
            }
        elif horizon > 0:
            y_train = shift_labels_by_samples(y_train, x_train[:, -1], horizon)
            y_test = shift_labels_by_samples(y_test, x_test[:, -1], horizon)

        if feature_streams:
            filtered = apply_sensor_ablation(all_features, feature_streams)
            col_indices = [all_features.index(name) for name in filtered]
            x_train = np.hstack([x_train[:, col_indices], x_train[:, -1:]])
            x_test = np.hstack([x_test[:, col_indices], x_test[:, -1:]])
            all_features = filtered

        return x_train, x_test, y_train, y_test, all_features

    def _prepare_traditional(
        self,
        *,
        model: BaseModel,
        kfold_id: int,
        num_splits: int,
        feature_streams: list[str] | None,
        traditional_feature_selection: Literal["cache", "raw"],
        return_feature_names: bool,
        save_preprocessing_artifacts_path: str | None,
        horizons: dict[float, int] | None,
        standardize_s1: bool,
    ) -> Any:
        assert self._model_type is not None
        model_type = self._model_type

        if kfold_id < 0 or kfold_id >= num_splits:
            raise ValueError(f"Fold {kfold_id} is out of range [0, {num_splits - 1}].")

        hyperparameters = model.data_pipeline_hyperparameters
        required_keys = {
            "baseline_window",
            "window_size",
            "stride",
            "feature_reduction_type",
            "baseline_methods_to_use",
            "imbalance_type",
        }
        missing_keys = sorted(required_keys - set(hyperparameters.keys()))
        if missing_keys:
            raise ValueError(
                f"Traditional hyperparameters for {model.name} are missing required keys: {missing_keys}"
            )

        baseline_window = hyperparameters["baseline_window"]
        window_size = hyperparameters["window_size"]
        stride = hyperparameters["stride"]
        baseline_methods = hyperparameters["baseline_methods_to_use"]
        if model_type.afe_filter == "Complete":
            baseline_methods = BASELINING_CHARACTERISTICS_BY_MODEL_TYPE["Complete"]
        feature_groups = FEATURE_GROUPS_BY_MODEL_TYPE[model_type]

        shared = self._config["shared_data_parameters"]
        trad = self._config["traditional_data_parameters"]
        output_dtype = np.dtype(shared["output_feature_dtype"])
        backstep = trad["backstep"]
        data_rate = trad["data_rate"]
        offset = trad["offset"]
        time_start = trad["time_start"]
        random_seed = self._resolved_seed()

        x_raw_base, y_labels, metadata, features, file_paths, raw_unprocessed_features = (
            self._load_base_arrays(
                model_type,
                feature_groups,
                output_dtype,
                remove_nan_trials=shared["remove_NaN_trials"],
                subject_to_analyze=shared["subject_to_analyze"],
                trial_to_analyze=shared["trial_to_analyze"],
                analysis_type=shared["analysis_type"],
            )
        )

        unshifted_gloc_labels = y_labels.copy()
        gloc_labels = shift_labels_by_samples(
            y_labels, metadata["trial_id"], int(backstep * data_rate)
        )

        combined_baseline, combined_names, baseline_v0, baseline_names_v0, _ = (
            self._compute_combined_baselines(
                x_raw_base,
                metadata,
                baseline_window,
                baseline_methods,
                features,
                file_paths,
                model_type,
            )
        )

        y_windows, x_windowed_raw, base_names, trial_id_per_row = window_trial_features(
            time_start,
            offset,
            stride,
            window_size,
            combined_baseline,
            gloc_labels,
            metadata["trial_id"],
            metadata["Time (s)"],
            combined_names,
            baseline_names_v0,
            baseline_v0,
            feature_groups,
            output_feature_dtype=output_dtype,
        )

        skf = StratifiedKFold(n_splits=num_splits, shuffle=True, random_state=random_seed)
        train_idx_pre, _ = next(
            islice(skf.split(y_windows, y_windows.ravel()), kfold_id, kfold_id + 1)
        )
        train_mask_pre = np.zeros(y_windows.shape[0], dtype=bool)
        train_mask_pre[train_idx_pre] = True

        x_std, global_std, trial_std = standardize_raw_features(
            x_windowed_raw, trial_id_per_row, train_mask_pre, standardize_s1=standardize_s1
        )
        x_mat = x_std.astype(output_dtype)

        if standardize_s1:
            feature_names = [f"{name}_s1" for name in base_names] + [
                f"{name}_s2" for name in base_names
            ]
        else:
            feature_names = [f"{name}_s2" for name in base_names]

        if model_type.afe_filter == "Complete" and model_type.feature_set == "Explicit":
            afe_windowed = _reduce_trial_windows(
                time_start,
                offset,
                stride,
                window_size,
                metadata["AFE_indicator"][:, 0],
                metadata["trial_id"],
                metadata["Time (s)"],
                np.nanmax,
                use_gloc_window=False,
                output_feature_dtype=np.bool_,
            )
            x_mat = np.hstack([x_mat, afe_windowed])
            feature_names.append("AFE_indicator_windowed")

        all_raw_features = list(feature_names)

        if traditional_feature_selection == "cache":
            cached_features = self._resolve_select_features(model_type, model.name)
            translated = [
                f.replace("condition", "AFE_indicator") for f in cached_features
            ]
            feature_index = {name: i for i, name in enumerate(feature_names)}
            selected_indices = [feature_index[name] for name in translated]
            x_mat, select_features = remove_constant_columns(
                x_mat[:, selected_indices], translated
            )
        elif traditional_feature_selection == "raw":
            x_mat, select_features = remove_constant_columns(x_mat, list(feature_names))
        else:
            raise ValueError(
                f"Unknown traditional_feature_selection: {traditional_feature_selection!r}"
            )

        x_mat, y_clean, select_features, keep_rows = drop_nan_columns_and_rows(
            x_mat, y_windows, select_features
        )
        x_mat = np.asarray(x_mat)
        y_clean = np.ravel(y_clean)

        train_mask_post = train_mask_pre[keep_rows]
        train_idx = np.where(train_mask_post)[0]
        test_idx = np.where(~train_mask_post)[0]
        if train_idx.size == 0 or test_idx.size == 0:
            raise RuntimeError(
                f"Fold {kfold_id}/{num_splits} produced an empty train or test split after "
                f"NaN processing (train={train_idx.size}, test={test_idx.size})."
            )

        X_train = x_mat[train_idx]
        X_test = x_mat[test_idx]
        y_train: Any = y_clean[train_idx]
        y_test: Any = y_clean[test_idx]

        if horizons is not None:
            logger.info("Building windowed labels for horizons (samples): %s", horizons)
            y_train_by_horizon: dict[float, np.ndarray] = {}
            y_test_by_horizon: dict[float, np.ndarray] = {}
            for horizon_key, n_samples in horizons.items():
                shifted_labels = shift_labels_by_samples(
                    unshifted_gloc_labels, metadata["trial_id"], n_samples
                )
                y_horizon = window_labels(
                    time_start,
                    offset,
                    stride,
                    window_size,
                    shifted_labels,
                    metadata["trial_id"],
                    metadata["Time (s)"],
                    output_feature_dtype=output_dtype,
                )
                if y_horizon.shape[0] != y_windows.shape[0]:
                    raise RuntimeError(
                        f"Horizon {horizon_key} produced {y_horizon.shape[0]} windows but the "
                        f"feature matrix has {y_windows.shape[0]}. Label/feature alignment is broken."
                    )
                y_horizon_clean = np.ravel(y_horizon[keep_rows])
                y_train_by_horizon[horizon_key] = y_horizon_clean[train_idx]
                y_test_by_horizon[horizon_key] = y_horizon_clean[test_idx]
            y_train, y_test = y_train_by_horizon, y_test_by_horizon

        if feature_streams:
            filtered_features = apply_sensor_ablation(select_features, feature_streams)
            col_indices = [select_features.index(f) for f in filtered_features]
            X_train = X_train[:, col_indices]
            X_test = X_test[:, col_indices]
            select_features = filtered_features

        if save_preprocessing_artifacts_path is not None:
            active_indices = [
                all_raw_features.index(f)
                for f in select_features
                if f in all_raw_features
            ]
            dropped_features = [
                f for f in all_raw_features if f not in set(select_features)
            ]
            artifacts = {
                "s1_pooled_mean": (
                    trial_std._pooled_mean.tolist()
                    if trial_std is not None and trial_std._pooled_mean is not None
                    else []
                ),
                "s1_pooled_std": (
                    trial_std._pooled_std.tolist()
                    if trial_std is not None and trial_std._pooled_std is not None
                    else []
                ),
                "s2_global_mean": (
                    global_std.mean_.tolist() if global_std.mean_ is not None else []
                ),
                "s2_global_std": (
                    global_std.std_.tolist() if global_std.std_ is not None else []
                ),
                "raw_feature_names": raw_unprocessed_features,
                "engineered_feature_names": all_raw_features,
                "active_feature_names": select_features,
                "active_indices": active_indices,
                "dropped_feature_names": dropped_features,
            }
            artifacts_dir = os.path.dirname(
                os.path.abspath(save_preprocessing_artifacts_path)
            )
            if artifacts_dir:
                os.makedirs(artifacts_dir, exist_ok=True)
            with open(save_preprocessing_artifacts_path, "w") as f:
                json.dump(artifacts, f, indent=2)
            logger.info(
                "Saved preprocessing artifacts to %s", save_preprocessing_artifacts_path
            )

        if return_feature_names:
            return X_train, X_test, y_train, y_test, select_features
        return X_train, X_test, y_train, y_test
