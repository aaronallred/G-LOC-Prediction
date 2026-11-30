from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd

from src.model_type import ModelType

BaselineMode = Literal["div", "sub"]
BaselineResult = tuple[dict[Any, np.ndarray], dict[Any, np.ndarray], dict[Any, np.ndarray], list[str]]

_EEG_SUFFIX_TO_BAND: dict[str, str] = {
    "delta - EEG": "delta",
    "theta - EEG": "theta",
    "alpha - EEG": "alpha",
    "beta - EEG": "beta",
}


def _resolve_trial_ids(trial_column: np.ndarray, trial_ids: np.ndarray | None = None) -> np.ndarray:
    if trial_ids is None:
        return np.asarray(pd.unique(trial_column))
    return trial_ids


def _feature_names_with_suffix(feature_names: list[str], suffix: str) -> list[str]:
    return [f"{name}_{suffix}" for name in feature_names]


def _compute_derivative_stack(values: np.ndarray, time: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    first_derivative = np.gradient(values, time, axis=0)
    second_derivative = np.gradient(first_derivative, time, axis=0)
    return first_derivative, second_derivative


def _store_trial_result(
    trial_id: Any,
    baselined: np.ndarray,
    time_slice: np.ndarray,
    out_base: dict[Any, np.ndarray],
    out_d1: dict[Any, np.ndarray],
    out_d2: dict[Any, np.ndarray],
) -> None:
    out_base[trial_id] = baselined
    d1, d2 = _compute_derivative_stack(baselined, time_slice)
    out_d1[trial_id] = d1
    out_d2[trial_id] = d2


def _prepare_eeg_feature_meta(
    all_features_eeg: list[str], eeg_baseline_delta: pd.DataFrame
) -> tuple[dict[str, int], list[tuple[int, str, str]]]:
    channel_to_index = {name: idx for idx, name in enumerate(eeg_baseline_delta.columns)}
    feature_meta = []
    for col, column_name in enumerate(all_features_eeg):
        channel_name, frequency_suffix = column_name.split("_", maxsplit=1)
        feature_meta.append((col, channel_name, frequency_suffix))
    return channel_to_index, feature_meta


def create_v0_baseline(
    trial_column: np.ndarray,
    time_column: np.ndarray,
    values: np.ndarray,
    feature_names: list[str],
    trial_ids: np.ndarray | None = None,
) -> BaselineResult:
    """Compute unbaselined (v0) values and derivatives per trial."""
    resolved_trials = _resolve_trial_ids(trial_column, trial_ids)
    time_array = np.asarray(time_column)
    out_base: dict[Any, np.ndarray] = {}
    out_d1: dict[Any, np.ndarray] = {}
    out_d2: dict[Any, np.ndarray] = {}
    names = _feature_names_with_suffix(feature_names, "v0")

    for trial_id in resolved_trials:
        trial_mask = trial_column == trial_id
        _store_trial_result(
            trial_id,
            np.array(values[trial_mask]),
            time_array[trial_mask],
            out_base,
            out_d1,
            out_d2,
        )

    return out_base, out_d1, out_d2, names


def _trial_baseline(
    mode: BaselineMode,
    baseline_window: float,
    trial_column: np.ndarray,
    time_column: np.ndarray,
    values: np.ndarray,
    feature_names: list[str],
    suffix: str,
    trial_ids: np.ndarray | None = None,
) -> BaselineResult:
    resolved_trials = _resolve_trial_ids(trial_column, trial_ids)
    time_array = np.asarray(time_column)
    out_base: dict[Any, np.ndarray] = {}
    out_d1: dict[Any, np.ndarray] = {}
    out_d2: dict[Any, np.ndarray] = {}
    names = _feature_names_with_suffix(feature_names, suffix)

    for trial_id in resolved_trials:
        trial_mask = trial_column == trial_id
        window_mask = (time_array < baseline_window) & trial_mask

        if np.sum(window_mask) == 0:
            baseline_feature = np.ones(values.shape[1]) if mode == "div" else np.zeros(values.shape[1])
        else:
            baseline_feature = np.mean(values[window_mask], axis=0)
            if mode == "div":
                baseline_feature = np.nan_to_num(baseline_feature, nan=1)
                baseline_feature = np.where(baseline_feature == 0, 1, baseline_feature)
            else:
                baseline_feature = np.nan_to_num(baseline_feature, nan=0)

        trial_vals = values[trial_mask]
        baselined = np.array(trial_vals / baseline_feature if mode == "div" else trial_vals - baseline_feature)
        _store_trial_result(trial_id, baselined, time_array[trial_mask], out_base, out_d1, out_d2)

    return out_base, out_d1, out_d2, names


def _ror_baseline(
    mode: BaselineMode,
    baseline_window: float,
    trial_column: np.ndarray,
    time_column: np.ndarray,
    event_validated_column: np.ndarray,
    values: np.ndarray,
    feature_names: list[str],
    suffix: str,
    trial_ids: np.ndarray | None = None,
) -> BaselineResult:
    resolved_trials = _resolve_trial_ids(trial_column, trial_ids)
    time_array = np.asarray(time_column)
    event_array = np.asarray(event_validated_column)
    out_base: dict[Any, np.ndarray] = {}
    out_d1: dict[Any, np.ndarray] = {}
    out_d2: dict[Any, np.ndarray] = {}
    names = _feature_names_with_suffix(feature_names, suffix)

    for trial_id in resolved_trials:
        trial_mask = trial_column == trial_id
        window1_mask = (time_array < baseline_window) & trial_mask
        baseline_period1 = np.mean(values[window1_mask], axis=0)
        current_trial_event = event_array[trial_mask]

        if "begin ROR" in current_trial_event:
            begin_ror_index = np.argwhere(current_trial_event == "begin ROR")
            time_ror = time_array[begin_ror_index][0, 0]
            window2_mask = (time_array > (time_ror - baseline_window)) & (time_array < time_ror) & trial_mask
            baseline_period2 = np.mean(values[window2_mask], axis=0)
            period1_mask = (time_array < (time_ror - baseline_window)) & trial_mask
            period2_mask = (time_array >= (time_ror - baseline_window)) & trial_mask
            if mode == "div":
                part1 = np.array(values[period1_mask] / baseline_period1)
                part2 = np.array(values[period2_mask] / baseline_period2)
            else:
                part1 = np.array(values[period1_mask] - baseline_period1)
                part2 = np.array(values[period2_mask] - baseline_period2)
            baselined = np.vstack((part1, part2))
        else:
            # Preserve legacy v4 non-ROR fallback behavior ('/' rather than '-').
            baselined = np.array(values[trial_mask] / baseline_period1)

        _store_trial_result(trial_id, baselined, time_array[trial_mask], out_base, out_d1, out_d2)

    return out_base, out_d1, out_d2, names


def _rhr_baseline(
    mode: BaselineMode,
    trial_column: np.ndarray,
    time_column: np.ndarray,
    subject_column: np.ndarray,
    values: np.ndarray,
    participant_seated_rhr: pd.Series | None,
    feature_names: list[str],
    suffix: str,
    trial_ids: np.ndarray | None = None,
) -> BaselineResult:
    if participant_seated_rhr is None:
        raise ValueError(f"participant_seated_rhr is required for baseline method '{suffix}'.")

    resolved_trials = _resolve_trial_ids(trial_column, trial_ids)
    time_array = np.asarray(time_column)
    participant_array = np.asarray(subject_column)
    out_base: dict[Any, np.ndarray] = {}
    out_d1: dict[Any, np.ndarray] = {}
    out_d2: dict[Any, np.ndarray] = {}
    names = _feature_names_with_suffix(feature_names, suffix)
    nan_fill = 1 if mode == "div" else 0

    for trial_id in resolved_trials:
        trial_mask = trial_column == trial_id
        current_participant = participant_array[trial_mask][0]
        baseline_feature = np.nan_to_num(participant_seated_rhr[current_participant], nan=nan_fill)
        trial_vals = values[trial_mask]
        baselined = np.array(trial_vals / baseline_feature if mode == "div" else trial_vals - baseline_feature)
        _store_trial_result(trial_id, baselined, time_array[trial_mask], out_base, out_d1, out_d2)

    return out_base, out_d1, out_d2, names


def _eeg_baseline(
    mode: BaselineMode,
    trial_column: np.ndarray,
    time_column: np.ndarray,
    subject_column: np.ndarray,
    values: np.ndarray,
    eeg_baseline_data: dict[str, pd.DataFrame] | None,
    feature_names: list[str],
    suffix: str,
    trial_ids: np.ndarray | None = None,
) -> BaselineResult:
    required_bands = ("delta", "theta", "alpha", "beta")
    if not eeg_baseline_data or any(eeg_baseline_data.get(b) is None for b in required_bands):
        raise ValueError(
            f"eeg_baseline_data with {required_bands} DataFrames is required for baseline method '{suffix}'."
        )

    resolved_trials = _resolve_trial_ids(trial_column, trial_ids)
    time_array = np.asarray(time_column)
    participant_array = np.asarray(subject_column)
    out_base: dict[Any, np.ndarray] = {}
    out_d1: dict[Any, np.ndarray] = {}
    out_d2: dict[Any, np.ndarray] = {}
    names = _feature_names_with_suffix(feature_names, suffix)
    channel_to_index, feature_meta = _prepare_eeg_feature_meta(feature_names, eeg_baseline_data["delta"])

    for trial_id in resolved_trials:
        trial_mask = trial_column == trial_id
        current_participant = participant_array[trial_mask][0]
        band_baselines = {
            band: eeg_baseline_data[band].loc[current_participant].to_numpy()
            for band in required_bands
        }
        current_trial_data = values[trial_mask]
        baselined_trial_data = np.zeros_like(current_trial_data)

        for col, channel_name, frequency_suffix in feature_meta:
            band = _EEG_SUFFIX_TO_BAND.get(frequency_suffix)
            if band is None:
                continue
            baseline_value = band_baselines[band][channel_to_index[channel_name]]
            if baseline_value == 0:
                baselined_trial_data[:, col] = 0
            elif mode == "div":
                baselined_trial_data[:, col] = current_trial_data[:, col] / baseline_value
            else:
                baselined_trial_data[:, col] = current_trial_data[:, col] - baseline_value

        _store_trial_result(
            trial_id, baselined_trial_data, time_array[trial_mask], out_base, out_d1, out_d2
        )

    return out_base, out_d1, out_d2, names


def combine_all_baseline(
    trial_column: np.ndarray,
    baseline: dict[str, dict[Any, np.ndarray]],
    baseline_derivative: dict[str, dict[Any, np.ndarray]],
    baseline_second_derivative: dict[str, dict[Any, np.ndarray]],
    baseline_names: dict[str, list[str]],
    trial_id_in_data: np.ndarray | None = None,
) -> tuple[dict[str, np.ndarray], list[str], np.ndarray]:
    """Combine per-method baselines and derivatives into float32 arrays per trial."""
    resolved_trials = _resolve_trial_ids(trial_column, trial_id_in_data)
    if not baseline:
        return {}, [], resolved_trials

    methods = list(baseline.keys())
    first_method = methods[0]
    first_trial = resolved_trials[0]
    num_cols = sum(baseline[method][first_trial].shape[1] * 3 for method in methods)

    combined_baseline: dict[str, np.ndarray] = {}
    for trial in resolved_trials:
        num_rows = baseline[first_method][trial].shape[0]
        combined_trial = np.empty((num_rows, num_cols), dtype=np.float32)
        col_start = 0
        for method in methods:
            base = baseline[method][trial].astype(np.float32, copy=False)
            deriv = baseline_derivative[method][trial].astype(np.float32, copy=False)
            second = baseline_second_derivative[method][trial].astype(np.float32, copy=False)

            width = base.shape[1]
            combined_trial[:, col_start : col_start + width] = base
            col_start += width
            combined_trial[:, col_start : col_start + width] = deriv
            col_start += width
            combined_trial[:, col_start : col_start + width] = second
            col_start += width
        combined_baseline[trial] = combined_trial

    combined_baseline_names: list[str] = []
    for method_names in baseline_names.values():
        combined_baseline_names.extend(method_names)
        combined_baseline_names.extend([f"{name}_derivative" for name in method_names])
        combined_baseline_names.extend([f"{name}_2derivative" for name in method_names])

    return combined_baseline, combined_baseline_names, resolved_trials


def compute_baselines(
    baseline_methods_to_use: list[str],
    *,
    trial_column: np.ndarray,
    time_column: np.ndarray,
    event_validated_column: np.ndarray,
    subject_column: np.ndarray,
    data_by_features: dict[str, np.ndarray],
    features: dict[str, list[str]],
    baseline_window: float,
    model_type: ModelType,
    participant_seated_rhr: pd.Series | None = None,
    eeg_baseline_data: dict[str, pd.DataFrame] | None = None,
) -> tuple[dict[str, np.ndarray], list[str], dict[str, np.ndarray], list[str], np.ndarray]:
    """Compute selected baseline variants, their derivatives, and combined outputs."""
    trial_arr = np.asarray(trial_column)
    time_arr = np.asarray(time_column)
    event_arr = np.asarray(event_validated_column)
    subject_arr = np.asarray(subject_column)
    trial_id_in_data = _resolve_trial_ids(trial_arr)

    runners = {
        "v0": lambda: create_v0_baseline(
            trial_arr, time_arr, data_by_features["All"], features["All"], trial_ids=trial_id_in_data
        ),
        "v1": lambda: _trial_baseline(
            "div", baseline_window, trial_arr, time_arr, data_by_features["Phys"], features["Phys"], "v1", trial_ids=trial_id_in_data
        ),
        "v2": lambda: _trial_baseline(
            "sub", baseline_window, trial_arr, time_arr, data_by_features["Phys"], features["Phys"], "v2", trial_ids=trial_id_in_data
        ),
        "v3": lambda: _ror_baseline(
            "div", baseline_window, trial_arr, time_arr, event_arr, data_by_features["Phys"], features["Phys"], "v3", trial_ids=trial_id_in_data
        ),
        "v4": lambda: _ror_baseline(
            "sub", baseline_window, trial_arr, time_arr, event_arr, data_by_features["Phys"], features["Phys"], "v4", trial_ids=trial_id_in_data
        ),
        "v5": lambda: _rhr_baseline(
            "div", trial_arr, time_arr, subject_arr, data_by_features["ECG"], participant_seated_rhr, features["ECG"], "v5", trial_ids=trial_id_in_data
        ),
        "v6": lambda: _rhr_baseline(
            "sub", trial_arr, time_arr, subject_arr, data_by_features["ECG"], participant_seated_rhr, features["ECG"], "v6", trial_ids=trial_id_in_data
        ),
        "v7": lambda: (
            _eeg_baseline(
                "div", trial_arr, time_arr, subject_arr, data_by_features["EEG"], eeg_baseline_data, features["EEG"], "v7", trial_ids=trial_id_in_data
            )
            if model_type.afe_filter in {"noAFE", "Complete"}
            else None
        ),
        "v8": lambda: (
            _eeg_baseline(
                "sub", trial_arr, time_arr, subject_arr, data_by_features["EEG"], eeg_baseline_data, features["EEG"], "v8", trial_ids=trial_id_in_data
            )
            if model_type.afe_filter in {"noAFE", "Complete"}
            else None
        ),
    }

    baseline: dict[str, dict[Any, np.ndarray]] = {}
    baseline_derivative: dict[str, dict[Any, np.ndarray]] = {}
    baseline_second_derivative: dict[str, dict[Any, np.ndarray]] = {}
    baseline_names: dict[str, list[str]] = {}

    for method in baseline_methods_to_use:
        if method not in runners:
            continue
        result = runners[method]()
        if result is not None:
            (
                baseline[method],
                baseline_derivative[method],
                baseline_second_derivative[method],
                baseline_names[method],
            ) = result

    combined_baseline, combined_baseline_names, trial_order = combine_all_baseline(
        trial_arr,
        baseline,
        baseline_derivative,
        baseline_second_derivative,
        baseline_names,
        trial_id_in_data=trial_id_in_data,
    )
    return (
        combined_baseline,
        combined_baseline_names,
        baseline.get("v0", {}),
        baseline_names.get("v0", []),
        trial_order,
    )
