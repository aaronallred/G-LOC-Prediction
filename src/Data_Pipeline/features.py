from __future__ import annotations

import logging
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from src.model_type import ModelType

logger = logging.getLogger(__name__)

EVENT_COL = "event"
EVENT_VALIDATED_COL = "event_validated"
TRIAL_ID_COL = "trial_id"
SUBJECT_COL = "subject"
MAGNITUDE_COL = "magnitude - Centrifuge"
STRAIN_LABEL = "strain during GOR"
END_GOR_LABEL = "end GOR"
MAX_GOR_WINDOW = 5000
BASELINE_G = 1.2

PARTICIPANT_LIST = [
    "01", "02", "03", "04", "05", "06", "07",
    "08", "09", "10", "11", "12", "13",
]

FEATURE_GROUPS_BY_MODEL_TYPE: dict[ModelType, tuple[str, ...]] = {
    ModelType("noAFE", "Explicit"): (
        "ECG",
        "BR",
        "temp",
        "eyetracking",
        "G",
        "rawEEG",
        "processedEEG",
        "strain",
        "demographics",
    ),
    ModelType("noAFE", "Implicit"): ("ECG", "BR", "temp", "eyetracking", "rawEEG"),
    ModelType("Complete", "Explicit"): (
        "ECG",
        "BR",
        "temp",
        "eyetracking",
        "G",
        "rawEEG",
        "processedEEG",
        "strain",
        "demographics",
    ),
    ModelType("Complete", "Implicit"): ("ECG", "BR", "temp", "eyetracking", "rawEEG"),
}

RAW_EEG_SHARED = (
    "Fz", "F3", "C3", "C4", "CP1", "CP2", "T8", "TP9", "TP10", "P7", "P8",
)
RAW_EEG_AFE = ("F4", "T7", "O1", "O2")
RAW_EEG_NON_AFE = (
    "F1", "AFz", "AF4", "FT9", "FT10", "FC5", "FC3", "FC1", "FC2", "FC4", "FC6",
    "C5", "Cz", "CP5", "CP6", "P5", "P3", "P1", "Pz", "P4", "P6",
)
RAW_EEG_CHANNELS = (RAW_EEG_NON_AFE[0], *RAW_EEG_SHARED, *RAW_EEG_NON_AFE[1:])

_EEG_BANDS = ("delta", "theta", "alpha", "beta")

DEMOGRAPHIC_SOURCE_COLUMNS = [
    "Gender code [1/0]", "Age [yr]", "height [m]", "weight (kg)",
    "BMI [kg/m^2]", "Blood Volume [L]", "Resting SBP (seat)",
    "resting SBP (stand)", "SBP after squat", "Resting DBP (seat)",
    "resting DBP (stand)", "DBP after squat", "Resting MAP",
    "Resting MAP (stand", "Post-Squat MAP", "resting HR [seated]",
    "resting HR (stand)", "HR after squat", "Max (N)",
    "largest leg circ. [cm]", "lower leg volume [mL]", "chest avg",
    "abd avg", "thigh avg", "midax avg", "subscap avg", "tri avg",
    "supra avg", "sum", "% fat", "leg avg", "arm avg",
    "neck (MNL) avg", "neck (LNL) avg", "torso (post) avg ",
    "torso (ax) avg ", "head to heart avg", "head avg", "neck avg",
    "chest upper avg", "chest under avg", "waist avg", "hip avg",
    "thigh avg", "calf avg", "bicep flex avg", "bicep relax avg",
    "avg (N) flexion", "avg (N) extens", "avg (N) Rt. Rot",
    "avg (N) left rot", "avg (N) left lat flex", "avg (N) rt lat flex",
    "pred. Vo2",
]

DEMOGRAPHIC_NAMES = [
    "participant_gender", "participant_age", "participant_height", "participant_weight",
    "participant_BMI", "participant_blood_volume", "participant_SBP_seated",
    "participant_SBP_stand", "participant_SBP_exercise", "participant_DBP_seated",
    "participant_DBP_stand", "participant_DBP_exercise", "participant_MAP_seated",
    "participant_MAP_stand", "participant_MAP_exercise", "participant_HR_seated",
    "participant_HR_stand", "participant_HR_exercise", "participant_max_leg_strength",
    "participant_largest_leg_circumference", "participant_lower_leg_volume",
    "participant_skinfolds_chest_avg", "participant_skinfolds_abd_avg",
    "participant_skinfolds_thigh_avg", "participant_skinfolds_midax_avg",
    "participant_skinfolds_subscap_avg", "participant_skinfolds_tri_avg",
    "participant_skinfolds_supra_avg", "participant_skinfolds_sum",
    "participant_percent_fat", "participant_leg_length", "participant_arm_length",
    "participant_midline_neck_length", "participant_lateral_neck_length",
    "participant_torso_length_post", "participant_torso_length_ax", "participant_head_to_heart",
    "participant_head_girth", "participant_neck_girth", "participant_chest_upper_girth",
    "participant_chest_under_girth", "participant_waist_girth", "participant_hip_girth",
    "participant_thigh_girth", "participant_calf_girth", "participant_biceps_girth_flex",
    "participant_biceps_girth_relax", "participant_neck_flexion",
    "participant_neck_extension", "participant_neck_right_rotation", "participant_neck_left_rotation",
    "participant_neck_left_lat_flex", "participant_neck_right_lat_flex",
    "participant_pred_vo2",
]

STRAIN_RULES = [
    ("04-06", 6.1, False, False),
    ("06-02", 8.1, False, False),
    ("07-06", 4.6, False, False),
    ("08-02", 8.3, False, False),
    ("08-05", 4.3, True, False),
    ("08-06", 8.2, False, False),
    ("09-03", 8.7, False, False),
    ("09-05", 4.8, False, False),
    ("10-05", 3.8, False, False),
    ("10-06", 5.5, False, True),
    ("11-02", 5.5, False, False),
    ("12-03", 3.7, False, False),
    ("13-02", 7.3, False, False),
    ("13-04", 7.4, False, False),
]

END_GOR_ONLY_TRIALS = ["06-06"]

_STATIC_FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "ECG": (
        "HR (bpm) - Equivital",
        "ECG Lead 1 - Equivital",
        "ECG Lead 2 - Equivital",
        "HR_instant - Equivital",
        "HR_average - Equivital",
        "HR_w_average - Equivital",
    ),
    "BR": ("BR (rpm) - Equivital",),
    "temp": ("Skin Temperature - IR Thermometer (°C) - Equivital",),
    "eyetracking": (
        "Pupil position left X [HUCS mm] - Tobii",
        "Pupil position left Y [HUCS mm] - Tobii",
        "Pupil position left Z [HUCS mm] - Tobii",
        "Pupil position right X [HUCS mm] - Tobii",
        "Pupil position right Y [HUCS mm] - Tobii",
        "Pupil position right Z [HUCS mm] - Tobii",
        "Pupil diameter left [mm] - Tobii",
        "Pupil diameter right [mm] - Tobii",
        "Pupil Difference [mm]",
    ),
    "G": ("magnitude - Centrifuge",),
    "cognitive": (
        "deviation - Cog",
        "RespTime - Cog",
        "Correct - Cog",
        "joystickPosMag - Cog",
        "joystickVelMag - Cog",
    ),
}

_IMPLICIT_WARNING_MESSAGES: dict[str, str] = {
    "G": "G cannot be used as a feature in implicit models. Feature removed.",
    "strain": "Strain cannot be used as a feature in implicit models. Feature removed.",
    "demographics": "Demographics cannot be used as features in implicit models. Features removed.",
}

_ALL_FEATURE_GROUPS = frozenset(
    (*_STATIC_FEATURE_GROUPS, "rawEEG", "processedEEG", "strain", "demographics")
)


def _eeg_channels_for(model_type: ModelType) -> tuple[str, ...]:
    if model_type.afe_filter == "AFE":
        return RAW_EEG_SHARED + RAW_EEG_AFE
    if model_type.afe_filter == "noAFE":
        return RAW_EEG_SHARED + RAW_EEG_NON_AFE
    return RAW_EEG_SHARED


def get_feature_names(group_name: str, model_type: ModelType) -> list[str]:
    """Return raw feature column names for a feature group and model type."""
    if group_name not in _ALL_FEATURE_GROUPS:
        raise ValueError(f"Unknown feature group: {group_name!r}")

    if model_type.feature_set == "Implicit" and group_name in _IMPLICIT_WARNING_MESSAGES:
        warnings.warn(_IMPLICIT_WARNING_MESSAGES[group_name], stacklevel=2)
        return []

    if group_name in _STATIC_FEATURE_GROUPS:
        return list(_STATIC_FEATURE_GROUPS[group_name])
    if group_name == "rawEEG":
        return [f"{ch} - EEG" for ch in _eeg_channels_for(model_type)]
    if group_name == "processedEEG":
        return [
            f"{ch}_{band} - EEG"
            for ch in _eeg_channels_for(model_type)
            for band in _EEG_BANDS
        ]
    if group_name == "strain":
        return ["Strain [0/1]"]
    return list(DEMOGRAPHIC_NAMES)


def _process_eyetracking(df: pd.DataFrame, _file_paths: dict[str, Any]) -> pd.DataFrame:
    df["Pupil Difference [mm]"] = (
        df["Pupil diameter left [mm] - Tobii"] - df["Pupil diameter right [mm] - Tobii"]
    )
    return df


def _process_g(df: pd.DataFrame, _file_paths: dict[str, Any]) -> pd.DataFrame:
    df[MAGNITUDE_COL] = df[MAGNITUDE_COL].fillna(BASELINE_G)
    return df


def _process_cognitive(df: pd.DataFrame, _file_paths: dict[str, Any]) -> pd.DataFrame:
    df["Correct - Cog"] = (
        df["Correct - Cog"]
        .replace(
            {
                "correct": 1,
                "no response": 0,
                "incorrect": -1,
                "NO VALUE": np.nan,
            }
        )
        .infer_objects()
    )
    warnings.warn(
        "Per information from Chris on 03/12/25, Cognitive data only collected right before and right after ROR.",
        stacklevel=2,
    )
    return df


def _add_end_gor_label_if_available(
    df: pd.DataFrame, trial_positions: np.ndarray, magnitude_g_trial: np.ndarray, gor_peak: int
) -> None:
    candidates = np.where(magnitude_g_trial[gor_peak:-1] == BASELINE_G)[0]
    if len(candidates) > 0:
        end_gor_label_index = df.index[trial_positions[gor_peak + int(candidates[0])]]
        df.loc[end_gor_label_index, EVENT_VALIDATED_COL] = END_GOR_LABEL


def _add_missing_strain(df: pd.DataFrame) -> pd.DataFrame:
    trial_series = df[TRIAL_ID_COL]
    magnitude_g = df[MAGNITUDE_COL].to_numpy()

    for trial_code in END_GOR_ONLY_TRIALS:
        trial_mask = trial_series == trial_code
        if not trial_mask.any():
            continue
        trial_positions = np.flatnonzero(trial_mask.to_numpy())
        magnitude_g_trial = magnitude_g[trial_positions]
        gor_peak = int(np.nanargmax(magnitude_g_trial[:MAX_GOR_WINDOW]))
        _add_end_gor_label_if_available(df, trial_positions, magnitude_g_trial, gor_peak)

    for trial_code, g_level_strain, add_end_gor, clear_existing_strain in STRAIN_RULES:
        trial_mask = trial_series == trial_code
        if not trial_mask.any():
            continue
        trial_positions = np.flatnonzero(trial_mask.to_numpy())
        magnitude_g_trial = magnitude_g[trial_positions]

        if clear_existing_strain:
            current_event = df.loc[trial_mask, EVENT_COL]
            mislabel_mask = current_event.str.contains(STRAIN_LABEL, na=False)
            df.loc[current_event[mislabel_mask].index, EVENT_COL] = None

        gor_peak = int(np.nanargmax(magnitude_g_trial[:MAX_GOR_WINDOW]))
        magnitude_difference = np.abs(magnitude_g_trial - g_level_strain)[:gor_peak]
        closest_idx = int(np.nanargmin(magnitude_difference))
        strain_label_index = df.index[trial_positions[closest_idx]]
        df.loc[strain_label_index, EVENT_COL] = STRAIN_LABEL

        if add_end_gor:
            _add_end_gor_label_if_available(df, trial_positions, magnitude_g_trial, gor_peak)

    return df


def _process_strain(df: pd.DataFrame, file_paths: dict[str, Any]) -> pd.DataFrame:
    main_filename = file_paths.get("main", "")
    if "reduced" not in main_filename:
        df = _add_missing_strain(df)

    gloc_trial = df[TRIAL_ID_COL]
    event = df[EVENT_COL].to_numpy()
    event_validated = df[EVENT_VALIDATED_COL].to_numpy()
    strain_event = np.zeros(event.shape)

    strain_positions = np.flatnonzero(event == STRAIN_LABEL)
    end_gor_positions = np.flatnonzero(event_validated == END_GOR_LABEL)

    trial_strain = gloc_trial.iloc[strain_positions].to_numpy()
    trial_end_gor = gloc_trial.iloc[end_gor_positions].astype(str).to_numpy()

    end_gor_lookup: dict[Any, int] = {}
    for trial_code in dict.fromkeys(trial_strain):
        trial_code_str = str(trial_code)
        for end_pos, end_trial in zip(end_gor_positions, trial_end_gor):
            if trial_code_str in end_trial:
                end_gor_lookup[trial_code] = int(end_pos)
                break

    for start_pos, trial_code in zip(strain_positions, trial_strain):
        end_pos = end_gor_lookup.get(trial_code)
        if end_pos is not None:
            strain_event[start_pos:end_pos] = 1

    df["Strain [0/1]"] = strain_event
    return df


def _process_demographics(df: pd.DataFrame, file_paths: dict[str, Any]) -> pd.DataFrame:
    demographics = pd.read_csv(file_paths["demographic"])
    float64_cols = demographics.select_dtypes(include="float64").columns
    if len(float64_cols) > 0:
        demographics = demographics.astype({col: "float32" for col in float64_cols})

    source_matrix = demographics[DEMOGRAPHIC_SOURCE_COLUMNS].to_numpy()
    participant_demographics = np.zeros((len(df), len(DEMOGRAPHIC_NAMES)))
    subject_values = df[SUBJECT_COL].to_numpy()

    for i, participant in enumerate(PARTICIPANT_LIST[: len(source_matrix)]):
        mask = subject_values == participant
        if np.any(mask):
            participant_demographics[mask] = source_matrix[i]

    demographics_df = pd.DataFrame(
        participant_demographics,
        columns=DEMOGRAPHIC_NAMES,
        index=df.index,
    )
    return pd.concat([df, demographics_df], axis=1)


_GROUP_PROCESSORS = {
    "eyetracking": _process_eyetracking,
    "G": _process_g,
    "cognitive": _process_cognitive,
    "strain": _process_strain,
    "demographics": _process_demographics,
}


def apply_feature_processing(
    df: pd.DataFrame,
    feature_groups: Sequence[str],
    file_paths: dict[str, Any],
) -> pd.DataFrame:
    """Apply requested feature-group preprocessing transforms to a DataFrame."""
    for group_name in dict.fromkeys(feature_groups):
        if group_name not in _ALL_FEATURE_GROUPS:
            logger.warning("Feature group '%s' not recognized. Skipping.", group_name)
            continue
        processor = _GROUP_PROCESSORS.get(group_name)
        if processor is not None:
            df = processor(df, file_paths)
    return df
