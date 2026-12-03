"""
File: src/prediction_plots/prediction_plots.py
Run this ONE file after your experiments to get the plots. It only reads files the
experiment already saved (predictions_fold_.csv, and run_config.yaml for the title),
so it never touches the data pipeline or the training code.
It walks the folder you give it, finds every <model>/<stream group>/ folder that has
predictions_fold_.csv files, and for each one writes:
prediction_plots/<model>_subject_<n>_actual_vs_predicted.png (one per subject)
prediction_plots/old_vs_new_metrics.csv (pooled over all folds)
Usage:
python -m src.prediction_plots.prediction_plots Results/Sensor_Ablation_extended/Complete_Common/KNN/ECG-BR-Temperature-Centrifuge --models KNN --show 
python -m src.prediction_plots.prediction_plots Results/Sensor_Ablation_X
python -m src.prediction_plots.prediction_plots Results/Sensor_Ablation_X --models KNN
python -m src.prediction_plots.prediction_plots Results/Sensor_Ablation_X --subjects 5 165
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

logger = logging.getLogger(__name__)
ACTUAL_COLOR = "black"
PREDICTED_COLOR = "#c8506e"
G_COLOR = "#4682b4"
PREDICTED_OFFSET = 0.04  # draw predicted slightly below actual so both stay visible when they overlap
OLD_MAX_SUBJECT = 13  # original dataset = subjects 1-13, new dataset = subjects > 13


def find_prediction_dirs(root: str | Path) -> list[Path]:
    root = Path(root).resolve()
    print(f"Searching: {root} (is a folder: {root.is_dir()})")
    hits = sorted({p.parent for p in root.rglob("predictions_fold_*.csv")})
    if not hits:
        existing = [str(p.relative_to(root)) for p in root.rglob(".csv")][:10]
        print("No predictions_fold_.csv matched. CSV files that do exist here:", existing)
    return hits


def _fold_number(path: Path) -> int:
    return int(path.stem.rsplit("_", 1)[1])


def load_predictions(pred_dir: str | Path) -> pd.DataFrame:
    """Concatenate every fold file in a folder. Warns about windows that appear twice."""
    paths = sorted(Path(pred_dir).glob("predictions_fold_*.csv"), key=_fold_number)
    if not paths:
        raise FileNotFoundError(f"No predictions_fold_.csv files in {pred_dir}")

    df = pd.concat([pd.read_csv(p, dtype={"trial_id": str}) for p in paths], ignore_index=True)
    duplicated = df.duplicated(["trial_id", "window_idx"], keep="last")
    if duplicated.any():
        logger.warning(
            "%s: %d windows appear in more than one fold file (stale files from an earlier run, "
            "or an evaluation run with num_splits > 1). Keeping one copy of each.",
            pred_dir,
            int(duplicated.sum()),
        )
        df = df[~duplicated]
    return df


def _subject_of(trial_id: str) -> str:
    return trial_id.split("-")[0]


def _subject_label(subject: str) -> str:
    return str(int(subject)) if subject.isdigit() else subject


def infer_title_suffix(pred_dir: Path) -> str:
    """Describe the run in the plot title using the run_config.yaml saved next to the results."""
    for parent in (pred_dir, *pred_dir.parents):
        config_path = parent / "run_config.yaml"
        if not config_path.is_file():
            continue
        try:
            import yaml

            config = yaml.safe_load(config_path.read_text()) or {}
            shared = config.get("shared_data_parameters", {})
            n_splits = config.get("sensor_ablation", {}).get("training", {}).get("num_splits")
            if shared.get("eval_data_filename"):
                return "trained on original data, evaluated on new subjects"
            if shared.get("extended_data"):
                folds = f"{n_splits}-fold CV" if n_splits else "k-fold CV"
                return f"combined dataset, {folds}, out-of-fold predictions"
            return f"{n_splits}-fold CV" if n_splits else "k-fold CV"
        except Exception as error:  # a config we can't parse should never stop the plots
            logger.warning("Could not read %s (%s); using a generic title.", config_path, error)
            break
    return "held-out"

def build_subject_timeline(subject_df: pd.DataFrame) -> dict[str, Any]:
    """Lay a subject's trials end to end. Windows not in any test fold stay NaN (gaps)."""
    trials = (
        subject_df[["trial_id", "trial_rank", "trial_length"]]
        .drop_duplicates("trial_id")
        .sort_values("trial_rank")
    )
    actual, predicted, g_mean = [], [], []
    starts, labels, offset = [], [], 0
    for trial_id, length in zip(trials["trial_id"], trials["trial_length"]):
        length = int(length)
        seg = subject_df[subject_df["trial_id"] == trial_id]
        idx = seg["window_idx"].to_numpy(dtype=int)
        keep = idx < length
        a = np.full(length, np.nan)
        p = np.full(length, np.nan)
        g = np.full(length, np.nan)
        a[idx[keep]] = seg["y_true"].to_numpy(dtype=float)[keep]
        p[idx[keep]] = seg["y_pred"].to_numpy(dtype=float)[keep]
        g[idx[keep]] = seg["g_mean"].to_numpy(dtype=float)[keep]
        actual.append(a)
        predicted.append(p)
        g_mean.append(g)
        starts.append(offset)
        labels.append(trial_id)
        offset += length
    return {
        "actual": np.concatenate(actual),
        "predicted": np.concatenate(predicted),
        "g_mean": np.concatenate(g_mean),
        "starts": starts,
        "labels": labels,
        "total": offset,
    }


def plot_subject(subject: str, subject_df: pd.DataFrame, model_name: str, title_suffix: str):
    tl = build_subject_timeline(subject_df)
    x = np.arange(tl["total"])
    fig, ax = plt.subplots(figsize=(16, 5))
    ax.plot(x, tl["actual"], color=ACTUAL_COLOR, lw=1.8, drawstyle="steps-post")
    ax.plot(x, tl["predicted"] - PREDICTED_OFFSET, color=PREDICTED_COLOR, lw=1.5, drawstyle="steps-post")
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["No GLOC", "GLOC"], fontsize=12)
    ax.set_ylim(-0.2, 1.3)
    ax.set_xlim(-0.03 * tl["total"], 1.03 * tl["total"])
    ax.set_xlabel("Window index (time, ordered by trial)", fontsize=12)

    ax_g = ax.twinx()
    ax_g.plot(x, tl["g_mean"], color=G_COLOR, lw=1.0, alpha=0.8)
    ax_g.set_ylabel("Centrifuge G magnitude (G)", color=G_COLOR, fontsize=12)
    ax_g.tick_params(axis="y", colors=G_COLOR)

    ends = tl["starts"][1:] + [tl["total"]]
    for start, end, label in zip(tl["starts"], ends, tl["labels"]):
        ax.axvline(start, color="gray", ls="--", lw=0.6)
        ax.text(
            (start + end) / 2,
            0.93,
            label,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=9,
            family="serif",
        )
    ax.set_title(
        f"{model_name} Subject {_subject_label(subject)}: Actual vs Predicted GLOC Over Time ({title_suffix})",
        fontsize=14,
    )
    handles = [
        Line2D([0], [0], color=ACTUAL_COLOR, lw=1.8, label="Actual GLOC"),
        Line2D([0], [0], color=PREDICTED_COLOR, lw=1.5, label="Predicted GLOC"),
        Line2D([0], [0], color=G_COLOR, lw=1.0, label="Centrifuge G magnitude (mean per prediction window)"),
    ]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.06, 0.0), ncol=3, frameon=True)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    return fig

def plot_all_subjects(
    df: pd.DataFrame,
    out_dir: Path,
    model_name: str,
    title_suffix: str,
    subjects: list[str] | None = None,
    show: bool = False,
) -> list[Path]:
    """One figure per subject found in ``df``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    df = df.assign(subject=df["trial_id"].map(_subject_of))
    if subjects:
        wanted = {_subject_label(s) for s in subjects}
        df = df[df["subject"].map(_subject_label).isin(wanted)]
    if df.empty:
        raise ValueError(f"None of the requested subjects {subjects} are in the predictions.")

    saved: list[Path] = []
    for subject, subject_df in df.groupby("subject", sort=False):
        fig = plot_subject(subject, subject_df, model_name, title_suffix)
        path = out_dir / f"{model_name}_subject_{_subject_label(subject)}_actual_vs_predicted.png"
        fig.savefig(path, dpi=200, bbox_inches="tight")
        saved.append(path)
        if show:
            plt.show()
        plt.close(fig)
    return saved

def summarize_old_vs_new(df: pd.DataFrame, old_max_subject: int = OLD_MAX_SUBJECT) -> pd.DataFrame:
    """Pooled-over-folds metrics for old (subjects 1-13) vs new (subjects > 13) test windows."""
    from sklearn.metrics import f1_score, precision_score, recall_score

    is_new = df["trial_id"].map(lambda t: int(_subject_of(t))) > old_max_subject
    rows = []
    for name, part in (("old", df[~is_new]), ("new", df[is_new]), ("all", df)):
        if part.empty:
            continue
        y_true, y_pred = part["y_true"], part["y_pred"]
        rows.append(
            {
                "group": name,
                "n_trials": part["trial_id"].nunique(),
                "n_windows": len(part),
                "n_gloc": int(y_true.sum()),
                "precision": precision_score(y_true, y_pred, zero_division=0),
                "recall": recall_score(y_true, y_pred, zero_division=0),
                "f1": f1_score(y_true, y_pred, zero_division=0),
                "specificity": recall_score(y_true, y_pred, pos_label=0, zero_division=0),
            }
        )
    return pd.DataFrame(rows)

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results_dir", help="Results folder to search for predictions_fold_.csv")
    parser.add_argument("--models", nargs="*", default=None, help="Only these models, e.g. KNN RF")
    parser.add_argument("--subjects", nargs="*", default=None, help="Only these subjects, e.g. 5 165")
    parser.add_argument("--title-suffix", default=None, help="Override the title text taken from run_config.yaml")
    parser.add_argument("--no-summary", action="store_true", help="Skip the old-vs-new metrics table")
    parser.add_argument("--show", action="store_true", help="Open the figures instead of only saving them")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    if not args.show:
        plt.switch_backend("Agg")

    all_dirs = find_prediction_dirs(args.results_dir)
    pred_dirs = all_dirs
    if args.models:
        wanted = set(args.models)
        pred_dirs = [d for d in all_dirs if d.parent.name in wanted]
        if all_dirs and not pred_dirs:
            print("Folders were found, but none matched --models. Model folder names are:",
              sorted({d.parent.name for d in all_dirs}))
    if not pred_dirs:
        raise SystemExit("Nothing to plot.")

    for pred_dir in pred_dirs:
        model_name = pred_dir.parent.name  # <results>/<model type>/<model>/<stream group>/
        print(f"== {model_name} | {pred_dir.name} ==")
        df = load_predictions(pred_dir)
        out_dir = pred_dir / "prediction_plots"
        title_suffix = args.title_suffix or infer_title_suffix(pred_dir)
        for path in plot_all_subjects(df, out_dir, model_name, title_suffix, args.subjects, args.show):
            print(f"Saved {path}")
        if not args.no_summary:
            summary = summarize_old_vs_new(df)
            summary_path = out_dir / "old_vs_new_metrics.csv"
            summary.to_csv(summary_path, index=False)
            print(summary.round(3).to_string(index=False))
            print(f"Saved {summary_path}")


if __name__ == "__main__":
    main()
