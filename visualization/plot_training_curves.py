#!/usr/bin/env python3
"""Plot SedSimple training curves from train_log.csv or train.log.

Works with both:
  - 52_train_jit_sedsimple.py, with loss / velocity_loss / val_velocity_loss
  - 50_train_conditional_diffusion.py, with train_loss / noise_loss or x0_mse / val_noise_loss
  - 68_train_vit_sedsimple.py, with supervised CE/L1 losses and val_loss
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


STEP_RE = re.compile(
    r"\[step\s+(?P<step>\d+)\]\s+epoch=(?P<epoch>\d+)\s+"
    r"loss=(?P<loss>[-+0-9.eE]+)\s+(?P<kind>v|noise)=(?P<main>[-+0-9.eE]+)"
)
VAL_RE = re.compile(r"\[val\s+(?P<step>\d+)\]\s+(?P<name>val_[A-Za-z0-9_]+)=(?P<value>[-+0-9.eE]+)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("output/jit_runs/raw_java_x6_16_masked_seismic_v1"),
        help="Training run folder containing train_log.csv or train.log.",
    )
    parser.add_argument("--csv", type=Path, default=None, help="Optional explicit train_log.csv path.")
    parser.add_argument("--log", type=Path, default=None, help="Optional explicit train.log path.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Default: run-dir/training_plots.")
    parser.add_argument("--smooth", type=int, default=9, help="Moving average window for train curves.")
    return parser.parse_args()


def maybe_float(value: str | None) -> float:
    if value is None or value == "":
        return math.nan
    try:
        return float(value)
    except ValueError:
        return math.nan


def load_csv(path: Path) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            parsed = {key: maybe_float(value) for key, value in row.items()}
            if "step" in parsed and np.isfinite(parsed["step"]):
                rows.append(parsed)
    return rows


def load_log(path: Path) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    val_by_step: dict[int, dict[str, float]] = {}
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = STEP_RE.search(line)
            if m:
                step = int(m.group("step"))
                kind = m.group("kind")
                row = {
                    "step": float(step),
                    "epoch": float(m.group("epoch")),
                    "loss": float(m.group("loss")),
                    "train_loss": float(m.group("loss")),
                    "velocity_loss": math.nan,
                    "noise_loss": math.nan,
                    "val_velocity_loss": math.nan,
                    "val_noise_loss": math.nan,
                }
                if kind == "v":
                    row["velocity_loss"] = float(m.group("main"))
                else:
                    row["noise_loss"] = float(m.group("main"))
                if step in val_by_step:
                    row.update(val_by_step[step])
                rows.append(row)
                continue
            m = VAL_RE.search(line)
            if m:
                step = int(m.group("step"))
                val_by_step.setdefault(step, {})[m.group("name")] = float(m.group("value"))
    if rows and val_by_step:
        for row in rows:
            row.update(val_by_step.get(int(row["step"]), {}))
    return rows


def moving_average(y: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or y.size < window:
        return y
    valid = np.isfinite(y)
    if not np.any(valid):
        return y
    y0 = np.where(valid, y, 0.0)
    w = np.ones(window, dtype=np.float64)
    num = np.convolve(y0, w, mode="same")
    den = np.convolve(valid.astype(np.float64), w, mode="same")
    return np.divide(num, den, out=np.full_like(y, np.nan, dtype=np.float64), where=den > 0)


def column(rows: list[dict[str, float]], name: str) -> np.ndarray:
    return np.array([row.get(name, math.nan) for row in rows], dtype=np.float64)


def pick_existing(rows: list[dict[str, float]], names: list[str]) -> list[str]:
    out = []
    for name in names:
        vals = column(rows, name)
        if np.any(np.isfinite(vals)):
            out.append(name)
    return out


def finite_values(rows: list[dict[str, float]], name: str) -> np.ndarray:
    values = column(rows, name)
    return values[np.isfinite(values)]


def has_nonzero_signal(rows: list[dict[str, float]], name: str, atol: float = 1.0e-12) -> bool:
    values = finite_values(rows, name)
    return values.size > 0 and bool(np.nanmax(np.abs(values)) > atol)


def has_column(rows: list[dict[str, float]], name: str) -> bool:
    return np.any(np.isfinite(column(rows, name)))


def is_epoch_loss_log(rows: list[dict[str, float]]) -> bool:
    return has_column(rows, "train_aux_facies_ce") or has_column(rows, "train_x0_mse")


def load_run_metadata(run_dir: Path) -> dict:
    config_path = run_dir / "config.json"
    if not config_path.is_file():
        return {}
    try:
        with config_path.open("r", encoding="utf-8") as f:
            config = json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}
    args = config.get("args", {})
    return args if isinstance(args, dict) else {}


def infer_objective(rows: list[dict[str, float]], run_dir: Path) -> str:
    """Return a short objective tag used only for plotting labels.

    Existing x0 diffusion logs keep the historical CSV field name
    ``val_noise_loss`` for the validation objective.  This helper prevents
    those runs from being plotted as if the active objective were epsilon noise.
    """

    args = load_run_metadata(run_dir)
    prediction_type = str(args.get("prediction_type", "")).lower()
    if prediction_type == "x0":
        return "diffusion_x0"
    if prediction_type == "eps":
        return "diffusion_eps"
    if (has_nonzero_signal(rows, "x0_mse") or has_nonzero_signal(rows, "train_x0_mse")) and not (
        has_nonzero_signal(rows, "noise_loss") or has_nonzero_signal(rows, "train_noise_loss")
    ):
        return "diffusion_x0"
    if has_nonzero_signal(rows, "noise_loss") or has_nonzero_signal(rows, "train_noise_loss"):
        return "diffusion_eps"
    if has_nonzero_signal(rows, "velocity_loss"):
        return "jit"
    return "supervised"


def plot_main_curves(rows: list[dict[str, float]], out_path: Path, smooth: int, run_dir: Path) -> None:
    epoch = column(rows, "epoch")
    train_name = "loss" if np.any(np.isfinite(column(rows, "loss"))) else "train_loss"
    train = column(rows, train_name)

    def aggregate_by_epoch(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        buckets: dict[int, list[float]] = {}
        for e, value in zip(epoch, values):
            if np.isfinite(e) and np.isfinite(value):
                buckets.setdefault(int(e), []).append(float(value))
        xs = np.array(sorted(buckets), dtype=np.float64)
        ys = np.array([float(np.mean(buckets[int(e)])) for e in xs], dtype=np.float64)
        return xs, ys

    objective = infer_objective(rows, run_dir)
    if objective == "diffusion_x0":
        main_names = pick_existing(rows, ["train_x0_mse", "x0_mse"])
        val_names = pick_existing(rows, ["val_loss"] if is_epoch_loss_log(rows) else ["val_loss", "val_noise_loss"])
        display_name = {
            "train_loss": "total train loss",
            "train_x0_mse": "train x0_mse",
            "x0_mse": "x0_mse smooth",
            "val_noise_loss": "val_loss (x0 objective)",
            "val_loss": "val_loss",
        }
        title_suffix = "x0-prediction"
    elif objective == "diffusion_eps":
        main_names = pick_existing(rows, ["train_noise_loss", "noise_loss", "train_x0_mse", "x0_mse"])
        val_names = pick_existing(rows, ["val_noise_loss", "val_loss"])
        display_name = {
            "train_loss": "total train loss",
            "train_noise_loss": "train noise_loss",
            "train_x0_mse": "train x0_mse",
            "noise_loss": "noise_loss smooth",
            "x0_mse": "x0_mse diagnostic smooth",
            "val_noise_loss": "val_noise_loss",
            "val_loss": "val_loss",
        }
        title_suffix = "epsilon-prediction"
    else:
        val_names = pick_existing(rows, ["val_velocity_loss", "val_loss", "val_noise_loss"])
        main_names = pick_existing(rows, ["velocity_loss", "train_noise_loss", "noise_loss", "train_x0_mse", "x0_mse"])
        display_name = {
            "loss": "train loss",
            "train_loss": "train loss",
            "velocity_loss": "velocity loss smooth",
            "noise_loss": "noise loss smooth",
            "x0_mse": "x0_mse smooth",
            "val_velocity_loss": "val_velocity_loss",
            "val_noise_loss": "val_noise_loss",
            "val_loss": "val_loss",
        }
        title_suffix = objective

    fig, ax = plt.subplots(figsize=(11, 5.8), constrained_layout=True)
    train_label = display_name.get(train_name, train_name)
    train_epoch, train_epoch_values = aggregate_by_epoch(train)
    ax.plot(train_epoch, train_epoch_values, color="#9ecae1", alpha=0.35, lw=0.8, marker=".", ms=3, label=f"{train_label} raw")
    ax.plot(train_epoch, moving_average(train_epoch_values, smooth), color="#1f77b4", lw=1.8, marker="o", ms=3, label=f"{train_label} smooth")
    for name in main_names:
        values = column(rows, name)
        main_epoch, main_epoch_values = aggregate_by_epoch(values)
        ax.plot(main_epoch, moving_average(main_epoch_values, smooth), lw=1.3, marker=".", ms=3, label=display_name.get(name, f"{name} smooth"))
    for name in val_names:
        if objective == "diffusion_x0" and is_epoch_loss_log(rows) and name == "val_noise_loss":
            continue
        values = column(rows, name)
        val_epoch, val_epoch_values = aggregate_by_epoch(values)
        if val_epoch.size == 0:
            continue
        ax.plot(
            val_epoch,
            val_epoch_values,
            color="#ff7f0e",
            linestyle="--",
            linewidth=1.8,
            marker="o",
            markersize=3.8,
            label=display_name.get(name, name),
            zorder=5,
        )
    ax.set_ylabel("Loss")
    ax.set_xlabel("Epoch")
    ax.set_title(f"Training and validation loss ({title_suffix})")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_aux_curves(rows: list[dict[str, float]], out_path: Path, smooth: int) -> None:
    if is_epoch_loss_log(rows):
        epoch = column(rows, "epoch")
        pairs = [
            ("Lithofacies CE", "train_aux_facies_ce", "val_aux_facies_ce"),
            ("Depositional CE", "train_aux_depositional_ce", "val_aux_depositional_ce"),
            ("RGT L1", "train_aux_rgt_l1", "val_aux_rgt_l1"),
            ("Porosity L1", "train_aux_poro_l1", "val_aux_poro_l1"),
            ("log10(k) L1", "train_aux_logperm_l1", "val_aux_logperm_l1"),
        ]
        pairs = [(title, train_name, val_name) for title, train_name, val_name in pairs if has_column(rows, train_name) or has_column(rows, val_name)]
        if not pairs:
            return
        fig, axes = plt.subplots(len(pairs), 1, figsize=(11, max(3.0, 2.25 * len(pairs))), sharex=True, constrained_layout=True)
        if len(pairs) == 1:
            axes = [axes]
        for ax, (title, train_name, val_name) in zip(axes, pairs):
            train = column(rows, train_name)
            val = column(rows, val_name)
            if has_column(rows, train_name):
                ax.plot(epoch, train, color="#1f77b4", alpha=0.28, lw=0.8, marker=".", ms=3)
                ax.plot(epoch, moving_average(train, smooth), color="#1f77b4", lw=1.7, marker="o", ms=3, label="training")
            if has_column(rows, val_name):
                ax.plot(epoch, val, color="#ff7f0e", alpha=0.35, lw=0.9, ls="--", marker=".", ms=3)
                ax.plot(epoch, moving_average(val, smooth), color="#ff7f0e", lw=1.7, ls="--", marker="o", ms=3, label="validation")
            ax.set_ylabel(title)
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8)
        axes[-1].set_xlabel("Epoch")
        fig.savefig(out_path, dpi=180)
        plt.close(fig)
        return

    step = column(rows, "step")
    names = pick_existing(
        rows,
        [
            "aux_facies_ce",
            "aux_depositional_ce",
            "aux_poro_l1",
            "aux_logperm_l1",
            "aux_rgt_l1",
            "facies_ce",
            "depositional_ce",
            "porosity_l1",
            "logperm_l1",
            "rgt_l1",
            "continuous_mse",
        ],
    )
    if not names:
        return
    fig, ax = plt.subplots(figsize=(11, 5), constrained_layout=True)
    for name in names:
        values = column(rows, name)
        ax.plot(step, moving_average(values, smooth), lw=1.4, label=name)
    ax.set_xlabel("Step")
    ax.set_ylabel("Auxiliary loss")
    ax.set_title("Auxiliary reconstruction losses")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_train_val_comparison(rows: list[dict[str, float]], out_path: Path, smooth: int, run_dir: Path) -> None:
    """Plot train and validation objective at the same validation checkpoints."""

    step = column(rows, "step")
    train = column(rows, "train_loss")
    if not np.any(np.isfinite(train)):
        train = column(rows, "loss")

    objective = infer_objective(rows, run_dir)
    if objective == "diffusion_x0":
        val_candidates = ["val_loss", "val_noise_loss"]
        val_label = "validation loss (x0 objective)"
    elif objective == "diffusion_eps":
        val_candidates = ["val_noise_loss", "val_loss"]
        val_label = "validation loss (epsilon objective)"
    else:
        val_candidates = ["val_loss", "val_velocity_loss", "val_noise_loss"]
        val_label = "validation loss"

    val_name = None
    for name in val_candidates:
        if np.any(np.isfinite(column(rows, name))):
            val_name = name
            break
    if val_name is None:
        return

    val = column(rows, val_name)
    train_smooth = moving_average(train, smooth)
    ok = np.isfinite(step) & np.isfinite(train_smooth) & np.isfinite(val)
    if not np.any(ok):
        return

    val_step = step[ok]
    train_at_val = train_smooth[ok]
    val_at_val = val[ok]
    gap = val_at_val - train_at_val

    fig, axes = plt.subplots(2, 1, figsize=(11.5, 7.2), sharex=True, constrained_layout=True)

    ax = axes[0]
    ax.plot(step, train_smooth, color="#1f77b4", lw=1.5, alpha=0.70, label="training loss smooth")
    ax.plot(val_step, val_at_val, color="#d62728", marker="o", ms=4.2, lw=1.3, label=val_label)
    ax.plot(val_step, train_at_val, color="#1f77b4", marker="o", ms=3.4, lw=0, alpha=0.75, label="training loss at validation steps")
    ax.fill_between(val_step, train_at_val, val_at_val, color="#d62728", alpha=0.10)
    ax.set_ylabel("Loss")
    ax.set_title("Training vs validation loss at validation checkpoints")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.axhline(0.0, color="#555555", lw=1.0, alpha=0.8)
    ax.plot(val_step, gap, color="#9467bd", marker="o", ms=4.0, lw=1.3)
    ax.fill_between(val_step, 0.0, gap, where=gap >= 0, color="#d62728", alpha=0.15, interpolate=True, label="validation > training")
    ax.fill_between(val_step, 0.0, gap, where=gap < 0, color="#2ca02c", alpha=0.15, interpolate=True, label="validation < training")
    ax.set_xlabel("Step")
    ax.set_ylabel("Val - Train")
    ax.set_title("Generalization gap")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_epoch_train_val_loss(rows: list[dict[str, float]], out_path: Path, smooth: int, run_dir: Path) -> None:
    """Paper-style loss curve with raw epoch values and readable trend lines."""

    epoch = column(rows, "epoch")
    train = column(rows, "train_loss")
    if not np.any(np.isfinite(train)):
        train = column(rows, "loss")

    objective = infer_objective(rows, run_dir)
    if objective == "diffusion_x0":
        val_candidates = ["val_loss", "val_noise_loss"]
    elif objective == "diffusion_eps":
        val_candidates = ["val_noise_loss", "val_loss"]
    else:
        val_candidates = ["val_loss", "val_velocity_loss", "val_noise_loss"]

    val_name = None
    for name in val_candidates:
        if np.any(np.isfinite(column(rows, name))):
            val_name = name
            break
    if val_name is None:
        return

    val = column(rows, val_name)
    train_ok = np.isfinite(epoch) & np.isfinite(train)
    val_ok = np.isfinite(epoch) & np.isfinite(val)
    if not np.any(train_ok) or not np.any(val_ok):
        return

    def aggregate_by_epoch(epoch_values: np.ndarray, loss_values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        buckets: dict[int, list[float]] = {}
        for e, loss in zip(epoch_values, loss_values):
            if np.isfinite(e) and np.isfinite(loss):
                buckets.setdefault(int(e), []).append(float(loss))
        xs = np.array(sorted(buckets), dtype=np.float64)
        ys = np.array([float(np.mean(buckets[int(e)])) for e in xs], dtype=np.float64)
        return xs, ys

    train_epoch, train_epoch_loss = aggregate_by_epoch(epoch[train_ok], train[train_ok])
    val_epoch, val_epoch_loss = aggregate_by_epoch(epoch[val_ok], val[val_ok])
    if train_epoch.size == 0 or val_epoch.size == 0:
        return

    train_window = min(max(5, smooth), max(1, train_epoch_loss.size // 6))
    val_window = min(max(5, smooth), max(1, val_epoch_loss.size // 5))
    train_smooth = moving_average(train_epoch_loss, train_window)
    val_smooth = moving_average(val_epoch_loss, val_window)

    fig, ax = plt.subplots(figsize=(7.2, 4.8), constrained_layout=True)
    ax.plot(train_epoch, train_epoch_loss, color="#1f77b4", lw=0.8, alpha=0.22)
    ax.plot(val_epoch, val_epoch_loss, color="#f28e2b", lw=0.8, ls="--", alpha=0.28)
    ax.plot(
        train_epoch,
        train_smooth,
        color="#1f77b4",
        lw=2.0,
        label="training",
    )
    ax.plot(
        val_epoch,
        val_smooth,
        color="#f28e2b",
        lw=2.0,
        ls="--",
        label="validation",
    )
    ax.set_title("loss", fontsize=18)
    ax.set_xlabel("Epoch", fontsize=14)
    ax.set_ylabel("loss", fontsize=14)
    ax.grid(alpha=0.22)
    ax.legend(fontsize=12, frameon=False)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_epoch_train_val_loss_zoom(rows: list[dict[str, float]], out_path: Path, smooth: int, run_dir: Path) -> None:
    """Zoomed train/validation loss curve after the initial rapid drop."""

    epoch = column(rows, "epoch")
    train = column(rows, "train_loss")
    if not np.any(np.isfinite(train)):
        train = column(rows, "loss")

    objective = infer_objective(rows, run_dir)
    if objective == "diffusion_x0":
        val_candidates = ["val_loss", "val_noise_loss"]
    elif objective == "diffusion_eps":
        val_candidates = ["val_noise_loss", "val_loss"]
    else:
        val_candidates = ["val_loss", "val_velocity_loss", "val_noise_loss"]

    val_name = None
    for name in val_candidates:
        if np.any(np.isfinite(column(rows, name))):
            val_name = name
            break
    if val_name is None:
        return
    val = column(rows, val_name)

    def aggregate_last_by_epoch(epoch_values: np.ndarray, loss_values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        buckets: dict[int, list[float]] = {}
        for e, loss in zip(epoch_values, loss_values):
            if np.isfinite(e) and np.isfinite(loss):
                buckets.setdefault(int(e), []).append(float(loss))
        xs = np.array(sorted(buckets), dtype=np.float64)
        ys = np.array([float(np.mean(buckets[int(e)])) for e in xs], dtype=np.float64)
        return xs, ys

    train_ok = np.isfinite(epoch) & np.isfinite(train)
    val_ok = np.isfinite(epoch) & np.isfinite(val)
    train_epoch, train_epoch_loss = aggregate_last_by_epoch(epoch[train_ok], train[train_ok])
    val_epoch, val_epoch_loss = aggregate_last_by_epoch(epoch[val_ok], val[val_ok])
    if train_epoch.size == 0 or val_epoch.size == 0:
        return

    zoom_start = max(5, int(np.nanpercentile(train_epoch, 8)))
    train_keep = train_epoch >= zoom_start
    val_keep = val_epoch >= zoom_start
    if not np.any(train_keep) or not np.any(val_keep):
        return

    train_epoch_z = train_epoch[train_keep]
    val_epoch_z = val_epoch[val_keep]
    train_loss_z = train_epoch_loss[train_keep]
    val_loss_z = val_epoch_loss[val_keep]
    train_smooth = moving_average(train_loss_z, min(max(5, smooth), max(1, train_loss_z.size // 6)))
    val_smooth = moving_average(val_loss_z, min(max(5, smooth), max(1, val_loss_z.size // 5)))

    all_zoom = np.concatenate([train_loss_z[np.isfinite(train_loss_z)], val_loss_z[np.isfinite(val_loss_z)]])
    if all_zoom.size:
        ylo = float(np.nanpercentile(all_zoom, 3)) - 0.03
        yhi = float(np.nanpercentile(all_zoom, 97)) + 0.04
    else:
        ylo, yhi = 0.0, 1.0

    fig, ax = plt.subplots(figsize=(7.2, 4.8), constrained_layout=True)
    ax.plot(train_epoch_z, train_loss_z, color="#1f77b4", lw=0.8, alpha=0.18)
    ax.plot(val_epoch_z, val_loss_z, color="#f28e2b", lw=0.8, ls="--", alpha=0.25)
    ax.plot(train_epoch_z, train_smooth, color="#1f77b4", lw=2.2, label="training")
    ax.plot(val_epoch_z, val_smooth, color="#f28e2b", lw=2.2, ls="--", label="validation")
    ax.set_title("loss", fontsize=18)
    ax.set_xlabel("Epoch", fontsize=14)
    ax.set_ylabel("loss", fontsize=14)
    ax.set_ylim(ylo, yhi)
    ax.grid(alpha=0.22)
    ax.legend(fontsize=12, frameon=False)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def save_summary(rows: list[dict[str, float]], out_path: Path) -> None:
    summary = {
        "num_log_rows": len(rows),
        "step_min": int(np.nanmin(column(rows, "step"))) if rows else None,
        "step_max": int(np.nanmax(column(rows, "step"))) if rows else None,
        "epoch_max": int(np.nanmax(column(rows, "epoch"))) if rows else None,
    }
    for name in [
        "loss",
        "train_loss",
        "velocity_loss",
        "noise_loss",
        "x0_mse",
        "val_velocity_loss",
        "val_noise_loss",
        "val_loss",
        "aux_facies_ce",
        "aux_depositional_ce",
        "aux_poro_l1",
        "aux_logperm_l1",
        "aux_rgt_l1",
        "facies_ce",
        "depositional_ce",
        "porosity_l1",
        "logperm_l1",
        "rgt_l1",
        "continuous_mse",
        "val_facies_miou",
        "val_depositional_miou",
        "val_porosity_mae",
        "val_logperm_mae",
        "val_rgt_mae",
    ]:
        values = column(rows, name)
        ok = np.isfinite(values)
        if np.any(ok):
            summary[f"{name}_last"] = float(values[ok][-1])
            summary[f"{name}_min"] = float(np.nanmin(values[ok]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir
    epoch_csv_path = run_dir / "epoch_log.csv"
    csv_path = args.csv or (epoch_csv_path if epoch_csv_path.is_file() else run_dir / "train_log.csv")
    log_path = args.log or run_dir / "train.log"
    out_dir = args.out_dir or run_dir / "training_plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    if csv_path.is_file():
        rows = load_csv(csv_path)
        source = csv_path
    elif log_path.is_file():
        rows = load_log(log_path)
        source = log_path
    else:
        search_root = run_dir.parent if run_dir.parent.exists() else Path("output")
        candidates = sorted(search_root.rglob("train_log.csv")) + sorted(search_root.rglob("train.log"))
        hint = ""
        if candidates:
            shown = "\n  ".join(str(p.parent) for p in candidates[:12])
            hint = (
                "\nFound training logs under these run directories. "
                "Use one of them with --run-dir:\n  "
                f"{shown}"
            )
        raise FileNotFoundError(f"Cannot find {csv_path} or {log_path}.{hint}")
    if not rows:
        raise RuntimeError(f"No training rows parsed from {source}")

    plot_main_curves(rows, out_dir / "loss_curves.png", args.smooth, run_dir)
    plot_aux_curves(rows, out_dir / "aux_loss_curves.png", args.smooth)
    plot_train_val_comparison(rows, out_dir / "train_val_loss_comparison.png", args.smooth, run_dir)
    plot_epoch_train_val_loss(rows, out_dir / "loss_train_val_epoch.png", args.smooth, run_dir)
    plot_epoch_train_val_loss_zoom(rows, out_dir / "loss_train_val_epoch_zoom.png", args.smooth, run_dir)
    save_summary(rows, out_dir / "training_curve_summary.json")
    print(f"[done] source={source}")
    print(f"[done] plots={out_dir}")


if __name__ == "__main__":
    main()
