#!/usr/bin/env python
"""Generate a SedSimple-only KVL dataset from the v29 template.

Each sample directory contains:
- main.kvlp
- inputs/initial_top.kvl
- inputs/sealevel.kvl
- inputs/dispersion.kvl
- inputs/tect_map.kvl
- figures/*.png
- output/dispersion_out.kvl

This script intentionally stops at the SedSimple kvlp -> kvl stage. It does
not build RGT/property/seismic volumes.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
DEFAULT_TEMPLATE = ROOT / "input/dispersion_long_left1000_highstand_v29_v27_scaled1p6.kvlp"
DEFAULT_OUTPUT_ROOT = ROOT / "output/sedsimple_v29_kvl_dataset_10"
DEFAULT_SINE_OUTPUT_ROOT = ROOT / "output/sedsimple_v29_kvl_dataset_10_sineSL"
DEFAULT_SINE_REFERENCE = ROOT / "output/sedsimple_kvl_dataset/0/inputs/sealevel.kvl"
DEFAULT_SEED = 20260430


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate and run SedSimple KVL-only simulation samples from v29."
    )
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--start-id", type=int, default=0, help="First sample folder/index to generate.")
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--sealevel-mode",
        choices=(
            "perturb",
            "sine",
            "mixed-phase",
            "mixed-period",
            "line-phase",
            "sine-phase",
            "line-random-period",
            "sine-random-period",
        ),
        default="perturb",
        help=(
            "Sea-level generator. mixed-phase makes 10 phase-random line curves "
            "then 10 phase-random sine curves; mixed-period does the same with "
            "random period and bounded amplitude."
        ),
    )
    parser.add_argument(
        "--sine-reference-sealevel",
        type=Path,
        default=DEFAULT_SINE_REFERENCE,
        help="Reference sea-level KVL used by --sealevel-mode sine; its peak/trough timing and amplitudes are preserved with small perturbations.",
    )
    parser.add_argument(
        "--skip-run",
        action="store_true",
        help="Only generate configs/figures; do not call sedSimple.",
    )
    parser.add_argument(
        "--reuse-existing",
        action="store_true",
        help="Do not rerun a sample if output/dispersion_out.kvl already exists.",
    )
    parser.add_argument(
        "--summary-tag",
        default="",
        help="Optional suffix for summary/manifest files, e.g. 20_39_phase.",
    )
    return parser.parse_args()


def strip_comment(line: str) -> str:
    return line.split("!", 1)[0].strip()


def template_includes(template_text: str) -> list[str]:
    includes: list[str] = []
    for line in template_text.splitlines():
        stripped = strip_comment(line)
        if stripped.upper().startswith("INCLUDE"):
            includes.append(stripped.split("=", 1)[1].strip().strip('"'))
    if len(includes) < 4:
        raise ValueError(f"Expected at least 4 INCLUDE lines, found {len(includes)}")
    return includes[:4]


def read_kvl_array(path: Path) -> tuple[str, np.ndarray]:
    key: str | None = None
    rows: list[list[float]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            clean = strip_comment(line)
            if not clean:
                continue
            if "=" in clean and key is None:
                key = clean.split("=", 1)[0].strip()
                continue
            rows.append([float(item) for item in clean.split()])
    if key is None:
        raise ValueError(f"Could not find KVL key in {path}")
    if not rows:
        raise ValueError(f"No numeric data in {path}")
    return key, np.asarray(rows, dtype=np.float64)


def write_kvl_array(path: Path, key: str, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(f"{key} =\n")
        for row in np.asarray(array):
            handle.write(" " + " ".join(f"{float(value):.4f}" for value in np.ravel(row)) + "\n")


def relative_to_root(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(resolved)


def rewrite_config(
    template_text: str,
    sample_id: int,
    main_path: Path,
    outfile: Path,
    top_path: Path,
    sealevel_path: Path,
    dispersion_path: Path,
    tect_path: Path,
    disp_factor: float,
    tect_factor: float,
) -> str:
    include_paths = [
        relative_to_root(top_path),
        relative_to_root(sealevel_path),
        relative_to_root(dispersion_path),
        relative_to_root(tect_path),
    ]
    include_idx = 0
    lines: list[str] = []
    for line in template_text.splitlines():
        stripped = strip_comment(line)
        upper = stripped.upper()
        if upper.startswith("TITLE"):
            lines.append(f'TITLE = "v29 dataset sample {sample_id}"')
            continue
        if upper.startswith("OUTFILE"):
            lines.append(f'OUTFILE = "{relative_to_root(outfile)}"')
            continue
        if upper.startswith("DISP_FACTOR"):
            lines.append(f"DISP_FACTOR = {disp_factor:.5f}")
            continue
        if upper.startswith("TECT_FACTOR"):
            lines.append(f"TECT_FACTOR = {tect_factor:.5f}")
            continue
        if upper.startswith("INCLUDE") and include_idx < len(include_paths):
            lines.append(f'INCLUDE = "{include_paths[include_idx]}"')
            include_idx += 1
            continue
        lines.append(line)
    if include_idx != len(include_paths):
        raise ValueError(f"Only replaced {include_idx} includes for {main_path}")
    return "\n".join(lines) + "\n"


def smooth_random_surface(base: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, dict[str, float]]:
    ny, nx = base.shape
    x = np.linspace(0.0, 1.0, nx, dtype=np.float64)
    y = np.linspace(0.0, 1.0, ny, dtype=np.float64)
    xx, yy = np.meshgrid(x, y)

    params = {
        "top_shift_m": float(rng.uniform(-45.0, 45.0)),
        "top_tilt_x_m": float(rng.uniform(-90.0, 90.0)),
        "top_tilt_y_m": float(rng.uniform(-35.0, 35.0)),
        "top_wave_amp_m": float(rng.uniform(12.0, 55.0)),
        "top_wave_kx": float(rng.integers(1, 4)),
        "top_wave_ky": float(rng.integers(0, 3)),
        "top_wave_phase": float(rng.uniform(0.0, 2.0 * np.pi)),
        "top_gauss_amp_m": float(rng.uniform(-80.0, 80.0)),
        "top_gauss_cx": float(rng.uniform(0.25, 0.80)),
        "top_gauss_cy": float(rng.uniform(0.15, 0.85)),
        "top_gauss_sigma": float(rng.uniform(0.12, 0.30)),
    }
    wave = params["top_wave_amp_m"] * np.sin(
        2.0
        * np.pi
        * (params["top_wave_kx"] * xx + params["top_wave_ky"] * yy + params["top_wave_phase"])
    )
    gauss = params["top_gauss_amp_m"] * np.exp(
        -(
            (xx - params["top_gauss_cx"]) ** 2
            + (yy - params["top_gauss_cy"]) ** 2
        )
        / (2.0 * params["top_gauss_sigma"] ** 2)
    )
    tilt = params["top_tilt_x_m"] * (xx - 0.5) + params["top_tilt_y_m"] * (yy - 0.5)
    out = base + params["top_shift_m"] + tilt + wave + gauss
    return out.astype(np.float64), params


def perturb_sealevel(base_curve: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, dict[str, float]]:
    time_values = base_curve[:, 0]
    levels = base_curve[:, 1]
    t = (time_values - time_values.min()) / max(float(np.ptp(time_values)), 1.0)
    mean = float(np.mean(levels))
    params = {
        "sealevel_shift_m": float(rng.uniform(-45.0, 35.0)),
        "sealevel_amp_scale": float(rng.uniform(0.78, 1.24)),
        "sealevel_trend_m": float(rng.uniform(-35.0, 35.0)),
        "sealevel_wave_amp_m": float(rng.uniform(0.0, 28.0)),
        "sealevel_wave_cycles": float(rng.integers(1, 4)),
        "sealevel_wave_phase": float(rng.uniform(0.0, 2.0 * np.pi)),
    }
    varied = (
        mean
        + params["sealevel_amp_scale"] * (levels - mean)
        + params["sealevel_shift_m"]
        + params["sealevel_trend_m"] * (t - 0.5)
        + params["sealevel_wave_amp_m"]
        * np.sin(2.0 * np.pi * params["sealevel_wave_cycles"] * t + params["sealevel_wave_phase"])
    )
    return np.column_stack([time_values, varied]), params


def sine_like_reference_sealevel(
    reference_curve: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, float]]:
    """Replace the reference polyline cycles with smooth half-cosine sine arcs."""
    ref_t = reference_curve[:, 0].astype(np.float64, copy=False)
    ref_y = reference_curve[:, 1].astype(np.float64, copy=False)
    t_norm = (ref_t - ref_t.min()) / max(float(np.ptp(ref_t)), 1.0)
    mean = float(np.mean(ref_y))
    params = {
        "sealevel_sine_ref_min_m": float(np.min(ref_y)),
        "sealevel_sine_ref_max_m": float(np.max(ref_y)),
        "sealevel_sine_amp_scale": float(rng.uniform(0.92, 1.08)),
        "sealevel_sine_shift_m": float(rng.uniform(-10.0, 10.0)),
        "sealevel_sine_trend_perturb_m": float(rng.uniform(-18.0, 18.0)),
        "sealevel_sine_peak_noise_std_m": float(rng.uniform(1.5, 5.0)),
    }
    ctrl_y = (
        mean
        + params["sealevel_sine_amp_scale"] * (ref_y - mean)
        + params["sealevel_sine_shift_m"]
        + params["sealevel_sine_trend_perturb_m"] * (t_norm - 0.5)
        + rng.normal(0.0, params["sealevel_sine_peak_noise_std_m"], size=ref_y.shape)
    )

    dt = float(np.median(np.diff(ref_t))) if ref_t.size > 1 else 10.0
    output_dt = min(max(dt / 25.0, 5.0), 10.0)
    n_samples = int(round((float(ref_t[-1]) - float(ref_t[0])) / output_dt)) + 1
    time_values = np.linspace(float(ref_t[0]), float(ref_t[-1]), max(n_samples, 501), dtype=np.float64)
    varied = np.empty_like(time_values)

    for k in range(len(ref_t) - 1):
        t0 = float(ref_t[k])
        t1 = float(ref_t[k + 1])
        y0 = float(ctrl_y[k])
        y1 = float(ctrl_y[k + 1])
        if k == len(ref_t) - 2:
            idx = (time_values >= t0) & (time_values <= t1)
        else:
            idx = (time_values >= t0) & (time_values < t1)
        u = (time_values[idx] - t0) / max(t1 - t0, 1e-6)
        varied[idx] = y0 + (y1 - y0) * 0.5 * (1.0 - np.cos(np.pi * u))

    return np.column_stack([time_values, varied]), params


def reference_wave_values(
    ref_t: np.ndarray,
    ref_y: np.ndarray,
    query_t: np.ndarray,
    smooth: bool,
) -> np.ndarray:
    """Periodic lookup in the reference sea-level curve."""
    start = float(ref_t[0])
    duration = float(ref_t[-1] - ref_t[0])
    if duration <= 0.0:
        raise ValueError("Reference sea-level curve must have increasing time")

    wrapped_t = ((query_t - start) % duration) + start
    idx = np.searchsorted(ref_t, wrapped_t, side="right") - 1
    idx = np.clip(idx, 0, len(ref_t) - 2)
    denom = np.maximum(ref_t[idx + 1] - ref_t[idx], 1e-6)
    u = (wrapped_t - ref_t[idx]) / denom
    weight = 0.5 * (1.0 - np.cos(np.pi * u)) if smooth else u
    return ref_y[idx] + (ref_y[idx + 1] - ref_y[idx]) * weight


def reference_phase_sealevel(
    reference_curve: np.ndarray,
    rng: np.random.Generator,
    shape: str,
    random_period: bool,
) -> tuple[np.ndarray, dict[str, float]]:
    """Generate line/sine sea-level curves from the reference with random phase.

    The random-period mode keeps amplitudes inside the reference min/max so the
    curves stay in the same sea-level range as the template.
    """
    ref_t = reference_curve[:, 0].astype(np.float64, copy=False)
    ref_y = reference_curve[:, 1].astype(np.float64, copy=False)
    if len(ref_t) < 3:
        raise ValueError("Reference sea-level curve needs at least three points")

    ref_step = float(np.median(np.diff(ref_t)))
    ref_period = 2.0 * ref_step
    duration = float(ref_t[-1] - ref_t[0])
    output_dt = 25.0 if shape == "line" else min(max(ref_step / 25.0, 5.0), 10.0)
    n_samples = int(round(duration / output_dt)) + 1
    time_values = np.linspace(float(ref_t[0]), float(ref_t[-1]), max(n_samples, 201), dtype=np.float64)

    phase = float(rng.uniform(0.0, duration))
    if random_period:
        period = ref_period * float(rng.uniform(0.78, 1.28))
        amp_scale = float(rng.uniform(0.74, 0.98))
        vertical_shift = float(rng.uniform(-6.0, 6.0))
    else:
        period = ref_period
        amp_scale = float(rng.uniform(0.90, 1.00))
        vertical_shift = float(rng.uniform(-4.0, 4.0))
    point_noise = 0.0

    time_scale = ref_period / max(period, 1e-6)
    query_t = float(ref_t[0]) + (time_values - float(ref_t[0])) * time_scale + phase
    levels = reference_wave_values(ref_t, ref_y, query_t, smooth=(shape == "sine"))
    mean = float(np.mean(ref_y))
    levels = mean + amp_scale * (levels - mean) + vertical_shift
    if point_noise > 0.0:
        levels = levels + rng.normal(0.0, point_noise, size=levels.shape)
    levels = np.clip(levels, float(np.min(ref_y)), float(np.max(ref_y)))

    params = {
        "sealevel_shape": shape,
        "sealevel_period_mode": "random" if random_period else "template",
        "sealevel_reference": "phase_reference",
        "sealevel_phase_time": phase,
        "sealevel_phase_fraction": phase / duration,
        "sealevel_period": period,
        "sealevel_period_ref": ref_period,
        "sealevel_amp_scale": amp_scale,
        "sealevel_shift_m": vertical_shift,
        "sealevel_point_noise_std_m": point_noise,
        "sealevel_ref_min_m": float(np.min(ref_y)),
        "sealevel_ref_max_m": float(np.max(ref_y)),
    }
    return np.column_stack([time_values, levels]), params


def perturb_dispersion(base_curve: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, dict[str, float]]:
    level = base_curve[:, 0]
    factor = base_curve[:, 1]
    normalized = (level - level.mean()) / max(float(np.ptp(level)), 1.0)
    params = {
        "disp_level_shift_m": float(rng.uniform(-80.0, 80.0)),
        "disp_factor_scale": float(rng.uniform(0.78, 1.28)),
        "disp_level_slope": float(rng.uniform(-0.22, 0.22)),
        "disp_peak_boost": float(rng.uniform(-0.14, 0.18)),
    }
    modifier = 1.0 + params["disp_level_slope"] * normalized
    modifier += params["disp_peak_boost"] * np.exp(-((level - 0.0) ** 2) / (2.0 * 180.0**2))
    varied = np.clip(factor * params["disp_factor_scale"] * modifier, 0.01, 1.20)
    return np.column_stack([level + params["disp_level_shift_m"], varied]), params


def perturb_tect_map(base: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, dict[str, float]]:
    ny, nx = base.shape
    x = np.linspace(0.0, 1.0, nx, dtype=np.float64)
    y = np.linspace(0.0, 1.0, ny, dtype=np.float64)
    xx, yy = np.meshgrid(x, y)
    params = {
        "tect_mean_shift": float(rng.uniform(-0.08, 0.08)),
        "tect_contrast_scale": float(rng.uniform(0.82, 1.20)),
        "tect_tilt_x": float(rng.uniform(-0.18, 0.18)),
        "tect_tilt_y": float(rng.uniform(-0.08, 0.08)),
        "tect_wave_amp": float(rng.uniform(0.00, 0.10)),
        "tect_wave_phase": float(rng.uniform(0.0, 2.0 * np.pi)),
        "tect_basin_amp": float(rng.uniform(-0.18, 0.18)),
        "tect_basin_cx": float(rng.uniform(0.35, 0.85)),
        "tect_basin_cy": float(rng.uniform(0.15, 0.85)),
    }
    mean = float(np.mean(base))
    wave = params["tect_wave_amp"] * np.sin(2.0 * np.pi * (2.0 * xx + yy) + params["tect_wave_phase"])
    basin = params["tect_basin_amp"] * np.exp(
        -(
            (xx - params["tect_basin_cx"]) ** 2 / (2.0 * 0.20**2)
            + (yy - params["tect_basin_cy"]) ** 2 / (2.0 * 0.28**2)
        )
    )
    varied = (
        mean
        + params["tect_contrast_scale"] * (base - mean)
        + params["tect_mean_shift"]
        + params["tect_tilt_x"] * (xx - 0.5)
        + params["tect_tilt_y"] * (yy - 0.5)
        + wave
        + basin
    )
    return np.clip(varied, 0.35, 1.65), params


def plot_map(array: np.ndarray, title: str, output: Path, cmap: str = "terrain") -> None:
    fig, ax = plt.subplots(figsize=(8.5, 3.8), constrained_layout=True)
    im = ax.imshow(array, origin="lower", aspect="auto", cmap=cmap)
    ax.set_xlabel("X index")
    ax.set_ylabel("Y index")
    cbar = fig.colorbar(im, ax=ax, shrink=0.82)
    cbar.set_ticks([])
    fig.savefig(output, dpi=170)
    plt.close(fig)


def plot_curve(curve: np.ndarray, title: str, output: Path, ylabel: str) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 3.2), constrained_layout=True)
    ax.plot(curve[:, 0], curve[:, 1], lw=2.0)
    ax.set_xlabel("Time / level")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.28)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def plot_sample_panel(
    sample_id: int,
    top: np.ndarray,
    sealevel: np.ndarray,
    dispersion: np.ndarray,
    tect: np.ndarray,
    output: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.5), constrained_layout=True)
    im0 = axes[0, 0].imshow(top, origin="lower", aspect="auto", cmap="terrain")
    cbar0 = fig.colorbar(im0, ax=axes[0, 0], shrink=0.72)
    cbar0.set_ticks([])

    axes[0, 1].plot(sealevel[:, 0], sealevel[:, 1], lw=1.8)
    axes[0, 1].grid(True, alpha=0.25)

    axes[1, 0].plot(dispersion[:, 0], dispersion[:, 1], lw=1.8)
    axes[1, 0].grid(True, alpha=0.25)

    im3 = axes[1, 1].imshow(tect, origin="lower", aspect="auto", cmap="viridis")
    cbar3 = fig.colorbar(im3, ax=axes[1, 1], shrink=0.72)
    cbar3.set_ticks([])
    fig.savefig(output, dpi=170)
    plt.close(fig)


def plot_all_curves(
    records: list[dict[str, Any]],
    curve_key: str,
    title: str,
    output: Path,
    xlabel: str,
    ylabel: str,
) -> None:
    fig, ax = plt.subplots(figsize=(11.5, 4.1), constrained_layout=True)
    for record in records:
        curve = np.asarray(record[curve_key])
        ax.plot(curve[:, 0], curve[:, 1], lw=1.35, alpha=0.88)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_map_grid(
    records: list[dict[str, Any]],
    map_key: str,
    title: str,
    output: Path,
    cmap: str,
) -> None:
    arrays = [np.asarray(record[map_key]) for record in records]
    vmin = min(float(np.nanmin(item)) for item in arrays)
    vmax = max(float(np.nanmax(item)) for item in arrays)
    cols = 5
    rows = int(np.ceil(len(arrays) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(15, 3.0 * rows), constrained_layout=True)
    axes_arr = np.atleast_1d(axes).ravel()
    last_im = None
    for idx, ax in enumerate(axes_arr):
        if idx >= len(arrays):
            ax.axis("off")
            continue
        last_im = ax.imshow(arrays[idx], origin="lower", aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_xticks([])
        ax.set_yticks([])
    if last_im is not None:
        fig.colorbar(last_im, ax=axes_arr.tolist(), shrink=0.75)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def run_sedsimple(config_path: Path, log_path: Path) -> dict[str, Any]:
    start = time.time()
    sed_simple = shutil.which("Simple") or shutil.which("sedSimple")
    if sed_simple is None:
        raise FileNotFoundError("Simple/sedSimple was not found on PATH")
    proc = subprocess.run(
        [sed_simple, relative_to_root(config_path)],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    log_path.write_text(proc.stdout, encoding="utf-8", newline="\n")
    return {"returncode": proc.returncode, "seconds": time.time() - start, "command": sed_simple}


def complete_existing_sample(sample_dir: Path, outfile: Path) -> bool:
    metadata_path = sample_dir / "metadata.json"
    if not outfile.is_file() or not metadata_path.is_file():
        return False
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    status = metadata.get("status")
    if status not in {"ok", "reused"}:
        return False
    if status == "ok" and int(metadata.get("returncode", -1)) != 0:
        return False
    expected_size = int(metadata.get("output_kvl_bytes", 0))
    actual_size = outfile.stat().st_size
    if expected_size <= 0:
        return actual_size > 0
    return actual_size == expected_size


def write_parameter_table(records: list[dict[str, Any]], output: Path) -> None:
    fieldnames = [
        "sample_id",
        "status",
        "output_kvl_bytes",
        "sealevel_mode",
        "sealevel_batch_mode",
        "sealevel_shape",
        "sealevel_period_mode",
        "sealevel_reference",
        "sealevel_phase_time",
        "sealevel_phase_fraction",
        "sealevel_period",
        "sealevel_period_ref",
        "sealevel_ref_min_m",
        "sealevel_ref_max_m",
        "disp_factor",
        "tect_factor",
        "top_shift_m",
        "top_tilt_x_m",
        "top_tilt_y_m",
        "sealevel_shift_m",
        "sealevel_amp_scale",
        "sealevel_point_noise_std_m",
        "sealevel_sine_reference",
        "sealevel_sine_ref_min_m",
        "sealevel_sine_ref_max_m",
        "sealevel_sine_amp_scale",
        "sealevel_sine_shift_m",
        "sealevel_sine_trend_perturb_m",
        "sealevel_sine_peak_noise_std_m",
        "disp_factor_scale",
        "tect_mean_shift",
        "tect_contrast_scale",
    ]
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            row = {field: record.get(field, "") for field in fieldnames}
            writer.writerow(row)


def concrete_sealevel_mode(batch_mode: str, sample_id: int, start_id: int, count: int) -> str:
    if batch_mode == "mixed-phase":
        return "line-phase" if sample_id - start_id < count // 2 else "sine-phase"
    if batch_mode == "mixed-period":
        return "line-random-period" if sample_id - start_id < count // 2 else "sine-random-period"
    return batch_mode


def mode_uses_reference(mode: str) -> bool:
    return mode in {
        "sine",
        "mixed-phase",
        "mixed-period",
        "line-phase",
        "sine-phase",
        "line-random-period",
        "sine-random-period",
    }


def main() -> int:
    args = parse_args()
    template = args.template if args.template.is_absolute() else ROOT / args.template
    requested_output_root = args.output_root
    if args.sealevel_mode == "sine" and requested_output_root == DEFAULT_OUTPUT_ROOT:
        requested_output_root = DEFAULT_SINE_OUTPUT_ROOT
    output_root = requested_output_root if requested_output_root.is_absolute() else ROOT / requested_output_root
    output_root.mkdir(parents=True, exist_ok=True)
    summary_dir = output_root / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)

    template_text = template.read_text(encoding="utf-8")
    top_inc, sealevel_inc, dispersion_inc, tect_inc = template_includes(template_text)
    top_key, base_top = read_kvl_array(ROOT / top_inc)
    sealevel_key, base_sealevel = read_kvl_array(ROOT / sealevel_inc)
    dispersion_key, base_dispersion = read_kvl_array(ROOT / dispersion_inc)
    tect_key, base_tect = read_kvl_array(ROOT / tect_inc)
    sine_reference = base_sealevel
    sine_reference_path = args.sine_reference_sealevel
    if mode_uses_reference(args.sealevel_mode):
        if not sine_reference_path.is_absolute():
            sine_reference_path = ROOT / sine_reference_path
        if sine_reference_path.is_file():
            sine_key, sine_reference = read_kvl_array(sine_reference_path)
            if sine_key.upper() != sealevel_key.upper():
                raise ValueError(f"Unexpected sine reference key: {sine_key}; expected {sealevel_key}")
        else:
            print(f"[Warn] sine reference not found, using template sea level: {sine_reference_path}")

    if top_key.upper() != "TOP" or tect_key.upper() != "TECT_MAP":
        raise ValueError(f"Unexpected map keys: {top_key}, {tect_key}")

    records: list[dict[str, Any]] = []

    for sample_id in range(args.start_id, args.start_id + args.count):
        rng = np.random.default_rng(args.seed + sample_id)
        sample_dir = output_root / str(sample_id)
        inputs_dir = sample_dir / "inputs"
        figures_dir = sample_dir / "figures"
        sample_output_dir = sample_dir / "output"
        for path in (inputs_dir, figures_dir, sample_output_dir):
            path.mkdir(parents=True, exist_ok=True)

        top, top_params = smooth_random_surface(base_top, rng)
        sample_sealevel_mode = concrete_sealevel_mode(
            args.sealevel_mode,
            sample_id,
            args.start_id,
            args.count,
        )
        if sample_sealevel_mode == "sine":
            sealevel, sealevel_params = sine_like_reference_sealevel(sine_reference, rng)
            sealevel_params["sealevel_sine_reference"] = str(sine_reference_path)
        elif sample_sealevel_mode in {"line-phase", "sine-phase"}:
            sealevel, sealevel_params = reference_phase_sealevel(
                sine_reference,
                rng,
                shape="line" if sample_sealevel_mode == "line-phase" else "sine",
                random_period=False,
            )
            sealevel_params["sealevel_sine_reference"] = str(sine_reference_path)
        elif sample_sealevel_mode in {"line-random-period", "sine-random-period"}:
            sealevel, sealevel_params = reference_phase_sealevel(
                sine_reference,
                rng,
                shape="line" if sample_sealevel_mode == "line-random-period" else "sine",
                random_period=True,
            )
            sealevel_params["sealevel_sine_reference"] = str(sine_reference_path)
        else:
            sealevel, sealevel_params = perturb_sealevel(base_sealevel, rng)
        dispersion, dispersion_params = perturb_dispersion(base_dispersion, rng)
        tect, tect_params = perturb_tect_map(base_tect, rng)

        disp_factor = float(0.130 * rng.uniform(0.86, 1.18))
        tect_factor = float(-0.080 * rng.uniform(0.78, 1.22))

        top_path = inputs_dir / "initial_top.kvl"
        sealevel_path = inputs_dir / "sealevel.kvl"
        dispersion_path = inputs_dir / "dispersion.kvl"
        tect_path = inputs_dir / "tect_map.kvl"
        outfile = sample_output_dir / "dispersion_out.kvl"
        main_path = sample_dir / "main.kvlp"

        write_kvl_array(top_path, top_key, top)
        write_kvl_array(sealevel_path, sealevel_key, sealevel)
        write_kvl_array(dispersion_path, dispersion_key, dispersion)
        write_kvl_array(tect_path, tect_key, tect)

        config_text = rewrite_config(
            template_text,
            sample_id,
            main_path,
            outfile,
            top_path,
            sealevel_path,
            dispersion_path,
            tect_path,
            disp_factor,
            tect_factor,
        )
        main_path.write_text(config_text, encoding="utf-8", newline="\n")

        plot_map(top, f"sample {sample_id} initial top", figures_dir / "initial_top.png", cmap="terrain")
        plot_curve(sealevel, f"sample {sample_id} sea level", figures_dir / "sealevel_curve.png", "Sea level (m)")
        plot_curve(dispersion, f"sample {sample_id} level-dispersion", figures_dir / "dispersion_curve.png", "Dispersion multiplier")
        plot_map(tect, f"sample {sample_id} tectonic map", figures_dir / "tect_map.png", cmap="viridis")
        plot_sample_panel(sample_id, top, sealevel, dispersion, tect, figures_dir / "initial_conditions_panel.png")

        record: dict[str, Any] = {
            "sample_id": sample_id,
            "sample_dir": str(sample_dir),
            "main_kvlp": str(main_path),
            "output_kvl": str(outfile),
            "sealevel_mode": sample_sealevel_mode,
            "sealevel_batch_mode": args.sealevel_mode,
            "disp_factor": disp_factor,
            "tect_factor": tect_factor,
            "top": top,
            "sealevel": sealevel,
            "dispersion": dispersion,
            "tect": tect,
            **top_params,
            **sealevel_params,
            **dispersion_params,
            **tect_params,
        }

        if args.skip_run:
            record["status"] = "config_only"
        elif args.reuse_existing and complete_existing_sample(sample_dir, outfile):
            record["status"] = "reused"
            record["returncode"] = 0
            record["seconds"] = 0.0
            record["output_kvl_bytes"] = outfile.stat().st_size
        else:
            run_info = run_sedsimple(main_path, sample_dir / "run.log")
            record.update(run_info)
            record["status"] = "ok" if run_info["returncode"] == 0 and outfile.exists() else "failed"
            record["output_kvl_bytes"] = outfile.stat().st_size if outfile.exists() else 0

        metadata = {
            key: value
            for key, value in record.items()
            if key not in {"top", "sealevel", "dispersion", "tect"}
        }
        (sample_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False),
            encoding="utf-8",
            newline="\n",
        )
        print(
            f"[{sample_id}] {record['status']} "
            f"disp={disp_factor:.4f} tect={tect_factor:.4f} "
            f"bytes={record.get('output_kvl_bytes', 0)}",
            flush=True,
        )
        records.append(record)

    summary_suffix = f"_{args.summary_tag}" if args.summary_tag else ""
    plot_all_curves(
        records,
        "sealevel",
        "All sea-level curves",
        summary_dir / f"sealevel_all{summary_suffix}.png",
        "Time",
        "Sea level (m)",
    )
    plot_all_curves(
        records,
        "dispersion",
        "All level-dispersion curves",
        summary_dir / f"dispersion_all{summary_suffix}.png",
        "Relative sea level",
        "Dispersion multiplier",
    )
    plot_map_grid(
        records,
        "top",
        "Initial top surfaces",
        summary_dir / f"initial_top_grid{summary_suffix}.png",
        cmap="terrain",
    )
    plot_map_grid(
        records,
        "tect",
        "Tectonic maps",
        summary_dir / f"tect_map_grid{summary_suffix}.png",
        cmap="viridis",
    )

    lightweight = []
    for record in records:
        lightweight.append(
            {
                key: value
                for key, value in record.items()
                if key not in {"top", "sealevel", "dispersion", "tect"}
            }
        )
    manifest_name = f"manifest{summary_suffix}.json" if summary_suffix else "manifest.json"
    parameters_name = f"parameters{summary_suffix}.csv" if summary_suffix else "parameters.csv"
    (output_root / manifest_name).write_text(
        json.dumps(lightweight, indent=2, ensure_ascii=False),
        encoding="utf-8",
        newline="\n",
    )
    write_parameter_table(lightweight, output_root / parameters_name)
    print(f"[Done] dataset root: {output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
