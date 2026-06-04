#!/usr/bin/env python
"""Build section-level training samples from SedSimple KVL simulations.

For each SedSimple sample folder this script:
1. builds preserved-property volumes from dispersion_out.kvl;
2. prepares Java FSM inputs using raw Zp + raw Vp volumes;
3. runs the Java FSM seismic model;
4. exports long-axis sections every requested spacing;
5. simulates evenly spaced random wells on each section from lithofacies/porosity/permeability/RGT.

Each exported training sample is one folder:

  <training-root>/<global_id>/
    section.npz
    wells.csv
    wells.npz
    metadata.json
    preview.png          optional

The main array layout is:
  seismic_time:      (distance, time)
  seismic_time_flipped: (distance, time_display), matching the requested
                       "flipped" Java seismic preview
  seismic_depth:     (distance, elevation_top_to_bottom)
  lithofacies:       (distance, elevation_top_to_bottom)
  porosity:          (distance, elevation_top_to_bottom)
  permeability_md:   (distance, elevation_top_to_bottom)
  rgt:               (distance, elevation_top_to_bottom)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np


ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET_ROOT = ROOT / "output" / "sedsimple_kvl_dataset"
DEFAULT_WORK_ROOT = ROOT / "output" / "training_dataset_work_raw_java_elevation_fixed"
DEFAULT_TRAINING_ROOT = ROOT / "output" / "training_dataset_raw_java_sections_elevation_fixed"
DEFAULT_FSM_DIR = ROOT / "huig2hh" / "3-GFM" / "fsm"
WELL_MARKER_COLOR = "#ffd400"
DEPOSITIONAL_FACIES_NAMES = [
    "Offshore/prodelta mud",
    "Bay/lagoon fill",
    "Shoreface sand",
    "Mouth bar/delta front/lobe",
    "Channel/distributary channel sand",
    "Tide-influenced sand",
    "Coastal plain/swamp",
    "Uncertain/mixed",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build section training samples from SedSimple KVL outputs."
    )
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--work-root", type=Path, default=DEFAULT_WORK_ROOT)
    parser.add_argument("--training-root", type=Path, default=DEFAULT_TRAINING_ROOT)
    parser.add_argument("--start-id", type=int, default=0)
    parser.add_argument("--end-id", type=int, default=59, help="Inclusive model id.")
    parser.add_argument(
        "--axis",
        choices=("auto", "x", "y"),
        default="auto",
        help="'x' exports fixed-Y inline sections; 'y' exports fixed-X sections.",
    )
    parser.add_argument("--slice-spacing-m", type=float, default=100.0)
    parser.add_argument("--distance-min-km", type=float, default=6.0)
    parser.add_argument("--distance-max-km", type=float, default=16.0)
    parser.add_argument("--start-sample-index", type=int, default=0)
    parser.add_argument("--max-sections", type=int, default=None)
    parser.add_argument("--seed", type=int, default=20260501)

    parser.add_argument("--dz", type=float, default=2.0)
    parser.add_argument("--dt", type=float, default=0.002)
    parser.add_argument("--python-nt", type=int, default=320)
    parser.add_argument("--java-nt", type=int, default=None)
    parser.add_argument("--fpeak", type=float, default=38.0)
    parser.add_argument("--volume-seismic-mode", choices=("biot", "smooth_elastic"), default="biot")

    parser.add_argument("--fsm-dir", type=Path, default=DEFAULT_FSM_DIR)
    parser.add_argument("--java-bin", default=None, help="Optional java executable path/name.")
    parser.add_argument("--java-heap", default="12g")
    parser.add_argument("--skip-java", action="store_true", help="Only build volumes and Java inputs.")
    parser.add_argument("--skip-volume-build", action="store_true")
    parser.add_argument("--skip-java-input", action="store_true")
    parser.add_argument("--reuse-existing", action="store_true")
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Record failed source models in the manifest and continue with later models.",
    )

    parser.add_argument("--wells-min", type=int, default=2)
    parser.add_argument("--wells-max", type=int, default=6)
    parser.add_argument(
        "--well-min-spacing-m",
        type=float,
        default=1000.0,
        help="Minimum lateral spacing between wells along one section.",
    )
    parser.add_argument(
        "--well-placement",
        choices=("uniform", "random"),
        default="uniform",
        help="uniform spreads wells across the valid section with small jitter; random keeps old-style random picks.",
    )
    parser.add_argument("--well-min-samples", type=int, default=48)
    parser.add_argument("--well-max-samples", type=int, default=None)
    parser.add_argument(
        "--well-log-step",
        type=int,
        default=1,
        help="Use every N depth samples in saved well logs.",
    )
    parser.add_argument(
        "--export-seismic-scale-labels",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Also save lightly smoothed auxiliary labels. Lithofacies stays raw; "
            "porosity/RGT are smoothed directly and permeability is smoothed in log10 space."
        ),
    )
    parser.add_argument(
        "--label-smooth-distance-m",
        type=float,
        default=100.0,
        help="Gaussian sigma along the section for auxiliary seismic-scale labels.",
    )
    parser.add_argument(
        "--label-smooth-z-m",
        type=float,
        default=8.0,
        help="Gaussian sigma vertically for auxiliary seismic-scale labels.",
    )
    parser.add_argument("--preview-count", type=int, default=0)
    parser.add_argument("--preview-dpi", type=int, default=140)
    return parser.parse_args()


def resolve_rooted(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def dz_tag(dz: float) -> str:
    raw = f"{float(dz):.6f}".rstrip("0").rstrip(".")
    return "dz" + raw.replace(".", "p").replace("-", "m")


def run_cmd(cmd: list[str], cwd: Path, log_path: Path, reuse: bool = False) -> float:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    with log_path.open("w", encoding="utf-8", newline="\n") as log:
        log.write("$ " + " ".join(str(x) for x in cmd) + "\n\n")
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    seconds = time.time() - start
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed with code {proc.returncode}: {' '.join(cmd)}; see {log_path}")
    if reuse:
        return 0.0
    return seconds


def expected_dat(path: Path, shape: tuple[int, ...]) -> bool:
    return path.is_file() and path.stat().st_size == int(np.prod(shape)) * 4


def load_shape(java_input_dir: Path) -> dict[str, Any]:
    with (java_input_dir / "shape.json").open("r", encoding="utf-8") as f:
        return json.load(f)


def read_dat(path: Path, shape: tuple[int, ...]) -> np.ndarray:
    data = np.fromfile(path, dtype="<f4")
    expected = int(np.prod(shape))
    if data.size != expected:
        raise ValueError(f"{path} has {data.size} float32 samples, expected {expected}")
    return data.reshape(shape)


def choose_axis(axis: str, nx: int, ny: int) -> str:
    if axis != "auto":
        return axis
    return "x" if nx >= ny else "y"


def line_indices_for_spacing(coords_km: np.ndarray, spacing_m: float) -> list[int]:
    if coords_km.size == 0:
        return []
    if coords_km.size == 1:
        return [0]
    spacing_km = float(spacing_m) / 1000.0
    d = float(np.nanmedian(np.abs(np.diff(coords_km))))
    if not np.isfinite(d) or d <= 0.0:
        stride = 1
    else:
        stride = max(1, int(round(spacing_km / d)))
    return list(range(0, int(coords_km.size), stride))


def extract_section(volume: np.ndarray, axis: str, line_index: int) -> np.ndarray:
    """Return (distance, vertical) from a volume shaped (ny, nx, nvertical)."""
    if axis == "x":
        return volume[line_index, :, :]
    return volume[:, line_index, :]


def section_coord(axis: str, x_coords: np.ndarray, y_coords: np.ndarray) -> np.ndarray:
    return x_coords if axis == "x" else y_coords


def fixed_coord(axis: str, x_coords: np.ndarray, y_coords: np.ndarray, line_index: int) -> float:
    return float(y_coords[line_index] if axis == "x" else x_coords[line_index])


def crop_distance_window(
    coord: np.ndarray,
    arrays: Iterable[np.ndarray],
    distance_min_km: float | None,
    distance_max_km: float | None,
) -> tuple[np.ndarray, list[np.ndarray], tuple[int, int]]:
    """Crop section arrays to a distance window along the first axis."""
    coord = np.asarray(coord)
    keep = np.ones(coord.shape, dtype=bool)
    if distance_min_km is not None:
        keep &= coord >= float(distance_min_km)
    if distance_max_km is not None:
        keep &= coord <= float(distance_max_km)
    if not np.any(keep):
        raise ValueError(
            f"Distance crop {distance_min_km}..{distance_max_km} km keeps no samples "
            f"from coordinate range {float(coord.min())}..{float(coord.max())} km"
        )
    idx = np.where(keep)[0]
    i0 = int(idx[0])
    i1 = int(idx[-1]) + 1
    cropped = [np.asarray(a)[i0:i1] for a in arrays]
    return coord[i0:i1], cropped, (i0, i1)


def finite_mask(*arrays: np.ndarray) -> np.ndarray:
    mask = np.ones(arrays[0].shape, dtype=bool)
    for a in arrays:
        mask &= np.isfinite(a)
    return mask


def map_lithofacies_to_depositional(litho: np.ndarray, mask: np.ndarray) -> np.ndarray:
    dep = np.full(litho.shape, -1, dtype=np.int16)
    li = np.rint(litho).astype(np.int16)
    out = np.full(litho.shape, 7, dtype=np.int16)
    out[np.isin(li, [0, 13])] = 0
    out[np.isin(li, [1, 2])] = 1
    out[np.isin(li, [4, 5, 6])] = 2
    out[np.isin(li, [7, 8])] = 3
    out[np.isin(li, [3, 10])] = 4
    out[li == 9] = 5
    out[np.isin(li, [11, 12])] = 6
    dep[mask] = out[mask]
    return dep


def sample_step_m(coords: np.ndarray, fallback: float) -> float:
    if coords.size > 1:
        step = float(np.nanmedian(np.abs(np.diff(coords))))
        if np.isfinite(step) and step > 0:
            return step
    return fallback


def masked_gaussian_2d(
    values: np.ndarray,
    mask: np.ndarray,
    sigma_distance_samples: float,
    sigma_z_samples: float,
) -> np.ndarray:
    """Gaussian smooth a 2D section without bleeding values across NaN/outside-mask areas."""
    if sigma_distance_samples <= 0.0 and sigma_z_samples <= 0.0:
        return np.where(mask & np.isfinite(values), values, np.nan).astype(np.float32)
    try:
        from scipy.ndimage import gaussian_filter
    except Exception as exc:
        raise RuntimeError("scipy is required for --export-seismic-scale-labels") from exc

    valid = mask & np.isfinite(values)
    weights = valid.astype(np.float32)
    filled = np.where(valid, values, 0.0).astype(np.float32)
    sigma = (float(sigma_distance_samples), float(sigma_z_samples))
    num = gaussian_filter(filled * weights, sigma=sigma, mode="nearest")
    den = gaussian_filter(weights, sigma=sigma, mode="nearest")
    out = np.full(values.shape, np.nan, dtype=np.float32)
    ok = mask & (den > 1e-6)
    out[ok] = (num[ok] / den[ok]).astype(np.float32)
    return out


def build_seismic_scale_labels(
    porosity: np.ndarray,
    permeability_md: np.ndarray,
    rgt: np.ndarray,
    mask: np.ndarray,
    distance_km: np.ndarray,
    z_m: np.ndarray,
    smooth_distance_m: float,
    smooth_z_m: float,
) -> dict[str, np.ndarray | float]:
    """Build optional auxiliary labels at roughly seismic scale.

    These arrays do not replace the raw labels. They are saved alongside raw
    labels so later training can choose either target scale.
    """
    dx_m = sample_step_m(distance_km * 1000.0, fallback=max(float(smooth_distance_m), 1.0))
    dz_m = sample_step_m(z_m, fallback=max(float(smooth_z_m), 1.0))
    sigma_d = max(0.0, float(smooth_distance_m)) / max(dx_m, 1e-6)
    sigma_z = max(0.0, float(smooth_z_m)) / max(abs(dz_m), 1e-6)

    poro_s = masked_gaussian_2d(porosity, mask, sigma_d, sigma_z)
    rgt_s = masked_gaussian_2d(rgt, mask, sigma_d, sigma_z)
    log_perm = np.full_like(permeability_md, np.nan, dtype=np.float32)
    valid_perm = mask & np.isfinite(permeability_md) & (permeability_md > 0.0)
    log_perm[valid_perm] = np.log10(np.maximum(permeability_md[valid_perm], 1e-3)).astype(np.float32)
    log_perm_s = masked_gaussian_2d(log_perm, mask, sigma_d, sigma_z)
    perm_s = np.where(np.isfinite(log_perm_s), np.power(10.0, log_perm_s), np.nan).astype(np.float32)
    return {
        "porosity_seismic_scale": poro_s.astype(np.float32),
        "log10_permeability_seismic_scale": log_perm_s.astype(np.float32),
        "permeability_seismic_scale_md": perm_s,
        "rgt_seismic_scale": rgt_s.astype(np.float32),
        "label_smooth_sigma_distance_samples": float(sigma_d),
        "label_smooth_sigma_z_samples": float(sigma_z),
    }


def convert_time_to_elevation_top_down(
    seismic_time: np.ndarray,
    vp_m_s: np.ndarray,
    z_coords_m: np.ndarray,
    dt: float,
) -> np.ndarray:
    """Interpolate Java time seismic onto the project elevation grid.

    This intentionally mirrors convert_java_fsm_time_seismic_to_depth.py:
    first convert onto the original volume z order, then flip only for the
    training-sample convention.  That keeps the depth/elevation seismic shape
    consistent with the existing correct five-panel QC figures.
    """
    ny, nx, nz = vp_m_s.shape
    nt = seismic_time.shape[2]
    t_samples = np.arange(nt, dtype=np.float64) * float(dt)
    out_original = np.empty((ny, nx, nz), dtype=np.float32)
    vp = np.where(np.isfinite(vp_m_s) & (vp_m_s > 0.0), vp_m_s, 3000.0).astype(np.float64)
    z = np.asarray(z_coords_m, dtype=np.float64)
    dz = float(np.nanmedian(np.abs(np.diff(z)))) if z.size > 1 else 1.0
    for j in range(ny):
        for i in range(nx):
            tz = np.zeros(nz, dtype=np.float64)
            if nz > 1:
                tz[1:] = np.cumsum((2.0 * dz) / vp[j, i, 1:])
            out_original[j, i] = np.interp(
                tz,
                t_samples,
                seismic_time[j, i].astype(np.float64),
                left=np.nan,
                right=np.nan,
            )
    return out_original[:, :, ::-1]


def top_down_section(section: np.ndarray) -> np.ndarray:
    """Convert a (distance, elevation-ascending) section to top-to-bottom order."""
    return np.asarray(section)[:, ::-1]


def contiguous_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    idx = np.where(mask)[0]
    if idx.size == 0:
        return []
    breaks = np.where(np.diff(idx) > 1)[0]
    starts = np.r_[idx[0], idx[breaks + 1]]
    stops = np.r_[idx[breaks] + 1, idx[-1] + 1]
    return [(int(s), int(e)) for s, e in zip(starts, stops) if e > s]


def estimate_max_spaced_wells(candidate_x: list[int], distance_km: np.ndarray, min_spacing_km: float) -> int:
    if not candidate_x:
        return 0
    if min_spacing_km <= 0:
        return len(candidate_x)
    count = 0
    last_dist = -np.inf
    for ix in sorted(candidate_x, key=lambda i: float(distance_km[i])):
        dist = float(distance_km[ix])
        if dist - last_dist >= min_spacing_km:
            count += 1
            last_dist = dist
    return count


def choose_well_locations(
    rng: np.random.Generator,
    candidate_x: list[int],
    distance_km: np.ndarray,
    n_wells: int,
    min_spacing_km: float,
    placement: str,
) -> np.ndarray:
    """Choose lateral well positions with optional 1D spacing constraints."""
    if not candidate_x or n_wells <= 0:
        return np.array([], dtype=np.int32)

    candidate = np.array(sorted(set(candidate_x), key=lambda i: float(distance_km[i])), dtype=np.int32)
    candidate_dist = distance_km[candidate].astype(np.float64)
    n_wells = min(int(n_wells), candidate.size)

    def spaced_ok(ix: int, selected: list[int]) -> bool:
        if min_spacing_km <= 0:
            return True
        dist = float(distance_km[ix])
        return all(abs(dist - float(distance_km[j])) >= min_spacing_km for j in selected)

    max_spaced = estimate_max_spaced_wells(candidate.tolist(), distance_km, min_spacing_km)
    if max_spaced <= 0:
        return np.array([], dtype=np.int32)
    n_wells = min(n_wells, max_spaced)

    selected: list[int] = []
    if placement == "random":
        shuffled = candidate.copy()
        rng.shuffle(shuffled)
        for ix_raw in shuffled:
            ix = int(ix_raw)
            if spaced_ok(ix, selected):
                selected.append(ix)
                if len(selected) >= n_wells:
                    break
    else:
        lo = float(candidate_dist.min())
        hi = float(candidate_dist.max())
        if n_wells == 1 or hi <= lo:
            targets = np.array([(lo + hi) * 0.5], dtype=np.float64)
        else:
            targets = np.linspace(lo, hi, n_wells, dtype=np.float64)
            step = float(np.median(np.diff(targets)))
            jitter = min(0.20 * step, 0.25 * max(min_spacing_km, 0.0))
            if jitter > 0 and n_wells > 2:
                targets[1:-1] += rng.uniform(-jitter, jitter, size=n_wells - 2)
        for target in targets:
            order = np.argsort(np.abs(candidate_dist - target))
            for idx in order:
                ix = int(candidate[idx])
                if ix not in selected and spaced_ok(ix, selected):
                    selected.append(ix)
                    break

    if len(selected) < n_wells:
        remaining = [int(ix) for ix in candidate if int(ix) not in selected]
        while remaining and len(selected) < n_wells:
            if not selected:
                ix = remaining[len(remaining) // 2]
            else:
                distances = [
                    min(abs(float(distance_km[ix]) - float(distance_km[j])) for j in selected)
                    for ix in remaining
                ]
                ix = remaining[int(np.argmax(distances))]
            if spaced_ok(ix, selected):
                selected.append(ix)
            remaining.remove(ix)

    return np.array(sorted(selected, key=lambda i: float(distance_km[i])), dtype=np.int32)


def simulate_wells(
    rng: np.random.Generator,
    litho: np.ndarray,
    poro: np.ndarray,
    perm: np.ndarray,
    rgt: np.ndarray,
    mask: np.ndarray,
    distance_km: np.ndarray,
    z_m: np.ndarray,
    wells_min: int,
    wells_max: int,
    min_samples: int,
    max_samples: int | None,
    log_step: int,
    min_spacing_m: float = 1000.0,
    placement: str = "uniform",
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """Create vertical wells on one 2D section with realistic lateral spacing."""
    n_dist, _ = mask.shape
    candidate_x: list[int] = []
    candidate_runs: dict[int, list[tuple[int, int]]] = {}
    for ix in range(n_dist):
        runs = [run for run in contiguous_runs(mask[ix]) if run[1] - run[0] >= min_samples]
        if runs:
            candidate_x.append(ix)
            candidate_runs[ix] = runs

    if not candidate_x:
        empty = np.array([], dtype=np.float32)
        return [], {
            "well_id": np.array([], dtype=np.int32),
            "trace_index": np.array([], dtype=np.int32),
            "distance_km": empty,
            "z_index": np.array([], dtype=np.int32),
            "z_m": empty,
            "lithofacies": np.array([], dtype=np.int16),
            "porosity": empty,
            "permeability_md": empty,
            "rgt": empty,
        }

    min_spacing_km = max(0.0, float(min_spacing_m) / 1000.0)
    max_spaced = estimate_max_spaced_wells(candidate_x, distance_km, min_spacing_km)
    if max_spaced <= 0:
        max_spaced = len(candidate_x)
    low = min(max(1, int(wells_min)), max_spaced)
    high = min(max(low, int(wells_max)), max_spaced)
    n_wells = int(rng.integers(low, high + 1))
    chosen_x = choose_well_locations(
        rng=rng,
        candidate_x=candidate_x,
        distance_km=distance_km,
        n_wells=n_wells,
        min_spacing_km=min_spacing_km,
        placement=placement,
    )

    records: list[dict[str, Any]] = []
    arrays: dict[str, list[Any]] = {
        "well_id": [],
        "trace_index": [],
        "distance_km": [],
        "z_index": [],
        "z_m": [],
        "lithofacies": [],
        "porosity": [],
        "permeability_md": [],
        "rgt": [],
    }
    step = max(1, int(log_step))
    for well_id, ix_raw in enumerate(chosen_x):
        ix = int(ix_raw)
        run = candidate_runs[ix][int(rng.integers(0, len(candidate_runs[ix])))]
        run_start, run_stop = run
        run_len = run_stop - run_start
        max_len = run_len if max_samples is None else min(run_len, int(max_samples))
        if max_len < min_samples:
            length = run_len
        else:
            length = int(rng.integers(min_samples, max_len + 1))
        start_max = run_stop - length
        z0 = int(rng.integers(run_start, start_max + 1)) if start_max > run_start else run_start
        z1 = z0 + length
        z_idx = np.arange(z0, z1, step, dtype=np.int32)
        if z_idx.size == 0:
            continue

        records.append(
            {
                "well_id": well_id,
                "trace_index": ix,
                "distance_km": float(distance_km[ix]),
                "z_start_m": float(z_m[z_idx[0]]),
                "z_stop_m": float(z_m[z_idx[-1]]),
                "z_index_start": int(z_idx[0]),
                "z_index_stop": int(z_idx[-1]),
                "n_samples": int(z_idx.size),
            }
        )
        arrays["well_id"].extend([well_id] * int(z_idx.size))
        arrays["trace_index"].extend([ix] * int(z_idx.size))
        arrays["distance_km"].extend([float(distance_km[ix])] * int(z_idx.size))
        arrays["z_index"].extend(z_idx.tolist())
        arrays["z_m"].extend(z_m[z_idx].astype(float).tolist())
        arrays["lithofacies"].extend(litho[ix, z_idx].astype(np.int16).tolist())
        arrays["porosity"].extend(poro[ix, z_idx].astype(float).tolist())
        arrays["permeability_md"].extend(perm[ix, z_idx].astype(float).tolist())
        arrays["rgt"].extend(rgt[ix, z_idx].astype(float).tolist())

    out = {
        "well_id": np.asarray(arrays["well_id"], dtype=np.int32),
        "trace_index": np.asarray(arrays["trace_index"], dtype=np.int32),
        "distance_km": np.asarray(arrays["distance_km"], dtype=np.float32),
        "z_index": np.asarray(arrays["z_index"], dtype=np.int32),
        "z_m": np.asarray(arrays["z_m"], dtype=np.float32),
        "lithofacies": np.asarray(arrays["lithofacies"], dtype=np.int16),
        "porosity": np.asarray(arrays["porosity"], dtype=np.float32),
        "permeability_md": np.asarray(arrays["permeability_md"], dtype=np.float32),
        "rgt": np.asarray(arrays["rgt"], dtype=np.float32),
    }
    return records, out


def write_wells_csv(path: Path, wells: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "well_id",
        "trace_index",
        "distance_km",
        "z_index",
        "z_m",
        "lithofacies",
        "porosity",
        "permeability_md",
        "rgt",
    ]
    optional_fields = ["depositional_facies"]
    fields.extend([key for key in optional_fields if key in wells])
    n = int(wells["well_id"].size)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for i in range(n):
            writer.writerow({key: wells[key][i].item() for key in fields})


def save_preview(
    out_path: Path,
    seismic_elevation: np.ndarray,
    litho: np.ndarray,
    dep: np.ndarray,
    poro: np.ndarray,
    perm: np.ndarray,
    rgt: np.ndarray,
    label_mask: np.ndarray,
    distance_km: np.ndarray,
    z_m: np.ndarray,
    title: str,
    dpi: int,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(6, 1, figsize=(15, 14), dpi=dpi, constrained_layout=True)
    vlim = (
        float(np.nanpercentile(np.abs(seismic_elevation[np.isfinite(seismic_elevation)]), 98))
        if np.any(np.isfinite(seismic_elevation))
        else 1.0
    )
    if not np.isfinite(vlim) or vlim <= 0:
        vlim = 1.0
    z_extent = [float(distance_km.min()), float(distance_km.max()), float(z_m.min()), float(z_m.max())]

    panels = [
        ("Java seismic elevation", seismic_elevation, "gray", -vlim, vlim, z_extent, "Elevation (m)"),
        ("Lithofacies", np.where(label_mask, litho, np.nan), "tab20", None, None, z_extent, "Elevation (m)"),
        ("Depositional facies", np.where(label_mask, dep, np.nan), "tab10", -0.5, 7.5, z_extent, "Elevation (m)"),
        ("Porosity", np.where(label_mask, poro, np.nan), "turbo", 0.04, 0.32, z_extent, "Elevation (m)"),
        ("Permeability log10(md)", np.where(label_mask, np.log10(np.maximum(perm, 1e-3)), np.nan), "magma", -3.0, 3.0, z_extent, "Elevation (m)"),
        ("RGT", np.where(label_mask, rgt, np.nan), "turbo", 0.0, 1.0, z_extent, "Elevation (m)"),
    ]
    for ax, (name, arr, cmap_name, vmin, vmax, extent, ylabel) in zip(axes, panels):
        cmap = plt.get_cmap(cmap_name).copy()
        cmap.set_bad("white")
        arr_plot = np.ma.masked_invalid(arr)
        im = ax.imshow(
            arr_plot.T,
            origin="upper",
            extent=extent,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            aspect="auto",
            interpolation="nearest",
        )
        ax.set_title(name)
        ax.set_ylabel(ylabel)
        fig.colorbar(im, ax=ax, shrink=0.85, pad=0.01)
    axes[-1].set_xlabel("Distance (km)")
    fig.suptitle(title)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def save_well_property_preview(
    out_path: Path,
    wells: dict[str, np.ndarray],
    title: str,
    dpi: int,
) -> None:
    if "well_id" not in wells or wells["well_id"].size == 0:
        return
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    distance = wells["distance_km"].astype(np.float32)
    z_m = wells["z_m"].astype(np.float32)
    well_id = wells["well_id"].astype(np.int32)
    if distance.size == 0 or z_m.size == 0:
        return

    panels: list[tuple[str, np.ndarray | None, str, float | None, float | None]] = [
        ("Well locations", None, "gray", None, None),
        ("Lithofacies in wells", wells.get("lithofacies"), "tab20", -0.5, 14.5),
        ("Depositional facies in wells", wells.get("depositional_facies"), "tab10", -0.5, 7.5),
        ("Porosity in wells", wells.get("porosity"), "turbo", 0.04, 0.32),
        (
            "Permeability log10(md) in wells",
            np.log10(np.maximum(wells["permeability_md"].astype(np.float32), 1e-3))
            if "permeability_md" in wells
            else None,
            "magma",
            -3.0,
            3.0,
        ),
        ("RGT in wells", wells.get("rgt"), "turbo", 0.0, 1.0),
    ]
    panels = [p for p in panels if p[1] is not None or p[0] == "Well locations"]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(len(panels), 1, figsize=(12, 2.1 * len(panels)), dpi=dpi, constrained_layout=True)
    axes = np.atleast_1d(axes)
    unique_wells = np.unique(well_id)
    for ax, (name, values, cmap_name, vmin, vmax) in zip(axes, panels):
        for wid in unique_wells:
            m = well_id == wid
            ax.plot(distance[m], z_m[m], color=WELL_MARKER_COLOR, lw=1.0, alpha=0.75, zorder=2)
        if values is None:
            ax.scatter(distance, z_m, s=10, c=WELL_MARKER_COLOR, edgecolors="black", linewidths=0.2, zorder=3)
        else:
            im = ax.scatter(
                distance,
                z_m,
                s=13,
                c=np.asarray(values),
                cmap=cmap_name,
                vmin=vmin,
                vmax=vmax,
                edgecolors="black",
                linewidths=0.15,
                zorder=3,
            )
            fig.colorbar(im, ax=ax, shrink=0.85, pad=0.01)
        ax.set_title(name)
        ax.set_ylabel("Elevation (m)")
        ax.grid(True, alpha=0.25, lw=0.4)
        if np.isfinite(z_m).any():
            ax.set_ylim(float(np.nanmin(z_m)), float(np.nanmax(z_m)))
    axes[-1].set_xlabel("Distance (km)")
    fig.suptitle(title)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def build_property_volumes(args: argparse.Namespace, sample_id: int, sample_dir: Path, model_work: Path) -> Path:
    volume_root = model_work / "rgt_litho_poro_seismic"
    summary_path = volume_root / "summary.json"
    if args.reuse_existing and summary_path.is_file():
        return volume_root
    if args.skip_volume_build:
        if not summary_path.is_file():
            raise FileNotFoundError(f"Missing existing volume summary: {summary_path}")
        return volume_root

    kvl = sample_dir / "output" / "dispersion_out.kvl"
    if not kvl.is_file():
        raise FileNotFoundError(kvl)
    cmd = [
        sys.executable,
        str(ROOT / "build_rgt_litho_poro_seismic.py"),
        "--input",
        str(kvl),
        "--output-dir",
        str(volume_root),
        "--dz",
        str(args.dz),
        "--dt",
        str(args.dt),
        "--nt",
        str(args.python_nt),
        "--fpeak",
        str(args.fpeak),
        "--seismic-mode",
        args.volume_seismic_mode,
        "--skip-clear-layer-figures",
    ]
    run_cmd(cmd, cwd=ROOT, log_path=model_work / "logs" / "01_build_property_volumes.log")
    return volume_root


def prepare_java_inputs(args: argparse.Namespace, sample_id: int, volume_root: Path, model_work: Path) -> Path:
    java_input_dir = model_work / "java_fsm_inputs_raw_zp_vp"
    shape_path = java_input_dir / "shape.json"
    if args.reuse_existing and shape_path.is_file():
        return java_input_dir
    if args.skip_java_input:
        if not shape_path.is_file():
            raise FileNotFoundError(f"Missing existing Java shape metadata: {shape_path}")
        return java_input_dir

    cmd = [
        sys.executable,
        str(ROOT / "prepare_java_fsm_inputs.py"),
        "--volume-dir",
        str(volume_root / "volumes"),
        "--output-dir",
        str(java_input_dir),
        "--prefix",
        f"model_{sample_id:04d}",
        "--mode",
        "zp",
        "--zp-volume-name",
        "impedance_volume.npy",
        "--vp-volume-name",
        "vp_volume_km_s.npy",
        "--dz",
        str(args.dz),
        "--dt",
        str(args.dt),
        "--fpeak",
        str(args.fpeak),
    ]
    if args.java_nt is not None:
        cmd.extend(["--nt", str(args.java_nt)])
    run_cmd(cmd, cwd=ROOT, log_path=model_work / "logs" / "02_prepare_java_inputs_raw_zp_vp.log")
    return java_input_dir


def run_java_fsm(args: argparse.Namespace, sample_id: int, java_input_dir: Path, model_work: Path) -> Path:
    meta = load_shape(java_input_dir)
    ny = int(meta["n3"])
    nx = int(meta["n2"])
    nt = int(meta["nt"])
    nz = int(meta["n1"])
    dz = float(meta["dz"])
    dt = float(meta["dt"])
    prefix = f"model_{sample_id:04d}"
    tag = dz_tag(dz)
    java_output_dir = java_input_dir / "java_output"
    seis_path = java_output_dir / f"{prefix}_java_fsm_seis_{tag}.dat"
    if args.reuse_existing and expected_dat(seis_path, (ny, nx, nt)):
        return java_output_dir
    if args.skip_java:
        raise RuntimeError(f"Java step skipped and seismic output is missing: {seis_path}")

    java_bin = args.java_bin or shutil.which("java")
    if java_bin is None:
        raise FileNotFoundError(
            "java was not found on PATH. Install/load Java on the server before running the FSM step."
        )
    fsm_dir = resolve_rooted(args.fsm_dir)
    classpath = os.pathsep.join(["build/classes", "libs/*"])
    cmd = [
        java_bin,
        f"-Xmx{args.java_heap}",
        "-cp",
        classpath,
        "fsm.GenericFsmRunner",
        str(java_input_dir.resolve()),
        str(java_output_dir.resolve()),
        prefix,
        str(nz),
        str(nx),
        str(ny),
        str(nt),
        str(dz),
        str(dt),
        str(args.fpeak),
        "zp",
    ]
    run_cmd(cmd, cwd=fsm_dir, log_path=model_work / "logs" / "03_run_java_fsm_raw_zp_vp.log")
    return java_output_dir


def export_sections(
    args: argparse.Namespace,
    sample_id: int,
    volume_root: Path,
    java_input_dir: Path,
    java_output_dir: Path,
    training_root: Path,
    global_index: int,
    preview_state: dict[str, int],
    rng: np.random.Generator,
) -> tuple[int, list[dict[str, Any]]]:
    volumes = volume_root / "volumes"
    meta = load_shape(java_input_dir)
    nz = int(meta["n1"])
    nx = int(meta["n2"])
    ny = int(meta["n3"])
    nt = int(meta["nt"])
    dz = float(meta["dz"])
    dt = float(meta["dt"])
    prefix = f"model_{sample_id:04d}"
    tag = dz_tag(dz)

    rgt = np.load(volumes / "rgt_volume.npy").astype(np.float32, copy=False)
    litho = np.load(volumes / "lithofacies_volume.npy").astype(np.float32, copy=False)
    dep_path = volumes / "depositional_facies_volume.npy"
    if dep_path.is_file():
        dep_volume = np.load(dep_path).astype(np.float32, copy=False)
    else:
        dep_volume = np.full_like(litho, np.nan, dtype=np.float32)
    poro = np.load(volumes / "porosity_volume.npy").astype(np.float32, copy=False)
    perm = np.load(volumes / "permeability_volume_md.npy").astype(np.float32, copy=False)
    x_coords = np.load(volumes / "x_coords_km.npy").astype(np.float32, copy=False)
    y_coords = np.load(volumes / "y_coords_km.npy").astype(np.float32, copy=False)
    z_coords = np.load(volumes / "z_coords_m.npy").astype(np.float32, copy=False)

    shape_t = (ny, nx, nt)
    seismic_time = read_dat(java_output_dir / f"{prefix}_java_fsm_seis_{tag}.dat", shape_t)
    rgt_time = read_dat(java_output_dir / f"{prefix}_java_fsm_rgt3d_{tag}.dat", shape_t)
    zp_time = read_dat(java_output_dir / f"{prefix}_java_fsm_zp3d_{tag}.dat", shape_t)
    mask_time = read_dat(java_output_dir / f"{prefix}_java_fsm_mask3d_{tag}.dat", shape_t)
    vp_m_s = read_dat(java_input_dir / "Vp3d_m_s.dat", (ny, nx, nz))
    seismic_depth = convert_time_to_elevation_top_down(
        seismic_time,
        vp_m_s,
        z_coords_m=z_coords,
        dt=dt,
    )

    if rgt.shape != (ny, nx, nz):
        raise ValueError(f"Volume shape {rgt.shape} does not match Java shape {(ny, nx, nz)}")

    section_axis = choose_axis(args.axis, nx=nx, ny=ny)
    fixed_coords = y_coords if section_axis == "x" else x_coords
    lines = line_indices_for_spacing(fixed_coords, args.slice_spacing_m)
    dist_coords = section_coord(section_axis, x_coords, y_coords)
    time_ms = np.arange(nt, dtype=np.float32) * float(dt) * 1000.0

    records: list[dict[str, Any]] = []
    for line_index in lines:
        if args.max_sections is not None and len(records) >= args.max_sections:
            break
        out_dir = training_root / str(global_index)
        section_npz = out_dir / "section.npz"
        if args.reuse_existing and section_npz.is_file() and (out_dir / "metadata.json").is_file():
            records.append({"training_id": global_index, "status": "reused", "path": str(out_dir)})
            global_index += 1
            continue

        seis_t_s = extract_section(seismic_time, section_axis, line_index).astype(np.float32, copy=False)
        seis_d_s = extract_section(seismic_depth, section_axis, line_index).astype(np.float32, copy=False)
        rgt_s = top_down_section(extract_section(rgt, section_axis, line_index)).astype(np.float32, copy=False)
        litho_s = top_down_section(extract_section(litho, section_axis, line_index)).astype(np.float32, copy=False)
        dep_s = top_down_section(extract_section(dep_volume, section_axis, line_index)).astype(np.float32, copy=False)
        poro_s = top_down_section(extract_section(poro, section_axis, line_index)).astype(np.float32, copy=False)
        perm_s = top_down_section(extract_section(perm, section_axis, line_index)).astype(np.float32, copy=False)
        z_top_down = z_coords[::-1].astype(np.float32, copy=False)
        rgt_t_s = extract_section(rgt_time, section_axis, line_index).astype(np.float32, copy=False)
        zp_t_s = extract_section(zp_time, section_axis, line_index).astype(np.float32, copy=False)
        mask_t_s = (extract_section(mask_time, section_axis, line_index) > 0.5).astype(np.uint8)
        dist_crop, cropped_arrays, crop_range = crop_distance_window(
            dist_coords,
            [
                seis_t_s,
                seis_d_s,
                rgt_s,
                litho_s,
                dep_s,
                poro_s,
                perm_s,
                rgt_t_s,
                zp_t_s,
                mask_t_s,
            ],
            args.distance_min_km,
            args.distance_max_km,
        )
        (
            seis_t_s,
            seis_d_s,
            rgt_s,
            litho_s,
            dep_s,
            poro_s,
            perm_s,
            rgt_t_s,
            zp_t_s,
            mask_t_s,
        ) = cropped_arrays

        label_mask = finite_mask(rgt_s, litho_s, poro_s, perm_s)
        litho_i = np.where(label_mask, np.rint(litho_s), -1).astype(np.int16)
        if np.any(np.isfinite(dep_s)):
            dep_i = np.where(label_mask & np.isfinite(dep_s), np.rint(dep_s), -1).astype(np.int16)
            missing_dep = label_mask & (dep_i < 0)
            if np.any(missing_dep):
                dep_i[missing_dep] = map_lithofacies_to_depositional(litho_i, label_mask)[missing_dep]
        else:
            dep_i = map_lithofacies_to_depositional(litho_i, label_mask)
        poro_o = np.where(label_mask, poro_s, np.nan).astype(np.float32)
        perm_o = np.where(label_mask, perm_s, np.nan).astype(np.float32)
        rgt_o = np.where(label_mask, rgt_s, np.nan).astype(np.float32)
        seis_d_unmasked = seis_d_s.astype(np.float32, copy=False)
        seis_d_masked = np.where(label_mask, seis_d_unmasked, np.nan).astype(np.float32)
        seis_d_filled0 = np.where(label_mask, seis_d_unmasked, 0.0).astype(np.float32)
        seismic_scale_labels: dict[str, np.ndarray | float] = {}
        if args.export_seismic_scale_labels:
            seismic_scale_labels = build_seismic_scale_labels(
                porosity=poro_o,
                permeability_md=perm_o,
                rgt=rgt_o,
                mask=label_mask,
                distance_km=dist_crop,
                z_m=z_top_down,
                smooth_distance_m=args.label_smooth_distance_m,
                smooth_z_m=args.label_smooth_z_m,
            )

        well_records, wells_npz = simulate_wells(
            rng=rng,
            litho=litho_i,
            poro=poro_o,
            perm=perm_o,
            rgt=rgt_o,
            mask=label_mask,
            distance_km=dist_crop,
            z_m=z_top_down,
            wells_min=args.wells_min,
            wells_max=args.wells_max,
            min_samples=args.well_min_samples,
            max_samples=args.well_max_samples,
            log_step=args.well_log_step,
            min_spacing_m=args.well_min_spacing_m,
            placement=args.well_placement,
        )
        tr = wells_npz.get("trace_index", np.array([], dtype=np.int32)).astype(np.int64)
        zi = wells_npz.get("z_index", np.array([], dtype=np.int32)).astype(np.int64)
        dep_well = np.full(tr.shape, -1, dtype=np.int16)
        ok = (tr >= 0) & (tr < dep_i.shape[0]) & (zi >= 0) & (zi < dep_i.shape[1])
        dep_well[ok] = dep_i[tr[ok], zi[ok]].astype(np.int16)
        wells_npz["depositional_facies"] = dep_well
        wells_npz["depositional_facies_names"] = np.array(DEPOSITIONAL_FACIES_NAMES)

        out_dir.mkdir(parents=True, exist_ok=True)
        section_arrays: dict[str, Any] = {
            "seismic": seis_d_masked,
            "seismic_elevation": seis_d_masked,
            "seismic_masked": seis_d_masked,
            "seismic_filled0": seis_d_filled0,
            "seismic_unmasked": seis_d_unmasked,
            "seismic_time": seis_t_s,
            "seismic_time_flipped": seis_t_s[:, ::-1],
            "seismic_depth": seis_d_masked,
            "seismic_depth_unmasked": seis_d_unmasked,
            "lithofacies": litho_i,
            "depositional_facies": dep_i,
            "depositional_facies_names": np.array(DEPOSITIONAL_FACIES_NAMES),
            "porosity": poro_o,
            "permeability_md": perm_o,
            "rgt": rgt_o,
            "label_mask": label_mask.astype(np.uint8),
            "java_time_rgt": rgt_t_s,
            "java_time_zp": zp_t_s,
            "java_time_mask": mask_t_s,
            "distance_km": dist_crop.astype(np.float32),
            "distance_crop_index_start": np.array(crop_range[0], dtype=np.int32),
            "distance_crop_index_stop": np.array(crop_range[1], dtype=np.int32),
            "distance_crop_min_km": np.array(float(dist_crop[0]), dtype=np.float32),
            "distance_crop_max_km": np.array(float(dist_crop[-1]), dtype=np.float32),
            "z_m": z_top_down,
            "elevation_m": z_top_down,
            "z_axis_order": np.array("elevation_descending_top_to_bottom"),
            "time_ms": time_ms,
            "source_model_id": np.array(sample_id, dtype=np.int32),
            "line_index": np.array(line_index, dtype=np.int32),
            "fixed_coord_km": np.array(fixed_coord(section_axis, x_coords, y_coords, line_index), dtype=np.float32),
            "section_axis": np.array(section_axis),
            "seismic_source": np.array("java_fsm_raw_zp_raw_vp_elevation_aligned_masked_by_label"),
            "seismic_time_source": np.array("java_fsm_raw_zp_raw_vp_time_domain"),
            "seismic_mask_policy": np.array("outside_label_mask_set_to_nan__filled0_copy_saved"),
            "label_domain": np.array("elevation_m_top_to_bottom"),
            "label_target_policy": np.array("raw_labels_primary__seismic_scale_auxiliary"),
            "layout_seismic": np.array("(distance, elevation_top_to_bottom)"),
            "layout_seismic_elevation": np.array("(distance, elevation_top_to_bottom)"),
            "layout_seismic_time": np.array("(distance, time)"),
            "layout_seismic_time_flipped": np.array("(distance, time_display_bottom_to_top)"),
            "layout_labels": np.array("(distance, elevation_top_to_bottom)"),
        }
        section_arrays.update(seismic_scale_labels)
        np.savez_compressed(section_npz, **section_arrays)
        np.savez_compressed(out_dir / "wells.npz", **wells_npz)
        write_wells_csv(out_dir / "wells.csv", wells_npz)

        rec = {
            "training_id": int(global_index),
            "source_model_id": int(sample_id),
            "axis": section_axis,
            "line_index": int(line_index),
            "fixed_coord_km": float(fixed_coord(section_axis, x_coords, y_coords, line_index)),
            "section_dir": str(out_dir),
            "shape_seismic_time": [int(seis_t_s.shape[0]), int(seis_t_s.shape[1])],
            "shape_labels": [int(litho_i.shape[0]), int(litho_i.shape[1])],
            "depositional_facies": {
                "classes": DEPOSITIONAL_FACIES_NAMES,
                "outside_mask_value": -1,
            },
            "distance_min_km": float(dist_crop[0]),
            "distance_max_km": float(dist_crop[-1]),
            "distance_crop_index_start": int(crop_range[0]),
            "distance_crop_index_stop": int(crop_range[1]),
            "z_min_m": float(np.nanmin(z_top_down)),
            "z_max_m": float(np.nanmax(z_top_down)),
            "z_first_m": float(z_top_down[0]),
            "z_last_m": float(z_top_down[-1]),
            "label_valid_fraction": float(label_mask.mean()),
            "seismic_mask_policy": "outside_label_mask_set_to_nan__filled0_copy_saved",
            "n_wells": int(len(well_records)),
            "n_well_samples": int(wells_npz["well_id"].size),
            "well_min_spacing_m": float(args.well_min_spacing_m),
            "well_placement": str(args.well_placement),
            "export_seismic_scale_labels": bool(args.export_seismic_scale_labels),
            "status": "ok",
        }
        metadata = {
            **rec,
            "source_kvl": str((resolve_rooted(args.dataset_root) / str(sample_id) / "output" / "dispersion_out.kvl").resolve()),
            "volume_root": str(volume_root.resolve()),
            "java_input_dir": str(java_input_dir.resolve()),
            "java_output_dir": str(java_output_dir.resolve()),
            "wells": well_records,
            "well_sampling": {
                "placement": str(args.well_placement),
                "min_spacing_m": float(args.well_min_spacing_m),
                "wells_min": int(args.wells_min),
                "wells_max": int(args.wells_max),
                "well_min_samples": int(args.well_min_samples),
                "well_max_samples": None if args.well_max_samples is None else int(args.well_max_samples),
                "well_log_step": int(args.well_log_step),
            },
            "label_policy": {
                "raw_labels": [
                    "lithofacies",
                    "depositional_facies",
                    "porosity",
                    "permeability_md",
                    "rgt",
                ],
                "auxiliary_seismic_scale_labels": [
                    "porosity_seismic_scale",
                    "permeability_seismic_scale_md",
                    "log10_permeability_seismic_scale",
                    "rgt_seismic_scale",
                ]
                if args.export_seismic_scale_labels
                else [],
                "lithofacies_smoothing": "none; categorical facies remains raw",
                "permeability_smoothing": "log10 domain" if args.export_seismic_scale_labels else "none",
                "label_smooth_distance_m": float(args.label_smooth_distance_m)
                if args.export_seismic_scale_labels
                else 0.0,
                "label_smooth_z_m": float(args.label_smooth_z_m)
                if args.export_seismic_scale_labels
                else 0.0,
                "label_smooth_sigma_distance_samples": float(
                    seismic_scale_labels.get("label_smooth_sigma_distance_samples", 0.0)
                ),
                "label_smooth_sigma_z_samples": float(
                    seismic_scale_labels.get("label_smooth_sigma_z_samples", 0.0)
                ),
                "well_logs_use": "raw labels",
            },
            "vertical_axis": {
                "array_order": "elevation_descending_top_to_bottom",
                "z_m_name": "elevation_m",
                "matches_qc_style": "Elevation (m), high elevation plotted at top, low elevation at bottom",
            },
            "distance_crop": {
                "requested_min_km": float(args.distance_min_km),
                "requested_max_km": float(args.distance_max_km),
                "actual_min_km": float(dist_crop[0]),
                "actual_max_km": float(dist_crop[-1]),
                "index_start": int(crop_range[0]),
                "index_stop": int(crop_range[1]),
            },
            "seismic_mask_policy": {
                "seismic": "masked by label_mask, outside valid preserved body set to NaN",
                "seismic_elevation": "same as seismic",
                "seismic_filled0": "masked by label_mask, outside valid preserved body set to 0 for tensor training",
                "seismic_unmasked": "unmasked Java FSM seismic converted to elevation grid",
                "reason": "outside the preserved body is geologically nonexistent for this training target",
            },
            "units": {
                "distance_km": "km",
                "z_m": "m elevation",
                "elevation_m": "m",
                "time_ms": "ms",
                "permeability_md": "mD",
            },
        }
        with (out_dir / "metadata.json").open("w", encoding="utf-8", newline="\n") as f:
            json.dump(metadata, f, indent=2)

        if preview_state["saved"] < args.preview_count:
            save_preview(
                out_dir / "preview.png",
                seis_d_masked,
                litho_i,
                dep_i,
                poro_o,
                perm_o,
                rgt_o,
                label_mask,
                dist_crop,
                z_top_down,
                title=f"sample {global_index}, model {sample_id}, line {line_index}",
                dpi=args.preview_dpi,
            )
            save_well_property_preview(
                out_dir / "well_logs.png",
                wells_npz,
                title=f"well logs, sample {global_index}, model {sample_id}, line {line_index}",
                dpi=args.preview_dpi,
            )
            preview_state["saved"] += 1
            rec["preview"] = str(out_dir / "preview.png")
            rec["well_logs_preview"] = str(out_dir / "well_logs.png")
        records.append(rec)
        global_index += 1
    return global_index, records


def main() -> int:
    args = parse_args()
    dataset_root = resolve_rooted(args.dataset_root)
    work_root = resolve_rooted(args.work_root)
    training_root = resolve_rooted(args.training_root)
    work_root.mkdir(parents=True, exist_ok=True)
    training_root.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    manifest_path = training_root / "manifest.jsonl"
    summary: dict[str, Any] = {
        "dataset_root": str(dataset_root),
        "work_root": str(work_root),
        "training_root": str(training_root),
        "start_id": int(args.start_id),
        "end_id": int(args.end_id),
        "seismic": "Java FSM from raw impedance_volume.npy + raw vp_volume_km_s.npy",
        "seismic_mask_policy": "main seismic arrays are masked by label_mask; outside is NaN, filled0 and unmasked copies are preserved",
        "distance_crop_km": [float(args.distance_min_km), float(args.distance_max_km)],
        "vertical_axis": {
            "seismic_labels_and_wells": "elevation_descending_top_to_bottom",
            "reason": "matches preserved-layer QC plots with Elevation (m)",
            "previous_bad_output_to_ignore": "output/training_dataset_raw_java_sections",
        },
        "label_policy": {
            "primary_targets": "raw lithofacies/porosity/permeability/RGT on the preserved-property grid",
            "well_logs": "sampled from raw labels",
            "auxiliary_seismic_scale_labels": bool(args.export_seismic_scale_labels),
            "lithofacies_smoothing": "none",
            "porosity_rgt_smoothing": "masked Gaussian auxiliary only"
            if args.export_seismic_scale_labels
            else "none",
            "permeability_smoothing": "masked Gaussian in log10(k) auxiliary only"
            if args.export_seismic_scale_labels
            else "none",
            "label_smooth_distance_m": float(args.label_smooth_distance_m)
            if args.export_seismic_scale_labels
            else 0.0,
            "label_smooth_z_m": float(args.label_smooth_z_m)
            if args.export_seismic_scale_labels
            else 0.0,
        },
        "well_sampling": {
            "placement": str(args.well_placement),
            "min_spacing_m": float(args.well_min_spacing_m),
            "wells_min": int(args.wells_min),
            "wells_max": int(args.wells_max),
            "well_min_samples": int(args.well_min_samples),
            "well_max_samples": None if args.well_max_samples is None else int(args.well_max_samples),
            "well_log_step": int(args.well_log_step),
        },
        "slice_spacing_m": float(args.slice_spacing_m),
        "records": [],
    }

    global_index = int(args.start_sample_index)
    preview_state = {"saved": 0}
    total_start = time.time()
    with manifest_path.open("a", encoding="utf-8", newline="\n") as manifest:
        for sample_id in range(args.start_id, args.end_id + 1):
            sample_dir = dataset_root / str(sample_id)
            model_work = work_root / f"{sample_id:04d}"
            model_work.mkdir(parents=True, exist_ok=True)
            model_start = time.time()
            print(f"[model {sample_id}] start", flush=True)
            try:
                volume_root = build_property_volumes(args, sample_id, sample_dir, model_work)
                java_input_dir = prepare_java_inputs(args, sample_id, volume_root, model_work)
                java_output_dir = run_java_fsm(args, sample_id, java_input_dir, model_work)
                global_index, records = export_sections(
                    args,
                    sample_id,
                    volume_root,
                    java_input_dir,
                    java_output_dir,
                    training_root,
                    global_index,
                    preview_state,
                    rng,
                )
                model_record = {
                    "source_model_id": int(sample_id),
                    "status": "ok",
                    "n_sections": int(len(records)),
                    "seconds": float(time.time() - model_start),
                    "volume_root": str(volume_root),
                    "java_input_dir": str(java_input_dir),
                    "java_output_dir": str(java_output_dir),
                    "records": records,
                }
            except Exception as exc:
                model_record = {
                    "source_model_id": int(sample_id),
                    "status": "failed",
                    "seconds": float(time.time() - model_start),
                    "error": repr(exc),
                }
                print(f"[model {sample_id}] failed: {exc}", flush=True)
                manifest.write(json.dumps(model_record, ensure_ascii=False) + "\n")
                manifest.flush()
                summary["records"].append(model_record)
                if not args.continue_on_error:
                    raise
                continue

            manifest.write(json.dumps(model_record, ensure_ascii=False) + "\n")
            manifest.flush()
            summary["records"].append(model_record)
            print(
                f"[model {sample_id}] {model_record['status']} "
                f"sections={model_record.get('n_sections', 0)} "
                f"seconds={model_record['seconds']:.1f}",
                flush=True,
            )

    summary["seconds"] = float(time.time() - total_start)
    summary["next_sample_index"] = int(global_index)
    with (training_root / "summary.json").open("w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[done] next_sample_index={global_index} output={training_root}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
