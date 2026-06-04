#!/usr/bin/env python
"""Convert Java FSM time-domain seismic back to the regular depth grid.

The Java output seismic is sampled in two-way time.  For depth-domain QC plots
we compute the same per-trace depth-to-time mapping from the Java input Vp
volume, then interpolate the Java time trace back onto every depth sample.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


DEFAULT_ROOT = Path(
    "output/stacked_left1000_highstand_v29_v27_scaled1p6/"
    "v29_litho_poro_seismic_dz2_time"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert Java FSM time seismic to the regular depth grid.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--java-input-dir", type=Path, default=None)
    parser.add_argument("--java-output-dir", type=Path, default=None)
    parser.add_argument("--prefix", default="v29")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--apply-label-mask",
        action="store_true",
        help="Set samples outside Mask3d to NaN. Off by default because Mask3d is a label mask, not a seismic-valid mask.",
    )
    return parser.parse_args()


def dz_tag(dz: float) -> str:
    raw = f"{float(dz):.6f}".rstrip("0").rstrip(".")
    return "dz" + raw.replace(".", "p").replace("-", "m")


def read_shape(java_input_dir: Path) -> dict[str, object]:
    path = java_input_dir / "shape.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing shape metadata: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_dat(path: Path, shape: tuple[int, int, int]) -> np.ndarray:
    a = np.fromfile(path, dtype="<f4")
    expected = int(np.prod(shape))
    if a.size != expected:
        raise ValueError(f"{path} has {a.size} samples, expected {expected}")
    return a.reshape(shape)


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    java_input_dir = (args.java_input_dir or (root / "java_fsm_inputs_zp")).resolve()
    java_output_dir = (args.java_output_dir or (java_input_dir / "java_output")).resolve()
    meta = read_shape(java_input_dir)

    nz = int(meta["n1"])
    nx = int(meta["n2"])
    ny = int(meta["n3"])
    nt = int(meta["nt"])
    dz = float(meta["dz"])
    dt = float(meta["dt"])
    tag = dz_tag(dz)

    vp = read_dat(java_input_dir / "Vp3d_m_s.dat", (ny, nx, nz)).astype(np.float32, copy=False)
    mask = None
    if args.apply_label_mask:
        mask_path = java_input_dir / "Mask3d.dat"
        mask = read_dat(mask_path, (ny, nx, nz)) > 0.5 if mask_path.is_file() else np.ones((ny, nx, nz), dtype=bool)
    seis_t = read_dat(
        java_output_dir / f"{args.prefix}_java_fsm_seis_{tag}.dat",
        (ny, nx, nt),
    ).astype(np.float32, copy=False)

    vp = np.where(np.isfinite(vp) & (vp > 0.0), vp, 3000.0).astype(np.float32, copy=False)
    t_samples = np.arange(nt, dtype=np.float64) * dt
    java_depth = np.full((ny, nx, nz), np.nan, dtype=np.float32)

    for j in range(ny):
        for i in range(nx):
            tz = np.zeros(nz, dtype=np.float64)
            if nz > 1:
                tz[1:] = np.cumsum((2.0 * dz) / vp[j, i, 1:].astype(np.float64))
            trace = seis_t[j, i].astype(np.float64)
            sampled = np.interp(tz, t_samples, trace, left=np.nan, right=np.nan).astype(np.float32)
            if mask is not None:
                sampled[~mask[j, i]] = np.nan
            java_depth[j, i] = sampled

    out_path = args.output
    if out_path is None:
        out_path = root / "volumes" / "java_fsm_seismic_depth_volume.npy"
    out_path = out_path.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, java_depth)

    finite = np.isfinite(java_depth)
    stats = {
        "output": str(out_path),
        "java_input_dir": str(java_input_dir),
        "java_output_dir": str(java_output_dir),
        "shape_yxz": [ny, nx, nz],
        "nt": nt,
        "dz_m": dz,
        "dt_s": dt,
        "apply_label_mask": bool(args.apply_label_mask),
        "finite_fraction": float(finite.mean()),
        "min": float(np.nanmin(java_depth)),
        "max": float(np.nanmax(java_depth)),
        "mean": float(np.nanmean(java_depth)),
    }
    stats_path = out_path.with_suffix(".json")
    with stats_path.open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
