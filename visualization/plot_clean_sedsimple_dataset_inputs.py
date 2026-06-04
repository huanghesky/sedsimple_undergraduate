#!/usr/bin/env python
"""Plot clean SedSimple dataset input summaries from existing sample folders.

This reads existing sample inputs only:
  <dataset-root>/<id>/inputs/initial_top.kvl
  <dataset-root>/<id>/inputs/sealevel.kvl
  <dataset-root>/<id>/inputs/dispersion.kvl
  <dataset-root>/<id>/inputs/tect_map.kvl

It does not regenerate configs and does not rerun SedSimple.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET_ROOT = ROOT / "output" / "sedsimple_kvl_dataset"
DEFAULT_OUT_DIR = DEFAULT_DATASET_ROOT / "summary"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot clean summary figures from an existing SedSimple dataset.")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--start-id", type=int, default=40)
    parser.add_argument("--end-id", type=int, default=59, help="Inclusive sample id.")
    parser.add_argument("--ncols", type=int, default=5)
    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument("--suffix", default="_clean", help="Suffix before .png; use empty string to overwrite.")
    return parser.parse_args()


def strip_comment(line: str) -> str:
    return line.split("!", 1)[0].strip()


def read_kvl_array(path: Path) -> np.ndarray:
    rows: list[list[float]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            clean = strip_comment(line)
            if not clean:
                continue
            if "=" in clean:
                clean = clean.split("=", 1)[1]
            for part in clean.replace(",", " ").split(";"):
                values = [float(x) for x in part.split() if x]
                if values:
                    rows.append(values)
    if not rows:
        raise ValueError(f"No numeric array found in {path}")
    width = max(len(row) for row in rows)
    arr = np.full((len(rows), width), np.nan, dtype=float)
    for i, row in enumerate(rows):
        arr[i, : len(row)] = row
    return arr


def load_records(dataset_root: Path, start_id: int, end_id: int) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for sid in range(start_id, end_id + 1):
        inputs = dataset_root / str(sid) / "inputs"
        try:
            records.append(
                {
                    "sample_id": sid,
                    "top": read_kvl_array(inputs / "initial_top.kvl"),
                    "sealevel": read_kvl_array(inputs / "sealevel.kvl"),
                    "dispersion": read_kvl_array(inputs / "dispersion.kvl"),
                    "tect": read_kvl_array(inputs / "tect_map.kvl"),
                }
            )
        except Exception as exc:
            print(f"[skip] {sid}: {exc}")
    if not records:
        raise RuntimeError("No sample inputs could be read.")
    return records


def clean_name(base: str, suffix: str) -> str:
    return f"{base}{suffix}.png"


def plot_all_curves(records: list[dict[str, Any]], curve_key: str, output: Path, xlabel: str, ylabel: str, dpi: int) -> None:
    fig, ax = plt.subplots(figsize=(11.5, 4.1), constrained_layout=True)
    for record in records:
        curve = np.asarray(record[curve_key], dtype=float)
        ax.plot(curve[:, 0], curve[:, 1], lw=1.35, alpha=0.88)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25)
    fig.savefig(output, dpi=dpi)
    plt.close(fig)
    print(output)


def plot_map_grid(
    records: list[dict[str, Any]],
    map_key: str,
    output: Path,
    cmap: str,
    ncols: int,
    dpi: int,
) -> None:
    arrays = [np.asarray(record[map_key], dtype=float) for record in records]
    vmin = min(float(np.nanmin(item)) for item in arrays)
    vmax = max(float(np.nanmax(item)) for item in arrays)
    rows = int(np.ceil(len(arrays) / ncols))
    fig, axes = plt.subplots(rows, ncols, figsize=(3.0 * ncols, 3.0 * rows), constrained_layout=True)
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
    fig.savefig(output, dpi=dpi)
    plt.close(fig)
    print(output)


def main() -> int:
    args = parse_args()
    dataset_root = args.dataset_root.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    records = load_records(dataset_root, args.start_id, args.end_id)

    plot_all_curves(
        records,
        "sealevel",
        out_dir / clean_name("sealevel_all", args.suffix),
        "Time",
        "Sea level (m)",
        args.dpi,
    )
    plot_all_curves(
        records,
        "dispersion",
        out_dir / clean_name("dispersion_all", args.suffix),
        "Relative sea level",
        "Dispersion multiplier",
        args.dpi,
    )
    plot_map_grid(
        records,
        "top",
        out_dir / clean_name("initial_top_grid", args.suffix),
        "terrain",
        args.ncols,
        args.dpi,
    )
    plot_map_grid(
        records,
        "tect",
        out_dir / clean_name("tect_map_grid", args.suffix),
        "viridis",
        args.ncols,
        args.dpi,
    )
    print(f"[done] plotted {len(records)} clean input summaries")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
