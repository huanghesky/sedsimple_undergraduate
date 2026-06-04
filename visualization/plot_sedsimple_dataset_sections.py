#!/usr/bin/env python
"""Plot SedSimple dataset preserved stratigraphic sections in a panel grid.

The dataset folders are expected to look like:

  output/sedsimple_kvl_dataset/<sample_id>/output/dispersion_out.kvl

For each sample this script parses the SedSimple output, reconstructs the
present-day preserved layers, and plots one long-axis cross section.
"""

from __future__ import annotations

import argparse
import importlib.util
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection


ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET_ROOT = ROOT / "output" / "sedsimple_kvl_dataset"
DEFAULT_OUT_DIR = DEFAULT_DATASET_ROOT / "summary"


def load_reconstruction_module():
    path = ROOT / "parse_and_reconstruct.py"
    spec = importlib.util.spec_from_file_location("parse_and_reconstruct", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize preserved stratigraphic profiles for a SedSimple KVL dataset."
    )
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--start-id", type=int, default=40)
    parser.add_argument("--end-id", type=int, default=59, help="Inclusive sample id.")
    parser.add_argument("--row", type=int, default=None, help="Profile row. Default: middle row.")
    parser.add_argument("--ncols", type=int, default=5)
    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument(
        "--save-individual",
        action="store_true",
        help="Also save one PNG per sample next to the grid figure.",
    )
    return parser.parse_args()


def section_geometry(header: dict, deposits: dict, row: int):
    cellside = float(header["cellside"])
    ncols = int(header["ncols"])
    x = np.arange(ncols, dtype=float) * cellside / 1000.0
    half_dx = cellside / 2000.0

    thick = deposits["preserved_thickness"][:, row, :]
    kb, ib = np.where(thick > 1e-6)
    if kb.size == 0:
        return x, np.empty((0, 4, 2), dtype=float), np.empty((0, 4), dtype=float)

    z0 = deposits["preserved_base"][kb, row, ib]
    z1 = deposits["preserved_top"][kb, row, ib]
    keep = np.isfinite(z0) & np.isfinite(z1) & (z1 > z0)
    kb, ib, z0, z1 = kb[keep], ib[keep], z0[keep], z1[keep]

    xl = x[ib] - half_dx
    xr = x[ib] + half_dx
    verts = np.stack(
        [
            np.column_stack([xl, z0]),
            np.column_stack([xr, z0]),
            np.column_stack([xr, z1]),
            np.column_stack([xl, z1]),
        ],
        axis=1,
    )

    s1 = deposits["sed1"][kb, row, ib]
    s2 = deposits["sed2"][kb, row, ib]
    s3 = deposits["sed3"][kb, row, ib]
    s4 = deposits["sed4"][kb, row, ib]
    # RGB mixture used in earlier project plots:
    # coarse=red, fine=green, silt=yellow contribution, clay=blue.
    r = s1 + 0.5 * s3
    g = s2 + 0.5 * s3
    b = s4
    total = np.maximum(r + g + b, 1e-6)
    colors = np.column_stack([r / total, g / total, b / total, np.ones_like(total)])
    return x, verts, colors


def load_sample(module, sample_dir: Path, row_override: int | None):
    kvl = sample_dir / "output" / "dispersion_out.kvl"
    if not kvl.exists():
        raise FileNotFoundError(kvl)
    header, steps = module.parse_kvl(kvl)
    deposits = module.reconstruct_deposits(header, steps)
    row = int(row_override if row_override is not None else header["nrows"] // 2)
    x, verts, colors = section_geometry(header, deposits, row)

    final_top = deposits["top_after"][-1, row, :]
    final_sl = float(deposits["sealevel"][-1])
    preserved = deposits["preserved_thickness"][:, row, :]
    total_thick = np.nansum(preserved, axis=0)
    max_thick = float(np.nanmax(total_thick)) if total_thick.size else 0.0

    if verts.size:
        zmin = float(np.nanmin(verts[:, :, 1]))
        zmax = float(np.nanmax(verts[:, :, 1]))
    else:
        zmin = float(np.nanmin(final_top))
        zmax = float(np.nanmax(final_top))

    return {
        "sample_id": int(sample_dir.name),
        "row": row,
        "x": x,
        "verts": verts,
        "colors": colors,
        "final_top": final_top,
        "final_sl": final_sl,
        "max_thick": max_thick,
        "zmin": zmin,
        "zmax": zmax,
    }


def draw_section(ax, sample: dict, ylim: tuple[float, float], show_labels: bool) -> None:
    if sample["verts"].size:
        coll = PolyCollection(sample["verts"], facecolors=sample["colors"], edgecolors="none", linewidths=0)
        ax.add_collection(coll)
    ax.plot(sample["x"], sample["final_top"], color="black", linewidth=0.7, alpha=0.75)
    ax.axhline(sample["final_sl"], color="#20c7d8", linestyle="--", linewidth=0.8, alpha=0.65)
    ax.set_xlim(float(sample["x"].min()), float(sample["x"].max()))
    ax.set_ylim(*ylim)
    ax.grid(True, alpha=0.18, linewidth=0.5)
    if show_labels:
        ax.set_xlabel("X (km)", fontsize=9)
        ax.set_ylabel("Elevation (m)", fontsize=9)
    ax.tick_params(labelsize=8)


def main() -> int:
    args = parse_args()
    dataset_root = args.dataset_root.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    module = load_reconstruction_module()
    sample_dirs = [dataset_root / str(i) for i in range(args.start_id, args.end_id + 1)]
    samples = []
    for sample_dir in sample_dirs:
        try:
            samples.append(load_sample(module, sample_dir, args.row))
        except Exception as exc:
            print(f"[skip] {sample_dir.name}: {exc}")

    if not samples:
        raise RuntimeError("No samples could be parsed.")

    zmin = min(s["zmin"] for s in samples)
    zmax = max(s["zmax"] for s in samples)
    pad = max(20.0, 0.04 * (zmax - zmin))
    ylim = (math.floor((zmin - pad) / 50.0) * 50.0, math.ceil((zmax + pad) / 50.0) * 50.0)

    ncols = int(args.ncols)
    nrows = int(math.ceil(len(samples) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.8 * ncols, 2.25 * nrows), constrained_layout=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, sample in zip(axes, samples):
        draw_section(ax, sample, ylim, show_labels=True)
    for ax in axes[len(samples) :]:
        ax.axis("off")
    out = out_dir / f"sections_{args.start_id}_{args.end_id}_row{samples[0]['row']}.png"
    fig.savefig(out, dpi=args.dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(out)

    if args.save_individual:
        ind_dir = out_dir / f"sections_{args.start_id}_{args.end_id}_individual"
        ind_dir.mkdir(parents=True, exist_ok=True)
        for sample in samples:
            fig, ax = plt.subplots(figsize=(11, 4.5), constrained_layout=True)
            local_ylim = (
                math.floor((sample["zmin"] - 25.0) / 50.0) * 50.0,
                math.ceil((sample["zmax"] + 25.0) / 50.0) * 50.0,
            )
            draw_section(ax, sample, local_ylim, show_labels=True)
            out_single = ind_dir / f"section_{sample['sample_id']:03d}_row{sample['row']}.png"
            fig.savefig(out_single, dpi=args.dpi, bbox_inches="tight", facecolor="white")
            plt.close(fig)
            print(out_single)

    print(f"[done] plotted {len(samples)} sections")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
