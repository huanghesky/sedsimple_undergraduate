#!/usr/bin/env python3
"""Draw the condition/target construction logic for one training sample.

The figure is intended for methods/flowchart documentation.  It reads one
``section.npz`` plus ``wells.npz`` sample and visualizes:

Condition c:
  seismic, valid mask, sparse well lithofacies/porosity/log10(k), well masks,
  and normalized coordinate channels.

Target x:
  complete lithofacies, depositional facies, porosity, log10(k), and RGT.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
import numpy as np


WELL_COLOR = "#ffd400"
POROSITY_CMAP = "turbo"
POROSITY_RANGE = (0.04, 0.32)
LOGPERM_CMAP = "magma"
LOGPERM_RANGE = (-3.0, 3.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--training-root",
        type=Path,
        default=Path("output/training_dataset_raw_java_sections_x6_16_masked_v2"),
    )
    parser.add_argument("--sample-id", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=None, help="Default: <training-root>/_workflow_plots.")
    parser.add_argument("--seismic-key", default="seismic")
    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument("--seismic-clip-percentile", type=float, default=98.0)
    parser.add_argument("--show-wells-on-targets", action="store_true")
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_npz(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def masked_cmap(name: str) -> matplotlib.colors.Colormap:
    cmap = plt.get_cmap(name).copy()
    cmap.set_bad("white")
    return cmap


def sample_title(sample_dir: Path) -> str:
    meta = read_json(sample_dir / "metadata.json")
    if not meta:
        return f"sample {sample_dir.name}"
    parts = [
        f"sample {sample_dir.name}",
        f"model {meta.get('source_model_id', '?')}",
        f"line {meta.get('line_index', '?')}",
    ]
    if "fixed_coord_km" in meta:
        parts.append(f"fixed coord {float(meta['fixed_coord_km']):.2f} km")
    return ", ".join(parts)


def section_extent(section: dict[str, np.ndarray], shape: tuple[int, int]) -> list[float]:
    distance = section.get("distance_km")
    if distance is None:
        distance = np.arange(shape[0], dtype=np.float32)
    z_m = section.get("z_m")
    if z_m is None:
        z_m = np.arange(shape[1], dtype=np.float32)
    return [float(distance.min()), float(distance.max()), float(z_m.min()), float(z_m.max())]


def build_sparse_well_maps(
    wells: dict[str, np.ndarray],
    shape: tuple[int, int],
) -> dict[str, np.ndarray]:
    d, z = shape
    facies = np.full((d, z), np.nan, dtype=np.float32)
    porosity = np.full((d, z), np.nan, dtype=np.float32)
    logperm = np.full((d, z), np.nan, dtype=np.float32)
    facies_mask = np.zeros((d, z), dtype=np.float32)
    porosity_mask = np.zeros((d, z), dtype=np.float32)
    logperm_mask = np.zeros((d, z), dtype=np.float32)
    any_mask = np.zeros((d, z), dtype=np.float32)

    if "trace_index" not in wells or wells["trace_index"].size == 0:
        return {
            "well_lithofacies": facies,
            "well_porosity": porosity,
            "well_logperm": logperm,
            "well_lithofacies_mask": facies_mask,
            "well_porosity_mask": porosity_mask,
            "well_logperm_mask": logperm_mask,
            "well_any_mask": any_mask,
        }

    traces = wells["trace_index"].astype(np.int64)
    zidx = wells["z_index"].astype(np.int64)
    valid = (traces >= 0) & (traces < d) & (zidx >= 0) & (zidx < z)
    traces = traces[valid]
    zidx = zidx[valid]
    if traces.size == 0:
        return {
            "well_lithofacies": facies,
            "well_porosity": porosity,
            "well_logperm": logperm,
            "well_lithofacies_mask": facies_mask,
            "well_porosity_mask": porosity_mask,
            "well_logperm_mask": logperm_mask,
            "well_any_mask": any_mask,
        }

    if "lithofacies" in wells:
        vals = wells["lithofacies"].astype(np.float32)[valid]
        facies[traces, zidx] = vals
        facies_mask[traces, zidx] = 1.0
    if "porosity" in wells:
        vals = wells["porosity"].astype(np.float32)[valid]
        ok = np.isfinite(vals)
        porosity[traces[ok], zidx[ok]] = vals[ok]
        porosity_mask[traces[ok], zidx[ok]] = 1.0
    if "permeability_md" in wells:
        vals = wells["permeability_md"].astype(np.float32)[valid]
        ok = np.isfinite(vals) & (vals > 0.0)
        logperm[traces[ok], zidx[ok]] = np.log10(np.maximum(vals[ok], 1e-3))
        logperm_mask[traces[ok], zidx[ok]] = 1.0

    any_mask = np.maximum.reduce([facies_mask, porosity_mask, logperm_mask])
    return {
        "well_lithofacies": facies,
        "well_porosity": porosity,
        "well_logperm": logperm,
        "well_lithofacies_mask": facies_mask,
        "well_porosity_mask": porosity_mask,
        "well_logperm_mask": logperm_mask,
        "well_any_mask": any_mask,
    }


def coord_channels(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    d, z = shape
    x = np.linspace(-1.0, 1.0, d, dtype=np.float32)[:, None].repeat(z, axis=1)
    zz = np.linspace(-1.0, 1.0, z, dtype=np.float32)[None, :].repeat(d, axis=0)
    return x, zz


def overlay_wells(ax: plt.Axes, wells: dict[str, np.ndarray], size: float = 7.0) -> None:
    if "distance_km" not in wells or "z_m" not in wells or wells["distance_km"].size == 0:
        return
    ax.scatter(
        wells["distance_km"].astype(np.float32),
        wells["z_m"].astype(np.float32),
        s=size,
        c=WELL_COLOR,
        edgecolors="black",
        linewidths=0.2,
        zorder=5,
    )


def image_panel(
    ax: plt.Axes,
    image: np.ndarray,
    extent: list[float],
    title: str,
    cmap: str,
    vmin: float | None,
    vmax: float | None,
    cbar: bool = True,
):
    ax.set_facecolor("white")
    arr = np.ma.masked_invalid(np.asarray(image, dtype=np.float32).T)
    im = ax.imshow(
        arr,
        origin="upper",
        extent=extent,
        aspect="auto",
        interpolation="nearest",
        cmap=masked_cmap(cmap),
        vmin=vmin,
        vmax=vmax,
    )
    ax.set_title(title, fontsize=8.5)
    ax.set_xticks([])
    ax.set_yticks([])
    if cbar:
        plt.colorbar(im, ax=ax, fraction=0.045, pad=0.01)
    return im


def draw_flow_axis(ax: plt.Axes) -> None:
    ax.axis("off")
    ax.text(0.5, 0.88, "Training pair", ha="center", va="center", fontsize=14, weight="bold")
    ax.text(
        0.5,
        0.72,
        "D = {(c_i, x_i)}",
        ha="center",
        va="center",
        fontsize=12,
        family="serif",
    )
    ax.text(0.5, 0.50, "conditional\nmodel", ha="center", va="center", fontsize=12, weight="bold")
    ax.annotate("", xy=(0.96, 0.50), xytext=(0.04, 0.50), arrowprops=dict(arrowstyle="->", lw=2.2))
    ax.text(0.06, 0.58, "c", ha="center", va="bottom", fontsize=14, family="serif")
    ax.text(0.94, 0.58, "x", ha="center", va="bottom", fontsize=14, family="serif")
    ax.text(
        0.5,
        0.24,
        "learn  p(x | c)",
        ha="center",
        va="center",
        fontsize=11,
        family="serif",
    )


def plot_workflow(sample_dir: Path, out_path: Path, seismic_key: str, dpi: int, clip_percentile: float, show_wells_on_targets: bool) -> None:
    section = load_npz(sample_dir / "section.npz")
    wells = load_npz(sample_dir / "wells.npz")
    mask = section["label_mask"].astype(bool)
    shape = mask.shape
    extent = section_extent(section, shape)
    well_maps = build_sparse_well_maps(wells, shape)
    xcoord, zcoord = coord_channels(shape)

    seismic = section[seismic_key].astype(np.float32)
    seismic = np.where(mask, seismic, np.nan)
    finite = seismic[np.isfinite(seismic)]
    seis_vlim = float(np.nanpercentile(np.abs(finite), clip_percentile)) if finite.size else 1.0
    if not np.isfinite(seis_vlim) or seis_vlim <= 0:
        seis_vlim = 1.0

    with np.errstate(divide="ignore", invalid="ignore"):
        logperm = np.log10(np.maximum(section["permeability_md"].astype(np.float32), 1e-3))

    target_litho = np.where(mask, section["lithofacies"].astype(np.float32), np.nan)
    target_dep = np.where(mask, section["depositional_facies"].astype(np.float32), np.nan)
    target_poro = np.where(mask, section["porosity"].astype(np.float32), np.nan)
    target_logperm = np.where(mask, logperm, np.nan)
    target_rgt = np.where(mask, section["rgt"].astype(np.float32), np.nan)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(18, 10.5), dpi=dpi, constrained_layout=True)
    fig.patch.set_facecolor("white")
    outer = GridSpec(2, 3, figure=fig, height_ratios=[0.34, 1.0], width_ratios=[1.35, 0.36, 1.05])

    left_title = fig.add_subplot(outer[0, 0])
    left_title.axis("off")
    left_title.text(0.5, 0.78, "Condition input c", ha="center", va="center", fontsize=15, weight="bold")
    left_title.text(
        0.5,
        0.38,
        "seismic + valid mask + sparse well attributes + coordinate channels",
        ha="center",
        va="center",
        fontsize=10.5,
    )
    flow_ax = fig.add_subplot(outer[0, 1])
    draw_flow_axis(flow_ax)
    right_title = fig.add_subplot(outer[0, 2])
    right_title.axis("off")
    right_title.text(0.5, 0.78, "Supervised target x", ha="center", va="center", fontsize=15, weight="bold")
    right_title.text(
        0.5,
        0.38,
        "complete multi-property section",
        ha="center",
        va="center",
        fontsize=10.5,
    )

    cond_grid = GridSpecFromSubplotSpec(4, 3, subplot_spec=outer[1, 0], wspace=0.10, hspace=0.22)
    target_grid = GridSpecFromSubplotSpec(3, 2, subplot_spec=outer[1, 2], wspace=0.12, hspace=0.24)
    center_ax = fig.add_subplot(outer[1, 1])
    center_ax.axis("off")
    center_ax.text(0.5, 0.70, "c", ha="center", fontsize=24, family="serif")
    center_ax.annotate("", xy=(0.78, 0.50), xytext=(0.22, 0.50), arrowprops=dict(arrowstyle="->", lw=3))
    center_ax.text(0.5, 0.47, "model", ha="center", va="top", fontsize=12, weight="bold")
    center_ax.text(0.5, 0.27, "x", ha="center", fontsize=24, family="serif")

    cond_panels = [
        ("Seismic", seismic, "gray", -seis_vlim, seis_vlim),
        ("Valid region mask", mask.astype(np.float32), "gray", 0.0, 1.0),
        ("Any well observation mask", well_maps["well_any_mask"], "gray", 0.0, 1.0),
        ("Sparse well lithofacies", well_maps["well_lithofacies"], "tab20", -0.5, 14.5),
        ("Lithofacies obs mask", well_maps["well_lithofacies_mask"], "gray", 0.0, 1.0),
        ("Sparse well porosity", well_maps["well_porosity"], POROSITY_CMAP, POROSITY_RANGE[0], POROSITY_RANGE[1]),
        ("Porosity obs mask", well_maps["well_porosity_mask"], "gray", 0.0, 1.0),
        ("Sparse well log10(k)", well_maps["well_logperm"], LOGPERM_CMAP, LOGPERM_RANGE[0], LOGPERM_RANGE[1]),
        ("Log10(k) obs mask", well_maps["well_logperm_mask"], "gray", 0.0, 1.0),
        ("X coordinate channel", xcoord, "coolwarm", -1.0, 1.0),
        ("Z coordinate channel", zcoord, "coolwarm", -1.0, 1.0),
        ("Zero-filled unobserved convention", well_maps["well_any_mask"], "gray", 0.0, 1.0),
    ]
    for idx, (title, image, cmap, vmin, vmax) in enumerate(cond_panels):
        ax = fig.add_subplot(cond_grid[idx // 3, idx % 3])
        image_panel(ax, image, extent, title, cmap, vmin, vmax)
        if title in {"Seismic", "Sparse well lithofacies", "Sparse well porosity", "Sparse well log10(k)"}:
            overlay_wells(ax, wells, size=5.0)
        if title == "Zero-filled unobserved convention":
            ax.text(
                0.5,
                0.45,
                "unobserved value = 0\nobservation mask = 0",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=9,
                bbox=dict(facecolor="white", edgecolor="0.5", alpha=0.85),
            )

    target_panels = [
        ("Lithofacies label", target_litho, "tab20", -0.5, 14.5),
        ("Depositional facies label", target_dep, "tab10", -0.5, 7.5),
        ("Porosity", target_poro, POROSITY_CMAP, POROSITY_RANGE[0], POROSITY_RANGE[1]),
        ("Permeability log10(md)", target_logperm, LOGPERM_CMAP, LOGPERM_RANGE[0], LOGPERM_RANGE[1]),
        ("RGT", target_rgt, "turbo", 0.0, 1.0),
        ("Target mask", mask.astype(np.float32), "gray", 0.0, 1.0),
    ]
    for idx, (title, image, cmap, vmin, vmax) in enumerate(target_panels):
        ax = fig.add_subplot(target_grid[idx // 2, idx % 2])
        image_panel(ax, image, extent, title, cmap, vmin, vmax)
        if show_wells_on_targets:
            overlay_wells(ax, wells, size=5.0)

    fig.suptitle(f"Condition-target construction for {sample_title(sample_dir)}", fontsize=16)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> int:
    args = parse_args()
    sample_dir = args.training_root / str(args.sample_id)
    out_dir = args.out_dir if args.out_dir is not None else args.training_root / "_workflow_plots"
    out_path = out_dir / f"{args.sample_id:04d}_condition_target_workflow.png"
    plot_workflow(
        sample_dir=sample_dir,
        out_path=out_path,
        seismic_key=args.seismic_key,
        dpi=args.dpi,
        clip_percentile=args.seismic_clip_percentile,
        show_wells_on_targets=args.show_wells_on_targets,
    )
    print(f"[saved] {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
