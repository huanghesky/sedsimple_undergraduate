#!/usr/bin/env python3
"""Plot one or more final training sections as a left-3/right-3 six panel.

Panels:
  left column:  seismic, lithofacies, depositional facies
  right column: porosity, permeability log10(md), RGT

The script reads the final ``section.npz`` files under the numbered training
sample folders (0..2999), not intermediate Python QC figures.  This means the
seismic/property sections match the data used by training.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager


WELL_COLOR = "#ffd400"
POROSITY_CMAP = "turbo"
POROSITY_RANGE = (0.04, 0.32)
LOGPERM_CMAP = "magma"
LOGPERM_RANGE = (-3.0, 3.0)
CHINESE_FONT = Path("/home/huanghe/.fonts/NotoSansSC-Regular.otf")


def setup_fonts() -> None:
    if CHINESE_FONT.is_file():
        font_manager.fontManager.addfont(str(CHINESE_FONT))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(CHINESE_FONT)).get_name()
    else:
        plt.rcParams["font.sans-serif"] = [
            "Noto Sans CJK SC",
            "Noto Sans SC",
            "Microsoft YaHei",
            "SimHei",
            "DejaVu Sans",
        ]
    plt.rcParams["axes.unicode_minus"] = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--training-root",
        type=Path,
        default=Path("output/training_dataset_raw_java_sections_x6_16_masked_v2"),
        help="Training dataset root containing numbered sample folders.",
    )
    parser.add_argument("--sample-id", type=int, default=None, help="Direct training sample id, e.g. 243.")
    parser.add_argument("--end-id", type=int, default=None, help="Optional last sample id for direct sample-id range.")
    parser.add_argument("--model-id", type=int, default=None, help="Source SedSimple model id, e.g. 20.")
    parser.add_argument(
        "--line-index",
        type=int,
        default=None,
        help="Line index inside a source model. If omitted with --model-id, the first matching section is plotted.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=1,
        help="Maximum number of matched sections to plot. Use -1 for all matched/direct range.",
    )
    parser.add_argument(
        "--seismic-key",
        default="seismic",
        help="Usually 'seismic'. Other useful keys: seismic_unmasked, seismic_time_flipped.",
    )
    parser.add_argument("--out-dir", type=Path, default=None, help="Default: <training-root>/_six_panel_plots.")
    parser.add_argument("--no-wells", action="store_true", help="Do not overlay well samples.")
    parser.add_argument(
        "--both-well-versions",
        action="store_true",
        help="Save both versions: one with well overlays and one without well overlays.",
    )
    parser.add_argument("--well-size", type=float, default=8.0)
    parser.add_argument("--seismic-clip-percentile", type=float, default=98.0)
    parser.add_argument("--dpi", type=int, default=180)
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def numeric_dirs(root: Path) -> list[Path]:
    return sorted([p for p in root.iterdir() if p.is_dir() and p.name.isdigit()], key=lambda p: int(p.name))


def choose_sample_dirs(args: argparse.Namespace) -> list[Path]:
    if args.sample_id is not None:
        end_id = args.sample_id if args.end_id is None else args.end_id
        dirs = [args.training_root / str(i) for i in range(args.sample_id, end_id + 1)]
        dirs = [p for p in dirs if (p / "section.npz").is_file()]
    elif args.model_id is not None:
        dirs = []
        for sample_dir in numeric_dirs(args.training_root):
            meta = read_json(sample_dir / "metadata.json")
            if int(meta.get("source_model_id", -1)) != int(args.model_id):
                continue
            if args.line_index is not None and int(meta.get("line_index", -1)) != int(args.line_index):
                continue
            if (sample_dir / "section.npz").is_file():
                dirs.append(sample_dir)
    else:
        raise ValueError("Use either --sample-id or --model-id.")

    if args.max_samples >= 0:
        dirs = dirs[: args.max_samples]
    if not dirs:
        raise FileNotFoundError("No matching section.npz files found.")
    return dirs


def load_npz(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def masked_cmap(name: str) -> matplotlib.colors.Colormap:
    cmap = plt.get_cmap(name).copy()
    cmap.set_bad("white")
    return cmap


def section_extent(section: dict[str, np.ndarray], key: str) -> tuple[list[float], str]:
    distance = section.get("distance_km")
    if distance is None:
        distance = np.arange(section[key].shape[0], dtype=np.float32)
    if key in {"seismic_time", "seismic_time_flipped"}:
        time_ms = section.get("time_ms")
        if time_ms is None:
            time_ms = np.arange(section[key].shape[1], dtype=np.float32)
        return [float(distance.min()), float(distance.max()), float(time_ms.min()), float(time_ms.max())], "Time (ms)"
    z_m = section.get("z_m")
    if z_m is None:
        z_m = np.arange(section[key].shape[1], dtype=np.float32)
    return [float(distance.min()), float(distance.max()), float(z_m.min()), float(z_m.max())], "Elevation (m)"


def overlay_wells(ax: plt.Axes, sample_dir: Path, seismic_key: str, well_size: float) -> None:
    if seismic_key in {"seismic_time", "seismic_time_flipped"}:
        return
    wells_path = sample_dir / "wells.npz"
    if not wells_path.is_file():
        return
    wells = load_npz(wells_path)
    if "well_id" not in wells or wells["well_id"].size == 0:
        return
    ax.scatter(
        wells["distance_km"].astype(np.float32),
        wells["z_m"].astype(np.float32),
        s=well_size,
        c=WELL_COLOR,
        edgecolors="black",
        linewidths=0.25,
        zorder=5,
    )


def seismic_panel(section: dict[str, np.ndarray], key: str, clip_percentile: float) -> dict[str, Any]:
    if key not in section:
        available = ", ".join(sorted(section))
        raise KeyError(f"section.npz has no key {key!r}. Available keys: {available}")
    image = section[key].astype(np.float32)
    mask = section.get("label_mask")
    if key not in {"seismic_time", "seismic_time_flipped"} and mask is not None:
        image = np.where(mask.astype(bool), image, np.nan)
    finite = image[np.isfinite(image)]
    vlim = float(np.nanpercentile(np.abs(finite), clip_percentile)) if finite.size else 1.0
    if not np.isfinite(vlim) or vlim <= 0:
        vlim = 1.0
    return {
        "title": "地震剖面",
        "data": image,
        "cmap": "gray",
        "vmin": -vlim,
        "vmax": vlim,
        "show_wells": True,
    }


def build_panels(section: dict[str, np.ndarray], seismic_key: str, clip_percentile: float) -> list[dict[str, Any]]:
    mask = section["label_mask"].astype(bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        logperm = np.log10(np.maximum(section["permeability_md"].astype(np.float32), 1e-3))

    left = [
        seismic_panel(section, seismic_key, clip_percentile),
        {
            "title": "岩相剖面",
            "data": np.where(mask, section["lithofacies"].astype(np.float32), np.nan),
            "cmap": "tab20",
            "vmin": -0.5,
            "vmax": 14.5,
            "show_wells": True,
        },
        {
            "title": "沉积相剖面",
            "data": np.where(mask, section["depositional_facies"].astype(np.float32), np.nan),
            "cmap": "tab10",
            "vmin": -0.5,
            "vmax": 7.5,
            "show_wells": False,
        },
    ]
    right = [
        {
            "title": "孔隙度剖面",
            "data": np.where(mask, section["porosity"].astype(np.float32), np.nan),
            "cmap": POROSITY_CMAP,
            "vmin": POROSITY_RANGE[0],
            "vmax": POROSITY_RANGE[1],
            "show_wells": True,
        },
        {
            "title": "渗透率剖面",
            "data": np.where(mask, logperm, np.nan),
            "cmap": LOGPERM_CMAP,
            "vmin": LOGPERM_RANGE[0],
            "vmax": LOGPERM_RANGE[1],
            "show_wells": True,
        },
        {
            "title": "RGT 剖面",
            "data": np.where(mask, section["rgt"].astype(np.float32), np.nan),
            "cmap": "turbo",
            "vmin": 0.0,
            "vmax": 1.0,
            "show_wells": False,
        },
    ]
    return [left[0], right[0], left[1], right[1], left[2], right[2]]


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


def plot_sample(
    sample_dir: Path,
    out_path: Path,
    seismic_key: str,
    show_wells: bool,
    well_size: float,
    clip_percentile: float,
    dpi: int,
) -> None:
    setup_fonts()
    section = load_npz(sample_dir / "section.npz")
    panels = build_panels(section, seismic_key, clip_percentile)
    extent, ylabel = section_extent(section, seismic_key)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 2, figsize=(16, 10), dpi=dpi, constrained_layout=True)
    fig.patch.set_facecolor("white")
    for ax, panel in zip(axes.ravel(), panels):
        ax.set_facecolor("white")
        im = ax.imshow(
            np.ma.masked_invalid(np.asarray(panel["data"], dtype=np.float32).T),
            origin="upper",
            extent=extent,
            cmap=masked_cmap(str(panel["cmap"])),
            vmin=float(panel["vmin"]),
            vmax=float(panel["vmax"]),
            aspect="auto",
            interpolation="nearest",
        )
        if show_wells and bool(panel.get("show_wells", True)):
            overlay_wells(ax, sample_dir, seismic_key, well_size)
        ax.set_title(str(panel["title"]))
        ax.set_ylabel(ylabel)
        fig.colorbar(im, ax=ax, shrink=0.82, pad=0.01)
    for ax in axes[-1, :]:
        ax.set_xlabel("Distance (km)")
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> int:
    setup_fonts()
    args = parse_args()
    out_dir = args.out_dir if args.out_dir is not None else args.training_root / "_six_panel_plots"
    sample_dirs = choose_sample_dirs(args)
    for sample_dir in sample_dirs:
        if args.both_well_versions:
            jobs = [
                (True, out_dir / f"{int(sample_dir.name):04d}_six_panel_with_wells.png"),
                (False, out_dir / f"{int(sample_dir.name):04d}_six_panel_no_wells.png"),
            ]
        else:
            show_wells = not args.no_wells
            suffix = "no_wells" if args.no_wells else "with_wells"
            jobs = [(show_wells, out_dir / f"{int(sample_dir.name):04d}_six_panel_{suffix}.png")]

        for show_wells, out_path in jobs:
            plot_sample(
                sample_dir=sample_dir,
                out_path=out_path,
                seismic_key=args.seismic_key,
                show_wells=show_wells,
                well_size=args.well_size,
                clip_percentile=args.seismic_clip_percentile,
                dpi=args.dpi,
            )
            print(f"[saved] {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
