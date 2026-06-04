#!/usr/bin/env python3
"""Plot the nine main condition channels used by the conditional model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


POROSITY_RANGE = (0.04, 0.32)
LOGPERM_RANGE = (-3.0, 3.0)
WELL_COLOR = "#ffd400"
CHINESE_FONT = Path("/home/huanghe/.fonts/NotoSansSC-Regular.otf")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--training-root",
        type=Path,
        default=Path("output/training_dataset_raw_java_sections_x6_16_masked_v2"),
    )
    parser.add_argument("--sample-id", type=int, default=437)
    parser.add_argument("--seismic-key", default="seismic")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument("--clip-percentile", type=float, default=98.0)
    parser.add_argument("--language", choices=["zh", "en"], default="zh")
    parser.add_argument("--no-overlay-well-dots", action="store_true")
    return parser.parse_args()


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
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42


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


def sample_title(sample_dir: Path, language: str) -> str:
    meta = read_json(sample_dir / "metadata.json")
    if not meta:
        return f"样本 {sample_dir.name}" if language == "zh" else f"sample {sample_dir.name}"
    if language == "zh":
        parts = [
            f"样本 {sample_dir.name}",
            f"模型 {meta.get('source_model_id', '?')}",
            f"剖面 {meta.get('line_index', '?')}",
        ]
        if "fixed_coord_km" in meta:
            parts.append(f"固定坐标 {float(meta['fixed_coord_km']):.2f} km")
    else:
        parts = [
            f"sample {sample_dir.name}",
            f"model {meta.get('source_model_id', '?')}",
            f"line {meta.get('line_index', '?')}",
        ]
        if "fixed_coord_km" in meta:
            parts.append(f"fixed coord {float(meta['fixed_coord_km']):.2f} km")
    return ", ".join(parts)


def build_sparse_well_maps(wells: dict[str, np.ndarray], shape: tuple[int, int]) -> dict[str, np.ndarray]:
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
            "facies": facies,
            "porosity": porosity,
            "logperm": logperm,
            "facies_mask": facies_mask,
            "porosity_mask": porosity_mask,
            "logperm_mask": logperm_mask,
            "any_mask": any_mask,
        }

    traces = wells["trace_index"].astype(np.int64)
    zidx = wells["z_index"].astype(np.int64)
    valid = (traces >= 0) & (traces < d) & (zidx >= 0) & (zidx < z)
    traces = traces[valid]
    zidx = zidx[valid]
    if traces.size == 0:
        return {
            "facies": facies,
            "porosity": porosity,
            "logperm": logperm,
            "facies_mask": facies_mask,
            "porosity_mask": porosity_mask,
            "logperm_mask": logperm_mask,
            "any_mask": any_mask,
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
        "facies": facies,
        "porosity": porosity,
        "logperm": logperm,
        "facies_mask": facies_mask,
        "porosity_mask": porosity_mask,
        "logperm_mask": logperm_mask,
        "any_mask": any_mask,
    }


def masked_cmap(name: str, bad: str = "white") -> matplotlib.colors.Colormap:
    cmap = plt.get_cmap(name).copy()
    cmap.set_bad(bad)
    return cmap


def overlay_wells(ax: plt.Axes, wells: dict[str, np.ndarray], size: float = 7.0) -> None:
    if "distance_km" not in wells or "z_m" not in wells or wells["distance_km"].size == 0:
        return
    ax.scatter(
        wells["distance_km"].astype(np.float32),
        wells["z_m"].astype(np.float32),
        s=size,
        c=WELL_COLOR,
        edgecolors="black",
        linewidths=0.25,
        zorder=5,
    )


def section_extent(section: dict[str, np.ndarray], shape: tuple[int, int]) -> list[float]:
    distance = section.get("distance_km")
    if distance is None:
        distance = np.arange(shape[0], dtype=np.float32)
    z_m = section.get("z_m")
    if z_m is None:
        z_m = np.arange(shape[1], dtype=np.float32)
    return [float(distance.min()), float(distance.max()), float(z_m.min()), float(z_m.max())]


def labels(language: str) -> dict[str, str]:
    if language == "en":
        return {
            "title": "Main condition channels",
            "seismic": "Seismic",
            "valid": "Valid region mask",
            "any": "Any well observation mask",
            "facies": "Sparse well lithofacies",
            "facies_mask": "Lithofacies obs mask",
            "poro": "Sparse well porosity",
            "poro_mask": "Porosity obs mask",
            "logk": "Sparse well log10(k)",
            "logk_mask": "Log10(k) obs mask",
        }
    return {
        "title": "主要条件通道",
        "seismic": "地震剖面",
        "valid": "有效区域 mask",
        "any": "任意井观测 mask",
        "facies": "稀疏井岩相",
        "facies_mask": "岩相观测 mask",
        "poro": "稀疏井孔隙度",
        "poro_mask": "孔隙度观测 mask",
        "logk": "稀疏井 log10(k)",
        "logk_mask": "log10(k) 观测 mask",
    }


def plot_grid(
    sample_dir: Path,
    out_path: Path,
    seismic_key: str,
    dpi: int,
    clip_percentile: float,
    language: str,
    overlay_dots: bool,
) -> None:
    setup_fonts()
    text = labels(language)
    section = load_npz(sample_dir / "section.npz")
    wells = load_npz(sample_dir / "wells.npz")
    if seismic_key not in section:
        raise KeyError(f"{sample_dir / 'section.npz'} has no key {seismic_key!r}")

    mask = section["label_mask"].astype(bool)
    extent = section_extent(section, mask.shape)
    well_maps = build_sparse_well_maps(wells, mask.shape)
    seismic = np.where(mask, section[seismic_key].astype(np.float32), np.nan)
    finite = seismic[np.isfinite(seismic)]
    seis_v = float(np.nanpercentile(np.abs(finite), clip_percentile)) if finite.size else 1.0
    if not np.isfinite(seis_v) or seis_v <= 0:
        seis_v = 1.0

    panels = [
        (text["seismic"], seismic, "gray", -seis_v, seis_v, "white", True),
        (text["valid"], mask.astype(np.float32), "gray", 0.0, 1.0, "black", False),
        (text["any"], well_maps["any_mask"], "gray", 0.0, 1.0, "black", False),
        (text["facies"], well_maps["facies"], "tab20", -0.5, 14.5, "white", True),
        (text["facies_mask"], well_maps["facies_mask"], "gray", 0.0, 1.0, "black", False),
        (text["poro"], well_maps["porosity"], "turbo", POROSITY_RANGE[0], POROSITY_RANGE[1], "white", True),
        (text["poro_mask"], well_maps["porosity_mask"], "gray", 0.0, 1.0, "black", False),
        (text["logk"], well_maps["logperm"], "magma", LOGPERM_RANGE[0], LOGPERM_RANGE[1], "white", True),
        (text["logk_mask"], well_maps["logperm_mask"], "gray", 0.0, 1.0, "black", False),
    ]

    fig, axes = plt.subplots(3, 3, figsize=(12.5, 7.8), dpi=dpi, constrained_layout=True)
    fig.patch.set_facecolor("white")
    for ax, (title, image, cmap, vmin, vmax, bad, can_overlay) in zip(axes.flat, panels):
        arr = np.ma.masked_invalid(np.asarray(image, dtype=np.float32).T)
        im = ax.imshow(
            arr,
            origin="upper",
            extent=extent,
            aspect="auto",
            interpolation="nearest",
            cmap=masked_cmap(cmap, bad=bad),
            vmin=vmin,
            vmax=vmax,
        )
        ax.set_title(title, fontsize=10, pad=5)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_linewidth(0.8)
            spine.set_color("#8a8a8a")
        if overlay_dots and can_overlay:
            overlay_wells(ax, wells, size=5.5)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.012)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ["png", "pdf", "svg"]:
        fig.savefig(out_path.with_suffix(f".{suffix}"), dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[done] wrote {out_path.with_suffix('.png')}")


def main() -> int:
    args = parse_args()
    sample_dir = args.training_root / str(args.sample_id)
    out_dir = args.out_dir if args.out_dir is not None else args.training_root / "_condition_channel_grids"
    out_path = out_dir / f"{args.sample_id:04d}_condition_channels_grid"
    plot_grid(
        sample_dir=sample_dir,
        out_path=out_path,
        seismic_key=args.seismic_key,
        dpi=args.dpi,
        clip_percentile=args.clip_percentile,
        language=args.language,
        overlay_dots=not args.no_overlay_well_dots,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
