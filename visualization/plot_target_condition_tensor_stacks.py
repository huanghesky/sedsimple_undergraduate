#!/usr/bin/env python3
"""Plot target tensor Y/x0 and condition tensor X as separate channel stacks.

This figure is intended to clarify an important diffusion-design detail:

  * Target tensor Y (or x0 / xt during diffusion) has 26 channels and no mask
    channel: 15 lithofacies one-hot channels, 8 depositional-facies one-hot
    channels, porosity, log10(k), and RGT.

  * Condition tensor X has 24 channels and includes all known non-diffused
    information: seismic, valid-region mask, sparse well attributes, well
    observation masks, and coordinate channels.

The script saves three paper-ready figures:
  1. <sample>_target_tensor_stack
  2. <sample>_condition_tensor_stack
  3. <sample>_target_condition_tensor_stacks
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import numpy as np


POROSITY_RANGE = (0.04, 0.32)
LOGPERM_RANGE = (-3.0, 3.0)
CHINESE_FONT = Path("/home/huanghe/.fonts/NotoSansSC-Regular.otf")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--training-root",
        type=Path,
        default=Path("output/training_dataset_raw_java_sections_x6_16_masked_v2"),
    )
    parser.add_argument("--sample-id", type=int, default=None)
    parser.add_argument("--model-id", type=int, default=None)
    parser.add_argument("--line-index", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--seismic-key", default="seismic")
    parser.add_argument("--dpi", type=int, default=240)
    parser.add_argument("--clip-percentile", type=float, default=98.0)
    parser.add_argument("--max-stack-size", type=int, default=110)
    parser.add_argument("--stack-gap", type=float, default=0.34)
    parser.add_argument("--language", choices=["zh", "en"], default="zh")
    return parser.parse_args()


def setup_fonts() -> None:
    if CHINESE_FONT.is_file():
        font_manager.fontManager.addfont(str(CHINESE_FONT))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(CHINESE_FONT)).get_name()
    candidates = ["Noto Sans CJK SC", "Noto Sans SC", "Microsoft YaHei", "SimHei", "Arial", "Helvetica", "DejaVu Sans", "Liberation Sans"]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name]
            break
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


def choose_sample_dir(root: Path, sample_id: int | None, model_id: int | None, line_index: int | None) -> Path:
    if sample_id is not None:
        return root / str(sample_id)
    if model_id is None:
        return root / "0"
    candidates: list[Path] = []
    for child in root.iterdir():
        if not child.is_dir() or not child.name.isdigit():
            continue
        meta = read_json(child / "metadata.json")
        if int(meta.get("source_model_id", -999999)) != int(model_id):
            continue
        if line_index is not None and int(meta.get("line_index", -999999)) != int(line_index):
            continue
        candidates.append(child)
    if not candidates:
        raise FileNotFoundError(f"No sample found for model_id={model_id}, line_index={line_index}")
    return sorted(candidates, key=lambda p: int(p.name))[0]


def sample_title(sample_dir: Path) -> str:
    meta = read_json(sample_dir / "metadata.json")
    if not meta:
        return f"样本 {sample_dir.name}"
    parts = [
        f"样本 {sample_dir.name}",
        f"模型 {meta.get('source_model_id', '?')}",
        f"剖面 {meta.get('line_index', '?')}",
    ]
    if "fixed_coord_km" in meta:
        parts.append(f"固定坐标 {float(meta['fixed_coord_km']):.2f} km")
    return ", ".join(parts)


def tensor_text(language: str) -> dict[str, str]:
    if language == "en":
        return {
            "target_title": "Target tensor  Y / x0",
            "target_subtitle": "26 channels: 15 + 8 + porosity + log10(k) + RGT; no mask channel",
            "condition_title": "Condition tensor  X",
            "condition_subtitle": "24 channels: known seismic, masks, sparse wells, and coordinates",
            "target_subtitle_combined": "diffused target, 26 channels, no mask channel",
            "condition_subtitle_combined": "non-diffused known information, 24 channels, includes masks",
            "combined_suffix": "  |  target-condition separation",
            "target_layers": [
                "lithofacies one-hot (15 ch)",
                "depositional one-hot (8 ch)",
                "porosity (1 ch)",
                "log10(k) (1 ch)",
                "RGT (1 ch)",
            ],
            "condition_layers": [
                "seismic (1 ch)",
                "valid-region mask (1 ch)",
                "sparse lithofacies one-hot (15 ch)",
                "lithofacies obs mask (1 ch)",
                "sparse porosity (1 ch)",
                "porosity obs mask (1 ch)",
                "sparse log10(k) (1 ch)",
                "log10(k) obs mask (1 ch)",
                "x coordinate (1 ch)",
                "z coordinate (1 ch)",
            ],
        }
    return {
        "target_title": "目标张量  Y / x0",
        "target_subtitle": "26 个通道：15 个岩相通道 + 8 个沉积相通道 + 孔隙度 + log10(k) + RGT；不含 mask 通道",
        "condition_title": "条件张量  X",
        "condition_subtitle": "24 个通道：已知地震、有效区 mask、稀疏井约束及坐标信息",
        "target_subtitle_combined": "扩散建模对象，26 个通道，不含 mask 通道",
        "condition_subtitle_combined": "非扩散条件信息，24 个通道，包含观测 mask",
        "combined_suffix": "  |  目标张量与条件张量分离",
        "target_layers": [
            "岩相 one-hot（15 通道）",
            "沉积相 one-hot（8 通道）",
            "孔隙度（1 通道）",
            "log10(k) 渗透率（1 通道）",
            "RGT（1 通道）",
        ],
        "condition_layers": [
            "地震剖面（1 通道）",
            "有效区域 mask（1 通道）",
            "稀疏井岩相 one-hot（15 通道）",
            "岩相观测 mask（1 通道）",
            "稀疏井孔隙度（1 通道）",
            "孔隙度观测 mask（1 通道）",
            "稀疏井 log10(k)（1 通道）",
            "log10(k) 观测 mask（1 通道）",
            "x 坐标（1 通道）",
            "z 坐标（1 通道）",
        ],
    }


def build_sparse_maps(wells: dict[str, np.ndarray], shape: tuple[int, int]) -> dict[str, np.ndarray]:
    d, z = shape
    litho = np.full((d, z), np.nan, dtype=np.float32)
    poro = np.full((d, z), np.nan, dtype=np.float32)
    logk = np.full((d, z), np.nan, dtype=np.float32)
    litho_mask = np.zeros((d, z), dtype=np.float32)
    poro_mask = np.zeros((d, z), dtype=np.float32)
    logk_mask = np.zeros((d, z), dtype=np.float32)
    if "trace_index" not in wells or wells["trace_index"].size == 0:
        return {
            "lithofacies": litho,
            "porosity": poro,
            "logk": logk,
            "lithofacies_mask": litho_mask,
            "porosity_mask": poro_mask,
            "logk_mask": logk_mask,
        }
    tr = wells["trace_index"].astype(np.int64)
    zi = wells["z_index"].astype(np.int64)
    valid = (tr >= 0) & (tr < d) & (zi >= 0) & (zi < z)
    tr = tr[valid]
    zi = zi[valid]
    if tr.size == 0:
        return {
            "lithofacies": litho,
            "porosity": poro,
            "logk": logk,
            "lithofacies_mask": litho_mask,
            "porosity_mask": poro_mask,
            "logk_mask": logk_mask,
        }
    if "lithofacies" in wells:
        litho[tr, zi] = wells["lithofacies"].astype(np.float32)[valid]
        litho_mask[tr, zi] = 1.0
    if "porosity" in wells:
        vals = wells["porosity"].astype(np.float32)[valid]
        ok = np.isfinite(vals)
        poro[tr[ok], zi[ok]] = vals[ok]
        poro_mask[tr[ok], zi[ok]] = 1.0
    if "permeability_md" in wells:
        vals = wells["permeability_md"].astype(np.float32)[valid]
        ok = np.isfinite(vals) & (vals > 0.0)
        logk[tr[ok], zi[ok]] = np.log10(np.maximum(vals[ok], 1e-3))
        logk_mask[tr[ok], zi[ok]] = 1.0
    return {
        "lithofacies": litho,
        "porosity": poro,
        "logk": logk,
        "lithofacies_mask": litho_mask,
        "porosity_mask": poro_mask,
        "logk_mask": logk_mask,
    }


def coord_channels(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    d, z = shape
    x = np.linspace(0.0, 1.0, d, dtype=np.float32)[:, None].repeat(z, axis=1)
    zz = np.linspace(1.0, 0.0, z, dtype=np.float32)[None, :].repeat(d, axis=0)
    return x, zz


def downsample(image: np.ndarray, max_size: int) -> np.ndarray:
    arr = np.asarray(image, dtype=np.float32)
    if arr.shape[0] > max_size or arr.shape[1] > max_size:
        step0 = max(1, int(np.ceil(arr.shape[0] / max_size)))
        step1 = max(1, int(np.ceil(arr.shape[1] / max_size)))
        arr = arr[::step0, ::step1]
    return arr


def layer_facecolors(image: np.ndarray, cmap_name: str, vmin: float, vmax: float, max_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    arr = downsample(image, max_size).T
    mask = ~np.isfinite(arr)
    arr_ma = np.ma.masked_array(arr, mask=mask)
    cmap = plt.get_cmap(cmap_name).copy()
    cmap.set_bad("white")
    colors = cmap(Normalize(vmin=vmin, vmax=vmax)(arr_ma.filled(np.nan)))
    colors[mask] = [1, 1, 1, 1]
    h, w = arr.shape
    xx = np.linspace(0.0, 2.25, w)
    yy = np.linspace(0.0, 1.0, h)
    x, y = np.meshgrid(xx, yy)
    return x, y, colors


def plot_stack_on_axis(
    ax,
    layers: list[tuple[str, np.ndarray, str, float, float]],
    title: str,
    subtitle: str,
    max_stack_size: int,
    stack_gap: float,
) -> None:
    ax.view_init(elev=20, azim=-58)
    ax.set_proj_type("persp")
    ax.set_axis_off()
    ax.set_box_aspect((2.45, 1.05, 2.30))
    ax.text2D(
        0.56,
        0.96,
        title,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=12,
        weight="bold",
        color="#152235",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=1.5),
    )
    ax.text2D(
        0.56,
        0.905,
        subtitle,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=8.7,
        color="#34465e",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=1.5),
    )

    n = len(layers)
    for i, (label, image, cmap_name, vmin, vmax) in enumerate(layers):
        x, y, colors = layer_facecolors(image, cmap_name, vmin, vmax, max_stack_size)
        z_value = (n - i) * stack_gap
        z = np.full_like(x, z_value, dtype=np.float32)
        ax.plot_surface(x, y, z, facecolors=colors, rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False)
        ax.plot([0, 2.25, 2.25, 0, 0], [0, 0, 1.0, 1.0, 0], [z_value] * 5, color="#333333", linewidth=0.55, alpha=0.85)
        ax.text(-0.18, 0.50, z_value, label, ha="right", va="center", fontsize=8.0, color="#26384d")

    ax.set_xlim(-0.78, 2.48)
    ax.set_ylim(-0.05, 1.35)
    ax.set_zlim(0.0, (n + 1.5) * stack_gap)


def save_figure(fig: plt.Figure, out_path: Path, dpi: int) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ["png", "pdf", "svg"]:
        fig.savefig(out_path.with_suffix(f".{suffix}"), dpi=dpi, bbox_inches="tight", facecolor="white")


def build_layers(section: dict[str, np.ndarray], wells: dict[str, np.ndarray], seismic_key: str, clip_percentile: float, language: str):
    txt = tensor_text(language)
    mask = section["label_mask"].astype(bool)
    sparse = build_sparse_maps(wells, mask.shape)
    xcoord, zcoord = coord_channels(mask.shape)
    with np.errstate(divide="ignore", invalid="ignore"):
        full_logk = np.log10(np.maximum(section["permeability_md"].astype(np.float32), 1e-3))
    seismic = section[seismic_key].astype(np.float32)
    seismic_plot = np.where(mask, seismic, np.nan)
    finite = seismic_plot[np.isfinite(seismic_plot)]
    seis_v = float(np.nanpercentile(np.abs(finite), clip_percentile)) if finite.size else 1.0
    if not np.isfinite(seis_v) or seis_v <= 0:
        seis_v = 1.0

    target_layers = [
        (txt["target_layers"][0], np.where(mask, section["lithofacies"].astype(np.float32), np.nan), "tab20", -0.5, 14.5),
        (txt["target_layers"][1], np.where(mask, section["depositional_facies"].astype(np.float32), np.nan), "tab10", -0.5, 7.5),
        (txt["target_layers"][2], np.where(mask, section["porosity"].astype(np.float32), np.nan), "turbo", POROSITY_RANGE[0], POROSITY_RANGE[1]),
        (txt["target_layers"][3], np.where(mask, full_logk, np.nan), "magma", LOGPERM_RANGE[0], LOGPERM_RANGE[1]),
        (txt["target_layers"][4], np.where(mask, section["rgt"].astype(np.float32), np.nan), "turbo", 0.0, 1.0),
    ]
    condition_layers = [
        (txt["condition_layers"][0], np.where(mask, seismic, np.nan), "gray", -seis_v, seis_v),
        (txt["condition_layers"][1], mask.astype(np.float32), "gray", 0.0, 1.0),
        (txt["condition_layers"][2], sparse["lithofacies"], "tab20", -0.5, 14.5),
        (txt["condition_layers"][3], sparse["lithofacies_mask"], "gray", 0.0, 1.0),
        (txt["condition_layers"][4], sparse["porosity"], "turbo", POROSITY_RANGE[0], POROSITY_RANGE[1]),
        (txt["condition_layers"][5], sparse["porosity_mask"], "gray", 0.0, 1.0),
        (txt["condition_layers"][6], sparse["logk"], "magma", LOGPERM_RANGE[0], LOGPERM_RANGE[1]),
        (txt["condition_layers"][7], sparse["logk_mask"], "gray", 0.0, 1.0),
        (txt["condition_layers"][8], xcoord, "coolwarm", 0.0, 1.0),
        (txt["condition_layers"][9], zcoord, "coolwarm", 0.0, 1.0),
    ]
    return target_layers, condition_layers


def plot_all(sample_dir: Path, out_dir: Path, seismic_key: str, dpi: int, clip_percentile: float, max_stack_size: int, stack_gap: float, language: str) -> None:
    setup_fonts()
    txt = tensor_text(language)
    section = load_npz(sample_dir / "section.npz")
    wells = load_npz(sample_dir / "wells.npz")
    if seismic_key not in section:
        raise KeyError(f"{sample_dir / 'section.npz'} has no key {seismic_key!r}")
    target_layers, condition_layers = build_layers(section, wells, seismic_key, clip_percentile, language)
    title = sample_title(sample_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(10.0, 7.4), dpi=dpi, facecolor="white")
    ax = fig.add_subplot(111, projection="3d")
    plot_stack_on_axis(
        ax,
        target_layers,
        txt["target_title"],
        txt["target_subtitle"],
        max_stack_size,
        stack_gap,
    )
    fig.suptitle(title, y=0.985, fontsize=11)
    target_path = out_dir / f"{int(sample_dir.name):04d}_target_tensor_stack.png"
    save_figure(fig, target_path, dpi)
    plt.close(fig)

    fig = plt.figure(figsize=(10.2, 8.4), dpi=dpi, facecolor="white")
    ax = fig.add_subplot(111, projection="3d")
    plot_stack_on_axis(
        ax,
        condition_layers,
        txt["condition_title"],
        txt["condition_subtitle"],
        max_stack_size,
        stack_gap,
    )
    fig.suptitle(title, y=0.985, fontsize=11)
    condition_path = out_dir / f"{int(sample_dir.name):04d}_condition_tensor_stack.png"
    save_figure(fig, condition_path, dpi)
    plt.close(fig)

    fig = plt.figure(figsize=(17.6, 7.8), dpi=dpi, facecolor="white")
    ax1 = fig.add_axes([0.045, 0.08, 0.44, 0.82], projection="3d")
    ax2 = fig.add_axes([0.535, 0.08, 0.44, 0.82], projection="3d")
    plot_stack_on_axis(
        ax1,
        target_layers,
        txt["target_title"],
        txt["target_subtitle_combined"],
        max_stack_size,
        stack_gap,
    )
    plot_stack_on_axis(
        ax2,
        condition_layers,
        txt["condition_title"],
        txt["condition_subtitle_combined"],
        max_stack_size,
        stack_gap,
    )
    fig.suptitle(title + txt["combined_suffix"], y=0.985, fontsize=12)
    combined_path = out_dir / f"{int(sample_dir.name):04d}_target_condition_tensor_stacks.png"
    save_figure(fig, combined_path, dpi)
    plt.close(fig)

    print(f"[done] target={target_path}")
    print(f"[done] condition={condition_path}")
    print(f"[done] combined={combined_path}")


def main() -> int:
    args = parse_args()
    sample_dir = choose_sample_dir(args.training_root, args.sample_id, args.model_id, args.line_index)
    out_dir = args.out_dir if args.out_dir is not None else args.training_root / "_target_condition_tensor_stacks"
    plot_all(
        sample_dir=sample_dir,
        out_dir=out_dir,
        seismic_key=args.seismic_key,
        dpi=args.dpi,
        clip_percentile=args.clip_percentile,
        max_stack_size=args.max_stack_size,
        stack_gap=args.stack_gap,
        language=args.language,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
