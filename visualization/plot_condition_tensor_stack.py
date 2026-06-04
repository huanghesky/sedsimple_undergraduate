#!/usr/bin/env python3
"""Plot one SedSimple model/sample as condition-channel panels plus a stacked tensor view.

The figure is a paper-style illustration of the actual ViT/JiT condition input:

  seismic, valid mask, sparse well lithofacies one-hot/mask, sparse well
  porosity/mask, sparse well log10(k)/mask, and normalized coordinate channels.

The left side expands the input channels; the right side shows the same
information as a 3-D stack representing cond: B x C_c x H x W.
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
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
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
    parser.add_argument("--sample-id", type=int, default=None, help="Numbered training sample id.")
    parser.add_argument("--model-id", type=int, default=None, help="Find the first section from this SedSimple model id.")
    parser.add_argument("--line-index", type=int, default=None, help="Optional line index when --model-id is used.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Default: <training-root>/_condition_tensor_stack.")
    parser.add_argument("--seismic-key", default="seismic")
    parser.add_argument("--language", choices=["zh", "en"], default="zh")
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument("--clip-percentile", type=float, default=98.0)
    parser.add_argument("--max-stack-size", type=int, default=100, help="Downsample stacked cards for faster plotting.")
    parser.add_argument("--stack-gap", type=float, default=0.34, help="Vertical gap between channel cards in the 3-D stack.")
    return parser.parse_args()


def setup_fonts() -> None:
    if CHINESE_FONT.is_file():
        font_manager.fontManager.addfont(str(CHINESE_FONT))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(CHINESE_FONT)).get_name()
    candidates = [
        "Noto Sans CJK SC",
        "Noto Sans SC",
        "Noto Sans CJK",
        "Microsoft YaHei",
        "SimHei",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42


def labels(language: str) -> dict[str, str]:
    if language == "en":
        return {
            "left": "Input condition channels",
            "right": "Condition tensor (channel stack)",
            "seismic": "Seismic section",
            "valid": "Valid region mask",
            "sparse_facies": "Sparse well lithofacies",
            "facies_mask": "Lithofacies obs mask",
            "sparse_poro": "Sparse well porosity",
            "poro_mask": "Porosity obs mask",
            "sparse_logk": "Sparse well log10(k)",
            "logk_mask": "log10(k) obs mask",
            "coords": "Coordinate channels (x, z)",
            "xcoord": "x normalized",
            "zcoord": "z normalized",
            "stack_seis": "seismic",
            "stack_valid": "valid mask",
            "stack_facies": "lithofacies one-hot",
            "stack_facies_mask": "lithofacies obs mask",
            "stack_poro": "porosity",
            "stack_poro_mask": "porosity obs mask",
            "stack_logk": "log10(k)",
            "stack_logk_mask": "log10(k) obs mask",
            "stack_x": "x coord",
            "stack_z": "z coord",
            "more": "... total Cc channels",
            "tensor": "cond:  B x Cc x H x W",
        }
    return {
        "left": "输入（条件通道）",
        "right": "条件张量（通道堆叠）",
        "seismic": "地震剖面",
        "valid": "有效区域 mask",
        "sparse_facies": "稀疏井点岩相",
        "facies_mask": "岩相观测 mask",
        "sparse_poro": "稀疏井点孔隙度",
        "poro_mask": "孔隙度观测 mask",
        "sparse_logk": "稀疏井点 log10 渗透率",
        "logk_mask": "渗透率观测 mask",
        "coords": "坐标通道（x, z）",
        "xcoord": "x（归一化）",
        "zcoord": "z（归一化）",
        "stack_seis": "地震",
        "stack_valid": "有效区 mask",
        "stack_facies": "岩相 one-hot",
        "stack_facies_mask": "岩相观测 mask",
        "stack_poro": "孔隙度",
        "stack_poro_mask": "孔隙度观测 mask",
        "stack_logk": "log10(k) 渗透率",
        "stack_logk_mask": "渗透率观测 mask",
        "stack_x": "x 坐标",
        "stack_z": "z 坐标",
        "more": "……共 Cc 个通道",
        "tensor": "条件张量：B x Cc x H x W",
    }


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
    candidates = []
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
        detail = f"model_id={model_id}" if line_index is None else f"model_id={model_id}, line_index={line_index}"
        raise FileNotFoundError(f"No sample found under {root} for {detail}")
    return sorted(candidates, key=lambda p: int(p.name))[0]


def masked_cmap(name: str) -> matplotlib.colors.Colormap:
    cmap = plt.get_cmap(name).copy()
    cmap.set_bad("white")
    return cmap


def gray_black_mask_cmap() -> matplotlib.colors.Colormap:
    cmap = plt.get_cmap("gray").copy()
    cmap.set_bad("black")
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


def draw_panel(
    ax: plt.Axes,
    image: np.ndarray,
    title: str,
    cmap: str,
    vmin: float | None = None,
    vmax: float | None = None,
    mask_style: bool = False,
) -> None:
    ax.set_facecolor("white")
    arr = np.asarray(image, dtype=np.float32).T
    arr = np.ma.masked_invalid(arr)
    im = ax.imshow(
        arr,
        origin="upper",
        aspect="auto",
        interpolation="nearest",
        cmap=gray_black_mask_cmap() if mask_style else masked_cmap(cmap),
        vmin=vmin,
        vmax=vmax,
    )
    ax.set_title(title, fontsize=9, pad=3)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)
        spine.set_color("#b8b8b8")
    return im


def draw_coord_bar(ax: plt.Axes, arr: np.ndarray, title: str, cmap: str) -> None:
    ax.imshow(arr[None, :], aspect="auto", cmap=cmap, vmin=0.0, vmax=1.0, interpolation="nearest")
    ax.set_title(title, fontsize=8, pad=2)
    ax.set_yticks([])
    ax.set_xticks([0, arr.size - 1])
    ax.set_xticklabels(["0", "1"], fontsize=7)
    for spine in ax.spines.values():
        spine.set_linewidth(0.5)
        spine.set_color("#b8b8b8")


def normalize_for_stack(image: np.ndarray, cmap_name: str, vmin: float, vmax: float, max_size: int) -> tuple[np.ndarray, matplotlib.colors.Colormap, Normalize]:
    arr = np.asarray(image, dtype=np.float32)
    if arr.shape[0] > max_size or arr.shape[1] > max_size:
        step0 = max(1, int(np.ceil(arr.shape[0] / max_size)))
        step1 = max(1, int(np.ceil(arr.shape[1] / max_size)))
        arr = arr[::step0, ::step1]
    cmap = plt.get_cmap(cmap_name).copy()
    cmap.set_bad("white")
    return np.ma.masked_invalid(arr.T), cmap, Normalize(vmin=vmin, vmax=vmax)


def plot_stack(
    ax,
    layers: list[tuple[str, np.ndarray, str, float, float]],
    label_map: dict[str, str],
    max_size: int,
    stack_gap: float,
) -> None:
    ax.view_init(elev=19, azim=-58)
    ax.set_proj_type("persp")
    ax.set_axis_off()
    ax.set_box_aspect((2.25, 1.05, 2.35))

    n = len(layers)
    x = None
    y = None
    for i, (name, image, cmap_name, vmin, vmax) in enumerate(layers):
        arr, cmap, norm = normalize_for_stack(image, cmap_name, vmin, vmax, max_size=max_size)
        h, w = arr.shape
        if x is None or x.shape != (h, w):
            xx = np.linspace(0.0, 1.9, w)
            yy = np.linspace(0.0, 1.0, h)
            x, y = np.meshgrid(xx, yy)
        z_value = (n - i) * stack_gap
        z = np.full_like(x, z_value, dtype=np.float32)
        colors = cmap(norm(arr.filled(np.nan)))
        colors[np.ma.getmaskarray(arr)] = [1, 1, 1, 1]
        ax.plot_surface(x, y, z, facecolors=colors, rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False)
        ax.plot([0, 1.9, 1.9, 0, 0], [0, 0, 1.0, 1.0, 0], [z_value] * 5, color="#333333", linewidth=0.55, alpha=0.85)
        ax.text(-0.27, 0.50, z_value, label_map[name], ha="right", va="center", fontsize=8.0, color="#26384d")

    ax.text(0.95, 1.20, -0.20, label_map["more"], ha="center", va="center", fontsize=10, color="#26384d")
    ax.set_xlim(-0.35, 2.1)
    ax.set_ylim(-0.05, 1.35)
    ax.set_zlim(0.0, (n + 1) * stack_gap)


def plot_condition_stack(
    sample_dir: Path,
    out_dir: Path,
    seismic_key: str,
    language: str,
    dpi: int,
    clip_percentile: float,
    max_stack_size: int,
    stack_gap: float,
) -> Path:
    setup_fonts()
    txt = labels(language)
    section = load_npz(sample_dir / "section.npz")
    wells = load_npz(sample_dir / "wells.npz")
    if seismic_key not in section:
        raise KeyError(f"{sample_dir / 'section.npz'} has no key {seismic_key!r}")

    mask = section["label_mask"].astype(bool)
    shape = mask.shape
    sparse = build_sparse_maps(wells, shape)
    xcoord, zcoord = coord_channels(shape)

    seismic = section[seismic_key].astype(np.float32)
    seismic_plot = np.where(mask, seismic, np.nan)
    finite = seismic_plot[np.isfinite(seismic_plot)]
    seis_v = float(np.nanpercentile(np.abs(finite), clip_percentile)) if finite.size else 1.0
    if not np.isfinite(seis_v) or seis_v <= 0:
        seis_v = 1.0

    fig = plt.figure(figsize=(13.2, 8.35), dpi=dpi, facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=[0.92, 1.08], wspace=0.015, left=0.025, right=0.99, bottom=0.04, top=0.93)
    left_ax = fig.add_subplot(gs[0, 0])
    right_ax = fig.add_subplot(gs[0, 1])
    left_ax.axis("off")
    right_ax.axis("off")

    left_box = FancyBboxPatch(
        (0.0, 0.0),
        1.0,
        1.0,
        boxstyle="round,pad=0.015,rounding_size=0.02",
        transform=left_ax.transAxes,
        fill=False,
        edgecolor="#2f7de1",
        linewidth=1.2,
        linestyle="--",
    )
    right_box = FancyBboxPatch(
        (0.0, 0.0),
        1.0,
        1.0,
        boxstyle="round,pad=0.015,rounding_size=0.02",
        transform=right_ax.transAxes,
        fill=False,
        edgecolor="#26a6b8",
        linewidth=1.2,
        linestyle="--",
    )
    left_ax.add_patch(left_box)
    right_ax.add_patch(right_box)
    left_ax.text(0.5, 0.975, txt["left"], transform=left_ax.transAxes, ha="center", va="top", fontsize=13, weight="bold", color="#1d63c1")
    right_ax.text(0.5, 0.975, txt["right"], transform=right_ax.transAxes, ha="center", va="top", fontsize=13, weight="bold", color="#138d9e")

    panel_positions = [
        (0.06, 0.765, 0.40, 0.145),
        (0.54, 0.765, 0.40, 0.145),
        (0.06, 0.565, 0.40, 0.145),
        (0.54, 0.565, 0.40, 0.145),
        (0.06, 0.365, 0.40, 0.145),
        (0.54, 0.365, 0.40, 0.145),
        (0.06, 0.165, 0.40, 0.145),
        (0.54, 0.165, 0.40, 0.145),
    ]
    panel_data = [
        (txt["seismic"], seismic_plot, "gray", -seis_v, seis_v, False),
        (txt["valid"], mask.astype(np.float32), "gray", 0.0, 1.0, True),
        (txt["sparse_facies"], sparse["lithofacies"], "tab20", -0.5, 14.5, False),
        (txt["facies_mask"], sparse["lithofacies_mask"], "gray", 0.0, 1.0, True),
        (txt["sparse_poro"], sparse["porosity"], "turbo", POROSITY_RANGE[0], POROSITY_RANGE[1], False),
        (txt["poro_mask"], sparse["porosity_mask"], "gray", 0.0, 1.0, True),
        (txt["sparse_logk"], sparse["logk"], "magma", LOGPERM_RANGE[0], LOGPERM_RANGE[1], False),
        (txt["logk_mask"], sparse["logk_mask"], "gray", 0.0, 1.0, True),
    ]
    for pos, data in zip(panel_positions, panel_data):
        title, image, cmap, vmin, vmax, mask_style = data
        ax = left_ax.inset_axes(pos)
        draw_panel(ax, image, title, cmap, vmin, vmax, mask_style)

    coord_box = FancyBboxPatch(
        (0.055, 0.025),
        0.89,
        0.105,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        transform=left_ax.transAxes,
        fill=False,
        edgecolor="#2f7de1",
        linewidth=0.9,
        linestyle="--",
    )
    left_ax.add_patch(coord_box)
    left_ax.text(0.50, 0.125, txt["coords"], transform=left_ax.transAxes, ha="center", va="top", fontsize=10, color="#26384d")
    xbar = left_ax.inset_axes((0.20, 0.073, 0.66, 0.022))
    zbar = left_ax.inset_axes((0.20, 0.035, 0.66, 0.022))
    draw_coord_bar(xbar, xcoord[:, 0], txt["xcoord"], "coolwarm")
    draw_coord_bar(zbar, zcoord[0], txt["zcoord"], "coolwarm")

    arrow = FancyArrowPatch(
        (0.488, 0.52),
        (0.525, 0.52),
        transform=fig.transFigure,
        arrowstyle="-|>",
        mutation_scale=28,
        linewidth=2.5,
        color="#38b8c1",
    )
    fig.patches.append(arrow)

    stack_ax = fig.add_axes([0.495, 0.095, 0.49, 0.80], projection="3d")
    stack_layers = [
        ("stack_seis", np.where(mask, seismic, 0.0), "gray", -seis_v, seis_v),
        ("stack_valid", mask.astype(np.float32), "gray", 0.0, 1.0),
        ("stack_facies", sparse["lithofacies"], "tab20", -0.5, 14.5),
        ("stack_facies_mask", sparse["lithofacies_mask"], "gray", 0.0, 1.0),
        ("stack_poro", sparse["porosity"], "turbo", POROSITY_RANGE[0], POROSITY_RANGE[1]),
        ("stack_poro_mask", sparse["porosity_mask"], "gray", 0.0, 1.0),
        ("stack_logk", sparse["logk"], "magma", LOGPERM_RANGE[0], LOGPERM_RANGE[1]),
        ("stack_logk_mask", sparse["logk_mask"], "gray", 0.0, 1.0),
        ("stack_x", xcoord, "coolwarm", 0.0, 1.0),
        ("stack_z", zcoord, "coolwarm", 0.0, 1.0),
    ]
    plot_stack(stack_ax, stack_layers, txt, max_stack_size, stack_gap)

    right_ax.text(
        0.50,
        0.065,
        txt["tensor"],
        transform=right_ax.transAxes,
        ha="center",
        va="center",
        fontsize=12,
        color="#168fa3",
        bbox=dict(boxstyle="round,pad=0.45,rounding_size=0.12", facecolor="#eefcff", edgecolor="#26a6b8", linewidth=0.9),
    )

    fig.suptitle(sample_title(sample_dir), fontsize=12, y=0.985)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{int(sample_dir.name):04d}_condition_tensor_stack.png"
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(out_path.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def main() -> int:
    args = parse_args()
    sample_dir = choose_sample_dir(args.training_root, args.sample_id, args.model_id, args.line_index)
    out_dir = args.out_dir if args.out_dir is not None else args.training_root / "_condition_tensor_stack"
    out_path = plot_condition_stack(
        sample_dir=sample_dir,
        out_dir=out_dir,
        seismic_key=args.seismic_key,
        language=args.language,
        dpi=args.dpi,
        clip_percentile=args.clip_percentile,
        max_stack_size=args.max_stack_size,
        stack_gap=args.stack_gap,
    )
    print(f"[done] sample={sample_dir.name} output={out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
