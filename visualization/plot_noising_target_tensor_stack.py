#!/usr/bin/env python3
"""Plot noising_target_tensor x_t at specified diffusion time steps as stacks.

The script reads one or more training samples, builds the target tensor Y/x0,
applies the real forward diffusion equation

  x_t = sqrt(alpha_bar_t) x_0 + sqrt(1 - alpha_bar_t) epsilon,

and visualizes x_t as a stacked target tensor:

  decoded lithofacies logits, decoded depositional logits, porosity, log10(k), RGT.

This is useful for illustrating the tensor that is concatenated with the
condition tensor before entering the conditional U-Net.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import numpy as np


FACIES_CLASSES = 15
DEPOSITIONAL_CLASSES = 8
POROSITY_MAX = 0.45
POROSITY_RANGE = (0.04, 0.32)
LOGPERM_RANGE = (-3.0, 3.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--training-root",
        type=Path,
        default=Path("output/training_dataset_raw_java_sections_x6_16_masked_v2"),
    )
    parser.add_argument("--sample-ids", default="42", help="Comma-separated sample ids.")
    parser.add_argument("--time-steps", default="500", help="Comma-separated t values, e.g. 0,200,500,999.")
    parser.add_argument("--out-dir", type=Path, default=Path("output/noising_target_tensor_stack_figures"))
    parser.add_argument("--schedule", choices=["cosine", "linear"], default="cosine")
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260504)
    parser.add_argument("--max-stack-size", type=int, default=110)
    parser.add_argument("--stack-gap", type=float, default=0.36)
    parser.add_argument("--dpi", type=int, default=240)
    parser.add_argument("--save-flat-panel", action="store_true")
    return parser.parse_args()


def setup_fonts() -> None:
    candidates = ["Arial", "Helvetica", "DejaVu Sans", "Liberation Sans", "Noto Sans CJK SC", "Microsoft YaHei"]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42


def parse_ints(text: str) -> list[int]:
    vals = []
    for item in text.split(","):
        item = item.strip()
        if item:
            vals.append(int(item))
    if not vals:
        raise ValueError("empty integer list")
    return vals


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


def normalize_porosity(phi: np.ndarray) -> np.ndarray:
    return np.clip(np.nan_to_num(phi, nan=0.0) / POROSITY_MAX, 0.0, 1.0).astype(np.float32)


def normalize_logperm(perm_md: np.ndarray) -> np.ndarray:
    logk = np.full_like(perm_md, LOGPERM_RANGE[0], dtype=np.float32)
    ok = np.isfinite(perm_md) & (perm_md > 0)
    logk[ok] = np.log10(np.maximum(perm_md[ok], 1e-3)).astype(np.float32)
    logk = np.clip(logk, LOGPERM_RANGE[0], LOGPERM_RANGE[1])
    return ((logk - LOGPERM_RANGE[0]) / (LOGPERM_RANGE[1] - LOGPERM_RANGE[0])).astype(np.float32)


def to_minus1_1(x01: np.ndarray) -> np.ndarray:
    return x01 * 2.0 - 1.0


def from_minus1_1(x: np.ndarray) -> np.ndarray:
    return (x + 1.0) * 0.5


def build_target_tensor(section: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    mask = section["label_mask"].astype(bool)
    litho = section["lithofacies"].astype(np.int64)
    dep = section["depositional_facies"].astype(np.int64)
    d, z = mask.shape
    fac = np.zeros((FACIES_CLASSES, z, d), dtype=np.float32)
    dep_onehot = np.zeros((DEPOSITIONAL_CLASSES, z, d), dtype=np.float32)
    for c in range(FACIES_CLASSES):
        fac[c] = (mask & (litho == c)).T.astype(np.float32)
    for c in range(DEPOSITIONAL_CLASSES):
        dep_onehot[c] = (mask & (dep == c)).T.astype(np.float32)
    poro = normalize_porosity(section["porosity"].astype(np.float32)).T[None]
    logperm = normalize_logperm(section["permeability_md"].astype(np.float32)).T[None]
    rgt = np.clip(np.nan_to_num(section["rgt"].astype(np.float32), nan=0.0), 0.0, 1.0).T[None]
    target01 = np.concatenate([fac, dep_onehot, poro, logperm, rgt], axis=0).astype(np.float32)
    return to_minus1_1(target01), mask.T


def cosine_alpha_bars(timesteps: int) -> np.ndarray:
    s = 0.008
    x = np.linspace(0, timesteps, timesteps + 1, dtype=np.float64)
    alpha_full = np.cos(((x / timesteps + s) / (1.0 + s)) * math.pi * 0.5) ** 2
    alpha_full = alpha_full / max(alpha_full[0], 1e-12)
    return alpha_full[1:].astype(np.float32)


def linear_alpha_bars(timesteps: int, beta_start: float = 1e-4, beta_end: float = 0.02) -> np.ndarray:
    betas = np.linspace(beta_start, beta_end, timesteps, dtype=np.float32)
    return np.cumprod(1.0 - betas).astype(np.float32)


def q_sample(x0: np.ndarray, alpha_bar: float, noise: np.ndarray) -> np.ndarray:
    return math.sqrt(float(alpha_bar)) * x0 + math.sqrt(float(max(1.0 - alpha_bar, 0.0))) * noise


def decode_noisy_target(x: np.ndarray, mask: np.ndarray) -> list[tuple[str, np.ndarray, str, float, float]]:
    x01 = np.clip(from_minus1_1(x), 0.0, 1.0)
    facies = np.argmax(x[:FACIES_CLASSES], axis=0).astype(np.float32)
    dep_start = FACIES_CLASSES
    dep_stop = dep_start + DEPOSITIONAL_CLASSES
    dep = np.argmax(x[dep_start:dep_stop], axis=0).astype(np.float32)
    poro = x01[dep_stop] * POROSITY_MAX
    logk = x01[dep_stop + 1] * (LOGPERM_RANGE[1] - LOGPERM_RANGE[0]) + LOGPERM_RANGE[0]
    rgt = x01[dep_stop + 2]
    return [
        ("lithofacies", np.where(mask, facies, np.nan), "tab20", -0.5, FACIES_CLASSES - 0.5),
        ("depositional", np.where(mask, dep, np.nan), "tab10", -0.5, DEPOSITIONAL_CLASSES - 0.5),
        ("porosity", np.where(mask, poro, np.nan), "turbo", POROSITY_RANGE[0], POROSITY_RANGE[1]),
        ("log10(k)", np.where(mask, logk, np.nan), "magma", LOGPERM_RANGE[0], LOGPERM_RANGE[1]),
        ("RGT", np.where(mask, rgt, np.nan), "turbo", 0.0, 1.0),
    ]


def downsample(image: np.ndarray, max_size: int) -> np.ndarray:
    arr = np.asarray(image, dtype=np.float32)
    if arr.shape[0] > max_size or arr.shape[1] > max_size:
        step0 = max(1, int(np.ceil(arr.shape[0] / max_size)))
        step1 = max(1, int(np.ceil(arr.shape[1] / max_size)))
        arr = arr[::step0, ::step1]
    return arr


def layer_facecolors(image: np.ndarray, cmap_name: str, vmin: float, vmax: float, max_size: int):
    arr = downsample(image, max_size)
    mask = ~np.isfinite(arr)
    arr_ma = np.ma.masked_array(arr, mask=mask)
    cmap = plt.get_cmap(cmap_name).copy()
    cmap.set_bad("white")
    colors = cmap(Normalize(vmin=vmin, vmax=vmax)(arr_ma.filled(np.nan)))
    colors[mask] = [1, 1, 1, 1]
    h, w = arr.shape
    xx = np.linspace(0.0, 2.25, w)
    yy = np.linspace(0.0, 1.0, h)
    return np.meshgrid(xx, yy), colors


def plot_stack(
    out_path: Path,
    layers: list[tuple[str, np.ndarray, str, float, float]],
    title: str,
    subtitle: str,
    max_stack_size: int,
    stack_gap: float,
    dpi: int,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(10.8, 7.3), dpi=dpi, facecolor="white")
    ax = fig.add_axes([0.12, 0.06, 0.84, 0.88], projection="3d")
    ax.view_init(elev=20, azim=-58)
    ax.set_proj_type("persp")
    ax.set_axis_off()
    ax.set_box_aspect((2.45, 1.05, 2.25))
    ax.text2D(
        0.56,
        0.965,
        title,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=12,
        weight="bold",
        color="#152235",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.84, pad=1.5),
    )
    ax.text2D(
        0.56,
        0.915,
        subtitle,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=8.6,
        color="#34465e",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.84, pad=1.5),
    )
    n = len(layers)
    for i, (label, image, cmap_name, vmin, vmax) in enumerate(layers):
        (x, y), colors = layer_facecolors(image, cmap_name, vmin, vmax, max_stack_size)
        z_value = (n - i) * stack_gap
        z = np.full_like(x, z_value, dtype=np.float32)
        ax.plot_surface(x, y, z, facecolors=colors, rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False)
        ax.plot([0, 2.25, 2.25, 0, 0], [0, 0, 1.0, 1.0, 0], [z_value] * 5, color="#333333", linewidth=0.55, alpha=0.85)
        ax.text(0.02, 0.50, z_value, label, ha="right", va="center", fontsize=8.2, color="#26384d")
    ax.set_xlim(-0.95, 2.48)
    ax.set_ylim(-0.05, 1.35)
    ax.set_zlim(0.0, (n + 1.5) * stack_gap)
    for suffix in ["png", "pdf", "svg"]:
        fig.savefig(out_path.with_suffix(f".{suffix}"), dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[done] wrote {out_path.with_suffix('.png')}")


def masked_cmap(name: str) -> matplotlib.colors.Colormap:
    cmap = plt.get_cmap(name).copy()
    cmap.set_bad("white")
    return cmap


def plot_flat(out_path: Path, layers: list[tuple[str, np.ndarray, str, float, float]], title: str, dpi: int) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(layers), figsize=(3.25 * len(layers), 2.7), dpi=dpi, constrained_layout=True)
    fig.patch.set_facecolor("white")
    for ax, (label, image, cmap_name, vmin, vmax) in zip(axes, layers):
        ax.imshow(
            np.ma.masked_invalid(np.asarray(image, dtype=np.float32)),
            origin="upper",
            aspect="auto",
            interpolation="nearest",
            cmap=masked_cmap(cmap_name),
            vmin=vmin,
            vmax=vmax,
        )
        ax.set_title(label, fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(title, fontsize=11)
    for suffix in ["png", "pdf", "svg"]:
        fig.savefig(out_path.with_suffix(f".{suffix}"), dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[done] wrote {out_path.with_suffix('.png')}")


def main() -> int:
    args = parse_args()
    setup_fonts()
    sample_ids = parse_ints(args.sample_ids)
    t_values = parse_ints(args.time_steps)
    alpha_bars = cosine_alpha_bars(args.timesteps) if args.schedule == "cosine" else linear_alpha_bars(args.timesteps)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for sample_id in sample_ids:
        sample_dir = args.training_root / str(sample_id)
        section = load_npz(sample_dir / "section.npz")
        x0, mask = build_target_tensor(section)
        rng = np.random.default_rng(args.seed + sample_id)
        noise = rng.standard_normal(x0.shape).astype(np.float32)
        for t in t_values:
            t_clamped = max(0, min(int(t), len(alpha_bars) - 1))
            xt = q_sample(x0, float(alpha_bars[t_clamped]), noise)
            layers = decode_noisy_target(xt, mask)
            title = f"Noising target tensor x_t, t={t_clamped}"
            subtitle = "26 diffused target channels: 15 lithofacies + 8 depositional + porosity + log10(k) + RGT"
            base = args.out_dir / f"{sample_id:04d}_noising_target_tensor_t{t_clamped:04d}"
            plot_stack(base, layers, title, subtitle, args.max_stack_size, args.stack_gap, args.dpi)
            if args.save_flat_panel:
                plot_flat(base.with_name(base.name + "_flat"), layers, f"{sample_title(sample_dir)} | {title}", args.dpi)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
