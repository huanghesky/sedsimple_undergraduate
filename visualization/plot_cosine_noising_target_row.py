#!/usr/bin/env python3
"""Plot target tensor noising with a cosine diffusion schedule from left to right."""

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
import numpy as np


FACIES_CLASSES = 15
DEPOSITIONAL_CLASSES = 8
POROSITY_MAX = 0.45
POROSITY_RANGE = (0.04, 0.32)
LOGPERM_RANGE = (-3.0, 3.0)
CHINESE_FONT = Path("/home/huanghe/.fonts/NotoSansSC-Regular.otf")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--training-root",
        type=Path,
        default=Path("output/training_dataset_raw_java_sections_x6_16_masked_v2"),
        help="Training dataset root containing numbered sample folders.",
    )
    parser.add_argument("--sample-id", type=int, default=437)
    parser.add_argument(
        "--time-steps",
        default="50,150,300,500,700,900,999",
        help="Comma-separated diffusion steps shown after the clean x0 column.",
    )
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260513)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument("--title-language", choices=["zh", "en"], default="zh")
    parser.add_argument("--hide-colorbars", action="store_true")
    parser.add_argument("--column-width", type=float, default=3.25, help="Figure width allocated to each time-step column.")
    parser.add_argument("--row-height", type=float, default=2.15, help="Figure height allocated to each target row.")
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


def parse_ints(text: str) -> list[int]:
    vals = [int(item.strip()) for item in text.split(",") if item.strip()]
    if not vals:
        raise ValueError("time-steps cannot be empty")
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


def normalize_porosity(phi: np.ndarray) -> np.ndarray:
    return np.clip(np.nan_to_num(phi, nan=0.0) / POROSITY_MAX, 0.0, 1.0).astype(np.float32)


def normalize_logperm(perm_md: np.ndarray) -> np.ndarray:
    logk = np.full_like(perm_md, LOGPERM_RANGE[0], dtype=np.float32)
    ok = np.isfinite(perm_md) & (perm_md > 0.0)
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


def q_sample(x0: np.ndarray, alpha_bar: float, noise: np.ndarray) -> np.ndarray:
    return math.sqrt(float(alpha_bar)) * x0 + math.sqrt(float(max(1.0 - alpha_bar, 0.0))) * noise


def decode_rows(x: np.ndarray, valid_mask: np.ndarray, language: str) -> list[dict[str, Any]]:
    x01 = np.clip(from_minus1_1(x), 0.0, 1.0)
    dep_start = FACIES_CLASSES
    dep_stop = dep_start + DEPOSITIONAL_CLASSES

    facies = np.argmax(x[:FACIES_CLASSES], axis=0).astype(np.float32)
    depositional = np.argmax(x[dep_start:dep_stop], axis=0).astype(np.float32)
    porosity = x01[dep_stop] * POROSITY_MAX
    logperm = x01[dep_stop + 1] * (LOGPERM_RANGE[1] - LOGPERM_RANGE[0]) + LOGPERM_RANGE[0]
    rgt = x01[dep_stop + 2]

    labels_zh = ["岩相", "沉积相", "孔隙度", "log10(k) 渗透率", "RGT"]
    labels_en = ["Lithofacies", "Depositional facies", "Porosity", "log10(k)", "RGT"]
    labels = labels_zh if language == "zh" else labels_en
    return [
        {"label": labels[0], "image": np.where(valid_mask, facies, np.nan), "cmap": "tab20", "vmin": -0.5, "vmax": 14.5},
        {"label": labels[1], "image": np.where(valid_mask, depositional, np.nan), "cmap": "tab10", "vmin": -0.5, "vmax": 7.5},
        {"label": labels[2], "image": np.where(valid_mask, porosity, np.nan), "cmap": "turbo", "vmin": POROSITY_RANGE[0], "vmax": POROSITY_RANGE[1]},
        {"label": labels[3], "image": np.where(valid_mask, logperm, np.nan), "cmap": "magma", "vmin": LOGPERM_RANGE[0], "vmax": LOGPERM_RANGE[1]},
        {"label": labels[4], "image": np.where(valid_mask, rgt, np.nan), "cmap": "turbo", "vmin": 0.0, "vmax": 1.0},
    ]


def masked_cmap(name: str) -> matplotlib.colors.Colormap:
    cmap = plt.get_cmap(name).copy()
    cmap.set_bad("white")
    return cmap


def plot_noising_row(
    out_path: Path,
    sample_dir: Path,
    x0: np.ndarray,
    valid_mask: np.ndarray,
    time_steps: list[int],
    alpha_bars: np.ndarray,
    seed: int,
    dpi: int,
    language: str,
    hide_colorbars: bool,
    column_width: float,
    row_height: float,
) -> None:
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(x0.shape).astype(np.float32)

    columns: list[tuple[str, str, np.ndarray]] = []
    columns.append(("x0", "clean target" if language == "en" else "干净目标", x0))
    for t in time_steps:
        tc = max(0, min(int(t), len(alpha_bars) - 1))
        xt = q_sample(x0, float(alpha_bars[tc]), noise)
        columns.append((f"t={tc}", rf"$\bar{{\alpha}}_t$={float(alpha_bars[tc]):.3f}", xt))

    nrows = 5
    ncols = len(columns)
    fig_w = max(12.0, column_width * ncols)
    fig_h = max(8.8, row_height * nrows)
    fig, axes = plt.subplots(nrows, ncols, figsize=(fig_w, fig_h), dpi=dpi, constrained_layout=True)
    fig.patch.set_facecolor("white")

    row_defs = [decode_rows(columns[0][2], valid_mask, language)[i] for i in range(nrows)]
    images_by_col = [decode_rows(col[2], valid_mask, language) for col in columns]

    for c, (main_title, sub_title, _xt) in enumerate(columns):
        axes[0, c].set_title(f"{main_title}\n{sub_title}", fontsize=9.5, pad=4)
        for r in range(nrows):
            row = images_by_col[c][r]
            ax = axes[r, c]
            im = ax.imshow(
                np.ma.masked_invalid(row["image"]),
                origin="upper",
                aspect="auto",
                interpolation="nearest",
                cmap=masked_cmap(row["cmap"]),
                vmin=row["vmin"],
                vmax=row["vmax"],
            )
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_linewidth(0.45)
                spine.set_color("#bdbdbd")
            if c == 0:
                ax.set_ylabel(row_defs[r]["label"], fontsize=10, rotation=0, labelpad=42, ha="right", va="center")
            if (not hide_colorbars) and c == ncols - 1:
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ["png", "pdf", "svg"]:
        fig.savefig(out_path.with_suffix(f".{suffix}"), dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[done] wrote {out_path.with_suffix('.png')}")


def main() -> int:
    args = parse_args()
    setup_fonts()
    sample_dir = args.training_root / str(args.sample_id)
    section = load_npz(sample_dir / "section.npz")
    x0, valid_mask = build_target_tensor(section)
    alpha_bars = cosine_alpha_bars(args.timesteps)
    time_steps = parse_ints(args.time_steps)
    out_dir = args.out_dir if args.out_dir is not None else args.training_root / "_cosine_noising_target_rows"
    out_path = out_dir / f"{args.sample_id:04d}_target_cosine_noising_row"
    plot_noising_row(
        out_path=out_path,
        sample_dir=sample_dir,
        x0=x0,
        valid_mask=valid_mask,
        time_steps=time_steps,
        alpha_bars=alpha_bars,
        seed=args.seed + args.sample_id,
        dpi=args.dpi,
        language=args.title_language,
        hide_colorbars=args.hide_colorbars,
        column_width=args.column_width,
        row_height=args.row_height,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
