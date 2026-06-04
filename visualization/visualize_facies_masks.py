#!/usr/bin/env python3
"""Visualize facies-mask dataset samples and evaluation predictions."""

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


CHINESE_FONT = Path("/home/huanghe/.fonts/NotoSansSC-Regular.otf")


def setup_fonts() -> None:
    if CHINESE_FONT.is_file():
        font_manager.fontManager.addfont(str(CHINESE_FONT))
        plt.rcParams["font.sans-serif"] = ["Noto Sans SC", "DejaVu Sans"]
    else:
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("data/facies_mask_dataset"))
    parser.add_argument("--eval-dir", type=Path, default=None, help="Optional eval folder containing predictions/*.npz.")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--sample-count", type=int, default=8)
    parser.add_argument("--sample-ids", default="", help="Comma-separated sample ids. Overrides sample-count.")
    parser.add_argument("--seismic-key", default="seismic")
    parser.add_argument("--dpi", type=int, default=180)
    return parser.parse_args()


def load_npz(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def blank_cmap(name: str):
    cmap = plt.get_cmap(name).copy()
    cmap.set_bad("white")
    return cmap


def masked(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return np.where(mask.astype(bool), arr, np.nan).astype(np.float32)


def sample_dirs(root: Path, sample_ids: str, sample_count: int) -> list[Path]:
    if sample_ids.strip():
        return [root / str(int(x.strip())) for x in sample_ids.split(",") if x.strip()]
    dirs = [p for p in root.iterdir() if p.is_dir() and p.name.isdigit()]
    return sorted(dirs, key=lambda p: int(p.name))[:sample_count]


def prediction_files(eval_dir: Path, sample_ids: str, sample_count: int) -> list[Path]:
    pred_dir = eval_dir / "predictions"
    if sample_ids.strip():
        files = []
        for item in sample_ids.split(","):
            sid = int(item.strip())
            path = pred_dir / f"{sid:05d}.npz"
            if not path.is_file():
                path = pred_dir / f"{sid}.npz"
            files.append(path)
        return files
    return sorted(pred_dir.glob("*.npz"))[:sample_count]


def add_panel(
    fig: plt.Figure,
    ax: plt.Axes,
    image: np.ndarray,
    title: str,
    cmap: str,
    vmin: float | None,
    vmax: float | None,
) -> None:
    im = ax.imshow(
        np.ma.masked_invalid(image),
        origin="upper",
        aspect="auto",
        interpolation="nearest",
        cmap=blank_cmap(cmap),
        vmin=vmin,
        vmax=vmax,
    )
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.colorbar(im, ax=ax, fraction=0.045, pad=0.01)


def save_panel_grid(path: Path, title: str, panels: list[tuple[str, np.ndarray, str, float | None, float | None]], dpi: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ncols = 3
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 3.2 * nrows), constrained_layout=True)
    if title:
        fig.suptitle(title, fontsize=12)
    axes_arr = np.atleast_1d(axes).ravel()
    for ax, (name, image, cmap, vmin, vmax) in zip(axes_arr, panels):
        add_panel(fig, ax, image, name, cmap, vmin, vmax)
    for ax in axes_arr[len(panels) :]:
        ax.axis("off")
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def plot_dataset_sample(sample_dir: Path, out_dir: Path, seismic_key: str, dpi: int) -> Path:
    section = load_npz(sample_dir / "section.npz")
    cond = load_npz(sample_dir / "conditions.npz")
    meta = load_json(sample_dir / "metadata.json")
    mask = section["label_mask"].astype(bool)
    panels: list[tuple[str, np.ndarray, str, float | None, float | None]] = []
    if seismic_key in section:
        seismic = masked(section[seismic_key].astype(np.float32), mask)
        finite = seismic[np.isfinite(seismic)]
        lim = float(np.nanpercentile(np.abs(finite), 98.0)) if finite.size else 1.0
        panels.append(("输入地震剖面", seismic.T, "gray", -lim, lim))
    panels.extend(
        [
            ("有效区域掩膜", mask.T.astype(np.float32), "gray", 0.0, 1.0),
            ("岩相条件", masked(cond["lithofacies_condition"], cond["lithofacies_mask"]).T, "tab20", -0.5, 14.5),
            ("岩相条件掩膜", cond["lithofacies_mask"].T.astype(np.float32), "gray", 0.0, 1.0),
            ("沉积相条件", masked(cond["depositional_condition"], cond["depositional_mask"]).T, "tab10", -0.5, 7.5),
            ("沉积相条件掩膜", cond["depositional_mask"].T.astype(np.float32), "gray", 0.0, 1.0),
            ("目标岩相", masked(section["lithofacies"], mask).T, "tab20", -0.5, 14.5),
            ("目标沉积相", masked(section["depositional_facies"], mask).T, "tab10", -0.5, 7.5),
            ("目标 RGT", masked(section["rgt"], mask).T, "turbo", 0.0, 1.0),
        ]
    )
    out_path = out_dir / "dataset_samples" / f"{int(sample_dir.name):05d}.png"
    save_panel_grid(out_path, "", panels, dpi)
    return out_path


def plot_prediction(path: Path, out_dir: Path, dpi: int) -> Path:
    data = load_npz(path)
    mask = data["mask"].astype(bool)
    panels: list[tuple[str, np.ndarray, str, float | None, float | None]] = []
    if "seismic" in data:
        seismic = masked(data["seismic"].astype(np.float32), mask)
        finite = seismic[np.isfinite(seismic)]
        lim = float(np.nanpercentile(np.abs(finite), 98.0)) if finite.size else 1.0
        panels.append(("地震剖面", seismic, "gray", -lim, lim))
    panels.extend(
        [
            ("岩相条件", masked(data["lithofacies_condition"], data["lithofacies_mask"]), "tab20", -0.5, 14.5),
            ("岩相掩膜", data["lithofacies_mask"].astype(np.float32), "gray", 0.0, 1.0),
            ("沉积相条件", masked(data["depositional_condition"], data["depositional_mask"]), "tab10", -0.5, 7.5),
            ("沉积相掩膜", data["depositional_mask"].astype(np.float32), "gray", 0.0, 1.0),
            ("岩相真值", masked(data["facies_true"], mask), "tab20", -0.5, 14.5),
            ("岩相预测", masked(data["facies_pred"], mask), "tab20", -0.5, 14.5),
            ("沉积相真值", masked(data["depositional_true"], mask), "tab10", -0.5, 7.5),
            ("沉积相预测", masked(data["depositional_pred"], mask), "tab10", -0.5, 7.5),
        ]
    )
    sid = int(data["sample_id"]) if "sample_id" in data else int(path.stem)
    out_path = out_dir / "eval_predictions" / f"{sid:05d}.png"
    save_panel_grid(out_path, "", panels, dpi)
    return out_path


def main() -> int:
    args = parse_args()
    setup_fonts()
    out_dir = args.out_dir or (args.eval_dir / "facies_mask_plots" if args.eval_dir else args.dataset_root / "_facies_mask_plots")
    written: list[Path] = []
    for sample_dir in sample_dirs(args.dataset_root, args.sample_ids, args.sample_count):
        written.append(plot_dataset_sample(sample_dir, out_dir, args.seismic_key, args.dpi))
    if args.eval_dir is not None:
        for pred_path in prediction_files(args.eval_dir, args.sample_ids, args.sample_count):
            written.append(plot_prediction(pred_path, out_dir, args.dpi))
    for path in written:
        print(f"[plot] {path}")
    print(f"[done] wrote {len(written)} figures under {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
