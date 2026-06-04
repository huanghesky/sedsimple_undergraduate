#!/usr/bin/env python3
"""Plot compact 3x4 eval panels for SedSimple completion predictions.

Layout:
  row 1: seismic | well lithofacies + mask | well porosity + mask | well log10(k) + mask
  row 2: lithofacies true | depositional true | porosity true | log10(k) true
  row 3: lithofacies pred | depositional pred | porosity pred | log10(k) pred

The script reads the compressed prediction files saved by
51_eval_conditional_diffusion.py, 53_eval_jit_sedsimple.py, or
69_eval_vit_sedsimple.py.  It does not rerun model inference.
"""

from __future__ import annotations

import argparse
from pathlib import Path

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
    parser.add_argument("--eval-dir", type=Path, required=True, help="Eval folder containing predictions/*.npz.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Default: eval-dir/three_row_panels.")
    parser.add_argument("--sample-count", type=int, default=24, help="Number of prediction files to plot.")
    parser.add_argument(
        "--sample-ids",
        default="",
        help="Optional comma-separated sample ids. If set, overrides the first --sample-count files.",
    )
    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument("--formats", default="png,pdf", help="Comma-separated output formats, e.g. png or png,pdf.")
    parser.add_argument("--no-colorbars", action="store_true", help="Suppress per-panel colorbars.")
    return parser.parse_args()


def blank_cmap(name: str):
    cmap = plt.get_cmap(name).copy()
    cmap.set_bad("white")
    return cmap


def finite_symmetric_limit(arr: np.ndarray, mask: np.ndarray | None = None, percentile: float = 99.0) -> float:
    valid = np.isfinite(arr)
    if mask is not None:
        valid &= mask.astype(bool)
    if not np.any(valid):
        return 1.0
    value = float(np.nanpercentile(np.abs(arr[valid]), percentile))
    return value if np.isfinite(value) and value > 1e-6 else 1.0


def masked(data: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return np.where(mask.astype(bool), data, np.nan)


def sparse(data: np.ndarray, obs_mask: np.ndarray | None) -> np.ndarray:
    if obs_mask is None:
        return np.full_like(data, np.nan, dtype=np.float32)
    return np.where(obs_mask.astype(bool), data, np.nan).astype(np.float32)


def add_colorbar(fig, ax, im, ticks=None) -> None:
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.012)
    if ticks is not None:
        cbar.set_ticks(ticks)
    cbar.ax.tick_params(labelsize=7, length=2)


def plot_image(
    fig,
    ax,
    image: np.ndarray,
    title: str,
    cmap: str,
    vmin: float | None = None,
    vmax: float | None = None,
    norm=None,
    ticks=None,
    colorbar: bool = True,
) -> None:
    kwargs = {
        "cmap": blank_cmap(cmap),
        "origin": "upper",
        "aspect": "auto",
        "interpolation": "nearest",
    }
    if norm is not None:
        kwargs["norm"] = norm
    else:
        kwargs["vmin"] = vmin
        kwargs["vmax"] = vmax
    im = ax.imshow(image, **kwargs)
    ax.set_title(title, fontsize=9, pad=4)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_facecolor("white")
    for spine in ax.spines.values():
        spine.set_linewidth(0.7)
        spine.set_color("#333333")
    if colorbar:
        add_colorbar(fig, ax, im, ticks=ticks)


def load_prediction(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def prediction_files(eval_dir: Path, sample_count: int, sample_ids: str) -> list[Path]:
    pred_dir = eval_dir / "predictions"
    if not pred_dir.is_dir():
        raise FileNotFoundError(f"Cannot find prediction folder: {pred_dir}")
    if sample_ids.strip():
        ids = [int(x.strip()) for x in sample_ids.split(",") if x.strip()]
        files = []
        for sid in ids:
            direct = pred_dir / f"{sid:05d}.npz"
            alt = pred_dir / f"{sid}.npz"
            if direct.is_file():
                files.append(direct)
            elif alt.is_file():
                files.append(alt)
            else:
                raise FileNotFoundError(f"Cannot find prediction npz for sample id {sid} under {pred_dir}")
        return files
    return sorted(pred_dir.glob("*.npz"))[:sample_count]


def sample_id_from_data(path: Path, data: dict[str, np.ndarray]) -> int:
    if "sample_id" in data:
        return int(np.asarray(data["sample_id"]).reshape(-1)[0])
    return int(path.stem)


def make_panel(path: Path, data: dict[str, np.ndarray], out_dir: Path, formats: list[str], dpi: int, colorbars: bool) -> list[Path]:
    required = [
        "mask",
        "seismic",
        "facies_true",
        "facies_pred",
        "porosity_true",
        "porosity_pred",
        "logperm_true",
        "logperm_pred",
    ]
    missing = [key for key in required if key not in data]
    if missing:
        raise KeyError(f"{path} is missing keys: {missing}")

    mask = data["mask"].astype(bool)
    seismic = masked(data["seismic"].astype(np.float32), mask)
    seismic_lim = finite_symmetric_limit(data["seismic"].astype(np.float32), mask)

    fac_true = masked(data["facies_true"].astype(np.float32), mask)
    fac_pred = masked(data["facies_pred"].astype(np.float32), mask)
    dep_true = masked(data["depositional_true"].astype(np.float32), mask) if "depositional_true" in data else np.full_like(fac_true, np.nan)
    dep_pred = masked(data["depositional_pred"].astype(np.float32), mask) if "depositional_pred" in data else np.full_like(fac_true, np.nan)
    poro_true = masked(data["porosity_true"].astype(np.float32), mask)
    poro_pred = masked(data["porosity_pred"].astype(np.float32), mask)
    logk_true = masked(data["logperm_true"].astype(np.float32), mask)
    logk_pred = masked(data["logperm_pred"].astype(np.float32), mask)

    well_facies = sparse(data.get("well_facies", np.zeros_like(mask, dtype=np.float32)), data.get("well_facies_mask"))
    well_poro = sparse(data.get("well_porosity", np.zeros_like(mask, dtype=np.float32)), data.get("well_porosity_mask"))
    well_logk = sparse(data.get("well_logperm", np.zeros_like(mask, dtype=np.float32)), data.get("well_logperm_mask"))

    sid = sample_id_from_data(path, data)
    fig, axes = plt.subplots(3, 4, figsize=(14.8, 8.1), constrained_layout=True)
    fig.patch.set_facecolor("white")

    panels = [
        (0, 0, seismic, "输入：地震剖面", "gray", -seismic_lim, seismic_lim, None, None),
        (0, 1, well_facies, "输入：井岩相 + 掩膜", "tab20", 0.0, 14.0, None, None),
        (0, 2, well_poro, "输入：井孔隙度 + 掩膜", "turbo", 0.04, 0.32, None, None),
        (0, 3, well_logk, "输入：井 log10(k) + 掩膜", "magma", -3.0, 3.0, None, None),
        (1, 0, fac_true, "真实：岩相", "tab20", 0.0, 14.0, None, None),
        (1, 1, dep_true, "真实：沉积相", "tab10", 0.0, 7.0, None, None),
        (1, 2, poro_true, "真实：孔隙度", "turbo", 0.04, 0.32, None, None),
        (1, 3, logk_true, "真实：log10(k)", "magma", -3.0, 3.0, None, None),
        (2, 0, fac_pred, "预测：岩相", "tab20", 0.0, 14.0, None, None),
        (2, 1, dep_pred, "预测：沉积相", "tab10", 0.0, 7.0, None, None),
        (2, 2, poro_pred, "预测：孔隙度", "turbo", 0.04, 0.32, None, None),
        (2, 3, logk_pred, "预测：log10(k)", "magma", -3.0, 3.0, None, None),
    ]

    for r, c, image, title, cmap, vmin, vmax, norm, ticks in panels:
        plot_image(
            fig,
            axes[r, c],
            image,
            title,
            cmap,
            vmin=vmin,
            vmax=vmax,
            norm=norm,
            ticks=ticks,
            colorbar=colorbars,
        )

    row_labels = ["条件 c", "真实 x", "预测 $\\hat{x}$"]
    for r, label in enumerate(row_labels):
        axes[r, 0].set_ylabel(label, fontsize=10, fontweight="bold")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_paths = []
    for fmt in formats:
        fmt = fmt.strip().lower()
        if not fmt:
            continue
        out_path = out_dir / f"{sid:05d}_eval_three_row_panel.{fmt}"
        fig.savefig(out_path, dpi=dpi, facecolor="white")
        out_paths.append(out_path)
    plt.close(fig)
    return out_paths


def main() -> int:
    args = parse_args()
    setup_fonts()
    out_dir = args.out_dir or args.eval_dir / "three_row_panels"
    formats = [x.strip() for x in args.formats.split(",") if x.strip()]
    files = prediction_files(args.eval_dir, args.sample_count, args.sample_ids)
    if not files:
        raise FileNotFoundError(f"No prediction npz files found under {args.eval_dir / 'predictions'}")
    saved = []
    for path in files:
        data = load_prediction(path)
        saved.extend(make_panel(path, data, out_dir, formats, args.dpi, colorbars=not args.no_colorbars))
    print(f"[done] panels={len(files)} outputs={out_dir}")
    for path in saved[:8]:
        print(f"  {path}")
    if len(saved) > 8:
        print(f"  ... {len(saved) - 8} more")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
