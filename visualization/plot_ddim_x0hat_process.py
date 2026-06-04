#!/usr/bin/env python3
"""Visualize predicted x0_hat at selected DDIM reverse-sampling timesteps.

This is different from forward noising.  Forward noising plots q(x_t | x_0)
created from the true target tensor.  This script runs the trained diffusion
model through the actual DDIM reverse chain and plots the model output
hat{x}_0 = G_theta(x_t, condition, t) at selected timesteps.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import torch
from torch.utils.data import DataLoader

from diffusion_training_core import (
    ConditionalUNet,
    DataConfig,
    GaussianDiffusion,
    SectionPropertyDataset,
    decode_prediction,
)

CHINESE_FONT = Path("/home/huanghe/.fonts/NotoSansSC-Regular.otf")


def setup_fonts() -> None:
    if CHINESE_FONT.is_file():
        font_manager.fontManager.addfont(str(CHINESE_FONT))
        plt.rcParams["font.sans-serif"] = ["Noto Sans SC", "DejaVu Sans"]
    else:
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


PROPERTY_ZH = {
    "facies": "岩相",
    "depositional": "沉积相",
    "porosity": "孔隙度",
    "logperm": "log10(k) 渗透率",
    "rgt": "RGT",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("output/diffusion_runs/raw_java_x6_16_masked_seismic_dep_wells_x0_cosine_v1/best.pt"),
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("output/training_dataset_raw_java_sections_x6_16_masked_v2"),
    )
    parser.add_argument("--sample-id", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("output/ddim_x0hat_process_figures"))
    parser.add_argument("--ddim-steps", type=int, default=50)
    parser.add_argument(
        "--times",
        default="999,750,500,200,50,0",
        help="Requested timesteps to show if --save-at-steps is empty. The nearest actual DDIM step is used.",
    )
    parser.add_argument(
        "--save-at-steps",
        default="0,5,15,30,49",
        help="Comma-separated DDIM step indices to capture. Empty string means use --times instead.",
    )
    parser.add_argument("--seed", type=int, default=20260504)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--clip-x0", type=float, default=None)
    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument("--formats", default="png,pdf,svg")
    parser.add_argument("--no-colorbars", action="store_true")
    parser.add_argument(
        "--property",
        choices=["facies", "depositional", "porosity", "logperm", "rgt"],
        default="porosity",
        help="Property shown in the 2-row xt / x0_pred evolution figure.",
    )
    parser.add_argument(
        "--no-delta",
        action="store_true",
        help="Do not save the auxiliary x0_hat change/difference-to-final figure.",
    )
    return parser.parse_args()


def masked_cmap(name: str):
    cmap = plt.get_cmap(name).copy()
    cmap.set_bad("white")
    return cmap


def to_numpy(x: torch.Tensor) -> np.ndarray:
    return x.detach().cpu().numpy()


def select_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")
    return torch.device(name)


def parse_times(text: str) -> list[int]:
    values = [int(x.strip()) for x in text.split(",") if x.strip()]
    if not values:
        raise ValueError("--times must contain at least one integer timestep")
    return values


def parse_step_indices(text: str, max_steps: int) -> list[int]:
    values = [int(x.strip()) for x in text.split(",") if x.strip()]
    out: list[int] = []
    for value in values:
        value = max(0, min(int(value), max_steps - 1))
        if value not in out:
            out.append(value)
    return out


def actual_ddim_times(timesteps: int, ddim_steps: int) -> np.ndarray:
    return np.linspace(timesteps - 1, 0, ddim_steps, dtype=np.int64)


def requested_to_indices(times: np.ndarray, requested: list[int]) -> list[int]:
    indices: list[int] = []
    for t in requested:
        idx = int(np.argmin(np.abs(times.astype(np.int64) - int(t))))
        if idx not in indices:
            indices.append(idx)
    return indices


def load_model_and_sample(args: argparse.Namespace):
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    ckpt_args = ckpt.get("args", {})
    cfg = DataConfig.from_dict(ckpt.get("data_config", {}))
    cfg.data_root = str(args.data_root)
    device = select_device(args.device)

    model = ConditionalUNet(
        target_channels=cfg.target_channels,
        cond_channels=cfg.condition_channels,
        base_channels=int(ckpt_args.get("base_channels", 64)),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    if "ema" in ckpt and "shadow" in ckpt["ema"]:
        state = model.state_dict()
        for name, value in ckpt["ema"]["shadow"].items():
            if name in state:
                state[name].copy_(value.to(device))
        model.load_state_dict(state)
    model.eval()

    diffusion = GaussianDiffusion(
        timesteps=int(ckpt_args.get("timesteps", 1000)),
        schedule=str(ckpt_args.get("schedule", "linear")),
    ).to(device)
    prediction_type = str(ckpt_args.get("prediction_type", "eps"))
    clip_x0 = float(args.clip_x0 if args.clip_x0 is not None else ckpt_args.get("clip_x0", 1.0))

    dataset = SectionPropertyDataset([args.sample_id], cfg, augment=False)
    batch = next(iter(DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)))
    return cfg, model, diffusion, batch, device, prediction_type, clip_x0


@torch.no_grad()
def capture_ddim_intermediates(
    model: ConditionalUNet,
    diffusion: GaussianDiffusion,
    batch: dict[str, torch.Tensor],
    device: torch.device,
    prediction_type: str,
    clip_x0: float,
    ddim_steps: int,
    capture_indices: list[int],
    seed: int,
) -> list[dict[str, torch.Tensor | int]]:
    if prediction_type != "x0":
        raise ValueError(
            "This intermediate sampler is for x0-prediction checkpoints. "
            f"The checkpoint reports prediction_type={prediction_type!r}."
        )
    cond = batch["cond"].to(device)
    shape = tuple(batch["target"].shape)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    _, intermediates = diffusion.ddim_sample_x0(
        model,
        cond,
        shape=shape,
        steps=ddim_steps,
        x0_clip=clip_x0,
        save_intermediate=True,
        save_at_steps=capture_indices,
    )
    return intermediates


def decode_tensor(x: torch.Tensor, mask: np.ndarray, cfg: DataConfig, clamp_for_display: bool = True) -> dict[str, np.ndarray]:
    if clamp_for_display:
        x = x.clamp(-1.0, 1.0)
    pred = decode_prediction(x, cfg)
    dep = pred.get("depositional_facies", torch.full_like(pred["facies"], -1))
    maps = {
        "facies": to_numpy(pred["facies"][0]).astype(np.float32),
        "depositional": to_numpy(dep[0]).astype(np.float32),
        "porosity": to_numpy(pred["porosity"][0]).astype(np.float32),
        "logperm": to_numpy(pred["logperm"][0]).astype(np.float32),
        "rgt": to_numpy(pred.get("rgt", torch.zeros_like(pred["porosity"]))[0]).astype(np.float32),
    }
    return {key: np.where(mask, value, np.nan) for key, value in maps.items()}


def property_style(name: str, cfg: DataConfig) -> tuple[str, str, float, float]:
    if name == "facies":
        return "岩相", "tab20", 0.0, float(cfg.facies_classes - 1)
    if name == "depositional":
        return "沉积相", "tab10", 0.0, float(cfg.depositional_classes - 1)
    if name == "porosity":
        return "孔隙度", "turbo", 0.04, 0.32
    if name == "logperm":
        return "log10(k) 渗透率", "magma", cfg.logperm_min, cfg.logperm_max
    if name == "rgt":
        return "RGT", "turbo", 0.0, 1.0
    raise ValueError(name)


def image_panel(
    ax: plt.Axes,
    image: np.ndarray,
    title: str,
    cmap: str,
    vmin: float,
    vmax: float,
):
    im = ax.imshow(
        np.ma.masked_invalid(np.asarray(image, dtype=np.float32)),
        origin="upper",
        aspect="auto",
        interpolation="nearest",
        cmap=masked_cmap(cmap),
        vmin=vmin,
        vmax=vmax,
    )
    ax.set_title(title, fontsize=8.2, pad=2)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_facecolor("white")
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)
    return im


def plot_x0hat_grid(
    args: argparse.Namespace,
    cfg: DataConfig,
    batch: dict[str, torch.Tensor],
    captures: list[dict[str, torch.Tensor | int]],
    prediction_type: str,
) -> list[Path]:
    mask = to_numpy(batch["mask"][0, 0]).astype(bool)
    decoded = [
        (int(c["t"]), decode_tensor(c["x0_pred"], mask, cfg, clamp_for_display=True))  # type: ignore[arg-type]
        for c in captures
    ]
    rows = [
        ("岩相 $\\hat{x}_0$", "facies", "tab20", 0.0, float(cfg.facies_classes - 1)),
        ("沉积相 $\\hat{x}_0$", "depositional", "tab10", 0.0, float(cfg.depositional_classes - 1)),
        ("孔隙度 $\\hat{x}_0$", "porosity", "turbo", 0.04, 0.32),
        ("log10(k) 渗透率 $\\hat{x}_0$", "logperm", "magma", cfg.logperm_min, cfg.logperm_max),
        ("RGT $\\hat{x}_0$", "rgt", "turbo", 0.0, 1.0),
    ]
    nrows = len(rows)
    ncols = len(decoded)
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.85 * ncols, 1.52 * nrows), dpi=args.dpi, constrained_layout=True)
    if ncols == 1:
        axes = axes[:, None]
    fig.patch.set_facecolor("white")

    for r, (row_title, key, cmap, vmin, vmax) in enumerate(rows):
        axes[r, 0].set_ylabel(row_title, fontsize=8.8, weight="bold")
        last_im = None
        for c, (t, maps) in enumerate(decoded):
            last_im = image_panel(axes[r, c], maps[key], f"t={t}", cmap, vmin, vmax)
        if not args.no_colorbars and last_im is not None:
            cbar = fig.colorbar(last_im, ax=axes[r, -1], fraction=0.046, pad=0.012)
            cbar.ax.tick_params(labelsize=7, length=2)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    formats = [fmt.strip().lower() for fmt in args.formats.split(",") if fmt.strip()]
    saved = []
    for fmt in formats:
        out_path = args.out_dir / f"{args.sample_id:04d}_ddim_x0hat_process.{fmt}"
        fig.savefig(out_path, dpi=args.dpi, bbox_inches="tight", facecolor="white")
        saved.append(out_path)
    plt.close(fig)
    return saved


def plot_delta_to_final_grid(
    args: argparse.Namespace,
    cfg: DataConfig,
    batch: dict[str, torch.Tensor],
    captures: list[dict[str, torch.Tensor | int]],
) -> list[Path]:
    mask = to_numpy(batch["mask"][0, 0]).astype(bool)
    decoded = [
        (int(c["t"]), decode_tensor(c["x0_pred"], mask, cfg, clamp_for_display=True))  # type: ignore[arg-type]
        for c in captures
    ]
    ref_t, ref = decoded[-1]
    rows = [
        ("岩相变化", "facies", "Reds", 0.0, 1.0, "change"),
        ("沉积相变化", "depositional", "Reds", 0.0, 1.0, "change"),
        ("孔隙度 - 终值", "porosity", "coolwarm", -0.08, 0.08, "diff"),
        ("log10(k) 渗透率 - 终值", "logperm", "coolwarm", -1.0, 1.0, "diff"),
        ("RGT - 终值", "rgt", "coolwarm", -0.15, 0.15, "diff"),
    ]
    nrows = len(rows)
    ncols = len(decoded)
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.85 * ncols, 1.52 * nrows), dpi=args.dpi, constrained_layout=True)
    if ncols == 1:
        axes = axes[:, None]
    fig.patch.set_facecolor("white")

    for r, (row_title, key, cmap, vmin, vmax, mode) in enumerate(rows):
        axes[r, 0].set_ylabel(row_title, fontsize=8.8, weight="bold")
        last_im = None
        for c, (t, maps) in enumerate(decoded):
            if mode == "change":
                image = np.where(mask, (maps[key] != ref[key]).astype(np.float32), np.nan)
            else:
                image = np.where(mask, maps[key] - ref[key], np.nan)
            last_im = image_panel(axes[r, c], image, f"t={t}", cmap, vmin, vmax)
        if not args.no_colorbars and last_im is not None:
            cbar = fig.colorbar(last_im, ax=axes[r, -1], fraction=0.046, pad=0.012)
            cbar.ax.tick_params(labelsize=7, length=2)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    formats = [fmt.strip().lower() for fmt in args.formats.split(",") if fmt.strip()]
    saved = []
    for fmt in formats:
        out_path = args.out_dir / f"{args.sample_id:04d}_ddim_x0hat_delta_to_final.{fmt}"
        fig.savefig(out_path, dpi=args.dpi, bbox_inches="tight", facecolor="white")
        saved.append(out_path)
    plt.close(fig)
    return saved


def plot_xt_x0_two_row_grid(
    args: argparse.Namespace,
    cfg: DataConfig,
    batch: dict[str, torch.Tensor],
    captures: list[dict[str, torch.Tensor | int]],
) -> list[Path]:
    mask = to_numpy(batch["mask"][0, 0]).astype(bool)
    prop_title, cmap, vmin, vmax = property_style(args.property, cfg)
    xt_maps = [
        (
            int(c["step"]),
            int(c["t"]),
            decode_tensor(c["xt"], mask, cfg, clamp_for_display=True)[args.property],  # type: ignore[arg-type]
        )
        for c in captures
    ]
    x0_maps = [
        (
            int(c["step"]),
            int(c["t"]),
            decode_tensor(c["x0_pred"], mask, cfg, clamp_for_display=True)[args.property],  # type: ignore[arg-type]
        )
        for c in captures
    ]
    ncols = len(captures)
    fig, axes = plt.subplots(2, ncols, figsize=(3.05 * ncols, 4.1), dpi=args.dpi, constrained_layout=True)
    if ncols == 1:
        axes = axes[:, None]
    fig.patch.set_facecolor("white")

    last_im = None
    for c, (step_idx, t, image) in enumerate(xt_maps):
        last_im = image_panel(axes[0, c], image, f"步={step_idx}, t={t}", cmap, vmin, vmax)
    for c, (step_idx, t, image) in enumerate(x0_maps):
        last_im = image_panel(axes[1, c], image, f"步={step_idx}, t={t}", cmap, vmin, vmax)
    axes[0, 0].set_ylabel(f"$x_t$ 解码\n{prop_title}", fontsize=9, weight="bold")
    axes[1, 0].set_ylabel(f"$\\hat{{x}}_0$ 预测\n{prop_title}", fontsize=9, weight="bold")
    if not args.no_colorbars and last_im is not None:
        cbar = fig.colorbar(last_im, ax=axes[:, -1], fraction=0.046, pad=0.012)
        cbar.ax.tick_params(labelsize=7, length=2)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    formats = [fmt.strip().lower() for fmt in args.formats.split(",") if fmt.strip()]
    saved = []
    for fmt in formats:
        out_path = args.out_dir / f"{args.sample_id:04d}_ddim_xt_x0pred_{args.property}.{fmt}"
        fig.savefig(out_path, dpi=args.dpi, bbox_inches="tight", facecolor="white")
        saved.append(out_path)
    plt.close(fig)
    return saved


def main() -> int:
    args = parse_args()
    setup_fonts()
    cfg, model, diffusion, batch, device, prediction_type, clip_x0 = load_model_and_sample(args)
    times = actual_ddim_times(diffusion.timesteps, args.ddim_steps)
    if args.save_at_steps.strip():
        indices = parse_step_indices(args.save_at_steps, args.ddim_steps)
    else:
        indices = requested_to_indices(times, parse_times(args.times))
    captures = capture_ddim_intermediates(
        model=model,
        diffusion=diffusion,
        batch=batch,
        device=device,
        prediction_type=prediction_type,
        clip_x0=clip_x0,
        ddim_steps=args.ddim_steps,
        capture_indices=indices,
        seed=args.seed,
    )
    saved = plot_xt_x0_two_row_grid(args, cfg, batch, captures)
    saved.extend(plot_x0hat_grid(args, cfg, batch, captures, prediction_type))
    if not args.no_delta:
        saved.extend(plot_delta_to_final_grid(args, cfg, batch, captures))
    print(f"[done] saved {len(saved)} files to {args.out_dir}")
    for path in saved:
        print(f"  {path}")
    if args.save_at_steps.strip():
        print("[info] plotted DDIM step indices:", ", ".join(str(i) for i in indices))
    else:
        print("[info] requested times are snapped to the nearest actual DDIM reverse step.")
    print("[info] actual plotted timesteps:", ", ".join(str(int(c["t"])) for c in captures))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
