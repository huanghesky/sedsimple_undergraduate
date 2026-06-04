#!/usr/bin/env python3
"""Plot predicted hat_target_tensor / hat{x0} as stacked output channels.

The script loads a trained conditional diffusion checkpoint, predicts hat{x0}
for one or more samples, decodes the output into geological property maps, and
plots the predicted target tensor as a 3-D channel stack:

  lithofacies, depositional facies, porosity, log10(k), RGT.

It is intended for architecture/method figures where the output tensor should
be visualized as stacked channels rather than a flat multi-panel image.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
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


POROSITY_RANGE = (0.04, 0.32)
LOGPERM_RANGE = (-3.0, 3.0)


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
    parser.add_argument("--sample-ids", default="706", help="Comma-separated sample ids, e.g. 42,706,112.")
    parser.add_argument("--out-dir", type=Path, default=Path("output/hat_target_tensor_stack_figures"))
    parser.add_argument("--ddim-steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20260504)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--base-channels", type=int, default=None)
    parser.add_argument("--prediction-type", choices=["auto", "eps", "x0"], default="auto")
    parser.add_argument("--schedule", choices=["auto", "linear", "cosine"], default="auto")
    parser.add_argument("--clip-x0", type=float, default=None)
    parser.add_argument("--max-stack-size", type=int, default=110)
    parser.add_argument("--stack-gap", type=float, default=0.36)
    parser.add_argument("--dpi", type=int, default=240)
    parser.add_argument("--save-flat-panel", action="store_true", help="Also save a flat five-panel prediction figure.")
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


def parse_ids(text: str) -> list[int]:
    ids = []
    for item in text.split(","):
        item = item.strip()
        if item:
            ids.append(int(item))
    if not ids:
        raise ValueError("--sample-ids is empty")
    return ids


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
    return torch.device(name)


def load_model(args: argparse.Namespace, cfg: DataConfig, device: torch.device):
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    ckpt_args = ckpt.get("args", {})
    base_channels = args.base_channels or int(ckpt_args.get("base_channels", 64))
    prediction_type = ckpt_args.get("prediction_type", "eps") if args.prediction_type == "auto" else args.prediction_type
    schedule = ckpt_args.get("schedule", "linear") if args.schedule == "auto" else args.schedule
    timesteps = int(ckpt_args.get("timesteps", 1000))
    clip_x0 = float(args.clip_x0 if args.clip_x0 is not None else ckpt_args.get("clip_x0", 1.0))

    model = ConditionalUNet(
        target_channels=cfg.target_channels,
        cond_channels=cfg.condition_channels,
        base_channels=base_channels,
    ).to(device)
    model.load_state_dict(ckpt["model"])
    if "ema" in ckpt and "shadow" in ckpt["ema"]:
        shadow = ckpt["ema"]["shadow"]
        for name, param in model.named_parameters():
            if name in shadow:
                param.data.copy_(shadow[name].to(device))
    model.eval()
    diffusion = GaussianDiffusion(timesteps, schedule=schedule).to(device)
    return model, diffusion, prediction_type, clip_x0


@torch.no_grad()
def predict_hat_target(
    model: ConditionalUNet,
    diffusion: GaussianDiffusion,
    batch: dict[str, torch.Tensor],
    device: torch.device,
    prediction_type: str,
    clip_x0: float,
    ddim_steps: int,
    seed: int,
) -> torch.Tensor:
    cond = batch["cond"].to(device)
    shape = tuple(batch["target"].shape)
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    x = torch.randn(shape, device=device, generator=generator)
    times = np.linspace(diffusion.timesteps - 1, 0, ddim_steps, dtype=np.int64)

    for idx, t_int in enumerate(times):
        t = torch.full((shape[0],), int(t_int), device=device, dtype=torch.long)
        out = model(x, cond, t)
        if prediction_type == "x0":
            x0_pred = out.clamp(-clip_x0, clip_x0)
            a_t = diffusion.sqrt_alpha_bars[t][:, None, None, None]
            b_t = diffusion.sqrt_one_minus_alpha_bars[t][:, None, None, None]
            eps = (x - a_t * x0_pred) / torch.clamp(b_t, min=1e-8)
        else:
            eps = out
            x0_pred = diffusion.predict_x0_from_eps(x, t, eps).clamp(-clip_x0, clip_x0)

        next_t = int(times[idx + 1]) if idx + 1 < len(times) else -1
        if next_t < 0:
            x = x0_pred
        else:
            a_next = diffusion.sqrt_alpha_bars[next_t].to(device)
            b_next = diffusion.sqrt_one_minus_alpha_bars[next_t].to(device)
            x = a_next * x0_pred + b_next * eps
    return x.detach().cpu()


def to_numpy(x: torch.Tensor) -> np.ndarray:
    return x.detach().cpu().numpy()


def decoded_layers(sample: torch.Tensor, batch: dict[str, torch.Tensor], cfg: DataConfig) -> list[tuple[str, np.ndarray, str, float, float]]:
    mask = to_numpy(batch["mask"][0, 0]).astype(bool)
    pred = decode_prediction(sample, cfg)
    dep = pred.get("depositional_facies", torch.full_like(pred["facies"], -1))
    layers = [
        (
            "hat lithofacies logits -> argmax",
            np.where(mask, to_numpy(pred["facies"][0]).astype(np.float32), np.nan),
            "tab20",
            -0.5,
            cfg.facies_classes - 0.5,
        ),
        (
            "hat depositional logits -> argmax",
            np.where(mask, to_numpy(dep[0]).astype(np.float32), np.nan),
            "tab10",
            -0.5,
            cfg.depositional_classes - 0.5,
        ),
        (
            "hat porosity",
            np.where(mask, to_numpy(pred["porosity"][0]), np.nan),
            "turbo",
            POROSITY_RANGE[0],
            POROSITY_RANGE[1],
        ),
        (
            "hat log10(k)",
            np.where(mask, to_numpy(pred["logperm"][0]), np.nan),
            "magma",
            LOGPERM_RANGE[0],
            LOGPERM_RANGE[1],
        ),
        (
            "hat RGT",
            np.where(mask, to_numpy(pred.get("rgt", torch.zeros_like(pred["porosity"]))[0]), np.nan),
            "turbo",
            0.0,
            1.0,
        ),
    ]
    return layers


def downsample(image: np.ndarray, max_size: int) -> np.ndarray:
    arr = np.asarray(image, dtype=np.float32)
    if arr.shape[0] > max_size or arr.shape[1] > max_size:
        step0 = max(1, int(np.ceil(arr.shape[0] / max_size)))
        step1 = max(1, int(np.ceil(arr.shape[1] / max_size)))
        arr = arr[::step0, ::step1]
    return arr


def layer_facecolors(
    image: np.ndarray,
    cmap_name: str,
    vmin: float,
    vmax: float,
    max_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
    x, y = np.meshgrid(xx, yy)
    return x, y, colors


def plot_hat_stack(
    out_path: Path,
    layers: list[tuple[str, np.ndarray, str, float, float]],
    title: str,
    max_stack_size: int,
    stack_gap: float,
    dpi: int,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(9.6, 7.3), dpi=dpi, facecolor="white")
    ax = fig.add_subplot(111, projection="3d")
    ax.view_init(elev=20, azim=-58)
    ax.set_proj_type("persp")
    ax.set_axis_off()
    ax.set_box_aspect((2.45, 1.05, 2.25))
    ax.text2D(
        0.56,
        0.965,
        "Predicted hat_target_tensor / hat{x0}",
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
        "26 output channels: 15 lithofacies + 8 depositional + porosity + log10(k) + RGT",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=8.6,
        color="#34465e",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.84, pad=1.5),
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
    fig.suptitle(title, y=0.985, fontsize=10.5)
    for suffix in ["png", "pdf", "svg"]:
        fig.savefig(out_path.with_suffix(f".{suffix}"), dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[done] wrote {out_path.with_suffix('.png')}")


def masked_cmap(name: str) -> matplotlib.colors.Colormap:
    cmap = plt.get_cmap(name).copy()
    cmap.set_bad("white")
    return cmap


def plot_flat_panel(
    out_path: Path,
    layers: list[tuple[str, np.ndarray, str, float, float]],
    title: str,
    dpi: int,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(layers), figsize=(3.2 * len(layers), 2.7), dpi=dpi, constrained_layout=True)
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
    sample_ids = parse_ids(args.sample_ids)
    device = pick_device(args.device)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    cfg = DataConfig.from_dict(ckpt.get("data_config", {}))
    cfg.data_root = str(args.data_root)
    model, diffusion, prediction_type, clip_x0 = load_model(args, cfg, device)

    for sample_id in sample_ids:
        ds = SectionPropertyDataset([sample_id], cfg, augment=False)
        batch = next(iter(DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)))
        sample = predict_hat_target(
            model=model,
            diffusion=diffusion,
            batch=batch,
            device=device,
            prediction_type=prediction_type,
            clip_x0=clip_x0,
            ddim_steps=args.ddim_steps,
            seed=args.seed + sample_id,
        )
        layers = decoded_layers(sample, batch, cfg)
        title = f"sample {sample_id}, checkpoint={args.checkpoint.parent.name}, {prediction_type}-prediction"
        plot_hat_stack(
            args.out_dir / f"{sample_id:04d}_hat_target_tensor_stack",
            layers,
            title,
            args.max_stack_size,
            args.stack_gap,
            args.dpi,
        )
        if args.save_flat_panel:
            plot_flat_panel(
                args.out_dir / f"{sample_id:04d}_hat_target_tensor_flat",
                layers,
                title,
                args.dpi,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
