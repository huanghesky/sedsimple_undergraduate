#!/usr/bin/env python3
"""Evaluate facies-mask conditional diffusion checkpoints."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import torch
from torch.utils.data import DataLoader

from facies_diffusion_core import (
    ConditionalUNet,
    DataConfig,
    GaussianDiffusion,
    SectionPropertyDataset,
    average_metrics,
    decode_prediction,
    load_split,
    metrics_from_prediction,
)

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
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/facies_mask_diffusion/best.pt"))
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--split-json", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--ddim-steps", type=int, default=50)
    parser.add_argument("--sample-mode", choices=["ddim", "one_step"], default="ddim")
    parser.add_argument("--one-step-t", type=int, default=200)
    parser.add_argument("--prediction-type", choices=["auto", "eps", "x0"], default="auto")
    parser.add_argument("--schedule", choices=["auto", "linear", "cosine"], default="auto")
    parser.add_argument("--clip-x0", type=float, default=None)
    parser.add_argument("--max-samples", type=int, default=0, help="0 means all validation samples.")
    parser.add_argument("--save-preview-count", type=int, default=24)
    parser.add_argument("--save-npz-count", type=int, default=128)
    parser.add_argument("--base-channels", type=int, default=None)
    parser.add_argument(
        "--hard-condition",
        action="store_true",
        help="During x0 DDIM sampling, force known facies condition pixels back into x0 at every step.",
    )
    return parser.parse_args()


def to_numpy(x: torch.Tensor) -> np.ndarray:
    return x.detach().cpu().numpy()


def blank_cmap(name: str):
    cmap = plt.get_cmap(name).copy()
    cmap.set_bad("white")
    return cmap


def condition_from_tensor(cond: np.ndarray, cfg: DataConfig) -> dict[str, np.ndarray]:
    i = 0
    seismic = None
    if cfg.use_seismic:
        seismic = cond[i]
        i += 1
    valid_mask = cond[i] > 0.5
    i += 1
    litho_stack = cond[i : i + cfg.facies_classes]
    i += cfg.facies_classes
    litho_mask = cond[i] > 0.5
    i += 1
    dep_stack = cond[i : i + cfg.depositional_classes]
    i += cfg.depositional_classes
    dep_mask = cond[i] > 0.5
    litho = np.argmax(litho_stack, axis=0).astype(np.float32)
    dep = np.argmax(dep_stack, axis=0).astype(np.float32)
    return {
        "seismic": seismic,
        "valid_mask": valid_mask,
        "lithofacies_condition": litho,
        "lithofacies_mask": litho_mask,
        "depositional_condition": dep,
        "depositional_mask": dep_mask,
    }


def hard_condition_from_cond(cond: torch.Tensor, cfg: DataConfig) -> tuple[torch.Tensor, torch.Tensor]:
    """Build known x0 values and channel mask from the condition tensor.

    The target tensor is ordered as:
      [lithofacies one-hot, depositional one-hot, RGT]

    Only facies channels are hard-conditioned. RGT has no external condition in
    the public F3 dataset, so it remains generated.
    """

    b, _, h, w = cond.shape
    known01 = torch.zeros((b, cfg.target_channels, h, w), dtype=cond.dtype, device=cond.device)
    known_mask = torch.zeros_like(known01)
    idx = 0
    if cfg.use_seismic:
        idx += 1
    idx += 1  # valid body mask

    litho_start = idx
    litho_stop = litho_start + cfg.facies_classes
    litho_stack = cond[:, litho_start:litho_stop].clamp(0.0, 1.0)
    idx = litho_stop
    litho_mask = (cond[:, idx : idx + 1] > 0.5).to(cond.dtype)
    idx += 1

    dep_start = idx
    dep_stop = dep_start + cfg.depositional_classes
    dep_stack = cond[:, dep_start:dep_stop].clamp(0.0, 1.0)
    idx = dep_stop
    dep_mask = (cond[:, idx : idx + 1] > 0.5).to(cond.dtype)

    known01[:, : cfg.facies_classes] = litho_stack
    known_mask[:, : cfg.facies_classes] = litho_mask.expand(-1, cfg.facies_classes, -1, -1)
    target_dep_start = cfg.facies_classes
    target_dep_stop = target_dep_start + cfg.depositional_classes
    known01[:, target_dep_start:target_dep_stop] = dep_stack
    known_mask[:, target_dep_start:target_dep_stop] = dep_mask.expand(-1, cfg.depositional_classes, -1, -1)
    known_x0 = known01 * 2.0 - 1.0
    return known_x0, known_mask


def apply_hard_condition(x: torch.Tensor, known_x0: torch.Tensor, known_mask: torch.Tensor) -> torch.Tensor:
    return torch.where(known_mask > 0.5, known_x0, x)


@torch.no_grad()
def ddim_sample_x0_hard_condition(
    diffusion: GaussianDiffusion,
    model: torch.nn.Module,
    cond: torch.Tensor,
    shape: tuple[int, int, int, int],
    cfg: DataConfig,
    steps: int,
    x0_clip: float,
) -> torch.Tensor:
    """DDIM x0 sampling with hard known-facies conditioning at every reverse step."""

    known_x0, known_mask = hard_condition_from_cond(cond, cfg)
    device = cond.device
    x = torch.randn(shape, device=device)
    x = apply_hard_condition(x, known_x0, known_mask)
    times = np.linspace(diffusion.timesteps - 1, 0, steps, dtype=np.int64)
    for idx, t_int in enumerate(times):
        t = torch.full((shape[0],), int(t_int), device=device, dtype=torch.long)
        x0 = model(x, cond, t).clamp(-x0_clip, x0_clip)
        x0 = apply_hard_condition(x0, known_x0, known_mask)
        next_t = int(times[idx + 1]) if idx + 1 < len(times) else -1
        if next_t < 0:
            x = x0
            break

        a_t = diffusion.sqrt_alpha_bars[t][:, None, None, None]
        b_t = diffusion.sqrt_one_minus_alpha_bars[t][:, None, None, None]
        eps = (x - a_t * x0) / torch.clamp(b_t, min=1e-8)
        a_next = diffusion.sqrt_alpha_bars[next_t].to(device)
        b_next = diffusion.sqrt_one_minus_alpha_bars[next_t].to(device)
        x = a_next * x0 + b_next * eps
        # Keep known condition channels anchored in the reverse chain. This is
        # an inpainting-style approximation that strongly favors condition
        # consistency without retraining.
        x = apply_hard_condition(x, known_x0, known_mask)
    return apply_hard_condition(x.clamp(-1.0, 1.0), known_x0, known_mask)


def masked(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return np.where(mask, values, np.nan).astype(np.float32)


def plot_preview(
    path: Path,
    batch: dict[str, torch.Tensor],
    pred: dict[str, torch.Tensor],
    cfg: DataConfig,
    batch_index: int,
    title: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mask = to_numpy(batch["mask"][batch_index, 0]).astype(bool)
    cond = condition_from_tensor(to_numpy(batch["cond"][batch_index]), cfg)
    facies_true = masked(to_numpy(batch["facies_label"][batch_index]).astype(np.float32), mask)
    facies_pred = masked(to_numpy(pred["facies"][batch_index]).astype(np.float32), mask)
    dep_true = masked(to_numpy(batch["depositional_label"][batch_index]).astype(np.float32), mask)
    dep_pred = masked(to_numpy(pred["depositional_facies"][batch_index]).astype(np.float32), mask)
    litho_cond = masked(cond["lithofacies_condition"], cond["lithofacies_mask"])
    dep_cond = masked(cond["depositional_condition"], cond["depositional_mask"])

    panels = []
    if cond["seismic"] is not None:
        panels.append(("地震剖面", masked(cond["seismic"], mask), "gray", None, None))
    panels.extend(
        [
            ("岩相条件", litho_cond, "tab20", -0.5, cfg.facies_classes - 0.5),
            ("岩相掩膜", cond["lithofacies_mask"].astype(np.float32), "gray", 0.0, 1.0),
            ("沉积相条件", dep_cond, "tab10", -0.5, cfg.depositional_classes - 0.5),
            ("沉积相掩膜", cond["depositional_mask"].astype(np.float32), "gray", 0.0, 1.0),
            ("岩相真值", facies_true, "tab20", -0.5, cfg.facies_classes - 0.5),
            ("岩相预测", facies_pred, "tab20", -0.5, cfg.facies_classes - 0.5),
            ("沉积相真值", dep_true, "tab10", -0.5, cfg.depositional_classes - 0.5),
            ("沉积相预测", dep_pred, "tab10", -0.5, cfg.depositional_classes - 0.5),
        ]
    )

    ncols = 3
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 3.2 * nrows), constrained_layout=True)
    axes_arr = np.atleast_1d(axes).ravel()
    for ax, (name, image, cmap, vmin, vmax) in zip(axes_arr, panels):
        im = ax.imshow(
            np.ma.masked_invalid(image),
            origin="upper",
            aspect="auto",
            interpolation="nearest",
            cmap=blank_cmap(cmap),
            vmin=vmin,
            vmax=vmax,
        )
        ax.set_title(name, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.045, pad=0.01)
    for ax in axes_arr[len(panels) :]:
        ax.axis("off")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_prediction_npz(
    path: Path,
    batch: dict[str, torch.Tensor],
    pred: dict[str, torch.Tensor],
    cfg: DataConfig,
    batch_index: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cond = condition_from_tensor(to_numpy(batch["cond"][batch_index]), cfg)
    payload = {
        "sample_id": int(batch["sample_id"][batch_index]),
        "mask": to_numpy(batch["mask"][batch_index, 0]).astype(bool),
        "facies_true": to_numpy(batch["facies_label"][batch_index]).astype(np.int16),
        "facies_pred": to_numpy(pred["facies"][batch_index]).astype(np.int16),
        "depositional_true": to_numpy(batch["depositional_label"][batch_index]).astype(np.int16),
        "depositional_pred": to_numpy(pred["depositional_facies"][batch_index]).astype(np.int16),
        "rgt_true": to_numpy(batch["rgt_norm"][batch_index, 0]).astype(np.float32),
        "rgt_pred": to_numpy(pred["rgt"][batch_index]).astype(np.float32),
        "lithofacies_condition": cond["lithofacies_condition"].astype(np.int16),
        "lithofacies_mask": cond["lithofacies_mask"].astype(np.uint8),
        "depositional_condition": cond["depositional_condition"].astype(np.int16),
        "depositional_mask": cond["depositional_mask"].astype(np.uint8),
        "valid_mask": cond["valid_mask"].astype(np.uint8),
    }
    if cond["seismic"] is not None:
        payload["seismic"] = cond["seismic"].astype(np.float32)
    np.savez_compressed(path, **payload)


def main() -> None:
    args = parse_args()
    setup_fonts()
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    ckpt_args = ckpt.get("args", {})
    cfg = DataConfig.from_dict(ckpt.get("data_config", {}))

    data_root = args.data_root or Path(ckpt_args.get("data_root", cfg.data_root))
    split_json = args.split_json or args.checkpoint.parent / "split.json"
    out_dir = args.out_dir or args.checkpoint.parent / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    prediction_type = ckpt_args.get("prediction_type", "eps") if args.prediction_type == "auto" else args.prediction_type
    schedule = ckpt_args.get("schedule", "linear") if args.schedule == "auto" else args.schedule
    clip_x0 = float(args.clip_x0 if args.clip_x0 is not None else ckpt_args.get("clip_x0", 1.0))

    _, val_ids = load_split(split_json)
    if args.max_samples > 0:
        val_ids = val_ids[: args.max_samples]
    cfg.data_root = str(data_root)
    dataset = SectionPropertyDataset(val_ids, cfg, augment=False)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ConditionalUNet(
        target_channels=cfg.target_channels,
        cond_channels=cfg.condition_channels,
        base_channels=args.base_channels or int(ckpt_args.get("base_channels", 64)),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    if "ema" in ckpt and "shadow" in ckpt["ema"]:
        shadow = ckpt["ema"]["shadow"]
        for name, param in model.named_parameters():
            if name in shadow:
                param.data.copy_(shadow[name].to(device))
    model.eval()
    diffusion = GaussianDiffusion(int(ckpt_args.get("timesteps", 1000)), schedule=schedule).to(device)

    all_rows = []
    saved_previews = 0
    saved_npz = 0
    with torch.no_grad():
        for batch in loader:
            cond = batch["cond"].to(device)
            shape = batch["target"].shape
            if args.sample_mode == "one_step":
                x0 = batch["target"].to(device)
                t_value = max(0, min(int(args.one_step_t), diffusion.timesteps - 1))
                t = torch.full((shape[0],), t_value, device=device, dtype=torch.long)
                noise = torch.randn_like(x0)
                xt = diffusion.q_sample(x0, t, noise)
                out = model(xt, cond, t)
                sample = out.clamp(-clip_x0, clip_x0) if prediction_type == "x0" else diffusion.predict_x0_from_eps(xt, t, out).clamp(-clip_x0, clip_x0)
            elif prediction_type == "x0":
                if args.hard_condition:
                    sample = ddim_sample_x0_hard_condition(
                        diffusion,
                        model,
                        cond,
                        shape=shape,
                        cfg=cfg,
                        steps=args.ddim_steps,
                        x0_clip=clip_x0,
                    )
                else:
                    sample = diffusion.ddim_sample_x0(model, cond, shape=shape, steps=args.ddim_steps, x0_clip=clip_x0)
            else:
                sample = diffusion.ddim_sample(model, cond, shape=shape, steps=args.ddim_steps)
            if args.hard_condition:
                known_x0, known_mask = hard_condition_from_cond(cond, cfg)
                sample = apply_hard_condition(sample.to(device), known_x0, known_mask).cpu()
            else:
                sample = sample.cpu()
            pred = decode_prediction(sample, cfg)
            all_rows.extend(metrics_from_prediction(pred, batch, cfg))

            for i in range(shape[0]):
                sid = int(batch["sample_id"][i])
                if saved_npz < args.save_npz_count:
                    save_prediction_npz(out_dir / "predictions" / f"{sid:05d}.npz", batch, pred, cfg, i)
                    saved_npz += 1
                if saved_previews < args.save_preview_count:
                    plot_preview(out_dir / "previews" / f"{sid:05d}.png", batch, pred, cfg, i, f"sample {sid}")
                    saved_previews += 1

    metrics = average_metrics(all_rows)
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    with (out_dir / "per_sample_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        fieldnames = sorted({k for row in all_rows for k in row})
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"[done] eval_dir={out_dir} metrics={metrics}")


if __name__ == "__main__":
    main()
