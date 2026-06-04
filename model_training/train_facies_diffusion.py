#!/usr/bin/env python3
"""Train facies-mask conditional diffusion for SedSimple sections.

Inputs per section:
  - optional seismic image
  - sparse lithofacies condition + lithofacies mask
  - sparse depositional-facies condition + depositional-facies mask

Training targets:
  - full lithofacies
  - full depositional facies
  - full RGT
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from facies_diffusion_core import (
    ConditionalUNet,
    DataConfig,
    EMA,
    GaussianDiffusion,
    SectionPropertyDataset,
    average_metrics,
    decode_prediction,
    make_or_load_split,
    metrics_from_prediction,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("data/facies_mask_dataset"),
        help="Folder containing numbered samples with section.npz and conditions.npz.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("runs/facies_mask_diffusion"),
        help="Output folder for checkpoints, split, logs and previews.",
    )
    parser.add_argument("--sample-count", type=int, default=3000)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=20260501)
    parser.add_argument("--image-height", type=int, default=256)
    parser.add_argument("--image-width", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--lr", type=float, default=2.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--base-channels", type=int, default=96)
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--schedule", choices=["linear", "cosine"], default="cosine")
    parser.add_argument(
        "--prediction-type",
        choices=["eps", "x0"],
        default="x0",
        help="eps keeps the original DDPM objective; x0 trains the UNet to predict the clean target directly.",
    )
    parser.add_argument("--noise-weight", type=float, default=1.0)
    parser.add_argument("--x0-weight", type=float, default=1.0)
    parser.add_argument("--clip-x0", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--val-every", type=int, default=1000)
    parser.add_argument(
        "--val-max-batches",
        type=int,
        default=12,
        help="Maximum validation batches used for epoch loss logging. Use 0 for the full validation set.",
    )
    parser.add_argument("--save-every", type=int, default=5000)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--aux-weight", type=float, default=1.0)
    parser.add_argument("--rgt-weight", type=float, default=0.2)
    parser.add_argument("--amp", action="store_true", help="Use CUDA mixed precision.")
    parser.add_argument("--allow-missing", action="store_true")
    parser.add_argument("--seismic-key", default="seismic", help="Section NPZ key used as seismic input.")
    parser.add_argument("--no-seismic", action="store_true", help="Train using facies conditions only.")
    parser.add_argument("--resume", type=Path, default=None)
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def json_ready(data: dict) -> dict:
    out = {}
    for key, value in data.items():
        if isinstance(value, Path):
            out[key] = str(value)
        else:
            out[key] = value
    return out


STEP_LOG_FIELDS = [
    "step",
    "epoch",
    "train_loss",
    "noise_loss",
    "x0_mse",
    "aux_facies_ce",
    "aux_depositional_ce",
    "aux_rgt_l1",
    "val_loss",
    "val_noise_loss",
    "val_x0_mse",
    "val_aux_facies_ce",
    "val_aux_depositional_ce",
    "val_aux_rgt_l1",
    "seconds",
]

EPOCH_LOG_FIELDS = [
    "epoch",
    "step",
    "train_loss",
    "train_noise_loss",
    "train_x0_mse",
    "train_aux_facies_ce",
    "train_aux_depositional_ce",
    "train_aux_rgt_l1",
    "val_loss",
    "val_noise_loss",
    "val_x0_mse",
    "val_aux_facies_ce",
    "val_aux_depositional_ce",
    "val_aux_rgt_l1",
    "seconds",
]


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (values * mask).sum() / mask.sum().clamp_min(1.0)


def aux_reconstruction_loss(
    x0_pred: torch.Tensor,
    batch: dict[str, torch.Tensor],
    cfg: DataConfig,
    aux_weight: float,
    rgt_weight: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    valid = batch["mask"].to(x0_pred.device)
    labels = batch["facies_label"].to(x0_pred.device)
    rgt = batch["rgt_norm"].to(x0_pred.device)
    cls = cfg.num_facies_classes
    facies_logits = x0_pred[:, :cls]
    valid_2d = valid[:, 0]
    labels_safe = labels.clamp_min(0)
    ce_map = F.cross_entropy(facies_logits, labels_safe, reduction="none")
    loss_facies = masked_mean(ce_map, valid_2d)
    dep_labels = batch["depositional_label"].to(x0_pred.device)
    dep_valid = valid[:, 0] * (dep_labels >= 0).float()
    dep_start = cls
    dep_stop = dep_start + cfg.num_depositional_classes
    dep_ce_map = F.cross_entropy(x0_pred[:, dep_start:dep_stop], dep_labels.clamp_min(0), reduction="none")
    loss_dep = masked_mean(dep_ce_map, dep_valid)

    rgt_pred = ((x0_pred[:, cfg.rgt_channel : cfg.rgt_channel + 1] + 1.0) * 0.5).clamp(0.0, 1.0)
    loss_rgt = masked_mean(torch.abs(rgt_pred - rgt), valid)

    total = aux_weight * (loss_facies + loss_dep) + rgt_weight * loss_rgt
    stats = {
        "aux_facies_ce": float(loss_facies.detach().cpu()),
        "aux_depositional_ce": float(loss_dep.detach().cpu()),
        "aux_rgt_l1": float(loss_rgt.detach().cpu()),
    }
    return total, stats


def mean_stats(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = sorted({key for row in rows for key in row})
    out: dict[str, float] = {}
    for key in keys:
        values = [float(row[key]) for row in rows if key in row and math.isfinite(float(row[key]))]
        out[key] = float(np.mean(values)) if values else math.nan
    return out


@torch.no_grad()
def validate_diffusion_losses(
    model: ConditionalUNet,
    diffusion: GaussianDiffusion,
    loader: DataLoader,
    device: torch.device,
    cfg: DataConfig,
    prediction_type: str,
    noise_weight: float,
    x0_weight: float,
    aux_weight: float,
    rgt_weight: float,
    clip_x0: float,
    max_batches: int = 12,
) -> dict[str, float]:
    model.eval()
    rows: list[dict[str, float]] = []
    for batch_idx, batch in enumerate(loader):
        if max_batches > 0 and batch_idx >= max_batches:
            break
        x0 = batch["target"].to(device)
        cond = batch["cond"].to(device)
        mask = batch["mask"].to(device)
        t = torch.randint(0, diffusion.timesteps, (x0.shape[0],), device=device)
        noise = torch.randn_like(x0)
        xt = diffusion.q_sample(x0, t, noise)
        pred = model(xt, cond, t)
        if prediction_type == "x0":
            x0_pred = pred
            noise_loss = torch.zeros((), device=device)
            x0_mse = masked_mean((x0_pred - x0) ** 2, mask.expand_as(x0_pred))
        else:
            noise_loss = masked_mean((pred - noise) ** 2, mask.expand_as(pred))
            x0_pred = diffusion.predict_x0_from_eps(xt, t, pred).clamp(-clip_x0, clip_x0)
            x0_mse = masked_mean((x0_pred - x0) ** 2, mask.expand_as(x0_pred))
        aux_loss, aux_stats = aux_reconstruction_loss(x0_pred, batch, cfg, aux_weight, rgt_weight)
        if prediction_type == "x0":
            loss = x0_weight * x0_mse + aux_loss
        else:
            loss = noise_weight * noise_loss + aux_loss
        rows.append(
            {
                "loss": float(loss.detach().cpu()),
                "noise_loss": float(noise_loss.detach().cpu()),
                "x0_mse": float(x0_mse.detach().cpu()),
                **aux_stats,
            }
        )
    model.train()
    return mean_stats(rows)


@torch.no_grad()
def preview_metrics(
    model: ConditionalUNet,
    diffusion: GaussianDiffusion,
    loader: DataLoader,
    cfg: DataConfig,
    device: torch.device,
    prediction_type: str,
    clip_x0: float,
    ddim_steps: int = 25,
    max_batches: int = 1,
) -> dict[str, float]:
    model.eval()
    rows = []
    for batch_idx, batch in enumerate(loader):
        if batch_idx >= max_batches:
            break
        cond = batch["cond"].to(device)
        if prediction_type == "x0":
            sample = diffusion.ddim_sample_x0(model, cond, shape=batch["target"].shape, steps=ddim_steps, x0_clip=clip_x0)
        else:
            sample = diffusion.ddim_sample(model, cond, shape=batch["target"].shape, steps=ddim_steps)
        pred = decode_prediction(sample.cpu(), cfg)
        rows.extend(metrics_from_prediction(pred, batch, cfg))
    model.train()
    return average_metrics(rows)


def save_checkpoint(
    path: Path,
    model: ConditionalUNet,
    ema: EMA,
    optimizer: torch.optim.Optimizer,
    args: argparse.Namespace,
    cfg: DataConfig,
    global_step: int,
    epoch: int,
    best_val_loss: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "ema": ema.state_dict(),
            "optimizer": optimizer.state_dict(),
            "args": json_ready(vars(args)),
            "data_config": cfg.to_dict(),
            "global_step": global_step,
            "epoch": epoch,
            "best_val_loss": best_val_loss,
        },
        path,
    )


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    split_path = args.out_dir / "split.json"
    split = make_or_load_split(
        data_root=args.data_root,
        split_path=split_path,
        sample_count=args.sample_count,
        val_fraction=args.val_fraction,
        seed=args.seed,
        allow_missing=args.allow_missing,
    )
    train_ids = [int(x) for x in split["train_ids"]]
    val_ids = [int(x) for x in split["val_ids"]]

    cfg = DataConfig(
        data_root=str(args.data_root),
        image_height=args.image_height,
        image_width=args.image_width,
        sample_count=args.sample_count,
        val_fraction=args.val_fraction,
        split_seed=args.seed,
        seismic_key=args.seismic_key,
        use_seismic=not args.no_seismic,
    )
    with (args.out_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump({"args": json_ready(vars(args)), "data_config": cfg.to_dict()}, f, indent=2)

    train_ds = SectionPropertyDataset(train_ids, cfg, augment=True)
    val_ds = SectionPropertyDataset(val_ids, cfg, augment=False)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ConditionalUNet(
        target_channels=cfg.target_channels,
        cond_channels=cfg.condition_channels,
        base_channels=args.base_channels,
    ).to(device)
    diffusion = GaussianDiffusion(args.timesteps, schedule=args.schedule).to(device)
    ema = EMA(model, decay=0.999)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == "cuda")

    global_step = 0
    start_epoch = 0
    best_val_loss = float("inf")
    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        ema.load_state_dict(ckpt["ema"])
        optimizer.load_state_dict(ckpt["optimizer"])
        global_step = int(ckpt.get("global_step", 0))
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val_loss = float(ckpt.get("best_val_loss", best_val_loss))

    log_path = args.out_dir / "train_log.csv"
    epoch_log_path = args.out_dir / "epoch_log.csv"
    new_log = not log_path.exists()
    new_epoch_log = not epoch_log_path.exists()
    with log_path.open("a", newline="", encoding="utf-8") as f, epoch_log_path.open(
        "a", newline="", encoding="utf-8"
    ) as epoch_f:
        writer = csv.DictWriter(
            f,
            fieldnames=STEP_LOG_FIELDS,
            extrasaction="ignore",
        )
        epoch_writer = csv.DictWriter(
            epoch_f,
            fieldnames=EPOCH_LOG_FIELDS,
            extrasaction="ignore",
        )
        if new_log:
            writer.writeheader()
        if new_epoch_log:
            epoch_writer.writeheader()

        start_time = time.time()
        running: list[float] = []
        for epoch in range(start_epoch, args.epochs):
            train_epoch_rows: list[dict[str, float]] = []
            for batch in train_loader:
                model.train()
                x0 = batch["target"].to(device, non_blocking=True)
                cond = batch["cond"].to(device, non_blocking=True)
                mask = batch["mask"].to(device, non_blocking=True)
                t = torch.randint(0, diffusion.timesteps, (x0.shape[0],), device=device)
                noise = torch.randn_like(x0)
                xt = diffusion.q_sample(x0, t, noise)

                optimizer.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=args.amp and device.type == "cuda"):
                    pred = model(xt, cond, t)
                    if args.prediction_type == "x0":
                        x0_pred = pred
                        noise_loss = torch.zeros((), device=device)
                        x0_mse = masked_mean((x0_pred - x0) ** 2, mask.expand_as(x0_pred))
                    else:
                        noise_loss = masked_mean((pred - noise) ** 2, mask.expand_as(pred))
                        x0_pred = diffusion.predict_x0_from_eps(xt, t, pred).clamp(-args.clip_x0, args.clip_x0)
                        x0_mse = masked_mean((x0_pred - x0) ** 2, mask.expand_as(x0_pred))
                    aux_loss, aux_stats = aux_reconstruction_loss(
                        x0_pred, batch, cfg, args.aux_weight, args.rgt_weight
                    )
                    if args.prediction_type == "x0":
                        loss = args.x0_weight * x0_mse + aux_loss
                    else:
                        loss = args.noise_weight * noise_loss + aux_loss

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                ema.update(model)

                global_step += 1
                batch_stats = {
                    "loss": float(loss.detach().cpu()),
                    "noise_loss": float(noise_loss.detach().cpu()),
                    "x0_mse": float(x0_mse.detach().cpu()),
                    **aux_stats,
                }
                running.append(batch_stats["loss"])
                train_epoch_rows.append(batch_stats)
                if global_step % args.log_every == 0:
                    row = {
                        "step": global_step,
                        "epoch": epoch,
                        "train_loss": float(np.mean(running[-args.log_every :])),
                        "noise_loss": batch_stats["noise_loss"],
                        "x0_mse": batch_stats["x0_mse"],
                        "aux_facies_ce": batch_stats["aux_facies_ce"],
                        "aux_depositional_ce": batch_stats["aux_depositional_ce"],
                        "aux_rgt_l1": batch_stats["aux_rgt_l1"],
                        "val_loss": "",
                        "val_noise_loss": "",
                        "val_x0_mse": "",
                        "val_aux_facies_ce": "",
                        "val_aux_depositional_ce": "",
                        "val_aux_rgt_l1": "",
                        "seconds": round(time.time() - start_time, 1),
                    }
                    writer.writerow(row)
                    f.flush()
                    print(
                        f"[step {global_step}] epoch={epoch} "
                        f"loss={row['train_loss']:.4f} noise={row['noise_loss']:.4f} x0={row['x0_mse']:.4f}",
                        flush=True,
                    )

                if global_step % args.val_every == 0:
                    val_stats = validate_diffusion_losses(
                        model,
                        diffusion,
                        val_loader,
                        device,
                        cfg,
                        args.prediction_type,
                        args.noise_weight,
                        args.x0_weight,
                        args.aux_weight,
                        args.rgt_weight,
                        args.clip_x0,
                        args.val_max_batches,
                    )
                    val_loss = float(val_stats.get("loss", math.nan))
                    row = {
                        "step": global_step,
                        "epoch": epoch,
                        "train_loss": float(np.mean(running[-args.log_every :])),
                        "noise_loss": batch_stats["noise_loss"],
                        "x0_mse": batch_stats["x0_mse"],
                        "aux_facies_ce": batch_stats["aux_facies_ce"],
                        "aux_depositional_ce": batch_stats["aux_depositional_ce"],
                        "aux_rgt_l1": batch_stats["aux_rgt_l1"],
                        "val_loss": val_loss,
                        "val_noise_loss": val_stats.get("noise_loss", math.nan),
                        "val_x0_mse": val_stats.get("x0_mse", math.nan),
                        "val_aux_facies_ce": val_stats.get("aux_facies_ce", math.nan),
                        "val_aux_depositional_ce": val_stats.get("aux_depositional_ce", math.nan),
                        "val_aux_rgt_l1": val_stats.get("aux_rgt_l1", math.nan),
                        "seconds": round(time.time() - start_time, 1),
                    }
                    writer.writerow(row)
                    f.flush()
                    print(f"[val {global_step}] val_loss={val_loss:.4f}", flush=True)
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        save_checkpoint(
                            args.out_dir / "best.pt",
                            model,
                            ema,
                            optimizer,
                            args,
                            cfg,
                            global_step,
                            epoch,
                            best_val_loss,
                        )

                if global_step % args.save_every == 0:
                    save_checkpoint(
                        args.out_dir / f"step_{global_step:07d}.pt",
                        model,
                        ema,
                        optimizer,
                        args,
                        cfg,
                        global_step,
                        epoch,
                        best_val_loss,
                    )

            save_checkpoint(
                args.out_dir / "latest.pt",
                model,
                ema,
                optimizer,
                args,
                cfg,
                global_step,
                epoch,
                best_val_loss,
            )

            train_stats = mean_stats(train_epoch_rows)
            val_stats = validate_diffusion_losses(
                model,
                diffusion,
                val_loader,
                device,
                cfg,
                args.prediction_type,
                args.noise_weight,
                args.x0_weight,
                args.aux_weight,
                args.rgt_weight,
                args.clip_x0,
                args.val_max_batches,
            )
            val_loss = float(val_stats.get("loss", math.nan))
            epoch_row = {
                "epoch": epoch,
                "step": global_step,
                "train_loss": train_stats.get("loss", math.nan),
                "train_noise_loss": train_stats.get("noise_loss", math.nan),
                "train_x0_mse": train_stats.get("x0_mse", math.nan),
                "train_aux_facies_ce": train_stats.get("aux_facies_ce", math.nan),
                "train_aux_depositional_ce": train_stats.get("aux_depositional_ce", math.nan),
                "train_aux_rgt_l1": train_stats.get("aux_rgt_l1", math.nan),
                "val_loss": val_loss,
                "val_noise_loss": val_stats.get("noise_loss", math.nan),
                "val_x0_mse": val_stats.get("x0_mse", math.nan),
                "val_aux_facies_ce": val_stats.get("aux_facies_ce", math.nan),
                "val_aux_depositional_ce": val_stats.get("aux_depositional_ce", math.nan),
                "val_aux_rgt_l1": val_stats.get("aux_rgt_l1", math.nan),
                "seconds": round(time.time() - start_time, 1),
            }
            epoch_writer.writerow(epoch_row)
            epoch_f.flush()
            print(
                f"[epoch {epoch}] train_loss={epoch_row['train_loss']:.4f} "
                f"val_loss={epoch_row['val_loss']:.4f} "
                f"train_x0={epoch_row['train_x0_mse']:.4f} val_x0={epoch_row['val_x0_mse']:.4f}",
                flush=True,
            )
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(
                    args.out_dir / "best.pt",
                    model,
                    ema,
                    optimizer,
                    args,
                    cfg,
                    global_step,
                    epoch,
                    best_val_loss,
                )

    ema.copy_to(model)
    quick_metrics = preview_metrics(model, diffusion, val_loader, cfg, device, args.prediction_type, args.clip_x0)
    with (args.out_dir / "quick_val_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(quick_metrics, f, indent=2)
    print(f"[done] latest={args.out_dir / 'latest.pt'} best={args.out_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
