#!/usr/bin/env python
"""Core dataset/model/diffusion utilities for section-property training."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset


FACIES_CLASSES = 15
DEPOSITIONAL_CLASSES = 8


@dataclass
class DataConfig:
    data_root: str
    image_height: int = 256
    image_width: int = 128
    facies_classes: int = FACIES_CLASSES
    depositional_classes: int = DEPOSITIONAL_CLASSES
    use_depositional_target: bool = True
    porosity_max: float = 0.45
    logperm_min: float = -3.0
    logperm_max: float = 3.0
    use_rgt_target: bool = True
    seismic_key: str = "seismic"
    sample_count: int = 3000
    val_fraction: float = 0.2
    split_seed: int = 20260501

    @property
    def num_facies_classes(self) -> int:
        return self.facies_classes

    @property
    def num_depositional_classes(self) -> int:
        return self.depositional_classes

    @property
    def porosity_channel(self) -> int:
        return self.facies_classes + (self.depositional_classes if self.use_depositional_target else 0)

    @property
    def logperm_channel(self) -> int:
        return self.porosity_channel + 1

    @property
    def rgt_channel(self) -> int:
        return self.logperm_channel + 1

    @property
    def porosity_range(self) -> tuple[float, float]:
        return (0.0, self.porosity_max)

    @property
    def logperm_range(self) -> tuple[float, float]:
        return (self.logperm_min, self.logperm_max)

    @property
    def condition_channels(self) -> int:
        return 1 + 1 + self.facies_classes + 1 + 1 + 1 + 1 + 1 + 2

    @property
    def target_channels(self) -> int:
        dep_ch = self.depositional_classes if self.use_depositional_target else 0
        return self.facies_classes + dep_ch + 2 + (1 if self.use_rgt_target else 0)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DataConfig":
        data = dict(data)
        if "depositional_classes" not in data and "use_depositional_target" not in data:
            data["use_depositional_target"] = False
        return cls(**data)

    def denormalize_porosity(self, norm: np.ndarray) -> np.ndarray:
        return np.asarray(norm, dtype=np.float32) * self.porosity_max

    def denormalize_logperm(self, norm: np.ndarray) -> np.ndarray:
        return denormalize_logperm(np.asarray(norm, dtype=np.float32), self.logperm_min, self.logperm_max)


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def discover_sample_ids(data_root: Path, sample_count: int, allow_missing: bool = False) -> list[int]:
    ids: list[int] = []
    missing: list[int] = []
    for i in range(sample_count):
        sample_dir = data_root / str(i)
        if (sample_dir / "section.npz").is_file() and (sample_dir / "wells.npz").is_file():
            ids.append(i)
        else:
            missing.append(i)
    if missing and not allow_missing:
        preview = ", ".join(str(x) for x in missing[:20])
        raise FileNotFoundError(
            f"Missing {len(missing)} samples under {data_root}; first missing ids: {preview}. "
            "Use --allow-missing for partial/debug training."
        )
    return ids


def make_or_load_split(
    data_root: Path,
    split_path: Path,
    sample_count: int,
    val_fraction: float,
    seed: int,
    allow_missing: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    if split_path.is_file() and not force:
        return load_json(split_path)
    ids = discover_sample_ids(data_root, sample_count, allow_missing=allow_missing)
    rng = np.random.default_rng(seed)
    shuffled = np.array(ids, dtype=np.int32)
    rng.shuffle(shuffled)
    n_val = max(1, int(round(len(shuffled) * val_fraction)))
    split = {
        "data_root": str(data_root),
        "sample_count_requested": int(sample_count),
        "sample_count_found": int(len(shuffled)),
        "val_fraction": float(val_fraction),
        "seed": int(seed),
        "train_ids": shuffled[n_val:].astype(int).tolist(),
        "val_ids": shuffled[:n_val].astype(int).tolist(),
    }
    save_json(split_path, split)
    return split


def load_split(split_path: Path) -> tuple[list[int], list[int]]:
    split = load_json(split_path)
    return [int(x) for x in split["train_ids"]], [int(x) for x in split["val_ids"]]


def resize_chw(x: np.ndarray, size: tuple[int, int], mode: str) -> torch.Tensor:
    t = torch.from_numpy(np.asarray(x)).float().unsqueeze(0)
    if mode == "nearest":
        y = F.interpolate(t, size=size, mode=mode)
    else:
        y = F.interpolate(t, size=size, mode=mode, align_corners=False)
    return y.squeeze(0)


def robust_scale_seismic(seismic: np.ndarray, mask: np.ndarray) -> np.ndarray:
    valid = np.isfinite(seismic) & mask
    if np.any(valid):
        scale = float(np.nanpercentile(np.abs(seismic[valid]), 99.0))
    else:
        scale = float(np.nanpercentile(np.abs(seismic[np.isfinite(seismic)]), 99.0)) if np.any(np.isfinite(seismic)) else 1.0
    if not np.isfinite(scale) or scale < 1e-6:
        scale = 1.0
    out = np.zeros_like(seismic, dtype=np.float32)
    out[valid] = seismic[valid].astype(np.float32) / scale
    return np.clip(out, -3.0, 3.0).astype(np.float32) / 3.0


def normalize_porosity(phi: np.ndarray, max_phi: float = 0.45) -> np.ndarray:
    return np.clip(np.nan_to_num(phi, nan=0.0) / max(max_phi, 1e-6), 0.0, 1.0).astype(np.float32)


def normalize_logperm(perm_md: np.ndarray, lo: float = -3.0, hi: float = 3.0) -> np.ndarray:
    logk = np.full_like(perm_md, lo, dtype=np.float32)
    ok = np.isfinite(perm_md) & (perm_md > 0.0)
    logk[ok] = np.log10(np.maximum(perm_md[ok], 1e-3)).astype(np.float32)
    logk = np.clip(logk, lo, hi)
    return ((logk - lo) / max(hi - lo, 1e-6)).astype(np.float32)


def denormalize_logperm(norm: np.ndarray, lo: float = -3.0, hi: float = 3.0) -> np.ndarray:
    return norm * (hi - lo) + lo


def lithofacies_to_depositional(litho: np.ndarray, mask: np.ndarray) -> np.ndarray:
    dep = np.full(litho.shape, -1, dtype=np.int16)
    li = np.asarray(litho, dtype=np.int16)
    out = np.full(litho.shape, 7, dtype=np.int16)
    out[np.isin(li, [0, 13])] = 0
    out[np.isin(li, [1, 2])] = 1
    out[np.isin(li, [4, 5, 6])] = 2
    out[np.isin(li, [7, 8])] = 3
    out[np.isin(li, [3, 10])] = 4
    out[li == 9] = 5
    out[np.isin(li, [11, 12])] = 6
    dep[mask] = out[mask]
    return dep


def to_minus1_1(x01: torch.Tensor) -> torch.Tensor:
    return x01 * 2.0 - 1.0


def from_minus1_1(x: torch.Tensor) -> torch.Tensor:
    return (x + 1.0) * 0.5


class SectionPropertyDataset(Dataset):
    """Loads one section folder per sample.

    Conditions:
      masked seismic, label mask, sparse well facies/poro/perm maps, xy coordinates.
      The neural network receives finite tensors, so invalid seismic pixels are
      filled with zero after scaling while the mask channel marks them as outside
      the preserved body.

    Targets:
      full facies one-hot, porosity, log10 permeability, optional RGT.
    """

    def __init__(self, ids: list[int], config: DataConfig, augment: bool = False):
        self.ids = list(ids)
        self.cfg = config
        self.root = Path(config.data_root)
        self.augment = augment
        self.size = (int(config.image_height), int(config.image_width))
        self.target_channels = config.target_channels
        self.cond_channels = 1 + 1 + config.facies_classes + 1 + 1 + 1 + 1 + 1 + 2

    def __len__(self) -> int:
        return len(self.ids)

    def _load_npz(self, sample_id: int) -> tuple[np.lib.npyio.NpzFile, np.lib.npyio.NpzFile]:
        sample_dir = self.root / str(sample_id)
        return np.load(sample_dir / "section.npz"), np.load(sample_dir / "wells.npz")

    def _build_well_maps(self, wells: np.lib.npyio.NpzFile, shape_dw: tuple[int, int]) -> dict[str, np.ndarray]:
        d, z = shape_dw
        fac = np.zeros((self.cfg.facies_classes, d, z), dtype=np.float32)
        fac_mask = np.zeros((1, d, z), dtype=np.float32)
        poro = np.zeros((1, d, z), dtype=np.float32)
        poro_mask = np.zeros((1, d, z), dtype=np.float32)
        logperm = np.zeros((1, d, z), dtype=np.float32)
        perm_mask = np.zeros((1, d, z), dtype=np.float32)

        if "trace_index" not in wells or wells["trace_index"].size == 0:
            return {
                "facies": fac,
                "facies_mask": fac_mask,
                "poro": poro,
                "poro_mask": poro_mask,
                "logperm": logperm,
                "perm_mask": perm_mask,
            }

        traces = wells["trace_index"].astype(np.int64)
        zidx = wells["z_index"].astype(np.int64)
        litho = wells["lithofacies"].astype(np.int64)
        wporo = wells["porosity"].astype(np.float32)
        wperm = wells["permeability_md"].astype(np.float32)
        valid = (traces >= 0) & (traces < d) & (zidx >= 0) & (zidx < z)
        for tr, iz, lf, ph, kk in zip(traces[valid], zidx[valid], litho[valid], wporo[valid], wperm[valid]):
            if 0 <= int(lf) < self.cfg.facies_classes:
                fac[int(lf), tr, iz] = 1.0
                fac_mask[0, tr, iz] = 1.0
            if np.isfinite(ph):
                poro[0, tr, iz] = normalize_porosity(np.array([ph], dtype=np.float32), self.cfg.porosity_max)[0]
                poro_mask[0, tr, iz] = 1.0
            if np.isfinite(kk) and kk > 0.0:
                logperm[0, tr, iz] = normalize_logperm(
                    np.array([kk], dtype=np.float32),
                    self.cfg.logperm_min,
                    self.cfg.logperm_max,
                )[0]
                perm_mask[0, tr, iz] = 1.0

        return {
            "facies": fac,
            "facies_mask": fac_mask,
            "poro": poro,
            "poro_mask": poro_mask,
            "logperm": logperm,
            "perm_mask": perm_mask,
        }

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | int]:
        sample_id = self.ids[index]
        section, wells = self._load_npz(sample_id)
        mask = section["label_mask"].astype(bool)
        seismic = section[self.cfg.seismic_key] if self.cfg.seismic_key in section else section["seismic_filled0"]
        seismic = robust_scale_seismic(seismic.astype(np.float32), mask)
        litho = section["lithofacies"].astype(np.int64)
        if self.cfg.use_depositional_target:
            if "depositional_facies" in section:
                dep = section["depositional_facies"].astype(np.int64)
            else:
                dep = lithofacies_to_depositional(litho, mask).astype(np.int64)
        else:
            dep = np.full_like(litho, -1, dtype=np.int64)
        poro = normalize_porosity(section["porosity"].astype(np.float32), self.cfg.porosity_max)
        logperm = normalize_logperm(section["permeability_md"].astype(np.float32), self.cfg.logperm_min, self.cfg.logperm_max)
        rgt = np.clip(np.nan_to_num(section["rgt"].astype(np.float32), nan=0.0), 0.0, 1.0)

        d, z = mask.shape
        well = self._build_well_maps(wells, (d, z))

        # Convert original arrays from (distance, elevation) to image CHW=(channels, elevation, distance).
        seismic_chw = seismic.T[None]
        mask_chw = mask.T[None].astype(np.float32)
        facies_full = np.zeros((self.cfg.facies_classes, d, z), dtype=np.float32)
        valid_litho = mask & (litho >= 0) & (litho < self.cfg.facies_classes)
        for c in range(self.cfg.facies_classes):
            facies_full[c] = (valid_litho & (litho == c)).astype(np.float32)

        target_parts = [facies_full.transpose(0, 2, 1)]
        valid_dep = mask & (dep >= 0) & (dep < self.cfg.depositional_classes)
        if self.cfg.use_depositional_target:
            dep_full = np.zeros((self.cfg.depositional_classes, d, z), dtype=np.float32)
            for c in range(self.cfg.depositional_classes):
                dep_full[c] = (valid_dep & (dep == c)).astype(np.float32)
            target_parts.append(dep_full.transpose(0, 2, 1))
        target_parts.extend([poro.T[None], logperm.T[None]])
        if self.cfg.use_rgt_target:
            target_parts.append(rgt.T[None])
        target01 = np.concatenate(target_parts, axis=0).astype(np.float32)

        well_facies = well["facies"].transpose(0, 2, 1)
        well_facies_mask = well["facies_mask"].transpose(0, 2, 1)
        well_poro = well["poro"].transpose(0, 2, 1)
        well_poro_mask = well["poro_mask"].transpose(0, 2, 1)
        well_logperm = well["logperm"].transpose(0, 2, 1)
        well_perm_mask = well["perm_mask"].transpose(0, 2, 1)

        h0, w0 = mask_chw.shape[1], mask_chw.shape[2]
        yy = np.linspace(-1.0, 1.0, h0, dtype=np.float32)[None, :, None].repeat(w0, axis=2)
        xx = np.linspace(-1.0, 1.0, w0, dtype=np.float32)[None, None, :].repeat(h0, axis=1)

        cond = np.concatenate(
            [
                seismic_chw,
                mask_chw,
                well_facies,
                well_facies_mask,
                well_poro,
                well_poro_mask,
                well_logperm,
                well_perm_mask,
                xx,
                yy,
            ],
            axis=0,
        ).astype(np.float32)

        cond_t = resize_chw(cond, self.size, mode="nearest")
        target_t = resize_chw(target01, self.size, mode="nearest")
        mask_t = resize_chw(mask_chw, self.size, mode="nearest")
        facies_label = np.where(valid_litho, litho, -1).astype(np.float32).T[None]
        facies_label_t = resize_chw(facies_label, self.size, mode="nearest").squeeze(0).long()
        dep_label = np.where(valid_dep, dep, -1).astype(np.float32).T[None]
        dep_label_t = resize_chw(dep_label, self.size, mode="nearest").squeeze(0).long()

        if self.augment and torch.rand(()) < 0.5:
            cond_t = torch.flip(cond_t, dims=[2])
            target_t = torch.flip(target_t, dims=[2])
            mask_t = torch.flip(mask_t, dims=[2])
            facies_label_t = torch.flip(facies_label_t, dims=[1])
            dep_label_t = torch.flip(dep_label_t, dims=[1])

        return {
            "sample_id": sample_id,
            "cond": cond_t,
            "target": to_minus1_1(target_t),
            "target01": target_t,
            "mask": mask_t,
            "facies_label": facies_label_t,
            "depositional_label": dep_label_t,
            "porosity_norm": target_t[self.cfg.porosity_channel : self.cfg.porosity_channel + 1],
            "logperm_norm": target_t[self.cfg.logperm_channel : self.cfg.logperm_channel + 1],
            "rgt_norm": target_t[self.cfg.rgt_channel : self.cfg.rgt_channel + 1]
            if self.cfg.use_rgt_target
            else torch.zeros_like(mask_t),
        }


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1)
        )
        args = t.float()[:, None] * freqs[None]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if emb.shape[-1] < self.dim:
            emb = F.pad(emb, (0, 1))
        return emb


def group_norm(channels: int) -> nn.GroupNorm:
    groups = min(8, channels)
    while channels % groups != 0 and groups > 1:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, time_dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = group_norm(in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.time = nn.Linear(time_dim, out_ch)
        self.norm2 = group_norm(out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time(F.silu(temb))[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.skip(x)


class Downsample(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 4, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        return self.conv(x)


class ConditionalUNet(nn.Module):
    def __init__(
        self,
        target_channels: int,
        cond_channels: int,
        base_channels: int = 64,
        channel_mults: tuple[int, ...] = (1, 2, 4),
        dropout: float = 0.05,
    ):
        super().__init__()
        self.target_channels = target_channels
        self.cond_channels = cond_channels
        time_dim = base_channels * 4
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(base_channels),
            nn.Linear(base_channels, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        in_ch = target_channels + cond_channels
        chs = [base_channels * m for m in channel_mults]
        self.init = nn.Conv2d(in_ch, chs[0], 3, padding=1)

        self.down_blocks = nn.ModuleList()
        current = chs[0]
        for level, out_ch in enumerate(chs):
            block1 = ResBlock(current, out_ch, time_dim, dropout)
            block2 = ResBlock(out_ch, out_ch, time_dim, dropout)
            down = Downsample(out_ch) if level < len(chs) - 1 else nn.Identity()
            self.down_blocks.append(nn.ModuleDict({"b1": block1, "b2": block2, "down": down}))
            current = out_ch

        self.mid1 = ResBlock(chs[-1], chs[-1], time_dim, dropout)
        self.mid2 = ResBlock(chs[-1], chs[-1], time_dim, dropout)

        self.up_blocks = nn.ModuleList()
        current = chs[-1]
        for level in reversed(range(len(chs))):
            skip_ch = chs[level]
            out_ch = chs[level]
            block1 = ResBlock(current + skip_ch, out_ch, time_dim, dropout)
            block2 = ResBlock(out_ch, out_ch, time_dim, dropout)
            up = Upsample(out_ch) if level > 0 else nn.Identity()
            self.up_blocks.append(nn.ModuleDict({"b1": block1, "b2": block2, "up": up}))
            current = out_ch

        self.out = nn.Sequential(
            group_norm(chs[0]),
            nn.SiLU(),
            nn.Conv2d(chs[0], target_channels, 3, padding=1),
        )

    def forward(self, x: torch.Tensor, cond: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        temb = self.time_mlp(t)
        h = self.init(torch.cat([x, cond], dim=1))
        skips: list[torch.Tensor] = []
        for block in self.down_blocks:
            h = block["b1"](h, temb)
            h = block["b2"](h, temb)
            skips.append(h)
            h = block["down"](h)
        h = self.mid1(h, temb)
        h = self.mid2(h, temb)
        for block in self.up_blocks:
            skip = skips.pop()
            if h.shape[-2:] != skip.shape[-2:]:
                h = F.interpolate(h, size=skip.shape[-2:], mode="nearest")
            h = torch.cat([h, skip], dim=1)
            h = block["b1"](h, temb)
            h = block["b2"](h, temb)
            h = block["up"](h)
        return self.out(h)


class GaussianDiffusion(nn.Module):
    def __init__(
        self,
        timesteps: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        schedule: str = "linear",
    ):
        super().__init__()
        self.schedule = str(schedule)
        if self.schedule == "cosine":
            steps = timesteps + 1
            x = torch.linspace(0, timesteps, steps, dtype=torch.float32)
            s = 0.008
            alpha_bar_full = torch.cos(((x / timesteps + s) / (1.0 + s)) * math.pi * 0.5) ** 2
            alpha_bar_full = alpha_bar_full / alpha_bar_full[0].clamp_min(1e-12)
            betas = 1.0 - alpha_bar_full[1:] / alpha_bar_full[:-1].clamp_min(1e-12)
            betas = betas.clamp(1e-5, 0.999)
        elif self.schedule == "linear":
            betas = torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float32)
        else:
            raise ValueError(f"Unknown diffusion schedule: {schedule}")
        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)
        self.timesteps = int(timesteps)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bars", alpha_bars)
        self.register_buffer("sqrt_alpha_bars", torch.sqrt(alpha_bars))
        self.register_buffer("sqrt_one_minus_alpha_bars", torch.sqrt(1.0 - alpha_bars))

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        a = self.sqrt_alpha_bars[t][:, None, None, None]
        b = self.sqrt_one_minus_alpha_bars[t][:, None, None, None]
        return a * x0 + b * noise

    def predict_x0_from_eps(self, xt: torch.Tensor, t: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        a = self.sqrt_alpha_bars[t][:, None, None, None]
        b = self.sqrt_one_minus_alpha_bars[t][:, None, None, None]
        return (xt - b * eps) / torch.clamp(a, min=1e-8)

    @torch.no_grad()
    def ddim_sample(
        self,
        model: nn.Module,
        cond: torch.Tensor,
        shape: tuple[int, int, int, int],
        steps: int = 50,
        eta: float = 0.0,
    ) -> torch.Tensor:
        device = cond.device
        x = torch.randn(shape, device=device)
        times = np.linspace(self.timesteps - 1, 0, steps, dtype=np.int64)
        for idx, t_int in enumerate(times):
            t = torch.full((shape[0],), int(t_int), device=device, dtype=torch.long)
            eps = model(x, cond, t)
            x0 = self.predict_x0_from_eps(x, t, eps).clamp(-1.25, 1.25)
            next_t = int(times[idx + 1]) if idx + 1 < len(times) else -1
            a_next = self.alpha_bars[next_t].to(device) if next_t >= 0 else torch.tensor(1.0, device=device)
            if eta > 0.0 and next_t >= 0:
                a_t = self.alpha_bars[int(t_int)].to(device)
                sigma = eta * torch.sqrt((1 - a_next) / (1 - a_t) * (1 - a_t / a_next))
                noise = torch.randn_like(x)
                c = torch.sqrt(torch.clamp(1 - a_next - sigma**2, min=0.0))
                x = torch.sqrt(a_next) * x0 + c * eps + sigma * noise
            else:
                x = torch.sqrt(a_next) * x0 + torch.sqrt(1 - a_next) * eps
        return x.clamp(-1.0, 1.0)

    @torch.no_grad()
    def ddim_sample_x0(
        self,
        model: nn.Module,
        cond: torch.Tensor,
        shape: tuple[int, int, int, int],
        steps: int = 50,
        x0_clip: float = 1.0,
        save_intermediate: bool = False,
        save_at_steps: list[int] | set[int] | tuple[int, ...] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[dict[str, Any]]]:
        """DDIM-style sampling when the network directly predicts x0.

        This avoids reconstructing x0 by dividing by sqrt(alpha_bar_t) at very
        noisy time steps, which is numerically fragile for low-variance targets
        such as one-hot facies channels.

        If ``save_intermediate`` is true, returns ``(sample, intermediates)``.
        Each intermediate contains the reverse step index, the diffusion
        timestep, the current chain state ``xt`` before the update, and the
        model-predicted clean target ``x0_pred`` at that same step.
        """

        device = cond.device
        x = torch.randn(shape, device=device)
        times = np.linspace(self.timesteps - 1, 0, steps, dtype=np.int64)
        save_set = {int(i) for i in save_at_steps} if save_at_steps is not None else None
        intermediates: list[dict[str, Any]] = []
        for idx, t_int in enumerate(times):
            t = torch.full((shape[0],), int(t_int), device=device, dtype=torch.long)
            x0 = model(x, cond, t).clamp(-x0_clip, x0_clip)
            if save_intermediate and (save_set is None or int(idx) in save_set):
                intermediates.append(
                    {
                        "step": int(idx),
                        "t": int(t_int),
                        "xt": x.detach().clone().cpu(),
                        "x0_pred": x0.detach().clone().cpu(),
                    }
                )
            next_t = int(times[idx + 1]) if idx + 1 < len(times) else -1
            if next_t < 0:
                x = x0
                break

            a_t = self.sqrt_alpha_bars[t][:, None, None, None]
            b_t = self.sqrt_one_minus_alpha_bars[t][:, None, None, None]
            eps = (x - a_t * x0) / torch.clamp(b_t, min=1e-8)
            a_next = self.sqrt_alpha_bars[next_t].to(device)
            b_next = self.sqrt_one_minus_alpha_bars[next_t].to(device)
            x = a_next * x0 + b_next * eps
        sample = x.clamp(-1.0, 1.0)
        if save_intermediate:
            return sample, intermediates
        return sample


class EMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items() if v.dtype.is_floating_point}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        state = model.state_dict()
        for k, v in self.shadow.items():
            v.mul_(self.decay).add_(state[k].detach(), alpha=1.0 - self.decay)

    def copy_to(self, model: nn.Module) -> None:
        state = model.state_dict()
        for k, v in self.shadow.items():
            state[k].copy_(v)
        model.load_state_dict(state)

    def state_dict(self) -> dict[str, Any]:
        return {"decay": self.decay, "shadow": self.shadow}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.decay = float(state.get("decay", self.decay))
        shadow = state.get("shadow", {})
        self.shadow = {k: v.detach().clone() for k, v in shadow.items()}


def decode_prediction(x: torch.Tensor, cfg: DataConfig) -> dict[str, torch.Tensor]:
    x01 = from_minus1_1(x).clamp(0.0, 1.0)
    facies_logits = x[:, : cfg.facies_classes]
    facies = torch.argmax(facies_logits, dim=1)
    out = {"facies": facies}
    if cfg.use_depositional_target:
        dep_start = cfg.facies_classes
        dep_stop = dep_start + cfg.depositional_classes
        depositional_logits = x[:, dep_start:dep_stop]
        out["depositional_facies"] = torch.argmax(depositional_logits, dim=1)
    poro_idx = cfg.porosity_channel
    logperm_idx = cfg.logperm_channel
    poro = x01[:, poro_idx].clamp(0.0, 1.0) * cfg.porosity_max
    logperm = denormalize_logperm(x01[:, logperm_idx], cfg.logperm_min, cfg.logperm_max)
    out.update({"porosity": poro, "logperm": logperm})
    if cfg.use_rgt_target and x.shape[1] > cfg.rgt_channel:
        out["rgt"] = x01[:, cfg.rgt_channel].clamp(0.0, 1.0)
    return out


def metrics_from_prediction(
    pred: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    cfg: DataConfig,
) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    masks = batch["mask"].squeeze(1).bool()
    target01 = batch["target01"]
    facies_true_all = batch["facies_label"].long()
    dep_true_all = batch.get("depositional_label")
    if dep_true_all is not None:
        dep_true_all = dep_true_all.long()
    poro_true_all = target01[:, cfg.porosity_channel] * cfg.porosity_max
    logperm_true_all = denormalize_logperm(target01[:, cfg.logperm_channel], cfg.logperm_min, cfg.logperm_max)

    for i in range(masks.shape[0]):
        mask = masks[i]
        facies_true = facies_true_all[i]
        metrics: dict[str, float] = {"sample_id": float(int(batch["sample_id"][i]))}
        valid = mask & (facies_true >= 0)
        if valid.any():
            fac_pred = pred["facies"][i]
            metrics["facies_acc"] = float((fac_pred[valid] == facies_true[valid]).float().mean().item())
            ious = []
            for c in range(cfg.facies_classes):
                p = (fac_pred == c) & valid
                t = (facies_true == c) & valid
                union = p | t
                if union.any():
                    ious.append(float((p & t).float().sum().item() / union.float().sum().item()))
            metrics["facies_miou"] = float(np.mean(ious)) if ious else 0.0
        else:
            metrics["facies_acc"] = 0.0
            metrics["facies_miou"] = 0.0

        if cfg.use_depositional_target and "depositional_facies" in pred and dep_true_all is not None:
            dep_true = dep_true_all[i]
            dep_valid = mask & (dep_true >= 0)
            if dep_valid.any():
                dep_pred = pred["depositional_facies"][i]
                metrics["depositional_acc"] = float((dep_pred[dep_valid] == dep_true[dep_valid]).float().mean().item())
                dep_ious = []
                for c in range(cfg.depositional_classes):
                    p = (dep_pred == c) & dep_valid
                    t = (dep_true == c) & dep_valid
                    union = p | t
                    if union.any():
                        dep_ious.append(float((p & t).float().sum().item() / union.float().sum().item()))
                metrics["depositional_miou"] = float(np.mean(dep_ious)) if dep_ious else 0.0
            else:
                metrics["depositional_acc"] = 0.0
                metrics["depositional_miou"] = 0.0

        for name, pred_arr, true_arr in [
            ("porosity", pred["porosity"][i], poro_true_all[i]),
            ("logperm", pred["logperm"][i], logperm_true_all[i]),
        ]:
            if mask.any():
                diff = pred_arr[mask] - true_arr[mask]
                metrics[f"{name}_mae"] = float(diff.abs().mean().item())
                metrics[f"{name}_rmse"] = float(torch.sqrt((diff**2).mean()).item())
                tv = true_arr[mask]
                pv = pred_arr[mask]
                denom = torch.sum((tv - tv.mean()) ** 2).clamp_min(1e-8)
                metrics[f"{name}_r2"] = float((1.0 - torch.sum((pv - tv) ** 2) / denom).item())
            else:
                metrics[f"{name}_mae"] = 0.0
                metrics[f"{name}_rmse"] = 0.0
                metrics[f"{name}_r2"] = 0.0

        if cfg.use_rgt_target and "rgt" in pred:
            rgt_true = target01[i, cfg.rgt_channel]
            metrics["rgt_mae"] = float((pred["rgt"][i][mask] - rgt_true[mask]).abs().mean().item()) if mask.any() else 0.0
        rows.append(metrics)
    return rows


def average_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = sorted({k for row in rows for k in row if k != "sample_id"})
    return {k: float(np.mean([row[k] for row in rows if k in row])) for k in keys}


def dataconfig_to_dict(cfg: DataConfig) -> dict[str, Any]:
    return asdict(cfg)


def dataconfig_from_dict(data: dict[str, Any]) -> DataConfig:
    return DataConfig(**data)


# ---------------------------------------------------------------------------
# Facies-mask workflow overrides
# ---------------------------------------------------------------------------


@dataclass
class DataConfig:
    """Configuration for lithofacies + depositional-facies + RGT diffusion."""

    data_root: str
    image_height: int = 256
    image_width: int = 128
    facies_classes: int = FACIES_CLASSES
    depositional_classes: int = DEPOSITIONAL_CLASSES
    seismic_key: str = "seismic"
    use_seismic: bool = True
    sample_count: int = 3000
    val_fraction: float = 0.2
    split_seed: int = 20260501

    @property
    def num_facies_classes(self) -> int:
        return self.facies_classes

    @property
    def num_depositional_classes(self) -> int:
        return self.depositional_classes

    @property
    def condition_channels(self) -> int:
        seismic_ch = 1 if self.use_seismic else 0
        return seismic_ch + 1 + self.facies_classes + 1 + self.depositional_classes + 1 + 2

    @property
    def target_channels(self) -> int:
        return self.facies_classes + self.depositional_classes + 1

    @property
    def rgt_channel(self) -> int:
        return self.facies_classes + self.depositional_classes

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DataConfig":
        allowed = set(cls.__dataclass_fields__)
        clean = {k: v for k, v in dict(data).items() if k in allowed}
        if "data_root" not in clean:
            clean["data_root"] = "."
        return cls(**clean)


def _one_hot_labels(labels: np.ndarray, mask: np.ndarray, classes: int) -> np.ndarray:
    out = np.zeros((classes, *labels.shape), dtype=np.float32)
    valid = mask & (labels >= 0) & (labels < classes)
    for c in range(classes):
        out[c] = (valid & (labels == c)).astype(np.float32)
    return out


def _load_npz_dict(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        return {}
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def discover_sample_ids(data_root: Path, sample_count: int, allow_missing: bool = False) -> list[int]:
    """Discover facies-mask samples.

    The converted dataset stores ``section.npz`` plus ``conditions.npz``.
    ``wells.npz`` is accepted only as a fallback for direct use with older
    source samples.
    """

    ids: list[int] = []
    missing: list[int] = []
    for i in range(sample_count):
        sample_dir = data_root / str(i)
        has_section = (sample_dir / "section.npz").is_file()
        has_conditions = (sample_dir / "conditions.npz").is_file() or (sample_dir / "wells.npz").is_file()
        if has_section and has_conditions:
            ids.append(i)
        else:
            missing.append(i)
    if missing and not allow_missing:
        preview = ", ".join(str(x) for x in missing[:20])
        raise FileNotFoundError(
            f"Missing {len(missing)} samples under {data_root}; first missing ids: {preview}. "
            "Expected each sample to contain section.npz plus conditions.npz. "
            "Run build_facies_mask_dataset.py first, or use --allow-missing for partial/debug training."
        )
    return ids


class SectionPropertyDataset(Dataset):
    """Facies-only dataset.

    Conditions contain seismic, valid body mask, sparse lithofacies condition,
    lithofacies observation mask, sparse depositional-facies condition,
    depositional observation mask, and normalized coordinates.

    Targets contain complete lithofacies one-hot, complete depositional-facies
    one-hot, and RGT. Invalid/outside-body pixels are handled by the shared
    mask channel.
    """

    def __init__(self, ids: list[int], config: DataConfig, augment: bool = False):
        self.ids = list(ids)
        self.cfg = config
        self.root = Path(config.data_root)
        self.augment = augment
        self.size = (int(config.image_height), int(config.image_width))
        self.target_channels = config.target_channels
        self.cond_channels = config.condition_channels

    def __len__(self) -> int:
        return len(self.ids)

    def _load_sample(self, sample_id: int) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        sample_dir = self.root / str(sample_id)
        section = _load_npz_dict(sample_dir / "section.npz")
        if not section:
            raise FileNotFoundError(sample_dir / "section.npz")
        conditions = _load_npz_dict(sample_dir / "conditions.npz")
        if not conditions:
            wells = _load_npz_dict(sample_dir / "wells.npz")
            conditions = self._conditions_from_wells(wells, section["label_mask"].shape)
        return section, conditions

    def _conditions_from_wells(self, wells: dict[str, np.ndarray], shape: tuple[int, int]) -> dict[str, np.ndarray]:
        d, z = shape
        litho = np.full((d, z), -1, dtype=np.int16)
        dep = np.full((d, z), -1, dtype=np.int16)
        litho_mask = np.zeros((d, z), dtype=np.uint8)
        dep_mask = np.zeros((d, z), dtype=np.uint8)
        if "trace_index" not in wells or "z_index" not in wells or wells["trace_index"].size == 0:
            return {
                "lithofacies_condition": litho,
                "lithofacies_mask": litho_mask,
                "depositional_condition": dep,
                "depositional_mask": dep_mask,
            }
        tr = wells["trace_index"].astype(np.int64)
        zi = wells["z_index"].astype(np.int64)
        valid = (tr >= 0) & (tr < d) & (zi >= 0) & (zi < z)
        tr = tr[valid]
        zi = zi[valid]
        if "lithofacies" in wells:
            vals = wells["lithofacies"].astype(np.int16)[valid]
            ok = (vals >= 0) & (vals < self.cfg.facies_classes)
            litho[tr[ok], zi[ok]] = vals[ok]
            litho_mask[tr[ok], zi[ok]] = 1
        if "depositional_facies" in wells:
            vals = wells["depositional_facies"].astype(np.int16)[valid]
        elif "lithofacies" in wells:
            vals = lithofacies_to_depositional(wells["lithofacies"].astype(np.int16)[valid], np.ones(tr.shape, dtype=bool))
        else:
            vals = np.full(tr.shape, -1, dtype=np.int16)
        ok = (vals >= 0) & (vals < self.cfg.depositional_classes)
        dep[tr[ok], zi[ok]] = vals[ok]
        dep_mask[tr[ok], zi[ok]] = 1
        return {
            "lithofacies_condition": litho,
            "lithofacies_mask": litho_mask,
            "depositional_condition": dep,
            "depositional_mask": dep_mask,
        }

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | int]:
        sample_id = self.ids[index]
        section, conditions = self._load_sample(sample_id)
        mask = section["label_mask"].astype(bool)
        litho = section["lithofacies"].astype(np.int64)
        if "depositional_facies" in section:
            dep = section["depositional_facies"].astype(np.int64)
        else:
            dep = lithofacies_to_depositional(litho, mask).astype(np.int64)
        if "rgt" not in section:
            raise KeyError(f"{self.root / str(sample_id) / 'section.npz'} must contain rgt")
        rgt = np.clip(np.nan_to_num(section["rgt"].astype(np.float32), nan=0.0), 0.0, 1.0)

        target_litho = _one_hot_labels(litho, mask, self.cfg.facies_classes)
        dep_valid = mask & (dep >= 0) & (dep < self.cfg.depositional_classes)
        target_dep = _one_hot_labels(dep, dep_valid, self.cfg.depositional_classes)
        target01 = np.concatenate([target_litho, target_dep, rgt[None]], axis=0).transpose(0, 2, 1)

        cond_parts: list[np.ndarray] = []
        if self.cfg.use_seismic:
            seismic_key = self.cfg.seismic_key if self.cfg.seismic_key in section else "seismic"
            seismic = robust_scale_seismic(section[seismic_key].astype(np.float32), mask)
            cond_parts.append(seismic.T[None])
        mask_chw = mask.T[None].astype(np.float32)
        cond_parts.append(mask_chw)

        litho_cond = conditions["lithofacies_condition"].astype(np.int64)
        litho_obs = conditions["lithofacies_mask"].astype(bool) & mask
        litho_sparse = _one_hot_labels(litho_cond, litho_obs, self.cfg.facies_classes).transpose(0, 2, 1)
        cond_parts.extend([litho_sparse, litho_obs.T[None].astype(np.float32)])

        dep_cond = conditions["depositional_condition"].astype(np.int64)
        dep_obs = conditions["depositional_mask"].astype(bool) & mask
        dep_sparse = _one_hot_labels(dep_cond, dep_obs, self.cfg.depositional_classes).transpose(0, 2, 1)
        cond_parts.extend([dep_sparse, dep_obs.T[None].astype(np.float32)])

        h0, w0 = mask_chw.shape[1], mask_chw.shape[2]
        yy = np.linspace(-1.0, 1.0, h0, dtype=np.float32)[None, :, None].repeat(w0, axis=2)
        xx = np.linspace(-1.0, 1.0, w0, dtype=np.float32)[None, None, :].repeat(h0, axis=1)
        cond_parts.extend([xx, yy])
        cond = np.concatenate(cond_parts, axis=0).astype(np.float32)

        valid_litho = mask & (litho >= 0) & (litho < self.cfg.facies_classes)
        valid_dep_label = mask & (dep >= 0) & (dep < self.cfg.depositional_classes)
        facies_label = np.where(valid_litho, litho, -1).astype(np.float32).T[None]
        dep_label = np.where(valid_dep_label, dep, -1).astype(np.float32).T[None]

        cond_t = resize_chw(cond, self.size, mode="nearest")
        target_t = resize_chw(target01.astype(np.float32), self.size, mode="nearest")
        mask_t = resize_chw(mask_chw, self.size, mode="nearest")
        facies_label_t = resize_chw(facies_label, self.size, mode="nearest").squeeze(0).long()
        dep_label_t = resize_chw(dep_label, self.size, mode="nearest").squeeze(0).long()

        if self.augment and torch.rand(()) < 0.5:
            cond_t = torch.flip(cond_t, dims=[2])
            target_t = torch.flip(target_t, dims=[2])
            mask_t = torch.flip(mask_t, dims=[2])
            facies_label_t = torch.flip(facies_label_t, dims=[1])
            dep_label_t = torch.flip(dep_label_t, dims=[1])

        return {
            "sample_id": sample_id,
            "cond": cond_t,
            "target": to_minus1_1(target_t),
            "target01": target_t,
            "mask": mask_t,
            "facies_label": facies_label_t,
            "depositional_label": dep_label_t,
            "rgt_norm": target_t[self.cfg.rgt_channel : self.cfg.rgt_channel + 1],
        }


def decode_prediction(x: torch.Tensor, cfg: DataConfig) -> dict[str, torch.Tensor]:
    x01 = from_minus1_1(x).clamp(0.0, 1.0)
    facies_logits = x[:, : cfg.facies_classes]
    dep_start = cfg.facies_classes
    dep_stop = dep_start + cfg.depositional_classes
    depositional_logits = x[:, dep_start:dep_stop]
    return {
        "facies": torch.argmax(facies_logits, dim=1),
        "depositional_facies": torch.argmax(depositional_logits, dim=1),
        "rgt": x01[:, cfg.rgt_channel].clamp(0.0, 1.0),
    }


def metrics_from_prediction(
    pred: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    cfg: DataConfig,
) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    masks = batch["mask"].squeeze(1).bool()
    target01 = batch["target01"]
    facies_true_all = batch["facies_label"].long()
    dep_true_all = batch["depositional_label"].long()
    for i in range(masks.shape[0]):
        mask = masks[i]
        facies_true = facies_true_all[i]
        dep_true = dep_true_all[i]
        metrics: dict[str, float] = {"sample_id": float(int(batch["sample_id"][i]))}
        for prefix, pred_key, true_labels, classes in [
            ("facies", "facies", facies_true, cfg.facies_classes),
            ("depositional", "depositional_facies", dep_true, cfg.depositional_classes),
        ]:
            valid = mask & (true_labels >= 0)
            if valid.any():
                pred_labels = pred[pred_key][i]
                metrics[f"{prefix}_acc"] = float((pred_labels[valid] == true_labels[valid]).float().mean().item())
                ious = []
                for c in range(classes):
                    p = (pred_labels == c) & valid
                    t = (true_labels == c) & valid
                    union = p | t
                    if union.any():
                        ious.append(float((p & t).float().sum().item() / union.float().sum().item()))
                metrics[f"{prefix}_miou"] = float(np.mean(ious)) if ious else 0.0
            else:
                metrics[f"{prefix}_acc"] = 0.0
                metrics[f"{prefix}_miou"] = 0.0
        if mask.any() and "rgt" in pred:
            rgt_true = target01[i, cfg.rgt_channel]
            diff = pred["rgt"][i][mask] - rgt_true[mask]
            metrics["rgt_mae"] = float(diff.abs().mean().item())
            metrics["rgt_rmse"] = float(torch.sqrt((diff**2).mean()).item())
        else:
            metrics["rgt_mae"] = 0.0
            metrics["rgt_rmse"] = 0.0
        rows.append(metrics)
    return rows
