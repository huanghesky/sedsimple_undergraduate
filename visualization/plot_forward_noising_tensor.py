#!/usr/bin/env python3
"""Visualize forward noising for the target tensor or condition tensor.

Important: in the actual improved diffusion model, the forward noising process
is applied to the target tensor Y/x0, not to the condition tensor X.  The
``--tensor condition`` mode is therefore a diagnostic/illustrative figure that
shows why known information such as masks and wells should remain in X instead
of being diffused.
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
import numpy as np


FACIES_CLASSES = 15
DEPOSITIONAL_CLASSES = 8
POROSITY_MAX = 0.45
LOGPERM_RANGE = (-3.0, 3.0)
POROSITY_RANGE = (0.04, 0.32)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--training-root",
        type=Path,
        default=Path("output/training_dataset_raw_java_sections_x6_16_masked_v2"),
    )
    parser.add_argument("--sample-id", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("output/forward_noising_figures"))
    parser.add_argument("--tensor", choices=["condition", "target", "both"], default="target")
    parser.add_argument("--seismic-key", default="seismic")
    parser.add_argument("--schedule", choices=["cosine", "linear"], default="cosine")
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--times", default="0,50,200,500,750,999", help="Comma-separated t values to visualize.")
    parser.add_argument("--seed", type=int, default=20260504)
    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument("--clip-percentile", type=float, default=98.0)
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


def robust_scale_seismic(seismic: np.ndarray, mask: np.ndarray, percentile: float) -> np.ndarray:
    valid = np.isfinite(seismic) & mask
    if valid.any():
        scale = float(np.nanpercentile(np.abs(seismic[valid]), percentile))
    else:
        finite = np.isfinite(seismic)
        scale = float(np.nanpercentile(np.abs(seismic[finite]), percentile)) if finite.any() else 1.0
    if not np.isfinite(scale) or scale < 1e-6:
        scale = 1.0
    out = np.zeros_like(seismic, dtype=np.float32)
    out[valid] = seismic[valid].astype(np.float32) / scale
    return np.clip(out, -1.0, 1.0)


def normalize_porosity(phi: np.ndarray) -> np.ndarray:
    return np.clip(np.nan_to_num(phi, nan=0.0) / POROSITY_MAX, 0.0, 1.0).astype(np.float32)


def normalize_logperm(perm_md: np.ndarray) -> np.ndarray:
    logk = np.full_like(perm_md, LOGPERM_RANGE[0], dtype=np.float32)
    ok = np.isfinite(perm_md) & (perm_md > 0)
    logk[ok] = np.log10(np.maximum(perm_md[ok], 1e-3)).astype(np.float32)
    logk = np.clip(logk, LOGPERM_RANGE[0], LOGPERM_RANGE[1])
    return ((logk - LOGPERM_RANGE[0]) / (LOGPERM_RANGE[1] - LOGPERM_RANGE[0])).astype(np.float32)


def build_sparse_well_maps(wells: dict[str, np.ndarray], shape: tuple[int, int]) -> dict[str, np.ndarray]:
    d, z = shape
    fac = np.zeros((FACIES_CLASSES, z, d), dtype=np.float32)
    fac_mask = np.zeros((1, z, d), dtype=np.float32)
    poro = np.zeros((1, z, d), dtype=np.float32)
    poro_mask = np.zeros((1, z, d), dtype=np.float32)
    logperm = np.zeros((1, z, d), dtype=np.float32)
    logperm_mask = np.zeros((1, z, d), dtype=np.float32)
    if "trace_index" not in wells or wells["trace_index"].size == 0:
        return {
            "facies": fac,
            "facies_mask": fac_mask,
            "poro": poro,
            "poro_mask": poro_mask,
            "logperm": logperm,
            "logperm_mask": logperm_mask,
        }
    tr = wells["trace_index"].astype(np.int64)
    zi = wells["z_index"].astype(np.int64)
    valid = (tr >= 0) & (tr < d) & (zi >= 0) & (zi < z)
    tr = tr[valid]
    zi = zi[valid]
    if tr.size == 0:
        return {
            "facies": fac,
            "facies_mask": fac_mask,
            "poro": poro,
            "poro_mask": poro_mask,
            "logperm": logperm,
            "logperm_mask": logperm_mask,
        }
    if "lithofacies" in wells:
        litho = wells["lithofacies"].astype(np.int64)[valid]
        ok = (litho >= 0) & (litho < FACIES_CLASSES)
        fac[litho[ok], zi[ok], tr[ok]] = 1.0
        fac_mask[0, zi[ok], tr[ok]] = 1.0
    if "porosity" in wells:
        vals = wells["porosity"].astype(np.float32)[valid]
        ok = np.isfinite(vals)
        poro[0, zi[ok], tr[ok]] = normalize_porosity(vals[ok])
        poro_mask[0, zi[ok], tr[ok]] = 1.0
    if "permeability_md" in wells:
        vals = wells["permeability_md"].astype(np.float32)[valid]
        ok = np.isfinite(vals) & (vals > 0.0)
        logperm[0, zi[ok], tr[ok]] = normalize_logperm(vals[ok])
        logperm_mask[0, zi[ok], tr[ok]] = 1.0
    return {
        "facies": fac,
        "facies_mask": fac_mask,
        "poro": poro,
        "poro_mask": poro_mask,
        "logperm": logperm,
        "logperm_mask": logperm_mask,
    }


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


def build_condition_tensor(section: dict[str, np.ndarray], wells: dict[str, np.ndarray], seismic_key: str, clip_percentile: float) -> tuple[np.ndarray, np.ndarray]:
    mask = section["label_mask"].astype(bool)
    seismic = section[seismic_key].astype(np.float32)
    seismic = robust_scale_seismic(seismic, mask, clip_percentile).T[None]
    mask_ch = mask.T[None].astype(np.float32)
    well = build_sparse_well_maps(wells, mask.shape)
    h, w = mask_ch.shape[1], mask_ch.shape[2]
    xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, None, :].repeat(h, axis=1)
    yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[None, :, None].repeat(w, axis=2)
    cond = np.concatenate(
        [
            seismic,
            mask_ch,
            well["facies"],
            well["facies_mask"],
            well["poro"],
            well["poro_mask"],
            well["logperm"],
            well["logperm_mask"],
            xx,
            yy,
        ],
        axis=0,
    ).astype(np.float32)
    # This normalization is only for the artificial condition-noising figure.
    cond_scaled = cond.copy()
    for idx in list(range(1, 2 + FACIES_CLASSES + 1 + 1 + 1 + 1 + 1)):
        cond_scaled[idx] = to_minus1_1(cond_scaled[idx])
    return cond_scaled, mask.T


def masked_cmap(name: str) -> matplotlib.colors.Colormap:
    cmap = plt.get_cmap(name).copy()
    cmap.set_bad("white")
    return cmap


def image_panel(
    ax: plt.Axes,
    image: np.ndarray,
    title: str,
    cmap: str,
    vmin: float | None,
    vmax: float | None,
) -> None:
    ax.imshow(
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
    for spine in ax.spines.values():
        spine.set_linewidth(0.55)


def decode_target_for_rows(x: np.ndarray, mask: np.ndarray) -> dict[str, np.ndarray]:
    x01 = np.clip(from_minus1_1(x), 0.0, 1.0)
    facies = np.argmax(x[:FACIES_CLASSES], axis=0).astype(np.float32)
    dep_start = FACIES_CLASSES
    dep_stop = dep_start + DEPOSITIONAL_CLASSES
    dep = np.argmax(x[dep_start:dep_stop], axis=0).astype(np.float32)
    poro = x01[dep_stop] * POROSITY_MAX
    logk = x01[dep_stop + 1] * (LOGPERM_RANGE[1] - LOGPERM_RANGE[0]) + LOGPERM_RANGE[0]
    rgt = x01[dep_stop + 2]
    return {
        "facies": np.where(mask, facies, np.nan),
        "depositional": np.where(mask, dep, np.nan),
        "porosity": np.where(mask, poro, np.nan),
        "logperm": np.where(mask, logk, np.nan),
        "rgt": np.where(mask, rgt, np.nan),
    }


def decode_condition_for_rows(x: np.ndarray, mask: np.ndarray) -> dict[str, np.ndarray]:
    x01 = np.clip(from_minus1_1(x), 0.0, 1.0)
    seismic = np.where(mask, x[0], np.nan)
    valid_mask = x01[1]
    fac_block = x[2 : 2 + FACIES_CLASSES]
    facies = np.argmax(fac_block, axis=0).astype(np.float32)
    facies_obs = x01[2 + FACIES_CLASSES]
    poro_idx = 2 + FACIES_CLASSES + 1
    porosity = x01[poro_idx] * POROSITY_MAX
    poro_obs = x01[poro_idx + 1]
    logk = x01[poro_idx + 2] * (LOGPERM_RANGE[1] - LOGPERM_RANGE[0]) + LOGPERM_RANGE[0]
    logk_obs = x01[poro_idx + 3]
    zcoord = x[poro_idx + 5]
    return {
        "seismic": seismic,
        "valid_mask": valid_mask,
        "sparse_facies": facies,
        "facies_obs": facies_obs,
        "sparse_porosity": porosity,
        "porosity_obs": poro_obs,
        "sparse_logperm": logk,
        "logperm_obs": logk_obs,
        "zcoord": zcoord,
    }


def plot_noising(
    tensor_name: str,
    x0: np.ndarray,
    mask: np.ndarray,
    alpha_bars: np.ndarray,
    t_values: list[int],
    out_path: Path,
    title: str,
    seed: int,
    dpi: int,
) -> None:
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(x0.shape).astype(np.float32)
    decoded = []
    for t in t_values:
        ab = float(alpha_bars[max(0, min(t, len(alpha_bars) - 1))])
        decoded.append(q_sample(x0, ab, noise))

    if tensor_name == "target":
        row_defs = [
            ("Lithofacies one-hot decoded", "facies", "tab20", -0.5, 14.5),
            ("Depositional one-hot decoded", "depositional", "tab10", -0.5, 7.5),
            ("Porosity", "porosity", "turbo", POROSITY_RANGE[0], POROSITY_RANGE[1]),
            ("log10(k)", "logperm", "magma", LOGPERM_RANGE[0], LOGPERM_RANGE[1]),
            ("RGT", "rgt", "turbo", 0.0, 1.0),
        ]
        maps = [decode_target_for_rows(x, mask) for x in decoded]
    else:
        row_defs = [
            ("Seismic", "seismic", "gray", -1.0, 1.0),
            ("Valid-region mask", "valid_mask", "gray", 0.0, 1.0),
            ("Sparse well lithofacies block", "sparse_facies", "tab20", -0.5, 14.5),
            ("Lithofacies obs mask", "facies_obs", "gray", 0.0, 1.0),
            ("Sparse well porosity", "sparse_porosity", "turbo", 0.0, POROSITY_MAX),
            ("Porosity obs mask", "porosity_obs", "gray", 0.0, 1.0),
            ("Sparse well log10(k)", "sparse_logperm", "magma", LOGPERM_RANGE[0], LOGPERM_RANGE[1]),
            ("log10(k) obs mask", "logperm_obs", "gray", 0.0, 1.0),
            ("Z coordinate", "zcoord", "coolwarm", -1.0, 1.0),
        ]
        maps = [decode_condition_for_rows(x, mask) for x in decoded]

    nrows = len(row_defs)
    ncols = len(t_values)
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.8 * ncols, 1.55 * nrows), dpi=dpi, constrained_layout=True)
    if nrows == 1:
        axes = axes[None, :]
    fig.patch.set_facecolor("white")
    fig.suptitle(title, fontsize=14)

    for r, (row_title, key, cmap, vmin, vmax) in enumerate(row_defs):
        axes[r, 0].set_ylabel(row_title, fontsize=8.5, weight="bold")
        for c, t in enumerate(t_values):
            image_panel(axes[r, c], maps[c][key], f"t={t}", cmap, vmin, vmax)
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
    wells = load_npz(sample_dir / "wells.npz")
    if args.seismic_key not in section:
        raise KeyError(f"{sample_dir / 'section.npz'} has no key {args.seismic_key!r}")
    t_values = [int(x.strip()) for x in args.times.split(",") if x.strip()]
    alpha_bars = cosine_alpha_bars(args.timesteps) if args.schedule == "cosine" else linear_alpha_bars(args.timesteps)
    base_title = sample_title(sample_dir)

    if args.tensor in {"target", "both"}:
        target, mask = build_target_tensor(section)
        plot_noising(
            "target",
            target,
            mask,
            alpha_bars,
            t_values,
            args.out_dir / f"{args.sample_id:04d}_target_forward_noising",
            f"Actual forward noising of target tensor Y / x0 ({args.schedule} schedule)\n{base_title}",
            args.seed,
            args.dpi,
        )
    if args.tensor in {"condition", "both"}:
        cond, mask = build_condition_tensor(section, wells, args.seismic_key, args.clip_percentile)
        plot_noising(
            "condition",
            cond,
            mask,
            alpha_bars,
            t_values,
            args.out_dir / f"{args.sample_id:04d}_condition_artificial_noising",
            f"Artificial noising of condition tensor X (not used by the model)\n{base_title}",
            args.seed,
            args.dpi,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
