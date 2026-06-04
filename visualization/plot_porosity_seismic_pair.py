#!/usr/bin/env python
"""Plot porosity and seismic sections in one figure.

The script is meant for the server-side SedSimple sample folders, for example:

  /home/huanghe/sedsimple_4_23/output/training_dataset_work_raw_java_x6_16_v2/0000

It also accepts paths that already point to rgt_litho_poro_seismic or volumes.
Required files under the resolved volumes folder:
  porosity_volume.npy
  seismic_volume.npy or depth_seismic_volume.npy
  x_coords_km.npy, y_coords_km.npy, z_coords_m.npy
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch


DEFAULT_DATASET_ROOT = Path(
    "/home/huanghe/sedsimple_4_23/output/training_dataset_work_raw_java_x6_16_v2"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot porosity and seismic sections together.")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
        help="Dataset root containing sample folders such as 0000, 0001, ...",
    )
    parser.add_argument("--sample-id", type=int, default=0, help="Sample id under --dataset-root.")
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help=(
            "Optional direct path to a sample folder, rgt_litho_poro_seismic folder, "
            "or volumes folder. Overrides --dataset-root/--sample-id."
        ),
    )
    parser.add_argument("--axis", choices=("x", "y"), default="x", help="'x' means X section at fixed Y row.")
    parser.add_argument("--line-index", type=int, default=20, help="Fixed row/column index.")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument("--porosity-volume", default="porosity_volume.npy", help="Porosity volume file inside volumes/.")
    parser.add_argument("--seismic-volume", default="seismic_volume.npy", help="Seismic volume file inside volumes/.")
    parser.add_argument(
        "--seismic-domain",
        choices=("auto", "time", "depth"),
        default="auto",
        help="Use time coordinates or depth/elevation coordinates for seismic panel.",
    )
    parser.add_argument("--porosity-cmap", default="turbo")
    parser.add_argument("--porosity-vmin", type=float, default=0.04)
    parser.add_argument("--porosity-vmax", type=float, default=0.32)
    parser.add_argument("--seismic-cmap", default="gray")
    parser.add_argument("--seismic-clip-percentile", type=float, default=98.0)
    parser.add_argument("--mask-zero-seismic", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--zero-eps", type=float, default=1e-6)
    parser.add_argument(
        "--time-direction",
        choices=("up", "down"),
        default="up",
        help="'up' reproduces the flipped time-section style: 0 ms at bottom.",
    )
    parser.add_argument("--title", default="", help="Optional figure title. Empty by default.")
    parser.add_argument("--no-side-labels", action="store_true", help="Hide porosity/Biot-Gassmann/seismic side labels.")
    parser.add_argument("--crop-porosity-to-valid", action="store_true", help="Crop porosity panel vertically to finite body.")
    parser.add_argument("--z-padding-samples", type=int, default=24)
    return parser.parse_args()


def sample_name(sample_id: int) -> str:
    return f"{sample_id:04d}"


def resolve_volume_dir(args: argparse.Namespace) -> tuple[Path, Path]:
    if args.root is None:
        sample_root = args.dataset_root / sample_name(args.sample_id)
    else:
        sample_root = args.root

    sample_root = sample_root.expanduser().resolve()
    candidates = [
        sample_root,
        sample_root / "volumes",
        sample_root / "rgt_litho_poro_seismic" / "volumes",
        sample_root / sample_name(args.sample_id) / "rgt_litho_poro_seismic" / "volumes",
    ]

    for candidate in candidates:
        if candidate.name == "volumes":
            volumes = candidate
        else:
            volumes = candidate / "volumes"
        if (volumes / args.porosity_volume).is_file():
            return sample_root, volumes

    tried = "\n  ".join(str(p if p.name == "volumes" else p / "volumes") for p in candidates)
    raise FileNotFoundError(f"Cannot find {args.porosity_volume}. Tried:\n  {tried}")


def extract_section(volume: np.ndarray, axis: str, line_index: int) -> np.ndarray:
    if axis == "x":
        return volume[line_index, :, :]
    return volume[:, line_index, :]


def finite_percentile_abs(a: np.ndarray, pct: float, fallback: float = 1.0) -> float:
    ok = np.isfinite(a)
    if not np.any(ok):
        return fallback
    value = float(np.nanpercentile(np.abs(a[ok]), pct))
    return value if np.isfinite(value) and value > 0.0 else fallback


def finite_percentiles(a: np.ndarray, lo: float, hi: float, fallback: tuple[float, float]) -> tuple[float, float]:
    ok = np.isfinite(a)
    if not np.any(ok):
        return fallback
    return float(np.nanpercentile(a[ok], lo)), float(np.nanpercentile(a[ok], hi))


def cmap_with_bad(name: str, bad: str = "white"):
    cmap = plt.get_cmap(name).copy()
    cmap.set_bad(bad)
    return cmap


def infer_seismic_domain(args: argparse.Namespace, seismic: np.ndarray, z_coords: np.ndarray, t_coords: np.ndarray | None) -> str:
    if args.seismic_domain != "auto":
        return args.seismic_domain
    if t_coords is not None and seismic.shape[-1] == t_coords.size:
        return "time"
    if seismic.shape[-1] == z_coords.size:
        return "depth"
    return "time" if args.seismic_volume == "seismic_volume.npy" else "depth"


def main() -> None:
    args = parse_args()
    root, volumes = resolve_volume_dir(args)

    porosity_path = volumes / args.porosity_volume
    porosity = np.load(porosity_path).astype(np.float32, copy=False)
    seismic_path = volumes / args.seismic_volume
    if not seismic_path.is_file():
        fallbacks = [
            volumes / "seismic_volume.npy",
            volumes / "depth_seismic_volume.npy",
            volumes / "java_fsm_seismic_depth_volume_rawZp_smoothVp.npy",
            volumes / "java_fsm_seismic_depth_volume.npy",
        ]
        seismic_path = next((p for p in fallbacks if p.is_file()), seismic_path)
    if not seismic_path.is_file():
        raise FileNotFoundError(f"No seismic volume found. Tried {volumes / args.seismic_volume}")
    seismic = np.load(seismic_path).astype(np.float32, copy=False)

    x_coords = np.load(volumes / "x_coords_km.npy").astype(np.float32, copy=False)
    y_coords = np.load(volumes / "y_coords_km.npy").astype(np.float32, copy=False)
    z_coords = np.load(volumes / "z_coords_m.npy").astype(np.float32, copy=False)
    t_path = volumes / "t_coords_ms.npy"
    t_coords = np.load(t_path).astype(np.float32, copy=False) if t_path.is_file() else None

    ny, nx, _ = porosity.shape
    max_line = ny - 1 if args.axis == "x" else nx - 1
    line_index = int(np.clip(args.line_index, 0, max_line))
    coord = x_coords if args.axis == "x" else y_coords

    poro_s = extract_section(porosity, args.axis, line_index)
    seismic_s = extract_section(seismic, args.axis, line_index)

    z_used = z_coords
    if args.crop_porosity_to_valid and np.any(np.isfinite(poro_s)):
        active_z = np.any(np.isfinite(poro_s), axis=0)
        idx = np.where(active_z)[0]
        iz0 = max(0, int(idx[0]) - args.z_padding_samples)
        iz1 = min(poro_s.shape[1], int(idx[-1]) + args.z_padding_samples + 1)
        poro_s = poro_s[:, iz0:iz1]
        z_used = z_coords[iz0:iz1]

    poro_lo, poro_hi = float(args.porosity_vmin), float(args.porosity_vmax)
    if args.mask_zero_seismic:
        seismic_s = np.where(np.abs(seismic_s) > float(args.zero_eps), seismic_s, np.nan)
    seis_lim = finite_percentile_abs(seismic_s, float(args.seismic_clip_percentile))
    seismic_domain = infer_seismic_domain(args, seismic, z_coords, t_coords)

    poro_extent = [float(coord.min()), float(coord.max()), float(z_used.min()), float(z_used.max())]
    if seismic_domain == "time":
        if t_coords is None:
            y_seis = np.arange(seismic_s.shape[1], dtype=np.float32)
            y_label = "Time sample"
        else:
            y_seis = t_coords
            y_label = "Time (ms)"
        if args.time_direction == "up":
            seis_extent = [float(coord.min()), float(coord.max()), float(y_seis.min()), float(y_seis.max())]
            seis_origin = "lower"
        else:
            seis_extent = [float(coord.min()), float(coord.max()), float(y_seis.max()), float(y_seis.min())]
            seis_origin = "upper"
    else:
        y_seis = z_coords
        seis_extent = [float(coord.min()), float(coord.max()), float(y_seis.min()), float(y_seis.max())]
        seis_origin = "lower"
        y_label = "Elevation / depth coordinate (m)"

    plt.rcParams.update({
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
    })
    fig = plt.figure(figsize=(12.8, 7.2), dpi=args.dpi)
    gs = fig.add_gridspec(
        nrows=2,
        ncols=1,
        left=0.18,
        right=0.88,
        top=0.90 if args.title else 0.94,
        bottom=0.09,
        hspace=0.40,
    )
    ax_poro = fig.add_subplot(gs[0, 0])
    ax_seis = fig.add_subplot(gs[1, 0])

    im_poro = ax_poro.imshow(
        poro_s.T,
        origin="lower",
        extent=poro_extent,
        cmap=cmap_with_bad(args.porosity_cmap),
        vmin=poro_lo,
        vmax=poro_hi,
        aspect="auto",
        interpolation="nearest",
    )
    ax_poro.set_ylabel("Elevation / depth coordinate (m)")
    ax_poro.set_xlabel("X (km)" if args.axis == "x" else "Y (km)")
    ax_poro.set_title(f"Porosity volume section, row {line_index}")
    ax_poro.grid(False)
    cbar_poro = fig.colorbar(im_poro, ax=ax_poro, fraction=0.028, pad=0.012)
    cbar_poro.set_label("Porosity")

    im_seis = ax_seis.imshow(
        seismic_s.T,
        origin=seis_origin,
        extent=seis_extent,
        cmap=cmap_with_bad(args.seismic_cmap, bad="white"),
        vmin=-seis_lim,
        vmax=seis_lim,
        aspect="auto",
        interpolation="nearest",
    )
    ax_seis.set_ylabel(y_label)
    ax_seis.set_xlabel("X (km)" if args.axis == "x" else "Y (km)")
    ax_seis.set_title(f"{args.axis}_line_{line_index:04d}: raw Zp + smooth Vp java seismic, flipped")
    ax_seis.grid(False)
    cbar_seis = fig.colorbar(im_seis, ax=ax_seis, fraction=0.028, pad=0.012)
    cbar_seis.set_label("Amplitude")

    if args.title:
        fig.suptitle(args.title, fontsize=14)

    if not args.no_side_labels:
        fig.text(0.94, 0.73, "porosity", ha="left", va="center", fontsize=14)
        fig.text(0.955, 0.30, "seismic", ha="left", va="center", fontsize=14)
        fig.text(0.075, 0.515, "Biot-Gassmann", ha="center", va="center", fontsize=12)
        arrow = FancyArrowPatch(
            (0.14, 0.61),
            (0.14, 0.40),
            transform=fig.transFigure,
            arrowstyle="->",
            mutation_scale=14,
            linewidth=1.1,
            color="#4c78d8",
        )
        fig.add_artist(arrow)

    out_path = args.output
    if out_path is None:
        out_path = root / "figures" / f"porosity_seismic_pair_{args.axis}_line_{line_index:04d}.png"
    out_path = out_path.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(out_path)
    print(f"[info] volumes={volumes}")
    print(f"[info] porosity_volume={porosity_path}")
    print(f"[info] seismic_volume={seismic_path}")
    print(f"[info] seismic_domain={seismic_domain}")


if __name__ == "__main__":
    main()
