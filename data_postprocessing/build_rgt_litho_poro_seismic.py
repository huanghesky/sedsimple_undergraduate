from __future__ import annotations

"""
End-to-end SedSimple volume builder.

Reads a SedSimple output .kvl file, reconstructs preserved stratigraphy,
classifies lithofacies, builds regular 3D RGT/lithofacies/porosity volumes,
and computes a simple synthetic seismic section/volume.

The workflow reuses the project scripts:
- parse_and_reconstruct.py
- lithofacies_classification.py
- build_porosity_volume.py

Outputs are written under:
  <output-dir>/
    reconstructed_data.npz
    lithofacies.npz
    porosity_model.npz
    volumes/*.npy
    fsm_dat/*.dat
    figures/*.png
"""

import argparse
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

try:
    from scipy.ndimage import gaussian_filter
except ModuleNotFoundError:
    gaussian_filter = None


ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = ROOT / "output" / "dispersion_long_out.kvl"
DEFAULT_OUTPUT_DIR = ROOT / "output" / "rgt_litho_poro_seismic"


def install_matplotlib_stubs() -> bool:
    """Let computation-only imports succeed when matplotlib is not installed."""
    try:
        import matplotlib.pyplot  # noqa: F401
        return True
    except ModuleNotFoundError:
        pass

    matplotlib = types.ModuleType("matplotlib")
    pyplot = types.ModuleType("matplotlib.pyplot")
    colors = types.ModuleType("matplotlib.colors")
    patches = types.ModuleType("matplotlib.patches")

    def _missing(*_args, **_kwargs):
        raise RuntimeError("matplotlib is not installed; rerun without --make-profile-figures")

    class _Dummy:
        def __init__(self, *_args, **_kwargs):
            pass

    pyplot.subplots = _missing
    pyplot.figure = _missing
    pyplot.get_cmap = _missing
    pyplot.cm = _Dummy()
    pyplot.close = lambda *_args, **_kwargs: None
    pyplot.savefig = _missing
    pyplot.tight_layout = lambda *_args, **_kwargs: None
    pyplot.suptitle = lambda *_args, **_kwargs: None
    pyplot.Normalize = _Dummy

    colors.ListedColormap = _Dummy
    colors.BoundaryNorm = _Dummy
    colors.Normalize = _Dummy
    patches.Rectangle = _Dummy

    matplotlib.pyplot = pyplot
    matplotlib.colors = colors
    sys.modules["matplotlib"] = matplotlib
    sys.modules["matplotlib.pyplot"] = pyplot
    sys.modules["matplotlib.colors"] = colors
    sys.modules["matplotlib.patches"] = patches
    return False


HAS_MATPLOTLIB = install_matplotlib_stubs()
if HAS_MATPLOTLIB:
    import matplotlib.pyplot as plt


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RECON = load_module(ROOT / "parse_and_reconstruct.py", "parse_and_reconstruct")
LITHO = load_module(ROOT / "lithofacies_classification.py", "lithofacies_classification")
PORO = load_module(ROOT / "build_porosity_volume.py", "build_porosity_volume")
DEPFAC = load_module(ROOT / "depositional_facies.py", "depositional_facies")


def make_dirs(output_dir: Path) -> dict[str, Path]:
    paths = {
        "root": output_dir,
        "volumes": output_dir / "volumes",
        "figures": output_dir / "figures",
        "fsm_dat": output_dir / "fsm_dat",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def z_grid_origin_and_step(z_coords: np.ndarray) -> tuple[float, float]:
    if len(z_coords) > 1:
        dz = float(np.median(np.diff(z_coords)))
    else:
        dz = 1.0
    return float(z_coords[0]) - 0.5 * dz, dz


def iter_z_overlaps(bottom: float, top: float, z_min: float, dz: float, nz: int):
    if not np.isfinite(bottom) or not np.isfinite(top) or top <= bottom:
        return
    iz0 = max(0, int(np.floor((bottom - z_min) / dz)))
    iz1 = min(nz, int(np.ceil((top - z_min) / dz)))
    for iz in range(iz0, iz1):
        cell_bot = z_min + iz * dz
        cell_top = cell_bot + dz
        overlap_bot = max(bottom, cell_bot)
        overlap_top = min(top, cell_top)
        overlap = overlap_top - overlap_bot
        if overlap > 1e-9:
            yield iz, overlap, overlap_bot, overlap_top


def build_regular_lithofacies_volume(
    preserved_base: np.ndarray,
    preserved_top: np.ndarray,
    preserved_thickness: np.ndarray,
    lithofacies: np.ndarray,
    z_coords: np.ndarray,
) -> np.ndarray:
    n_layers, ny, nx = lithofacies.shape
    volume = np.full((ny, nx, len(z_coords)), np.nan, dtype=np.float32)
    best_overlap = np.zeros_like(volume, dtype=np.float32)
    z_min, dz = z_grid_origin_and_step(z_coords)

    for k in range(n_layers):
        active = preserved_thickness[k] > 1e-6
        if not np.any(active):
            continue
        z_bot = preserved_base[k]
        z_top = preserved_top[k]
        code = lithofacies[k].astype(np.float32)
        for j in range(ny):
            cols = np.where(active[j])[0]
            for i in cols:
                for iz, overlap, _, _ in iter_z_overlaps(
                    float(z_bot[j, i]), float(z_top[j, i]), z_min, dz, len(z_coords)
                ):
                    if overlap > float(best_overlap[j, i, iz]):
                        volume[j, i, iz] = code[j, i]
                        best_overlap[j, i, iz] = overlap
    return volume


def build_rgt_volume(
    deposits: dict[str, np.ndarray],
    z_coords: np.ndarray,
    mode: str = "layer_index",
    normalize: bool = True,
    flip_z: bool = False,
) -> np.ndarray:
    """Build a regular RGT volume by interpolating layer RGT onto the regular Z grid.

    huig2hh starts with rx3d = 0..n_layers-1 for the stratigraphic layers,
    then interpolates those layer values along depth. The default here mirrors
    that layer-index convention for preserved SedSimple layers.
    """
    preserved_base = deposits["preserved_base"]
    preserved_top = deposits["preserved_top"]
    preserved_thickness = deposits["preserved_thickness"]
    layer_time = deposits["time"].astype(float)
    if mode == "time":
        layer_value = layer_time
        base_value = np.concatenate([[0.0], layer_time[:-1]])
    elif mode == "layer_index":
        layer_value = np.arange(1, len(layer_time) + 1, dtype=float)
        base_value = np.arange(0, len(layer_time), dtype=float)
    else:
        raise ValueError(f"Unsupported RGT mode: {mode}")

    n_layers, ny, nx = preserved_thickness.shape
    rgt_accum = np.zeros((ny, nx, len(z_coords)), dtype=np.float64)
    rgt_weight = np.zeros((ny, nx, len(z_coords)), dtype=np.float64)
    z_min, dz = z_grid_origin_and_step(z_coords)
    denom = max(float(layer_value[-1] - base_value[0]), 1e-6)

    for k in range(n_layers):
        active = preserved_thickness[k] > 1e-6
        if not np.any(active):
            continue
        z_bot = preserved_base[k]
        z_top = preserved_top[k]
        for j in range(ny):
            cols = np.where(active[j])[0]
            for i in cols:
                thickness = z_top[j, i] - z_bot[j, i]
                if thickness <= 1e-6:
                    continue
                for iz, overlap, overlap_bot, overlap_top in iter_z_overlaps(
                    float(z_bot[j, i]), float(z_top[j, i]), z_min, dz, len(z_coords)
                ):
                    overlap_mid = 0.5 * (overlap_bot + overlap_top)
                    frac = (overlap_mid - z_bot[j, i]) / thickness
                    value = float(base_value[k]) + float(frac) * float(layer_value[k] - base_value[k])
                    if normalize:
                        value = (value - base_value[0]) / denom
                    rgt_accum[j, i, iz] += value * overlap
                    rgt_weight[j, i, iz] += overlap
    rgt = np.full((ny, nx, len(z_coords)), np.nan, dtype=np.float32)
    np.divide(rgt_accum, rgt_weight, out=rgt, where=rgt_weight > 0.0)
    if flip_z:
        rgt = np.flip(rgt, axis=2)
    return rgt


def fill_nans_by_column(volume: np.ndarray, fill_value: float) -> np.ndarray:
    """Fill NaNs in each vertical column with nearest valid samples; empty columns use fill_value."""
    out = np.array(volume, dtype=np.float32, copy=True)
    nz = out.shape[2]
    z = np.arange(nz)
    for j in range(out.shape[0]):
        for i in range(out.shape[1]):
            col = out[j, i]
            valid = np.isfinite(col)
            if not np.any(valid):
                col[:] = fill_value
            elif valid.sum() == 1:
                col[:] = col[valid][0]
            else:
                col[:] = np.interp(z, z[valid], col[valid])
    return out


def biot_gassmann_impedance(phi: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return rho, vp(km/s), impedance from porosity using the huig2hh constants."""
    poro = np.clip(phi.astype(np.float64), 0.001, 0.45)
    ks, us, rhos = 15.45, 13.48, 2.60
    kf, rhof = 2.25, 1.04
    alpha = 3.0
    lam = (1.0 + 2.0 * alpha) / (1.0 + alpha)

    rho = rhof * poro + rhos * (1.0 - poro)
    kd = ((1.0 - poro) * ks) / (1.0 + alpha * poro)
    ud = ((1.0 - poro) * us) / (1.0 + lam * alpha * poro)
    vv = ((1.0 - kd / ks) ** 2) / (((1.0 - kd / ks) - poro) / ks + poro / kf)
    vp = np.sqrt((kd + (4.0 / 3.0) * ud + vv) / rho)
    impedance = vp * rho
    return rho.astype(np.float32), vp.astype(np.float32), impedance.astype(np.float32)


def build_smooth_elastic_model(
    porosity_volume: np.ndarray,
    lithofacies_volume: np.ndarray,
    z_coords: np.ndarray,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a continuous elastic model for seismic, separate from reservoir porosity."""
    valid = np.isfinite(porosity_volume)
    phi = fill_nans_by_column(porosity_volume, fill_value=args.background_porosity).astype(np.float32)
    phi = smooth_volume_xy_z(
        phi,
        sigma_y=args.elastic_smooth_y,
        sigma_x=args.elastic_smooth_x,
        sigma_z=args.elastic_smooth_z,
    )

    ny, nx, _ = phi.shape
    has_valid = np.any(valid, axis=2)
    top_idx = np.argmax(valid, axis=2)
    top_z = np.full((ny, nx), float(np.nanmax(z_coords)), dtype=np.float32)
    for j in range(ny):
        for i in range(nx):
            if has_valid[j, i]:
                top_z[j, i] = z_coords[top_idx[j, i]]

    burial = np.maximum(top_z[:, :, None] - z_coords[None, None, :], 0.0).astype(np.float32)
    burial = np.where(valid, burial, np.nan)
    burial_filled = fill_nans_by_column(burial, fill_value=0.0)

    facies = np.nan_to_num(lithofacies_volume, nan=14.0).astype(np.int16)
    sand = np.isin(facies, [2, 3, 5, 6, 8, 9, 10]).astype(np.float32)
    mud = np.isin(facies, [0, 1, 11, 12, 13, 14]).astype(np.float32)
    sand_trend = smooth_volume_xy_z(sand, args.elastic_smooth_y, args.elastic_smooth_x, args.elastic_smooth_z)
    mud_trend = smooth_volume_xy_z(mud, args.elastic_smooth_y, args.elastic_smooth_x, args.elastic_smooth_z)

    phi_ref = args.elastic_phi_ref
    vp = (
        args.elastic_vp0
        + args.elastic_vp_depth_gradient * burial_filled
        - args.elastic_vp_phi_coeff * (phi - phi_ref)
        + args.elastic_vp_mud_bonus * mud_trend
        - args.elastic_vp_sand_softening * sand_trend
    )
    rho = (
        args.elastic_rho0
        + args.elastic_rho_depth_gradient * burial_filled
        - args.elastic_rho_phi_coeff * (phi - phi_ref)
        + args.elastic_rho_mud_bonus * mud_trend
        - args.elastic_rho_sand_softening * sand_trend
    )

    vp = np.clip(vp, args.elastic_vp_min, args.elastic_vp_max)
    rho = np.clip(rho, args.elastic_rho_min, args.elastic_rho_max)
    impedance = smooth_volume_xy_z(
        vp * rho,
        sigma_y=args.impedance_smooth_y,
        sigma_x=args.impedance_smooth_x,
        sigma_z=args.impedance_smooth_z,
    )
    return rho.astype(np.float32), vp.astype(np.float32), impedance.astype(np.float32), phi.astype(np.float32)


def ricker_wavelet(dt: float, fpeak: float, length: float = 0.128) -> np.ndarray:
    half = length / 2.0
    t = np.arange(-half, half + dt, dt)
    a = (np.pi * fpeak * t) ** 2
    wavelet = (1.0 - 2.0 * a) * np.exp(-a)
    return wavelet.astype(np.float32)


def huig_ricker_wavelet(dt: float, fpeak: float) -> np.ndarray:
    """Ricker support matching ForwardStratigraphicModeller.RickerWavelet.getWidth."""
    width = 6.0 / (np.pi * fpeak)
    kw = 1 + int(0.5 * width / dt)
    samples = np.arange(-kw, kw + 1, dtype=float) * dt
    a = (np.pi * fpeak * samples) ** 2
    return ((1.0 - 2.0 * a) * np.exp(-a)).astype(np.float32)


def depth_to_time_volume(
    vp_km_s: np.ndarray,
    properties: list[np.ndarray],
    dz: float,
    dt: float,
    nt: int,
) -> list[np.ndarray]:
    """Convert depth-domain property volumes to time using two-way time from Vp."""
    vp_m_s = np.maximum(vp_km_s.astype(np.float64) * 1000.0, 1.0)
    ny, nx, nz = vp_m_s.shape
    z_samples = np.arange(nz, dtype=float) * dz
    t_samples = np.arange(nt, dtype=float) * dt
    out = [np.empty((ny, nx, nt), dtype=np.float32) for _ in properties]

    for j in range(ny):
        for i in range(nx):
            tz = np.zeros(nz, dtype=float)
            if nz > 1:
                tz[1:] = np.cumsum(2.0 * dz / vp_m_s[j, i, 1:])
            zt = np.interp(t_samples, tz, z_samples, left=z_samples[0], right=z_samples[-1])
            for ip, prop in enumerate(properties):
                out[ip][j, i, :] = np.interp(zt, z_samples, prop[j, i, :]).astype(np.float32)
    return out


def reflectivity_from_impedance(impedance: np.ndarray) -> np.ndarray:
    z1 = impedance[:, :, :-1]
    z2 = impedance[:, :, 1:]
    refl = np.zeros_like(impedance, dtype=np.float32)
    refl[:, :, 1:] = (z2 - z1) / np.maximum(z2 + z1, 1e-6)
    return refl


def smooth_volume_xy_z(volume: np.ndarray, sigma_y: float, sigma_x: float, sigma_z: float) -> np.ndarray:
    """Smooth an elastic volume before reflectivity to reduce voxel/facies block artifacts."""
    if gaussian_filter is None or max(sigma_y, sigma_x, sigma_z) <= 0.0:
        return volume
    return gaussian_filter(volume, sigma=(sigma_y, sigma_x, sigma_z), mode="nearest").astype(np.float32)


def convolve_time_reflectivity(reflectivity: np.ndarray, dt: float, fpeak: float) -> np.ndarray:
    """Convolve reflectivity with huig2hh-style Ricker wavelet and RMS-normalize."""
    wavelet = huig_ricker_wavelet(dt=dt, fpeak=fpeak)
    seismic = np.empty_like(reflectivity, dtype=np.float32)
    for j in range(reflectivity.shape[0]):
        for i in range(reflectivity.shape[1]):
            seismic[j, i, :] = center_to_length(
                np.convolve(reflectivity[j, i, :], wavelet, mode="same"),
                reflectivity.shape[2],
            )
    rms = float(np.sqrt(np.nanmean(seismic ** 2)))
    if rms > 1e-12:
        seismic /= rms
    return seismic


def convolve_depth_reflectivity(impedance: np.ndarray, dz: float, fpeak: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute depth-domain reflectivity and convolve it with a Ricker wavelet."""
    z1 = impedance[:, :, :-1]
    z2 = impedance[:, :, 1:]
    refl = np.zeros_like(impedance, dtype=np.float32)
    refl[:, :, 1:] = (z2 - z1) / np.maximum(z2 + z1, 1e-6)

    # Use an approximate time sample for the wavelet. This keeps the result
    # runnable without the Java depth-to-time converter.
    dt = max(float(dz) / 2500.0, 0.0005)
    wavelet = ricker_wavelet(dt=dt, fpeak=fpeak)
    seismic = np.empty_like(refl, dtype=np.float32)
    for j in range(refl.shape[0]):
        for i in range(refl.shape[1]):
            seismic[j, i, :] = center_to_length(np.convolve(refl[j, i, :], wavelet, mode="same"), refl.shape[2])
    return refl, seismic


def center_to_length(values: np.ndarray, n: int) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if values.size == n:
        return values
    if values.size > n:
        start = (values.size - n) // 2
        return values[start:start + n]
    out = np.zeros(n, dtype=np.float32)
    start = (n - values.size) // 2
    out[start:start + values.size] = values
    return out


def plot_inline_section(
    volume: np.ndarray,
    z_coords: np.ndarray,
    x_coords: np.ndarray,
    row: int,
    title: str,
    output_path: Path,
    cmap: str = "gray",
    vmin: float | None = None,
    vmax: float | None = None,
) -> None:
    row = int(np.clip(row, 0, volume.shape[0] - 1))
    section = volume[row].T
    finite = np.isfinite(section)
    if vmin is None and np.any(finite):
        vmin = float(np.nanpercentile(section, 2))
    if vmax is None and np.any(finite):
        vmax = float(np.nanpercentile(section, 98))

    if HAS_MATPLOTLIB:
        interpolation = "nearest" if cmap == "tab20" else "nearest"
        fig, ax = plt.subplots(figsize=(14, 5.6))
        im = ax.imshow(
            section,
            origin="lower",
            aspect="auto",
            extent=[x_coords[0], x_coords[-1], z_coords[0], z_coords[-1]],
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            interpolation=interpolation,
        )
        ax.set_xlabel("X (km)")
        ax.set_ylabel("Elevation/depth coordinate (m)")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, pad=0.02)
        fig.tight_layout()
        fig.savefig(output_path, dpi=220)
        plt.close(fig)
        return

    image = colorize_section(section, cmap=cmap, vmin=float(vmin), vmax=float(vmax))
    image = image.resize((1100, 520), Image.Resampling.NEAREST)
    canvas = Image.new("RGB", (1160, 610), "white")
    canvas.paste(image, (45, 45))
    draw = ImageDraw.Draw(canvas)
    draw.text((45, 18), title, fill=(0, 0, 0))
    draw.text((45, 570), f"X: {x_coords[0]:.2f}-{x_coords[-1]:.2f} km", fill=(0, 0, 0))
    draw.text((820, 570), f"Z: {z_coords[0]:.1f}-{z_coords[-1]:.1f} m", fill=(0, 0, 0))
    draw.text((1010, 18), f"{vmin:.3g} to {vmax:.3g}", fill=(0, 0, 0))
    canvas.save(output_path)


def colorize_section(section: np.ndarray, cmap: str, vmin: float, vmax: float) -> Image.Image:
    arr = np.flipud(np.asarray(section, dtype=float))
    valid = np.isfinite(arr)
    norm = np.zeros_like(arr, dtype=float)
    if vmax <= vmin:
        vmax = vmin + 1.0
    norm[valid] = np.clip((arr[valid] - vmin) / (vmax - vmin), 0.0, 1.0)

    if cmap == "gray":
        gray = (norm * 255).astype(np.uint8)
        rgb = np.dstack([gray, gray, gray])
    elif cmap == "tab20":
        palette = np.array(
            [
                [31, 119, 180], [255, 127, 14], [44, 160, 44], [214, 39, 40],
                [148, 103, 189], [140, 86, 75], [227, 119, 194], [127, 127, 127],
                [188, 189, 34], [23, 190, 207], [174, 199, 232], [255, 187, 120],
                [152, 223, 138], [255, 152, 150], [197, 176, 213],
            ],
            dtype=np.uint8,
        )
        codes = np.nan_to_num(arr, nan=14.0).astype(int)
        codes = np.clip(codes, 0, len(palette) - 1)
        rgb = palette[codes]
    else:
        # Compact blue-green-yellow-red ramp for viridis/turbo-like sections.
        stops = np.array(
            [[35, 34, 95], [42, 120, 142], [54, 184, 120], [240, 220, 80], [180, 35, 35]],
            dtype=float,
        )
        x = norm * (len(stops) - 1)
        lo = np.floor(x).astype(int)
        hi = np.clip(lo + 1, 0, len(stops) - 1)
        frac = (x - lo)[..., None]
        rgb = (stops[lo] * (1.0 - frac) + stops[hi] * frac).astype(np.uint8)

    rgb[~valid] = np.array([255, 255, 255], dtype=np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def plot_clear_lithofacies_section(
    deposits: dict[str, np.ndarray],
    lithofacies: np.ndarray,
    row_idx: int,
    output_dir: Path,
) -> None:
    """Draw lithofacies by preserved layer polygons, matching the clearer main-folder style."""
    row_idx = int(np.clip(row_idx, 0, lithofacies.shape[1] - 1))
    n_layers = lithofacies.shape[0]
    ncols = lithofacies.shape[2]
    cellside = float(deposits["cellside"])
    x_axis = np.arange(ncols) * cellside / 1000.0

    z_bot_all = deposits["preserved_base"][:, row_idx, :]
    z_top_all = deposits["preserved_top"][:, row_idx, :]
    thick_all = deposits["preserved_thickness"][:, row_idx, :]
    litho_row = lithofacies[:, row_idx, :]
    final_top = deposits["top_after"][-1, row_idx, :]
    upper_cap = np.asarray(final_top, dtype=float)

    colors = getattr(LITHO, "LITHOFACIES_COLORS")
    names = getattr(LITHO, "LITHOFACIES_NAMES")

    fig, ax = plt.subplots(figsize=(16, 6.5))
    half_dx = cellside / 2000.0
    for k in range(n_layers):
        for i in range(ncols):
            if thick_all[k, i] <= 1e-6:
                continue
            z_bot = min(z_bot_all[k, i], upper_cap[i])
            z_top = min(z_top_all[k, i], upper_cap[i])
            if z_top <= z_bot:
                continue
            code = int(litho_row[k, i])
            ax.fill_between(
                [x_axis[i] - half_dx, x_axis[i] + half_dx],
                z_bot,
                z_top,
                color=colors[code],
                linewidth=0,
                edgecolor="none",
            )

    used_codes = sorted(np.unique(litho_row[thick_all > 1e-6]).astype(int).tolist())
    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=colors[c], edgecolor="none", label=f"{c}: {names[c]}")
        for c in used_codes
    ]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
    visible_floor = float(np.nanmin(np.minimum(z_bot_all, z_top_all)))
    ax.set_ylim(visible_floor - 15.0, float(np.nanmax(upper_cap)) + 5.0)
    ax.set_xlabel("X (km)")
    ax.set_ylabel("Elevation (m)")
    ax.set_title(f"Clear lithofacies section from preserved layer geometry, row {row_idx}")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "clear_lithofacies_layer_section.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_clear_porosity_section(
    deposits: dict[str, np.ndarray],
    porosity: np.ndarray,
    row_idx: int,
    output_dir: Path,
) -> None:
    """Draw porosity by preserved layer polygons, not by enlarged voxels."""
    row_idx = int(np.clip(row_idx, 0, porosity.shape[1] - 1))
    n_layers = porosity.shape[0]
    ncols = porosity.shape[2]
    cellside = float(deposits["cellside"])
    x_axis = np.arange(ncols) * cellside / 1000.0

    z_bot_all = deposits["preserved_base"][:, row_idx, :]
    z_top_all = deposits["preserved_top"][:, row_idx, :]
    thick_all = deposits["preserved_thickness"][:, row_idx, :]
    final_top = deposits["top_after"][-1, row_idx, :]
    upper_cap = np.asarray(final_top, dtype=float)

    fig, ax = plt.subplots(figsize=(16, 6.5))
    cmap = plt.get_cmap("turbo")
    norm = plt.Normalize(vmin=0.04, vmax=0.32)
    half_dx = cellside / 2000.0
    for k in range(n_layers):
        for i in range(ncols):
            if thick_all[k, i] <= 1e-6 or not np.isfinite(porosity[k, row_idx, i]):
                continue
            z_bot = min(z_bot_all[k, i], upper_cap[i])
            z_top = min(z_top_all[k, i], upper_cap[i])
            if z_top <= z_bot:
                continue
            ax.fill_between(
                [x_axis[i] - half_dx, x_axis[i] + half_dx],
                z_bot,
                z_top,
                color=cmap(norm(porosity[k, row_idx, i])),
                linewidth=0,
                edgecolor="none",
            )

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    fig.colorbar(sm, ax=ax, pad=0.02, label="Porosity fraction")
    visible_floor = float(np.nanmin(np.minimum(z_bot_all, z_top_all)))
    ax.set_ylim(visible_floor - 15.0, float(np.nanmax(upper_cap)) + 5.0)
    ax.set_xlabel("X (km)")
    ax.set_ylabel("Elevation (m)")
    ax.set_title(f"Clear porosity section from preserved layer geometry, row {row_idx}")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "clear_porosity_layer_section.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_clear_rgt_layer_section(
    deposits: dict[str, np.ndarray],
    row_idx: int,
    output_dir: Path,
    mode: str,
) -> None:
    """Draw RGT by preserved layer polygons so the trend is not hidden by voxel rendering."""
    row_idx = int(np.clip(row_idx, 0, deposits["preserved_thickness"].shape[1] - 1))
    n_layers = deposits["preserved_thickness"].shape[0]
    ncols = deposits["preserved_thickness"].shape[2]
    cellside = float(deposits["cellside"])
    x_axis = np.arange(ncols) * cellside / 1000.0

    z_bot_all = deposits["preserved_base"][:, row_idx, :]
    z_top_all = deposits["preserved_top"][:, row_idx, :]
    thick_all = deposits["preserved_thickness"][:, row_idx, :]
    final_top = deposits["top_after"][-1, row_idx, :]
    upper_cap = np.asarray(final_top, dtype=float)
    values = deposits["time"].astype(float) if mode == "time" else np.arange(1, n_layers + 1, dtype=float)

    fig, ax = plt.subplots(figsize=(16, 6.5))
    cmap = plt.get_cmap("viridis")
    norm = plt.Normalize(vmin=float(values.min()), vmax=float(values.max()))
    half_dx = cellside / 2000.0
    for k in range(n_layers):
        for i in range(ncols):
            if thick_all[k, i] <= 1e-6:
                continue
            z_bot = min(z_bot_all[k, i], upper_cap[i])
            z_top = min(z_top_all[k, i], upper_cap[i])
            if z_top <= z_bot:
                continue
            ax.fill_between(
                [x_axis[i] - half_dx, x_axis[i] + half_dx],
                z_bot,
                z_top,
                color=cmap(norm(values[k])),
                linewidth=0,
                edgecolor="none",
            )

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    label = "RGT layer index" if mode == "layer_index" else "RGT time (ka)"
    fig.colorbar(sm, ax=ax, pad=0.02, label=label)
    visible_floor = float(np.nanmin(np.minimum(z_bot_all, z_top_all)))
    ax.set_ylim(visible_floor - 15.0, float(np.nanmax(upper_cap)) + 5.0)
    ax.set_xlabel("X (km)")
    ax.set_ylabel("Elevation (m)")
    ax.set_title(f"Clear RGT layer section from preserved geometry, row {row_idx}")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "clear_rgt_layer_section.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_dat_exports(paths: dict[str, Path], volumes: dict[str, np.ndarray], metadata: dict) -> None:
    """Export float32 .dat files in a simple C-order layout plus shape metadata."""
    for name, volume in volumes.items():
        np.asarray(volume, dtype=np.float32).tofile(paths["fsm_dat"] / f"{name}.dat")
    with open(paths["fsm_dat"] / "shape.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)


def load_reconstructed_npz(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(f"Missing reconstructed npz: {path}")
    data = np.load(path)
    deposits = {key: data[key] for key in data.files}
    required = [
        "cellside",
        "nrows",
        "ncols",
        "time",
        "top_after",
        "preserved_base",
        "preserved_top",
        "preserved_thickness",
        "sed1",
        "sed2",
        "sed3",
        "sed4",
        "depth_of_dep",
    ]
    missing = [key for key in required if key not in deposits]
    if missing:
        raise ValueError(f"Reconstructed npz is missing required arrays: {missing}")
    deposits["cellside"] = float(np.asarray(deposits["cellside"]))
    deposits["nrows"] = int(np.asarray(deposits["nrows"]))
    deposits["ncols"] = int(np.asarray(deposits["ncols"]))
    return deposits


def run_pipeline(args: argparse.Namespace) -> int:
    paths = make_dirs(args.output_dir)

    if args.recon is not None:
        deposits = load_reconstructed_npz(args.recon)
        header = {
            "cellside": float(deposits["cellside"]),
            "nrows": int(deposits["nrows"]),
            "ncols": int(deposits["ncols"]),
            "sed_diameters": deposits.get("sed_diameters", np.array([1.0, 0.1, 0.01, 0.001])),
        }
        np.savez_compressed(paths["root"] / "reconstructed_data.npz", **deposits)
        steps = None
    else:
        header, steps = RECON.parse_kvl(args.input)
        deposits = RECON.reconstruct_deposits(header, steps)
        deposits["cellside"] = float(header["cellside"])
        deposits["nrows"] = int(header["nrows"])
        deposits["ncols"] = int(header["ncols"])
        RECON.save_npz(header, deposits, paths["root"] / "reconstructed_data.npz")
    if args.make_profile_figures and steps is not None:
        RECON.plot_profile(header, steps, deposits, args.profile_row, paths["figures"])

    lithofacies = LITHO.classify_all(deposits)
    LITHO.save_litho_npz(lithofacies, paths["root"] / "lithofacies.npz")
    depositional_facies = DEPFAC.classify_depositional_facies(deposits, lithofacies)
    DEPFAC.save_depositional_npz(depositional_facies, paths["root"] / "depositional_facies.npz")
    if args.make_profile_figures:
        LITHO.plot_sediment_attributes(deposits, args.profile_row, paths["figures"])
        LITHO.plot_lithofacies_section(deposits, lithofacies, args.profile_row, paths["figures"])
        LITHO.plot_lithofacies_volume(deposits, lithofacies, paths["figures"])

    layer_phi = PORO.build_layer_porosity(deposits, lithofacies)
    layer_perm = PORO.build_layer_permeability(layer_phi, lithofacies, deposits["preserved_thickness"])

    active = deposits["preserved_thickness"] > 1e-6
    z_min = float(np.nanmin(np.where(active, deposits["preserved_base"], np.nan)))
    z_max = float(np.nanmax(deposits["top_after"][-1]))
    z_coords = np.arange(z_min + args.dz / 2.0, z_max, args.dz, dtype=np.float32)

    poro_volume, _ = PORO.build_regular_property_volume(
        deposits["preserved_base"],
        deposits["preserved_top"],
        deposits["preserved_thickness"],
        layer_phi,
        z_min=z_min,
        z_max=z_max,
        dz=args.dz,
    )
    perm_volume, _ = PORO.build_regular_property_volume(
        deposits["preserved_base"],
        deposits["preserved_top"],
        deposits["preserved_thickness"],
        layer_perm,
        z_min=z_min,
        z_max=z_max,
        dz=args.dz,
    )
    litho_volume = build_regular_lithofacies_volume(
        deposits["preserved_base"],
        deposits["preserved_top"],
        deposits["preserved_thickness"],
        lithofacies,
        z_coords,
    )
    depositional_volume = build_regular_lithofacies_volume(
        deposits["preserved_base"],
        deposits["preserved_top"],
        deposits["preserved_thickness"],
        depositional_facies,
        z_coords,
    )
    rgt_volume = build_rgt_volume(
        deposits,
        z_coords,
        mode=args.rgt_mode,
        normalize=not args.rgt_raw,
        flip_z=args.flip_rgt_z,
    )

    ny = int(header["nrows"])
    nx = int(header["ncols"])
    cellside = float(header["cellside"])
    x_coords = (np.arange(nx, dtype=np.float32) * cellside / 1000.0)
    y_coords = (np.arange(ny, dtype=np.float32) * cellside / 1000.0)

    poro_filled = fill_nans_by_column(poro_volume, fill_value=args.background_porosity)
    rho_volume, vp_volume, impedance = biot_gassmann_impedance(poro_filled)
    if args.seismic_mode == "smooth_elastic":
        rho_for_seismic, vp_for_seismic, impedance_for_seismic, phi_for_seismic = build_smooth_elastic_model(
            poro_volume,
            litho_volume,
            z_coords,
            args,
        )
    else:
        rho_for_seismic = rho_volume
        vp_for_seismic = vp_volume
        phi_for_seismic = poro_filled
        impedance_for_seismic = smooth_volume_xy_z(
            impedance,
            sigma_y=args.impedance_smooth_y,
            sigma_x=args.impedance_smooth_x,
            sigma_z=args.impedance_smooth_z,
        )
    depth_reflectivity, depth_seismic = convolve_depth_reflectivity(impedance_for_seismic, dz=args.dz, fpeak=args.fpeak)

    rgt_time, impedance_time = depth_to_time_volume(
        vp_for_seismic,
        [fill_nans_by_column(rgt_volume, fill_value=0.0), impedance_for_seismic],
        dz=args.dz,
        dt=args.dt,
        nt=args.nt,
    )
    reflectivity_time = reflectivity_from_impedance(impedance_time)
    seismic_time = convolve_time_reflectivity(reflectivity_time, dt=args.dt, fpeak=args.fpeak)

    np.save(paths["volumes"] / "rgt_volume.npy", rgt_volume)
    np.save(paths["volumes"] / "lithofacies_volume.npy", litho_volume)
    np.save(paths["volumes"] / "depositional_facies_volume.npy", depositional_volume)
    np.save(paths["volumes"] / "porosity_volume.npy", poro_volume.astype(np.float32))
    np.save(paths["volumes"] / "permeability_volume_md.npy", perm_volume.astype(np.float32))
    np.save(paths["volumes"] / "rho_volume.npy", rho_volume)
    np.save(paths["volumes"] / "vp_volume_km_s.npy", vp_volume)
    np.save(paths["volumes"] / "impedance_volume.npy", impedance)
    np.save(paths["volumes"] / "rho_for_seismic_volume.npy", rho_for_seismic)
    np.save(paths["volumes"] / "vp_for_seismic_volume_km_s.npy", vp_for_seismic)
    np.save(paths["volumes"] / "porosity_for_seismic_volume.npy", phi_for_seismic)
    np.save(paths["volumes"] / "impedance_for_seismic_volume.npy", impedance_for_seismic)
    np.save(paths["volumes"] / "depth_reflectivity_volume.npy", depth_reflectivity)
    np.save(paths["volumes"] / "depth_seismic_volume.npy", depth_seismic)
    np.save(paths["volumes"] / "time_rgt_volume.npy", rgt_time)
    np.save(paths["volumes"] / "time_impedance_volume.npy", impedance_time)
    np.save(paths["volumes"] / "time_reflectivity_volume.npy", reflectivity_time)
    np.save(paths["volumes"] / "seismic_volume.npy", seismic_time)
    np.save(paths["volumes"] / "x_coords_km.npy", x_coords)
    np.save(paths["volumes"] / "y_coords_km.npy", y_coords)
    np.save(paths["volumes"] / "z_coords_m.npy", z_coords)
    t_coords_ms = np.arange(args.nt, dtype=np.float32) * args.dt * 1000.0
    np.save(paths["volumes"] / "t_coords_ms.npy", t_coords_ms)

    np.savez_compressed(
        paths["root"] / "porosity_model.npz",
        porosity=layer_phi,
        permeability_md=layer_perm,
        lithofacies=lithofacies,
        depositional_facies=depositional_facies,
        preserved_base=deposits["preserved_base"],
        preserved_top=deposits["preserved_top"],
        preserved_thickness=deposits["preserved_thickness"],
        z_coords=z_coords,
        voxel_dz=args.dz,
        volume_shape=np.array(poro_volume.shape, dtype=int),
    )

    metadata = {
        "layout": "numpy C-order, shape (ny, nx, nz)",
        "shape": [int(ny), int(nx), int(len(z_coords))],
        "dz_m": float(args.dz),
        "dt_s": float(args.dt),
        "nt": int(args.nt),
        "cellside_m": cellside,
        "voxelization": "overlap_weighted",
        "rgt_mode": args.rgt_mode,
        "rgt_units": "raw" if args.rgt_raw else "normalized_0_1",
        "rgt_flip_z": bool(args.flip_rgt_z),
        "depositional_facies": {
            "classes": DEPFAC.DEPOSITIONAL_FACIES_NAMES,
            "rule": (
                "derived from lithofacies, sand/mud ratio, preserved thickness, "
                "source-distance proxy and simple connected-component geometry"
            ),
        },
        "seismic_mode": args.seismic_mode,
        "impedance_smooth_sigma": [
            float(args.impedance_smooth_y),
            float(args.impedance_smooth_x),
            float(args.impedance_smooth_z),
        ],
        "input": str(args.recon if args.recon is not None else args.input),
    }
    save_dat_exports(
        paths,
        {
            "Rgt3d": rgt_volume,
            "Poro3d": poro_volume,
            "Lithofacies3d": litho_volume,
            "DepositionalFacies3d": depositional_volume,
            "TimeRgt3d": rgt_time,
            "Seismic3d": seismic_time,
        },
        metadata,
    )

    plot_inline_section(
        rgt_volume,
        z_coords,
        x_coords,
        args.profile_row,
        f"RGT volume section, row {args.profile_row}",
        paths["figures"] / "rgt_section.png",
        cmap="viridis",
    )
    plot_inline_section(
        litho_volume,
        z_coords,
        x_coords,
        args.profile_row,
        f"Lithofacies volume section, row {args.profile_row}",
        paths["figures"] / "lithofacies_volume_section.png",
        cmap="tab20",
        vmin=0,
        vmax=14,
    )
    plot_inline_section(
        poro_volume,
        z_coords,
        x_coords,
        args.profile_row,
        f"Porosity volume section, row {args.profile_row}",
        paths["figures"] / "porosity_volume_section.png",
        cmap="turbo",
        vmin=0.04,
        vmax=0.32,
    )
    depth_seis_clip = float(np.nanpercentile(np.abs(depth_seismic), 98)) if np.any(np.isfinite(depth_seismic)) else 1.0
    plot_inline_section(
        depth_seismic,
        z_coords,
        x_coords,
        args.profile_row,
        f"Depth-domain synthetic seismic check, row {args.profile_row}, fpeak={args.fpeak:g} Hz",
        paths["figures"] / "depth_synthetic_seismic_section.png",
        cmap="gray",
        vmin=-depth_seis_clip,
        vmax=depth_seis_clip,
    )
    seis_clip = float(np.nanpercentile(np.abs(seismic_time), 98)) if np.any(np.isfinite(seismic_time)) else 1.0
    plot_inline_section(
        seismic_time,
        t_coords_ms,
        x_coords,
        args.profile_row,
        f"Time-domain synthetic seismic section, row {args.profile_row}, fpeak={args.fpeak:g} Hz",
        paths["figures"] / "synthetic_seismic_section.png",
        cmap="gray",
        vmin=-seis_clip,
        vmax=seis_clip,
    )

    if HAS_MATPLOTLIB and not args.skip_clear_layer_figures:
        plot_clear_lithofacies_section(deposits, lithofacies, args.profile_row, paths["figures"])
        plot_clear_porosity_section(deposits, layer_phi, args.profile_row, paths["figures"])
        plot_clear_rgt_layer_section(deposits, args.profile_row, paths["figures"], mode=args.rgt_mode)

    summary = {
        **metadata,
        "z_min_m": float(z_coords[0]) if len(z_coords) else None,
        "z_max_m": float(z_coords[-1]) if len(z_coords) else None,
        "valid_voxels": int(np.isfinite(poro_volume).sum()),
        "porosity_min": float(np.nanmin(poro_volume)),
        "porosity_max": float(np.nanmax(poro_volume)),
        "seismic_min": float(np.nanmin(seismic_time)),
        "seismic_max": float(np.nanmax(seismic_time)),
    }
    with open(paths["root"] / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=" * 72)
    print("RGT / lithofacies / porosity / seismic volumes ready")
    print(f"input              = {args.recon if args.recon is not None else args.input}")
    print(f"output_dir         = {args.output_dir}")
    print(f"volume shape       = {poro_volume.shape} (ny, nx, nz)")
    print(f"z range            = {summary['z_min_m']:.2f} ~ {summary['z_max_m']:.2f} m")
    print(f"valid voxels       = {summary['valid_voxels']:,}")
    print(f"figures            = {paths['figures']}")
    print(f"numpy volumes      = {paths['volumes']}")
    print(f"float32 dat export = {paths['fsm_dat']}")
    print("=" * 72)
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build 3D RGT, lithofacies, porosity, and synthetic seismic from a SedSimple .kvl output."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="SedSimple output .kvl file")
    parser.add_argument("--recon", type=Path, default=None, help="Existing reconstructed_data.npz path; skips .kvl parsing")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output directory")
    parser.add_argument("--dz", type=float, default=2.0, help="Vertical voxel size in meters")
    parser.add_argument("--dt", type=float, default=0.002, help="Time sample interval in seconds for depth-to-time seismic")
    parser.add_argument("--nt", type=int, default=320, help="Number of time samples for depth-to-time seismic")
    parser.add_argument("--profile-row", type=int, default=20, help="Y row used for section figures")
    parser.add_argument(
        "--seismic-mode",
        choices=["biot", "smooth_elastic"],
        default="smooth_elastic",
        help="Elastic model used for seismic; smooth_elastic builds a continuous seismic-scale model",
    )
    parser.add_argument("--fpeak", type=float, default=20.0, help="Ricker wavelet peak frequency in Hz")
    parser.add_argument("--impedance-smooth-y", type=float, default=1.0, help="Gaussian smoothing sigma in Y samples before seismic")
    parser.add_argument("--impedance-smooth-x", type=float, default=2.5, help="Gaussian smoothing sigma in X samples before seismic")
    parser.add_argument("--impedance-smooth-z", type=float, default=1.2, help="Gaussian smoothing sigma in Z samples before seismic")
    parser.add_argument("--elastic-smooth-y", type=float, default=1.2, help="Smoothing sigma in Y samples for smooth_elastic inputs")
    parser.add_argument("--elastic-smooth-x", type=float, default=4.0, help="Smoothing sigma in X samples for smooth_elastic inputs")
    parser.add_argument("--elastic-smooth-z", type=float, default=5.0, help="Smoothing sigma in Z samples for smooth_elastic inputs")
    parser.add_argument("--elastic-phi-ref", type=float, default=0.18, help="Reference porosity for smooth_elastic velocity trend")
    parser.add_argument("--elastic-vp0", type=float, default=1.95, help="Base Vp in km/s for smooth_elastic")
    parser.add_argument("--elastic-vp-depth-gradient", type=float, default=0.00055, help="Vp increase per meter burial in km/s/m")
    parser.add_argument("--elastic-vp-phi-coeff", type=float, default=1.8, help="Vp sensitivity to porosity fraction in km/s")
    parser.add_argument("--elastic-vp-mud-bonus", type=float, default=0.10, help="Vp increment for mud-rich trend in km/s")
    parser.add_argument("--elastic-vp-sand-softening", type=float, default=0.08, help="Vp decrement for sand-rich trend in km/s")
    parser.add_argument("--elastic-vp-min", type=float, default=1.65, help="Minimum smooth_elastic Vp in km/s")
    parser.add_argument("--elastic-vp-max", type=float, default=3.25, help="Maximum smooth_elastic Vp in km/s")
    parser.add_argument("--elastic-rho0", type=float, default=2.05, help="Base density in g/cc for smooth_elastic")
    parser.add_argument("--elastic-rho-depth-gradient", type=float, default=0.00018, help="Density increase per meter burial in g/cc/m")
    parser.add_argument("--elastic-rho-phi-coeff", type=float, default=0.85, help="Density sensitivity to porosity fraction in g/cc")
    parser.add_argument("--elastic-rho-mud-bonus", type=float, default=0.04, help="Density increment for mud-rich trend in g/cc")
    parser.add_argument("--elastic-rho-sand-softening", type=float, default=0.03, help="Density decrement for sand-rich trend in g/cc")
    parser.add_argument("--elastic-rho-min", type=float, default=1.85, help="Minimum smooth_elastic density in g/cc")
    parser.add_argument("--elastic-rho-max", type=float, default=2.55, help="Maximum smooth_elastic density in g/cc")
    parser.add_argument("--background-porosity", type=float, default=0.12, help="Fill value used outside deposits for impedance continuity")
    parser.add_argument(
        "--rgt-mode",
        choices=["layer_index", "time"],
        default="layer_index",
        help="RGT source values before vertical interpolation; layer_index mirrors huig2hh",
    )
    parser.add_argument("--rgt-raw", action="store_true", help="Save raw RGT values instead of normalized 0..1")
    parser.add_argument("--flip-rgt-z", action="store_true", help="Flip RGT vertically after interpolation, matching huig2hh axis flip")
    parser.add_argument(
        "--make-profile-figures",
        action="store_true",
        help="Also generate the original 05/06 profile figures; slower but useful for QA",
    )
    parser.add_argument(
        "--skip-clear-layer-figures",
        action="store_true",
        help="Skip layer-boundary section figures that follow the main-folder visualization style",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.recon is None and not args.input.exists():
        raise FileNotFoundError(f"Missing input .kvl file: {args.input}")
    return run_pipeline(args)


if __name__ == "__main__":
    raise SystemExit(main())
