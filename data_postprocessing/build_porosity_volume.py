from __future__ import annotations

"""
Build a present-day porosity model from the preserved stratigraphic model.

Inputs:
- output/analysis/reconstructed_data.npz
- output/analysis/lithofacies.npz

Outputs:
- output/analysis/porosity_model.npz
- output/analysis/figure8_porosity_section.png
- output/analysis/porosity_histogram.png
- output/analysis/porosity_by_facies.png
- output/analysis/porosity_volume/*.npy

Property workflow:
1. Base porosity range controlled by lithofacies
2. Burial compaction correction
3. Shale-volume penalty using clay+silt proxy
4. Sand-ratio bonus
5. Small deterministic heterogeneity term
6. Permeability estimated from facies KLOGH ranges and porosity position
"""

from pathlib import Path
import argparse

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors


ROOT = Path("D:/4.23")
ANALYSIS_DIR = ROOT / "output/analysis"
RECON_NPZ = ANALYSIS_DIR / "reconstructed_data.npz"
LITHO_NPZ = ANALYSIS_DIR / "lithofacies.npz"
PORO_NPZ = ANALYSIS_DIR / "porosity_model.npz"
PROFILE_ROW = 20

EXPORT_DIR = ANALYSIS_DIR / "porosity_volume"
EXPORT_DIR.mkdir(parents=True, exist_ok=True)

# Match the voxel resolution used in the lithofacies viewer.
VOXEL_DZ = 2.0
RNG_SEED = 20260426

# Global coefficients for porosity estimation.
BURIAL_COEFF = 0.040   # porosity loss per km burial
VSH_COEFF = 0.120      # penalty from shale volume proxy
SAND_COEFF = 0.040     # bonus from total sand ratio
HETERO_STD = 0.012     # small deterministic heterogeneity
PERM_LOG_STD = 0.10    # log10(md) heterogeneity

# Reference variogram guidance from the paper for later Petrel work.
VARIOGRAM_MAJOR_RANGE_M = 1400.0
VARIOGRAM_MINOR_RANGE_M = 400.0
VARIOGRAM_AZIMUTH_DEG = 240.0
VARIOGRAM_SILL = 0.75

# Facies-controlled property ranges from the paper's Table 4.
# Values are fractions, not percent.
FACIES_PHI_RANGES = {
    0:  (0.08, 0.11),  # Marine shale
    1:  (0.08, 0.13),  # Muddy shallow bay fill
    2:  (0.16, 0.24),  # Sandy shallow bay fill
    3:  (0.18, 0.22),  # Channel fill sandstone
    4:  (0.10, 0.23),  # Distal lower shoreface
    5:  (0.17, 0.24),  # Proximal/middle shoreface
    6:  (0.21, 0.26),  # Upper shoreface
    7:  (0.09, 0.17),  # Distal mouth bar
    8:  (0.19, 0.21),  # Proximal mouth bar
    9:  (0.15, 0.20),  # Tide-influenced sandstone
    10: (0.19, 0.21),  # Fluvial sandstone
    11: (0.001, 0.001),  # Coal
    12: (0.04, 0.12),  # Coastal plain fines
    13: (0.08, 0.10),  # Marine mudstone
    14: (0.06, 0.12),  # Unclassified fallback
}

FACIES_PERM_RANGES_MD = {
    0:  (10.02, 16.1),
    1:  (23.85, 102.3),
    2:  (100.0, 398.7),
    3:  (400.01, 889.7),
    4:  (120.5, 170.3),
    5:  (80.2, 412.5),
    6:  (650.2, 1023.7),
    7:  (170.5, 223.1),
    8:  (130.5, 314.3),
    9:  (220.0, 512.6),
    10: (180.5, 691.8),
    11: (0.001, 0.001),
    12: (5.2, 34.6),
    13: (6.0, 15.2),
    14: (5.0, 40.0),
}

LITHOFACIES_NAMES = [
    "Marine shale",
    "Muddy shallow bay fill",
    "Sandy shallow bay fill",
    "Channel fill sandstone",
    "Lower shoreface",
    "Middle shoreface",
    "Upper shoreface",
    "Distal mouth bar",
    "Proximal mouth bar",
    "Tide-influenced sandstone",
    "Fluvial channel sandstone",
    "Coal",
    "Coastal plain fines",
    "Marine mudstone",
    "Unclassified",
]


def build_upper_cap(final_top: np.ndarray) -> np.ndarray:
    """Use the final top surface as the visual upper bound."""
    return np.asarray(final_top, dtype=float)


def clip_profile_to_cap(values: np.ndarray, upper_cap: np.ndarray) -> np.ndarray:
    return np.minimum(values, upper_cap)


def load_inputs() -> tuple[dict, np.ndarray]:
    if not RECON_NPZ.exists():
        raise FileNotFoundError(f"Missing file: {RECON_NPZ}")
    if not LITHO_NPZ.exists():
        raise FileNotFoundError(f"Missing file: {LITHO_NPZ}")

    recon_npz = np.load(RECON_NPZ)
    litho_npz = np.load(LITHO_NPZ)
    deposits = {k: recon_npz[k] for k in recon_npz.files}
    litho = litho_npz["lithofacies"]
    return deposits, litho


def facies_bounds(litho: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    phi_min = np.zeros_like(litho, dtype=float)
    phi_max = np.zeros_like(litho, dtype=float)
    for code, (lo, hi) in FACIES_PHI_RANGES.items():
        mask = litho == code
        phi_min[mask] = lo
        phi_max[mask] = hi
    return phi_min, phi_max


def build_layer_porosity(deposits: dict, litho: np.ndarray) -> np.ndarray:
    preserved_thickness = deposits["preserved_thickness"]
    preserved_base = deposits["preserved_base"]
    preserved_top = deposits["preserved_top"]
    final_top = deposits["top_after"][-1]

    sc = deposits["sed1"]
    sf = deposits["sed2"]
    si = deposits["sed3"]
    cl = deposits["sed4"]

    active = preserved_thickness > 1e-6
    z_center = 0.5 * (preserved_base + preserved_top)
    burial_km = np.maximum(final_top[None, :, :] - z_center, 0.0) / 1000.0

    vsh = np.clip(cl + 0.5 * si, 0.0, 1.0)
    sand_ratio = np.clip(sc + sf, 0.0, 1.0)

    phi_min, phi_max = facies_bounds(litho)

    # Place the base porosity within the facies range using sandiness.
    base_weight = np.clip(0.15 + 0.85 * sand_ratio - 0.35 * vsh, 0.0, 1.0)
    phi_base = phi_min + (phi_max - phi_min) * base_weight

    rng = np.random.default_rng(RNG_SEED)
    hetero = rng.normal(0.0, HETERO_STD, size=litho.shape)
    hetero += 0.006 * np.sin(8.0 * sand_ratio + 4.0 * vsh)

    phi = (
        phi_base
        - BURIAL_COEFF * burial_km
        - VSH_COEFF * vsh
        + SAND_COEFF * sand_ratio
        + hetero
    )

    # Make mud-rich facies compact slightly more.
    mud_mask = np.isin(litho, [0, 1, 12, 13, 14])
    phi[mud_mask] -= 0.010 * burial_km[mud_mask]

    # Keep coal conservative but not zero.
    coal_mask = litho == 11
    phi[coal_mask] = np.clip(phi[coal_mask], 0.03, 0.08)

    phi = np.clip(phi, phi_min, phi_max)
    phi = np.where(active, phi, np.nan)
    return phi


def build_regular_property_volume(
    preserved_base: np.ndarray,
    preserved_top: np.ndarray,
    preserved_thickness: np.ndarray,
    prop: np.ndarray,
    z_min: float,
    z_max: float,
    dz: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert layer-based property values into a regular voxel volume.

    A layer can be thinner than ``dz`` and fall between two voxel centers.  The
    older center-sampling rule silently dropped those layers.  Here each voxel
    stores the thickness-weighted average of all preserved layers that overlap
    the voxel cell interval.
    """
    _, ny, nx = prop.shape
    z_coords = np.arange(z_min + dz / 2.0, z_max, dz, dtype=float)
    nz = len(z_coords)
    accum = np.zeros((ny, nx, nz), dtype=float)
    weight = np.zeros((ny, nx, nz), dtype=float)

    for k in range(prop.shape[0]):
        thick = preserved_thickness[k]
        if not np.any(thick > 1e-6):
            continue
        z_bot = preserved_base[k]
        z_top = preserved_top[k]
        val = prop[k]

        for j in range(ny):
            active = np.where(thick[j] > 1e-6)[0]
            for i in active:
                value = val[j, i]
                if not np.isfinite(value):
                    continue
                bottom = float(z_bot[j, i])
                top = float(z_top[j, i])
                if not np.isfinite(bottom) or not np.isfinite(top) or top <= bottom:
                    continue
                iz0 = max(0, int(np.floor((bottom - z_min) / dz)))
                iz1 = min(nz, int(np.ceil((top - z_min) / dz)))
                for iz in range(iz0, iz1):
                    cell_bot = z_min + iz * dz
                    cell_top = cell_bot + dz
                    overlap = min(top, cell_top) - max(bottom, cell_bot)
                    if overlap > 1e-9:
                        accum[j, i, iz] += float(value) * overlap
                        weight[j, i, iz] += overlap

    volume = np.full((ny, nx, nz), np.nan, dtype=float)
    np.divide(accum, weight, out=volume, where=weight > 0.0)
    return volume, z_coords


def save_volume_exports(volume: np.ndarray, x_coords: np.ndarray, y_coords: np.ndarray, z_coords: np.ndarray) -> None:
    np.save(EXPORT_DIR / "porosity_volume.npy", volume)
    np.save(EXPORT_DIR / "x_coords.npy", x_coords)
    np.save(EXPORT_DIR / "y_coords.npy", y_coords)
    np.save(EXPORT_DIR / "z_coords.npy", z_coords)


def permeability_bounds(litho: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    k_min = np.zeros_like(litho, dtype=float)
    k_max = np.zeros_like(litho, dtype=float)
    for code, (lo, hi) in FACIES_PERM_RANGES_MD.items():
        mask = litho == code
        k_min[mask] = lo
        k_max[mask] = hi
    return k_min, k_max


def build_layer_permeability(phi: np.ndarray, litho: np.ndarray, thickness: np.ndarray) -> np.ndarray:
    phi_min, phi_max = facies_bounds(litho)
    k_min, k_max = permeability_bounds(litho)
    rng = np.random.default_rng(RNG_SEED + 1)

    phi_span = np.maximum(phi_max - phi_min, 1e-6)
    phi_pos = np.clip((phi - phi_min) / phi_span, 0.0, 1.0)

    logk_min = np.log10(np.maximum(k_min, 1e-6))
    logk_max = np.log10(np.maximum(k_max, 1e-6))
    logk = logk_min + phi_pos * (logk_max - logk_min)
    logk += rng.normal(0.0, PERM_LOG_STD, size=litho.shape)

    perm = 10.0 ** logk
    perm = np.clip(perm, k_min, k_max)
    perm = np.where(thickness > 1e-6, perm, np.nan)
    return perm


def save_npz(
    deposits: dict,
    litho: np.ndarray,
    phi: np.ndarray,
    perm: np.ndarray,
    volume: np.ndarray,
    perm_volume: np.ndarray,
    z_coords: np.ndarray,
) -> None:
    np.savez_compressed(
        PORO_NPZ,
        porosity=phi,
        permeability_md=perm,
        lithofacies=litho,
        preserved_base=deposits["preserved_base"],
        preserved_top=deposits["preserved_top"],
        preserved_thickness=deposits["preserved_thickness"],
        z_coords=z_coords,
        voxel_dz=VOXEL_DZ,
        burial_coeff=BURIAL_COEFF,
        vsh_coeff=VSH_COEFF,
        sand_coeff=SAND_COEFF,
        hetero_std=HETERO_STD,
        perm_log_std=PERM_LOG_STD,
        variogram_major_range_m=VARIOGRAM_MAJOR_RANGE_M,
        variogram_minor_range_m=VARIOGRAM_MINOR_RANGE_M,
        variogram_azimuth_deg=VARIOGRAM_AZIMUTH_DEG,
        variogram_sill=VARIOGRAM_SILL,
        volume_shape=np.array(volume.shape, dtype=int),
        perm_volume_shape=np.array(perm_volume.shape, dtype=int),
    )


def plot_porosity_section(deposits: dict, phi: np.ndarray, row_idx: int) -> None:
    cellside = float(deposits["cellside"])
    x_axis = np.arange(int(deposits["ncols"]), dtype=float) * cellside / 1000.0
    top_before = deposits["preserved_base"][:, row_idx, :]
    top_after = deposits["preserved_top"][:, row_idx, :]
    thickness = deposits["preserved_thickness"][:, row_idx, :]
    final_top = deposits["top_after"][-1, row_idx, :]
    upper_cap = build_upper_cap(final_top)

    fig, ax = plt.subplots(figsize=(14, 6))
    cmap = plt.get_cmap("turbo")
    norm = colors.Normalize(vmin=0.04, vmax=0.34)

    half_dx = cellside / 2000.0
    for k in range(phi.shape[0]):
        for i in range(phi.shape[2]):
            if thickness[k, i] <= 1e-6 or np.isnan(phi[k, row_idx, i]):
                continue
            cell_cap = upper_cap[i]
            z_bot = min(top_before[k, i], cell_cap)
            z_top = min(top_after[k, i], cell_cap)
            if z_top <= z_bot:
                continue
            ax.fill_between(
                [x_axis[i] - half_dx, x_axis[i] + half_dx],
                z_bot,
                z_top,
                color=cmap(norm(phi[k, row_idx, i])),
                edgecolor="none",
            )

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.02)
    cbar.set_label("Porosity fraction")

    visible_floor = float(np.nanmin(np.minimum(top_before, top_after)))
    ax.set_ylim(visible_floor - 15.0, float(np.max(upper_cap)) + 5.0)
    ax.set_xlabel("X (km)")
    ax.set_ylabel("Elevation (m)")
    ax.set_title(f"Present-day porosity section — row {row_idx}")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    out = ANALYSIS_DIR / "figure8_porosity_section.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[Plot] Saved {out}")


def plot_porosity_histogram(phi: np.ndarray) -> None:
    vals = phi[np.isfinite(phi)]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(vals, bins=30, color="#4682B4", edgecolor="white")
    ax.set_xlabel("Porosity fraction")
    ax.set_ylabel("Cell count")
    ax.set_title("Present-day preserved porosity distribution")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    out = ANALYSIS_DIR / "porosity_histogram.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[Plot] Saved {out}")


def plot_porosity_by_facies(phi: np.ndarray, litho: np.ndarray, thickness: np.ndarray) -> None:
    codes = sorted(np.unique(litho[thickness > 1e-6]).tolist())
    means = []
    labels = []
    for code in codes:
        mask = (litho == code) & (thickness > 1e-6) & np.isfinite(phi)
        if not np.any(mask):
            continue
        means.append(float(np.nanmean(phi[mask])))
        labels.append(f"{code}\n{LITHOFACIES_NAMES[code]}")

    fig, ax = plt.subplots(figsize=(12, 5))
    bars = ax.bar(np.arange(len(means)), means, color="#CD853F", edgecolor="black", linewidth=0.5)
    ax.set_xticks(np.arange(len(means)))
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_ylabel("Mean porosity")
    ax.set_title("Mean present-day porosity by lithofacies")
    ax.set_ylim(0.0, max(means) * 1.20 if means else 0.35)
    ax.grid(axis="y", alpha=0.2)
    for bar, mean in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2.0, mean + 0.003, f"{mean:.3f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    out = ANALYSIS_DIR / "porosity_by_facies.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[Plot] Saved {out}")


def main() -> int:
    global ANALYSIS_DIR, RECON_NPZ, LITHO_NPZ, PORO_NPZ, EXPORT_DIR
    parser = argparse.ArgumentParser(description="Build present-day porosity and permeability volumes from reconstructed stratigraphy.")
    parser.add_argument("--recon", type=Path, default=RECON_NPZ, help="reconstructed_data.npz path")
    parser.add_argument("--litho", type=Path, default=LITHO_NPZ, help="lithofacies.npz path")
    parser.add_argument("--output-dir", type=Path, default=ANALYSIS_DIR, help="Directory for porosity outputs")
    parser.add_argument("--profile-row", type=int, default=PROFILE_ROW, help="Row index for the porosity section")
    args = parser.parse_args()
    ANALYSIS_DIR = args.output_dir
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    RECON_NPZ = args.recon
    LITHO_NPZ = args.litho
    PORO_NPZ = ANALYSIS_DIR / "porosity_model.npz"
    EXPORT_DIR = ANALYSIS_DIR / "porosity_volume"
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)

    deposits, litho = load_inputs()
    phi = build_layer_porosity(deposits, litho)
    perm = build_layer_permeability(phi, litho, deposits["preserved_thickness"])

    preserved_thickness = deposits["preserved_thickness"]
    preserved_base = deposits["preserved_base"]
    preserved_top = deposits["preserved_top"]

    z_min = float(np.nanmin(np.where(preserved_thickness > 0, preserved_base, np.nan)))
    z_max = float(np.nanmax(deposits["top_after"][-1]))

    volume, z_coords = build_regular_property_volume(
        preserved_base,
        preserved_top,
        preserved_thickness,
        phi,
        z_min=z_min,
        z_max=z_max,
        dz=VOXEL_DZ,
    )
    perm_volume, _ = build_regular_property_volume(
        preserved_base,
        preserved_top,
        preserved_thickness,
        perm,
        z_min=z_min,
        z_max=z_max,
        dz=VOXEL_DZ,
    )

    ny = int(deposits["nrows"])
    nx = int(deposits["ncols"])
    cellside = float(deposits["cellside"])
    x_coords = np.arange(nx, dtype=float) * cellside / 1000.0
    y_coords = np.arange(ny, dtype=float) * cellside / 1000.0

    save_volume_exports(volume, x_coords, y_coords, z_coords)
    np.save(EXPORT_DIR / "permeability_volume_md.npy", perm_volume)
    save_npz(deposits, litho, phi, perm, volume, perm_volume, z_coords)
    plot_porosity_section(deposits, phi, args.profile_row)
    plot_porosity_histogram(phi)
    plot_porosity_by_facies(phi, litho, preserved_thickness)

    vals = phi[np.isfinite(phi)]
    kvals = perm[np.isfinite(perm)]
    print("=" * 68)
    print("Present-day porosity model ready")
    print(f"layer porosity shape = {phi.shape}")
    print(f"voxel volume shape   = {volume.shape} (ny, nx, nz)")
    print(f"porosity range       = {np.nanmin(vals):.3f} ~ {np.nanmax(vals):.3f}")
    print(f"mean porosity        = {np.nanmean(vals):.3f}")
    print(f"perm range (mD)      = {np.nanmin(kvals):.3f} ~ {np.nanmax(kvals):.3f}")
    print(f"mean perm (mD)       = {np.nanmean(kvals):.3f}")
    print(f"saved npz            = {PORO_NPZ}")
    print(f"saved volume dir     = {EXPORT_DIR}")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
