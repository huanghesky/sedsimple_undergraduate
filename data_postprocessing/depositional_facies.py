#!/usr/bin/env python3
"""Build depositional facies labels from SedSimple lithofacies and attributes.

The depositional-facies label is a genetic interpretation layer above the
15-class lithofacies label.  It uses lithofacies, sediment grain-size mix,
preserved thickness, source-distance proxy and simple plan-view geometry.

Codes:
  0 offshore/prodelta mud
  1 bay/lagoon fill
  2 shoreface sand
  3 mouth bar / delta front / lobe
  4 channel / distributary channel sand
  5 tide-influenced sand
  6 coastal plain / swamp
  7 uncertain / mixed
"""

from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np


DEPOSITIONAL_FACIES_NAMES = [
    "Offshore/prodelta mud",
    "Bay/lagoon fill",
    "Shoreface sand",
    "Mouth bar/delta front/lobe",
    "Channel/distributary channel sand",
    "Tide-influenced sand",
    "Coastal plain/swamp",
    "Uncertain/mixed",
]

DEPOSITIONAL_FACIES_COLORS = [
    "#5b6c8c",  # 0 offshore/prodelta mud
    "#78b7c5",  # 1 bay/lagoon fill
    "#f6d55c",  # 2 shoreface sand
    "#f28e2b",  # 3 mouth bar/delta front/lobe
    "#d62728",  # 4 channel/distributary channel sand
    "#59a14f",  # 5 tide-influenced sand
    "#8c6d31",  # 6 coastal plain/swamp
    "#bdbdbd",  # 7 uncertain/mixed
]


def _component_geometry(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return component area, aspect ratio and fill ratio for a 2D boolean mask."""
    ny, nx = mask.shape
    comp_area = np.zeros((ny, nx), dtype=np.float32)
    comp_aspect = np.ones((ny, nx), dtype=np.float32)
    comp_fill = np.zeros((ny, nx), dtype=np.float32)
    seen = np.zeros((ny, nx), dtype=bool)

    for y0 in range(ny):
        for x0 in range(nx):
            if seen[y0, x0] or not mask[y0, x0]:
                continue
            q: deque[tuple[int, int]] = deque([(y0, x0)])
            seen[y0, x0] = True
            cells: list[tuple[int, int]] = []
            while q:
                y, x = q.popleft()
                cells.append((y, x))
                for yy, xx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                    if 0 <= yy < ny and 0 <= xx < nx and (not seen[yy, xx]) and mask[yy, xx]:
                        seen[yy, xx] = True
                        q.append((yy, xx))

            ys = np.array([c[0] for c in cells], dtype=np.int32)
            xs = np.array([c[1] for c in cells], dtype=np.int32)
            height = int(ys.max() - ys.min() + 1)
            width = int(xs.max() - xs.min() + 1)
            area = float(len(cells))
            aspect = float(max(width, height) / max(1, min(width, height)))
            fill = float(area / max(1, width * height))
            comp_area[ys, xs] = area
            comp_aspect[ys, xs] = aspect
            comp_fill[ys, xs] = fill
    return comp_area, comp_aspect, comp_fill


def classify_depositional_facies(
    deposits: dict[str, np.ndarray],
    lithofacies: np.ndarray,
    source_axis: str = "x",
    source_side: str = "low",
) -> np.ndarray:
    """Classify layer-grid depositional facies.

    ``source_axis='x', source_side='low'`` means source-proximal cells are near
    low column index, matching the left-fed synthetic models used here.
    """
    thickness = deposits.get("preserved_thickness", deposits["thickness"]).astype(np.float32)
    active = thickness > 1e-6
    sed1 = deposits["sed1"].astype(np.float32)
    sed2 = deposits["sed2"].astype(np.float32)
    sed3 = deposits["sed3"].astype(np.float32)
    sed4 = deposits["sed4"].astype(np.float32)
    sand = np.clip(sed1 + sed2, 0.0, 1.0)
    mud = np.clip(sed3 + sed4, 0.0, 1.0)

    n_layers, ny, nx = lithofacies.shape
    if source_axis == "y":
        coord = np.linspace(0.0, 1.0, ny, dtype=np.float32)[:, None].repeat(nx, axis=1)
    else:
        coord = np.linspace(0.0, 1.0, nx, dtype=np.float32)[None, :].repeat(ny, axis=0)
    source_distance = coord if source_side == "low" else 1.0 - coord

    dep = np.full(lithofacies.shape, 7, dtype=np.int8)

    for k in range(n_layers):
        layer_active = active[k]
        if not np.any(layer_active):
            continue
        thick = thickness[k]
        thick_ref = float(np.nanpercentile(thick[layer_active], 85.0)) if np.any(layer_active) else 1.0
        if not np.isfinite(thick_ref) or thick_ref <= 1e-6:
            thick_ref = 1.0
        thick_norm = np.clip(thick / thick_ref, 0.0, 2.0)

        sand_body = layer_active & (sand[k] >= 0.48) & (thick_norm >= 0.25)
        area, aspect, fill = _component_geometry(sand_body)
        elongated = sand_body & (aspect >= 2.2) & (area >= 4.0)
        lobe_like = sand_body & (aspect < 2.2) & (fill >= 0.35) & (area >= 4.0)

        lf = lithofacies[k]
        sd = source_distance
        near = sd <= 0.35
        middle = (sd > 0.25) & (sd <= 0.78)
        far = sd >= 0.62

        out = np.full((ny, nx), 7, dtype=np.int8)

        mud_low_energy = layer_active & ((lf == 0) | (lf == 13) | (far & (mud[k] >= 0.55)))
        out[mud_low_energy] = 0

        bay = layer_active & ((lf == 1) | (lf == 2)) & (mud[k] >= 0.28)
        out[bay] = 1

        shoreface = layer_active & np.isin(lf, [4, 5, 6])
        out[shoreface] = 2

        mouth_bar = layer_active & (
            np.isin(lf, [7, 8])
            | (middle & lobe_like & (sand[k] >= 0.45) & (mud[k] >= 0.15))
            | (middle & (sand[k] >= 0.55) & (thick_norm >= 0.45) & (aspect < 2.5))
        )
        out[mouth_bar] = 3

        channel = layer_active & (
            np.isin(lf, [3, 10])
            | (near & elongated & (sand[k] >= 0.62) & (thick_norm >= 0.45))
            | (elongated & (sand[k] >= 0.72) & (mud[k] <= 0.28))
        )
        out[channel] = 4

        tide = layer_active & ((lf == 9) | ((sand[k] >= 0.45) & (mud[k] >= 0.18) & elongated & (sd <= 0.65)))
        out[tide & ~channel] = 5

        coastal = layer_active & np.isin(lf, [11, 12])
        out[coastal] = 6

        # If a sandy bay cell is close to source and geometrically connected,
        # promote it to channel; if it is mid/far and lobe-like, promote to
        # mouth-bar/lobe.  This is the source/geometry rule requested for the
        # depositional facies label.
        sandy_bay = layer_active & np.isin(lf, [1, 2]) & (sand[k] >= 0.50)
        out[sandy_bay & near & elongated] = 4
        out[sandy_bay & middle & lobe_like] = 3

        dep[k] = np.where(layer_active, out, 7).astype(np.int8)
    return dep


def save_depositional_npz(depositional_facies: np.ndarray, output_path: Path) -> None:
    np.savez_compressed(
        output_path,
        depositional_facies=depositional_facies.astype(np.int8),
        names=np.array(DEPOSITIONAL_FACIES_NAMES),
        colors=np.array(DEPOSITIONAL_FACIES_COLORS),
    )
