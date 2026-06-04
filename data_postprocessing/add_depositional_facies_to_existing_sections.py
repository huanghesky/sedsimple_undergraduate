#!/usr/bin/env python3
"""Add depositional-facies labels to existing section training samples.

This is a lightweight post-processing step.  It edits existing
``<training-root>/<id>/section.npz`` and ``wells.npz`` files in place, adding:

  - depositional_facies              (distance, elevation), -1 outside mask
  - depositional_facies_mask         (distance, elevation)
  - depositional_facies_names/colors
  - depositional_facies              in wells.npz/wells.csv, sampled at existing wells

It does not rerun SedSimple, Java FSM, RGT, porosity or permeability building.
The rule is a section-level proxy for the richer genetic-facies idea:
lithofacies + reservoir-quality proxies + source distance + body geometry.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import tempfile
from collections import deque
from pathlib import Path
from typing import Any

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
    "#5b6c8c",
    "#78b7c5",
    "#f6d55c",
    "#f28e2b",
    "#d62728",
    "#59a14f",
    "#8c6d31",
    "#bdbdbd",
]

RULE_DESCRIPTION = (
    "Existing-section depositional facies proxy derived from lithofacies, "
    "porosity/permeability reservoir-quality proxies, distance-to-source proxy "
    "and connected-body geometry. It is designed for already-exported training "
    "sections and avoids rerunning SedSimple/Java/property volumes."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--training-root",
        type=Path,
        default=Path("output/training_dataset_raw_java_sections_x6_16_masked_v1"),
    )
    parser.add_argument("--start-id", type=int, default=0)
    parser.add_argument("--end-id", type=int, default=None, help="Inclusive. Default: all existing ids.")
    parser.add_argument("--source-side", choices=("low", "high"), default="low")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--backup", action="store_true", help="Keep .bak copies before overwriting npz files.")
    parser.add_argument("--preview-count", type=int, default=0)
    parser.add_argument("--preview-dpi", type=int, default=140)
    return parser.parse_args()


def load_npz_dict(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def save_npz_atomic(path: Path, arrays: dict[str, Any], backup: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if backup and path.exists():
        shutil.copy2(path, path.with_suffix(path.suffix + ".bak"))
    with tempfile.NamedTemporaryFile("wb", suffix=".npz", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        np.savez_compressed(f, **arrays)
    tmp.replace(path)


def write_wells_csv(path: Path, wells: dict[str, np.ndarray]) -> None:
    required = [
        "well_id",
        "trace_index",
        "distance_km",
        "z_index",
        "z_m",
        "lithofacies",
        "porosity",
        "permeability_md",
        "rgt",
    ]
    fields = [key for key in required if key in wells]
    if "depositional_facies" in wells:
        fields.append("depositional_facies")
    if not fields or "well_id" not in wells:
        return
    n = int(wells["well_id"].size)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for i in range(n):
            row: dict[str, Any] = {}
            for key in fields:
                value = wells[key][i]
                row[key] = value.item() if hasattr(value, "item") else value
            writer.writerow(row)


def connected_geometry(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return area, aspect ratio and fill ratio for each True cell's component."""
    nd, nz = mask.shape
    area = np.zeros((nd, nz), dtype=np.float32)
    aspect = np.ones((nd, nz), dtype=np.float32)
    fill = np.zeros((nd, nz), dtype=np.float32)
    seen = np.zeros((nd, nz), dtype=bool)

    for d0 in range(nd):
        for z0 in range(nz):
            if seen[d0, z0] or not mask[d0, z0]:
                continue
            q: deque[tuple[int, int]] = deque([(d0, z0)])
            seen[d0, z0] = True
            cells: list[tuple[int, int]] = []
            while q:
                d, z = q.popleft()
                cells.append((d, z))
                for dd, zz in ((d - 1, z), (d + 1, z), (d, z - 1), (d, z + 1)):
                    if 0 <= dd < nd and 0 <= zz < nz and not seen[dd, zz] and mask[dd, zz]:
                        seen[dd, zz] = True
                        q.append((dd, zz))
            ds = np.array([c[0] for c in cells], dtype=np.int32)
            zs = np.array([c[1] for c in cells], dtype=np.int32)
            width = int(ds.max() - ds.min() + 1)
            height = int(zs.max() - zs.min() + 1)
            comp_area = float(len(cells))
            comp_aspect = float(max(width, height) / max(1, min(width, height)))
            comp_fill = float(comp_area / max(1, width * height))
            area[ds, zs] = comp_area
            aspect[ds, zs] = comp_aspect
            fill[ds, zs] = comp_fill
    return area, aspect, fill


def classify_section(section: dict[str, np.ndarray], source_side: str = "low") -> np.ndarray:
    litho = section["lithofacies"].astype(np.int16)
    mask = section["label_mask"].astype(bool)
    poro = section.get("porosity", np.full_like(litho, np.nan, dtype=np.float32)).astype(np.float32)
    perm = section.get("permeability_md", np.full_like(litho, np.nan, dtype=np.float32)).astype(np.float32)
    distance = section.get("distance_km", np.arange(litho.shape[0], dtype=np.float32)).astype(np.float32)

    if distance.size > 1 and np.nanmax(distance) > np.nanmin(distance):
        source_distance = (distance - np.nanmin(distance)) / (np.nanmax(distance) - np.nanmin(distance))
    else:
        source_distance = np.linspace(0.0, 1.0, litho.shape[0], dtype=np.float32)
    if source_side == "high":
        source_distance = 1.0 - source_distance
    sd = source_distance[:, None]

    logperm = np.full_like(perm, np.nan, dtype=np.float32)
    ok_perm = np.isfinite(perm) & (perm > 0)
    logperm[ok_perm] = np.log10(np.maximum(perm[ok_perm], 1e-3)).astype(np.float32)

    sand_litho = np.isin(litho, [2, 3, 4, 5, 6, 7, 8, 9, 10])
    clean_sand = np.isin(litho, [3, 6, 8, 9, 10])
    mud_litho = np.isin(litho, [0, 1, 12, 13])
    reservoir_quality = (poro >= 0.17) | (logperm >= 2.0)
    high_quality = (poro >= 0.20) | (logperm >= 2.35)

    # Trace-scale preserved thickness proxy: number of valid vertical samples.
    trace_thick = mask.sum(axis=1).astype(np.float32)
    thick_ref = float(np.nanpercentile(trace_thick[trace_thick > 0], 85.0)) if np.any(trace_thick > 0) else 1.0
    if not np.isfinite(thick_ref) or thick_ref <= 0:
        thick_ref = 1.0
    thick_norm = np.clip(trace_thick[:, None] / thick_ref, 0.0, 2.0)

    sand_body = mask & sand_litho & reservoir_quality
    area, aspect, fill = connected_geometry(sand_body)
    elongated = sand_body & (aspect >= 2.2) & (area >= 20.0)
    lobe_like = sand_body & (aspect < 2.2) & (fill >= 0.30) & (area >= 20.0)

    near = sd <= 0.35
    middle = (sd > 0.25) & (sd <= 0.78)
    far = sd >= 0.62

    dep = np.full(litho.shape, -1, dtype=np.int16)
    out = np.full(litho.shape, 7, dtype=np.int16)

    out[mask & ((litho == 0) | (litho == 13) | (far & mud_litho))] = 0
    out[mask & np.isin(litho, [1, 2]) & ~high_quality] = 1
    out[mask & np.isin(litho, [4, 5, 6])] = 2
    out[mask & (np.isin(litho, [7, 8]) | (middle & lobe_like) | (middle & reservoir_quality & (thick_norm >= 0.45) & (aspect < 2.5)))] = 3
    out[mask & (np.isin(litho, [3, 10]) | (near & elongated & high_quality) | (elongated & clean_sand & (thick_norm >= 0.35)))] = 4
    out[mask & ((litho == 9) | (elongated & reservoir_quality & (sd <= 0.65) & ~near))] = 5
    out[mask & np.isin(litho, [11, 12])] = 6

    sandy_bay = mask & np.isin(litho, [1, 2]) & reservoir_quality
    out[sandy_bay & near & elongated] = 4
    out[sandy_bay & middle & lobe_like] = 3
    out[sandy_bay & ~(near & elongated) & ~(middle & lobe_like)] = 1

    dep[mask] = out[mask]
    return dep


def update_wells(wells_path: Path, dep: np.ndarray, backup: bool = False) -> None:
    if not wells_path.is_file():
        return
    wells = load_npz_dict(wells_path)
    if "trace_index" not in wells or "z_index" not in wells:
        return
    tr = wells["trace_index"].astype(np.int64)
    zi = wells["z_index"].astype(np.int64)
    vals = np.full(tr.shape, -1, dtype=np.int16)
    valid = (tr >= 0) & (tr < dep.shape[0]) & (zi >= 0) & (zi < dep.shape[1])
    vals[valid] = dep[tr[valid], zi[valid]].astype(np.int16)
    wells["depositional_facies"] = vals
    wells["depositional_facies_names"] = np.array(DEPOSITIONAL_FACIES_NAMES)
    save_npz_atomic(wells_path, wells, backup=backup)
    write_wells_csv(wells_path.with_suffix(".csv"), wells)


def update_metadata(metadata_path: Path) -> None:
    meta: dict[str, Any] = {}
    if metadata_path.is_file():
        with metadata_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)
    meta["depositional_facies"] = {
        "classes": DEPOSITIONAL_FACIES_NAMES,
        "codes": list(range(len(DEPOSITIONAL_FACIES_NAMES))),
        "outside_mask_value": -1,
        "rule": RULE_DESCRIPTION,
    }
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)


def save_preview(path: Path, section: dict[str, np.ndarray], dep: np.ndarray, dpi: int) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import BoundaryNorm, ListedColormap
    except Exception:
        return
    mask = section["label_mask"].astype(bool)
    litho = np.where(mask, section["lithofacies"], np.nan)
    dep_m = np.where(mask, dep, np.nan)
    dist = section.get("distance_km", np.arange(mask.shape[0], dtype=np.float32))
    z = section.get("z_m", np.arange(mask.shape[1], dtype=np.float32))
    extent = [float(np.nanmin(dist)), float(np.nanmax(dist)), float(np.nanmin(z)), float(np.nanmax(z))]

    fig, axes = plt.subplots(2, 1, figsize=(14, 5), dpi=dpi, constrained_layout=True)
    for ax, arr, title, cmap, ncls in [
        (axes[0], litho, "Lithofacies", "tab20", 15),
        (axes[1], dep_m, "Depositional facies", ListedColormap(DEPOSITIONAL_FACIES_COLORS), 8),
    ]:
        cm = plt.get_cmap(cmap).copy() if isinstance(cmap, str) else cmap
        cm.set_bad("white")
        norm = BoundaryNorm(np.arange(-0.5, ncls + 0.5, 1.0), cm.N)
        im = ax.imshow(np.ma.masked_invalid(arr).T, origin="upper", extent=extent, aspect="auto", cmap=cm, norm=norm)
        ax.set_title(title)
        ax.set_ylabel("Elevation (m)")
        fig.colorbar(im, ax=ax, shrink=0.9, pad=0.01)
    axes[-1].set_xlabel("Distance (km)")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def iter_sample_dirs(root: Path, start_id: int, end_id: int | None) -> list[Path]:
    dirs = sorted([p for p in root.iterdir() if p.is_dir() and p.name.isdigit()], key=lambda p: int(p.name))
    if end_id is None:
        return [p for p in dirs if int(p.name) >= start_id]
    return [p for p in dirs if start_id <= int(p.name) <= end_id]


def main() -> int:
    args = parse_args()
    root = args.training_root
    sample_dirs = iter_sample_dirs(root, args.start_id, args.end_id)
    if not sample_dirs:
        raise FileNotFoundError(f"No numbered sample folders found under {root}")

    hist = np.zeros(len(DEPOSITIONAL_FACIES_NAMES), dtype=np.int64)
    processed = 0
    skipped = 0
    previews = 0

    for sample_dir in sample_dirs:
        section_path = sample_dir / "section.npz"
        if not section_path.is_file():
            skipped += 1
            continue
        section = load_npz_dict(section_path)
        if "depositional_facies" in section and not args.overwrite:
            skipped += 1
            continue
        required = {"lithofacies", "label_mask"}
        missing = sorted(required - set(section))
        if missing:
            raise KeyError(f"{section_path} missing keys: {missing}")

        dep = classify_section(section, source_side=args.source_side)
        section["depositional_facies"] = dep.astype(np.int16)
        section["depositional_facies_mask"] = (dep >= 0).astype(np.uint8)
        section["depositional_facies_names"] = np.array(DEPOSITIONAL_FACIES_NAMES)
        section["depositional_facies_colors"] = np.array(DEPOSITIONAL_FACIES_COLORS)
        section["depositional_facies_rule"] = np.array(RULE_DESCRIPTION)
        save_npz_atomic(section_path, section, backup=args.backup)
        update_wells(sample_dir / "wells.npz", dep, backup=args.backup)
        update_metadata(sample_dir / "metadata.json")

        vals = dep[dep >= 0]
        if vals.size:
            hist += np.bincount(vals.astype(np.int64), minlength=len(hist))[: len(hist)]
        if previews < args.preview_count:
            save_preview(sample_dir / "depositional_facies_preview.png", section, dep, args.preview_dpi)
            previews += 1
        processed += 1
        if processed % 100 == 0:
            print(f"[progress] processed={processed} skipped={skipped}", flush=True)

    summary = {
        "training_root": str(root),
        "processed": processed,
        "skipped": skipped,
        "classes": DEPOSITIONAL_FACIES_NAMES,
        "histogram": {str(i): int(v) for i, v in enumerate(hist.tolist())},
        "rule": RULE_DESCRIPTION,
    }
    with (root / "depositional_facies_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
