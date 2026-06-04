#!/usr/bin/env python
"""Resample well logs inside existing section folders.

This script updates only ``wells.npz``, ``wells.csv``, optional ``well_logs.png``
and the well-related part of ``metadata.json``. It does not rerun SedSimple,
Java seismic, RGT, lithofacies, porosity or permeability construction.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parent


def load_builder() -> Any:
    module_path = ROOT / "build_section_training_dataset.py"
    spec = importlib.util.spec_from_file_location("section_training_builder", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-root", type=Path, default=Path("output/training_dataset_raw_java_sections_x6_16_masked_v1"))
    parser.add_argument("--start-id", type=int, default=0)
    parser.add_argument("--end-id", type=int, default=2999)
    parser.add_argument("--seed", type=int, default=20260502)
    parser.add_argument("--wells-min", type=int, default=2)
    parser.add_argument("--wells-max", type=int, default=6)
    parser.add_argument("--well-min-spacing-m", type=float, default=1000.0)
    parser.add_argument("--well-placement", choices=("uniform", "random"), default="uniform")
    parser.add_argument("--well-min-samples", type=int, default=48)
    parser.add_argument("--well-max-samples", type=int, default=None)
    parser.add_argument("--well-log-step", type=int, default=1)
    parser.add_argument("--backup", action="store_true", help="Keep wells.npz.bak and wells.csv.bak before rewriting.")
    parser.add_argument("--preview-count", type=int, default=24, help="Save well_logs.png for this many samples. Use -1 for all.")
    parser.add_argument("--preview-dpi", type=int, default=140)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def load_npz_dict(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def save_npz_atomic(path: Path, arrays: dict[str, np.ndarray], backup: bool = False) -> None:
    if backup and path.exists():
        shutil.copy2(path, path.with_suffix(path.suffix + ".bak"))
    with tempfile.NamedTemporaryFile("wb", suffix=".npz", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        np.savez_compressed(f, **arrays)
    tmp.replace(path)


def sample_dirs(root: Path, start_id: int, end_id: int | None) -> list[Path]:
    dirs = sorted([p for p in root.iterdir() if p.is_dir() and p.name.isdigit()], key=lambda p: int(p.name))
    if end_id is None:
        return [p for p in dirs if int(p.name) >= start_id]
    return [p for p in dirs if start_id <= int(p.name) <= end_id]


def add_depositional_wells(wells: dict[str, np.ndarray], section: dict[str, np.ndarray], dep_names: list[str]) -> None:
    if "depositional_facies" not in section:
        return
    dep = section["depositional_facies"].astype(np.int16)
    tr = wells.get("trace_index", np.array([], dtype=np.int32)).astype(np.int64)
    zi = wells.get("z_index", np.array([], dtype=np.int32)).astype(np.int64)
    vals = np.full(tr.shape, -1, dtype=np.int16)
    ok = (tr >= 0) & (tr < dep.shape[0]) & (zi >= 0) & (zi < dep.shape[1])
    vals[ok] = dep[tr[ok], zi[ok]].astype(np.int16)
    wells["depositional_facies"] = vals
    wells["depositional_facies_names"] = np.asarray(dep_names)


def update_metadata(path: Path, records: list[dict[str, Any]], args: argparse.Namespace) -> None:
    meta: dict[str, Any] = {}
    if path.is_file():
        with path.open("r", encoding="utf-8") as f:
            meta = json.load(f)
    meta["wells"] = records
    meta["well_sampling"] = {
        "placement": str(args.well_placement),
        "min_spacing_m": float(args.well_min_spacing_m),
        "wells_min": int(args.wells_min),
        "wells_max": int(args.wells_max),
        "well_min_samples": int(args.well_min_samples),
        "well_max_samples": None if args.well_max_samples is None else int(args.well_max_samples),
        "well_log_step": int(args.well_log_step),
        "updated_by": Path(__file__).name,
    }
    with path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)


def main() -> int:
    args = parse_args()
    builder = load_builder()
    rng = np.random.default_rng(args.seed)
    dirs = sample_dirs(args.training_root, args.start_id, args.end_id)
    if not dirs:
        raise FileNotFoundError(f"No numbered sample folders found under {args.training_root}")

    dep_names = getattr(builder, "DEPOSITIONAL_FACIES_NAMES", [str(i) for i in range(8)])
    processed = 0
    skipped = 0
    previewed = 0
    total_wells = 0
    total_samples = 0

    for sample_dir in dirs:
        section_path = sample_dir / "section.npz"
        if not section_path.is_file():
            skipped += 1
            continue
        section = load_npz_dict(section_path)
        required = ["lithofacies", "porosity", "permeability_md", "rgt", "label_mask", "distance_km", "z_m"]
        missing = [k for k in required if k not in section]
        if missing:
            raise KeyError(f"{section_path} missing keys: {missing}")

        records, wells = builder.simulate_wells(
            rng=rng,
            litho=section["lithofacies"],
            poro=section["porosity"],
            perm=section["permeability_md"],
            rgt=section["rgt"],
            mask=section["label_mask"].astype(bool),
            distance_km=section["distance_km"],
            z_m=section["z_m"],
            wells_min=args.wells_min,
            wells_max=args.wells_max,
            min_samples=args.well_min_samples,
            max_samples=args.well_max_samples,
            log_step=args.well_log_step,
            min_spacing_m=args.well_min_spacing_m,
            placement=args.well_placement,
        )
        add_depositional_wells(wells, section, dep_names)
        total_wells += len(records)
        total_samples += int(wells["well_id"].size)

        if not args.dry_run:
            wells_npz = sample_dir / "wells.npz"
            wells_csv = sample_dir / "wells.csv"
            if args.backup and wells_csv.exists():
                shutil.copy2(wells_csv, wells_csv.with_suffix(wells_csv.suffix + ".bak"))
            save_npz_atomic(wells_npz, wells, backup=args.backup)
            builder.write_wells_csv(wells_csv, wells)
            update_metadata(sample_dir / "metadata.json", records, args)
            if args.preview_count < 0 or previewed < args.preview_count:
                builder.save_well_property_preview(
                    sample_dir / "well_logs.png",
                    wells,
                    title=f"well logs, sample {sample_dir.name}",
                    dpi=args.preview_dpi,
                )
                previewed += 1

        processed += 1
        if processed % 100 == 0:
            print(f"[progress] processed={processed} skipped={skipped}", flush=True)

    summary = {
        "training_root": str(args.training_root),
        "processed": processed,
        "skipped": skipped,
        "total_wells": total_wells,
        "total_well_samples": total_samples,
        "well_sampling": {
            "placement": str(args.well_placement),
            "min_spacing_m": float(args.well_min_spacing_m),
            "wells_min": int(args.wells_min),
            "wells_max": int(args.wells_max),
        },
        "dry_run": bool(args.dry_run),
    }
    if not args.dry_run:
        with (args.training_root / "well_resample_summary.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
