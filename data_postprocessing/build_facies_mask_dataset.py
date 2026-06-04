#!/usr/bin/env python3
"""Build a facies-mask-only dataset from existing SedSimple section samples."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np


FACIES_CLASSES = 15
DEPOSITIONAL_CLASSES = 8
OPTIONAL_SECTION_KEYS = [
    "seismic",
    "seismic_filled0",
    "seismic_masked",
    "seismic_unmasked",
    "rgt",
    "distance_km",
    "z_m",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True, help="Existing numbered dataset root.")
    parser.add_argument("--out-root", type=Path, default=Path("data/facies_mask_dataset"))
    parser.add_argument("--sample-count", type=int, default=3000)
    parser.add_argument("--allow-missing", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--random-mask-fraction",
        type=float,
        default=0.0,
        help="Optional extra random observed fraction inside valid body, added to well masks.",
    )
    parser.add_argument("--seed", type=int, default=20260505)
    return parser.parse_args()


def load_npz(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        return {}
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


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


def empty_conditions(shape: tuple[int, int]) -> dict[str, np.ndarray]:
    return {
        "lithofacies_condition": np.full(shape, -1, dtype=np.int16),
        "lithofacies_mask": np.zeros(shape, dtype=np.uint8),
        "depositional_condition": np.full(shape, -1, dtype=np.int16),
        "depositional_mask": np.zeros(shape, dtype=np.uint8),
    }


def conditions_from_wells(
    wells: dict[str, np.ndarray],
    shape: tuple[int, int],
    facies_classes: int,
    depositional_classes: int,
) -> dict[str, np.ndarray]:
    cond = empty_conditions(shape)
    d, z = shape
    if "trace_index" not in wells or "z_index" not in wells or wells["trace_index"].size == 0:
        return cond
    tr = wells["trace_index"].astype(np.int64)
    zi = wells["z_index"].astype(np.int64)
    valid = (tr >= 0) & (tr < d) & (zi >= 0) & (zi < z)
    tr = tr[valid]
    zi = zi[valid]
    if tr.size == 0:
        return cond

    if "lithofacies" in wells:
        litho = wells["lithofacies"].astype(np.int16)[valid]
        ok = (litho >= 0) & (litho < facies_classes)
        cond["lithofacies_condition"][tr[ok], zi[ok]] = litho[ok]
        cond["lithofacies_mask"][tr[ok], zi[ok]] = 1
    if "depositional_facies" in wells:
        dep = wells["depositional_facies"].astype(np.int16)[valid]
    elif "lithofacies" in wells:
        dep = lithofacies_to_depositional(
            wells["lithofacies"].astype(np.int16)[valid],
            np.ones(tr.shape, dtype=bool),
        )
    else:
        dep = np.full(tr.shape, -1, dtype=np.int16)
    ok = (dep >= 0) & (dep < depositional_classes)
    cond["depositional_condition"][tr[ok], zi[ok]] = dep[ok]
    cond["depositional_mask"][tr[ok], zi[ok]] = 1
    return cond


def add_random_masks(
    cond: dict[str, np.ndarray],
    litho: np.ndarray,
    dep: np.ndarray,
    valid_body: np.ndarray,
    fraction: float,
    rng: np.random.Generator,
) -> None:
    if fraction <= 0.0:
        return
    fraction = min(max(float(fraction), 0.0), 1.0)
    random_mask = (rng.random(valid_body.shape) < fraction) & valid_body
    litho_ok = random_mask & (litho >= 0) & (litho < FACIES_CLASSES)
    dep_ok = random_mask & (dep >= 0) & (dep < DEPOSITIONAL_CLASSES)
    cond["lithofacies_condition"][litho_ok] = litho[litho_ok].astype(np.int16)
    cond["lithofacies_mask"][litho_ok] = 1
    cond["depositional_condition"][dep_ok] = dep[dep_ok].astype(np.int16)
    cond["depositional_mask"][dep_ok] = 1


def sample_ids(source_root: Path, sample_count: int, allow_missing: bool) -> list[int]:
    ids: list[int] = []
    missing: list[int] = []
    for sid in range(sample_count):
        if (source_root / str(sid) / "section.npz").is_file():
            ids.append(sid)
        else:
            missing.append(sid)
    if missing and not allow_missing:
        preview = ", ".join(str(x) for x in missing[:20])
        raise FileNotFoundError(f"Missing {len(missing)} samples; first missing ids: {preview}")
    return ids


def build_one(args: argparse.Namespace, sid: int, rng: np.random.Generator) -> dict[str, Any]:
    src_dir = args.source_root / str(sid)
    out_dir = args.out_root / str(sid)
    if out_dir.exists() and args.overwrite:
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    section = load_npz(src_dir / "section.npz")
    wells = load_npz(src_dir / "wells.npz")
    if "label_mask" not in section or "lithofacies" not in section or "rgt" not in section:
        raise KeyError(f"{src_dir / 'section.npz'} must contain label_mask, lithofacies, and rgt")

    mask = section["label_mask"].astype(bool)
    litho = np.where(mask, np.rint(section["lithofacies"]).astype(np.int16), -1)
    if "depositional_facies" in section:
        dep = np.where(mask, np.rint(section["depositional_facies"]).astype(np.int16), -1)
    else:
        dep = lithofacies_to_depositional(litho, mask)

    section_out = {
        "label_mask": mask.astype(np.uint8),
        "lithofacies": litho.astype(np.int16),
        "depositional_facies": dep.astype(np.int16),
        "rgt": np.where(
            mask,
            np.clip(np.nan_to_num(section["rgt"].astype(np.float32), nan=0.0), 0.0, 1.0),
            np.nan,
        ).astype(np.float32),
    }
    for key in OPTIONAL_SECTION_KEYS:
        if key in section and key not in section_out:
            section_out[key] = section[key]
    np.savez_compressed(out_dir / "section.npz", **section_out)

    cond = conditions_from_wells(wells, mask.shape, FACIES_CLASSES, DEPOSITIONAL_CLASSES)
    add_random_masks(cond, litho, dep, mask, args.random_mask_fraction, rng)
    cond["condition_any_mask"] = np.maximum(cond["lithofacies_mask"], cond["depositional_mask"]).astype(np.uint8)
    np.savez_compressed(out_dir / "conditions.npz", **cond)

    meta = load_npz(src_dir / "metadata.npz")
    if (src_dir / "metadata.json").is_file():
        try:
            with (src_dir / "metadata.json").open("r", encoding="utf-8") as f:
                meta_json = json.load(f)
        except json.JSONDecodeError:
            meta_json = {}
    else:
        meta_json = {}
    meta_json.update(
        {
            "sample_id": sid,
            "source_dir": str(src_dir),
            "facies_mask_dataset": True,
            "random_mask_fraction": float(args.random_mask_fraction),
            "valid_fraction": float(mask.mean()),
            "lithofacies_condition_fraction": float(cond["lithofacies_mask"].mean()),
            "depositional_condition_fraction": float(cond["depositional_mask"].mean()),
        }
    )
    if meta:
        meta_json["metadata_npz_keys"] = sorted(meta)
    save_json(out_dir / "metadata.json", meta_json)
    return meta_json


def main() -> int:
    args = parse_args()
    args.out_root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    ids = sample_ids(args.source_root, args.sample_count, args.allow_missing)
    manifest = {
        "source_root": str(args.source_root),
        "out_root": str(args.out_root),
        "sample_count_requested": int(args.sample_count),
        "sample_count_written": 0,
        "random_mask_fraction": float(args.random_mask_fraction),
        "samples": [],
    }
    for n, sid in enumerate(ids, start=1):
        row = build_one(args, sid, rng)
        manifest["samples"].append({"sample_id": sid, **row})
        if n % 100 == 0 or n == len(ids):
            print(f"[build] {n}/{len(ids)} samples", flush=True)
    manifest["sample_count_written"] = len(manifest["samples"])
    save_json(args.out_root / "manifest.json", manifest)
    print(f"[done] wrote {len(ids)} samples to {args.out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
