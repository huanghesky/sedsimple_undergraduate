#!/usr/bin/env python3
"""Convert public seismic facies volumes into the facies-mask dataset layout.

Currently supports the F3 arrays from "Parihaka + Netherlands F3 (raw volumes
+ labels)"::

    F3_train_seismic.npy
    F3_train_labels.npy
    F3_test1_seismic.npy
    F3_test1_labels.npy
    F3_test2_seismic.npy
    F3_test2_labels.npy

The public labels are used as depositional facies. Lithofacies is filled with
the same labels as a coarse proxy so the existing three-head model can run.
RGT is filled with a pseudo-RGT vertical ramp from 0 to 1.
"""

from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from pathlib import Path
from typing import Any

import numpy as np


F3_FILES = {
    "train": ("F3_train_seismic.npy", "F3_train_labels.npy"),
    "test1": ("F3_test1_seismic.npy", "F3_test1_labels.npy"),
    "test2": ("F3_test2_seismic.npy", "F3_test2_labels.npy"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, default=None, help="Downloaded public dataset zip.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/public_raw"), help="Where extracted npy files live.")
    parser.add_argument("--out-root", type=Path, default=Path("data/f3_external_dataset"))
    parser.add_argument("--split", choices=["train", "test1", "test2"], default="test1")
    parser.add_argument("--axis", choices=["inline", "crossline", "both"], default="inline")
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--max-sections", type=int, default=128)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument(
        "--condition-mode",
        choices=["none", "random", "wells"],
        default="none",
        help="How to reveal external labels as conditions.",
    )
    parser.add_argument(
        "--condition-fraction",
        type=float,
        default=0.0,
        help="For --condition-mode random: random fraction of labels to reveal.",
    )
    parser.add_argument("--n-wells", type=int, default=4, help="For --condition-mode wells: vertical wells per section.")
    parser.add_argument(
        "--well-min-spacing",
        type=int,
        default=12,
        help="Minimum trace spacing between random wells.",
    )
    parser.add_argument(
        "--well-margin",
        type=int,
        default=4,
        help="Avoid placing random wells within this many traces of section edges.",
    )
    parser.add_argument("--seed", type=int, default=20260509)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def find_member(z: zipfile.ZipFile, suffix: str) -> str:
    matches = [name for name in z.namelist() if name.endswith(suffix)]
    if not matches:
        raise FileNotFoundError(f"Cannot find {suffix} inside zip")
    return matches[0]


def extract_if_needed(zip_path: Path | None, raw_dir: Path, split: str) -> tuple[Path, Path]:
    seismic_name, label_name = F3_FILES[split]
    raw_dir.mkdir(parents=True, exist_ok=True)
    seismic_path = raw_dir / seismic_name
    label_path = raw_dir / label_name
    if seismic_path.is_file() and label_path.is_file():
        return seismic_path, label_path
    if zip_path is None:
        raise FileNotFoundError(f"Missing {seismic_path} or {label_path}; pass --zip to extract them.")
    with zipfile.ZipFile(zip_path) as z:
        for wanted, out_path in [(seismic_name, seismic_path), (label_name, label_path)]:
            if out_path.is_file():
                continue
            member = find_member(z, wanted)
            print(f"[extract] {member} -> {out_path}", flush=True)
            with z.open(member) as src, out_path.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=16 * 1024 * 1024)
    return seismic_path, label_path


def section_from_volume(volume: np.ndarray, axis: str, index: int) -> np.ndarray:
    if axis == "inline":
        return np.asarray(volume[index, :, :])
    if axis == "crossline":
        return np.asarray(volume[:, index, :])
    raise ValueError(axis)


def candidate_indices(shape: tuple[int, int, int], axis: str, start: int, stride: int) -> list[tuple[str, int]]:
    axes = ["inline", "crossline"] if axis == "both" else [axis]
    out: list[tuple[str, int]] = []
    for ax in axes:
        n = shape[0] if ax == "inline" else shape[1]
        out.extend((ax, i) for i in range(start, n, stride))
    return out


def pseudo_rgt(shape: tuple[int, int]) -> np.ndarray:
    d, z = shape
    return np.linspace(0.0, 1.0, z, dtype=np.float32)[None, :].repeat(d, axis=0)


def choose_well_traces(
    mask: np.ndarray,
    n_wells: int,
    min_spacing: int,
    margin: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Choose random vertical well traces with valid labels."""

    d, _ = mask.shape
    valid_trace = mask.any(axis=1)
    candidates = np.where(valid_trace)[0]
    if margin > 0:
        candidates = candidates[(candidates >= margin) & (candidates < d - margin)]
    if candidates.size == 0 or n_wells <= 0:
        return np.array([], dtype=np.int32)

    chosen: list[int] = []
    shuffled = candidates.copy()
    rng.shuffle(shuffled)
    for ix in shuffled:
        if all(abs(int(ix) - j) >= min_spacing for j in chosen):
            chosen.append(int(ix))
            if len(chosen) >= n_wells:
                break
    if len(chosen) < min(n_wells, candidates.size):
        for ix in shuffled:
            if int(ix) not in chosen:
                chosen.append(int(ix))
                if len(chosen) >= n_wells:
                    break
    return np.array(sorted(chosen), dtype=np.int32)


def build_conditions(
    labels: np.ndarray,
    mask: np.ndarray,
    mode: str,
    fraction: float,
    n_wells: int,
    well_min_spacing: int,
    well_margin: int,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    shape = labels.shape
    litho_condition = np.full(shape, -1, dtype=np.int16)
    dep_condition = np.full(shape, -1, dtype=np.int16)
    litho_mask = np.zeros(shape, dtype=np.uint8)
    dep_mask = np.zeros(shape, dtype=np.uint8)
    well_trace_index = np.array([], dtype=np.int32)
    if mode == "random" and fraction > 0.0:
        obs = (rng.random(shape) < min(max(fraction, 0.0), 1.0)) & mask
        litho_condition[obs] = labels[obs].astype(np.int16)
        dep_condition[obs] = labels[obs].astype(np.int16)
        litho_mask[obs] = 1
        dep_mask[obs] = 1
    elif mode == "wells" and n_wells > 0:
        well_trace_index = choose_well_traces(mask, n_wells, well_min_spacing, well_margin, rng)
        for ix in well_trace_index:
            obs = mask[int(ix), :]
            litho_condition[int(ix), obs] = labels[int(ix), obs].astype(np.int16)
            dep_condition[int(ix), obs] = labels[int(ix), obs].astype(np.int16)
            litho_mask[int(ix), obs] = 1
            dep_mask[int(ix), obs] = 1
    return {
        "lithofacies_condition": litho_condition,
        "lithofacies_mask": litho_mask,
        "depositional_condition": dep_condition,
        "depositional_mask": dep_mask,
        "condition_any_mask": np.maximum(litho_mask, dep_mask).astype(np.uint8),
        "well_trace_index": well_trace_index,
    }


def write_sample(
    out_dir: Path,
    sample_id: int,
    seismic: np.ndarray,
    labels: np.ndarray,
    source_split: str,
    source_axis: str,
    source_index: int,
    condition_mode: str,
    condition_fraction: float,
    n_wells: int,
    well_min_spacing: int,
    well_margin: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    sample_dir = out_dir / str(sample_id)
    sample_dir.mkdir(parents=True, exist_ok=True)
    seismic = np.asarray(seismic, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int16)
    mask = np.isfinite(seismic) & (labels >= 0)
    dep = np.where(mask, labels, -1).astype(np.int16)
    litho_proxy = dep.copy()
    section = {
        "seismic": seismic,
        "label_mask": mask.astype(np.uint8),
        "depositional_facies": dep,
        "lithofacies": litho_proxy,
        "rgt": np.where(mask, pseudo_rgt(seismic.shape), np.nan).astype(np.float32),
        "distance_km": np.arange(seismic.shape[0], dtype=np.float32),
        "z_m": np.arange(seismic.shape[1], dtype=np.float32),
    }
    np.savez_compressed(sample_dir / "section.npz", **section)
    conditions = build_conditions(
        dep,
        mask,
        condition_mode,
        condition_fraction,
        n_wells,
        well_min_spacing,
        well_margin,
        rng,
    )
    np.savez_compressed(sample_dir / "conditions.npz", **conditions)
    meta = {
        "sample_id": int(sample_id),
        "source_dataset": "Netherlands_F3_public_facies",
        "source_split": source_split,
        "source_axis": source_axis,
        "source_index": int(source_index),
        "label_semantics": "public F3 labels used as depositional_facies; lithofacies is a coarse proxy copy",
        "rgt_semantics": "pseudo vertical ramp, not geological RGT",
        "condition_mode": condition_mode,
        "condition_fraction": float(condition_fraction),
        "n_wells": int(n_wells),
        "well_min_spacing": int(well_min_spacing),
        "well_margin": int(well_margin),
        "well_trace_index": [int(x) for x in conditions["well_trace_index"]],
        "shape": [int(seismic.shape[0]), int(seismic.shape[1])],
        "valid_fraction": float(mask.mean()),
        "condition_fraction_actual": float(conditions["condition_any_mask"].mean()),
        "label_values": sorted(int(x) for x in np.unique(dep[mask])),
    }
    save_json(sample_dir / "metadata.json", meta)
    return meta


def main() -> int:
    args = parse_args()
    seismic_path, label_path = extract_if_needed(args.zip, args.raw_dir, args.split)
    if args.out_root.exists() and args.overwrite:
        shutil.rmtree(args.out_root)
    args.out_root.mkdir(parents=True, exist_ok=True)

    seismic_vol = np.load(seismic_path, mmap_mode="r")
    label_vol = np.load(label_path, mmap_mode="r")
    if seismic_vol.shape != label_vol.shape:
        raise ValueError(f"Shape mismatch: seismic {seismic_vol.shape}, labels {label_vol.shape}")

    rng = np.random.default_rng(args.seed)
    candidates = candidate_indices(seismic_vol.shape, args.axis, args.start_index, max(1, args.stride))
    if args.max_sections > 0:
        candidates = candidates[: args.max_sections]

    manifest = {
        "source": "Netherlands_F3_public_facies",
        "split": args.split,
        "seismic_path": str(seismic_path),
        "label_path": str(label_path),
        "volume_shape": [int(x) for x in seismic_vol.shape],
        "out_root": str(args.out_root),
        "axis": args.axis,
        "stride": int(args.stride),
        "condition_mode": args.condition_mode,
        "condition_fraction": float(args.condition_fraction),
        "n_wells": int(args.n_wells),
        "well_min_spacing": int(args.well_min_spacing),
        "well_margin": int(args.well_margin),
        "samples": [],
    }
    for sample_id, (axis, idx) in enumerate(candidates):
        seismic = section_from_volume(seismic_vol, axis, idx)
        labels = section_from_volume(label_vol, axis, idx)
        meta = write_sample(
            args.out_root,
            sample_id,
            seismic,
            labels,
            args.split,
            axis,
            idx,
            args.condition_mode,
            args.condition_fraction,
            args.n_wells,
            args.well_min_spacing,
            args.well_margin,
            rng,
        )
        manifest["samples"].append(meta)
        if (sample_id + 1) % 25 == 0 or sample_id + 1 == len(candidates):
            print(f"[convert] {sample_id + 1}/{len(candidates)} samples", flush=True)

    manifest["sample_count"] = len(manifest["samples"])
    save_json(args.out_root / "manifest.json", manifest)
    print(f"[done] wrote {len(manifest['samples'])} samples to {args.out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
