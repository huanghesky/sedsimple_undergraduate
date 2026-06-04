#!/usr/bin/env python3
"""Create an eval split for an external numbered dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--max-samples", type=int, default=0, help="0 means all samples.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ids = sorted(int(p.name) for p in args.data_root.iterdir() if p.is_dir() and p.name.isdigit())
    if args.max_samples > 0:
        ids = ids[: args.max_samples]
    out = args.out or args.data_root / "split_external.json"
    payload = {
        "data_root": str(args.data_root),
        "train_ids": [],
        "val_ids": ids,
        "sample_count_found": len(ids),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, indent=2)
    print(f"[done] wrote {out} with {len(ids)} val samples")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
