#!/usr/bin/env python
"""Run existing SedSimple dataset sample folders.

This runner does not regenerate inputs. It only calls Simple/sedSimple on each
existing main.kvlp and updates metadata.json with run status.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET_ROOT = ROOT / "output/sedsimple_kvl_dataset"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run existing SedSimple sample folders.")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--start-id", type=int, required=True)
    parser.add_argument("--end-id", type=int, required=True, help="Inclusive end sample id.")
    parser.add_argument("--reuse-existing", action="store_true")
    return parser.parse_args()


def relative_to_root(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(resolved)


def read_step_config(main_path: Path) -> tuple[int, float]:
    step_count = 500
    step_duration = 10.0
    for raw in main_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip().upper()
        value = value.strip().strip('"')
        if key == "STEP_COUNT":
            step_count = int(float(value))
        elif key == "STEP_DURATION":
            step_duration = float(value)
    return step_count, step_duration


def validate_output_kvl(main_path: Path, outfile: Path) -> tuple[bool, str]:
    if not outfile.is_file() or outfile.stat().st_size <= 0:
        return False, "missing-or-empty"
    step_count, step_duration = read_step_config(main_path)
    expected_count = step_count + 1
    expected_last = step_count * step_duration
    times: list[float] = []
    with outfile.open("r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            if not line.upper().startswith("TIME"):
                continue
            key, _, value = line.partition("=")
            if key.strip().upper() != "TIME":
                continue
            try:
                times.append(float(value.strip()))
            except ValueError:
                return False, f"bad-time-value:{value.strip()}"
    if len(times) != expected_count:
        return False, f"time-count:{len(times)}!=expected:{expected_count}"
    if not times or abs(times[0]) > 1e-6:
        return False, f"first-time:{times[0] if times else None}"
    if abs(times[-1] - expected_last) > max(1e-6, step_duration * 1e-4):
        return False, f"last-time:{times[-1]}!=expected:{expected_last}"
    for i in range(1, len(times)):
        if times[i] <= times[i - 1]:
            return False, f"non-monotonic:{times[i - 1]}->{times[i]}@index:{i}"
    return True, "ok"


def archive_bad_output(outfile: Path, reason: str) -> None:
    if not outfile.exists():
        return
    stamp = time.strftime("%Y%m%d_%H%M%S")
    safe_reason = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in reason)[:80]
    archived = outfile.with_name(f"{outfile.stem}.invalid_{safe_reason}_{stamp}{outfile.suffix}")
    outfile.replace(archived)


def complete_existing(sample_dir: Path, outfile: Path) -> bool:
    main_path = sample_dir / "main.kvlp"
    metadata_path = sample_dir / "metadata.json"
    if not outfile.is_file() or not metadata_path.is_file() or not main_path.is_file():
        return False
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    valid, _ = validate_output_kvl(main_path, outfile)
    return metadata.get("status") in {"ok", "reused"} and valid


def run_one(sample_dir: Path, sed_simple: str | None, reuse_existing: bool) -> dict[str, object]:
    main_path = sample_dir / "main.kvlp"
    outfile = sample_dir / "output" / "dispersion_out.kvl"
    metadata_path = sample_dir / "metadata.json"
    log_path = sample_dir / "run.log"
    if not main_path.is_file():
        raise FileNotFoundError(main_path)

    metadata: dict[str, object] = {}
    if metadata_path.is_file():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            metadata = {}

    if reuse_existing and complete_existing(sample_dir, outfile):
        valid, reason = True, "ok"
        metadata.update(
            {
                "status": "reused",
                "returncode": 0,
                "seconds": 0.0,
                "output_kvl_bytes": outfile.stat().st_size,
                "command": sed_simple or "",
                "kvl_validation": reason,
            }
        )
    else:
        if sed_simple is None:
            raise FileNotFoundError("Simple/sedSimple was not found on PATH")
        if outfile.exists():
            valid, reason = validate_output_kvl(main_path, outfile)
            if not valid:
                archive_bad_output(outfile, reason)
        start = time.time()
        proc = subprocess.run(
            [sed_simple, relative_to_root(main_path)],
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        log_path.write_text(proc.stdout, encoding="utf-8", newline="\n")
        valid, reason = validate_output_kvl(main_path, outfile)
        metadata.update(
            {
                "status": "ok" if proc.returncode == 0 and valid else "failed",
                "returncode": proc.returncode,
                "seconds": time.time() - start,
                "output_kvl_bytes": outfile.stat().st_size if outfile.is_file() else 0,
                "command": sed_simple,
                "kvl_validation": reason,
            }
        )

    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
        newline="\n",
    )
    return metadata


def main() -> int:
    args = parse_args()
    dataset_root = args.dataset_root if args.dataset_root.is_absolute() else ROOT / args.dataset_root
    sed_simple = shutil.which("Simple") or shutil.which("sedSimple")

    for sample_id in range(args.start_id, args.end_id + 1):
        sample_dir = dataset_root / str(sample_id)
        metadata = run_one(sample_dir, sed_simple, args.reuse_existing)
        print(
            f"[{sample_id}] {metadata.get('status')} "
            f"bytes={metadata.get('output_kvl_bytes', 0)} "
            f"seconds={float(metadata.get('seconds', 0.0)):.2f}",
            flush=True,
        )
        if metadata.get("status") == "failed":
            return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
