from __future__ import annotations

from pathlib import Path
import csv
import json
import shutil
import argparse

import numpy as np


WORKSPACE = Path.cwd()
BASE = WORKSPACE / "cloud_service" / "private"


def load_top_users(csv_path: Path) -> list[str]:
    users: list[str] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            user_id = (row.get("user_id") or "").strip()
            if user_id:
                users.append(user_id)
    return users


def load_manifest(manifest_path: Path) -> list[dict]:
    records: list[dict] = []
    with manifest_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def trim_variant(matrix: np.ndarray, mode: str) -> np.ndarray:
    n = len(matrix)
    if n < 30:
        return matrix.copy()

    start = max(0, int(round(n * 0.10)))
    tail_cut = max(0, int(round(n * 0.05)))

    if mode == "keep_tail":
        trimmed = matrix[start:]
    elif mode == "center_keep":
        end = max(start + 1, n - tail_cut)
        trimmed = matrix[start:end]
    else:
        trimmed = matrix.copy()

    if len(trimmed) < 20:
        return matrix.copy()
    return trimmed


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a pilot core-fields dataset with hard-mining augmentations")
    parser.add_argument("--core-dir", default=str(BASE / "Task2_CoreFields"))
    parser.add_argument("--top-users-csv", default=str(BASE / "top_20_drift_users.csv"))
    parser.add_argument("--output-dir", default=str(BASE / "Task2_CoreFields_hardmined_pilot"))
    parser.add_argument("--augment", action="store_true", help="Add augmented variants for top users")
    args = parser.parse_args()

    core_dir = Path(args.core_dir).expanduser().resolve()
    top_users_csv = Path(args.top_users_csv).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = core_dir / "manifest.jsonl"
    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)

    records = load_manifest(manifest_path)
    top_users = set(load_top_users(top_users_csv)) if top_users_csv.exists() else set()

    out_manifest: list[dict] = []
    copied = 0
    augmented = 0

    # Reuse the original core-field files for the baseline samples.
    for record in records:
        output_path = Path(record["output_path"])
        if not output_path.exists():
            raise FileNotFoundError(output_path)

        out_manifest.append(record)
        copied += 1

        if not args.augment:
            continue

        user_id = str(record.get("user_id") or "")
        if user_id not in top_users:
            continue

        sample_id = str(record.get("sample_id") or output_path.stem)
        sample_label = str(record.get("sample_label") or "genuine")
        matrix = np.load(output_path, allow_pickle=False)
        if matrix.ndim != 2 or matrix.shape[1] < 4:
            continue
        core = np.asarray(matrix[:, :4], dtype=np.float32)

        augment_specs = [
            ("keep_tail", "aug_keep_tail"),
            ("center_keep", "aug_center_keep"),
        ]

        for mode, suffix in augment_specs:
            variant = trim_variant(core, mode)
            aug_sample_id = f"{sample_id}__{suffix}"
            aug_output_path = output_dir / user_id / f"{aug_sample_id}.npy"
            ensure_parent(aug_output_path)
            np.save(aug_output_path, variant.astype(np.float32, copy=False))

            out_manifest.append(
                {
                    "user_id": user_id,
                    "sample_id": aug_sample_id,
                    "sample_index": record.get("sample_index"),
                    "sample_label": sample_label,
                    "source_path": record.get("source_path"),
                    "output_path": str(aug_output_path),
                    "num_points": int(len(variant)),
                    "duration_ms": int(variant[-1, 2] - variant[0, 2]) if len(variant) >= 2 else 0,
                    "columns": record.get("columns", ["0", "1", "2", "6"]),
                    "augmentation": suffix,
                    "augmentation_source_sample_id": sample_id,
                }
            )
            augmented += 1

    with (output_dir / "manifest.jsonl").open("w", encoding="utf-8") as handle:
        for record in out_manifest:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    summary = {
        "source_core_dir": str(core_dir),
        "top_users_csv": str(top_users_csv),
        "output_dir": str(output_dir),
        "original_records": copied,
        "augmented_records": augmented,
        "top_users_count": len(top_users),
        "augmentations_per_sample": 2 if args.augment else 0,
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
