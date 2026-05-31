from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any


LABELS = ("genuine", "skilled_forgery")


def load_manifest(manifest_path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def select_fraction(records: list[dict[str, Any]], fraction: float, seed: int) -> list[dict[str, Any]]:
    if not records:
        return []

    rng = random.Random(seed)
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: {label: [] for label in LABELS})
    extras: list[dict[str, Any]] = []

    for record in records:
        user_id = str(record.get("user_id") or "").strip()
        label = str(record.get("sample_label") or "").strip()
        if not user_id or label not in LABELS:
            extras.append(record)
            continue
        grouped[user_id][label].append(record)

    selected: list[dict[str, Any]] = []
    for user_id in sorted(grouped):
        user_records = grouped[user_id]
        for label in LABELS:
            bucket = list(user_records[label])
            if not bucket:
                continue
            rng.shuffle(bucket)
            target = int(round(len(bucket) * fraction))
            if fraction > 0 and target == 0:
                target = 1
            if target >= len(bucket):
                selected.extend(bucket)
            else:
                selected.extend(bucket[:target])

    if extras:
        rng.shuffle(extras)
        selected.extend(extras[: int(round(len(extras) * fraction))])

    return selected


def build_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    users = sorted({str(r.get("user_id") or "").strip() for r in records if str(r.get("user_id") or "").strip()})
    label_counts: dict[str, int] = defaultdict(int)
    for record in records:
        label_counts[str(record.get("sample_label") or "unknown")] += 1

    return {
        "samples": len(records),
        "users": len(users),
        "label_counts": dict(sorted(label_counts.items())),
    }


def write_manifest(out_dir: Path, records: list[dict[str, Any]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a replay mix dataset from baseline and hard-mined manifests")
    parser.add_argument("--baseline-dir", required=True)
    parser.add_argument("--hardmined-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--baseline-frac", type=float, default=0.7)
    parser.add_argument("--hardmined-frac", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    baseline_dir = Path(args.baseline_dir).expanduser().resolve()
    hardmined_dir = Path(args.hardmined_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()

    baseline_manifest = load_manifest(baseline_dir / "manifest.jsonl")
    hardmined_manifest = load_manifest(hardmined_dir / "manifest.jsonl")

    baseline_selected = select_fraction(baseline_manifest, args.baseline_frac, seed=args.seed)
    hardmined_selected = select_fraction(hardmined_manifest, args.hardmined_frac, seed=args.seed + 1)

    combined = baseline_selected + hardmined_selected
    combined.sort(key=lambda record: (str(record.get("user_id") or ""), str(record.get("sample_id") or "")))

    write_manifest(out_dir, combined)

    summary = {
        "baseline_source_dir": str(baseline_dir),
        "hardmined_source_dir": str(hardmined_dir),
        "baseline_fraction": args.baseline_frac,
        "hardmined_fraction": args.hardmined_frac,
        "selected": {
            "baseline": build_summary(baseline_selected),
            "hardmined": build_summary(hardmined_selected),
            "combined": build_summary(combined),
        },
        "notes": "Combined manifest only; sample paths stay absolute so the baseline data is not copied or modified.",
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    selection_csv = out_dir / "selection_summary.csv"
    with selection_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["source", "samples", "users"])
        writer.writeheader()
        writer.writerow({"source": "baseline", "samples": summary["selected"]["baseline"]["samples"], "users": summary["selected"]["baseline"]["users"]})
        writer.writerow({"source": "hardmined", "samples": summary["selected"]["hardmined"]["samples"], "users": summary["selected"]["hardmined"]["users"]})
        writer.writerow({"source": "combined", "samples": summary["selected"]["combined"]["samples"], "users": summary["selected"]["combined"]["users"]})

    print("Wrote replay mix dataset to:", out_dir)
    print(json.dumps(summary["selected"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
