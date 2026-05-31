"""
Analyze resampling / truncation / padding behavior across Task2_CoreFields.

Reports per-user counts: total samples, padded count, truncated count, and
fraction truncated. Uses the same preprocessing helpers as the pipeline.
"""
from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR = SCRIPT_DIR.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from app.preprocessing import (
    resample_to_frequency,
    intelligent_truncate,
    apply_padding_with_mask,
    smooth_coordinates,
    extract_advanced_features,
)


def analyze(core_root: Path, target_frequency: int = 100, target_length: int = 400) -> dict:
    stats = {}
    for user_dir in sorted(core_root.iterdir()):
        if not user_dir.is_dir():
            continue
        user = user_dir.name
        files = list(user_dir.glob("*.npy"))
        total = 0
        padded = 0
        truncated = 0
        lengths = []
        for f in files:
            try:
                arr = np.load(str(f)).astype(np.float32)
            except Exception:
                continue
            total += 1
            resampled = resample_to_frequency(arr, target_freq=target_frequency)
            sm = smooth_coordinates(resampled)
            feats = extract_advanced_features(sm)
            lengths.append(feats.shape[0])
            truncated_flag = feats.shape[0] > target_length
            if truncated_flag:
                truncated += 1
            else:
                padded += 1

        stats[user] = {
            "total": total,
            "padded": padded,
            "truncated": truncated,
            "frac_truncated": float(truncated / total) if total > 0 else 0.0,
            "median_resampled_len": float(np.median(lengths)) if lengths else 0,
        }
    return stats


def main():
    workspace = Path.cwd()
    core_root = workspace / "cloud_service" / "private" / "Task2_CoreFields"
    if not core_root.exists():
        raise SystemExit(f"Core fields directory not found: {core_root}")
    out = analyze(core_root)
    out_path = workspace / "cloud_service" / "private" / "Task2_Embedding" / "diagnostics" / "resample_truncation_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Wrote:", out_path)


if __name__ == "__main__":
    main()
