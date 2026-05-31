from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

WORKSPACE = Path.cwd()
BASE = WORKSPACE / "cloud_service" / "private"
DATASET = BASE / "Dataset Task2"

SRC_DIR = BASE / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from app.preprocessing import (  # noqa: E402
    resample_to_frequency,
    smooth_coordinates,
    extract_advanced_features,
    resample_xy_trajectory,
    dtw_distance_2d as dtw,
    intelligent_truncate,
)


def load_sample(sample_id: str) -> np.ndarray:
    path = DATASET / f"{sample_id}.TXT"
    if not path.exists():
        raise FileNotFoundError(path)
    data = np.loadtxt(path, skiprows=1)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    return data.astype(float)


def make_variants_xy(data: np.ndarray, target_points: int = 200) -> dict:
    resampled = resample_to_frequency(data, target_freq=100)
    smoothed = smooth_coordinates(resampled)
    features = extract_advanced_features(smoothed)

    if len(features) > target_points:
        truncated, _ = intelligent_truncate(features, target=target_points)
        xy_a = truncated[:, :2]
    else:
        xy_a = features[:, :2]
    xy_a = resample_xy_trajectory(xy_a, target_points)

    if len(features) > target_points:
        tail = features[-target_points:, :2]
    else:
        tail = features[:, :2]
    xy_b = resample_xy_trajectory(tail, target_points)

    return {"intelligent": xy_a, "preserve_tail": xy_b}


def dtw_medoid(samples: dict[str, np.ndarray], target_points: int = 200) -> tuple[str, dict[str, float]]:
    ids = list(samples.keys())
    trajectories = [resample_xy_trajectory(samples[sid][:, :2], target_points=target_points) for sid in ids]
    n = len(ids)
    distance_matrix = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            dist = dtw(trajectories[i], trajectories[j])
            distance_matrix[i, j] = dist
            distance_matrix[j, i] = dist
    medoid_index = int(np.argmin(distance_matrix.mean(axis=1)))
    medoid_id = ids[medoid_index]
    return medoid_id, {ids[i]: float(distance_matrix[medoid_index, i]) for i in range(n)}


def analyze_user(user_id: str, target_points: int = 200, out_dir: Path | None = None) -> dict:
    enrollment_ids = [f"{user_id}S{i}" for i in range(1, 11)]
    test_ids = [f"{user_id}S{i}" for i in range(11, 21)]

    enrollment = {sid: load_sample(sid) for sid in enrollment_ids if (DATASET / f"{sid}.TXT").exists()}
    test = {sid: load_sample(sid) for sid in test_ids if (DATASET / f"{sid}.TXT").exists()}

    if not enrollment or not test:
        return {"user_id": user_id, "valid": False}

    enroll_medoid, _ = dtw_medoid(enrollment, target_points=target_points)
    medoid_sample = enrollment[enroll_medoid]
    medoid_vars = make_variants_xy(medoid_sample, target_points=target_points)

    rows = []
    better_counts = {"intelligent": 0, "preserve_tail": 0, "equal": 0}
    deltas = []
    for sid, sample in test.items():
        vars_xy = make_variants_xy(sample, target_points=target_points)
        d_int = float(dtw(medoid_vars["intelligent"], vars_xy["intelligent"]))
        d_tail = float(dtw(medoid_vars["preserve_tail"], vars_xy["preserve_tail"]))
        if abs(d_tail - d_int) < 1e-9:
            better = "equal"
            delta = 0.0
        elif d_int < d_tail:
            better = "intelligent"
            delta = d_tail - d_int
        else:
            better = "preserve_tail"
            delta = d_tail - d_int
        better_counts[better] += 1
        deltas.append(delta)
        rows.append({"sample_id": sid, "dtw_intelligent": d_int, "dtw_preserve_tail": d_tail, "better": better, "delta_preserve_minus_intelligent": delta})

    rows_sorted = sorted(rows, key=lambda r: r["sample_id"])
    summary = {
        "user_id": user_id,
        "enroll_medoid": enroll_medoid,
        "n_test": len(rows_sorted),
        "better_counts": better_counts,
        "mean_delta_preserve_minus_intelligent": float(np.mean([r["delta_preserve_minus_intelligent"] for r in rows_sorted])) if rows_sorted else None,
        "median_delta_preserve_minus_intelligent": float(np.median([r["delta_preserve_minus_intelligent"] for r in rows_sorted])) if rows_sorted else None,
        "rows": rows_sorted,
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        out_json = out_dir / f"{user_id}_truncation_batch.json"
        out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

        fig, ax = plt.subplots(figsize=(10, 4))
        x = np.arange(len(rows_sorted))
        ax.bar(x - 0.2, [r["dtw_intelligent"] for r in rows_sorted], width=0.4, label="intelligent")
        ax.bar(x + 0.2, [r["dtw_preserve_tail"] for r in rows_sorted], width=0.4, label="preserve_tail")
        ax.set_xticks(x)
        ax.set_xticklabels([r["sample_id"] for r in rows_sorted], rotation=45, ha="right")
        ax.set_ylabel("DTW")
        ax.set_title(f"{user_id}: DTW across test genuines")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / f"{user_id}_truncation_batch.png", dpi=150)
        plt.close(fig)

    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--users", nargs="+", required=True)
    parser.add_argument("--target-points", type=int, default=200)
    parser.add_argument("--out-dir", default=str(BASE / "truncation_comparison_focused_batch"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summaries = [analyze_user(user_id, target_points=args.target_points, out_dir=out_dir) for user_id in args.users]
    (out_dir / "summary.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"out_dir": str(out_dir), "users": args.users}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
