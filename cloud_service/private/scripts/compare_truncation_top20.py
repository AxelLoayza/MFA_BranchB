from __future__ import annotations

from pathlib import Path
import json
import sys
import argparse

import numpy as np
import matplotlib.pyplot as plt

WORKSPACE = Path.cwd()
BASE = WORKSPACE / "cloud_service" / "private"
DATASET = BASE / "Dataset Task2"

SRC_DIR = BASE / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from app.preprocessing import (
    resample_to_frequency,
    smooth_coordinates,
    extract_advanced_features,
    resample_xy_trajectory,
    dtw_distance_2d,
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
    # steps: resample freq -> smooth -> features
    resampled = resample_to_frequency(data, target_freq=100)
    smoothed = smooth_coordinates(resampled)
    features = extract_advanced_features(smoothed)

    # Variant A: intelligent truncation then resample XY to target
    if len(features) > target_points:
        truncated, _ = intelligent_truncate(features, target=target_points)
        xy_a = truncated[:, :2]
    else:
        xy_a = features[:, :2]
    xy_a = resample_xy_trajectory(xy_a, target_points)

    # Variant B: preserve tail (take last points) then resample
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

    enroll_medoid, enroll_medoid_distances = dtw_medoid(enrollment, target_points=target_points)
    focus_test = max(test.keys(), key=lambda sid: enroll_medoid_distances.get(sid, 0.0))

    medoid_sample = enrollment[enroll_medoid]
    focus_sample = test[focus_test]

    medoid_vars = make_variants_xy(medoid_sample, target_points=target_points)
    focus_vars = make_variants_xy(focus_sample, target_points=target_points)

    results = {}
    for vname in ["intelligent", "preserve_tail"]:
        med_xy = medoid_vars[vname]
        foc_xy = focus_vars[vname]
        dist = float(dtw(med_xy, foc_xy))
        results[vname] = {"dtw": dist}

    # Save overlay PNG comparing both variants
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        for ax, vname in zip(axes, ["intelligent", "preserve_tail"]):
            med_xy = medoid_vars[vname]
            foc_xy = focus_vars[vname]
            ax.plot(med_xy[:, 0], med_xy[:, 1], label=f"medoid ({enroll_medoid})", linewidth=2)
            ax.plot(foc_xy[:, 0], foc_xy[:, 1], label=f"focus ({focus_test})", linewidth=2)
            ax.set_title(vname)
            ax.set_aspect('equal', adjustable='box')
            ax.grid(alpha=0.2)
            ax.legend()
        out_png = out_dir / f"{user_id}_truncation_compare.png"
        fig.tight_layout()
        fig.savefig(out_png, dpi=150)
        plt.close(fig)

        out_json = out_dir / f"{user_id}_truncation_compare.json"
        payload = {
            "user_id": user_id,
            "enroll_medoid": enroll_medoid,
            "focus_test": focus_test,
            "results": results,
        }
        out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    return {"user_id": user_id, "enroll_medoid": enroll_medoid, "focus_test": focus_test, "results": results}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-json", default=str(BASE / "top_20_drift_users.json"))
    parser.add_argument("--out-dir", default=str(BASE / "truncation_comparison"))
    parser.add_argument("--target-points", type=int, default=200)
    args = parser.parse_args()

    top = json.loads(Path(args.top_json).read_text(encoding='utf-8'))
    out_dir = Path(args.out_dir)
    summary = []
    for entry in top:
        uid = entry.get('user_id')
        try:
            r = analyze_user(uid, target_points=args.target_points, out_dir=out_dir)
        except Exception as e:
            r = {"user_id": uid, "error": repr(e)}
        summary.append(r)

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    Path(args.out_dir, "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f"Wrote truncation comparison results to: {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
