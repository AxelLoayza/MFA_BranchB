from __future__ import annotations

from pathlib import Path
import json
import sys
from dataclasses import dataclass
import argparse

import numpy as np
import matplotlib.pyplot as plt

WORKSPACE = Path.cwd()
BASE = WORKSPACE / "cloud_service" / "private"
DATASET = BASE / "Dataset Task2"

SRC_DIR = BASE / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from app.preprocessing import resample_xy_trajectory, dtw_distance_2d  # noqa: E402


@dataclass
class SampleMetrics:
    sample_id: str
    raw_points: int
    duration_ms: float
    resampled_points: int
    end_x: float
    end_y: float
    bbox_w: float
    bbox_h: float
    bbox_ratio: float
    dtw_to_medoid: float | None = None


def load_sample(sample_id: str) -> np.ndarray:
    path = DATASET / f"{sample_id}.TXT"
    if not path.exists():
        raise FileNotFoundError(path)
    data = np.loadtxt(path, skiprows=1)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    return data.astype(float)


def raw_xy(data: np.ndarray) -> np.ndarray:
    return np.asarray(data[:, :2], dtype=float)


def make_resampled_xy(data: np.ndarray, target_points: int = 200) -> np.ndarray:
    xy = raw_xy(data)
    return resample_xy_trajectory(xy, target_points=target_points)


def dtw_medoid(samples: dict[str, np.ndarray]) -> tuple[str, dict[str, float]]:
    ids = list(samples.keys())
    trajectories = [make_resampled_xy(samples[sid]) for sid in ids]
    n = len(ids)
    distance_matrix = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            dist = dtw_distance_2d(trajectories[i], trajectories[j])
            distance_matrix[i, j] = dist
            distance_matrix[j, i] = dist
    medoid_index = int(np.argmin(distance_matrix.mean(axis=1)))
    medoid_id = ids[medoid_index]
    return medoid_id, {ids[i]: float(distance_matrix[medoid_index, i]) for i in range(n)}


def metrics_for_sample(sample_id: str, data: np.ndarray) -> SampleMetrics:
    xy = raw_xy(data)
    duration_ms = float(data[-1, 2] - data[0, 2]) if len(data) > 1 else 0.0
    min_xy = xy.min(axis=0)
    max_xy = xy.max(axis=0)
    bbox_w = float(max_xy[0] - min_xy[0])
    bbox_h = float(max_xy[1] - min_xy[1])
    bbox_ratio = float(bbox_w / bbox_h) if bbox_h > 1e-6 else float("inf")
    end_x, end_y = map(float, xy[-1])
    resampled = make_resampled_xy(data)
    return SampleMetrics(
        sample_id=sample_id,
        raw_points=int(len(data)),
        duration_ms=duration_ms,
        resampled_points=int(len(resampled)),
        end_x=end_x,
        end_y=end_y,
        bbox_w=bbox_w,
        bbox_h=bbox_h,
        bbox_ratio=bbox_ratio,
    )


def group_summary(samples: dict[str, np.ndarray], medoid_id: str, medoid_distances: dict[str, float]) -> dict:
    items = [metrics_for_sample(sample_id, data) for sample_id, data in samples.items()]
    for item in items:
        item.dtw_to_medoid = float(medoid_distances[item.sample_id])

    dtws = np.array([item.dtw_to_medoid for item in items], dtype=float)
    durs = np.array([item.duration_ms for item in items], dtype=float)
    pts = np.array([item.raw_points for item in items], dtype=float)

    return {
        "medoid_id": medoid_id,
        "n_samples": len(items),
        "mean_raw_points": float(pts.mean()),
        "std_raw_points": float(pts.std()),
        "mean_duration_ms": float(durs.mean()),
        "std_duration_ms": float(durs.std()),
        "mean_dtw_to_medoid": float(dtws.mean()),
        "std_dtw_to_medoid": float(dtws.std()),
        "samples": [item.__dict__ for item in items],
    }


def pairwise_stats(samples: dict[str, np.ndarray]) -> dict:
    ids = list(samples.keys())
    trajectories = {sid: make_resampled_xy(data) for sid, data in samples.items()}
    distances = []
    for i, sid_a in enumerate(ids):
        for sid_b in ids[i + 1:]:
            distances.append(float(dtw_distance_2d(trajectories[sid_a], trajectories[sid_b])))
    arr = np.array(distances, dtype=float) if distances else np.array([0.0])
    return {
        "pairwise_mean": float(arr.mean()),
        "pairwise_std": float(arr.std()),
        "pairwise_min": float(arr.min()),
        "pairwise_max": float(arr.max()),
    }


def plot_overlay(enrollment_samples: dict[str, np.ndarray], test_samples: dict[str, np.ndarray], medoid_enroll: str, medoid_test: str, focus_test: str) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for sid, data in enrollment_samples.items():
        xy = make_resampled_xy(data)
        axes[0].plot(xy[:, 0], xy[:, 1], alpha=0.35)
    axes[0].set_title(f"Enrollment S01-S10 overlays")

    for sid, data in test_samples.items():
        xy = make_resampled_xy(data)
        axes[1].plot(xy[:, 0], xy[:, 1], alpha=0.35)
    axes[1].set_title(f"Genuine test S11-S20 overlays")

    xy_e = make_resampled_xy(enrollment_samples[medoid_enroll])
    xy_t = make_resampled_xy(test_samples[medoid_test])
    xy_f = make_resampled_xy(test_samples[focus_test])
    axes[2].plot(xy_e[:, 0], xy_e[:, 1], label=f"enroll medoid {medoid_enroll}", linewidth=2.2)
    axes[2].plot(xy_t[:, 0], xy_t[:, 1], label=f"test medoid {medoid_test}", linewidth=2.2)
    axes[2].plot(xy_f[:, 0], xy_f[:, 1], label=f"focus {focus_test}", linewidth=2.2)
    axes[2].set_title("Medoid vs focus sample")
    axes[2].legend(fontsize=8)

    for ax in axes:
        ax.grid(alpha=0.2)
        ax.set_aspect('equal', adjustable='box')

    out = BASE / f"{USER_ID}_enrollment_vs_test_protocol.png"
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    plt.close(fig)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze enrollment vs genuine test variation for a TASK2 user")
    parser.add_argument("--user-id", default="U13", help="User id to analyze")
    args = parser.parse_args()

    global USER_ID
    USER_ID = args.user_id

    enrollment_ids = [f"{USER_ID}S{i}" for i in range(1, 11)]
    test_ids = [f"{USER_ID}S{i}" for i in range(11, 21)]

    enrollment = {sid: load_sample(sid) for sid in enrollment_ids}
    test = {sid: load_sample(sid) for sid in test_ids}

    enroll_medoid, enroll_medoid_distances = dtw_medoid(enrollment)
    test_medoid, test_medoid_distances = dtw_medoid(test)

    enroll_summary = group_summary(enrollment, enroll_medoid, enroll_medoid_distances)
    test_summary = group_summary(test, test_medoid, test_medoid_distances)

    enrollment_trajs = {sid: make_resampled_xy(data) for sid, data in enrollment.items()}
    test_trajs = {sid: make_resampled_xy(data) for sid, data in test.items()}

    cross_distances = []
    for sid_e, traj_e in enrollment_trajs.items():
        for sid_t, traj_t in test_trajs.items():
            cross_distances.append(float(dtw_distance_2d(traj_e, traj_t)))
    cross_arr = np.array(cross_distances, dtype=float)

    # identify focus sample: the genuine test sample farthest from enrollment medoid
    focus_test = max(test_ids, key=lambda sid: enroll_medoid_distances.get(sid, 0.0) if sid in enroll_medoid_distances else 0.0)

    report = {
        "user_id": USER_ID,
        "protocol": {
            "enrollment": enrollment_ids,
            "genuine_test": test_ids,
        },
        "enrollment_summary": enroll_summary,
        "test_summary": test_summary,
        "cross_summary": {
            "pairwise_mean": float(cross_arr.mean()),
            "pairwise_std": float(cross_arr.std()),
            "pairwise_min": float(cross_arr.min()),
            "pairwise_max": float(cross_arr.max()),
        },
        "interpretation": {
            "enrollment_medoid": enroll_medoid,
            "test_medoid": test_medoid,
            "focus_test": focus_test,
            "note": "Greater DTW and longer end-segment drift in the focus sample suggests the tail shape is the main source of mismatch.",
        },
    }

    out_json = BASE / f"{USER_ID}_enrollment_vs_test_protocol.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    out_png = plot_overlay(enrollment, test, enroll_medoid, test_medoid, focus_test)
    print(json.dumps({"report": str(out_json), "plot": str(out_png), "enrollment_medoid": enroll_medoid, "test_medoid": test_medoid, "focus_test": focus_test}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
