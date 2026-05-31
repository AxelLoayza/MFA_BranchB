from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict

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
    intelligent_truncate,
    normalize_features,
)


def load_sample(sample_id: str) -> np.ndarray:
    path = DATASET / f"{sample_id}.TXT"
    if not path.exists():
        raise FileNotFoundError(path)
    data = np.loadtxt(path, skiprows=1)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    return data.astype(float)


def make_variants_all(data: np.ndarray, target_points: int = 200, norm_mode: str = "balanced") -> Dict[str, np.ndarray]:
    resampled = resample_to_frequency(data, target_freq=100)
    smoothed = smooth_coordinates(resampled)
    features = extract_advanced_features(smoothed)
    features_norm = normalize_features(features, mode=norm_mode)

    if len(features_norm) > target_points:
        truncated, _ = intelligent_truncate(features_norm, target=target_points)
        all_a = truncated
    else:
        all_a = features_norm
    # resample each column jointly to target_points
    if all_a.shape[0] != target_points:
        # linear interp on index
        orig_idx = np.linspace(0.0, 1.0, all_a.shape[0])
        tgt_idx = np.linspace(0.0, 1.0, target_points)
        all_res = np.zeros((target_points, all_a.shape[1]), dtype=float)
        for c in range(all_a.shape[1]):
            all_res[:, c] = np.interp(tgt_idx, orig_idx, all_a[:, c])
    else:
        all_res = all_a

    # preserve tail variant
    if len(features_norm) > target_points:
        tail = features_norm[-target_points:, :]
    else:
        tail = features_norm
    if tail.shape[0] != target_points:
        orig_idx = np.linspace(0.0, 1.0, tail.shape[0])
        tgt_idx = np.linspace(0.0, 1.0, target_points)
        tail_res = np.zeros((target_points, tail.shape[1]), dtype=float)
        for c in range(tail.shape[1]):
            tail_res[:, c] = np.interp(tgt_idx, orig_idx, tail[:, c])
    else:
        tail_res = tail

    return {"intelligent": all_res, "preserve_tail": tail_res}


def dtw_multivariate(sequence_a: np.ndarray, sequence_b: np.ndarray) -> float:
    len_a = len(sequence_a)
    len_b = len(sequence_b)

    if len_a == 0 or len_b == 0:
        return float("inf")

    cost_matrix = np.full((len_a + 1, len_b + 1), np.inf, dtype=float)
    cost_matrix[0, 0] = 0.0

    for i in range(1, len_a + 1):
        for j in range(1, len_b + 1):
            point_cost = float(np.linalg.norm(sequence_a[i - 1] - sequence_b[j - 1]))
            cost_matrix[i, j] = point_cost + min(
                cost_matrix[i - 1, j],
                cost_matrix[i, j - 1],
                cost_matrix[i - 1, j - 1],
            )

    return float(cost_matrix[len_a, len_b])


def dtw_medoid_xy(samples: Dict[str, np.ndarray], target_points: int = 200) -> tuple[str, Dict[str, float]]:
    ids = list(samples.keys())
    trajectories = [resample_xy_trajectory(samples[sid][:, :2], target_points=target_points) for sid in ids]
    n = len(ids)
    distance_matrix = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            dist = dtw_multivariate(trajectories[i], trajectories[j])  # 2D vectors
            distance_matrix[i, j] = dist
            distance_matrix[j, i] = dist
    medoid_index = int(np.argmin(distance_matrix.mean(axis=1)))
    medoid_id = ids[medoid_index]
    return medoid_id, {ids[i]: float(distance_matrix[medoid_index, i]) for i in range(n)}


def analyze_user(user_id: str, target_points: int = 200, out_dir: Path | None = None, include_impostors: bool = True) -> dict:
    enrollment_ids = [f"{user_id}S{i}" for i in range(1, 11)]
    test_ids = [f"{user_id}S{i}" for i in range(11, 21)]
    forgery_ids = [f"{user_id}S{i}" for i in range(21, 41)]

    enrollment = {sid: load_sample(sid) for sid in enrollment_ids if (DATASET / f"{sid}.TXT").exists()}
    test = {sid: load_sample(sid) for sid in test_ids if (DATASET / f"{sid}.TXT").exists()}
    forgeries = {sid: load_sample(sid) for sid in forgery_ids if (DATASET / f"{sid}.TXT").exists()} if include_impostors else {}

    if not enrollment or not test:
        return {"user_id": user_id, "valid": False}

    # medoid based on xy trajectories as before
    enroll_medoid, _ = dtw_medoid_xy(enrollment, target_points=target_points)
    medoid_sample = enrollment[enroll_medoid]

    medoid_vars_xy = make_variants_xy(medoid_sample, target_points=target_points) if True else None
    medoid_vars_all = make_variants_all(medoid_sample, target_points=target_points)

    rows = []
    gen_better_counts = {"intelligent": 0, "preserve_tail": 0, "equal": 0}
    gen_deltas = []

    for sid, sample in test.items():
        vars_xy = make_variants_xy(sample, target_points=target_points)
        vars_all = make_variants_all(sample, target_points=target_points)

        d_int_xy = float(dtw_multivariate(medoid_vars_xy["intelligent"], vars_xy["intelligent"]))
        d_tail_xy = float(dtw_multivariate(medoid_vars_xy["preserve_tail"], vars_xy["preserve_tail"]))

        d_int_all = float(dtw_multivariate(medoid_vars_all["intelligent"], vars_all["intelligent"]))
        d_tail_all = float(dtw_multivariate(medoid_vars_all["preserve_tail"], vars_all["preserve_tail"]))

        # Decide on xy result
        if abs(d_tail_xy - d_int_xy) < 1e-9:
            better_xy = "equal"
            delta_xy = 0.0
        elif d_int_xy < d_tail_xy:
            better_xy = "intelligent"
            delta_xy = d_tail_xy - d_int_xy
        else:
            better_xy = "preserve_tail"
            delta_xy = d_tail_xy - d_int_xy
        gen_better_counts[better_xy] += 1
        gen_deltas.append(delta_xy)

        rows.append({
            "sample_id": sid,
            "dtw_intelligent_xy": d_int_xy,
            "dtw_preserve_tail_xy": d_tail_xy,
            "dtw_intelligent_all": d_int_all,
            "dtw_preserve_tail_all": d_tail_all,
            "delta_preserve_minus_intelligent_xy": delta_xy,
            "delta_preserve_minus_intelligent_all": d_tail_all - d_int_all,
            "better_xy": better_xy,
        })

    forg_rows = []
    forg_better_counts = {"intelligent": 0, "preserve_tail": 0, "equal": 0}
    forg_deltas = []
    for sid, sample in forgeries.items():
        vars_xy = make_variants_xy(sample, target_points=target_points)
        vars_all = make_variants_all(sample, target_points=target_points)

        d_int_xy = float(dtw_multivariate(medoid_vars_xy["intelligent"], vars_xy["intelligent"]))
        d_tail_xy = float(dtw_multivariate(medoid_vars_xy["preserve_tail"], vars_xy["preserve_tail"]))

        d_int_all = float(dtw_multivariate(medoid_vars_all["intelligent"], vars_all["intelligent"]))
        d_tail_all = float(dtw_multivariate(medoid_vars_all["preserve_tail"], vars_all["preserve_tail"]))

        if abs(d_tail_xy - d_int_xy) < 1e-9:
            better_xy = "equal"
            delta_xy = 0.0
        elif d_int_xy < d_tail_xy:
            better_xy = "intelligent"
            delta_xy = d_tail_xy - d_int_xy
        else:
            better_xy = "preserve_tail"
            delta_xy = d_tail_xy - d_int_xy
        forg_better_counts[better_xy] += 1
        forg_deltas.append(delta_xy)

        forg_rows.append({
            "sample_id": sid,
            "dtw_intelligent_xy": d_int_xy,
            "dtw_preserve_tail_xy": d_tail_xy,
            "dtw_intelligent_all": d_int_all,
            "dtw_preserve_tail_all": d_tail_all,
            "delta_preserve_minus_intelligent_xy": delta_xy,
            "delta_preserve_minus_intelligent_all": d_tail_all - d_int_all,
            "better_xy": better_xy,
        })

    summary = {
        "user_id": user_id,
        "enroll_medoid": enroll_medoid,
        "n_test": len(rows),
        "n_forgeries": len(forg_rows),
        "gen_better_counts": gen_better_counts,
        "forg_better_counts": forg_better_counts,
        "mean_delta_gen_xy": float(np.mean(gen_deltas)) if gen_deltas else None,
        "median_delta_gen_xy": float(np.median(gen_deltas)) if gen_deltas else None,
        "mean_delta_forg_xy": float(np.mean(forg_deltas)) if forg_deltas else None,
        "median_delta_forg_xy": float(np.median(forg_deltas)) if forg_deltas else None,
        "rows": rows,
        "forg_rows": forg_rows,
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        out_json = out_dir / f"{user_id}_truncation_impostor_eval.json"
        out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    return summary


# reuse make_variants_xy from existing module to avoid duplication
from app.preprocessing import (
    resample_to_frequency as _r,
    smooth_coordinates as _s,
    extract_advanced_features as _e,
    resample_xy_trajectory as _rxy,
    intelligent_truncate as _it,
)

# import function by name (works because we're in same package)
# define wrapper to call original make_variants_xy behavior

def make_variants_xy(data: np.ndarray, target_points: int = 200) -> Dict[str, np.ndarray]:
    resampled = _r(data, target_freq=100)
    smoothed = _s(resampled)
    features = _e(smoothed)

    if len(features) > target_points:
        truncated, _ = _it(features, target=target_points)
        xy_a = truncated[:, :2]
    else:
        xy_a = features[:, :2]
    xy_a = _rxy(xy_a, target_points)

    if len(features) > target_points:
        tail = features[-target_points:, :2]
    else:
        tail = features[:, :2]
    xy_b = _rxy(tail, target_points)

    return {"intelligent": xy_a, "preserve_tail": xy_b}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--users", nargs="+", required=True)
    parser.add_argument("--target-points", type=int, default=200)
    parser.add_argument("--out-dir", default=str(BASE / "truncation_impostor_eval"))
    parser.add_argument("--no-impostors", dest="impostors", action="store_false")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    for user in args.users:
        try:
            s = analyze_user(user, target_points=args.target_points, out_dir=out_dir, include_impostors=args.impostors)
            summaries.append(s)
        except Exception as e:
            summaries.append({"user_id": user, "error": str(e)})

    (out_dir / "summary.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"out_dir": str(out_dir), "users": args.users}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
