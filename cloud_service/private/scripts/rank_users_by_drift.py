from __future__ import annotations

from pathlib import Path
import json
import sys
import argparse
import shutil

import numpy as np

WORKSPACE = Path.cwd()
BASE = WORKSPACE / "cloud_service" / "private"
DATASET = BASE / "Dataset Task2"

SRC_DIR = BASE / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from app.preprocessing import resample_xy_trajectory, dtw_distance_2d  # noqa: E402


def list_users() -> list[str]:
    ids = set()
    for p in DATASET.glob('U*S*.TXT'):
        stem = p.stem
        if len(stem) >= 3:
            ids.add(stem[:3])
    return sorted(ids)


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


def analyze_user(user_id: str, target_points: int = 200) -> dict:
    enrollment_ids = [f"{user_id}S{i}" for i in range(1, 11)]
    test_ids = [f"{user_id}S{i}" for i in range(11, 21)]
    # ensure files exist
    enrollment = {}
    test = {}
    for sid in enrollment_ids:
        p = DATASET / f"{sid}.TXT"
        if p.exists():
            enrollment[sid] = load_sample(sid)
    for sid in test_ids:
        p = DATASET / f"{sid}.TXT"
        if p.exists():
            test[sid] = load_sample(sid)

    if not enrollment or not test:
        return {"user_id": user_id, "valid": False}

    enroll_medoid, enroll_medoid_distances = dtw_medoid(enrollment)

    # summaries
    enroll_mean = float(np.mean(list(enroll_medoid_distances.values())))

    # compute dtw from enrollment medoid to each test sample
    medoid_traj = make_resampled_xy(enrollment[enroll_medoid], target_points=target_points)
    test_dists = {}
    for sid, data in test.items():
        traj = make_resampled_xy(data, target_points=target_points)
        test_dists[sid] = float(dtw_distance_2d(medoid_traj, traj))

    test_mean = float(np.mean(list(test_dists.values())))

    # cross mean (all pairs enroll x test)
    enroll_trajs = [make_resampled_xy(d, target_points=target_points) for d in enrollment.values()]
    test_trajs = [make_resampled_xy(d, target_points=target_points) for d in test.values()]
    cross = []
    for et in enroll_trajs:
        for tt in test_trajs:
            cross.append(float(dtw_distance_2d(et, tt)))
    cross_mean = float(np.mean(cross)) if cross else 0.0

    # focus_test: test sample farthest from enroll medoid
    focus_test = max(test_dists.keys(), key=lambda k: test_dists[k])

    return {
        "user_id": user_id,
        "valid": True,
        "enroll_medoid": enroll_medoid,
        "enroll_mean_dtw": enroll_mean,
        "test_mean_dtw": test_mean,
        "cross_mean_dtw": cross_mean,
        "focus_test": focus_test,
        "n_enroll": len(enrollment),
        "n_test": len(test),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--top", type=int, default=20)
    parser.add_argument("--target-points", type=int, default=200)
    parser.add_argument("--out-dir", default=str(BASE))
    parser.add_argument("--hard-mine", action="store_true", help="Copy medoid+focus samples for top users to a hard_mining folder")
    args = parser.parse_args()

    users = list_users()
    results = []
    for u in users:
        try:
            r = analyze_user(u, target_points=args.target_points)
        except Exception as e:
            r = {"user_id": u, "valid": False, "error": repr(e)}
        results.append(r)

    # keep only valid
    valid = [r for r in results if r.get("valid")]
    # metric: delta = cross_mean - enroll_mean
    for r in valid:
        r["delta_cross_enroll"] = r["cross_mean_dtw"] - r["enroll_mean_dtw"]

    ranked = sorted(valid, key=lambda x: x["delta_cross_enroll"], reverse=True)
    topn = ranked[: args.top]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"top_{args.top}_drift_users.json"
    out_csv = out_dir / f"top_{args.top}_drift_users.csv"
    out_json.write_text(json.dumps(topn, ensure_ascii=False, indent=2), encoding="utf-8")

    # write CSV
    with open(out_csv, "w", encoding="utf-8") as fh:
        fh.write("user_id,enroll_medoid,enroll_mean_dtw,test_mean_dtw,cross_mean_dtw,delta_cross_enroll,focus_test,n_enroll,n_test\n")
        for r in topn:
            fh.write(f"{r['user_id']},{r['enroll_medoid']},{r['enroll_mean_dtw']:.3f},{r['test_mean_dtw']:.3f},{r['cross_mean_dtw']:.3f},{r['delta_cross_enroll']:.3f},{r['focus_test']},{r['n_enroll']},{r['n_test']}\n")

    print(f"Wrote: {out_json} {out_csv}")

    if args.hard_mine:
        hm_dir = out_dir / "hard_mining_top_users"
        hm_dir.mkdir(parents=True, exist_ok=True)
        for r in topn:
            udir = hm_dir / r["user_id"]
            udir.mkdir(parents=True, exist_ok=True)
            # copy enroll medoid and focus test
            med = DATASET / f"{r['enroll_medoid']}.TXT"
            foc = DATASET / f"{r['focus_test']}.TXT"
            if med.exists():
                shutil.copy2(med, udir / med.name)
            if foc.exists():
                shutil.copy2(foc, udir / foc.name)
        print(f"Hard-mining package created at: {hm_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
