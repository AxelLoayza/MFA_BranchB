from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None

from compare_holdout_baseline_vs_pilot import evaluate_model


CRITICAL_USERS = ["U23", "U33", "U34", "U24", "U40", "U39"]


def bootstrap_far(genuines: np.ndarray, impostors: np.ndarray, pct_thr: float, n_boot: int, sample_size: int) -> np.ndarray:
    thr = np.percentile(genuines, pct_thr)
    sample_size = min(sample_size, len(impostors))
    if sample_size <= 0:
        return np.array([], dtype=np.float32)

    fars = []
    for _ in range(n_boot):
        sample = np.random.choice(impostors, size=sample_size, replace=True)
        fars.append(float((sample <= thr).sum()) / len(sample))
    return np.array(fars, dtype=np.float32)


def load_user_distance_sets(model_root: Path):
    eval_res = evaluate_model(model_root)
    per_sample = eval_res.get("per_sample", {})

    genuines_by_user: dict[str, list[float]] = {}
    impostors_by_user: dict[str, list[float]] = {}
    for _, rec in per_sample.items():
        uid = rec.get("user_id")
        label = rec.get("label")
        dist = rec.get("dist_true")
        if dist is None:
            continue
        if label == "genuine":
            genuines_by_user.setdefault(uid, []).append(float(dist))
        else:
            impostors_by_user.setdefault(uid, []).append(float(dist))

    return genuines_by_user, impostors_by_user


def plot_user(user: str, sizes: list[int], stats: dict[int, dict], out_dir: Path):
    if plt is None:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    means = [stats[s]["far_mean"] for s in sizes]
    stds = [stats[s]["far_std"] for s in sizes]

    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.errorbar(sizes, means, yerr=stds, fmt="-o", capsize=4)
    ax.set_title(f"Bootstrap FAR sensitivity - {user}")
    ax.set_xlabel("Impostor sample size")
    ax.set_ylabel("FAR")
    ax.set_xticks(sizes)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(out_dir / f"{user}_far_sensitivity.png", dpi=160)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Bootstrap FAR sensitivity vs impostor sample size")
    parser.add_argument("--model-root", required=True)
    parser.add_argument("--users", default=",".join(CRITICAL_USERS))
    parser.add_argument("--pct", type=float, default=95.0)
    parser.add_argument("--sample-sizes", default="5,10,15,20")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--out-dir", default="cloud_service/private/Task2_Reports/feature_validation/bootstrap_sensitivity")
    args = parser.parse_args()

    model_root = Path(args.model_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    users = [u.strip() for u in args.users.split(",") if u.strip()]
    sizes = [int(x.strip()) for x in args.sample_sizes.split(",") if x.strip()]
    genuines_by_user, impostors_by_user = load_user_distance_sets(model_root)

    report = {}
    rows = []
    for user in users:
        genuines = np.array(genuines_by_user.get(user, []), dtype=np.float32)
        impostor_pool = np.array([d for u, vals in genuines_by_user.items() if u != user for d in vals], dtype=np.float32)
        if len(genuines) == 0 or len(impostor_pool) == 0:
            continue

        user_stats: dict[int, dict] = {}
        for s in sizes:
            fars = bootstrap_far(genuines, impostor_pool, pct_thr=args.pct, n_boot=args.n_boot, sample_size=s)
            if len(fars) == 0:
                continue
            user_stats[s] = {
                "n_genuine": int(len(genuines)),
                "impostor_pool": int(len(impostor_pool)),
                "pct": args.pct,
                "sample_size": s,
                "far_mean": float(np.mean(fars)),
                "far_std": float(np.std(fars)),
                "far_median": float(np.median(fars)),
                "far_p10": float(np.percentile(fars, 10)),
                "far_p90": float(np.percentile(fars, 90)),
            }
            rows.append({"user_id": user, **user_stats[s]})
        report[user] = user_stats
        plot_user(user, sizes, user_stats, out_dir)

    json_path = out_dir / "bootstrap_sensitivity_report.json"
    csv_path = out_dir / "bootstrap_sensitivity_summary.csv"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    fieldnames = ["user_id", "sample_size", "pct", "n_genuine", "impostor_pool", "far_mean", "far_std", "far_median", "far_p10", "far_p90"]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in fieldnames})

    print(json.dumps({"json": str(json_path), "csv": str(csv_path), "users": users, "sizes": sizes}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
