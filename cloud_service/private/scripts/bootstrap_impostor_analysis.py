from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from compare_holdout_baseline_vs_pilot import evaluate_model


def bootstrap_far(genuines: np.ndarray, impostors: np.ndarray, pct_thr: float = 95.0, n_boot: int = 1000, impostor_sample_size: int = None):
    # threshold defined from genuine percentiles
    thr = np.percentile(genuines, pct_thr)
    if impostor_sample_size is None:
        impostor_sample_size = len(impostors)
    far_samples = []
    for _ in range(n_boot):
        sample_imp = np.random.choice(impostors, size=impostor_sample_size, replace=True)
        far = float((sample_imp <= thr).sum()) / len(sample_imp) if len(sample_imp) else 0.0
        far_samples.append(far)
    return thr, np.array(far_samples)


def plot_distribution(user: str, genuines: np.ndarray, impostors: np.ndarray, thr: float, far_samples: np.ndarray, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 4))
    plt.hist(genuines, bins=20, alpha=0.6, label='genuines')
    plt.hist(impostors, bins=20, alpha=0.4, label='impostors')
    plt.axvline(thr, color='k', linestyle='--', label=f'thr ({thr:.3f})')
    plt.legend()
    plt.title(f'Distances for {user}')
    plt.xlabel('dist_true')
    plt.ylabel('count')
    plt.tight_layout()
    plt.savefig(out_dir / f'{user}_dist_hist.png')
    plt.close()

    # FAR bootstrap histogram
    plt.figure(figsize=(6, 3))
    plt.hist(far_samples, bins=20)
    plt.title(f'Bootstrap FAR ({user}) mean={far_samples.mean():.3f} std={far_samples.std():.3f}')
    plt.xlabel('FAR')
    plt.ylabel('count')
    plt.tight_layout()
    plt.savefig(out_dir / f'{user}_far_bootstrap.png')
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-root', required=True)
    parser.add_argument('--users', default='U23,U33,U34,U24,U40,U39')
    parser.add_argument('--out-dir', default='cloud_service/private/Task2_Reports/feature_validation/bootstrap')
    parser.add_argument('--pct', type=float, default=95.0)
    parser.add_argument('--n-boot', type=int, default=1000)
    parser.add_argument('--imp-sz', type=int, default=None)
    args = parser.parse_args()

    model_root = Path(args.model_root)
    users = [u.strip() for u in args.users.split(',') if u.strip()]
    out_dir = Path(args.out_dir)

    eval_res = evaluate_model(model_root)
    per_sample = eval_res.get('per_sample', {})

    # construct arrays per user
    all_genuines = {}
    all_impostors = {}
    for sid, rec in per_sample.items():
        uid = rec.get('user_id')
        label = rec.get('label')
        dist = rec.get('dist_true')
        if dist is None:
            continue
        if label == 'genuine':
            all_genuines.setdefault(uid, []).append(dist)
        else:
            all_impostors.setdefault(uid, []).append(dist)

    summary = {}
    for u in users:
        genuines = np.array(all_genuines.get(u, []), dtype=np.float32)
        # impostors: take genuine distances from other users as impostor pool
        impostor_pool = np.concatenate([v for k, v in all_genuines.items() if k != u]) if any(k != u for k in all_genuines) else np.array([])
        impostor_pool = np.array(impostor_pool, dtype=np.float32)

        if len(genuines) == 0 or len(impostor_pool) == 0:
            print(f'Skipping {u}: insufficient data (genuines={len(genuines)}, impostor_pool={len(impostor_pool)})')
            continue

        thr, far_samples = bootstrap_far(genuines, impostor_pool, pct_thr=args.pct, n_boot=args.n_boot, impostor_sample_size=args.imp_sz)
        summary[u] = {
            'n_genuine': int(len(genuines)),
            'n_impostor_pool': int(len(impostor_pool)),
            'thr_pct': args.pct,
            'thr': float(thr),
            'far_boot_mean': float(far_samples.mean()),
            'far_boot_std': float(far_samples.std()),
            'far_boot_median': float(np.median(far_samples)),
        }
        plot_distribution(u, genuines, impostor_pool, thr, far_samples, out_dir)

    out_path = out_dir / 'bootstrap_summary.json'
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Wrote:', out_path)
    print(json.dumps(summary, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
