"""
Plot curvature (feature index 6) across enrollment (mean±std) and holdout samples
Usage:
  python plot_user_curvature_variation.py --model-root <model_root> --users U29,U33,U35 --out-dir <out>
"""
from pathlib import Path
import argparse
import json
import numpy as np
import matplotlib.pyplot as plt


def load_prototype(model_root: Path, user_id: str):
    proto_path = Path(model_root) / 'prototype_summary.json'
    if not proto_path.exists():
        return None
    data = json.loads(proto_path.read_text(encoding='utf-8'))
    u = data.get(user_id)
    if not u:
        return None
    mean = np.array(u.get('mean', []))
    std = np.array(u.get('std', []))
    return mean, std


def load_holdout_summary(model_root: Path):
    path = Path(model_root) / 'holdout' / 'holdout_summary.json'
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding='utf-8'))


def find_holdout_samples_for_user(model_root: Path, user_id: str):
    holdout_dir = Path(model_root) / 'holdout'
    hs = load_holdout_summary(model_root)
    samples = []
    for f in sorted(holdout_dir.glob('*.npy')):
        sid = f.stem
        meta = hs.get(sid, {})
        if meta.get('user_id') == user_id:
            samples.append((sid, str(f), meta.get('sample_label','genuine')))
    return samples


def plot_user(user_id, model_root, out_dir):
    model_root = Path(model_root)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    proto = load_prototype(model_root, user_id)
    samples = find_holdout_samples_for_user(model_root, user_id)
    if proto is None and not samples:
        print('No data for', user_id)
        return

    plt.figure(figsize=(10,4))

    # plot prototype mean +/- std for curvature (index 6)
    if proto is not None:
        mean, std = proto
        if mean.size >= 7:
            curv_mean = np.array(mean)[:,6] if mean.ndim==2 else mean[6]
            curv_std = np.array(std)[:,6] if std.ndim==2 else std[6]
            # if mean is 2D (time axis), else maybe it's per-feature scalars
            if curv_mean.ndim==1 and curv_mean.size>1:
                x = np.arange(curv_mean.size)
                plt.plot(x, curv_mean, label='enroll mean (curvature)', color='C0')
                plt.fill_between(x, curv_mean - curv_std, curv_mean + curv_std, color='C0', alpha=0.2)
            else:
                # scalar mean -> horizontal line
                plt.axhline(curv_mean, label='enroll mean (curvature)', color='C0')

    # plot each holdout sample curvature trace
    for sid, path, label in samples:
        try:
            arr = np.load(path)
            # arr expected shape (T,8)
            if arr.ndim==3:
                arr = arr[0]
            if arr.shape[1] >=7:
                curv = arr[:,6]
                x = np.arange(curv.size)
                if label=='genuine':
                    plt.plot(x, curv, label=f'{sid} genuine', alpha=0.8)
                else:
                    plt.plot(x, curv, label=f'{sid} {label}', alpha=0.6, linestyle='--')
        except Exception as e:
            print('Failed to load', path, e)

    plt.title(f'Curvature traces for {user_id}')
    plt.xlabel('time index')
    plt.ylabel('curvature')
    plt.legend(fontsize='small', ncol=2)
    out_png = out_dir / f'{user_id}_curvature_variation.png'
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()
    print('Wrote', out_png)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model-root', required=True)
    p.add_argument('--users', required=True)
    p.add_argument('--out-dir', default='cloud_service/private/Task2_Reports/curvature_variation')
    args = p.parse_args()

    users = [u.strip() for u in args.users.split(',') if u.strip()]
    for u in users:
        plot_user(u, args.model_root, args.out_dir)

if __name__ == '__main__':
    main()
