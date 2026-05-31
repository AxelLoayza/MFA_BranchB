"""
Overlay curvature traces for U29 holdout samples.

This script draws the selected U29 samples used in the reports:
- genuine samples
- skilled forgery samples

It produces:
1) a raw overlay plot of all curvature traces
2) a grouped overlay plot with genuine vs forgery styling
"""
from __future__ import annotations

from pathlib import Path
import argparse
import json
import numpy as np
import matplotlib.pyplot as plt

def load_holdout_summary(model_root: Path) -> dict:
    path = model_root / 'holdout' / 'holdout_summary.json'
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding='utf-8'))


def find_user_samples(model_root: Path, user_id: str):
    holdout_dir = model_root / 'holdout'
    summary = load_holdout_summary(model_root)
    rows = []
    for file_path in sorted(holdout_dir.glob('*.npy')):
        sample_id = file_path.stem
        meta = summary.get(sample_id, {})
        if meta.get('user_id') != user_id:
            continue
        rows.append((sample_id, file_path, meta.get('sample_label', 'genuine')))
    return rows


def plot_overlay(sample_rows, out_path: Path, title: str, grouped: bool = False):
    plt.figure(figsize=(12, 5))

    styles = {
        'genuine': dict(color='C0', alpha=0.9, linewidth=1.8, linestyle='-'),
        'skilled_forgery': dict(color='C3', alpha=0.75, linewidth=1.4, linestyle='--'),
    }

    all_series = []
    for sample_id, file_path, label in sample_rows:
        arr = np.load(file_path)
        if arr.ndim == 3:
            arr = arr[0]
        if arr.ndim != 2 or arr.shape[1] < 7:
            continue
        curvature = arr[:, 6].astype(np.float32)
        all_series.append((sample_id, label, curvature))
        style = styles.get(label, dict(alpha=0.8, linewidth=1.4))
        plt.plot(np.arange(len(curvature)), curvature, label=f'{sample_id} {label}', **style)

    if grouped and all_series:
        groups = {'genuine': [], 'skilled_forgery': []}
        for _, label, curvature in all_series:
            groups.setdefault(label, []).append(curvature)

        for label, series_list in groups.items():
            if len(series_list) < 2:
                continue
            min_len = min(len(series) for series in series_list)
            stacked = np.stack([series[:min_len] for series in series_list], axis=0)
            mean_curve = stacked.mean(axis=0)
            std_curve = stacked.std(axis=0)
            x = np.arange(min_len)
            color = styles.get(label, {}).get('color', 'C0')
            plt.plot(x, mean_curve, color=color, linewidth=3.0, label=f'{label} mean')
            plt.fill_between(x, mean_curve - std_curve, mean_curve + std_curve, color=color, alpha=0.15)

    plt.title(title)
    plt.xlabel('time index')
    plt.ylabel('curvature')
    plt.legend(fontsize='small', ncol=2)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-root', required=True)
    parser.add_argument('--user-id', default='U29')
    parser.add_argument('--out-dir', default='cloud_service/private/Task2_Reports/curvature_variation')
    args = parser.parse_args()

    model_root = Path(args.model_root)
    out_dir = Path(args.out_dir)
    user_id = args.user_id
    sample_rows = find_user_samples(model_root, user_id)

    if not sample_rows:
        raise SystemExit(f'No {user_id} samples found in {model_root}')

    sample_ids = [sample_id for sample_id, _, _ in sample_rows]
    print(json.dumps({'user_id': user_id, 'sample_ids': sample_ids}, ensure_ascii=False, indent=2))

    plot_overlay(
        sample_rows,
        out_dir / f'{user_id}_curvature_overlay_raw.png',
        title=f'{user_id} curvature overlay (all selected holdout samples)',
        grouped=False,
    )
    plot_overlay(
        sample_rows,
        out_dir / f'{user_id}_curvature_overlay_grouped.png',
        title=f'{user_id} curvature overlay grouped by class',
        grouped=True,
    )
    print('Wrote:', out_dir / f'{user_id}_curvature_overlay_raw.png')
    print('Wrote:', out_dir / f'{user_id}_curvature_overlay_grouped.png')


if __name__ == '__main__':
    main()
