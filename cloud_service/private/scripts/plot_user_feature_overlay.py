"""
Plot selected feature traces for a given user across holdout samples.

This is useful to compare how curvature, velocity, theta, pressure, and other
channels behave for genuine vs skilled forgery samples.

Usage:
  python plot_user_feature_overlay.py --model-root <model_root> --user-id U33 \
    --features curvature,vx,vy,v_mag,theta,pressure --out-dir <out>
"""
from __future__ import annotations

from pathlib import Path
import argparse
import json
import numpy as np
import matplotlib.pyplot as plt

FEATURE_MAP = {
    "x": 0,
    "y": 1,
    "vx": 2,
    "vy": 3,
    "v_mag": 4,
    "theta": 5,
    "curvature": 6,
    "pressure": 7,
}


def load_holdout_summary(model_root: Path) -> dict:
    path = model_root / "holdout" / "holdout_summary.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def find_user_samples(model_root: Path, user_id: str):
    holdout_dir = model_root / "holdout"
    summary = load_holdout_summary(model_root)
    rows = []
    for file_path in sorted(holdout_dir.glob("*.npy")):
        sample_id = file_path.stem
        meta = summary.get(sample_id, {})
        if meta.get("user_id") != user_id:
            continue
        rows.append((sample_id, file_path, meta.get("sample_label", "genuine")))
    return rows


def class_style(label: str):
    if label == "genuine":
        return dict(color="C0", alpha=0.9, linewidth=1.7, linestyle="-")
    return dict(color="C3", alpha=0.75, linewidth=1.3, linestyle="--")


def plot_feature_panels(sample_rows, user_id: str, features: list[str], out_path: Path):
    n_panels = len(features)
    fig, axes = plt.subplots(n_panels, 1, figsize=(13, 3.2 * n_panels), sharex=False)
    if n_panels == 1:
        axes = [axes]

    grouped = {"genuine": [], "skilled_forgery": []}

    for sample_id, file_path, label in sample_rows:
        arr = np.load(file_path)
        if arr.ndim == 3:
            arr = arr[0]
        if arr.ndim != 2 or arr.shape[1] < 8:
            continue
        grouped.setdefault(label, []).append((sample_id, arr))

    for ax, feature_name in zip(axes, features):
        idx = FEATURE_MAP[feature_name]
        for sample_id, file_path, label in sample_rows:
            arr = np.load(file_path)
            if arr.ndim == 3:
                arr = arr[0]
            if arr.ndim != 2 or arr.shape[1] < 8:
                continue
            series = arr[:, idx].astype(np.float32)
            ax.plot(np.arange(len(series)), series, label=f"{sample_id} {label}", **class_style(label))

        # mean/std band per class if at least 2 traces exist
        for label, items in grouped.items():
            if len(items) < 2:
                continue
            series_list = [arr[:, idx].astype(np.float32) for _, arr in items]
            min_len = min(len(series) for series in series_list)
            stacked = np.stack([series[:min_len] for series in series_list], axis=0)
            mean_curve = stacked.mean(axis=0)
            std_curve = stacked.std(axis=0)
            x = np.arange(min_len)
            color = "C0" if label == "genuine" else "C3"
            ax.plot(x, mean_curve, color=color, linewidth=3.0, label=f"{label} mean")
            ax.fill_between(x, mean_curve - std_curve, mean_curve + std_curve, color=color, alpha=0.15)

        ax.set_title(f"{user_id} - {feature_name}")
        ax.set_ylabel(feature_name)
        ax.grid(alpha=0.15)

    axes[-1].set_xlabel("time index")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", fontsize="small", ncol=2)
    fig.suptitle(f"{user_id} feature overlay across holdout samples", y=0.995)
    fig.tight_layout(rect=[0, 0, 0.98, 0.985])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-root", required=True)
    parser.add_argument("--user-id", default=None)
    parser.add_argument("--user-ids", default=None, help="Comma-separated user ids")
    parser.add_argument(
        "--features",
        default="curvature,vx,vy,v_mag,theta,pressure",
        help="Comma-separated feature names: x,y,vx,vy,v_mag,theta,curvature,pressure",
    )
    parser.add_argument("--out-dir", default="cloud_service/private/Task2_Reports/feature_variation")
    args = parser.parse_args()

    model_root = Path(args.model_root)
    user_ids = []
    if args.user_ids:
        user_ids.extend([u.strip() for u in args.user_ids.split(",") if u.strip()])
    if args.user_id:
        user_ids.append(args.user_id)
    if not user_ids:
        raise SystemExit("Provide --user-id or --user-ids")
    # Keep insertion order while removing duplicates.
    user_ids = list(dict.fromkeys(user_ids))
    out_dir = Path(args.out_dir)
    features = [item.strip() for item in args.features.split(",") if item.strip()]
    unknown = [name for name in features if name not in FEATURE_MAP]
    if unknown:
        raise SystemExit(f"Unknown feature names: {unknown}")

    for user_id in user_ids:
        sample_rows = find_user_samples(model_root, user_id)
        if not sample_rows:
            print(f"Skip {user_id}: no samples found")
            continue

        sample_ids = [sample_id for sample_id, _, _ in sample_rows]
        print(json.dumps({"user_id": user_id, "sample_ids": sample_ids, "features": features}, ensure_ascii=False, indent=2))

        out_path = out_dir / f"{user_id}_feature_overlay.png"
        plot_feature_panels(sample_rows, user_id, features, out_path)
        print("Wrote:", out_path)


if __name__ == "__main__":
    main()
