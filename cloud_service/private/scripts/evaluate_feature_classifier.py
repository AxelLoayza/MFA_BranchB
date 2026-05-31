from __future__ import annotations

from pathlib import Path
import argparse
import csv
import json
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Sample:
    user_id: str
    sample_id: str
    label: int  # 1 genuine, 0 forgery
    features: np.ndarray


FEATURE_NAMES = [
    "duration_ms",
    "active_len",
    "curvature_abs_mean",
    "theta_abs_mean",
    "v_mag_mean",
    "pressure_mean",
]


def load_holdout_summary(model_root: Path) -> dict:
    path = model_root / "holdout" / "holdout_summary.json"
    return json.loads(path.read_text(encoding="utf-8"))


def load_duration_summary(report_root: Path) -> dict:
    path = report_root / "duration_asymmetry" / "duration_asymmetry_by_user.csv"
    if not path.exists():
        return {}
    rows = csv.DictReader(path.open(encoding="utf-8"))
    return {row["user_id"]: row for row in rows}


def parse_core_fields_npy(path: Path) -> tuple[int, float]:
    arr = np.load(path, allow_pickle=False)
    if arr.ndim != 2 or arr.shape[1] < 4:
        raise ValueError(f"Expected (n,4) core-fields matrix, got {arr.shape} at {path}")
    raw_points = int(arr.shape[0])
    t = arr[:, 2].astype(np.float32)
    duration_ms = float(t[-1] - t[0]) if len(t) >= 2 else 0.0
    return raw_points, duration_ms


def processed_active_len(npy_path: Path, eps: float = 1e-8) -> int:
    arr = np.load(npy_path, allow_pickle=False)
    if arr.ndim == 3:
        arr = arr[0]
    row_active = np.any(np.abs(arr) > eps, axis=1)
    return int(row_active.sum())


def processed_feature_profile(npy_path: Path, active_len: int) -> dict[str, float]:
    arr = np.load(npy_path, allow_pickle=False)
    if arr.ndim == 3:
        arr = arr[0]
    end = max(1, min(active_len, arr.shape[0]))
    active = arr[:end, :]
    return {
        "curvature_abs_mean": float(np.mean(np.abs(active[:, 6]))),
        "theta_abs_mean": float(np.mean(np.abs(active[:, 5]))),
        "v_mag_mean": float(np.mean(active[:, 4])),
        "pressure_mean": float(np.mean(active[:, 7])),
    }


def build_samples(model_root: Path, core_fields_root: Path, users: set[str]) -> list[Sample]:
    summary = load_holdout_summary(model_root)
    samples: list[Sample] = []

    for sample_id, meta in summary.items():
        user_id = meta.get("user_id")
        if user_id not in users:
            continue
        label_name = meta.get("sample_label", "skilled_forgery")
        label = 1 if label_name == "genuine" else 0
        holdout_path = model_root / "holdout" / f"{sample_id}.npy"
        core_path = core_fields_root / user_id / f"{sample_id}.npy"
        if not holdout_path.exists() or not core_path.exists():
            continue

        _, duration_ms = parse_core_fields_npy(core_path)
        active_len = processed_active_len(holdout_path)
        profile = processed_feature_profile(holdout_path, active_len)

        features = np.array(
            [
                duration_ms,
                float(active_len),
                profile["curvature_abs_mean"],
                profile["theta_abs_mean"],
                profile["v_mag_mean"],
                profile["pressure_mean"],
            ],
            dtype=np.float32,
        )
        samples.append(Sample(user_id=user_id, sample_id=sample_id, label=label, features=features))

    return samples


def standardize(train_x: np.ndarray, test_x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = train_x.mean(axis=0)
    std = train_x.std(axis=0)
    std[std < 1e-8] = 1.0
    return (train_x - mean) / std, (test_x - mean) / std


def train_logistic_regression(x: np.ndarray, y: np.ndarray, lr: float = 0.05, epochs: int = 2000, l2: float = 1e-3) -> tuple[np.ndarray, float]:
    n, d = x.shape
    w = np.zeros(d, dtype=np.float32)
    b = 0.0

    for _ in range(epochs):
        logits = x @ w + b
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -25, 25)))
        error = probs - y
        grad_w = (x.T @ error) / n + l2 * w
        grad_b = float(error.mean())
        w -= lr * grad_w
        b -= lr * grad_b

    return w, b


def predict(x: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    logits = x @ w + b
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -25, 25)))
    return probs


def metrics_from_preds(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    pred_label = (y_pred >= 0.5).astype(int)
    tp = int(np.logical_and(pred_label == 1, y_true == 1).sum())
    tn = int(np.logical_and(pred_label == 0, y_true == 0).sum())
    fp = int(np.logical_and(pred_label == 1, y_true == 0).sum())
    fn = int(np.logical_and(pred_label == 0, y_true == 1).sum())
    total = len(y_true)
    acc = (tp + tn) / total if total else 0.0
    far = fp / int((y_true == 0).sum()) if int((y_true == 0).sum()) else 0.0
    frr = fn / int((y_true == 1).sum()) if int((y_true == 1).sum()) else 0.0
    return {
        "n": total,
        "accuracy": acc,
        "far": far,
        "frr": frr,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def leave_one_user_out(samples: list[Sample], critical_users: set[str]) -> dict:
    users = sorted({s.user_id for s in samples})
    per_user_rows = []

    all_true = []
    all_pred = []
    all_user = []

    for held_out_user in users:
        train_samples = [s for s in samples if s.user_id != held_out_user]
        test_samples = [s for s in samples if s.user_id == held_out_user]
        if not train_samples or not test_samples:
            continue

        x_train = np.stack([s.features for s in train_samples], axis=0)
        y_train = np.array([s.label for s in train_samples], dtype=np.float32)
        x_test = np.stack([s.features for s in test_samples], axis=0)
        y_test = np.array([s.label for s in test_samples], dtype=np.float32)

        x_train, x_test = standardize(x_train, x_test)
        w, b = train_logistic_regression(x_train, y_train)
        probs = predict(x_test, w, b)
        preds = (probs >= 0.5).astype(int)

        metrics = metrics_from_preds(y_test.astype(int), probs)
        metrics.update({
            "user_id": held_out_user,
            "group": "critical" if held_out_user in critical_users else "control",
        })
        per_user_rows.append(metrics)

        all_true.extend(y_test.tolist())
        all_pred.extend(probs.tolist())
        all_user.extend([held_out_user] * len(y_test))

    global_metrics = metrics_from_preds(np.array(all_true, dtype=int), np.array(all_pred, dtype=float))
    critical_rows = [r for r in per_user_rows if r["group"] == "critical"]
    control_rows = [r for r in per_user_rows if r["group"] == "control"]

    def avg(rows, key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return float(np.mean(vals)) if vals else None

    return {
        "global": global_metrics,
        "critical": {
            "users": len(critical_rows),
            "accuracy": avg(critical_rows, "accuracy"),
            "far": avg(critical_rows, "far"),
            "frr": avg(critical_rows, "frr"),
        },
        "control": {
            "users": len(control_rows),
            "accuracy": avg(control_rows, "accuracy"),
            "far": avg(control_rows, "far"),
            "frr": avg(control_rows, "frr"),
        },
        "per_user": per_user_rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-root", required=True)
    parser.add_argument("--core-fields-root", default="cloud_service/private/Task2_CoreFields")
    parser.add_argument("--report-root", default="cloud_service/private/Task2_Reports")
    parser.add_argument("--users", default="U23,U33,U34,U24,U40,U39,U32,U7,U9,U14")
    parser.add_argument("--out-dir", default="cloud_service/private/Task2_Reports/feature_validation")
    args = parser.parse_args()

    model_root = Path(args.model_root)
    core_fields_root = Path(args.core_fields_root)
    report_root = Path(args.report_root)
    users = {u.strip() for u in args.users.split(",") if u.strip()}

    samples = build_samples(model_root, core_fields_root, users)
    if not samples:
        raise SystemExit("No samples found for the requested cohort")

    result = leave_one_user_out(samples, critical_users={"U23", "U33", "U34", "U24", "U40", "U39"})

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "feature_validation_report.json"
    csv_path = out_dir / "feature_validation_per_user.csv"

    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    fields = ["user_id", "group", "n", "accuracy", "far", "frr", "tp", "tn", "fp", "fn"]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in result["per_user"]:
            writer.writerow({k: row.get(k) for k in fields})

    print(json.dumps({
        "json": str(json_path),
        "csv": str(csv_path),
        "n_samples": len(samples),
        "global": result["global"],
        "critical": result["critical"],
        "control": result["control"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
