from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from compare_holdout_baseline_vs_pilot import evaluate_model


@dataclass(frozen=True)
class Sample:
    user_id: str
    sample_id: str
    label: int  # 1 genuine, 0 forgery
    dist_true: float
    duration_ms: float


def load_core_duration_map(core_fields_root: Path) -> dict[str, float]:
    durations: dict[str, float] = {}
    for user_dir in core_fields_root.iterdir():
        if not user_dir.is_dir():
            continue
        for npy in user_dir.glob("*.npy"):
            arr = np.load(npy, allow_pickle=False)
            if arr.ndim != 2 or arr.shape[1] < 4:
                continue
            if arr.shape[0] < 2:
                duration = 0.0
            else:
                t = arr[:, 2].astype(np.float32)
                duration = float(t[-1] - t[0])
            durations[npy.stem] = duration
    return durations


def build_samples(model_root: Path, core_fields_root: Path, users: set[str]) -> list[Sample]:
    eval_result = evaluate_model(model_root)
    per_sample = eval_result.get("per_sample", {})
    duration_map = load_core_duration_map(core_fields_root)
    samples: list[Sample] = []

    for sample_id, rec in per_sample.items():
        user_id = rec.get("user_id")
        if user_id not in users:
            continue
        duration = duration_map.get(sample_id)
        if duration is None:
            continue
        label = 1 if rec.get("label") == "genuine" else 0
        samples.append(
            Sample(
                user_id=user_id,
                sample_id=sample_id,
                label=label,
                dist_true=float(rec["dist_true"]),
                duration_ms=float(duration),
            )
        )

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
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -25, 25)))


def metrics_from_probs(y_true: np.ndarray, probs: np.ndarray) -> dict:
    pred_label = (probs >= 0.5).astype(int)
    tp = int(np.logical_and(pred_label == 1, y_true == 1).sum())
    tn = int(np.logical_and(pred_label == 0, y_true == 0).sum())
    fp = int(np.logical_and(pred_label == 1, y_true == 0).sum())
    fn = int(np.logical_and(pred_label == 0, y_true == 1).sum())
    total = len(y_true)
    g_total = int((y_true == 1).sum())
    f_total = int((y_true == 0).sum())
    return {
        "n": total,
        "accuracy": (tp + tn) / total if total else 0.0,
        "far": fp / f_total if f_total else 0.0,
        "frr": fn / g_total if g_total else 0.0,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def leave_one_user_out(samples: list[Sample], feature_kind: str, critical_users: set[str]) -> dict:
    users = sorted({s.user_id for s in samples})
    per_user_rows = []
    all_true = []
    all_probs = []

    for held_out_user in users:
        train_samples = [s for s in samples if s.user_id != held_out_user]
        test_samples = [s for s in samples if s.user_id == held_out_user]
        if not train_samples or not test_samples:
            continue

        if feature_kind == "score":
            x_train = np.array([[s.dist_true] for s in train_samples], dtype=np.float32)
            x_test = np.array([[s.dist_true] for s in test_samples], dtype=np.float32)
        elif feature_kind == "score_duration":
            x_train = np.array([[s.dist_true, s.duration_ms] for s in train_samples], dtype=np.float32)
            x_test = np.array([[s.dist_true, s.duration_ms] for s in test_samples], dtype=np.float32)
        else:
            raise ValueError(f"Unsupported feature kind: {feature_kind}")

        y_train = np.array([s.label for s in train_samples], dtype=np.float32)
        y_test = np.array([s.label for s in test_samples], dtype=np.float32)

        x_train, x_test = standardize(x_train, x_test)
        w, b = train_logistic_regression(x_train, y_train)
        probs = predict(x_test, w, b)

        metrics = metrics_from_probs(y_test.astype(int), probs)
        metrics.update({
            "user_id": held_out_user,
            "group": "critical" if held_out_user in critical_users else "control",
        })
        per_user_rows.append(metrics)
        all_true.extend(y_test.tolist())
        all_probs.extend(probs.tolist())

    all_true_arr = np.array(all_true, dtype=int)
    all_probs_arr = np.array(all_probs, dtype=float)
    global_metrics = metrics_from_probs(all_true_arr, all_probs_arr)

    critical_rows = [r for r in per_user_rows if r["group"] == "critical"]
    control_rows = [r for r in per_user_rows if r["group"] == "control"]

    def avg(rows, key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return float(np.mean(vals)) if vals else None

    return {
        "feature_kind": feature_kind,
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


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fieldnames = ["user_id", "group", "n", "accuracy", "far", "frr", "tp", "tn", "fp", "fn"]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in fieldnames})


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate score-only vs score+duration logistic classifiers")
    parser.add_argument("--model-root", required=True)
    parser.add_argument("--core-fields-root", default="cloud_service/private/Task2_CoreFields")
    parser.add_argument("--users", default="U23,U33,U34,U24,U40,U39,U32,U7,U9,U14")
    parser.add_argument("--out-dir", default="cloud_service/private/Task2_Reports/lstm_duration_validation")
    args = parser.parse_args()

    model_root = Path(args.model_root)
    core_fields_root = Path(args.core_fields_root)
    users = {u.strip() for u in args.users.split(",") if u.strip()}
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    samples = build_samples(model_root, core_fields_root, users)
    if not samples:
        raise SystemExit("No matched samples found for the requested cohort")

    critical_users = {"U23", "U33", "U34", "U24", "U40", "U39"}
    report = {
        "score_only": leave_one_user_out(samples, "score", critical_users),
        "score_duration": leave_one_user_out(samples, "score_duration", critical_users),
    }

    json_path = out_dir / "lstm_duration_validation_report.json"
    csv_score = out_dir / "lstm_score_only_per_user.csv"
    csv_score_duration = out_dir / "lstm_score_duration_per_user.csv"

    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(csv_score, report["score_only"]["per_user"])
    write_csv(csv_score_duration, report["score_duration"]["per_user"])

    print(json.dumps({
        "json": str(json_path),
        "csv_score_only": str(csv_score),
        "csv_score_duration": str(csv_score_duration),
        "n_samples": len(samples),
        "score_only_global": report["score_only"]["global"],
        "score_duration_global": report["score_duration"]["global"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
