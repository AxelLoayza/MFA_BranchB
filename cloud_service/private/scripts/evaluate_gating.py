from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from compare_holdout_baseline_vs_pilot import evaluate_model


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


def train_logistic(x: np.ndarray, y: np.ndarray, lr: float = 0.05, epochs: int = 2000, l2: float = 1e-3):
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


def predict_proba(x: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    logits = x @ w + b
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -25, 25)))


def metrics_from_preds(y_true: np.ndarray, y_pred_probs: np.ndarray) -> dict:
    pred = (y_pred_probs >= 0.5).astype(int)
    tp = int(np.logical_and(pred == 1, y_true == 1).sum())
    tn = int(np.logical_and(pred == 0, y_true == 0).sum())
    fp = int(np.logical_and(pred == 1, y_true == 0).sum())
    fn = int(np.logical_and(pred == 0, y_true == 1).sum())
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


def leave_one_user_out_gating(eval_res: dict, duration_map: dict, users: set[str], pct_thr: float = 95.0) -> dict:
    per_sample = eval_res.get("per_sample", {})
    # Build arrays
    samples = []
    for sid, rec in per_sample.items():
        uid = rec.get("user_id")
        if uid not in users:
            continue
        label = 1 if rec.get("label") == "genuine" else 0
        dist = float(rec.get("dist_true"))
        dur = float(duration_map.get(sid, 0.0))
        samples.append({"sid": sid, "user": uid, "label": label, "dist": dist, "dur": dur})

    users_list = sorted({s["user"] for s in samples})
    per_user_rows = []
    all_true = []
    all_preds = []

    for held in users_list:
        train = [s for s in samples if s["user"] != held]
        test = [s for s in samples if s["user"] == held]
        if not train or not test:
            continue
        # compute per-user thresholds from training genuines
        genuines_by_user = {}
        for s in train:
            if s["label"] == 1:
                genuines_by_user.setdefault(s["user"], []).append(s["dist"])
        thresholds = {}
        for u, dists in genuines_by_user.items():
            thresholds[u] = float(np.percentile(dists, pct_thr)) if len(dists) else None
        # compute impostor pool (genuines from other users)
        impostor_pool_by_user = {}
        for u in genuines_by_user:
            pool = []
            for k, v in genuines_by_user.items():
                if k == u:
                    continue
                pool.extend(v)
            impostor_pool_by_user[u] = np.array(pool, dtype=np.float32)
        # compute bands per user
        bands = {}
        for u in thresholds:
            g = np.array(genuines_by_user.get(u, []), dtype=np.float32)
            imp = impostor_pool_by_user.get(u, np.array([], dtype=np.float32))
            if len(g) == 0:
                bands[u] = (None, None)
                continue
            genuino_p95 = float(np.percentile(g, 95)) if len(g) >= 1 else thresholds[u]
            impostor_p5 = float(np.percentile(imp, 5)) if len(imp) >= 1 else thresholds[u] * 0.9
            low = min(impostor_p5, thresholds[u] * 0.9)
            high = max(genuino_p95, thresholds[u] * 1.1)
            bands[u] = (low, high)
        # train classifier on training samples (dist+dur)
        x_train = np.array([[s["dist"], s["dur"]] for s in train], dtype=np.float32)
        y_train = np.array([s["label"] for s in train], dtype=np.float32)
        # standardize
        mean = x_train.mean(axis=0)
        std = x_train.std(axis=0)
        std[std < 1e-8] = 1.0
        xtr = (x_train - mean) / std
        w, b = train_logistic(xtr, y_train)
        # predict for test samples using gating
        y_true = np.array([s["label"] for s in test], dtype=int)
        probs = []
        for s in test:
            u = s["user"]
            dist = s["dist"]
            dur = s["dur"]
            thr = thresholds.get(u)
            band = bands.get(u, (None, None))
            accept = False
            if thr is not None and dist <= thr:
                accept = True
            else:
                low, high = band
                if low is not None and high is not None and low <= dist <= high:
                    # use classifier
                    x = np.array([(dist - mean[0]) / std[0], (dur - mean[1]) / std[1]], dtype=np.float32)
                    prob = float(predict_proba(x.reshape(1, -1), w, b)[0])
                    accept = bool(prob >= 0.5)
                else:
                    accept = False
            probs.append(1.0 if accept else 0.0)
        probs_arr = np.array(probs, dtype=float)
        m = metrics_from_preds(y_true, probs_arr)
        m.update({"user_id": held, "group": "critical" if held in users else "control"})
        per_user_rows.append(m)
        all_true.extend(y_true.tolist())
        all_preds.extend(probs_arr.tolist())

    global_m = metrics_from_preds(np.array(all_true, dtype=int), np.array(all_preds, dtype=float))
    critical_rows = [r for r in per_user_rows if r["group"] == "critical"]
    control_rows = [r for r in per_user_rows if r["group"] == "control"]

    def avg(rows, key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return float(np.mean(vals)) if vals else None

    return {
        "global": global_m,
        "critical": {"users": len(critical_rows), "accuracy": avg(critical_rows, "accuracy"), "far": avg(critical_rows, "far"), "frr": avg(critical_rows, "frr")},
        "control": {"users": len(control_rows), "accuracy": avg(control_rows, "accuracy"), "far": avg(control_rows, "far"), "frr": avg(control_rows, "frr")},
        "per_user": per_user_rows,
    }


def write_csv(path: Path, rows: list):
    if not rows:
        return
    fields = ["user_id", "group", "n", "accuracy", "far", "frr", "tp", "tn", "fp", "fn"]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k) for k in fields})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-root", required=True)
    parser.add_argument("--core-fields-root", default="cloud_service/private/Task2_CoreFields")
    parser.add_argument("--users", default="U23,U33,U34,U24,U40,U39,U32,U7,U9,U14")
    parser.add_argument("--out-dir", default="cloud_service/private/Task2_Reports/gating")
    parser.add_argument("--pct", type=float, default=95.0)
    args = parser.parse_args()

    model_root = Path(args.model_root)
    core_fields_root = Path(args.core_fields_root)
    users = {u.strip() for u in args.users.split(",") if u.strip()}
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    eval_res = evaluate_model(model_root)
    duration_map = load_core_duration_map(Path(core_fields_root))

    report = leave_one_user_out_gating(eval_res, duration_map, users, pct_thr=args.pct)

    json_path = out_dir / "gating_report.json"
    csv_path = out_dir / "gating_per_user.csv"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(csv_path, report.get("per_user", []))

    print(json.dumps({"json": str(json_path), "csv": str(csv_path), "global": report["global"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
