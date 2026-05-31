from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None

from compare_holdout_baseline_vs_pilot import evaluate_model


@dataclass(frozen=True)
class Sample:
    user_id: str
    label: int  # 1 genuine, 0 forgery
    dist_true: float
    duration_ms: float


CRITICAL_USERS = {"U23", "U33", "U34", "U24", "U40", "U39"}
CONTROL_USERS = {"U32", "U7", "U9", "U14"}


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


def train_logistic(x: np.ndarray, y: np.ndarray, lr: float = 0.08, epochs: int = 400, l2: float = 1e-3):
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


def metrics_from_probs(y_true: np.ndarray, probs: np.ndarray) -> dict:
    pred = (probs >= 0.5).astype(int)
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


def build_samples(model_root: Path, core_fields_root: Path) -> list[Sample]:
    eval_res = evaluate_model(model_root)
    duration_map = load_core_duration_map(core_fields_root)
    per_sample = eval_res.get("per_sample", {})
    samples: list[Sample] = []
    for sid, rec in per_sample.items():
        uid = rec.get("user_id")
        label = 1 if rec.get("label") == "genuine" else 0
        dist_true = float(rec.get("dist_true"))
        dur = float(duration_map.get(sid, 0.0))
        samples.append(Sample(user_id=uid, label=label, dist_true=dist_true, duration_ms=dur))
    return samples


def evaluate_config(samples: list[Sample], pct: float, band_rel: float) -> dict:
    users = sorted({s.user_id for s in samples})
    per_user_rows = []
    all_true = []
    all_probs = []

    for held_out in users:
        train = [s for s in samples if s.user_id != held_out]
        test = [s for s in samples if s.user_id == held_out]
        if not train or not test:
            continue

        train_genuine = np.array([s.dist_true for s in train if s.label == 1], dtype=np.float32)
        if len(train_genuine) == 0:
            continue
        thr = float(np.percentile(train_genuine, pct))
        band_low = thr * (1.0 - band_rel)
        band_high = thr * (1.0 + band_rel)

        x_train = np.array([[s.dist_true, s.duration_ms] for s in train], dtype=np.float32)
        y_train = np.array([s.label for s in train], dtype=np.float32)
        mean = x_train.mean(axis=0)
        std = x_train.std(axis=0)
        std[std < 1e-8] = 1.0
        x_train = (x_train - mean) / std
        w, b = train_logistic(x_train, y_train)

        y_true = np.array([s.label for s in test], dtype=int)
        probs = []
        for s in test:
            accept = False
            if s.dist_true <= thr:
                accept = True
            elif band_low <= s.dist_true <= band_high:
                x = np.array([(s.dist_true - mean[0]) / std[0], (s.duration_ms - mean[1]) / std[1]], dtype=np.float32)
                prob = float(predict_proba(x.reshape(1, -1), w, b)[0])
                accept = bool(prob >= 0.5)
            else:
                accept = False
            probs.append(1.0 if accept else 0.0)

        probs_arr = np.array(probs, dtype=float)
        m = metrics_from_probs(y_true, probs_arr)
        m.update({
            "user_id": held_out,
            "group": "critical" if held_out in CRITICAL_USERS else "control",
            "threshold": thr,
            "band_low": band_low,
            "band_high": band_high,
        })
        per_user_rows.append(m)
        all_true.extend(y_true.tolist())
        all_probs.extend(probs_arr.tolist())

    global_m = metrics_from_probs(np.array(all_true, dtype=int), np.array(all_probs, dtype=float))
    crit = [r for r in per_user_rows if r["group"] == "critical"]
    ctrl = [r for r in per_user_rows if r["group"] == "control"]

    def avg(rows, key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return float(np.mean(vals)) if vals else None

    balanced_error = (global_m["far"] + global_m["frr"]) / 2.0
    critical_error = (avg(crit, "far") + avg(crit, "frr")) / 2.0 if crit else None
    control_error = (avg(ctrl, "far") + avg(ctrl, "frr")) / 2.0 if ctrl else None

    return {
        "pct": pct,
        "band_rel": band_rel,
        "global": global_m,
        "critical": {"users": len(crit), "accuracy": avg(crit, "accuracy"), "far": avg(crit, "far"), "frr": avg(crit, "frr"), "balanced_error": critical_error},
        "control": {"users": len(ctrl), "accuracy": avg(ctrl, "accuracy"), "far": avg(ctrl, "far"), "frr": avg(ctrl, "frr"), "balanced_error": control_error},
        "balanced_error": balanced_error,
        "per_user": per_user_rows,
    }


def save_heatmaps(results: list[dict], out_dir: Path, pcts: list[float], bands: list[float]):
    if plt is None:
        return
    # matrices: rows=pcts, cols=bands
    acc = np.zeros((len(pcts), len(bands)), dtype=float)
    far = np.zeros_like(acc)
    frr = np.zeros_like(acc)
    score = np.zeros_like(acc)
    for r in results:
        i = pcts.index(r["pct"])
        j = bands.index(r["band_rel"])
        acc[i, j] = r["global"]["accuracy"]
        far[i, j] = r["global"]["far"]
        frr[i, j] = r["global"]["frr"]
        score[i, j] = r["balanced_error"]

    def heat(mat, title, fname, cmap="viridis"):
        fig, ax = plt.subplots(figsize=(6.5, 4))
        im = ax.imshow(mat, aspect="auto", cmap=cmap)
        ax.set_xticks(range(len(bands)), [str(b) for b in bands])
        ax.set_yticks(range(len(pcts)), [str(p) for p in pcts])
        ax.set_xlabel("band_rel")
        ax.set_ylabel("pct")
        ax.set_title(title)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                ax.text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center", color="white" if mat[i, j] < np.nanmax(mat) * 0.55 else "black")
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(out_dir / fname, dpi=160)
        plt.close(fig)

    heat(acc, "Accuracy heatmap", "grid_accuracy_heatmap.png", cmap="viridis")
    heat(far, "FAR heatmap", "grid_far_heatmap.png", cmap="magma")
    heat(frr, "FRR heatmap", "grid_frr_heatmap.png", cmap="plasma")
    heat(score, "Balanced error heatmap", "grid_balanced_error_heatmap.png", cmap="cividis")


def main() -> int:
    parser = argparse.ArgumentParser(description="Grid search for global threshold + ambiguous band gating")
    parser.add_argument("--model-root", required=True)
    parser.add_argument("--core-fields-root", default="cloud_service/private/Task2_CoreFields")
    parser.add_argument("--out-dir", default="cloud_service/private/Task2_Reports/gating_grid")
    parser.add_argument("--pcts", default="50,75,90,95")
    parser.add_argument("--band-rels", default="0.10,0.20")
    args = parser.parse_args()

    model_root = Path(args.model_root)
    core_fields_root = Path(args.core_fields_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pcts = [float(x.strip()) for x in args.pcts.split(",") if x.strip()]
    band_rels = [float(x.strip()) for x in args.band_rels.split(",") if x.strip()]

    samples = build_samples(model_root, core_fields_root)
    if not samples:
        raise SystemExit("No samples found")

    results = []
    for pct in pcts:
        for band_rel in band_rels:
            results.append(evaluate_config(samples, pct=pct, band_rel=band_rel))

    # rank by balanced error, then by FAR, then by FRR
    ranked = sorted(results, key=lambda r: (r["balanced_error"], r["global"]["far"], r["global"]["frr"]))
    best = ranked[0]

    summary = {
        "best": {
            "pct": best["pct"],
            "band_rel": best["band_rel"],
            "global": best["global"],
            "critical": best["critical"],
            "control": best["control"],
            "balanced_error": best["balanced_error"],
        },
        "results": [
            {
                "pct": r["pct"],
                "band_rel": r["band_rel"],
                "accuracy": r["global"]["accuracy"],
                "far": r["global"]["far"],
                "frr": r["global"]["frr"],
                "balanced_error": r["balanced_error"],
                "critical_accuracy": r["critical"]["accuracy"],
                "critical_far": r["critical"]["far"],
                "critical_frr": r["critical"]["frr"],
                "control_accuracy": r["control"]["accuracy"],
                "control_far": r["control"]["far"],
                "control_frr": r["control"]["frr"],
            }
            for r in ranked
        ],
    }

    json_path = out_dir / "grid_search_report.json"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    csv_path = out_dir / "grid_search_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        fields = [
            "pct", "band_rel", "accuracy", "far", "frr", "balanced_error",
            "critical_accuracy", "critical_far", "critical_frr",
            "control_accuracy", "control_far", "control_frr"
        ]
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in summary["results"]:
            writer.writerow(row)

    save_heatmaps(results, out_dir, pcts, band_rels)

    print(json.dumps({"json": str(json_path), "csv": str(csv_path), "best": summary["best"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
