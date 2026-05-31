from pathlib import Path
import json
import csv
import argparse
import numpy as np

try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None


def load_eval(model_dir: Path) -> dict:
    from compare_holdout_baseline_vs_pilot import evaluate_model

    return evaluate_model(model_dir)


def load_thresholds(th_path: Path) -> dict:
    data = json.loads(th_path.read_text(encoding="utf-8"))
    chosen = data.get("chosen") or (data.get("results") or [None])[0]
    if chosen is None:
        raise SystemExit("No chosen thresholds in " + str(th_path))
    return chosen.get("thresholds", {})


def per_user_metrics(eval_res: dict, thresholds: dict) -> dict:
    per_sample = eval_res.get("per_sample", {})
    users = {}
    for sid, rec in per_sample.items():
        u = rec.get("user_id")
        label = rec.get("label")
        d = rec.get("dist_true")
        thr = thresholds.get(u)
        accept = None if thr is None else (d <= thr)
        entry = users.setdefault(u, {"genuine": [], "forgery": []})
        if label == "genuine":
            entry["genuine"].append(accept)
        else:
            entry["forgery"].append(accept)

    out = {}
    for u, lists in users.items():
        gn = len(lists["genuine"])
        fn = len(lists["forgery"])
        g_rej = sum(1 for a in lists["genuine"] if a is False)
        f_acc = sum(1 for a in lists["forgery"] if a is True)
        frr = (g_rej / gn) if gn else None
        far = (f_acc / fn) if fn else None
        out[u] = {"n_genuine": gn, "n_forgery": fn, "FRR": frr, "FAR": far}
    return out


def write_csv(path: Path, rows: list):
    keys = list(rows[0].keys()) if rows else []
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def plot_deltas(out_dir: Path, users_rows: list):
    if plt is None:
        print("matplotlib not available; skipping plots")
        return
    # sort by delta_eer (approx delta = (FRR+FAR)/2 change)
    users_rows = sorted(users_rows, key=lambda r: r.get("delta_avg", 0), reverse=True)
    top = users_rows[:20]
    labels = [r["user_id"] for r in top]
    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(12, 6))
    delta_frr = [r.get("delta_frr", 0) for r in top]
    delta_far = [r.get("delta_far", 0) for r in top]
    ax.bar(x - 0.15, delta_frr, width=0.3, label="ΔFRR")
    ax.bar(x + 0.15, delta_far, width=0.3, label="ΔFAR")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("Delta Rate")
    ax.set_title("Top users by average delta (pilot - baseline)")
    ax.legend()
    fig.tight_layout()
    out_png = out_dir / "per_user_delta_top20.png"
    fig.savefig(str(out_png))
    print("Wrote plot:", out_png)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-dir", required=True)
    parser.add_argument("--pilot-dir", required=True)
    parser.add_argument("--baseline-th", default=None)
    parser.add_argument("--pilot-th", default=None)
    parser.add_argument("--out-csv", default=None)
    args = parser.parse_args()

    base_dir = Path(args.baseline_dir).resolve()
    pilot_dir = Path(args.pilot_dir).resolve()
    out_dir = (pilot_dir.parent / "reports")
    out_dir.mkdir(parents=True, exist_ok=True)

    baseline_eval = load_eval(base_dir)
    pilot_eval = load_eval(pilot_dir)

    base_th_path = Path(args.baseline_th) if args.baseline_th else base_dir.parent / "Task2_Embedding" / "per_user_thresholds.json"
    if not base_th_path.exists():
        base_th_path = base_dir / "per_user_thresholds.json"
    pilot_th_path = Path(args.pilot_th) if args.pilot_th else pilot_dir / "per_user_thresholds.json"

    base_th = load_thresholds(base_th_path)
    pilot_th = load_thresholds(pilot_th_path)

    base_metrics = per_user_metrics(baseline_eval, base_th)
    pilot_metrics = per_user_metrics(pilot_eval, pilot_th)

    users = sorted(set(list(base_metrics.keys()) + list(pilot_metrics.keys())))
    rows = []
    for u in users:
        b = base_metrics.get(u, {})
        p = pilot_metrics.get(u, {})
        b_frr = b.get("FRR")
        b_far = b.get("FAR")
        p_frr = p.get("FRR")
        p_far = p.get("FAR")
        delta_frr = (p_frr - b_frr) if (p_frr is not None and b_frr is not None) else None
        delta_far = (p_far - b_far) if (p_far is not None and b_far is not None) else None
        avg_before = ( (b_frr or 0) + (b_far or 0) ) / 2.0
        avg_after = ( (p_frr or 0) + (p_far or 0) ) / 2.0
        delta_avg = (avg_after - avg_before)
        rows.append({
            "user_id": u,
            "baseline_frr": b_frr,
            "baseline_far": b_far,
            "pilot_frr": p_frr,
            "pilot_far": p_far,
            "delta_frr": delta_frr,
            "delta_far": delta_far,
            "delta_avg": delta_avg,
        })

    out_csv = Path(args.out_csv) if args.out_csv else out_dir / "per_user_frr_far_comparison.csv"
    write_csv(out_csv, rows)
    print("Wrote CSV:", out_csv)

    # write a quick JSON as well
    (out_dir / "per_user_frr_far_comparison.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    plot_deltas(out_dir, rows)


if __name__ == "__main__":
    raise SystemExit(main())
