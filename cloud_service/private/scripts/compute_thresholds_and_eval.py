from pathlib import Path
import json
import numpy as np
import argparse


def compute_thresholds_and_metrics(holdout_eval: dict, pct_min=50, pct_max=99):
    per_sample = holdout_eval.get("per_sample", {})
    samples = []
    genuine_map = {}
    for sid, rec in per_sample.items():
        user = rec.get("user_id")
        label = rec.get("label")
        d = rec.get("dist_true")
        samples.append({"sample_id": sid, "user_id": user, "label": label, "dist_true": d})
        if label == "genuine":
            genuine_map.setdefault(user, []).append(d)

    def evaluate_percentile(pct):
        thresholds = {}
        for u, lst in genuine_map.items():
            thresholds[u] = float(np.percentile(lst, pct))

        accepts = []
        for s in samples:
            user = s["user_id"]
            d = s["dist_true"]
            thr = thresholds.get(user, None)
            if thr is None:
                thr = float(np.median([v for lst in genuine_map.values() for v in lst]))
            accept = d <= thr
            accepts.append({"sample_id": s["sample_id"], "label": s["label"], "accept": accept})

        is_genuine = np.array([1 if a["label"] == "genuine" else 0 for a in samples], dtype=bool)
        acc = np.array([1 if a["accept"] else 0 for a in accepts], dtype=bool)
        genuine_total = int(is_genuine.sum())
        forg_total = int((~is_genuine).sum())
        genuine_accept = int(np.logical_and(acc, is_genuine).sum())
        forg_accept = int(np.logical_and(acc, ~is_genuine).sum())
        tpr = genuine_accept / genuine_total if genuine_total > 0 else None
        frr = 1.0 - tpr if tpr is not None else None
        far = forg_accept / forg_total if forg_total > 0 else None
        return {"pct": pct, "TPR": tpr, "FRR": frr, "FAR": far, "thresholds": thresholds}

    best = None
    results = []
    for pct in range(pct_min, pct_max + 1):
        res = evaluate_percentile(pct)
        results.append(res)
        if res["FRR"] is not None and res["FAR"] is not None:
            diff = abs(res["FRR"] - res["FAR"])
            if best is None or diff < best[0]:
                best = (diff, res)

    out = {"results": results, "chosen": best[1] if best else None}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdout-eval", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    p = Path(args.holdout_eval)
    if not p.exists():
        raise SystemExit("Holdout eval not found: " + str(p))
    data = json.loads(p.read_text(encoding="utf-8"))
    out = compute_thresholds_and_metrics(data, pct_min=50, pct_max=99)

    out_path = Path(args.out) if args.out else p.parent / "per_user_thresholds.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Wrote:", out_path)


if __name__ == "__main__":
    raise SystemExit(main())
