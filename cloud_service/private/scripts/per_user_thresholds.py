"""
Calibrate per-user thresholds by sweeping a percentile applied to each user's
genuine holdout distances. Finds percentile p (50..99) that roughly equalizes
FAR and FRR and writes a JSON with chosen percentile, per-user thresholds,
and resulting metrics.
"""
from pathlib import Path
import json
import numpy as np
import math
import sys

BASE = Path(__file__).resolve().parent.parent / "Task2_Embedding"
HOLDOUT = BASE / "holdout"
HOLDOUT_EVAL = BASE / "holdout_evaluation_enhanced.json"
OUT_PATH = BASE / "per_user_thresholds.json"

if not HOLDOUT_EVAL.exists():
    raise SystemExit(f"Holdout evaluation file missing: {HOLDOUT_EVAL}")

data = json.loads(HOLDOUT_EVAL.read_text(encoding="utf-8"))
per_sample = data.get("per_sample", {})

# collect genuine distances per user
genuine_map = {}
samples = []
for sid, rec in per_sample.items():
    user = rec.get("user_id")
    label = rec.get("label")
    d_true = rec.get("dist_true")
    samples.append({"sample_id": sid, "user_id": user, "label": label, "dist_true": d_true})
    if label == "genuine":
        genuine_map.setdefault(user, []).append(d_true)

def evaluate_percentile(pct):
    # compute threshold per user
    thresholds = {}
    for u, dlist in genuine_map.items():
        thresholds[u] = float(np.percentile(dlist, pct))

    # apply thresholds
    accepts = []
    for s in samples:
        user = s["user_id"]
        d = s["dist_true"]
        thr = thresholds.get(user, None)
        if thr is None:
            # fallback to global median
            thr = float(np.median([v for lst in genuine_map.values() for v in lst]))
        accept = d <= thr
        accepts.append({"sample_id": s["sample_id"], "label": s["label"], "accept": accept})

    # compute FAR and FRR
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

results = []
best = None
for pct in range(50, 100):
    res = evaluate_percentile(pct)
    results.append(res)
    if res["FRR"] is not None and res["FAR"] is not None:
        diff = abs(res["FRR"] - res["FAR"])
        if best is None or diff < best[0]:
            best = (diff, res)

out = {"results": results, "chosen": best[1] if best else None}
OUT_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print("Wrote:", OUT_PATH)
