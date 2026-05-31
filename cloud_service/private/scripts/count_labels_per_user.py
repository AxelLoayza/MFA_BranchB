from __future__ import annotations

import argparse
import json
from pathlib import Path

from compare_holdout_baseline_vs_pilot import evaluate_model


def main() -> int:
    parser = argparse.ArgumentParser(description="Count genuine/forgery samples per user from holdout eval")
    parser.add_argument("--model-root", required=True)
    parser.add_argument("--users", default="U23,U33,U34,U24,U40,U39")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    model_root = Path(args.model_root)
    users = [u.strip() for u in args.users.split(",") if u.strip()]

    eval_res = evaluate_model(model_root)
    per_sample = eval_res.get("per_sample", {})

    counts = {u: {"genuine": 0, "forgery": 0} for u in users}
    for sid, rec in per_sample.items():
        u = rec.get("user_id")
        label = rec.get("label")
        if u in counts:
            if label == "genuine":
                counts[u]["genuine"] += 1
            else:
                counts[u]["forgery"] += 1

    out_path = Path(args.out) if args.out else model_root / "label_counts_per_user.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(counts, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Wrote:", out_path)
    print(json.dumps(counts, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
