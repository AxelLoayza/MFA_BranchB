from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR = SCRIPT_DIR.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mini_user_inference import load_encoder, preprocess_core_matrix  # noqa: E402


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_holdout_records(holdout_path: Path, user_ids: list[str]) -> list[dict]:
    payload = load_json(holdout_path)
    records: list[dict] = []
    for sample_id, record in payload.items():
        if record.get("user_id") in user_ids and record.get("sample_label") in {"genuine", "skilled_forgery"}:
            item = dict(record)
            item["sample_id"] = sample_id
            records.append(item)
    return sorted(records, key=lambda row: (row["user_id"], row["sample_id"]))


def load_threshold(threshold_path: Path, user_id: str, fallback: float) -> float:
    if not threshold_path.exists():
        return float(fallback)

    payload = load_json(threshold_path)
    if isinstance(payload, dict) and user_id in payload:
        value = payload[user_id]
        if isinstance(value, dict) and value.get("threshold") is not None:
            return float(value["threshold"])

    chosen = payload.get("chosen") if isinstance(payload, dict) else None
    if isinstance(chosen, dict):
        thresholds = chosen.get("thresholds")
        if isinstance(thresholds, dict) and user_id in thresholds:
            return float(thresholds[user_id])

    if isinstance(payload, dict):
        for entry in payload.get("results", []):
            thresholds = entry.get("thresholds") if isinstance(entry, dict) else None
            if isinstance(thresholds, dict) and user_id in thresholds:
                return float(thresholds[user_id])

    return float(fallback)


def sweep_best_threshold(genuine_distances: np.ndarray, forgery_distances: np.ndarray) -> dict:
    all_distances = np.sort(np.unique(np.concatenate([genuine_distances, forgery_distances])))
    if len(all_distances) == 0:
        return {"threshold": None, "genuine_accept_rate": None, "forgery_reject_rate": None, "far": None, "frr": None}

    candidates = [float(all_distances[0] - 1e-6)]
    candidates.extend(float((all_distances[i] + all_distances[i + 1]) / 2.0) for i in range(len(all_distances) - 1))
    candidates.append(float(all_distances[-1] + 1e-6))

    best = None
    for threshold in candidates:
        genuine_accepts = float(np.mean(genuine_distances <= threshold)) if len(genuine_distances) else 0.0
        forgery_rejects = float(np.mean(forgery_distances > threshold)) if len(forgery_distances) else 0.0
        far = 1.0 - forgery_rejects
        frr = 1.0 - genuine_accepts
        score = abs(far - frr)
        candidate = (score, threshold, genuine_accepts, forgery_rejects, far, frr)
        if best is None or candidate[0] < best[0] or (candidate[0] == best[0] and candidate[1] < best[1]):
            best = candidate

    _, threshold, genuine_accepts, forgery_rejects, far, frr = best
    return {
        "threshold": threshold,
        "genuine_accept_rate": genuine_accepts,
        "forgery_reject_rate": forgery_rejects,
        "far": far,
        "frr": frr,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze B separability and per-user calibration on selected users.")
    parser.add_argument("--workspace-root", default=None)
    parser.add_argument("--users", default="U9,U29,U33,U35,U37")
    parser.add_argument("--model-root", default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    workspace_root = Path(args.workspace_root).expanduser().resolve() if args.workspace_root else SCRIPT_DIR.parents[2]
    base = workspace_root / "cloud_service" / "private"
    model_root = Path(args.model_root).expanduser().resolve() if args.model_root else (base / "Task2_Embedding_global_conservative_ft_1e6")
    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else (base / "Task2_Reports" / "b_user_separability")
    output_dir.mkdir(parents=True, exist_ok=True)

    user_ids = [user.strip() for user in args.users.split(",") if user.strip()]
    if not user_ids:
        raise SystemExit("No users provided")

    holdout_path = model_root / "holdout" / "holdout_summary.json"
    holdout_records = load_holdout_records(holdout_path, user_ids)
    if not holdout_records:
        raise SystemExit(f"No holdout records found in {holdout_path}")

    model_path = model_root / "models" / "task2_embedding_encoder.keras"
    centroid_root = model_root / "embeddings"
    threshold_path = model_root / "per_user_thresholds.json"
    global_stats = load_json(model_root / "global_stats.json")

    encoder = load_encoder(model_path)

    per_user_samples: dict[str, list[dict]] = {user_id: [] for user_id in user_ids}
    for record in holdout_records:
        sample_path = Path(str(record.get("output_path") or "")).expanduser()
        if not sample_path.exists() or not sample_path.is_file():
            sample_path = model_root / "holdout" / f"{record['sample_id']}.npy"
        core_matrix = np.load(sample_path, allow_pickle=False).astype(np.float32)
        tensor = preprocess_core_matrix(core_matrix, target_frequency=100, target_length=400, global_stats=global_stats)
        embedding = encoder.predict(np.expand_dims(tensor, axis=0), verbose=0)[0].astype(np.float32)

        user_id = str(record["user_id"])
        centroid = np.load(centroid_root / user_id / "centroid.npy").astype(np.float32)
        distance = float(np.linalg.norm(embedding - centroid))
        threshold = load_threshold(threshold_path, user_id, fallback=0.5656570045080915)
        accept = distance <= threshold

        per_user_samples[user_id].append(
            {
                "sample_id": record["sample_id"],
                "label": record.get("sample_label", "genuine"),
                "distance": distance,
                "threshold": threshold,
                "accept": accept,
            }
        )

    summary_rows = []
    sample_rows = []
    for user_id in user_ids:
        rows = per_user_samples[user_id]
        genuine = np.asarray([row["distance"] for row in rows if row["label"] == "genuine"], dtype=np.float32)
        forgery = np.asarray([row["distance"] for row in rows if row["label"] == "skilled_forgery"], dtype=np.float32)
        current_threshold = float(rows[0]["threshold"]) if rows else 0.0
        current_genuine_accept = float(np.mean(genuine <= current_threshold)) if len(genuine) else None
        current_forgery_reject = float(np.mean(forgery > current_threshold)) if len(forgery) else None

        adapted = sweep_best_threshold(genuine, forgery)
        separation = None
        if len(genuine) and len(forgery):
            separation = float(np.min(forgery) - np.max(genuine))

        summary_rows.append(
            {
                "user_id": user_id,
                "current_threshold": current_threshold,
                "current_genuine_accept_rate": current_genuine_accept,
                "current_forgery_reject_rate": current_forgery_reject,
                "genuine_mean": float(np.mean(genuine)) if len(genuine) else None,
                "genuine_std": float(np.std(genuine)) if len(genuine) else None,
                "forgery_mean": float(np.mean(forgery)) if len(forgery) else None,
                "forgery_std": float(np.std(forgery)) if len(forgery) else None,
                "separation_margin": separation,
                "adapted_threshold": adapted["threshold"],
                "adapted_genuine_accept_rate": adapted["genuine_accept_rate"],
                "adapted_forgery_reject_rate": adapted["forgery_reject_rate"],
                "delta_genuine_accept": (adapted["genuine_accept_rate"] - current_genuine_accept) if current_genuine_accept is not None else None,
                "delta_forgery_reject": (adapted["forgery_reject_rate"] - current_forgery_reject) if current_forgery_reject is not None else None,
            }
        )

        for row in rows:
            sample_rows.append(
                {
                    "user_id": user_id,
                    "sample_id": row["sample_id"],
                    "label": row["label"],
                    "distance": row["distance"],
                    "current_threshold": row["threshold"],
                    "current_accept": row["accept"],
                    "adapted_threshold": adapted["threshold"],
                    "adapted_accept": row["distance"] <= adapted["threshold"],
                }
            )

    report = {
        "model_root": str(model_root),
        "users": user_ids,
        "summary": summary_rows,
        "samples": sample_rows,
    }

    json_path = output_dir / "b_user_separability_report.json"
    csv_path = output_dir / "b_user_separability_report.csv"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "user_id",
                "sample_id",
                "label",
                "distance",
                "current_threshold",
                "current_accept",
                "adapted_threshold",
                "adapted_accept",
            ],
        )
        writer.writeheader()
        writer.writerows(sample_rows)

    print(json.dumps({"json": str(json_path), "csv": str(csv_path)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())