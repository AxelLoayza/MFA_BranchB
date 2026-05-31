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

from mini_user_inference import load_encoder, preprocess_core_matrix, sample_path_from_manifest  # noqa: E402


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_sample_records(manifest_path: Path, holdout_path: Path, user_ids: list[str]) -> list[dict]:
    manifest_index: dict[str, dict] = {}
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("user_id") in user_ids and record.get("sample_label") in {"genuine", "skilled_forgery"}:
            manifest_index[record["sample_id"]] = record

    holdout = load_json(holdout_path)
    records: list[dict] = []
    for sample_id, record in holdout.items():
        if record.get("user_id") in user_ids and record.get("sample_label") in {"genuine", "skilled_forgery"}:
            manifest_record = manifest_index.get(sample_id)
            if manifest_record is not None:
                records.append(manifest_record)
    return records


def load_threshold(threshold_path: Path, user_id: str, fallback: float) -> float:
    if not threshold_path.exists():
        return float(fallback)

    payload = load_json(threshold_path)
    if isinstance(payload, dict) and user_id in payload:
        user_payload = payload[user_id]
        if isinstance(user_payload, dict) and user_payload.get("threshold") is not None:
            return float(user_payload["threshold"])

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


def load_centroid(embedding_root: Path, user_id: str) -> np.ndarray:
    return np.load(embedding_root / "embeddings" / user_id / "centroid.npy").astype(np.float32)


def evaluate_model(*, model_root: Path, embedding_root: Path, user_ids: list[str], manifest_path: Path, holdout_path: Path, core_root: Path) -> tuple[list[dict], dict]:
    global_stats = load_json(embedding_root / "global_stats.json")
    model_path = model_root / "models" / "task2_embedding_encoder.keras"
    encoder = load_encoder(model_path)

    records = resolve_sample_records(manifest_path, holdout_path, user_ids)
    rows: list[dict] = []

    per_user: dict[str, dict[str, int]] = {
        user_id: {"genuine_total": 0, "genuine_accepts": 0, "forgery_total": 0, "forgery_rejects": 0}
        for user_id in user_ids
    }

    for record in records:
        user_id = str(record["user_id"])
        sample_id = str(record["sample_id"])
        label = str(record.get("sample_label", "genuine"))
        centroid = load_centroid(embedding_root, user_id)
        threshold = load_threshold(embedding_root / "per_user_thresholds.json", user_id, fallback=0.5656570045080915)

        sample_path = sample_path_from_manifest(record, core_root)
        core_matrix = np.load(sample_path, allow_pickle=False).astype(np.float32)
        tensor = preprocess_core_matrix(core_matrix, target_frequency=100, target_length=400, global_stats=global_stats)
        embedding = encoder.predict(np.expand_dims(tensor, axis=0), verbose=0)[0].astype(np.float32)
        distance = float(np.linalg.norm(embedding - centroid))
        decision = distance <= threshold

        if label == "genuine":
            per_user[user_id]["genuine_total"] += 1
            if decision:
                per_user[user_id]["genuine_accepts"] += 1
        else:
            per_user[user_id]["forgery_total"] += 1
            if not decision:
                per_user[user_id]["forgery_rejects"] += 1

        rows.append(
            {
                "sample_id": sample_id,
                "user_id": user_id,
                "label": label,
                "distance_to_centroid": distance,
                "threshold": threshold,
                "accept_at_threshold": decision,
            }
        )

    summary = {
        "users": {},
        "overall": {
            "genuine_total": 0,
            "genuine_accepts": 0,
            "forgery_total": 0,
            "forgery_rejects": 0,
        },
    }

    for user_id, counts in per_user.items():
        summary["users"][user_id] = {
            **counts,
            "genuine_accept_rate": (counts["genuine_accepts"] / counts["genuine_total"]) if counts["genuine_total"] else None,
            "forgery_reject_rate": (counts["forgery_rejects"] / counts["forgery_total"]) if counts["forgery_total"] else None,
        }
        for key in summary["overall"]:
            summary["overall"][key] += counts[key]

    summary["overall"]["genuine_accept_rate"] = (
        summary["overall"]["genuine_accepts"] / summary["overall"]["genuine_total"] if summary["overall"]["genuine_total"] else None
    )
    summary["overall"]["forgery_reject_rate"] = (
        summary["overall"]["forgery_rejects"] / summary["overall"]["forgery_total"] if summary["overall"]["forgery_total"] else None
    )
    return rows, summary


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "sample_id",
        "user_id",
        "label",
        "a_distance",
        "a_threshold",
        "a_accept",
        "b_distance",
        "b_threshold",
        "b_accept",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare branch A vs B on five selected users.")
    parser.add_argument("--workspace-root", default=None)
    parser.add_argument("--users", default="U1,U2,U3,U4,U5")
    parser.add_argument(
        "--a-model-root",
        default=None,
        help="Branch A model root (defaults to Task2_Embedding_replay_headonly_80_20)",
    )
    parser.add_argument(
        "--a-embedding-root",
        default=None,
        help="Branch A embedding root (defaults to Task2_Embedding_replay_headonly_80_20)",
    )
    parser.add_argument(
        "--b-model-root",
        default=None,
        help="Branch B model root (defaults to Task2_Embedding_global_conservative_ft_1e6)",
    )
    parser.add_argument(
        "--b-embedding-root",
        default=None,
        help="Branch B embedding root (defaults to Task2_Embedding_global_conservative_ft_1e6)",
    )
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    workspace_root = Path(args.workspace_root).expanduser().resolve() if args.workspace_root else SCRIPT_DIR.parents[2]
    base = workspace_root / "cloud_service" / "private"
    core_root = base / "Task2_CoreFields"
    manifest_path = base / "Task2_Training" / "split_manifest.jsonl"
    holdout_path = base / "Task2_Embedding" / "holdout" / "holdout_summary.json"

    a_model_root = Path(args.a_model_root).expanduser().resolve() if args.a_model_root else (base / "Task2_Embedding_replay_headonly_80_20")
    a_embedding_root = Path(args.a_embedding_root).expanduser().resolve() if args.a_embedding_root else a_model_root
    b_model_root = Path(args.b_model_root).expanduser().resolve() if args.b_model_root else (base / "Task2_Embedding_global_conservative_ft_1e6")
    b_embedding_root = Path(args.b_embedding_root).expanduser().resolve() if args.b_embedding_root else b_model_root

    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else (base / "Task2_Reports" / "ab_five_users")
    output_dir.mkdir(parents=True, exist_ok=True)

    user_ids = [user.strip() for user in args.users.split(",") if user.strip()]
    if not user_ids:
        raise SystemExit("No user IDs provided")

    a_rows, a_summary = evaluate_model(
        model_root=a_model_root,
        embedding_root=a_embedding_root,
        user_ids=user_ids,
        manifest_path=manifest_path,
        holdout_path=holdout_path,
        core_root=core_root,
    )
    b_rows, b_summary = evaluate_model(
        model_root=b_model_root,
        embedding_root=b_embedding_root,
        user_ids=user_ids,
        manifest_path=manifest_path,
        holdout_path=holdout_path,
        core_root=core_root,
    )

    per_sample: dict[str, dict] = {}
    for row in a_rows:
        per_sample[row["sample_id"]] = {"sample_id": row["sample_id"], "user_id": row["user_id"], "label": row["label"]}
        per_sample[row["sample_id"]]["a_distance"] = row["distance_to_centroid"]
        per_sample[row["sample_id"]]["a_threshold"] = row["threshold"]
        per_sample[row["sample_id"]]["a_accept"] = row["accept_at_threshold"]
    for row in b_rows:
        per_sample[row["sample_id"]]["b_distance"] = row["distance_to_centroid"]
        per_sample[row["sample_id"]]["b_threshold"] = row["threshold"]
        per_sample[row["sample_id"]]["b_accept"] = row["accept_at_threshold"]

    comparison_rows = []
    for sample_id in sorted(per_sample):
        sample = per_sample[sample_id]
        comparison_rows.append(sample)

    report = {
        "users": user_ids,
        "branch_a": {
            "model_root": str(a_model_root),
            "embedding_root": str(a_embedding_root),
            "summary": a_summary,
        },
        "branch_b": {
            "model_root": str(b_model_root),
            "embedding_root": str(b_embedding_root),
            "summary": b_summary,
        },
        "delta": {
            "genuine_accept_rate": (
                (b_summary["overall"]["genuine_accept_rate"] or 0.0) - (a_summary["overall"]["genuine_accept_rate"] or 0.0)
            ),
            "forgery_reject_rate": (
                (b_summary["overall"]["forgery_reject_rate"] or 0.0) - (a_summary["overall"]["forgery_reject_rate"] or 0.0)
            ),
        },
        "samples": comparison_rows,
    }

    report_path = output_dir / "ab_five_users_report.json"
    csv_path = output_dir / "ab_five_users_report.csv"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(csv_path, comparison_rows)

    print(json.dumps(report["delta"], ensure_ascii=False, indent=2))
    print(json.dumps({"json": str(report_path), "csv": str(csv_path)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())