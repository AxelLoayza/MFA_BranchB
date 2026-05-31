"""Run a focused inference probe for one TASK2 user across two model roots.

The probe compares the baseline embedding model and a candidate model on the
same user samples, reporting the distance to the user centroid and the
threshold-based accept/reject decision for each sample.
"""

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

from mini_user_inference import (  # noqa: E402
    load_encoder,
    preprocess_core_matrix,
    sample_path_from_manifest,
)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_sample_records(manifest_path: Path, holdout_path: Path, user_id: str, sample_ids: list[str] | None) -> list[dict]:
    manifest_index: dict[str, dict] = {}
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("user_id") == user_id:
            manifest_index[record["sample_id"]] = record

    if sample_ids is None:
        holdout = load_json(holdout_path)
        sample_ids = [
            sample_id
            for sample_id, record in holdout.items()
            if record.get("user_id") == user_id and record.get("sample_label") in {"genuine", "skilled_forgery"}
        ]

    records: list[dict] = []
    for sample_id in sample_ids:
        record = manifest_index.get(sample_id)
        if record is None:
            raise SystemExit(f"Sample {sample_id} not found for {user_id} in split manifest")
        records.append(record)
    return records


def load_threshold(threshold_path: Path, user_id: str, fallback: float) -> float:
    if not threshold_path.exists():
        return float(fallback)

    payload = load_json(threshold_path)
    chosen = payload.get("chosen") if isinstance(payload, dict) else None
    if isinstance(payload, dict) and user_id in payload:
        user_payload = payload[user_id]
        if isinstance(user_payload, dict) and user_payload.get("threshold") is not None:
            return float(user_payload["threshold"])

    if isinstance(chosen, dict):
        thresholds = chosen.get("thresholds")
        if isinstance(thresholds, dict) and user_id in thresholds:
            return float(thresholds[user_id])

    return float(fallback)


def centroid_path(embedding_root: Path, user_id: str) -> Path:
    return embedding_root / "embeddings" / user_id / "centroid.npy"


def genuine_embeddings_path(embedding_root: Path, user_id: str) -> Path:
    return embedding_root / "embeddings" / user_id / "genuine_embeddings.npy"


def evaluate_model(
    *,
    model_root: Path,
    embedding_root: Path,
    manifest_path: Path,
    holdout_path: Path,
    core_root: Path,
    user_id: str,
    sample_ids: list[str] | None,
) -> tuple[list[dict], dict]:
    global_stats = load_json(embedding_root / "global_stats.json")
    model_path = model_root / "models" / "task2_embedding_encoder.keras"
    threshold_path = embedding_root / "per_user_thresholds.json"
    centroid = np.load(centroid_path(embedding_root, user_id)).astype(np.float32)
    threshold = load_threshold(threshold_path, user_id, fallback=0.5656570045080915)
    encoder = load_encoder(model_path)

    records = resolve_sample_records(manifest_path, holdout_path, user_id, sample_ids)

    results: list[dict] = []
    for record in records:
        sample_path = sample_path_from_manifest(record, core_root)
        core_matrix = np.load(sample_path, allow_pickle=False).astype(np.float32)
        tensor = preprocess_core_matrix(core_matrix, target_frequency=100, target_length=400, global_stats=global_stats)
        embedding = encoder.predict(np.expand_dims(tensor, axis=0), verbose=0)[0].astype(np.float32)
        distance = float(np.linalg.norm(embedding - centroid))
        results.append(
            {
                "sample_id": record["sample_id"],
                "label": record.get("sample_label", "genuine"),
                "distance_to_centroid": distance,
                "accept_at_threshold": distance <= threshold,
                "threshold": threshold,
                "sample_path": str(sample_path),
            }
        )

    summary = {
        "model_root": str(model_root),
        "embedding_root": str(embedding_root),
        "threshold": threshold,
        "n_samples": len(results),
        "genuine_accepts": sum(1 for row in results if row["label"] == "genuine" and row["accept_at_threshold"]),
        "genuine_total": sum(1 for row in results if row["label"] == "genuine"),
        "forgery_rejects": sum(1 for row in results if row["label"] == "skilled_forgery" and not row["accept_at_threshold"]),
        "forgery_total": sum(1 for row in results if row["label"] == "skilled_forgery"),
    }
    return results, summary


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "sample_id",
        "label",
        "baseline_distance",
        "baseline_accept",
        "baseline_threshold",
        "candidate_distance",
        "candidate_accept",
        "candidate_threshold",
    ]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> int:
    parser = argparse.ArgumentParser(description="Probe U37 inference on baseline and a candidate model.")
    parser.add_argument("--workspace-root", default=None)
    parser.add_argument("--user-id", default="U37")
    parser.add_argument("--sample-ids", nargs="*", default=None)
    parser.add_argument("--baseline-embedding-root", default=None)
    parser.add_argument("--candidate-embedding-root", required=True)
    parser.add_argument("--baseline-model-root", default=None)
    parser.add_argument("--candidate-model-root", required=True)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    workspace_root = Path(args.workspace_root).expanduser().resolve() if args.workspace_root else SCRIPT_DIR.parents[2]
    base = workspace_root / "cloud_service" / "private"
    core_root = base / "Task2_CoreFields"
    manifest_path = base / "Task2_Training" / "split_manifest.jsonl"
    holdout_path = base / "Task2_Embedding" / "holdout" / "holdout_summary.json"
    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else (base / "Task2_Embedding_global_conservative_ft_1e6" / "diagnostics")
    output_dir.mkdir(parents=True, exist_ok=True)

    baseline_embedding_root = Path(args.baseline_embedding_root).expanduser().resolve() if args.baseline_embedding_root else (base / "Task2_Embedding")
    candidate_embedding_root = Path(args.candidate_embedding_root).expanduser().resolve()
    baseline_model_root = Path(args.baseline_model_root).expanduser().resolve() if args.baseline_model_root else baseline_embedding_root
    candidate_model_root = Path(args.candidate_model_root).expanduser().resolve()

    records = resolve_sample_records(manifest_path, holdout_path, args.user_id, args.sample_ids)
    sample_ids = [record["sample_id"] for record in records]

    baseline_rows, baseline_summary = evaluate_model(
        model_root=baseline_model_root,
        embedding_root=baseline_embedding_root,
        manifest_path=manifest_path,
        holdout_path=holdout_path,
        core_root=core_root,
        user_id=args.user_id,
        sample_ids=sample_ids,
    )
    candidate_rows, candidate_summary = evaluate_model(
        model_root=candidate_model_root,
        embedding_root=candidate_embedding_root,
        manifest_path=manifest_path,
        holdout_path=holdout_path,
        core_root=core_root,
        user_id=args.user_id,
        sample_ids=sample_ids,
    )

    by_sample = {row["sample_id"]: {"sample_id": row["sample_id"], "label": row["label"]} for row in baseline_rows}
    for row in baseline_rows:
        by_sample[row["sample_id"]]["baseline_distance"] = row["distance_to_centroid"]
        by_sample[row["sample_id"]]["baseline_accept"] = row["accept_at_threshold"]
        by_sample[row["sample_id"]]["baseline_threshold"] = row["threshold"]
    for row in candidate_rows:
        by_sample[row["sample_id"]]["candidate_distance"] = row["distance_to_centroid"]
        by_sample[row["sample_id"]]["candidate_accept"] = row["accept_at_threshold"]
        by_sample[row["sample_id"]]["candidate_threshold"] = row["threshold"]

    merged_rows = [by_sample[sample_id] for sample_id in sample_ids]

    report = {
        "user_id": args.user_id,
        "sample_ids": sample_ids,
        "baseline": baseline_summary,
        "candidate": candidate_summary,
        "rows": merged_rows,
    }

    report_path = output_dir / f"{args.user_id.lower()}_inference_probe.json"
    csv_path = output_dir / f"{args.user_id.lower()}_inference_probe.csv"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(csv_path, [
        {
            "sample_id": row["sample_id"],
            "label": row["label"],
            "baseline_distance": row["baseline_distance"],
            "baseline_accept": row["baseline_accept"],
            "baseline_threshold": row["baseline_threshold"],
            "candidate_distance": row["candidate_distance"],
            "candidate_accept": row["candidate_accept"],
            "candidate_threshold": row["candidate_threshold"],
        }
        for row in merged_rows
    ])

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps({"json": str(report_path), "csv": str(csv_path)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())