"""
Evaluate holdout samples with a variable-length preprocessing path.

This script recomputes holdout tensors from Task2_CoreFields into a separate
output directory, embeds them with the current trained encoder weights, and
evaluates distances against the existing centroids.

It is intended as an offline comparison tool to measure how a larger
padding/window length affects the current model without retraining.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR = SCRIPT_DIR.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from app.preprocessing import (  # noqa: E402
    apply_padding_with_mask,
    extract_advanced_features,
    intelligent_truncate,
    resample_to_frequency,
    smooth_coordinates,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate holdout with a variable-length preprocessing path.")
    parser.add_argument("--workspace-root", default=None, help="Workspace root (auto-detected if omitted)")
    parser.add_argument("--source-embedding-dir", default=None, help="Existing Task2_Embedding directory")
    parser.add_argument("--output-dir", default=None, help="Directory where recomputed holdout artifacts will be written")
    parser.add_argument("--target-frequency", type=int, default=100, help="Resampling frequency")
    parser.add_argument("--target-length", type=int, default=4000, help="Target length for the recomputed holdout tensors")
    return parser


def workspace_root_from_script(script_dir: Path) -> Path:
    return script_dir.parents[2]


def preprocess_core_matrix(core_matrix: np.ndarray, target_frequency: int, target_length: int, global_stats: dict[str, list[float]]) -> np.ndarray:
    resampled = resample_to_frequency(core_matrix, target_freq=target_frequency)
    smoothed = smooth_coordinates(resampled)
    features = extract_advanced_features(smoothed)
    normalized = features.copy().astype(np.float32, copy=False)

    for index in [0, 1]:
        min_val = float(features[:, index].min())
        max_val = float(features[:, index].max())
        normalized[:, index] = (features[:, index] - min_val) / (max_val - min_val) if max_val > min_val else 0.0

    for index in [2, 3, 4, 5, 6]:
        mean_val = float(global_stats["mean"][index])
        std_val = float(global_stats["std"][index])
        normalized[:, index] = (features[:, index] - mean_val) / std_val if std_val > 0 else 0.0

    normalized[:, 7] = np.clip(features[:, 7], 0.0, 1.0)
    truncated, _ = intelligent_truncate(normalized, target=target_length)
    padded, _ = apply_padding_with_mask(truncated, target_length=target_length)
    return padded.astype(np.float32, copy=False)


def load_encoder(model_path: Path, target_length: int):
    import tensorflow as tf
    from tensorflow.keras import layers, models

    tf.keras.config.enable_unsafe_deserialization()

    def build_encoder() -> object:
        inputs = layers.Input(shape=(target_length, 8), name="signature_input")
        x = layers.Masking(mask_value=0.0, name="masking")(inputs)
        x = layers.LSTM(64, return_sequences=True, name="lstm_1")(x)
        x = layers.Dropout(0.2, name="dropout_1")(x)
        x = layers.LSTM(32, return_sequences=False, name="lstm_2")(x)
        x = layers.Dropout(0.2, name="dropout_2")(x)
        x = layers.Dense(256, activation="relu", name="dense_1")(x)
        x = layers.Dropout(0.1, name="dropout_3")(x)
        x = layers.Dense(128, activation=None, name="embedding_dense")(x)
        outputs = layers.Lambda(lambda tensor: tf.math.l2_normalize(tensor, axis=1), name="embedding_norm")(x)
        return models.Model(inputs=inputs, outputs=outputs, name="signature_encoder")

    variable_encoder = build_encoder()

    try:
        variable_encoder.load_weights(str(model_path))
        return variable_encoder
    except Exception:
        # Fallback: load the stored encoder, then transfer matching layer weights.
        fixed_encoder = tf.keras.models.load_model(str(model_path), safe_mode=False)
        for layer in variable_encoder.layers:
            if not layer.weights:
                continue
            try:
                source_layer = fixed_encoder.get_layer(layer.name)
            except Exception:
                continue
            try:
                layer.set_weights(source_layer.get_weights())
            except Exception:
                continue
        return variable_encoder


def resolve_core_path(core_root: Path, user_id: str, sample_id: str) -> Path:
    direct = core_root / user_id / f"{sample_id}.npy"
    if direct.exists():
        return direct

    candidates = list(core_root.rglob(f"{sample_id}.npy"))
    if not candidates:
        raise FileNotFoundError(f"Core sample not found for {sample_id}")
    return candidates[0]


def main() -> int:
    args = build_parser().parse_args()

    workspace_root = Path(args.workspace_root).expanduser().resolve() if args.workspace_root else workspace_root_from_script(SCRIPT_DIR)
    base = workspace_root / "cloud_service" / "private"
    source_embedding_dir = Path(args.source_embedding_dir).expanduser().resolve() if args.source_embedding_dir else (base / "Task2_Embedding")
    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else (base / f"Task2_Embedding_len{args.target_length}")
    core_root = base / "Task2_CoreFields"

    holdout_summary_path = source_embedding_dir / "holdout" / "holdout_summary.json"
    prototype_summary_path = source_embedding_dir / "prototype_summary.json"
    model_path = source_embedding_dir / "models" / "task2_embedding_encoder.keras"
    global_stats_path = source_embedding_dir / "global_stats.json"

    if not holdout_summary_path.exists():
        raise SystemExit(f"holdout_summary.json not found: {holdout_summary_path}")
    if not prototype_summary_path.exists():
        raise SystemExit(f"prototype_summary.json not found: {prototype_summary_path}")
    if not model_path.exists():
        raise SystemExit(f"Encoder not found: {model_path}")
    if not global_stats_path.exists():
        raise SystemExit(f"global_stats.json not found: {global_stats_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    holdout_dir = output_dir / "holdout"
    holdout_dir.mkdir(parents=True, exist_ok=True)

    holdout_summary = json.loads(holdout_summary_path.read_text(encoding="utf-8"))
    prototype_summary = json.loads(prototype_summary_path.read_text(encoding="utf-8"))
    global_stats = json.loads(global_stats_path.read_text(encoding="utf-8"))

    centroids = {user_id: np.asarray(entry["centroid"], dtype=np.float32) for user_id, entry in prototype_summary.items() if "centroid" in entry}
    if not centroids:
        raise SystemExit("No centroids found in prototype summary")

    encoder = load_encoder(model_path, target_length=args.target_length)

    records: list[dict[str, object]] = []
    per_sample: dict[str, dict[str, object]] = {}
    true_dists: list[float] = []
    is_genuine: list[bool] = []

    for sample_id, meta in holdout_summary.items():
        user_id = str(meta.get("user_id"))
        label = str(meta.get("sample_label", "genuine"))
        if user_id not in centroids:
            continue

        core_path = resolve_core_path(core_root, user_id, sample_id)
        core_matrix = np.load(str(core_path)).astype(np.float32)
        tensor = preprocess_core_matrix(core_matrix, args.target_frequency, args.target_length, global_stats)
        np.save(holdout_dir / f"{sample_id}.npy", tensor)

        sample = np.expand_dims(tensor, axis=0)
        embedding = encoder.predict(sample, verbose=0)[0].astype(np.float32)

        true_centroid = centroids[user_id]
        dist_true = float(np.linalg.norm(embedding - true_centroid))
        other_centroids = [centroid for other_user, centroid in centroids.items() if other_user != user_id]
        dist_nearest_other = float(min(np.linalg.norm(embedding - centroid) for centroid in other_centroids)) if other_centroids else None

        per_sample[sample_id] = {
            "user_id": user_id,
            "label": label,
            "dist_true": dist_true,
            "dist_nearest_other": dist_nearest_other,
        }

        true_dists.append(dist_true)
        is_genuine.append(label == "genuine")
        records.append({"sample_id": sample_id, "user_id": user_id, "label": label, "tensor_path": str(holdout_dir / f"{sample_id}.npy")})

    if not records:
        raise SystemExit("No holdout records could be processed")

    true_dists_arr = np.asarray(true_dists, dtype=np.float32)
    is_genuine_arr = np.asarray(is_genuine, dtype=np.bool_)

    thresholds = np.linspace(float(true_dists_arr.min()), float(true_dists_arr.max()), num=200)
    curve = []
    for threshold in thresholds:
        accepts = true_dists_arr <= threshold
        genuine_total = int(is_genuine_arr.sum())
        forgery_total = int((~is_genuine_arr).sum())
        genuine_accept = int(np.logical_and(accepts, is_genuine_arr).sum())
        forgery_accept = int(np.logical_and(accepts, ~is_genuine_arr).sum())
        tpr = genuine_accept / genuine_total if genuine_total > 0 else None
        frr = 1.0 - tpr if tpr is not None else None
        far = forgery_accept / forgery_total if forgery_total > 0 else None
        curve.append({"threshold": float(threshold), "TPR": tpr, "FRR": frr, "FAR": far})

    valid_pairs = [(row["threshold"], row["FRR"], row["FAR"]) for row in curve if row["FRR"] is not None and row["FAR"] is not None]
    eer = None
    eer_threshold = None
    if valid_pairs:
        best = min(valid_pairs, key=lambda item: abs(item[1] - item[2]))
        eer_threshold = float(best[0])
        eer = float((best[1] + best[2]) / 2.0)

    summary = {
        "n_holdout_samples": int(len(records)),
        "n_genuine": int(is_genuine_arr.sum()),
        "n_forgeries": int((~is_genuine_arr).sum()),
        "eer": eer,
        "eer_threshold": eer_threshold,
        "target_length": int(args.target_length),
        "target_frequency": int(args.target_frequency),
    }

    out = {"summary": summary, "per_sample": per_sample, "curve": curve}
    report_path = output_dir / f"holdout_evaluation_len{args.target_length}.json"
    report_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    summary_path = holdout_dir / f"holdout_summary_len{args.target_length}.json"
    summary_path.write_text(json.dumps({rec["sample_id"]: {"user_id": rec["user_id"], "sample_label": rec["label"]} for rec in records}, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Wrote: {report_path}")
    print(f"Wrote: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())