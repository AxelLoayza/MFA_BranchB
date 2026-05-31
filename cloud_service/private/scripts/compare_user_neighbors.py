"""
Neighbor comparison diagnostic for one genuine TASK2 signature.

The script embeds one genuine sample, compares it against all enrolled user
centroids, reports the nearest neighbors, and generates plots that show where
the sample sits relative to other users.

This is useful to estimate confusion risk or model "hallucination" across
nearby users.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA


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
    parser = argparse.ArgumentParser(description="Compare one genuine signature against all user centroids.")
    parser.add_argument("--user-id", default="U36", help="User identifier to inspect")
    parser.add_argument("--sample-id", default="U36S15", help="Genuine sample id to embed")
    parser.add_argument("--workspace-root", default=None, help="Workspace root (auto-detected if omitted)")
    parser.add_argument("--top-k", type=int, default=8, help="How many nearest user centroids to report")
    parser.add_argument("--output-dir", default=None, help="Output directory for plots and JSON")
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


def load_encoder(model_path: Path):
    import tensorflow as tf
    from tensorflow.keras import layers, models

    inputs = layers.Input(shape=(400, 8), name="signature_input")
    x = layers.Masking(mask_value=0.0, name="masking")(inputs)
    x = layers.LSTM(64, return_sequences=True, name="lstm_1")(x)
    x = layers.Dropout(0.2, name="dropout_1")(x)
    x = layers.LSTM(32, return_sequences=False, name="lstm_2")(x)
    x = layers.Dropout(0.2, name="dropout_2")(x)
    x = layers.Dense(256, activation="relu", name="dense_1")(x)
    x = layers.Dropout(0.1, name="dropout_3")(x)
    x = layers.Dense(128, activation=None, name="embedding_dense")(x)
    outputs = layers.Lambda(lambda tensor: tf.math.l2_normalize(tensor, axis=1), name="embedding_norm")(x)
    encoder = models.Model(inputs=inputs, outputs=outputs, name="signature_encoder")

    with zipfile.ZipFile(str(model_path), "r") as archive:
        extracted = None
        for member in archive.namelist():
            if member.endswith(".weights.h5") or member.endswith(".h5"):
                tmp_dir = Path(tempfile.mkdtemp(prefix="task2_neighbor_weights_"))
                archive.extract(member, path=tmp_dir)
                extracted = tmp_dir / member
                break

    if extracted is None:
        raise FileNotFoundError(f"No weights file found inside {model_path}")

    encoder.load_weights(str(extracted))
    return encoder


def sample_path_from_manifest(record: dict, core_root: Path) -> Path:
    output_path = Path(record.get("output_path") or "")
    if output_path.exists():
        return output_path

    user_id = str(record["user_id"])
    sample_id = str(record["sample_id"])
    candidate = core_root / user_id / f"{sample_id}.npy"
    if candidate.exists():
        return candidate
    return output_path


def main() -> int:
    args = build_parser().parse_args()

    workspace_root = Path(args.workspace_root).expanduser().resolve() if args.workspace_root else workspace_root_from_script(SCRIPT_DIR)
    base = workspace_root / "cloud_service" / "private"
    core_root = base / "Task2_CoreFields"
    embedding_root = base / "Task2_Embedding"
    model_path = embedding_root / "models" / "task2_embedding_encoder.keras"
    prototype_summary_path = embedding_root / "prototype_summary.json"
    manifest_path = base / "Task2_Training" / "split_manifest.jsonl"
    diagnostics_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else (embedding_root / "diagnostics")
    diagnostics_dir.mkdir(parents=True, exist_ok=True)

    global_stats = json.loads((embedding_root / "global_stats.json").read_text(encoding="utf-8"))
    prototype_summary = json.loads(prototype_summary_path.read_text(encoding="utf-8"))
    if args.user_id not in prototype_summary:
        raise SystemExit(f"Prototype not found for user {args.user_id}")

    user_records = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    user_record = next((r for r in user_records if r.get("user_id") == args.user_id and r.get("sample_id") == args.sample_id and r.get("sample_label") == "genuine"), None)
    if user_record is None:
        raise SystemExit(f"Genuine sample {args.sample_id} not found for user {args.user_id}")

    encoder = load_encoder(model_path)
    centroid_map = {
        user: np.asarray(payload["centroid"], dtype=np.float32)
        for user, payload in prototype_summary.items()
        if "centroid" in payload
    }

    sample_path = sample_path_from_manifest(user_record, core_root)
    core_matrix = np.load(sample_path, allow_pickle=False).astype(np.float32)
    tensor = preprocess_core_matrix(core_matrix, target_frequency=100, target_length=400, global_stats=global_stats)
    embedding = encoder.predict(np.expand_dims(tensor, axis=0), verbose=0)[0].astype(np.float32)

    ranking = []
    for user, centroid in centroid_map.items():
        distance = float(np.linalg.norm(embedding - centroid))
        ranking.append({"user_id": user, "distance_to_centroid": distance})
    ranking.sort(key=lambda item: item["distance_to_centroid"])
    top_k = ranking[: args.top_k]
    own_rank = next((index + 1 for index, item in enumerate(ranking) if item["user_id"] == args.user_id), None)
    own_distance = next(item["distance_to_centroid"] for item in ranking if item["user_id"] == args.user_id)

    result = {
        "user_id": args.user_id,
        "sample_id": args.sample_id,
        "own_user_rank": own_rank,
        "own_distance_to_centroid": own_distance,
        "top_k_neighbors": top_k,
    }

    report_path = diagnostics_dir / f"{args.user_id.lower()}_neighbors.json"
    report_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    # Plot 1: nearest centroids bar chart
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar([item["user_id"] for item in top_k], [item["distance_to_centroid"] for item in top_k], color="#4C78A8")
    ax.axhline(own_distance, color="black", linestyle="--", linewidth=1.2, label=f"own distance = {own_distance:.3f}")
    ax.set_title(f"{args.user_id} genuine sample vs nearest user centroids")
    ax.set_ylabel("L2 distance to centroid")
    ax.legend(loc="best")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    neighbors_plot = diagnostics_dir / f"{args.user_id.lower()}_nearest_centroids.png"
    fig.savefig(neighbors_plot, dpi=160)
    plt.close(fig)

    # Plot 2: PCA of own centroid + nearest neighbors + own embedding
    pca_users = [item["user_id"] for item in top_k[: min(len(top_k), 5)]] + [args.user_id]
    pca_vectors = [centroid_map[user] for user in pca_users]
    pca_vectors.append(embedding)
    pca_labels = [f"centroid_{user}" for user in pca_users] + [f"embed_{args.user_id}"]

    coords = PCA(n_components=2, random_state=42).fit_transform(np.vstack(pca_vectors))
    fig, ax = plt.subplots(figsize=(8.5, 7))
    for label, (x_coord, y_coord) in zip(pca_labels, coords):
        if label == f"embed_{args.user_id}":
            ax.scatter(x_coord, y_coord, s=160, marker="*", color="black", label=label)
        else:
            ax.scatter(x_coord, y_coord, s=110, alpha=0.85, label=label)
            ax.text(x_coord + 0.01, y_coord + 0.01, label.replace("centroid_", ""), fontsize=9)
    ax.set_title(f"{args.user_id} genuine sample vs nearest centroids (PCA)")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    pca_plot = diagnostics_dir / f"{args.user_id.lower()}_nearest_centroids_pca.png"
    fig.savefig(pca_plot, dpi=160)
    plt.close(fig)

    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps({"report": str(report_path), "neighbors_plot": str(neighbors_plot), "pca_plot": str(pca_plot)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())