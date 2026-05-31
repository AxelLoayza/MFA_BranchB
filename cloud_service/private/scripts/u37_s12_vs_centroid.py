from __future__ import annotations

import json
import tempfile
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

try:
    import tensorflow as tf
except Exception:  # pragma: no cover - optional fallback for environments without TF
    tf = None

from mini_user_inference import preprocess_core_matrix, workspace_root_from_script


USER_ID = "U37"
SAMPLE_ID = "U37S12"


def load_signature(path: Path) -> np.ndarray:
    lines = path.read_text(encoding="utf-8").splitlines()
    n_points = int(lines[0].strip())
    data = np.array([[float(value) for value in line.split()] for line in lines[1 : n_points + 1]], dtype=np.float32)
    return data


def load_encoder(model_path: Path):
    if tf is None:
        raise RuntimeError("TensorFlow is not available")
    from tensorflow.keras import layers, models

    def build_encoder() -> object:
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
        return models.Model(inputs=inputs, outputs=outputs, name="signature_encoder")

    encoder = build_encoder()
    with zipfile.ZipFile(str(model_path), "r") as archive:
        extracted = None
        for member in archive.namelist():
            if member.endswith(".weights.h5") or member.endswith(".h5"):
                tmp_dir = Path(tempfile.mkdtemp(prefix="u37_centroid_weights_"))
                archive.extract(member, path=tmp_dir)
                extracted = tmp_dir / member
                break
    if extracted is None:
        raise FileNotFoundError(f"No weights file found inside {model_path}")
    encoder.load_weights(str(extracted))
    return encoder


def pca_2d(data: np.ndarray) -> np.ndarray:
    centered = data - data.mean(axis=0, keepdims=True)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    components = vh[:2]
    return centered @ components.T


def main() -> int:
    workspace_root = workspace_root_from_script(Path(__file__).resolve().parent)
    base = workspace_root / "cloud_service" / "private"
    core_root = base / "Task2_CoreFields"
    embedding_root = base / "Task2_Embedding"
    candidate_root = base / "Task2_Embedding_global_conservative_ft_1e6"
    diagnostics_dir = base / "Task2_Embedding_global_conservative_ft_1e6" / "diagnostics"
    diagnostics_dir.mkdir(parents=True, exist_ok=True)

    model_path = embedding_root / "models" / "task2_embedding_encoder.keras"
    prototype_summary = json.loads((embedding_root / "prototype_summary.json").read_text(encoding="utf-8"))
    global_stats = json.loads((embedding_root / "global_stats.json").read_text(encoding="utf-8"))
    centroid = np.asarray(prototype_summary[USER_ID]["centroid"], dtype=np.float32)
    threshold_sources = [candidate_root / "per_user_thresholds.json", embedding_root / "per_user_thresholds.json"]
    threshold = None
    for threshold_path in threshold_sources:
        if threshold_path.exists():
            payload = json.loads(threshold_path.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and USER_ID in payload:
                threshold = float(payload[USER_ID])
                break
            if isinstance(payload, dict):
                for entry in payload.get("results", []):
                    if isinstance(entry, dict):
                        thresholds = entry.get("thresholds")
                        if isinstance(thresholds, dict) and USER_ID in thresholds:
                            threshold = float(thresholds[USER_ID])
                            break
            if threshold is not None:
                break
    if threshold is None:
        raise KeyError(f"Threshold not found for {USER_ID}")

    encoder = load_encoder(model_path)

    sample_raw_path = base / "Dataset Task2" / f"{SAMPLE_ID}.TXT"
    sample_raw = load_signature(sample_raw_path)
    sample_xy = sample_raw[:, :2]

    sample_npy_path = core_root / USER_ID / f"{SAMPLE_ID}.npy"
    sample_matrix = np.load(sample_npy_path, allow_pickle=False).astype(np.float32)
    sample_tensor = preprocess_core_matrix(sample_matrix, target_frequency=100, target_length=400, global_stats=global_stats)
    sample_embedding = encoder.predict(np.expand_dims(sample_tensor, axis=0), verbose=0)[0].astype(np.float32)
    sample_distance = float(np.linalg.norm(sample_embedding - centroid))

    genuine_embeddings = np.load(embedding_root / "embeddings" / USER_ID / "genuine_embeddings.npy")
    pca_input = np.vstack([genuine_embeddings, centroid[None, :], sample_embedding[None, :]])
    pca_coords = pca_2d(pca_input)
    train_coords = pca_coords[: len(genuine_embeddings)]
    centroid_coord = pca_coords[len(genuine_embeddings)]
    sample_coord = pca_coords[len(genuine_embeddings) + 1]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), constrained_layout=True)

    ax = axes[0]
    t = np.arange(len(sample_xy), dtype=np.float32)
    ax.plot(sample_xy[:, 0], sample_xy[:, 1], color="#1f77b4", linewidth=1.3)
    ax.scatter(sample_xy[:, 0], sample_xy[:, 1], c=t, cmap="viridis", s=10, alpha=0.85)
    ax.set_title(f"{SAMPLE_ID} raw trace")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_aspect("equal", adjustable="box")
    ax.invert_yaxis()
    ax.grid(alpha=0.2)

    ax = axes[1]
    ax.scatter(train_coords[:, 0], train_coords[:, 1], s=28, alpha=0.7, label=f"{USER_ID} genuine train")
    ax.scatter(*centroid_coord, s=220, marker="*", color="#111111", label="centroid")
    ax.scatter(*sample_coord, s=130, marker="o", color="#2E8B57", edgecolor="white", linewidth=1.0, label=f"{SAMPLE_ID}")
    ax.axhline(0, color="none")
    ax.set_title(f"{USER_ID}: sample vs centroid")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.grid(alpha=0.25)
    ax.legend(loc="best")
    ax.text(
        0.02,
        0.02,
        f"distance = {sample_distance:.4f}\nthreshold = {threshold:.4f}\naccept = {'yes' if sample_distance <= threshold else 'no'}",
        transform=ax.transAxes,
        fontsize=9,
        va="bottom",
        ha="left",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.85, "edgecolor": "#cccccc"},
    )

    out_path = diagnostics_dir / "u37s12_vs_centroid.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)

    result = {
        "sample_id": SAMPLE_ID,
        "user_id": USER_ID,
        "distance_to_centroid": sample_distance,
        "threshold": threshold,
        "accept_at_threshold": sample_distance <= threshold,
        "figure": str(out_path),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
