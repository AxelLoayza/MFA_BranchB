"""
TASK2 embedding training pipeline.

This script converts the cleaned TASK2 core-fields export into a triplet-
loss embedding model. It stores per-user embeddings/prototypes so inference
can compare a live signature against the enrolled user profile.

The pipeline is separate from the runtime API and is meant for offline
training / retraining cycles.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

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
from app.ml.embedding_model import TripletEmbeddingModel  # noqa: E402
from task2_training_pipeline import load_core_matrix, load_manifest, sanitize_identifier, infer_task2_metadata, split_indices  # noqa: E402


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SampleEntry:
    user_id: str
    sample_id: str
    sample_index: int | None
    sample_label: str
    output_path: Path
    source_path: Path


def split_entries_by_user(entries: list[SampleEntry], seed: int = 42, train_ratio: float = 0.7, val_ratio: float = 0.15) -> dict[str, list[SampleEntry]]:
    rng = random.Random(seed)
    grouped: dict[str, dict[str, list[SampleEntry]]] = defaultdict(lambda: {"genuine": [], "skilled_forgery": []})

    for entry in entries:
        label_key = entry.sample_label if entry.sample_label in {"genuine", "skilled_forgery"} else "skilled_forgery"
        grouped[entry.user_id][label_key].append(entry)

    splits = {"train": [], "val": [], "test": []}

    for user_id, label_groups in grouped.items():
        for label, user_entries in label_groups.items():
            if not user_entries:
                continue

            user_entries = list(user_entries)
            rng.shuffle(user_entries)

            total = len(user_entries)
            n_train = max(1, int(round(total * train_ratio))) if total >= 3 else max(1, total - 1)
            n_val = max(1, int(round(total * val_ratio))) if total >= 3 else 0
            n_test = max(0, total - n_train - n_val)

            if n_train + n_val + n_test > total:
                n_train = max(1, total - n_val - n_test)

            splits["train"].extend(user_entries[:n_train])
            splits["val"].extend(user_entries[n_train:n_train + n_val])
            splits["test"].extend(user_entries[n_train + n_val:n_train + n_val + n_test])

    for split_name in splits:
        rng.shuffle(splits[split_name])

    return splits


def reserve_holdout_per_user(entries: list[SampleEntry], seed: int = 42, holdout_per_user: int = 5) -> tuple[list[SampleEntry], list[SampleEntry]]:
    """Reserve up to `holdout_per_user` stratified samples per user for final testing.

    Returns a tuple (holdouts, remaining_entries).
    """
    rng = random.Random(seed)
    by_user: dict[str, dict[str, list[SampleEntry]]] = defaultdict(lambda: {"genuine": [], "skilled_forgery": []})
    for entry in entries:
        label_key = entry.sample_label if entry.sample_label in {"genuine", "skilled_forgery"} else "skilled_forgery"
        by_user[entry.user_id][label_key].append(entry)

    holdouts: list[SampleEntry] = []
    for index, (user_id, label_groups) in enumerate(sorted(by_user.items())):
        genuine_entries = list(label_groups["genuine"])
        forgery_entries = list(label_groups["skilled_forgery"])
        if not genuine_entries and not forgery_entries:
            continue

        rng.shuffle(genuine_entries)
        rng.shuffle(forgery_entries)

        if holdout_per_user <= 0:
            continue
        if holdout_per_user == 1:
            target_genuine = 1
            target_forgery = 0
        else:
            target_genuine = holdout_per_user // 2
            target_forgery = holdout_per_user - target_genuine
            if index % 2 == 1:
                target_genuine, target_forgery = target_forgery, target_genuine

        selected: list[SampleEntry] = []
        selected.extend(genuine_entries[: min(target_genuine, len(genuine_entries))])
        selected.extend(forgery_entries[: min(target_forgery, len(forgery_entries))])

        if len(selected) < holdout_per_user:
            remaining_pool = genuine_entries[min(target_genuine, len(genuine_entries)) :] + forgery_entries[min(target_forgery, len(forgery_entries)) :]
            rng.shuffle(remaining_pool)
            selected.extend(remaining_pool[: holdout_per_user - len(selected)])

        holdouts.extend(selected[:holdout_per_user])

    holdout_ids = {h.sample_id for h in holdouts}
    remaining = [e for e in entries if e.sample_id not in holdout_ids]
    return holdouts, remaining


def preprocess_core_matrix(core_matrix: np.ndarray, target_frequency: int, target_length: int, global_stats: dict[str, list[float]]) -> np.ndarray:
    resampled = resample_to_frequency(core_matrix, target_freq=target_frequency)
    smoothed = smooth_coordinates(resampled)
    features = extract_advanced_features(smoothed)
    normalized = features.copy().astype(np.float32, copy=False)

    # Local x/y normalization per sample.
    for index in [0, 1]:
        min_val = float(features[:, index].min())
        max_val = float(features[:, index].max())
        normalized[:, index] = (features[:, index] - min_val) / (max_val - min_val) if max_val > min_val else 0.0

    # Global dynamics normalization learned from the training split.
    for index in [2, 3, 4, 5, 6]:
        mean_val = float(global_stats["mean"][index])
        std_val = float(global_stats["std"][index])
        normalized[:, index] = (features[:, index] - mean_val) / std_val if std_val > 0 else 0.0

    normalized[:, 7] = np.clip(features[:, 7], 0.0, 1.0)
    truncated, _ = intelligent_truncate(normalized, target=target_length)
    padded, _ = apply_padding_with_mask(truncated, target_length=target_length)
    return padded.astype(np.float32, copy=False)


def compute_global_stats(feature_matrices: list[np.ndarray]) -> dict[str, list[float]]:
    sums = np.zeros(8, dtype=np.float64)
    sums_sq = np.zeros(8, dtype=np.float64)
    counts = np.zeros(8, dtype=np.float64)

    for features in feature_matrices:
        valid = np.isfinite(features)
        sums += np.where(valid, features, 0.0).sum(axis=0)
        sums_sq += np.where(valid, features * features, 0.0).sum(axis=0)
        counts += valid.sum(axis=0)

    means = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
    variances = np.divide(sums_sq, counts, out=np.zeros_like(sums_sq), where=counts > 0) - means**2
    variances = np.maximum(variances, 1e-12)
    stds = np.sqrt(variances)

    return {"mean": means.tolist(), "std": stds.tolist(), "count": counts.tolist()}


def build_triplets(entries: list[SampleEntry], tensors: dict[str, np.ndarray], seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    rng = random.Random(seed)
    by_user_label: dict[str, dict[str, list[SampleEntry]]] = defaultdict(lambda: {"genuine": [], "skilled_forgery": []})
    genuine_pool: list[SampleEntry] = []
    for entry in entries:
        by_user_label[entry.user_id][entry.sample_label].append(entry)
        if entry.sample_label == "genuine":
            genuine_pool.append(entry)

    anchors: list[np.ndarray] = []
    positives: list[np.ndarray] = []
    negatives: list[np.ndarray] = []
    labels: list[int] = []
    manifest_rows: list[dict[str, Any]] = []

    for user_id, label_groups in by_user_label.items():
        genuine_entries = label_groups["genuine"]
        if len(genuine_entries) < 2:
            continue

        for anchor_index, anchor_entry in enumerate(genuine_entries):
            positive_candidates = [entry for entry in genuine_entries if entry.sample_id != anchor_entry.sample_id]
            if not positive_candidates:
                continue
            positive_entry = rng.choice(positive_candidates)

            negative_candidates = list(label_groups["skilled_forgery"])
            if not negative_candidates:
                negative_candidates = [entry for entry in genuine_pool if entry.user_id != user_id]
            if not negative_candidates:
                continue
            negative_entry = rng.choice(negative_candidates)

            anchors.append(tensors[anchor_entry.sample_id])
            positives.append(tensors[positive_entry.sample_id])
            negatives.append(tensors[negative_entry.sample_id])
            labels.append(1)
            manifest_rows.append(
                {
                    "user_id": user_id,
                    "anchor": anchor_entry.sample_id,
                    "positive": positive_entry.sample_id,
                    "negative": negative_entry.sample_id,
                    "anchor_label": anchor_entry.sample_label,
                    "positive_label": positive_entry.sample_label,
                    "negative_label": negative_entry.sample_label,
                }
            )

    if not anchors:
        raise ValueError("No triplets could be built from the provided entries")

    return (
        np.asarray(anchors, dtype=np.float32),
        np.asarray(positives, dtype=np.float32),
        np.asarray(negatives, dtype=np.float32),
        np.asarray(labels, dtype=np.int32),
        manifest_rows,
    )


def make_tf_dataset(anchor: np.ndarray, positive: np.ndarray, negative: np.ndarray, batch_size: int, shuffle: bool = True):
    import tensorflow as tf

    dataset = tf.data.Dataset.from_tensor_slices((anchor, positive, negative))
    if shuffle:
        dataset = dataset.shuffle(buffer_size=len(anchor), reshuffle_each_iteration=True)
    dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return dataset


def compute_prototypes(entries: list[SampleEntry], tensors: dict[str, np.ndarray], encoder, output_dir: Path):
    import numpy as np

    embedding_root = output_dir / "embeddings"
    embedding_root.mkdir(parents=True, exist_ok=True)

    by_user: dict[str, list[SampleEntry]] = defaultdict(list)
    for entry in entries:
        if entry.sample_label == "genuine":
            by_user[entry.user_id].append(entry)

    prototype_summary: dict[str, Any] = {}

    for user_id, user_entries in by_user.items():
        if not user_entries:
            continue

        user_embeddings = []
        for entry in user_entries:
            sample = np.expand_dims(tensors[entry.sample_id], axis=0)
            embedding = encoder.predict(sample, verbose=0)[0]
            user_embeddings.append(embedding)

        user_embeddings_array = np.asarray(user_embeddings, dtype=np.float32)
        centroid = user_embeddings_array.mean(axis=0)
        centroid = centroid / (np.linalg.norm(centroid) + 1e-8)

        distances = np.linalg.norm(user_embeddings_array - centroid[None, :], axis=1)
        medoid_index = int(np.argmin(distances))

        user_dir = embedding_root / user_id
        user_dir.mkdir(parents=True, exist_ok=True)
        np.save(user_dir / "genuine_embeddings.npy", user_embeddings_array)
        np.save(user_dir / "centroid.npy", centroid.astype(np.float32))

        prototype = {
            "user_id": user_id,
            "genuine_samples": len(user_entries),
            "embedding_dim": int(centroid.shape[0]),
            "centroid": centroid.tolist(),
            "medoid_index": medoid_index,
            "medoid_sample_id": user_entries[medoid_index].sample_id,
            "mean_distance_to_centroid": float(distances.mean()),
            "std_distance_to_centroid": float(distances.std()),
        }
        with (user_dir / "prototype.json").open("w", encoding="utf-8") as handle:
            json.dump(prototype, handle, ensure_ascii=False, indent=2)

        prototype_summary[user_id] = prototype

    with (output_dir / "prototype_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(prototype_summary, handle, ensure_ascii=False, indent=2)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a triplet embedding model from TASK2 core-fields data.")
    parser.add_argument("--input-dir", required=True, help="Path to Task2 core-fields export")
    parser.add_argument("--output-dir", required=True, help="Destination folder for embedding artifacts")
    parser.add_argument("--epochs", type=int, default=8, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--target-frequency", type=int, default=100, help="Resampling frequency")
    parser.add_argument("--target-length", type=int, default=400, help="Final tensor length")
    parser.add_argument("--embedding-dim", type=int, default=128, help="Embedding dimension")
    parser.add_argument("--margin", type=float, default=0.25, help="Triplet loss margin")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--log-level", default="INFO", help="Logging level")
    parser.add_argument("--progress-interval", type=int, default=10, help="Write epoch progress every N epochs")
    parser.add_argument("--train-user-count", type=int, default=0, help="Number of users to use for training (0 = all)")
    parser.add_argument("--finetune", action="store_true", help="If set, load existing encoder and run head-only finetuning (Phase A)")
    parser.add_argument("--finetune-lr", type=float, default=1e-4, help="Learning rate to use during finetune head-only phase")
    parser.add_argument("--phase-b", action="store_true", help="If set with --finetune, unfreeze lstm_2 for deeper finetuning (Phase B)")
    parser.add_argument("--phase-b-lr", type=float, default=3e-5, help="Learning rate to use during Phase B deeper finetuning")
    parser.add_argument("--phase-b-clipnorm", type=float, default=1.0, help="Gradient clipnorm for Phase B")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    logging.basicConfig(level=getattr(logging, str(args.log_level).upper(), logging.INFO), format="%(asctime)s - %(levelname)s - %(message)s")

    import tensorflow as tf

    input_dir = Path(args.input_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest(input_dir)
    if not manifest:
        raise FileNotFoundError(f"No samples found under {input_dir}")

    entries: list[SampleEntry] = []
    core_matrices: list[np.ndarray] = []
    # Keep manifest order and build tuples for later per-user selection
    all_tuples: list[tuple[SampleEntry, np.ndarray, dict]] = []

    for record in manifest:
        source_path = Path(record.get("output_path") or record.get("source_path"))
        if not source_path.is_absolute():
            source_path = input_dir / source_path

        user_id = str(record.get("user_id") or infer_task2_metadata(source_path)[0])
        sample_id = str(record.get("sample_id") or source_path.stem)
        sample_index = record.get("sample_index")
        sample_label = str(record.get("sample_label") or infer_task2_metadata(source_path)[2])

        entry = SampleEntry(
            user_id=user_id,
            sample_id=sample_id,
            sample_index=int(sample_index) if sample_index is not None else None,
            sample_label=sample_label,
            output_path=source_path,
            source_path=Path(record.get("source_path") or source_path),
        )
        matrix = load_core_matrix(record, input_dir)
        all_tuples.append((entry, matrix, record))

    # Optionally restrict training to a subset of users. If --train-user-count
    # is provided and less than total users, we select that many users for
    # training and move ALL samples of the other users to the holdout set
    # (useful for beta testing with unseen users).
    rng = random.Random(args.seed)
    user_ids = sorted({t[0].user_id for t in all_tuples})
    train_user_count = int(getattr(args, "train_user_count", 0) or 0)

    if train_user_count and 0 < train_user_count < len(user_ids):
        train_user_ids = set(rng.sample(user_ids, train_user_count))
    else:
        train_user_ids = set(user_ids)

    trainable_tuples = [t for t in all_tuples if t[0].user_id in train_user_ids]
    heldout_user_tuples = [t for t in all_tuples if t[0].user_id not in train_user_ids]

    # Build the working manifest/entries/core_matrices for the selected users
    manifest = [t[2] for t in trainable_tuples]
    entries = [t[0] for t in trainable_tuples]
    core_matrices = [t[1] for t in trainable_tuples]

    # Holdout entries initially contain ALL samples of users excluded from training
    holdout_entries: list[SampleEntry] = [t[0] for t in heldout_user_tuples]

    # Reserve five stratified samples per training user as an internal holdout too.
    per_user_holdouts, remaining_entries = reserve_holdout_per_user(entries, seed=args.seed, holdout_per_user=5)
    # Merge per-user holdouts with the held-out users' full samples
    holdout_entries.extend(per_user_holdouts)

    split_entries = split_entries_by_user(remaining_entries, seed=args.seed)

    # Compute normalization statistics from the training split only.
    train_feature_matrices: list[np.ndarray] = []
    train_tensors: dict[str, np.ndarray] = {}
    train_entry_lookup = {entry.sample_id: entry for entry in split_entries["train"]}

    for entry in split_entries["train"]:
        record = next(record for record in manifest if record.get("sample_id") == entry.sample_id)
        core_matrix = load_core_matrix(record, input_dir)
        resampled = resample_to_frequency(core_matrix, target_freq=args.target_frequency)
        smoothed = smooth_coordinates(resampled)
        features = extract_advanced_features(smoothed)
        train_feature_matrices.append(features)

    global_stats = compute_global_stats(train_feature_matrices)
    with (output_dir / "global_stats.json").open("w", encoding="utf-8") as handle:
        json.dump(global_stats, handle, ensure_ascii=False, indent=2)

    # Preprocess every sample into a fixed-size tensor (including holdouts and training users).
    for record, core_matrix in zip(manifest, core_matrices):
        sample_id = str(record.get("sample_id"))
        tensor = preprocess_core_matrix(core_matrix, args.target_frequency, args.target_length, global_stats)
        train_tensors[sample_id] = tensor.astype(np.float32, copy=False)

    # Also preprocess held-out users' samples into tensors and include them in holdout saving.
    for entry in heldout_user_tuples:
        sample_id = entry[0].sample_id
        # `entry[1]` is the core_matrix for heldout users
        tensor = preprocess_core_matrix(entry[1], args.target_frequency, args.target_length, global_stats)
        train_tensors[sample_id] = tensor.astype(np.float32, copy=False)

    # Persist holdout tensors and a small manifest for final testing verification.
    holdout_dir = output_dir / "holdout"
    holdout_dir.mkdir(parents=True, exist_ok=True)
    holdout_summary: dict[str, Any] = {}
    for entry in holdout_entries:
        sid = entry.sample_id
        if sid not in train_tensors:
            # Try to find the core matrix for this sample in all_tuples
            found = next((t for t in all_tuples if t[0].sample_id == sid), None)
            if found:
                tensor = preprocess_core_matrix(found[1], args.target_frequency, args.target_length, global_stats)
                train_tensors[sid] = tensor.astype(np.float32, copy=False)

        np.save(holdout_dir / f"{sid}.npy", train_tensors[sid])
        holdout_summary[sid] = {
            "user_id": entry.user_id,
            "sample_label": entry.sample_label,
            "source": str(entry.source_path),
        }
    with (holdout_dir / "holdout_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(holdout_summary, handle, ensure_ascii=False, indent=2)

    train_anchor, train_positive, train_negative, _, train_manifest = build_triplets(split_entries["train"], train_tensors, seed=args.seed)
    val_anchor, val_positive, val_negative, _, val_manifest = build_triplets(split_entries["val"], train_tensors, seed=args.seed + 1) if split_entries["val"] else (None, None, None, None, [])

    train_ds = make_tf_dataset(train_anchor, train_positive, train_negative, batch_size=args.batch_size, shuffle=True)
    val_ds = make_tf_dataset(val_anchor, val_positive, val_negative, batch_size=args.batch_size, shuffle=False) if val_anchor is not None else None

    # Prepare model: normal training or finetune (Phase A head-only / Phase B deeper fine-tuning)
    encoder_path = output_dir / "models" / "task2_embedding_encoder.keras"
    if getattr(args, "finetune", False):
        if encoder_path.exists():
            logger.info("Finetune requested: loading existing encoder from %s", encoder_path)
            # Enable unsafe deserialization for Lambda layers (local trusted artifact)
            try:
                from tensorflow import keras as _keras

                _keras.config.enable_unsafe_deserialization()
            except Exception:
                logger.warning("Could not enable unsafe deserialization; attempting to load encoder anyway")

            # Rebuild encoder architecture and attempt to load weights from the saved .keras directory.
            # This avoids Lambda deserialization problems by only restoring variables.
            try:
                model = TripletEmbeddingModel(
                    input_shape=(args.target_length, 8),
                    embedding_dim=args.embedding_dim,
                    margin=args.margin,
                )
                model.build_encoder()
                try:
                    model.encoder.load_weights(str(encoder_path))
                    logger.info("Loaded encoder weights from %s", encoder_path)
                except Exception:
                    logger.warning("Could not load weights directly from %s; falling back to full model load", encoder_path)
                    model = TripletEmbeddingModel(
                        input_shape=(args.target_length, 8),
                        embedding_dim=args.embedding_dim,
                        margin=args.margin,
                        model_path=str(encoder_path),
                    )
            except Exception:
                logger.exception("Failed to restore encoder for finetune; training from scratch")
                model = TripletEmbeddingModel(
                    input_shape=(args.target_length, 8),
                    embedding_dim=args.embedding_dim,
                    margin=args.margin,
                )
            # Freeze recurrent layers (LSTM) to train only the head/dense layers, unless Phase B is requested.
            try:
                phase_b = bool(getattr(args, "phase_b", False))
                for layer in model.encoder.layers:
                    if "lstm" in layer.name:
                        layer.trainable = phase_b and layer.name == "lstm_2"
                if phase_b:
                    logger.info("Phase B requested: unfreezing lstm_2 and keeping lstm_1 frozen")
                else:
                    logger.info("Phase A requested: freezing recurrent layers for head-only finetuning")
                # Ensure dense/embedding layers remain trainable
                for layer in model.encoder.layers:
                    if "dense" in layer.name or "embedding" in layer.name:
                        layer.trainable = True
            except Exception:
                logger.exception("Failed to set layer trainable flags for finetune; proceeding with defaults")
            # Rebuild trainer to pick up trainable variables and set finetune LR
            try:
                from tensorflow import keras as _keras
                if bool(getattr(args, "phase_b", False)):
                    optimizer = _keras.optimizers.Adam(
                        learning_rate=float(getattr(args, "phase_b_lr", 3e-5)),
                        clipnorm=float(getattr(args, "phase_b_clipnorm", 1.0)),
                    )
                else:
                    optimizer = _keras.optimizers.Adam(learning_rate=float(getattr(args, "finetune_lr", 1e-4)))
            except Exception:
                optimizer = None
                logger.exception("Unable to construct finetune optimizer; falling back to default")
            model.build_trainer(optimizer=optimizer)
        else:
            logger.warning("Finetune requested but encoder not found at %s; training from scratch", encoder_path)
            model = TripletEmbeddingModel(
                input_shape=(args.target_length, 8),
                embedding_dim=args.embedding_dim,
                margin=args.margin,
            )
    else:
        model = TripletEmbeddingModel(
            input_shape=(args.target_length, 8),
            embedding_dim=args.embedding_dim,
            margin=args.margin,
        )

    # Add per-user monitoring callback to record per-epoch user-level metrics on the validation triplets.
    class PerUserMonitor:
        def __init__(self, tensors: dict[str, np.ndarray], val_manifest: list[dict[str, Any]], output_dir: Path, margin: float):
            from tensorflow import keras  # lazy import
            self.tensors = tensors
            self.val_manifest = val_manifest or []
            self.output_dir = output_dir
            self.margin = margin

        def on_epoch_end(self, epoch, logs=None):
            import numpy as _np
            from tensorflow import keras as _keras

            if not self.val_manifest:
                return

            encoder = model.encoder
            by_user = defaultdict(lambda: {"correct": 0, "total": 0, "an": [], "ap": []})

            for row in self.val_manifest:
                a_id = row["anchor"]
                p_id = row["positive"]
                n_id = row["negative"]
                a = _np.expand_dims(self.tensors[a_id], axis=0)
                p = _np.expand_dims(self.tensors[p_id], axis=0)
                n = _np.expand_dims(self.tensors[n_id], axis=0)
                a_e = encoder.predict(a, verbose=0)[0]
                p_e = encoder.predict(p, verbose=0)[0]
                n_e = encoder.predict(n, verbose=0)[0]
                ap = float(_np.sum((a_e - p_e) ** 2))
                an = float(_np.sum((a_e - n_e) ** 2))
                user = row.get("user_id")
                by_user[user]["total"] += 1
                by_user[user]["an"].append(an)
                by_user[user]["ap"].append(ap)
                if an > ap + self.margin:
                    by_user[user]["correct"] += 1

            summary = {}
            for user, stats in by_user.items():
                total = stats["total"]
                acc = stats["correct"] / total if total > 0 else None
                summary[user] = {
                    "accuracy": acc,
                    "total": int(total),
                    "mean_an": float(_np.mean(stats["an"])) if stats["an"] else None,
                    "mean_ap": float(_np.mean(stats["ap"])) if stats["ap"] else None,
                }

            out_file = self.output_dir / "per_user_history.json"
            existing = {}
            if out_file.exists():
                try:
                    with out_file.open("r", encoding="utf-8") as fh:
                        existing = json.load(fh)
                except Exception:
                    existing = {}

            existing[str(epoch)] = summary
            with out_file.open("w", encoding="utf-8") as fh:
                json.dump(existing, fh, ensure_ascii=False, indent=2)

    per_user_cb = PerUserMonitor(train_tensors, val_manifest, output_dir, args.margin)
    # Use a Keras LambdaCallback to call our monitor at epoch end (safe and compatible).
    from tensorflow.keras import callbacks as _callbacks

    def _on_epoch_end(epoch, logs=None):
        # call monitor every epoch; monitor decides what to record
        try:
            per_user_cb.on_epoch_end(epoch, logs)
        except Exception:
            pass

    keras_callbacks = [_callbacks.LambdaCallback(on_epoch_end=_on_epoch_end)]

    # Progress logger callback: writes a small line to epoch_progress.log every N epochs
    progress_interval = int(getattr(args, "progress_interval", 10))
    progress_file = output_dir / "epoch_progress.log"

    def _on_epoch_progress(epoch, logs=None):
        if (epoch + 1) % progress_interval == 0 or epoch == 0:
            try:
                with progress_file.open("a", encoding="utf-8") as fh:
                    fh.write(f"epoch={epoch+1}\n")
            except Exception:
                pass

    keras_callbacks.append(_callbacks.LambdaCallback(on_epoch_end=_on_epoch_progress))

    history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=keras_callbacks)

    encoder_path = output_dir / "models" / "task2_embedding_encoder.keras"
    model.save_encoder(str(encoder_path))

    # Compute prototypes using only train+val (exclude test and holdout samples).
    compute_prototypes(split_entries["train"] + split_entries["val"], train_tensors, model.encoder, output_dir)

    train_summary = {
        "samples": int(len(entries) + len(holdout_entries)),
        "users": int(len({entry.user_id for entry in entries})),
        "holdout_samples": int(len(holdout_entries)),
        "train_triplets": int(len(train_anchor)),
        "val_triplets": int(0 if val_anchor is None else len(val_anchor)),
        "tensor_shape": [args.target_length, 8],
        "target_frequency": args.target_frequency,
        "target_length": args.target_length,
        "embedding_dim": args.embedding_dim,
        "margin": args.margin,
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(train_summary, handle, ensure_ascii=False, indent=2)

    history_dict = history.history
    with (output_dir / "training_history.json").open("w", encoding="utf-8") as handle:
        json.dump(history_dict, handle, ensure_ascii=False, indent=2)

    logger.info("TASK2 embedding training completed")
    logger.info("  input:  %s", input_dir)
    logger.info("  output: %s", output_dir)
    logger.info("  encoder: %s", encoder_path)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())