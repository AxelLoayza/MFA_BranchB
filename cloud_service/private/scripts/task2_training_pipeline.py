"""
TASK2 training pipeline.

This script is separate from the runtime API flow. It consumes the cleaned
TASK2 core-fields export produced by `task2_core_fields_pipeline.py`, builds
the 8-feature tensors with the same preprocessing primitives used by the
cloud service, saves the resulting train/val/test arrays, and optionally
fits the lightweight LSTM model.

Input layout expected:

    input_dir/
        manifest.jsonl
        summary.json
        <user_id>/
            <sample_id>.npy

Output layout:

    output_dir/
        X_train.npy, y_train.npy
        X_val.npy, y_val.npy
        X_test.npy, y_test.npy
        global_stats.json
        split_manifest.jsonl
        models/task2_lstm.h5   (if --fit is used and TensorFlow is available)
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR = SCRIPT_DIR.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from app.preprocessing import (  # noqa: E402
    apply_padding_with_mask,
    extract_advanced_features,
    intelligent_truncate,
    normalize_features,
    resample_to_frequency,
    smooth_coordinates,
)


logger = logging.getLogger(__name__)


TASK2_SAMPLE_PATTERN = re.compile(r"^(?P<user>U\d+)S(?P<sample>\d+)$", re.IGNORECASE)


@dataclass(frozen=True)
class SampleRecord:
    user_id: str
    sample_id: str
    sample_index: int | None
    sample_label: str
    source_path: Path
    output_path: Path


def infer_task2_metadata(path: Path) -> tuple[str, int | None, str]:
    match = TASK2_SAMPLE_PATTERN.match(path.stem)
    if not match:
        return sanitize_identifier(path.parent.name or "unlabeled"), None, "unlabeled"

    user_id = match.group("user").upper()
    sample_index = int(match.group("sample"))
    if 1 <= sample_index <= 20:
        sample_label = "genuine"
    elif 21 <= sample_index <= 40:
        sample_label = "skilled_forgery"
    else:
        sample_label = "unknown"
    return user_id, sample_index, sample_label


def sanitize_identifier(value: str, fallback: str = "sample") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    cleaned = cleaned.strip("._-")
    return cleaned or fallback


def load_manifest(input_dir: Path) -> list[dict[str, Any]]:
    manifest_path = input_dir / "manifest.jsonl"
    records: list[dict[str, Any]] = []

    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                records.append(json.loads(line))
        return records

    for sample_path in sorted(input_dir.rglob("*.npy")):
        if sample_path.name.endswith(".npy"):
            user_id, sample_index, sample_label = infer_task2_metadata(sample_path)
            records.append(
                {
                    "user_id": user_id,
                    "sample_id": sample_path.stem,
                    "sample_index": sample_index,
                    "sample_label": sample_label,
                    "source_path": str(sample_path),
                    "output_path": str(sample_path),
                }
            )

    return records


def load_core_matrix(entry: dict[str, Any], input_dir: Path) -> np.ndarray:
    output_path = Path(entry.get("output_path") or entry.get("source_path") or "")
    if not output_path.is_absolute():
        output_path = input_dir / output_path

    if not output_path.exists():
        raise FileNotFoundError(f"Sample file not found: {output_path}")

    matrix = np.load(output_path, allow_pickle=False)
    if matrix.ndim != 2 or matrix.shape[1] < 4:
        raise ValueError(f"Expected a 2D core-fields matrix with at least 4 columns, got {matrix.shape}")

    return np.asarray(matrix[:, :4], dtype=np.float32)


def compute_global_stats(feature_matrices: list[np.ndarray]) -> dict[str, list[float]]:
    if not feature_matrices:
        raise ValueError("No feature matrices were provided")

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

    return {
        "mean": means.tolist(),
        "std": stds.tolist(),
        "count": counts.tolist(),
    }


def normalize_with_global_stats(features: np.ndarray, global_stats: dict[str, list[float]]) -> np.ndarray:
    normalized = features.copy().astype(np.float32, copy=False)

    # x, y stay local per sample.
    for index in [0, 1]:
        min_val = float(features[:, index].min())
        max_val = float(features[:, index].max())
        if max_val > min_val:
            normalized[:, index] = (features[:, index] - min_val) / (max_val - min_val)
        else:
            normalized[:, index] = 0.0

    for index in [2, 3, 4, 5, 6]:
        mean_val = float(global_stats["mean"][index])
        std_val = float(global_stats["std"][index])
        if std_val > 0:
            normalized[:, index] = (features[:, index] - mean_val) / std_val
        else:
            normalized[:, index] = 0.0

    # pressure remains local and already lives in [0, 1]
    normalized[:, 7] = np.clip(features[:, 7], 0.0, 1.0)

    return normalized


def preprocess_core_sample(core_matrix: np.ndarray, global_stats: dict[str, list[float]], target_frequency: int, target_length: int) -> tuple[np.ndarray, np.ndarray]:
    resampled = resample_to_frequency(core_matrix, target_freq=target_frequency)
    smoothed = smooth_coordinates(resampled)
    features = extract_advanced_features(smoothed)
    normalized = normalize_with_global_stats(features, global_stats)
    truncated, _ = intelligent_truncate(normalized, target=target_length)
    padded, mask = apply_padding_with_mask(truncated, target_length=target_length)
    return padded.astype(np.float32, copy=False), mask.astype(np.float32, copy=False)


def split_indices(y: np.ndarray, seed: int = 42, val_ratio: float = 0.15, test_ratio: float = 0.15) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    indices = np.arange(len(y))

    train_indices: list[int] = []
    val_indices: list[int] = []
    test_indices: list[int] = []

    for label in np.unique(y):
        label_indices = indices[y == label]
        rng.shuffle(label_indices)

        n_total = len(label_indices)
        n_test = max(1, int(round(n_total * test_ratio))) if n_total >= 3 else 0
        n_val = max(1, int(round(n_total * val_ratio))) if n_total - n_test >= 3 else 0
        n_train = max(0, n_total - n_val - n_test)

        test_indices.extend(label_indices[:n_test].tolist())
        val_indices.extend(label_indices[n_test:n_test + n_val].tolist())
        train_indices.extend(label_indices[n_test + n_val:n_test + n_val + n_train].tolist())

    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    rng.shuffle(test_indices)

    return np.asarray(train_indices, dtype=int), np.asarray(val_indices, dtype=int), np.asarray(test_indices, dtype=int)


def save_split(output_dir: Path, name: str, X: np.ndarray, y: np.ndarray) -> None:
    np.save(output_dir / f"X_{name}.npy", X)
    np.save(output_dir / f"y_{name}.npy", y)


def save_split_manifest(output_dir: Path, records: list[dict[str, Any]], train_idx: np.ndarray, val_idx: np.ndarray, test_idx: np.ndarray) -> None:
    split_manifest_path = output_dir / "split_manifest.jsonl"
    index_to_split = {int(i): "train" for i in train_idx}
    index_to_split.update({int(i): "val" for i in val_idx})
    index_to_split.update({int(i): "test" for i in test_idx})

    with split_manifest_path.open("w", encoding="utf-8") as handle:
        for index, record in enumerate(records):
            payload = dict(record)
            payload["split"] = index_to_split.get(index, "ignored")
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build TASK2 training tensors and optionally fit the LSTM model.")
    parser.add_argument("--input-dir", required=True, help="Path to Task2 core-fields export")
    parser.add_argument("--output-dir", required=True, help="Destination folder for training artifacts")
    parser.add_argument("--epochs", type=int, default=10, help="Epochs when --fit is enabled")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size when --fit is enabled")
    parser.add_argument("--validation-split", type=float, default=0.2, help="Validation split used by the optional fit step")
    parser.add_argument("--target-frequency", type=int, default=100, help="Resampling frequency")
    parser.add_argument("--target-length", type=int, default=400, help="Final tensor length")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for splitting")
    parser.add_argument("--fit", action="store_true", help="Train and save the LSTM model after preparing the tensors")
    parser.add_argument("--model-name", default="task2_lstm.h5", help="Output model file name when --fit is used")
    parser.add_argument("--log-level", default="INFO", help="Logging level")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    logging.basicConfig(level=getattr(logging, str(args.log_level).upper(), logging.INFO), format="%(asctime)s - %(levelname)s - %(message)s")

    input_dir = Path(args.input_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    records = load_manifest(input_dir)
    if not records:
        raise FileNotFoundError(f"No samples found under {input_dir}")

    core_matrices: list[np.ndarray] = []
    sample_labels: list[int] = []

    for record in records:
        core_matrix = load_core_matrix(record, input_dir)
        core_matrices.append(core_matrix)
        sample_labels.append(1 if str(record.get("sample_label")) == "genuine" else 0)

    # First pass to capture the raw advanced-feature distribution.
    advanced_features: list[np.ndarray] = []
    for core_matrix in core_matrices:
        resampled = resample_to_frequency(core_matrix, target_freq=args.target_frequency)
        smoothed = smooth_coordinates(resampled)
        advanced_features.append(extract_advanced_features(smoothed))

    global_stats = compute_global_stats(advanced_features)
    with (output_dir / "global_stats.json").open("w", encoding="utf-8") as handle:
        json.dump(global_stats, handle, ensure_ascii=False, indent=2)

    X_list: list[np.ndarray] = []
    y_list: list[int] = []

    for features, label in zip(advanced_features, sample_labels):
        normalized = normalize_with_global_stats(features, global_stats)
        truncated, _ = intelligent_truncate(normalized, target=args.target_length)
        padded, _ = apply_padding_with_mask(truncated, target_length=args.target_length)
        X_list.append(padded.astype(np.float32, copy=False))
        y_list.append(label)

    X = np.asarray(X_list, dtype=np.float32)
    y = np.asarray(y_list, dtype=np.float32)

    train_idx, val_idx, test_idx = split_indices(y, seed=args.seed)

    save_split(output_dir, "train", X[train_idx], y[train_idx])
    save_split(output_dir, "val", X[val_idx], y[val_idx])
    save_split(output_dir, "test", X[test_idx], y[test_idx])
    save_split_manifest(output_dir, records, train_idx, val_idx, test_idx)

    summary = {
        "samples": int(len(records)),
        "genuine": int(np.sum(y == 1)),
        "skilled_forgery": int(np.sum(y == 0)),
        "train_samples": int(len(train_idx)),
        "val_samples": int(len(val_idx)),
        "test_samples": int(len(test_idx)),
        "tensor_shape": [int(dim) for dim in X.shape[1:]],
        "target_frequency": args.target_frequency,
        "target_length": args.target_length,
    }

    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    logger.info("TASK2 training tensors prepared")
    logger.info("  input:  %s", input_dir)
    logger.info("  output: %s", output_dir)
    logger.info("  X shape: %s", X.shape)

    if args.fit:
        try:
            from app.ml.lstm_model import LSTMBiometricModel  # noqa: E402
        except Exception as exc:  # pragma: no cover - TensorFlow may be missing locally
            logger.warning("Skipping training because the LSTM model is unavailable: %s", exc)
            return 0

        model = LSTMBiometricModel(input_shape=(args.target_length, 8))
        history = model.train(
            X[train_idx],
            y[train_idx],
            epochs=args.epochs,
            batch_size=args.batch_size,
            validation_split=args.validation_split,
            verbose=1,
        )

        models_dir = output_dir / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        model_path = models_dir / args.model_name
        model.save_model(str(model_path))

        with (output_dir / "training_history.json").open("w", encoding="utf-8") as handle:
            json.dump(history, handle, ensure_ascii=False, indent=2)

        logger.info("Model trained and saved to %s", model_path)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())