from __future__ import annotations

import argparse
import json
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Dict

import numpy as np

WORKSPACE = Path.cwd()
BASE = WORKSPACE / "cloud_service" / "private"
DATASET = BASE / "Dataset Task2"

SRC_DIR = BASE / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from app.preprocessing import (
    resample_to_frequency,
    smooth_coordinates,
    extract_advanced_features,
    resample_xy_trajectory,
    intelligent_truncate,
    normalize_features,
)


def load_sample(sample_id: str) -> np.ndarray:
    path = DATASET / f"{sample_id}.TXT"
    if not path.exists():
        raise FileNotFoundError(path)
    data = np.loadtxt(path, skiprows=1)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    return data.astype(float)


def make_variants_all(data: np.ndarray, target_points: int = 400, norm_mode: str = "balanced") -> Dict[str, np.ndarray]:
    resampled = resample_to_frequency(data, target_freq=100)
    smoothed = smooth_coordinates(resampled)
    features = extract_advanced_features(smoothed)
    features_norm = normalize_features(features, mode=norm_mode)

    if len(features_norm) > target_points:
        truncated, _ = intelligent_truncate(features_norm, target=target_points)
        all_a = truncated
    else:
        all_a = features_norm
    # resample each column jointly to target_points
    if all_a.shape[0] != target_points:
        orig_idx = np.linspace(0.0, 1.0, all_a.shape[0])
        tgt_idx = np.linspace(0.0, 1.0, target_points)
        all_res = np.zeros((target_points, all_a.shape[1]), dtype=float)
        for c in range(all_a.shape[1]):
            all_res[:, c] = np.interp(tgt_idx, orig_idx, all_a[:, c])
    else:
        all_res = all_a

    # preserve tail variant
    if len(features_norm) > target_points:
        tail = features_norm[-target_points:, :]
    else:
        tail = features_norm
    if tail.shape[0] != target_points:
        orig_idx = np.linspace(0.0, 1.0, tail.shape[0])
        tgt_idx = np.linspace(0.0, 1.0, target_points)
        tail_res = np.zeros((target_points, tail.shape[1]), dtype=float)
        for c in range(tail.shape[1]):
            tail_res[:, c] = np.interp(tgt_idx, orig_idx, tail[:, c])
    else:
        tail_res = tail

    return {"intelligent": all_res.astype(np.float32), "preserve_tail": tail_res.astype(np.float32)}


def load_encoder(model_path: Path) -> object:
    import tensorflow as tf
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
                tmp_dir = Path(tempfile.mkdtemp(prefix="task2_inference_weights_"))
                archive.extract(member, path=tmp_dir)
                extracted = tmp_dir / member
                break

    if extracted is None:
        raise FileNotFoundError(f"No weights file found inside {model_path}")

    encoder.load_weights(str(extracted))
    return encoder


def load_user_threshold(threshold_path: Path | None, user_id: str, fallback: float) -> tuple[float, dict | None]:
    if threshold_path is None or not threshold_path.exists():
        return float(fallback), None

    payload = json.loads(threshold_path.read_text(encoding="utf-8"))
    chosen = payload.get("chosen") if isinstance(payload, dict) else None

    if isinstance(payload, dict) and user_id in payload:
        user_payload = payload[user_id]
        if isinstance(user_payload, dict):
            value = user_payload.get("threshold")
            if value is not None:
                return float(value), user_payload

    if isinstance(chosen, dict):
        thresholds = chosen.get("thresholds")
        if isinstance(thresholds, dict) and user_id in thresholds:
            return float(thresholds[user_id]), chosen

    return float(fallback), None


def load_group_threshold(group_threshold_path: Path | None, user_group: str, fallback: float) -> tuple[float, dict | None]:
    if group_threshold_path is None or not group_threshold_path.exists():
        return float(fallback), None

    payload = json.loads(group_threshold_path.read_text(encoding="utf-8"))
    groups = payload.get("groups") if isinstance(payload, dict) else None
    if isinstance(groups, dict) and user_group in groups:
        group_payload = groups[user_group]
        if isinstance(group_payload, dict):
            best_threshold = group_payload.get("best_threshold")
            if isinstance(best_threshold, dict):
                value = best_threshold.get("threshold")
                if value is not None:
                    return float(value), group_payload
    return float(fallback), None


def analyze_user_embeddings(user_id: str, encoder, target_points: int = 400, out_dir: Path | None = None, threshold: float = 0.5656570045080915, threshold_mode: str = "user", per_user_thresholds: Path | None = None, group_thresholds: Path | None = None) -> dict:
    enrollment_ids = [f"{user_id}S{i}" for i in range(1, 11)]
    test_ids = [f"{user_id}S{i}" for i in range(11, 21)]
    forgery_ids = [f"{user_id}S{i}" for i in range(21, 41)]

    enrollment = {sid: load_sample(sid) for sid in enrollment_ids if (DATASET / f"{sid}.TXT").exists()}
    test = {sid: load_sample(sid) for sid in test_ids if (DATASET / f"{sid}.TXT").exists()}
    forgeries = {sid: load_sample(sid) for sid in forgery_ids if (DATASET / f"{sid}.TXT").exists()}

    if not enrollment:
        return {"user_id": user_id, "valid": False}

    results = {"user_id": user_id, "variants": {}}

    for variant in ("intelligent", "preserve_tail"):
        # compute enrollment embeddings
        enroll_tensors = []
        for sid, sample in enrollment.items():
            vars_all = make_variants_all(sample, target_points=target_points)
            enroll_tensors.append(vars_all[variant])
        enroll_batch = np.asarray(enroll_tensors, dtype=np.float32)
        enroll_embeddings = encoder.predict(enroll_batch, verbose=0)
        centroid = enroll_embeddings.mean(axis=0)
        centroid = centroid / (np.linalg.norm(centroid) + 1e-8)

        # save enroll embeddings and centroid
        if out_dir is not None:
            emb_dir = out_dir / "embeddings" / user_id
            emb_dir.mkdir(parents=True, exist_ok=True)
            np.save(emb_dir / f"genuine_embeddings_{variant}.npy", enroll_embeddings)
            np.save(emb_dir / f"centroid_{variant}.npy", centroid.astype(np.float32))

        # evaluate test genuines
        test_rows = []
        for sid, sample in test.items():
            vars_all = make_variants_all(sample, target_points=target_points)
            tensor = np.expand_dims(vars_all[variant], axis=0).astype(np.float32)
            emb = encoder.predict(tensor, verbose=0)[0]
            dist = float(np.linalg.norm(emb - centroid))
            test_rows.append({"sample_id": sid, "distance": dist})

        # evaluate forgeries
        forg_rows = []
        for sid, sample in forgeries.items():
            vars_all = make_variants_all(sample, target_points=target_points)
            tensor = np.expand_dims(vars_all[variant], axis=0).astype(np.float32)
            emb = encoder.predict(tensor, verbose=0)[0]
            dist = float(np.linalg.norm(emb - centroid))
            forg_rows.append({"sample_id": sid, "distance": dist})

        # resolve threshold (simple: per-user override if present)
        per_user_path = Path(per_user_thresholds) if per_user_thresholds is not None else None
        user_thresh, _ = load_user_threshold(per_user_path, user_id, threshold)
        # note: group-level logic omitted for brevity; use user_thresh for now

        frr = float(sum(1 for r in test_rows if r["distance"] > user_thresh) / len(test_rows)) if test_rows else None
        far = float(sum(1 for r in forg_rows if r["distance"] <= user_thresh) / len(forg_rows)) if forg_rows else None

        results["variants"][variant] = {
            "centroid": centroid.tolist(),
            "n_enroll": int(len(enrollment)),
            "n_test": int(len(test)),
            "n_forgeries": int(len(forgeries)),
            "per_sample_test": test_rows,
            "per_sample_forgeries": forg_rows,
            "threshold_used": user_thresh,
            "frr": frr,
            "far": far,
        }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        out_json = out_dir / f"{user_id}_truncation_embedding_eval.json"
        out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--users", nargs="+", required=True)
    parser.add_argument("--target-points", type=int, default=400)
    parser.add_argument("--out-dir", default=str(BASE / "truncation_embedding_eval"))
    parser.add_argument("--per-user-thresholds", default=None)
    parser.add_argument("--threshold", type=float, default=0.5656570045080915)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    embedding_root = BASE / "Task2_Embedding"
    model_path = embedding_root / "models" / "task2_embedding_encoder.keras"

    try:
        encoder = load_encoder(model_path)
    except Exception as exc:
        print(f"Failed to load encoder: {exc}")
        raise

    summaries = []
    for user in args.users:
        try:
            s = analyze_user_embeddings(user, encoder, target_points=args.target_points, out_dir=out_dir, threshold=args.threshold, per_user_thresholds=args.per_user_thresholds)
            summaries.append(s)
        except Exception as e:
            summaries.append({"user_id": user, "error": str(e)})

    (out_dir / "summary.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"out_dir": str(out_dir), "users": args.users}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
