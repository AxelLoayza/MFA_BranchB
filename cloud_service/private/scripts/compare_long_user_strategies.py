#!/usr/bin/env python3
"""Compare truncation, sliding-window, and interpolation for long users.

This is a diagnostic-only script. It keeps traceability by writing all outputs
to a dedicated folder with a timestamped tag.
"""
from pathlib import Path
import argparse
import datetime
import json
import sys

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR = SCRIPT_DIR.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from app.preprocessing import (
    resample_to_frequency,
    smooth_coordinates,
    extract_advanced_features,
    intelligent_truncate,
    apply_padding_with_mask,
)

BASE = SCRIPT_DIR.parent / "Task2_Embedding"
HOLDOUT_DIR = BASE / "holdout"
HOLDOUT_SUMMARY = HOLDOUT_DIR / "holdout_summary.json"
PROTO = BASE / "prototype_summary.json"
GLOBAL_STATS = BASE / "global_stats.json"
MODELS_DIR = BASE / "models"

TARGET_FREQ = 100
TARGET_LEN = 400
DEFAULT_USERS = ["U15", "U17", "U23"]


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_encoder():
    try:
        from tensorflow import keras
        keras.config.enable_unsafe_deserialization()
        encoder_path = MODELS_DIR / "task2_embedding_encoder.keras"
        encoder = None
        if encoder_path.exists():
            try:
                encoder = keras.models.load_model(str(encoder_path), safe_mode=False)
            except Exception:
                import tempfile
                import zipfile
                from app.ml.embedding_model import TripletEmbeddingModel

                tmp = TripletEmbeddingModel(input_shape=(400, 8), embedding_dim=128, margin=0.25)
                extracted = None
                with zipfile.ZipFile(str(encoder_path), "r") as archive:
                    for member in archive.namelist():
                        if member.endswith(".h5") or member.endswith(".weights.h5"):
                            tmpdir = Path(tempfile.mkdtemp(prefix="task2_encoder_weights_"))
                            archive.extract(member, path=tmpdir)
                            extracted = tmpdir / member
                            break
                if extracted is None:
                    raise FileNotFoundError("No weights file in encoder archive")
                tmp.encoder.load_weights(str(extracted))
                encoder = tmp.encoder
        else:
            raise FileNotFoundError("Encoder archive not found")
        return encoder
    except Exception as exc:
        raise SystemExit(f"Failed to load encoder: {exc}")


def preprocess_tensor(core_matrix: np.ndarray) -> np.ndarray:
    res = resample_to_frequency(core_matrix, target_freq=TARGET_FREQ)
    sm = smooth_coordinates(res)
    feats = extract_advanced_features(sm)
    feats = normalize_with_global_stats(feats, load_json(GLOBAL_STATS))
    return feats.astype(np.float32)


def normalize_with_global_stats(features: np.ndarray, global_stats: dict) -> np.ndarray:
    normalized = features.copy().astype(np.float32, copy=False)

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

    normalized[:, 7] = np.clip(features[:, 7], 0.0, 1.0)
    return normalized


def truncate_embedding(encoder, feats: np.ndarray) -> np.ndarray:
    truncated, _ = intelligent_truncate(feats, target=TARGET_LEN)
    padded, _ = apply_padding_with_mask(truncated, target_length=TARGET_LEN)
    emb = encoder.predict(np.expand_dims(padded, axis=0), verbose=0)[0]
    return emb.astype(np.float32)


def sliding_window_embedding(encoder, feats: np.ndarray) -> np.ndarray:
    if len(feats) <= TARGET_LEN:
        return truncate_embedding(encoder, feats)

    stride = TARGET_LEN // 2
    windows = []
    start = 0
    while start < len(feats):
        end = start + TARGET_LEN
        window = feats[start:end]
        if len(window) < TARGET_LEN:
            window, _ = apply_padding_with_mask(window, target_length=TARGET_LEN)
        windows.append(encoder.predict(np.expand_dims(window, axis=0), verbose=0)[0].astype(np.float32))
        if end >= len(feats):
            break
        start += stride

    avg = np.mean(np.vstack(windows), axis=0)
    norm = np.linalg.norm(avg)
    if norm > 0:
        avg = avg / norm
    return avg.astype(np.float32)


def interpolate_embedding(encoder, feats: np.ndarray) -> np.ndarray:
    """Resample the full feature sequence to TARGET_LEN points without truncating it."""
    n = len(feats)
    if n < 2:
        padded, _ = apply_padding_with_mask(feats, target_length=TARGET_LEN)
        emb = encoder.predict(np.expand_dims(padded, axis=0), verbose=0)[0]
        return emb.astype(np.float32)

    src = np.linspace(0.0, 1.0, n)
    dst = np.linspace(0.0, 1.0, TARGET_LEN)
    out = np.zeros((TARGET_LEN, feats.shape[1]), dtype=np.float32)
    for col in range(feats.shape[1]):
        out[:, col] = np.interp(dst, src, feats[:, col])
    emb = encoder.predict(np.expand_dims(out, axis=0), verbose=0)[0]
    return emb.astype(np.float32)


def compute_eer(genuine_scores, impostor_scores, n_steps=600):
    if len(genuine_scores) == 0 or len(impostor_scores) == 0:
        return None, None
    all_scores = np.concatenate([genuine_scores, impostor_scores])
    lo, hi = float(np.min(all_scores)), float(np.max(all_scores))
    thresholds = np.linspace(lo, hi, n_steps)
    best = None
    best_diff = float("inf")
    for t in thresholds:
        far = float(np.mean(np.array(impostor_scores) <= t))
        frr = float(np.mean(np.array(genuine_scores) > t))
        diff = abs(far - frr)
        if diff < best_diff:
            best_diff = diff
            best = (t, far, frr)
    if best is None:
        return None, None
    threshold, far, frr = best
    return float((far + frr) / 2.0), float(threshold)


def evaluate_user(user_id, sample_ids, hs, encoder, method_fn):
    sample_embeddings = {}
    genuine_embeddings = []

    for sid in sample_ids:
        meta = hs[sid]
        core = np.load(str(HOLDOUT_DIR / f"{sid}.npy")).astype(np.float32)
        feats = preprocess_tensor(core)
        emb = method_fn(encoder, feats)
        sample_embeddings[sid] = {
            "user_id": meta["user_id"],
            "label": meta["sample_label"],
            "embedding": emb,
        }
        if meta["sample_label"] == "genuine":
            genuine_embeddings.append(emb)

    if not genuine_embeddings:
        return None

    centroid = np.mean(np.vstack(genuine_embeddings), axis=0)
    centroid_norm = np.linalg.norm(centroid)
    if centroid_norm > 0:
        centroid = centroid / centroid_norm

    genuine_scores = []
    impostor_scores = []
    per_sample = {}
    for sid, item in sample_embeddings.items():
        emb = item["embedding"]
        dist_true = float(np.linalg.norm(emb - centroid))
        per_sample[sid] = {
            "user_id": item["user_id"],
            "label": item["label"],
            "dist_true": dist_true,
        }
        if item["label"] == "genuine":
            genuine_scores.append(dist_true)
        else:
            impostor_scores.append(dist_true)

    eer, threshold = compute_eer(genuine_scores, impostor_scores)
    return {
        "user_id": user_id,
        "n_samples": len(sample_ids),
        "n_genuine": len(genuine_scores),
        "n_impostor": len(impostor_scores),
        "eer": eer,
        "eer_threshold": threshold,
        "centroid": centroid.tolist(),
        "per_sample": per_sample,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--users", default=",".join(DEFAULT_USERS), help="Comma-separated target users")
    parser.add_argument("--out-tag", default=None, help="Optional output tag")
    args = parser.parse_args()

    user_ids = [u.strip() for u in args.users.split(",") if u.strip()]
    if not user_ids:
        raise SystemExit("No users provided")

    hs = load_json(HOLDOUT_SUMMARY)
    encoder = load_encoder()
    prototype = load_json(PROTO)

    tag = args.out_tag or ("compare_" + "_".join(user_ids) + "_" + datetime.datetime.now().strftime("%Y%m%dT%H%M%S"))
    outdir = BASE.parent / f"Task2_Embedding_{tag}"
    outdir.mkdir(parents=True, exist_ok=True)

    selected_samples = {u: [] for u in user_ids}
    for sid, meta in hs.items():
        if meta.get("user_id") in selected_samples:
            selected_samples[meta["user_id"]].append(sid)

    methods = {
        "truncate": truncate_embedding,
        "window": sliding_window_embedding,
        "interpolation": interpolate_embedding,
    }

    comparison = {}
    for method_name, method_fn in methods.items():
        method_result = {"users": {}, "aggregate": {}}
        all_genuine = []
        all_impostor = []

        for user_id in user_ids:
            result = evaluate_user(user_id, selected_samples[user_id], hs, encoder, method_fn)
            if result is None:
                continue
            method_result["users"][user_id] = result
            for item in result["per_sample"].values():
                if item["label"] == "genuine":
                    all_genuine.append(item["dist_true"])
                else:
                    all_impostor.append(item["dist_true"])

        agg_eer, agg_threshold = compute_eer(all_genuine, all_impostor)
        method_result["aggregate"] = {
            "eer": agg_eer,
            "eer_threshold": agg_threshold,
            "n_genuine": len(all_genuine),
            "n_impostor": len(all_impostor),
        }
        comparison[method_name] = method_result
        (outdir / f"{method_name}.json").write_text(json.dumps(method_result, indent=2, ensure_ascii=False), encoding="utf-8")

    (outdir / "comparison_summary.json").write_text(json.dumps({
        "users": user_ids,
        "target_length": TARGET_LEN,
        "target_frequency": TARGET_FREQ,
        "methods": comparison,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Wrote results to {outdir}")


if __name__ == "__main__":
    main()
