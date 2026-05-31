#!/usr/bin/env python3
"""Selective pipeline for long/truncated users: windowing, TTA, medoid/mean, fusion.

Writes results to a timestamped folder under `Task2_Embedding`.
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
TRUNC_SUMMARY = BASE / "diagnostics" / "resample_truncation_summary.json"
GLOBAL_STATS = BASE / "global_stats.json"
MODELS_DIR = BASE / "models"

TARGET_FREQ = 100
TARGET_LEN = 400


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


def preprocess_tensor(core_matrix: np.ndarray) -> np.ndarray:
    res = resample_to_frequency(core_matrix, target_freq=TARGET_FREQ)
    sm = smooth_coordinates(res)
    feats = extract_advanced_features(sm)
    feats = normalize_with_global_stats(feats, load_json(GLOBAL_STATS))
    return feats.astype(np.float32)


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


def tta_embedding(encoder, feats: np.ndarray, n_shifts=4) -> np.ndarray:
    """Test-time augmentation: average embeddings from crops with different offsets."""
    if len(feats) <= TARGET_LEN:
        return truncate_embedding(encoder, feats)
    stride = TARGET_LEN // 2
    embeddings = []
    for shift in range(n_shifts):
        start = shift * (stride // n_shifts)
        windows = []
        cur = start
        while cur < len(feats):
            end = cur + TARGET_LEN
            window = feats[cur:end]
            if len(window) < TARGET_LEN:
                window, _ = apply_padding_with_mask(window, target_length=TARGET_LEN)
            windows.append(encoder.predict(np.expand_dims(window, axis=0), verbose=0)[0].astype(np.float32))
            if end >= len(feats):
                break
            cur += stride
        avg = np.mean(np.vstack(windows), axis=0)
        norm = np.linalg.norm(avg)
        if norm > 0:
            avg = avg / norm
        embeddings.append(avg)
    emb = np.mean(np.vstack(embeddings), axis=0)
    norm = np.linalg.norm(emb)
    if norm > 0:
        emb = emb / norm
    return emb.astype(np.float32)


def medoid_centroid(embeddings: np.ndarray) -> np.ndarray:
    if len(embeddings) == 0:
        return None
    D = np.linalg.norm(embeddings[:, None, :] - embeddings[None, :, :], axis=2)
    sums = D.sum(axis=1)
    idx = int(np.argmin(sums))
    return embeddings[idx]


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


def evaluate_user_methods(user_id, sample_ids, hs, encoder):
    # compute embeddings per sample for methods
    sample_data = {}
    genuine_embs = []
    for sid in sample_ids:
        meta = hs[sid]
        core = np.load(str(HOLDOUT_DIR / f"{sid}.npy")).astype(np.float32)
        feats = preprocess_tensor(core)
        emb_trunc = truncate_embedding(encoder, feats)
        emb_win = sliding_window_embedding(encoder, feats)
        emb_tta = tta_embedding(encoder, feats, n_shifts=4)
        sample_data[sid] = {
            "meta": meta,
            "emb_trunc": emb_trunc,
            "emb_win": emb_win,
            "emb_tta": emb_tta,
        }
        if meta.get("sample_label") == "genuine":
            genuine_embs.append(emb_trunc)

    if not genuine_embs:
        return None

    genuine_embs = np.vstack(genuine_embs)
    mean_centroid = np.mean(genuine_embs, axis=0)
    mn = np.linalg.norm(mean_centroid)
    if mn > 0:
        mean_centroid = mean_centroid / mn

    med = medoid_centroid(genuine_embs)
    if med is not None:
        md_norm = np.linalg.norm(med)
        if md_norm > 0:
            med = med / md_norm

    # compute per-sample distances and fused score
    genuine_scores = {"mean": [], "medoid": [], "win": [], "tta": [], "fusion": []}
    impostor_scores = {"mean": [], "medoid": [], "win": [], "tta": [], "fusion": []}
    per_sample = {}
    for sid, data in sample_data.items():
        meta = data["meta"]
        emb_trunc = data["emb_trunc"]
        emb_win = data["emb_win"]
        emb_tta = data["emb_tta"]

        def dist(a, b):
            return float(np.linalg.norm(a - b))

        d_mean = dist(emb_trunc, mean_centroid)
        d_med = dist(emb_trunc, med) if med is not None else None
        d_win = dist(emb_win, mean_centroid)
        d_tta = dist(emb_tta, mean_centroid)
        # fusion: average available distances (mean of mean, medoid, win, tta)
        parts = [d for d in [d_mean, d_med, d_win, d_tta] if d is not None]
        d_fusion = float(np.mean(parts)) if parts else d_mean

        per_sample[sid] = {
            "user_id": meta.get("user_id"),
            "label": meta.get("sample_label"),
            "d_mean": d_mean,
            "d_med": d_med,
            "d_win": d_win,
            "d_tta": d_tta,
            "d_fusion": d_fusion,
        }

        if meta.get("sample_label") == "genuine":
            genuine_scores["mean"].append(d_mean)
            if d_med is not None:
                genuine_scores["medoid"].append(d_med)
            genuine_scores["win"].append(d_win)
            genuine_scores["tta"].append(d_tta)
            genuine_scores["fusion"].append(d_fusion)
        else:
            impostor_scores["mean"].append(d_mean)
            if d_med is not None:
                impostor_scores["medoid"].append(d_med)
            impostor_scores["win"].append(d_win)
            impostor_scores["tta"].append(d_tta)
            impostor_scores["fusion"].append(d_fusion)

    results = {}
    for key in genuine_scores.keys():
        eer, thr = compute_eer(genuine_scores[key], impostor_scores[key])
        results[key] = {"eer": eer, "threshold": thr, "n_genuine": len(genuine_scores[key]), "n_impostor": len(impostor_scores[key])}

    return {"user_id": user_id, "per_sample": per_sample, "results": results}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frac-threshold", type=float, default=0.9, help="frac_truncated threshold to consider extreme users")
    parser.add_argument("--out-tag", default=None)
    args = parser.parse_args()

    hs = load_json(HOLDOUT_SUMMARY)
    trunc = load_json(TRUNC_SUMMARY)
    encoder = load_encoder()

    extreme_users = [u for u, v in trunc.items() if float(v.get("frac_truncated", 0.0)) >= float(args.frac_threshold)]
    if not extreme_users:
        print("No extreme users found for the given threshold")
        return

    tag = args.out_tag or ("selective_long_" + "_".join(extreme_users) + "_" + datetime.datetime.now().strftime("%Y%m%dT%H%M%S"))
    outdir = BASE.parent / f"Task2_Embedding_{tag}"
    outdir.mkdir(parents=True, exist_ok=True)

    selected_samples = {u: [] for u in extreme_users}
    for sid, meta in hs.items():
        uid = meta.get("user_id")
        if uid in selected_samples:
            selected_samples[uid].append(sid)

    overall = {}
    for uid in extreme_users:
        res = evaluate_user_methods(uid, selected_samples[uid], hs, encoder)
        overall[uid] = res
        (outdir / f"{uid}_detailed.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    (outdir / "selective_summary.json").write_text(json.dumps({"users": extreme_users, "results": overall}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote selective results to {outdir}")


if __name__ == "__main__":
    main()
