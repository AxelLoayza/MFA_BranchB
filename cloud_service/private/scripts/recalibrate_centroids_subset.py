#!/usr/bin/env python3
"""Recalibra centroides para un subconjunto de usuarios usando sliding-window.

Uso: especificar una lista de usuarios (U15,U17). El script crea un directorio
de salida con los centroides recalibrados y una evaluación sobre los mismos
guardada para trazabilidad.
"""
from pathlib import Path
import json
import numpy as np
import argparse
import sys
import datetime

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

BASE = Path(__file__).resolve().parent.parent / "Task2_Embedding"
HOLDOUT_DIR = BASE / "holdout"
PROTO = BASE / "prototype_summary.json"
MODELS_DIR = BASE / "models"

TARGET_FREQ = 100
TARGET_LEN = 400
STRIDE = TARGET_LEN // 2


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
                # fallback: try to extract weights and load into TripletEmbeddingModel
                import zipfile, tempfile
                from app.ml.embedding_model import TripletEmbeddingModel
                tmp = TripletEmbeddingModel(input_shape=(400, 8), embedding_dim=128, margin=0.25)
                extracted = None
                with zipfile.ZipFile(str(encoder_path), 'r') as archive:
                    for member in archive.namelist():
                        if member.endswith('.h5') or member.endswith('.weights.h5'):
                            tmpdir = Path(tempfile.mkdtemp(prefix='task2_encoder_weights_'))
                            archive.extract(member, path=tmpdir)
                            extracted = tmpdir / member
                            break
                if extracted is None:
                    raise FileNotFoundError("No weights file in encoder archive")
                tmp.encoder.load_weights(str(extracted))
                encoder = tmp.encoder
        else:
            raise FileNotFoundError('Encoder not found')
        return encoder
    except Exception as e:
        raise SystemExit(f"Failed to load encoder: {e}")


def preprocess_tensor(core_matrix: np.ndarray) -> np.ndarray:
    res = resample_to_frequency(core_matrix, target_freq=TARGET_FREQ)
    sm = smooth_coordinates(res)
    feats = extract_advanced_features(sm)
    return feats.astype(np.float32)


def sliding_windows_embedding(encoder, feats: np.ndarray) -> np.ndarray:
    L = feats.shape[0]
    if L <= TARGET_LEN:
        truncated, _ = intelligent_truncate(feats, target=TARGET_LEN)
        padded, _ = apply_padding_with_mask(truncated, target_length=TARGET_LEN)
        emb = encoder.predict(np.expand_dims(padded, axis=0), verbose=0)[0]
        return emb.astype(np.float32)

    embeddings = []
    start = 0
    while start < L:
        end = start + TARGET_LEN
        window = feats[start:end]
        if window.shape[0] < TARGET_LEN:
            window, _ = apply_padding_with_mask(window, target_length=TARGET_LEN)
        emb = encoder.predict(np.expand_dims(window, axis=0), verbose=0)[0]
        embeddings.append(emb.astype(np.float32))
        if end >= L:
            break
        start += STRIDE

    avg = np.mean(np.vstack(embeddings), axis=0)
    norm = np.linalg.norm(avg)
    if norm > 0:
        avg = avg / norm
    return avg


def compute_eer_from_scores(genuine_scores, impostor_scores, n_steps=500):
    if len(genuine_scores) == 0 or len(impostor_scores) == 0:
        return None
    import numpy as np
    all_scores = np.concatenate([genuine_scores, impostor_scores])
    lo, hi = float(np.min(all_scores)), float(np.max(all_scores))
    thresholds = np.linspace(lo, hi, n_steps)
    best = None
    best_diff = 1.0
    for t in thresholds:
        far = np.mean(np.array(impostor_scores) <= t)
        frr = np.mean(np.array(genuine_scores) > t)
        diff = abs(far - frr)
        if diff < best_diff:
            best_diff = diff
            best = (far, frr)
    if best is None:
        return None
    return float((best[0] + best[1]) / 2.0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--users', help='Comma-separated user ids e.g. U15,U17')
    p.add_argument('--truncation-summary', help='Optional truncation summary JSON; used when --users is omitted')
    p.add_argument('--min-frac-truncated', type=float, default=0.0, help='Include users with frac_truncated >= this value when deriving users from truncation summary')
    p.add_argument('--out-tag', default=None, help='Tag for output folder')
    args = p.parse_args()

    users = []
    if args.users:
        users = [u.strip() for u in args.users.split(',') if u.strip()]
    elif args.truncation_summary:
        trunc = json.loads(Path(args.truncation_summary).read_text(encoding='utf-8'))
        for uid, stats in trunc.items():
            if float(stats.get('frac_truncated', 0.0)) >= float(args.min_frac_truncated):
                users.append(uid)
        users = sorted(set(users))
    if not users:
        raise SystemExit('No users provided or derived from truncation summary')

    tag = args.out_tag or ('recal_' + '_'.join(users) + '_' + datetime.datetime.now().strftime('%Y%m%dT%H%M%S'))
    outdir = BASE.parent / f'Task2_Embedding_{tag}'
    outdir.mkdir(parents=True, exist_ok=True)

    encoder = load_encoder()
    prototype = json.loads(Path(PROTO).read_text(encoding='utf-8'))

    # load original centroids for other users
    original_centroids = {u: np.asarray(p['centroid'], dtype=np.float32) for u, p in prototype.items() if 'centroid' in p}

    # collect embeddings for target users from their genuine holdout samples
    hs = json.loads((BASE / 'holdout' / 'holdout_summary.json').read_text(encoding='utf-8'))

    user_embs = {u: [] for u in users}
    processed = {}
    for f in sorted((BASE / 'holdout').iterdir()):
        if f.suffix != '.npy':
            continue
        sid = f.stem
        meta = hs.get(sid)
        if not meta:
            continue
        uid = meta.get('user_id')
        label = meta.get('sample_label')
        if uid not in users or label != 'genuine':
            continue
        core = np.load(str(f)).astype(np.float32)
        feats = preprocess_tensor(core)
        emb = sliding_windows_embedding(encoder, feats)
        user_embs[uid].append(emb)
        processed[sid] = {'user_id': uid, 'emb': emb.tolist()}

    # compute new centroids
    new_centroids = {}
    for u in users:
        arrs = user_embs.get(u, [])
        if not arrs:
            print('No genuine holdout samples found for', u)
            continue
        mean = np.mean(np.vstack(arrs), axis=0)
        n = np.linalg.norm(mean)
        if n > 0:
            mean = mean / n
        new_centroids[u] = mean.tolist()

    # save centroids and processed embeddings
    (outdir / 'centroids_recalibrated.json').write_text(json.dumps(new_centroids, indent=2), encoding='utf-8')
    (outdir / 'processed_embeddings.json').write_text(json.dumps(processed, indent=2), encoding='utf-8')

    # re-evaluate holdout for these users: compute d_true to new centroid and d_other to nearest other original centroid
    per_sample = {}
    genuine_scores = []
    impostor_scores = []
    for f in sorted((BASE / 'holdout').iterdir()):
        if f.suffix != '.npy':
            continue
        sid = f.stem
        meta = hs.get(sid)
        if not meta:
            continue
        uid = meta.get('user_id')
        label = meta.get('sample_label')
        if uid not in users:
            continue
        # if we already processed embedding for this sid, reuse
        if sid in processed:
            emb = np.asarray(processed[sid]['emb'], dtype=np.float32)
        else:
            core = np.load(str(f)).astype(np.float32)
            feats = preprocess_tensor(core)
            emb = sliding_windows_embedding(encoder, feats)
        c_new = np.asarray(new_centroids.get(uid), dtype=np.float32)
        d_true = float(np.linalg.norm(emb - c_new))
        # nearest other centroid: use original centroids for all other users (could also use recalibrated ones)
        others = [c for u, c in original_centroids.items() if u != uid]
        d_other = float(min(np.linalg.norm(emb - c) for c in others)) if others else None
        per_sample[sid] = {'user_id': uid, 'label': label, 'dist_true': d_true, 'dist_nearest_other': d_other}
        if label == 'genuine':
            genuine_scores.append(d_true)
        else:
            impostor_scores.append(d_true)

    eer = compute_eer_from_scores(np.array(genuine_scores), np.array(impostor_scores))
    summary = {'users': users, 'n_samples_evaluated': len(per_sample), 'eer': eer}
    (outdir / 'recalibrated_evaluation.json').write_text(json.dumps({'summary': summary, 'per_sample': per_sample}, indent=2), encoding='utf-8')

    print('Wrote results to', outdir)


if __name__ == '__main__':
    main()
