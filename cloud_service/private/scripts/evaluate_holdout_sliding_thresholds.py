"""
Evaluate holdout using sliding-window embeddings for long samples and per-user thresholds.

Outputs a JSON with overall metrics and per-sample decisions.
"""
from pathlib import Path
import json
import numpy as np
import math
import sys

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
EMB_DIR = BASE / "embeddings"
PROTO = BASE / "prototype_summary.json"
THRESH_PATH = BASE / "per_user_thresholds.json"
MODELS_DIR = BASE / "models"
OUT_PATH = BASE / "holdout_sliding_thresholds.json"

TARGET_FREQ = 100
TARGET_LEN = 400
STRIDE = TARGET_LEN // 2

if not HOLDOUT_DIR.exists():
    raise SystemExit("Holdout dir not found")
if not PROTO.exists():
    raise SystemExit("prototype_summary.json not found")
if not THRESH_PATH.exists():
    raise SystemExit("per_user_thresholds.json not found; run per_user_thresholds.py first")

prototype = json.loads(PROTO.read_text(encoding="utf-8"))
thresholds = json.loads(THRESH_PATH.read_text(encoding="utf-8"))
chosen = thresholds.get("chosen")
if not chosen:
    raise SystemExit("No chosen percentile thresholds found in per_user_thresholds.json")
user_thresholds = chosen.get("thresholds", {})

# load centroids
centroids = {u: np.asarray(p["centroid"], dtype=np.float32) for u, p in prototype.items() if "centroid" in p}

# load encoder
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
                import tempfile, zipfile
                from app.ml.embedding_model import TripletEmbeddingModel
                tmp = TripletEmbeddingModel(input_shape=(400, 8), embedding_dim=128, margin=0.25)
                extracted = None
                with zipfile.ZipFile(str(encoder_path), "r") as archive:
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
            raise FileNotFoundError("Encoder archive not found")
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

    # build windows
    embeddings = []
    start = 0
    while start < L:
        end = start + TARGET_LEN
        window = feats[start:end]
        if window.shape[0] < TARGET_LEN:
            # pad
            window, _ = apply_padding_with_mask(window, target_length=TARGET_LEN)
        emb = encoder.predict(np.expand_dims(window, axis=0), verbose=0)[0]
        embeddings.append(emb.astype(np.float32))
        if end >= L:
            break
        start += STRIDE

    # average embeddings and renormalize
    avg = np.mean(np.vstack(embeddings), axis=0)
    norm = np.linalg.norm(avg)
    if norm > 0:
        avg = avg / norm
    return avg


def main():
    encoder = load_encoder()
    records = []
    for f in sorted(HOLDOUT_DIR.iterdir()):
        if f.suffix != '.npy':
            continue
        sid = f.stem
        # try to get user id from holdout manifest if exists in Task2_Embedding/holdout/holdout_summary.json
        # fallback: parse user id from filename pattern 'UxxSyy' if available
        try:
            core = np.load(str(f)).astype(np.float32)
        except Exception:
            continue
        feats = preprocess_tensor(core)
        emb = sliding_windows_embedding(encoder, feats)
        # find user and label from holdout_summary if available
        # attempt to find in holdout_summary
        # load holdout summary
        # lazy-load
        records.append((sid, emb))

    # load holdout summary mapping
    hs_path = BASE / "holdout" / "holdout_summary.json"
    if not hs_path.exists():
        raise SystemExit("holdout_summary.json missing")
    hs = json.loads(hs_path.read_text(encoding='utf-8'))

    per_sample = {}
    true_dists = []
    is_genuine = []
    accepts = []
    for sid, emb in records:
        meta = hs.get(sid)
        if not meta:
            continue
        user = meta.get('user_id')
        label = meta.get('sample_label', 'genuine')
        if user not in centroids:
            continue
        c_true = centroids[user]
        d_true = float(np.linalg.norm(emb - c_true))
        other = [c for u, c in centroids.items() if u != user]
        d_other = float(min(np.linalg.norm(emb - c) for c in other)) if other else None
        thr = user_thresholds.get(user)
        accept = None
        if thr is not None:
            accept = d_true <= thr
        per_sample[sid] = {"user_id": user, "label": label, "dist_true": d_true, "dist_nearest_other": d_other, "accept": accept}
        true_dists.append(d_true)
        is_genuine.append(label == 'genuine')
        accepts.append(accept)

    is_genuine = np.array(is_genuine, dtype=bool)
    accepts_arr = np.array([1 if a else 0 for a in accepts], dtype=bool)
    genuine_total = int(is_genuine.sum())
    forg_total = int((~is_genuine).sum())
    genuine_accept = int(np.logical_and(accepts_arr, is_genuine).sum())
    forg_accept = int(np.logical_and(accepts_arr, ~is_genuine).sum())
    tpr = genuine_accept / genuine_total if genuine_total > 0 else None
    frr = 1.0 - tpr if tpr is not None else None
    far = forg_accept / forg_total if forg_total > 0 else None

    out = {
        "summary": {"n_samples": len(per_sample), "n_genuine": genuine_total, "n_forgeries": forg_total, "TPR": tpr, "FRR": frr, "FAR": far},
        "per_sample": per_sample,
    }
    OUT_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Wrote:', OUT_PATH)


if __name__ == '__main__':
    main()
