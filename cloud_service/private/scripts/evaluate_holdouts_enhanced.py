"""
Enhanced holdout evaluation: computes distances to user centroids, sweeps thresholds
and reports FAR/FRR curve and EER. Saves `holdout_evaluation_enhanced.json`.

Usage: run this after training to evaluate the holdout samples (must have
`Task2_Embedding/embeddings/*/centroid.npy` and a saved encoder in
`Task2_Embedding/models/task2_embedding_encoder.keras`).
"""
from pathlib import Path
import json
import numpy as np
import math
import sys

BASE = Path(__file__).resolve().parent.parent / "Task2_Embedding"
EMB_DIR = BASE / "embeddings"
HOLDOUT_DIR = BASE / "holdout"
MODELS_DIR = BASE / "models"
OUT_PATH = BASE / "holdout_evaluation_enhanced.json"

SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR = SCRIPT_DIR.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

if not BASE.exists():
    raise SystemExit(f"Task2_Embedding directory not found: {BASE}")

holdout_summary_path = HOLDOUT_DIR / "holdout_summary.json"
if not holdout_summary_path.exists():
    raise SystemExit("holdout_summary.json not found in holdout directory")

holdout_summary = json.loads(holdout_summary_path.read_text(encoding="utf-8"))

# load centroids
centroids = {}
for udir in EMB_DIR.iterdir():
    if not udir.is_dir():
        continue
    cfile = udir / "centroid.npy"
    if cfile.exists():
        centroids[udir.name] = np.load(str(cfile)).astype(np.float32)

# Load encoder weights (optional) to embed samples if needed; prefer centroids
try:
    from tensorflow import keras
    keras.config.enable_unsafe_deserialization()
    encoder_path = MODELS_DIR / "task2_embedding_encoder.keras"
    encoder = None
    if encoder_path.exists():
        class PatchedLambda(keras.layers.Lambda):
            def compute_output_shape(self, input_shape):
                return input_shape

        try:
            encoder = keras.models.load_model(
                str(encoder_path),
                custom_objects={"Lambda": PatchedLambda},
                safe_mode=False,
            )
        except Exception:
            # Fallback: extract weights from the .keras zip and load them into a rebuilt encoder.
            import tempfile
            import zipfile
            from app.ml.embedding_model import TripletEmbeddingModel

            tmp_model = TripletEmbeddingModel(input_shape=(400, 8), embedding_dim=128, margin=0.25)
            extracted_weight = None
            with zipfile.ZipFile(str(encoder_path), "r") as archive:
                for member in archive.namelist():
                    if member.endswith(".h5") or member.endswith(".weights.h5"):
                        temp_dir = Path(tempfile.mkdtemp(prefix="task2_encoder_weights_"))
                        archive.extract(member, path=temp_dir)
                        extracted_weight = temp_dir / member
                        break
            if extracted_weight is None:
                raise FileNotFoundError(f"No weights file found inside {encoder_path}")
            tmp_model.encoder.load_weights(str(extracted_weight))
            encoder = tmp_model.encoder
except Exception:
    encoder = None

# gather holdout samples that have a centroid for their claimed user
records = []
for f in HOLDOUT_DIR.iterdir():
    if f.suffix != '.npy':
        continue
    sid = f.stem
    meta = holdout_summary.get(sid)
    if not meta:
        continue
    user = meta.get('user_id')
    label = meta.get('sample_label', 'genuine')
    # only evaluate samples for users that have a centroid (i.e., were trained)
    if user not in centroids:
        continue
    tensor = np.load(str(f)).astype(np.float32)
    # if encoder available, compute embedding, otherwise we need centroids only
    if encoder is not None:
        sample = tensor
        if sample.ndim == 2:
            sample = np.expand_dims(sample, axis=0)
        emb = encoder.predict(sample, verbose=0)[0]
    else:
        # cannot compute embedding, but we can still compare if genuine has centroid? no
        raise SystemExit("Encoder not found; enhanced evaluation requires the encoder to compute embeddings.")
    records.append({
        'sample_id': sid,
        'user_id': user,
        'label': label,
        'embedding': emb.tolist(),
    })

if not records:
    raise SystemExit("No holdout records available for enhanced evaluation (no centroids or encoder).")

# compute distances to true centroid and nearest other centroid
true_dists = []
is_genuine = []
nearest_other_dists = []
per_sample = {}
for r in records:
    sid = r['sample_id']
    user = r['user_id']
    emb = np.asarray(r['embedding'], dtype=np.float32)
    true_centroid = centroids[user]
    d_true = float(np.linalg.norm(emb - true_centroid))
    # min dist to other centroids
    other = [c for u, c in centroids.items() if u != user]
    d_other = float(min(np.linalg.norm(emb - c) for c in other)) if other else None
    label = r['label']
    genuine = True if label == 'genuine' else False
    true_dists.append(d_true)
    nearest_other_dists.append(d_other)
    is_genuine.append(genuine)
    per_sample[sid] = {
        'user_id': user,
        'label': label,
        'dist_true': d_true,
        'dist_nearest_other': d_other,
    }

true_dists = np.asarray(true_dists, dtype=np.float32)
nearest_other_dists = np.asarray([d if d is not None else math.inf for d in nearest_other_dists], dtype=np.float32)
is_genuine = np.asarray(is_genuine, dtype=np.bool_)

# Sweep thresholds over dist_true from min to max
min_d = float(true_dists.min())
max_d = float(true_dists.max())
thresholds = np.linspace(min_d, max_d, num=200)

results = []
for t in thresholds:
    # Accept if dist_true <= t
    accepts = true_dists <= t
    # FRR = fraction of genuine rejected = 1 - TPR
    genuine_total = is_genuine.sum()
    genuine_accept = int(np.logical_and(accepts, is_genuine).sum())
    tpr = genuine_accept / genuine_total if genuine_total > 0 else None
    frr = 1.0 - tpr if tpr is not None else None
    # FAR = fraction of forgeries accepted (i.e., false accepts)
    forg_total = int((~is_genuine).sum())
    forg_accept = int(np.logical_and(accepts, ~is_genuine).sum())
    far = forg_accept / forg_total if forg_total > 0 else None
    results.append({'threshold': float(t), 'TPR': tpr, 'FRR': frr, 'FAR': far})

# Compute EER: threshold where FAR ~= FRR
eer = None
eer_threshold = None
valid_pairs = [(r['threshold'], r['FRR'], r['FAR']) for r in results if r['FRR'] is not None and r['FAR'] is not None]
if valid_pairs:
    best = min(valid_pairs, key=lambda x: abs(x[1] - x[2]))
    eer_threshold = float(best[0])
    eer = float((best[1] + best[2]) / 2.0)

out = {
    'summary': {
        'n_holdout_samples': int(len(records)),
        'n_genuine': int(is_genuine.sum()),
        'n_forgeries': int((~is_genuine).sum()),
        'eer': eer,
        'eer_threshold': eer_threshold,
    },
    'per_sample': per_sample,
    'curve': results,
}

OUT_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
print('Enhanced holdout evaluation written to', OUT_PATH)
