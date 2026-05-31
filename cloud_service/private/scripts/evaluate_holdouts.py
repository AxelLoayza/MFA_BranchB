"""Evaluate holdout samples against saved prototypes.

Writes Task2_Embedding/holdout_evaluation.json with per-sample metrics and overall accuracy.
"""
from pathlib import Path
import json
import numpy as np
import sys

base = Path(__file__).resolve().parent.parent / "Task2_Embedding"
models_dir = base / "models"
emb_dir = base / "embeddings"
holdout_dir = base / "holdout"

if not base.exists():
    raise SystemExit(f"Output dir not found: {base}")

# Load holdout summary
holdout_summary = json.loads((holdout_dir / "holdout_summary.json").read_text(encoding="utf-8"))

# Load centroids
centroids = {}
for user_dir in emb_dir.iterdir():
    if not user_dir.is_dir():
        continue
    centroid_path = user_dir / "centroid.npy"
    if centroid_path.exists():
        centroids[user_dir.name] = np.load(str(centroid_path))

# Load encoder
from tensorflow import keras
# Ensure project src is importable (same approach as pipelines)
SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR = SCRIPT_DIR.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
# Allow loading models that include Lambda layers using a Python lambda.
# This is required because the encoder was saved with a Lambda using a
# Python lambda for L2 normalization. Only enable here in this trusted
# offline evaluation script.
try:
    keras.config.enable_unsafe_deserialization()
except Exception:
    pass

encoder_path = models_dir / "task2_embedding_encoder.keras"
if not encoder_path.exists():
    raise SystemExit(f"Encoder not found: {encoder_path}")
try:
    encoder = keras.models.load_model(str(encoder_path))
except Exception:
    # Fallback: rebuild encoder architecture from the project's class and load weights if possible.
    from app.ml.embedding_model import TripletEmbeddingModel

    tmp = TripletEmbeddingModel(input_shape=(400, 8), embedding_dim=128, margin=0.25)
    encoder = tmp.encoder
    try:
        encoder.load_weights(str(encoder_path))
    except Exception:
        # Last resort: attempt to load as a weights-only file by stripping extension
        try:
            encoder.load_weights(str(encoder_path.with_suffix('')))
        except Exception as exc:
            raise SystemExit(f"Failed to load encoder model or weights: {exc}")

results = {}
correct = 0
total = 0

for sample_file in holdout_dir.iterdir():
    if sample_file.suffix != ".npy":
        continue
    sample_id = sample_file.stem
    meta = holdout_summary.get(sample_id)
    if meta is None:
        continue
    true_user = meta["user_id"]
    tensor = np.load(str(sample_file))
    if tensor.ndim == 2:
        sample = np.expand_dims(tensor, axis=0)
    else:
        sample = tensor
    emb = encoder.predict(sample, verbose=0)[0]

    # compute distances
    dists = {u: float(np.linalg.norm(emb - c)) for u, c in centroids.items()}
    nearest_user = min(dists, key=dists.get)
    nearest_dist = dists[nearest_user]
    own_dist = dists.get(true_user, None)
    # nearest other
    nearest_other_dist = min(v for k, v in dists.items() if k != true_user) if any(k != true_user for k in dists) else None

    is_correct = (nearest_user == true_user)
    if is_correct:
        correct += 1
    total += 1

    results[sample_id] = {
        "user_id": true_user,
        "nearest_user": nearest_user,
        "nearest_dist": nearest_dist,
        "own_dist": own_dist,
        "nearest_other_dist": nearest_other_dist,
        "correct": bool(is_correct),
    }

summary = {
    "total": total,
    "correct": correct,
    "accuracy": correct / total if total > 0 else None,
}

out = {
    "summary": summary,
    "results": results,
}

(out_path := base / "holdout_evaluation.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print("Holdout evaluation written to", out_path)
