from pathlib import Path
import json
import sys
import tempfile
import zipfile

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR = SCRIPT_DIR.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def load_encoder(model_path: Path, input_shape: tuple):
    from tensorflow import keras

    keras.config.enable_unsafe_deserialization()

    class PatchedLambda(keras.layers.Lambda):
        def compute_output_shape(self, input_shape):
            return input_shape

    try:
        return keras.models.load_model(str(model_path), custom_objects={"Lambda": PatchedLambda}, safe_mode=False)
    except Exception:
        from app.ml.embedding_model import TripletEmbeddingModel

        tmp_model = TripletEmbeddingModel(input_shape=input_shape, embedding_dim=128, margin=0.25)
        extracted_weight = None
        with zipfile.ZipFile(str(model_path), "r") as archive:
            for member in archive.namelist():
                if member.endswith(".h5") or member.endswith(".weights.h5"):
                    temp_dir = Path(tempfile.mkdtemp(prefix="task2_eval_weights_"))
                    archive.extract(member, path=temp_dir)
                    extracted_weight = temp_dir / member
                    break
        if extracted_weight is None:
            raise FileNotFoundError(f"No weights file found inside {model_path}")
        tmp_model.encoder.load_weights(str(extracted_weight))
        return tmp_model.encoder


def evaluate_model(model_dir: Path) -> dict:
    emb_dir = model_dir / "embeddings"
    holdout_dir = model_dir / "holdout"
    models_dir = model_dir / "models"

    holdout_summary = json.loads((holdout_dir / "holdout_summary.json").read_text(encoding="utf-8"))

    centroids = {}
    for udir in emb_dir.iterdir():
        if udir.is_dir() and (udir / "centroid.npy").exists():
            centroids[udir.name] = np.load(udir / "centroid.npy").astype(np.float32)

    if not centroids:
        raise RuntimeError(f"No centroids found in {emb_dir}")

    one_sample = next(holdout_dir.glob("*.npy"), None)
    if one_sample is None:
        raise RuntimeError(f"No holdout npy files in {holdout_dir}")
    sample_shape = np.load(one_sample).shape
    input_shape = (sample_shape[0], sample_shape[1])

    encoder = load_encoder(models_dir / "task2_embedding_encoder.keras", input_shape=input_shape)

    per_sample = {}
    dists = []
    labels = []
    users = []

    for file in sorted(holdout_dir.glob("*.npy")):
        sid = file.stem
        meta = holdout_summary.get(sid)
        if not meta:
            continue
        uid = meta.get("user_id")
        label = meta.get("sample_label", "genuine")
        if uid not in centroids:
            continue

        tensor = np.load(file).astype(np.float32)
        if tensor.ndim == 2:
            tensor = tensor[None, ...]

        emb = encoder.predict(tensor, verbose=0)[0].astype(np.float32)
        d_true = float(np.linalg.norm(emb - centroids[uid]))

        per_sample[sid] = {
            "user_id": uid,
            "label": label,
            "dist_true": d_true,
        }
        dists.append(d_true)
        labels.append(label == "genuine")
        users.append(uid)

    distances = np.asarray(dists, dtype=np.float32)
    is_genuine = np.asarray(labels, dtype=np.bool_)
    users_arr = np.asarray(users)

    def sweep_eer(distances: np.ndarray, is_genuine: np.ndarray) -> dict:
        min_d = float(distances.min())
        max_d = float(distances.max())
        thresholds = np.linspace(min_d, max_d, num=300)

        best = None
        for t in thresholds:
            accepts = distances <= t
            g_total = int(is_genuine.sum())
            f_total = int((~is_genuine).sum())
            g_accept = int(np.logical_and(accepts, is_genuine).sum())
            f_accept = int(np.logical_and(accepts, ~is_genuine).sum())
            tpr = g_accept / g_total if g_total else 0.0
            frr = 1.0 - tpr
            far = f_accept / f_total if f_total else 0.0
            gap = abs(far - frr)
            cur = (gap, float(t), float((far + frr) / 2.0), float(far), float(frr))
            if best is None or cur[0] < best[0]:
                best = cur

        return {
            "eer_threshold": best[1],
            "eer": best[2],
            "far_at_eer": best[3],
            "frr_at_eer": best[4],
        }

    return {
        "model_dir": str(model_dir),
        "summary": {
            "n_holdout_samples": int(len(distances)),
            "n_genuine": int(is_genuine.sum()),
            "n_forgeries": int((~is_genuine).sum()),
            **sweep_eer(distances, is_genuine),
        },
        "per_sample": per_sample,
    }


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Generate holdout evaluation for a model dir")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    model_dir = Path(args.model_dir).expanduser().resolve()
    if not model_dir.exists():
        raise SystemExit("Model dir not found: " + str(model_dir))

    res = evaluate_model(model_dir)
    out_path = Path(args.out) if args.out else model_dir / "holdout_evaluation_enhanced.json"
    out_path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Wrote:", out_path)


if __name__ == "__main__":
    raise SystemExit(main())
