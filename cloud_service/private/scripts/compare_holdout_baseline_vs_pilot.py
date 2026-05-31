from __future__ import annotations

from pathlib import Path
import argparse
import csv
import json
import tempfile
import zipfile
import sys

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
BASE = SCRIPT_DIR.parent
SRC_DIR = BASE / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def load_top_users(csv_path: Path) -> set[str]:
    users: set[str] = set()
    with open(csv_path, "r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            uid = (row.get("user_id") or "").strip()
            if uid:
                users.add(uid)
    return users


def load_encoder(model_path: Path, input_shape: tuple[int, int]):
    from tensorflow import keras

    keras.config.enable_unsafe_deserialization()

    class PatchedLambda(keras.layers.Lambda):
        def compute_output_shape(self, input_shape):
            return input_shape

    try:
        return keras.models.load_model(
            str(model_path),
            custom_objects={"Lambda": PatchedLambda},
            safe_mode=False,
        )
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

    # infer shape from one holdout sample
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

    return {
        "model_dir": str(model_dir),
        "summary": {
            "n_holdout_samples": int(len(distances)),
            "n_genuine": int(is_genuine.sum()),
            "n_forgeries": int((~is_genuine).sum()),
            **sweep_eer(distances, is_genuine),
        },
        "per_sample": per_sample,
        "_distances": distances,
        "_is_genuine": is_genuine,
        "_users": users_arr,
    }


def slice_top20(eval_result: dict, top_users: set[str]) -> dict:
    users = eval_result["_users"]
    mask_users = np.array([u in top_users for u in users], dtype=np.bool_)
    distances = eval_result["_distances"][mask_users]
    is_genuine = eval_result["_is_genuine"][mask_users]

    if len(distances) == 0:
        return {
            "n_holdout_samples": 0,
            "n_genuine": 0,
            "n_forgeries": 0,
            "eer": None,
            "eer_threshold": None,
            "far_at_eer": None,
            "frr_at_eer": None,
        }

    return {
        "n_holdout_samples": int(len(distances)),
        "n_genuine": int(is_genuine.sum()),
        "n_forgeries": int((~is_genuine).sum()),
        **sweep_eer(distances, is_genuine),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare baseline vs pilot holdout metrics")
    parser.add_argument("--baseline-dir", default=str(BASE / "Task2_Embedding_phaseB_15ep"))
    parser.add_argument("--pilot-dir", default=str(BASE / "Task2_Embedding_hardmined_pilot"))
    parser.add_argument("--top-users-csv", default=str(BASE / "top_20_drift_users.csv"))
    parser.add_argument("--out-json", default=str(BASE / "Task2_Embedding_baseline_vs_hardmined_report.json"))
    args = parser.parse_args()

    top_users = load_top_users(Path(args.top_users_csv))

    baseline = evaluate_model(Path(args.baseline_dir))
    pilot = evaluate_model(Path(args.pilot_dir))

    report = {
        "baseline": {
            "model_dir": baseline["model_dir"],
            "global": baseline["summary"],
            "top20": slice_top20(baseline, top_users),
        },
        "pilot": {
            "model_dir": pilot["model_dir"],
            "global": pilot["summary"],
            "top20": slice_top20(pilot, top_users),
        },
        "delta": {
            "global_eer": float(pilot["summary"]["eer"] - baseline["summary"]["eer"]),
            "top20_eer": float(slice_top20(pilot, top_users)["eer"] - slice_top20(baseline, top_users)["eer"]),
        },
    }

    out_path = Path(args.out_json)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote: {out_path}")
    print(json.dumps(report["delta"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
