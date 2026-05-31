"""Evaluate normalization modes (per_sample, balanced, global) on Phase B15 holdout.

Produces a small JSON report with EER per mode and per truncation group and selected users.
"""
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

from app.preprocessing import (
    resample_to_frequency,
    smooth_coordinates,
    extract_advanced_features,
    intelligent_truncate,
    apply_padding_with_mask,
    normalize_features,
)

def load_encoder(model_path: Path):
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
        raise FileNotFoundError(f"No weights inside {model_path}")

    encoder.load_weights(str(extracted))
    return encoder


def preprocess_with_mode(core_matrix: np.ndarray, mode: str, target_frequency=100, target_length=400):
    resampled = resample_to_frequency(core_matrix, target_freq=target_frequency)
    smoothed = smooth_coordinates(resampled)
    features = extract_advanced_features(smoothed)
    normalized = normalize_features(features, mode=mode)
    truncated, _ = intelligent_truncate(normalized, target=target_length)
    padded, _ = apply_padding_with_mask(truncated, target_length=target_length)
    return padded.astype(np.float32, copy=False)


def compute_eer(genuine_distances, forgery_distances):
    # simple sweep EER
    all_scores = np.concatenate([genuine_distances, forgery_distances])
    thresholds = np.linspace(all_scores.min(), all_scores.max(), 200)
    best = None
    for t in thresholds:
        frr = np.mean(genuine_distances > t)
        far = np.mean(forgery_distances <= t)
        diff = abs(frr - far)
        if best is None or diff < best[0]:
            best = (diff, t, frr, far)
    return {"eer_threshold": float(best[1]), "frr": float(best[2]), "far": float(best[3])}


def main():
    workspace = Path.cwd()
    base = workspace / "cloud_service" / "private"
    phase_dir = base / "Task2_Embedding_phaseB_15ep"
    if not phase_dir.exists():
        raise SystemExit("Phase B15 directory not found: " + str(phase_dir))

    model_path = phase_dir / "models" / "task2_embedding_encoder.keras"
    encoder = load_encoder(model_path)

    holdout_dir = phase_dir / "holdout"
    holdout_summary = json.loads((holdout_dir / "holdout_summary.json").read_text(encoding="utf-8"))

    truncation_map = json.loads((base / "Task2_Embedding" / "diagnostics" / "diagnostico_por_truncado.json").read_text(encoding="utf-8"))
    trunc_map_flat = {}
    for u in truncation_map.get("users_100pct_truncated", []):
        trunc_map_flat[u] = "100% truncado"
    for u in truncation_map.get("users_partial_truncated", []):
        trunc_map_flat[u] = "parcial"
    for u in truncation_map.get("users_not_truncated", []):
        trunc_map_flat[u] = "no truncado"

    modes = ["per_sample", "balanced", "global"]
    results = {m: {"genuine": [], "forgery": [], "by_group": {"parcial": {"g": [], "f": []}, "100% truncado": {"g": [], "f": []}, "no truncado": {"g": [], "f": []}}} for m in modes}

    for file in sorted(holdout_dir.glob("*.npy")):
        sid = file.stem
        meta = holdout_summary.get(sid)
        if not meta:
            continue
        user = meta["user_id"]
        label = meta.get("sample_label", "genuine")
        arr = np.load(file, allow_pickle=False).astype(np.float32)
        for mode in modes:
            tensor = preprocess_with_mode(arr, mode)
            emb = encoder.predict(np.expand_dims(tensor, 0), verbose=0)[0].astype(np.float32)
            # centroid path
            centroid_path = phase_dir / "embeddings" / user / "centroid.npy"
            if not centroid_path.exists():
                continue
            centroid = np.load(centroid_path).astype(np.float32)
            dist = float(np.linalg.norm(emb - centroid))
            if label == "genuine":
                results[mode]["genuine"].append(dist)
                grp = trunc_map_flat.get(user, "desconocido")
                if grp in results[mode]["by_group"]:
                    results[mode]["by_group"][grp]["g"].append(dist)
            else:
                results[mode]["forgery"].append(dist)
                grp = trunc_map_flat.get(user, "desconocido")
                if grp in results[mode]["by_group"]:
                    results[mode]["by_group"][grp]["f"].append(dist)

    report = {}
    selected_users = ["U13", "U15", "U17", "U23", "U37"]
    for mode in modes:
        gen = np.array(results[mode]["genuine"]) if results[mode]["genuine"] else np.array([0.0])
        forg = np.array(results[mode]["forgery"]) if results[mode]["forgery"] else np.array([1.0])
        report[mode] = {
            "global_eer": compute_eer(gen, forg),
            "by_group": {},
            "selected_users": {}
        }
        for grp, data in results[mode]["by_group"].items():
            g = np.array(data["g"]) if data["g"] else np.array([0.0])
            f = np.array(data["f"]) if data["f"] else np.array([1.0])
            report[mode]["by_group"][grp] = compute_eer(g, f)

        # per-user simple genuine accept rate at group threshold
        group_calib = json.loads((base / "Task2_Embedding_calibration_trunc_group.json").read_text(encoding="utf-8"))
        group_thresholds = {k: v["best_threshold"]["threshold"] for k, v in group_calib.get("groups", {}).items()} if group_calib else {}

        for u in selected_users:
            cent = phase_dir / "embeddings" / u / "centroid.npy"
            if not cent.exists():
                continue
            centroid = np.load(cent).astype(np.float32)
            # gather genuine distances for this user under this mode
            user_g = []
            for file in sorted(holdout_dir.glob(f"{u}*.npy")):
                arr = np.load(file, allow_pickle=False).astype(np.float32)
                tensor = preprocess_with_mode(arr, mode)
                emb = encoder.predict(np.expand_dims(tensor, 0), verbose=0)[0].astype(np.float32)
                user_g.append(float(np.linalg.norm(emb - centroid)))
            thr = group_thresholds.get(next((k for k,v in trunc_map_flat.items() if k==u), "parcial"), None)
            report[mode]["selected_users"][u] = {"n_genuine": len(user_g), "mean_genuine": float(np.mean(user_g)) if user_g else None, "genuine_samples": user_g, "group_threshold": thr}

    out_path = base / "Task2_Embedding_normalization_mode_compare_phaseB15.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Wrote report:", out_path)


if __name__ == "__main__":
    main()
