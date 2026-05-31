import json
import math
import random
from pathlib import Path
import numpy as np


BASE = Path(__file__).resolve().parents[1]
EMBED_DIR = BASE / "Task2_Embedding" / "embeddings"
DIAG = BASE / "Task2_Embedding" / "diagnostics"
OUT_DIR = Path(__file__).resolve().parent / "../group_calibration_out"


def load_user_embeddings(user_id: str):
    user_dir = EMBED_DIR / user_id
    if not user_dir.exists():
        return None
    cent = np.load(user_dir / "centroid.npy")
    genu = np.load(user_dir / "genuine_embeddings.npy")
    return cent, genu


def group_users_by_length(short_th=200, long_th=350):
    summary_path = DIAG / "resample_truncation_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing diagnostics: {summary_path}")
    s = json.loads(summary_path.read_text())
    groups = {"short": [], "medium": [], "long": []}
    for uid, info in s.items():
        length = info.get("median_resampled_len", 0)
        if length < short_th:
            groups["short"].append(uid)
        elif length <= long_th:
            groups["medium"].append(uid)
        else:
            groups["long"].append(uid)
    return groups


def compute_dists_for_user(centroid: np.ndarray, embeddings: np.ndarray):
    # L2 distance
    dif = embeddings - centroid[np.newaxis, :]
    d = np.linalg.norm(dif, axis=1)
    return d


def evaluate_threshold_for_users(users, threshold, user_data, impostor_pool_for_eval=None):
    # user_data: dict uid -> (cent, embeddings)
    frs = []
    fars = []
    for uid in users:
        cent, genu = user_data[uid]
        gd = compute_dists_for_user(cent, genu)
        # impostors: embeddings from other users
        if impostor_pool_for_eval is None:
            impostor_embeddings = []
            for ou in user_data:
                if ou == uid:
                    continue
                impostor_embeddings.append(user_data[ou][1])
            if not impostor_embeddings:
                id_emb = np.empty((0, cent.shape[0]))
            else:
                id_emb = np.vstack(impostor_embeddings)
        else:
            id_emb = impostor_pool_for_eval

        if id_emb.shape[0] == 0:
            imp_d = np.array([])
        else:
            imp_d = compute_dists_for_user(cent, id_emb)

        fr = float((gd > threshold).mean()) if gd.size else 0.0
        fa = float((imp_d <= threshold).mean()) if imp_d.size else 0.0
        frs.append(fr)
        fars.append(fa)
    return float(np.mean(frs)), float(np.mean(fars))


def find_best_percentile(train_users, user_data, p_range=None):
    if p_range is None:
        p_range = list(range(50, 100))
    # build train genuine distances pool
    all_train_gd = []
    for uid in train_users:
        cent, genu = user_data[uid]
        d = compute_dists_for_user(cent, genu)
        all_train_gd.extend(d.tolist())
    all_train_gd = np.array(all_train_gd)
    best = None
    best_score = 1e9
    for p in p_range:
        thr = float(np.percentile(all_train_gd, p))
        fr, fa = evaluate_threshold_for_users(train_users, thr, user_data)
        score = abs(fr - fa)
        if score < best_score:
            best_score = score
            best = {"percentile": p, "threshold": thr, "fr_train": fr, "fa_train": fa}
    return best


def run_calibration(out_dir: Path = None, seed=42):
    random.seed(seed)
    np.random.seed(seed)
    out_dir = Path(out_dir or OUT_DIR).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    groups = group_users_by_length()
    results = {}
    for gname, users in groups.items():
        if not users:
            results[gname] = {"error": "no users"}
            continue
        users = sorted(users)
        n = len(users)
        k = max(1, math.ceil(0.7 * n))
        train = set(random.sample(users, k))
        hold = [u for u in users if u not in train]

        # load data for train+hold evaluation (impostor pools)
        user_data = {}
        for u in users:
            ld = load_user_embeddings(u)
            if ld is None:
                continue
            user_data[u] = ld

        if len(user_data) < 2:
            results[gname] = {"error": "not enough users with embeddings"}
            continue

        best = find_best_percentile(list(train), user_data)

        # evaluate on holdout
        thr = best["threshold"]
        fr_hold, fa_hold = evaluate_threshold_for_users(hold, thr, user_data)

        results[gname] = {
            "n_users": n,
            "train_users": list(train),
            "holdout_users": hold,
            "best_percentile": best["percentile"],
            "threshold": best["threshold"],
            "train_fr": best["fr_train"],
            "train_fa": best["fa_train"],
            "hold_fr": fr_hold,
            "hold_fa": fa_hold,
        }

        # write per-group CSV summarizing holdout per-user
        lines = ["user,hold_fr,hold_fa"]
        for u in hold:
            if u not in user_data:
                continue
            cent, genu = user_data[u]
            gd = compute_dists_for_user(cent, genu)
            # impostors are all other users' embeddings except u
            imp_embs = [user_data[o][1] for o in user_data if o != u]
            if imp_embs:
                imp_embs = np.vstack(imp_embs)
                imp_d = compute_dists_for_user(cent, imp_embs)
            else:
                imp_d = np.array([])
            lfr = float((gd > thr).mean()) if gd.size else 0.0
            lfa = float((imp_d <= thr).mean()) if imp_d.size else 0.0
            lines.append(f"{u},{lfr:.4f},{lfa:.4f}")
        (out_dir / f"{gname}_holdout_summary.csv").write_text("\n".join(lines))

    (out_dir / "group_calibration_summary.json").write_text(json.dumps(results, indent=2))
    print("Wrote:", out_dir)


if __name__ == "__main__":
    run_calibration()
