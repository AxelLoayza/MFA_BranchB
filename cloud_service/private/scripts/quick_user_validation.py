"""Quick per-user validation utility.

Usage examples:
  # quick validation on 5 trained users using holdout samples
  python quick_user_validation.py --use-holdout --n-users 5 --output ../Task2_Embedding/quick_validation.csv

Options:
  --user-ids   Comma-separated list of user IDs to test (overrides --n-users)
  --n-users    Number of trained users to test (defaults 5)
  --use-holdout  Use holdout samples (default True). If False, uses medoid samples.
  --threshold  Decision threshold (defaults to eer threshold found in enhanced eval, or 0.5656)
    --threshold-sigma  Per-user threshold = mean distance + sigma * std (defaults to 1.5)
    --min-genuine-samples  Flag users with fewer than this many enrollment genuines as needing more samples
    --min-centroid-margin  Flag users whose centroid margin to the closest other user is below this value
    --max-centroid-std  Flag users whose centroid spread is above this value
  --output     Output CSV path
"""
from pathlib import Path
import argparse
import json
import numpy as np
import csv
import sys

# ensure `src` is importable for fallback TripletEmbeddingModel
SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR = SCRIPT_DIR.parent / 'src'
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

BASE = Path(__file__).resolve().parent.parent / "Task2_Embedding"
EMB_DIR = BASE / "embeddings"
HOLDOUT_DIR = BASE / "holdout"
EVAL_PATH = BASE / "holdout_evaluation_enhanced.json"
PROTOTYPE_SUMMARY_PATH = BASE / "prototype_summary.json"
MODELS_DIR = BASE / "models"


def load_centroids():
    centroids = {}
    for udir in EMB_DIR.iterdir():
        if not udir.is_dir():
            continue
        cfile = udir / "centroid.npy"
        if cfile.exists():
            centroids[udir.name] = np.load(str(cfile)).astype(np.float32)
    return centroids


def load_prototype_summary():
    if not PROTOTYPE_SUMMARY_PATH.exists():
        return {}
    try:
        return json.loads(PROTOTYPE_SUMMARY_PATH.read_text(encoding='utf-8'))
    except Exception:
        return {}


def build_user_profile(user_id, centroids, prototype_summary, threshold_sigma, min_genuine_samples, min_centroid_margin, max_centroid_std):
    profile = dict(prototype_summary.get(user_id, {}))
    centroid = centroids.get(user_id)
    if centroid is None:
        return None

    mean_distance = float(profile.get('mean_distance_to_centroid', 0.0) or 0.0)
    std_distance = float(profile.get('std_distance_to_centroid', 0.0) or 0.0)
    genuine_samples = int(profile.get('genuine_samples', 0) or 0)

    nearest_other = None
    for other_user, other_centroid in centroids.items():
        if other_user == user_id:
            continue
        current = float(np.linalg.norm(centroid - other_centroid))
        if nearest_other is None or current < nearest_other:
            nearest_other = current

    centroid_margin = None if nearest_other is None else float(nearest_other - mean_distance)
    per_user_threshold = mean_distance + (threshold_sigma * std_distance)

    requires_more_samples = (
        genuine_samples < min_genuine_samples
        or (centroid_margin is not None and centroid_margin < min_centroid_margin)
        or std_distance > max_centroid_std
    )

    profile.update({
        'user_id': user_id,
        'genuine_samples': genuine_samples,
        'mean_distance_to_centroid': mean_distance,
        'std_distance_to_centroid': std_distance,
        'nearest_other_centroid_distance': nearest_other,
        'centroid_margin': centroid_margin,
        'per_user_threshold': per_user_threshold,
        'requires_more_samples': requires_more_samples,
    })
    return profile


def load_encoder():
    try:
        from tensorflow import keras
        keras.config.enable_unsafe_deserialization()
        encoder_path = MODELS_DIR / "task2_embedding_encoder.keras"
        if encoder_path.exists():
            return keras.models.load_model(str(encoder_path), safe_mode=False)
    except Exception:
        # best-effort: rebuild encoder and load weights if present
        try:
            import zipfile, tempfile
            from app.ml.embedding_model import TripletEmbeddingModel
            encoder_path = MODELS_DIR / "task2_embedding_encoder.keras"
            if not encoder_path.exists():
                return None
            tmp_model = TripletEmbeddingModel(input_shape=(400, 8), embedding_dim=128, margin=0.25)
            extracted_weight = None
            with zipfile.ZipFile(str(encoder_path), 'r') as archive:
                for member in archive.namelist():
                    if member.endswith('.h5') or member.endswith('.weights.h5'):
                        temp_dir = Path(tempfile.mkdtemp(prefix='task2_encoder_weights_'))
                        archive.extract(member, path=temp_dir)
                        extracted_weight = temp_dir / member
                        break
            if extracted_weight is None:
                return None
            tmp_model.encoder.load_weights(str(extracted_weight))
            return tmp_model.encoder
        except Exception:
            return None


def collect_holdout(centroids, holdout_summary):
    samples = []
    for f in HOLDOUT_DIR.iterdir():
        if f.suffix != '.npy':
            continue
        sid = f.stem
        meta = holdout_summary.get(sid)
        if not meta:
            continue
        user = meta.get('user_id')
        if user not in centroids:
            continue
        samples.append((sid, user, str(f)))
    return samples


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--user-ids', default=None)
    p.add_argument('--n-users', type=int, default=5)
    p.add_argument('--use-holdout', action='store_true')
    p.add_argument('--threshold', type=float, default=None)
    p.add_argument('--threshold-sigma', type=float, default=1.5, help='Per-user threshold scale: mean + sigma * std')
    p.add_argument('--min-genuine-samples', type=int, default=8, help='Flag users below this enrollment count')
    p.add_argument('--min-centroid-margin', type=float, default=0.15, help='Flag users below this centroid gap')
    p.add_argument('--max-centroid-std', type=float, default=0.20, help='Flag users above this centroid spread')
    p.add_argument('--output', default=str(BASE / 'quick_validation.csv'))
    p.add_argument('--plot', action='store_true', help='Save histograms and per-user bar chart to output dir')
    args = p.parse_args()

    if not BASE.exists():
        print('Task2_Embedding directory not found:', BASE)
        sys.exit(1)

    centroids = load_centroids()
    if not centroids:
        print('No centroids found in', EMB_DIR)
        sys.exit(1)

    prototype_summary = load_prototype_summary()

    # decide threshold
    thr = args.threshold
    if thr is None and EVAL_PATH.exists():
        try:
            data = json.loads(EVAL_PATH.read_text(encoding='utf-8'))
            thr = float(data.get('summary', {}).get('eer_threshold'))
        except Exception:
            thr = None
    if thr is None:
        thr = 0.5656570045080915

    encoder = load_encoder()
    if encoder is None:
        print('Encoder not found or could not be loaded; ensure models/task2_embedding_encoder.keras exists')
        sys.exit(1)

    # choose users
    if args.user_ids:
        user_list = [u.strip() for u in args.user_ids.split(',') if u.strip() in centroids]
    else:
        user_list = sorted(list(centroids.keys()))[:args.n_users]

    holdout_summary = {}
    hs_path = HOLDOUT_DIR / 'holdout_summary.json'
    if hs_path.exists():
        holdout_summary = json.loads(hs_path.read_text(encoding='utf-8'))

    user_profiles = {
        user_id: build_user_profile(
            user_id,
            centroids,
            prototype_summary,
            args.threshold_sigma,
            args.min_genuine_samples,
            args.min_centroid_margin,
            args.max_centroid_std,
        )
        for user_id in user_list
        if user_id in centroids
    }

    # collect samples
    samples = []
    if args.use_holdout:
        all_hold = collect_holdout(centroids, holdout_summary)
        # filter by selected users
        all_hold = [s for s in all_hold if s[1] in user_list]
        samples = all_hold
    else:
        print('Non-holdout medoid sampling not implemented; use --use-holdout')
        sys.exit(1)

    if not samples:
        print('No holdout samples found for selected users')
        sys.exit(1)

    rows = []
    per_user = {u: {'g_total': 0, 'g_accept': 0} for u in user_list}
    for sid, user, path in samples:
        tensor = np.load(path).astype(np.float32)
        if tensor.ndim == 2:
            inp = np.expand_dims(tensor, axis=0)
        else:
            inp = tensor
        emb = encoder.predict(inp, verbose=0)[0]
        cent = centroids[user]
        d_true = float(np.linalg.norm(emb - cent))
        other = [c for u, c in centroids.items() if u != user]
        d_other = float(min(np.linalg.norm(emb - c) for c in other)) if other else None
        profile = user_profiles.get(user, {})
        user_thr = float(profile.get('per_user_threshold', thr) or thr)
        decision = d_true <= user_thr
        label = holdout_summary.get(sid, {}).get('sample_label', 'genuine')
        rows.append({
            'sample_id': sid,
            'user_id': user,
            'label': label,
            'dist_true': d_true,
            'dist_nearest_other': d_other,
            'user_threshold': user_thr,
            'decision': decision,
            'requires_more_samples': bool(profile.get('requires_more_samples', False)),
        })
        if label == 'genuine':
            per_user[user]['g_total'] += 1
            if decision:
                per_user[user]['g_accept'] += 1

    # write CSV
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open('w', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=['sample_id','user_id','label','dist_true','dist_nearest_other','user_threshold','decision','requires_more_samples'])
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    # print summary
    overall = {'tested_users': len(user_list), 'threshold': thr}
    print('Quick validation saved to', out_path)
    print('Threshold used:', thr)
    for u in user_list:
        profile = user_profiles.get(u, {})
        if profile:
            print(
                f"{u}: profile mean={profile.get('mean_distance_to_centroid', 0.0):.4f} "
                f"std={profile.get('std_distance_to_centroid', 0.0):.4f} "
                f"margin={profile.get('centroid_margin', 0.0):.4f} "
                f"user_thr={profile.get('per_user_threshold', thr):.4f} "
                f"requires_more_samples={profile.get('requires_more_samples', False)}"
            )
        info = per_user.get(u)
        if info and info['g_total']>0:
            rate = info['g_accept']/info['g_total']
            print(f'{u}: genuine accepted {info["g_accept"]}/{info["g_total"]} -> {rate:.2%}')
        else:
            print(f'{u}: no holdout genuines found')

    if args.plot:
        try:
            import matplotlib.pyplot as plt
            import numpy as _np
        except Exception as e:
            print('matplotlib not available, skipping plots:', e)
            return

        # read CSV rows we already have in `rows`
        genuines = [r for r in rows if r['label']=='genuine']
        forgeries = [r for r in rows if r['label']!='genuine']
        fig_path = out_path.parent / 'quick_validation_hist.png'
        plt.figure(figsize=(8,5))
        if genuines:
            plt.hist([r['dist_true'] for r in genuines], bins=30, alpha=0.6, label='genuine')
        if forgeries:
            plt.hist([r['dist_true'] for r in forgeries], bins=30, alpha=0.6, label='forgery')
        plt.axvline(x=thr, color='k', linestyle='--', label=f'threshold={thr:.3f}')
        plt.xlabel('Distance to true centroid')
        plt.ylabel('Count')
        plt.legend()
        plt.title('Distribution of dist_true (genuine vs forgeries)')
        plt.tight_layout()
        plt.savefig(str(fig_path))
        print('Histogram saved to', fig_path)

        # per-user bar chart of acceptance rates
        users = []
        rates = []
        for u in user_list:
            info = per_user.get(u, {})
            total = info.get('g_total',0)
            acc = info.get('g_accept',0)
            users.append(u)
            rates.append((acc/total) if total>0 else None)

        fig2 = out_path.parent / 'quick_validation_per_user.png'
        plt.figure(figsize=(10,4))
        x = range(len(users))
        vals = [r if r is not None else 0 for r in rates]
        plt.bar(x, vals)
        plt.xticks(x, users, rotation=45)
        plt.ylim(0,1)
        plt.ylabel('Genuine acceptance rate')
        plt.title('Per-user genuine acceptance rate')
        plt.tight_layout()
        plt.savefig(str(fig2))
        print('Per-user bar chart saved to', fig2)


if __name__ == '__main__':
    main()
