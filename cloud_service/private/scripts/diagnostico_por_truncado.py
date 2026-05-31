#!/usr/bin/env python3
"""Diagnóstico: calcula EER agrupado por nivel de truncamiento.

Lee `holdout_evaluation_enhanced.json` (estructura `per_sample`) y
`diagnostics/resample_truncation_summary.json` y escribe un resumen JSON.
"""
import argparse
import json
import os
import numpy as np


def load_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def compute_eer(genuine_scores, impostor_scores, n_steps=1000):
    if len(genuine_scores) == 0 or len(impostor_scores) == 0:
        return None
    all_scores = np.concatenate([genuine_scores, impostor_scores])
    lo, hi = float(np.min(all_scores)), float(np.max(all_scores))
    thresholds = np.linspace(lo, hi, n_steps)
    best_idx = None
    best_diff = 1.0
    best_far = None
    best_frr = None
    for i, t in enumerate(thresholds):
        # FAR: fraction of impostors accepted (dist <= t)
        far = np.mean(np.array(impostor_scores) <= t)
        # FRR: fraction of genuines rejected (dist > t)
        frr = np.mean(np.array(genuine_scores) > t)
        diff = abs(far - frr)
        if diff < best_diff:
            best_diff = diff
            best_idx = i
            best_far = far
            best_frr = frr
    if best_idx is None:
        return None
    # approximate EER as average of FAR and FRR at operating point
    return float((best_far + best_frr) / 2.0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--holdout', default=os.path.join('cloud_service','private','Task2_Embedding','holdout_evaluation_enhanced.json'))
    p.add_argument('--truncation', default=os.path.join('cloud_service','private','Task2_Embedding','diagnostics','resample_truncation_summary.json'))
    p.add_argument('--out', default=os.path.join('cloud_service','private','Task2_Embedding','diagnostics','diagnostico_por_truncado.json'))
    args = p.parse_args()

    holdout = load_json(args.holdout)
    trunc = load_json(args.truncation)

    # map sample -> user and score
    per_sample = holdout.get('per_sample', {})

    # build per-user lists
    users = {}
    for sid, entry in per_sample.items():
        uid = entry.get('user_id')
        label = entry.get('label')
        dist = entry.get('dist_true')
        if uid is None or dist is None:
            continue
        u = users.setdefault(uid, {'genuine': [], 'impostor': []})
        if label == 'genuine':
            u['genuine'].append(float(dist))
        else:
            u['impostor'].append(float(dist))

    users_100 = []
    users_partial = []
    users_none = []
    for uid, stats in trunc.items():
        frac = float(stats.get('frac_truncated', 0.0))
        if frac >= 0.999:
            users_100.append(uid)
        elif frac > 0.0:
            users_partial.append(uid)
        else:
            users_none.append(uid)

    def eer_group(user_list):
        gs = []
        is_ = []
        for uid in user_list:
            if uid not in users:
                continue
            gs.extend(users[uid]['genuine'])
            is_.extend(users[uid]['impostor'])
        if not gs or not is_:
            return None
        return compute_eer(np.array(gs), np.array(is_))

    results = {
        'global_eer': float(holdout.get('summary', {}).get('eer', None)),
        'n_total_users': len(trunc),
        'users_100pct_truncated': users_100,
        'users_partial_truncated': users_partial,
        'users_not_truncated': users_none,
        'eer_100pct_truncated': eer_group(users_100),
        'eer_partial_truncated': eer_group(users_partial),
        'eer_not_truncated': eer_group(users_none),
    }

    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print('Wrote', args.out)
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
