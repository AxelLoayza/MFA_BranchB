from __future__ import annotations

from pathlib import Path
import argparse
import csv
import json
import statistics

import numpy as np


def parse_core_fields_npy(path: Path) -> tuple[int | None, float | None]:
    """Return (raw_points, duration_ms) from a core-fields .npy matrix (x,y,t,p)."""
    if not path.exists():
        return None, None
    arr = np.load(path, allow_pickle=False)
    if arr.ndim != 2 or arr.shape[1] < 3:
        return None, None
    raw_points = int(arr.shape[0])
    t = arr[:, 2].astype(np.float32)
    duration_ms = float(t[-1] - t[0]) if len(t) >= 2 else 0.0
    return raw_points, duration_ms


def processed_active_len(npy_path: Path, eps: float = 1e-8) -> int:
    arr = np.load(npy_path, allow_pickle=False)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2:
        return 0
    row_active = np.any(np.abs(arr) > eps, axis=1)
    return int(row_active.sum())


def processed_feature_profile(npy_path: Path, active_len: int) -> dict[str, float | None]:
    """Aggregate simple channel statistics over active region of 8-feature tensor."""
    arr = np.load(npy_path, allow_pickle=False)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2 or arr.shape[1] < 8:
        return {
            "curvature_abs_mean": None,
            "theta_abs_mean": None,
            "v_mag_mean": None,
            "pressure_mean": None,
        }

    end = max(1, min(active_len, arr.shape[0]))
    active = arr[:end, :]

    return {
        "curvature_abs_mean": float(np.mean(np.abs(active[:, 6]))),
        "theta_abs_mean": float(np.mean(np.abs(active[:, 5]))),
        "v_mag_mean": float(np.mean(active[:, 4])),
        "pressure_mean": float(np.mean(active[:, 7])),
    }


def mean_or_none(values: list[float]) -> float | None:
    return float(statistics.fmean(values)) if values else None


def std_or_none(values: list[float]) -> float | None:
    return float(statistics.pstdev(values)) if len(values) > 1 else 0.0 if len(values) == 1 else None


def run(model_root: Path, out_dir: Path, core_fields_root: Path) -> dict:
    holdout_dir = model_root / "holdout"
    summary_path = holdout_dir / "holdout_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing holdout summary: {summary_path}")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    by_user: dict[str, dict[str, list[dict]]] = {}

    for sample_id, meta in summary.items():
        user_id = meta.get("user_id")
        label = meta.get("sample_label", "unknown")
        source = meta.get("source")
        npy_path = holdout_dir / f"{sample_id}.npy"
        if not user_id or not source or not npy_path.exists():
            continue

        core_fields_path = core_fields_root / user_id / f"{sample_id}.npy"
        raw_points, duration_ms = parse_core_fields_npy(core_fields_path)

        # Fallback: if core-fields artifact is missing, compute only with holdout tensor.
        if raw_points is None:
            raw_points = 0
        if duration_ms is None:
            duration_ms = None
        active_len = processed_active_len(npy_path)

        rec = {
            "sample_id": sample_id,
            "user_id": user_id,
            "label": label,
            "core_fields_path": str(core_fields_path),
            "raw_points": raw_points,
            "duration_ms": duration_ms,
            "active_len": active_len,
            "is_saturated_400": bool(active_len >= 400),
        }
        rec.update(processed_feature_profile(npy_path, active_len))

        by_user.setdefault(user_id, {}).setdefault(label, []).append(rec)

    user_rows = []
    for user_id, class_map in sorted(by_user.items()):
        g = class_map.get("genuine", [])
        f = class_map.get("skilled_forgery", [])

        g_dur = [r["duration_ms"] for r in g if r["duration_ms"] is not None]
        f_dur = [r["duration_ms"] for r in f if r["duration_ms"] is not None]
        g_pts = [float(r["raw_points"]) for r in g if r["raw_points"] is not None]
        f_pts = [float(r["raw_points"]) for r in f if r["raw_points"] is not None]
        g_act = [float(r["active_len"]) for r in g]
        f_act = [float(r["active_len"]) for r in f]

        g_sat = [1.0 if r["is_saturated_400"] else 0.0 for r in g]
        f_sat = [1.0 if r["is_saturated_400"] else 0.0 for r in f]

        g_curv = [r["curvature_abs_mean"] for r in g if r["curvature_abs_mean"] is not None]
        f_curv = [r["curvature_abs_mean"] for r in f if r["curvature_abs_mean"] is not None]
        g_theta = [r["theta_abs_mean"] for r in g if r["theta_abs_mean"] is not None]
        f_theta = [r["theta_abs_mean"] for r in f if r["theta_abs_mean"] is not None]
        g_vmag = [r["v_mag_mean"] for r in g if r["v_mag_mean"] is not None]
        f_vmag = [r["v_mag_mean"] for r in f if r["v_mag_mean"] is not None]
        g_press = [r["pressure_mean"] for r in g if r["pressure_mean"] is not None]
        f_press = [r["pressure_mean"] for r in f if r["pressure_mean"] is not None]

        row = {
            "user_id": user_id,
            "genuine_n": len(g),
            "forgery_n": len(f),
            "genuine_duration_ms_mean": mean_or_none(g_dur),
            "forgery_duration_ms_mean": mean_or_none(f_dur),
            "genuine_duration_ms_std": std_or_none(g_dur),
            "forgery_duration_ms_std": std_or_none(f_dur),
            "duration_diff_ms_f_minus_g": (mean_or_none(f_dur) - mean_or_none(g_dur)) if g_dur and f_dur else None,
            "genuine_raw_points_mean": mean_or_none(g_pts),
            "forgery_raw_points_mean": mean_or_none(f_pts),
            "raw_points_diff_f_minus_g": (mean_or_none(f_pts) - mean_or_none(g_pts)) if g_pts and f_pts else None,
            "genuine_active_len_mean": mean_or_none(g_act),
            "forgery_active_len_mean": mean_or_none(f_act),
            "active_len_diff_f_minus_g": (mean_or_none(f_act) - mean_or_none(g_act)) if g_act and f_act else None,
            "genuine_sat400_rate": mean_or_none(g_sat),
            "forgery_sat400_rate": mean_or_none(f_sat),
            "sat400_rate_diff_f_minus_g": (mean_or_none(f_sat) - mean_or_none(g_sat)) if g_sat and f_sat else None,
            "curvature_abs_mean_diff_f_minus_g": (mean_or_none(f_curv) - mean_or_none(g_curv)) if g_curv and f_curv else None,
            "theta_abs_mean_diff_f_minus_g": (mean_or_none(f_theta) - mean_or_none(g_theta)) if g_theta and f_theta else None,
            "v_mag_mean_diff_f_minus_g": (mean_or_none(f_vmag) - mean_or_none(g_vmag)) if g_vmag and f_vmag else None,
            "pressure_mean_diff_f_minus_g": (mean_or_none(f_press) - mean_or_none(g_press)) if g_press and f_press else None,
        }
        user_rows.append(row)

    # Sort by strongest absolute duration asymmetry first.
    user_rows_sorted = sorted(
        user_rows,
        key=lambda r: abs(r["duration_diff_ms_f_minus_g"]) if r["duration_diff_ms_f_minus_g"] is not None else -1,
        reverse=True,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "duration_asymmetry_by_user.csv"
    json_path = out_dir / "duration_asymmetry_by_user.json"

    fields = list(user_rows_sorted[0].keys()) if user_rows_sorted else []
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in user_rows_sorted:
            writer.writerow(row)

    payload = {
        "model_root": str(model_root),
        "users_analyzed": len(user_rows_sorted),
        "rows": user_rows_sorted,
        "top_abs_duration_diff": user_rows_sorted[:10],
        "bottom_abs_duration_diff": list(reversed(user_rows_sorted[-10:])),
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({
        "csv": str(csv_path),
        "json": str(json_path),
        "users": len(user_rows_sorted),
    }, ensure_ascii=False, indent=2))

    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-root", required=True)
    parser.add_argument("--core-fields-root", default="cloud_service/private/Task2_CoreFields")
    parser.add_argument("--out-dir", default="cloud_service/private/Task2_Reports/duration_asymmetry")
    args = parser.parse_args()

    run(Path(args.model_root), Path(args.out_dir), Path(args.core_fields_root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
