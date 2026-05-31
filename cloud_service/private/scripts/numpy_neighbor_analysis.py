"""
NumPy-based neighbor/centroid analysis fallback.

Compares genuine embeddings against stored centroids without importing TensorFlow.
Generates per-user reports indicating how many genuine samples are closer to other
centroids than to their own centroid (confusion risk).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def build_parser():
    p = argparse.ArgumentParser(description="NumPy neighbor/centroid analysis")
    p.add_argument("--user-id", default=None, help="User to analyze (e.g. U36). If omitted, run global summary")
    p.add_argument("--embedding-root", default=None, help="Task2_Embedding root (auto-detected if omitted)")
    p.add_argument("--output-dir", default=None, help="Directory to write reports")
    p.add_argument("--top-k", type=int, default=8, help="Top-k nearest centroids to report per sample")
    return p


def workspace_base_from_script(script_path: Path) -> Path:
    # script is at .../cloud_service/private/scripts, workspace root is three levels up
    return script_path.parents[3]


def load_prototypes(embedding_root: Path) -> dict:
    proto_path = embedding_root / "prototype_summary.json"
    return json.loads(proto_path.read_text(encoding="utf-8"))


def analyze_user(user_id: str, embedding_root: Path, output_dir: Path, top_k: int = 8) -> dict:
    emb_dir = embedding_root / "embeddings" / user_id
    if not emb_dir.exists():
        raise SystemExit(f"Embeddings folder not found for {user_id}: {emb_dir}")

    centroid_path = emb_dir / "centroid.npy"
    genuine_path = emb_dir / "genuine_embeddings.npy"
    if not centroid_path.exists() or not genuine_path.exists():
        raise SystemExit(f"Missing centroid/genuine embeddings for {user_id}")

    centroid = np.load(str(centroid_path))
    genuine = np.load(str(genuine_path))

    prototype_summary = load_prototypes(embedding_root)
    centroid_map = {u: np.asarray(payload["centroid"], dtype=np.float32) for u, payload in prototype_summary.items() if "centroid" in payload}

    results = {
        "user_id": user_id,
        "n_genuine": int(genuine.shape[0]),
        "n_confused": 0,
        "samples": [],
    }

    for i, emb in enumerate(genuine):
        dists = {}
        for u, c in centroid_map.items():
            d = float(np.linalg.norm(emb - c))
            dists[u] = d

        sorted_neighbors = sorted(dists.items(), key=lambda t: t[1])
        own_dist = dists.get(user_id, float("inf"))
        nearest_other = next((d for u, d in sorted_neighbors if u != user_id), None)

        confused = False
        if nearest_other is not None and nearest_other < own_dist:
            confused = True
            results["n_confused"] += 1

        sample_entry = {
            "index": i,
            "own_distance": own_dist,
            "nearest_other_distance": nearest_other,
            "confused": confused,
            "top_k": [{"user_id": u, "distance": d} for u, d in sorted_neighbors[:top_k]],
        }
        results["samples"].append(sample_entry)

    # write report
    report_path = output_dir / f"{user_id.lower()}_numpy_neighbors.json"
    report_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    # quick plot: bar of confused vs ok
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(["ok", "confused"], [results["n_genuine"] - results["n_confused"], results["n_confused"]], color=["#4CAF50", "#E45756"])
    ax.set_title(f"{user_id} genuine samples: confused vs ok")
    ax.set_ylabel("count")
    fig.tight_layout()
    plot_path = output_dir / f"{user_id.lower()}_numpy_confusion.png"
    fig.savefig(plot_path, dpi=160)
    plt.close(fig)

    return {"report": str(report_path), "plot": str(plot_path)}


def analyze_all(embedding_root: Path, output_dir: Path, top_k: int = 8) -> dict:
    proto = load_prototypes(embedding_root)
    users = sorted(proto.keys())
    summary = {"users": {}, "total_genuine": 0, "total_confused": 0}
    for u in users:
        emb_dir = embedding_root / "embeddings" / u
        centroid_path = emb_dir / "centroid.npy"
        genuine_path = emb_dir / "genuine_embeddings.npy"
        if not centroid_path.exists() or not genuine_path.exists():
            continue
        genuine = np.load(str(genuine_path))
        res = analyze_user(u, embedding_root, output_dir, top_k=top_k)
        report = json.loads(Path(res["report"]).read_text(encoding="utf-8"))
        summary["users"][u] = {"n_genuine": report["n_genuine"], "n_confused": report["n_confused"], "confusion_rate": report["n_confused"] / max(1, report["n_genuine"]) }
        summary["total_genuine"] += report["n_genuine"]
        summary["total_confused"] += report["n_confused"]

    summary_path = output_dir / "numpy_neighbor_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"summary": str(summary_path)}


def main():
    args = build_parser().parse_args()
    script_path = Path(__file__).resolve()
    workspace_root = workspace_base_from_script(script_path)
    embedding_root = Path(args.embedding_root) if args.embedding_root else (workspace_root / "cloud_service" / "private" / "Task2_Embedding")
    output_dir = Path(args.output_dir) if args.output_dir else (embedding_root / "diagnostics")
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.user_id:
        res = analyze_user(args.user_id, embedding_root, output_dir, top_k=args.top_k)
        print(json.dumps(res, ensure_ascii=False))
    else:
        res = analyze_all(embedding_root, output_dir, top_k=args.top_k)
        print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
