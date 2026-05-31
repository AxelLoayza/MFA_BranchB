from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


SAMPLES = [
    ("U37S12", "genuine"),
    ("U37S31", "skilled forgery"),
    ("U37S32", "skilled forgery"),
]


def load_signature(path: Path) -> np.ndarray:
    lines = path.read_text(encoding="utf-8").splitlines()
    n_points = int(lines[0].strip())
    data = np.array([[float(value) for value in line.split()] for line in lines[1 : n_points + 1]], dtype=np.float32)
    return data


def main() -> int:
    workspace_root = Path(__file__).resolve().parents[3]
    dataset_dir = workspace_root / "cloud_service" / "private" / "Dataset Task2"
    out_dir = workspace_root / "cloud_service" / "private" / "Task2_Embedding_global_conservative_ft_1e6" / "diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)

    for ax, (sample_id, label) in zip(axes, SAMPLES, strict=True):
        raw_path = dataset_dir / f"{sample_id}.TXT"
        data = load_signature(raw_path)
        x = data[:, 0]
        y = data[:, 1]
        t = np.arange(len(data), dtype=np.float32)

        ax.plot(x, y, linewidth=1.4, color="#1f77b4")
        ax.scatter(x, y, c=t, cmap="viridis", s=10, alpha=0.85)
        ax.set_title(f"{sample_id}\n{label}")
        ax.set_aspect("equal", adjustable="box")
        ax.invert_yaxis()
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.grid(alpha=0.2)

    fig.suptitle("U37 signature drawings")
    out_path = out_dir / "u37_samples_drawings.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
