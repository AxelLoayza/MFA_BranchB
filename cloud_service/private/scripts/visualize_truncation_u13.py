from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

workspace = Path.cwd()
base = workspace / "cloud_service" / "private"
dataset = base / "Dataset Task2"

sample_id = "U13S11"
txt = dataset / f"{sample_id}.TXT"
if not txt.exists():
    raise SystemExit(f"Sample not found: {txt}")

# Load: assume header then columns x y t p
data = np.loadtxt(txt, skiprows=1)
xy = data[:, :2]

import sys
SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from app.preprocessing import resample_to_frequency, smooth_coordinates, extract_advanced_features, intelligent_truncate

resampled = resample_to_frequency(data, target_freq=100)
smoothed = smooth_coordinates(resampled)
features = extract_advanced_features(smoothed)

truncated, indices = intelligent_truncate(features, target=400)

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
axes[0].plot(xy[:,0], xy[:,1], marker='.', linestyle='-', alpha=0.7)
axes[0].set_title(f"Raw XY: {sample_id}")

axes[1].plot(resampled[:,0], resampled[:,1], marker='.', linestyle='-', alpha=0.7)
axes[1].set_title("Resampled (100Hz)")

# mark truncated region on resampled
valid_start = indices[0] if indices else 0
valid_end = indices[-1] if indices else len(resampled)-1
axes[2].plot(smoothed[:,0], smoothed[:,1], color='gray', alpha=0.5)
axes[2].plot(smoothed[valid_start:valid_end+1,0], smoothed[valid_start:valid_end+1,1], color='green')
axes[2].set_title("Smoothed + truncated (green)")

out = base / f"{sample_id}_truncation_visualization.png"
fig.tight_layout()
fig.savefig(out, dpi=150)
print("Wrote:", out)
