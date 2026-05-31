from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import sys

WORK = Path.cwd()
BASE = WORK / "cloud_service" / "private"
DATA = BASE / "Dataset Task2"

SRC_DIR = BASE / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from app.preprocessing import resample_to_frequency, smooth_coordinates, extract_advanced_features, intelligent_truncate

def load_raw(sample_id: str):
    f = DATA / f"{sample_id}.TXT"
    if not f.exists():
        raise FileNotFoundError(f)
    return np.loadtxt(f, skiprows=1)

def process(arr):
    res = resample_to_frequency(arr, target_freq=100)
    smooth = smooth_coordinates(res)
    feats = extract_advanced_features(smooth)
    trunc, idx = intelligent_truncate(feats, target=400)
    return {
        'raw_xy': arr[:, :2],
        'resampled_xy': res[:, :2],
        'smoothed_xy': smooth[:, :2],
        'truncated_xy': smooth[idx[0]:idx[-1]+1, :2] if idx else smooth[:, :2],
        'trunc_indices': idx,
    }

sample = 'U13S11'
medoid = 'U13S15'

data_s = load_raw(sample)
data_m = load_raw(medoid)

proc_s = process(data_s)
proc_m = process(data_m)

fig, axes = plt.subplots(2, 3, figsize=(18, 10))

axes[0,0].plot(proc_s['raw_xy'][:,0], proc_s['raw_xy'][:,1], marker='.', linestyle='-')
axes[0,0].set_title(f"{sample} raw")
axes[0,1].plot(proc_s['resampled_xy'][:,0], proc_s['resampled_xy'][:,1], marker='.', linestyle='-')
axes[0,1].set_title(f"{sample} resampled (100Hz)")
axes[0,2].plot(proc_s['smoothed_xy'][:,0], proc_s['smoothed_xy'][:,1], color='gray', alpha=0.5)
axes[0,2].plot(proc_s['truncated_xy'][:,0], proc_s['truncated_xy'][:,1], color='green')
axes[0,2].set_title(f"{sample} smoothed + truncated")

axes[1,0].plot(proc_m['raw_xy'][:,0], proc_m['raw_xy'][:,1], marker='.', linestyle='-')
axes[1,0].set_title(f"{medoid} raw (medoid)")
axes[1,1].plot(proc_m['resampled_xy'][:,0], proc_m['resampled_xy'][:,1], marker='.', linestyle='-')
axes[1,1].set_title(f"{medoid} resampled (100Hz)")
axes[1,2].plot(proc_m['smoothed_xy'][:,0], proc_m['smoothed_xy'][:,1], color='gray', alpha=0.5)
axes[1,2].plot(proc_m['truncated_xy'][:,0], proc_m['truncated_xy'][:,1], color='blue')
axes[1,2].set_title(f"{medoid} smoothed + truncated")

# overlay: smoothed truncated both
fig2, ax2 = plt.subplots(figsize=(7,7))
ax2.plot(proc_s['truncated_xy'][:,0], proc_s['truncated_xy'][:,1], color='green', label=sample)
ax2.plot(proc_m['truncated_xy'][:,0], proc_m['truncated_xy'][:,1], color='blue', label=medoid)
ax2.set_title('Overlay truncated smoothed (green = sample, blue = medoid)')
ax2.legend()

out1 = BASE / f"{sample}_{medoid}_comparison.png"
out2 = BASE / f"{sample}_{medoid}_overlay.png"
fig.tight_layout()
fig.savefig(out1, dpi=160)
fig2.tight_layout()
fig2.savefig(out2, dpi=160)
print('Wrote', out1, out2)
