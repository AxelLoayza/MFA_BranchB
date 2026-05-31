"""
Generate diagnostics (NumPy neighbor analysis) for the top-N problematic users
based on `numpy_neighbor_summary.json` confusion_rate.
"""
from pathlib import Path
import json
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = Path.cwd()
EMB_DIAGN = WORKSPACE_ROOT / "cloud_service" / "private" / "Task2_Embedding" / "diagnostics"
SUMMARY_PATH = EMB_DIAGN / "numpy_neighbor_summary.json"

if not SUMMARY_PATH.exists():
    raise SystemExit(f"Summary not found: {SUMMARY_PATH}")

summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
users = summary.get("users", {})
sorted_users = sorted(users.items(), key=lambda kv: kv[1].get("confusion_rate", 0), reverse=True)

N = 10
top = [u for u, _ in sorted_users[:N]]

print(f"Top {N} problematic users: {top}")

# Call the numpy analysis script for each user
import subprocess
PY = sys.executable
SCRIPT = SCRIPT_DIR / "numpy_neighbor_analysis.py"
out = {}
for u in top:
    print(f"Running analysis for {u}...")
    cmd = [PY, str(SCRIPT), "--user-id", u, "--output-dir", str(EMB_DIAGN)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"Error running for {u}:", proc.stderr)
        out[u] = {"error": proc.stderr}
    else:
        # report file path
        report = EMB_DIAGN / f"{u.lower()}_numpy_neighbors.json"
        out[u] = {"report": str(report)}

report_path = EMB_DIAGN / "top_users_diagnostics.json"
report_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print("Wrote:", report_path)
