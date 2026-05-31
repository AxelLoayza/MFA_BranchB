from pathlib import Path
import json
import csv

BASE = Path.cwd() / "cloud_service" / "private"
SUMMARY = BASE / "truncation_comparison" / "summary.json"
OUT = BASE / "truncation_comparison" / "truncation_comparison_summary.csv"

data = json.loads(SUMMARY.read_text(encoding='utf-8'))

rows = []
for item in data:
    uid = item.get('user_id')
    r = item.get('results', {})
    ia = r.get('intelligent', {}).get('dtw')
    pb = r.get('preserve_tail', {}).get('dtw')
    if ia is None or pb is None:
        better = 'unknown'
        delta = ''
    else:
        if abs(ia - pb) < 1e-6:
            better = 'equal'
        elif ia < pb:
            better = 'intelligent'
        else:
            better = 'preserve_tail'
        delta = float(pb) - float(ia)
    rows.append({"user_id": uid, "dtw_intelligent": ia, "dtw_preserve_tail": pb, "better": better, "delta_preserve_minus_intelligent": delta})

with open(OUT, 'w', newline='', encoding='utf-8') as fh:
    writer = csv.DictWriter(fh, fieldnames=["user_id", "dtw_intelligent", "dtw_preserve_tail", "better", "delta_preserve_minus_intelligent"])
    writer.writeheader()
    for r in rows:
        writer.writerow(r)

print(f"Wrote: {OUT}")
