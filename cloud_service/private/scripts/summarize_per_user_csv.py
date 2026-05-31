import csv
import sys
from pathlib import Path

if len(sys.argv) < 2:
    print('Usage: summarize_per_user_csv.py <csv_path>')
    raise SystemExit(2)

p = Path(sys.argv[1])
if not p.exists():
    print('File not found:', p)
    raise SystemExit(2)

rows = []
with p.open(encoding='utf-8') as fh:
    reader = csv.DictReader(fh)
    for r in reader:
        rows.append(r)

n = len(rows)
improve = 0
worse = 0
same = 0
sum_delta = 0.0
count_delta = 0
for r in rows:
    v = r.get('delta_avg')
    if v in (None, '', 'None'):
        continue
    d = float(v)
    sum_delta += d
    count_delta += 1
    if d < 0:
        improve += 1
    elif d > 0:
        worse += 1
    else:
        same += 1

print('file:', p)
print('users_total:', n)
print('improved:', improve)
print('worsened:', worse)
print('unchanged:', same)
print('mean_delta_avg:', (sum_delta / count_delta) if count_delta else 'NA')
print('sum_delta_avg:', sum_delta)
print('count_with_delta:', count_delta)
