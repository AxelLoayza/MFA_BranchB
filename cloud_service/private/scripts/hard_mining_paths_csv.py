from pathlib import Path
import csv

BASE = Path.cwd() / "cloud_service" / "private"
HM = BASE / "hard_mining_top_users"
OUT = BASE / "hard_mining_paths.csv"

rows = []
if HM.exists():
    for user_dir in sorted(HM.iterdir()):
        if user_dir.is_dir():
            for f in sorted(user_dir.iterdir()):
                rows.append({"user": user_dir.name, "file": str(f)} )

with open(OUT, 'w', newline='', encoding='utf-8') as fh:
    writer = csv.DictWriter(fh, fieldnames=["user", "file"]) 
    writer.writeheader()
    for r in rows:
        writer.writerow(r)

print(f"Wrote: {OUT}")
