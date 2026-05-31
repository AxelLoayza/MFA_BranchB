from pathlib import Path
import csv

sel = ['U23','U33','U34','U24','U40','U39','U32','U7','U9','U14']
input_csv = Path('cloud_service/private/Task2_Reports/duration_asymmetry/duration_asymmetry_by_user.csv')
out = Path('cloud_service/private/Task2_Reports/feature_variation_batch/selection_summary.md')

rows = {r['user_id']: r for r in csv.DictReader(input_csv.open(encoding='utf-8'))}
out.parent.mkdir(parents=True, exist_ok=True)

lines = [
    '# Selection Summary: Standout vs Control Users',
    '',
    'Users: ' + ', '.join(sel),
    '',
    '|User|DurDiff ms (F-G)|ActLenDiff (F-G)|Sat400Diff|CurvDiff|ThetaDiff|VMagDiff|',
    '|---|---:|---:|---:|---:|---:|---:|',
]

for u in sel:
    r = rows.get(u, {})
    def g(k):
        return r.get(k, '')
    lines.append(
        f"|{u}|{g('duration_diff_ms_f_minus_g')}|{g('active_len_diff_f_minus_g')}|{g('sat400_rate_diff_f_minus_g')}|{g('curvature_abs_mean_diff_f_minus_g')}|{g('theta_abs_mean_diff_f_minus_g')}|{g('v_mag_mean_diff_f_minus_g')}|"
    )

out.write_text('\n'.join(lines), encoding='utf-8')
print(out)
