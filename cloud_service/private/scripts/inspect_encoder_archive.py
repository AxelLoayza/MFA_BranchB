from pathlib import Path
import zipfile
import sys

path = Path(__file__).resolve().parent.parent / 'Task2_Embedding' / 'models' / 'task2_embedding_encoder.keras'
if not path.exists():
    print('Archive not found:', path)
    sys.exit(1)
with zipfile.ZipFile(str(path), 'r') as z:
    for m in z.namelist():
        print(m)
