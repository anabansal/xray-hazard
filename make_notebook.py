"""Build xray_hazard_colab.ipynb from the scripts in jobs/train (run again after editing them)."""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
src = lambda name: open(os.path.join(HERE, "jobs", "train", name), encoding="utf-8").read()

cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip()})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip()})

md("""
# X-ray hazard detector: YOLO11s on PIDray (6 classes)

**Before running:** Runtime → Change runtime type → **T4 GPU**.
Add your Kaggle token once: click the **key icon** (Secrets) on the left → add `KAGGLE_API_TOKEN` with the
contents of `C:\\Users\\ASUS\\.kaggle\\access_token` → turn on notebook access.

Run the cells top to bottom. Checkpoints go to Google Drive (`MyDrive/xray-hazard`), so if Colab disconnects,
just run every cell again: training resumes from the last checkpoint.
""")
code("!nvidia-smi --query-gpu=name,memory.total --format=csv")
code("""
from google.colab import drive
drive.mount('/content/drive')
OUT = '/content/drive/MyDrive/xray-hazard'
import os; os.makedirs(OUT, exist_ok=True); print(OUT)
""")
code("""
# Kaggle token from Colab Secrets (preferred) or a one-time file upload.
import os
os.makedirs('/root/.kaggle', exist_ok=True)
try:
    from google.colab import userdata
    tok = userdata.get('KAGGLE_API_TOKEN')
    open('/root/.kaggle/access_token', 'w').write(tok.strip())
    print('token from Secrets')
except Exception as e:
    print('No secret found (', e, ') -> upload your access_token file')
    from google.colab import files
    up = files.upload()
    name = next(iter(up))
    dst = '/root/.kaggle/kaggle.json' if name.endswith('.json') else '/root/.kaggle/access_token'
    open(dst, 'wb').write(up[name])
os.system('chmod 600 /root/.kaggle/*')
""")
code("!pip -q install -U ultralytics onnx onnxslim onnxruntime kaggle")
code("""
# PIDray in YOLO format (~11.6 GB). Takes a few minutes; skipped if already here this session.
import os
if not os.path.exists('/content/data/data.yaml'):
    !kaggle datasets download banan41k/xray-contraband-yolo -p /content/data --unzip
!ls /content/data && df -h /content | tail -1
""")
md("### Training scripts")
code("%%writefile /content/prepare.py\n" + src("prepare.py"))
code("%%writefile /content/train.py\n" + src("train.py"))
md("""
### 1. Smoke test (~5 min)
Tiny run to prove the whole pipeline works before the long run.
""")
code("!cd /content && python train.py --src /content/data --train-size 200 --val-size 50 --test-size 50 --epochs 1 --hours 0.05 --imgsz 320 --batch 16 --workers 2 --out /content/smoke")
md("""
### 2. Full training (~3.5 h)
Free Colab sessions usually last a few hours. If it disconnects, run all cells again (skip the smoke test):
it resumes from the last checkpoint on Drive.
""")
code("!cd /content && python train.py --src /content/data --train-size 15000 --val-size 2000 --hours 3.5 --batch 32 --workers 2 --out \"$OUT\"")
md("### 3. Results")
code("""
import json, os
from IPython.display import Image, display
print(json.dumps(json.load(open(f'{OUT}/metrics.json')), indent=1))
for f in ['runs/hazard/results.png', 'runs/eval_test/confusion_matrix_normalized.png', 'runs/eval_test/PR_curve.png']:
    p = f'{OUT}/{f}'
    if os.path.exists(p): display(Image(p, width=900))
""")
code("""
# Look at predictions on a few test images.
from ultralytics import YOLO
import glob
m = YOLO(f'{OUT}/hazard_yolo11s.pt')
for r in m.predict(sorted(glob.glob('/tmp/hazard/test/images/*.png'))[:6], conf=0.35, verbose=False):
    display(Image(data=__import__('cv2').imencode('.jpg', r.plot())[1].tobytes(), width=700))
""")
md("The trained model (`hazard_yolo11s.pt`, `hazard_yolo11s.onnx`) and metrics are in Drive → `xray-hazard`.")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
      "kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
out = os.path.join(HERE, "xray_hazard_colab.ipynb")
json.dump(nb, open(out, "w", encoding="utf-8"), indent=1)
print("wrote", out)
