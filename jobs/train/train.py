"""Fine-tune YOLO11s on the 6-class hazard set, evaluate on the held-out test split, export ONNX.

Everything worth keeping is written under /kaggle/working (pulled back by kgrun).
"""
import argparse, json, os, shutil, subprocess, sys, time

ap = argparse.ArgumentParser()
ap.add_argument("--train-size", type=int, default=20000)
ap.add_argument("--val-size", type=int, default=2000)
ap.add_argument("--test-size", type=int, default=0)
ap.add_argument("--epochs", type=int, default=80)
ap.add_argument("--hours", type=float, default=7.0, help="hard training time budget (Kaggle run cap is 9 h)")
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--model", default="yolo11s.pt")
ap.add_argument("--device", default="auto")
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--src", default=None, help="PIDray YOLO folder (auto-found if omitted)")
ap.add_argument("--out", default="/kaggle/working", help="outputs; use a Drive folder on Colab")
ap.add_argument("--skip-prep", action="store_true", help="dataset already built in /tmp/hazard")
a = ap.parse_args()

t0 = time.time()
HERE = os.path.dirname(os.path.abspath(__file__))
if not (a.skip_prep and os.path.exists("/tmp/hazard/data.yaml")):
    cmd = [sys.executable, os.path.join(HERE, "prepare.py"), "--train-size", str(a.train_size),
           "--val-size", str(a.val_size), "--test-size", str(a.test_size), "--out", a.out]
    if a.src:
        cmd += ["--src", a.src]
    subprocess.run(cmd, check=True)
print(f"[train] data ready in {time.time()-t0:.0f}s", flush=True)

import torch
from ultralytics import YOLO

if a.device == "auto":
    n = torch.cuda.device_count()
    device = ",".join(str(i) for i in range(n)) if n else "cpu"
else:
    device = a.device
print("[train] device:", device, [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], flush=True)

OUT = a.out
os.makedirs(OUT, exist_ok=True)
last = f"{OUT}/runs/hazard/weights/last.pt"
if os.path.exists(last):
    # Colab disconnected mid-run: continue from the last checkpoint on Drive.
    print("[train] resuming from", last, flush=True)
    try:
        YOLO(last).train(resume=True)
    except AssertionError as e:  # run already finished (epochs or time budget reached)
        print("[train] nothing to resume:", e, flush=True)
else:
  YOLO(a.model).train(
    data="/tmp/hazard/data.yaml",
    epochs=a.epochs, time=a.hours, imgsz=a.imgsz, batch=a.batch, device=device,
    workers=a.workers, project=f"{OUT}/runs", name="hazard", exist_ok=True,
    save_period=5, patience=20, cos_lr=True, seed=0,
    # X-ray colour encodes material (orange organic / green mixed / blue metal): no hue/saturation jitter.
    hsv_h=0.0, hsv_s=0.0, hsv_v=0.2,
    # Bags lie in any orientation on the belt.
    fliplr=0.5, flipud=0.5, degrees=10, scale=0.5, translate=0.1,
    mosaic=1.0, close_mosaic=10, mixup=0.0, erasing=0.0,
    plots=True,
)

best = f"{OUT}/runs/hazard/weights/best.pt"
m = YOLO(best)
res = {}
for split in ("val", "test"):
    r = m.val(data="/tmp/hazard/data.yaml", split=split, imgsz=a.imgsz, batch=a.batch,
              device=device.split(",")[0], project=f"{OUT}/runs", name=f"eval_{split}", exist_ok=True, plots=True)
    names = r.names
    res[split] = {
        "mAP50": float(r.box.map50), "mAP50-95": float(r.box.map),
        "precision": float(r.box.mp), "recall": float(r.box.mr),
        "per_class_mAP50": {names[int(c)]: float(v) for c, v in zip(r.box.ap_class_index, r.box.ap50)},
    }
    print(f"[eval] {split}:", json.dumps(res[split], indent=1), flush=True)
json.dump(res, open(f"{OUT}/metrics.json", "w"), indent=1)

try:
    onnx = m.export(format="onnx", imgsz=a.imgsz, dynamic=False, simplify=True)
    shutil.copy(onnx, f"{OUT}/hazard_yolo11s.onnx")
except Exception as e:
    print("[train] onnx export failed:", e, flush=True)
shutil.copy(best, f"{OUT}/hazard_yolo11s.pt")
print(f"[train] total {(time.time()-t0)/3600:.2f} h", flush=True)
