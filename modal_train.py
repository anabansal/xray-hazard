"""Run the X-ray hazard pipeline on Modal (pay-per-second GPU).

One-time:   modal secret create kaggle KAGGLE_API_TOKEN="<contents of ~/.kaggle/access_token>"
Download:   modal run modal_train.py::download           (CPU only, ~11.6 GB onto a Volume)
Smoke test: modal run modal_train.py::smoke              (a few minutes on a GPU)
Full run:   modal run --detach modal_train.py::full      (keeps running if the laptop closes)
Results:    modal volume get xray-hazard-vol out ./modal-out
"""
import os
import subprocess
import threading
import time

import modal

GPU = os.environ.get("XRAY_GPU", "L4")  # L4 ~ $0.80/h, A10G ~ $1.10/h, T4 ~ $0.59/h (check modal.com/pricing)

app = modal.App("xray-hazard")
vol = modal.Volume.from_name("xray-hazard-vol", create_if_missing=True)
here = os.path.dirname(os.path.abspath(__file__))

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0", "unzip")
    .pip_install("ultralytics>=8.3.0", "onnx", "onnxslim", "onnxruntime", "kaggle", "six", "python-slugify", "python-dateutil", "psutil", "pyyaml")
    .add_local_file(f"{here}/jobs/train/prepare.py", "/app/prepare.py")
    .add_local_file(f"{here}/jobs/train/train.py", "/app/train.py")
    .add_local_file(f"{here}/jobs/train/prepare_v2.py", "/app/prepare_v2.py")
)
kaggle_secret = modal.Secret.from_name("kaggle")


@app.function(image=image, volumes={"/vol": vol}, secrets=[kaggle_secret], timeout=3 * 3600, cpu=4)
def download():
    os.makedirs("/root/.kaggle", exist_ok=True)
    with open("/root/.kaggle/access_token", "w") as f:
        f.write(os.environ["KAGGLE_API_TOKEN"].strip())
    os.chmod("/root/.kaggle/access_token", 0o600)
    if os.path.exists("/vol/data/data.yaml"):
        print("dataset already on the volume")
        return
    os.makedirs("/vol/data", exist_ok=True)
    t = time.time()
    subprocess.run(["kaggle", "datasets", "download", "banan41k/xray-contraband-yolo",
                    "-p", "/vol/data", "--unzip"], check=True)
    print(f"downloaded in {time.time() - t:.0f}s")
    subprocess.run("ls /vol/data; du -sh /vol/data", shell=True)
    vol.commit()


@app.function(image=image, volumes={"/vol": vol}, secrets=[kaggle_secret], timeout=3 * 3600, cpu=2, memory=4096)
def download_hixray():
    os.makedirs("/root/.kaggle", exist_ok=True)
    with open("/root/.kaggle/access_token", "w") as f:
        f.write(os.environ["KAGGLE_API_TOKEN"].strip())
    os.chmod("/root/.kaggle/access_token", 0o600)
    if os.path.exists("/vol/hixray/HiXRay_YOLO_Dataset/dataset.yaml"):
        print("HiXray already on the volume")
        return
    os.makedirs("/vol/hixray", exist_ok=True)
    t = time.time()
    subprocess.run(["kaggle", "datasets", "download", "usmansarwar143/hixray-yolo",
                    "-p", "/vol/hixray", "--unzip"], check=True)
    print(f"downloaded in {time.time() - t:.0f}s")
    subprocess.run("ls /vol/hixray/HiXRay_YOLO_Dataset; du -sh /vol/hixray", shell=True)
    vol.commit()


def _commit_loop(stop):
    while not stop.wait(300):  # save checkpoints to the volume every 5 minutes
        try:
            vol.commit()
        except Exception as e:
            print("commit failed:", e, flush=True)


def _run(extra_args, out):
    vol.reload()
    stop = threading.Event()
    threading.Thread(target=_commit_loop, args=(stop,), daemon=True).start()
    try:
        subprocess.run(["python", "/app/train.py", "--src", "/vol/data", "--out", out, *extra_args],
                       check=True, cwd="/app")
    finally:
        stop.set()
        vol.commit()


@app.function(image=image, gpu=GPU, volumes={"/vol": vol}, timeout=20 * 60, cpu=8, memory=32768)
def smoke_gpu():
    _run(["--train-size", "400", "--val-size", "100", "--test-size", "100", "--epochs", "1",
          "--hours", "0.1", "--imgsz", "640", "--batch", "16", "--workers", "6"], "/vol/out_smoke")


@app.function(image=image, gpu=GPU, volumes={"/vol": vol}, timeout=5 * 3600, cpu=8, memory=32768)
def full_gpu(train_size: int = 20000, hours: float = 3.5, batch: int = 32):
    # Resumes automatically from /vol/out/runs/hazard/weights/last.pt if a run was cut off.
    _run(["--train-size", str(train_size), "--val-size", "2000", "--hours", str(hours),
          "--batch", str(batch), "--workers", "6"], "/vol/out")


@app.function(image=image, volumes={"/vol": vol}, timeout=10 * 60, cpu=2, memory=8192)
def samples(per_class: int = 5, clean: int = 4, seed: int = 3):
    """Dataset-only gallery: raw X-ray (left) and the dataset's own labels drawn on it (right). No model."""
    import glob, json, random, shutil, sys
    from concurrent.futures import ThreadPoolExecutor
    import cv2
    sys.path.insert(0, "/app")
    from prepare import MAP, NAMES

    ORIG = ["Baton", "Pliers", "Hammer", "Powerbank", "Scissors", "Wrench", "Gun", "Bullet",
            "Sprayer", "HandCuffs", "Knife", "Lighter"]
    random.seed(seed)

    def read(path):
        out = []
        for line in open(path):
            p = line.split()
            if len(p) == 5:
                out.append((int(float(p[0])), *map(float, p[1:])))
        return out

    lbls = sorted(glob.glob("/vol/data/train/labels/*.txt"))
    random.shuffle(lbls)
    lbls = lbls[:6000]
    with ThreadPoolExecutor(32) as pool:
        labs = list(pool.map(read, lbls))
    items = list(zip(lbls, labs))
    palette = [(0, 0, 255), (0, 140, 255), (255, 0, 255), (255, 200, 0), (0, 200, 255), (0, 90, 220)]

    chosen, used = [], set()
    for c in range(len(NAMES)):
        cand = [it for it in items if any(MAP[b[0]] == c for b in it[1]) and it[0] not in used]
        for it in random.sample(cand, min(per_class, len(cand))):
            chosen.append((NAMES[c], it)); used.add(it[0])
    cuffs = [it for it in items if it[1] and all(MAP[b[0]] is None for b in it[1])]
    for it in random.sample(cuffs, min(clean, len(cuffs))):
        chosen.append(("handcuffs only (no hazard)", it))

    shutil.rmtree("/vol/samples", ignore_errors=True)
    os.makedirs("/vol/samples", exist_ok=True)
    meta = []
    for i, (focus, (lpath, labs_)) in enumerate(chosen):
        stem = os.path.splitext(os.path.basename(lpath))[0]
        img = cv2.imread(f"/vol/data/train/images/{stem}.png")
        h, w = img.shape[:2]
        drawn = img.copy()
        for c, cx, cy, bw, bh in labs_:
            x1, y1, x2, y2 = int((cx - bw / 2) * w), int((cy - bh / 2) * h), int((cx + bw / 2) * w), int((cy + bh / 2) * h)
            col = palette[MAP[c]] if MAP[c] is not None else (120, 120, 120)
            cv2.rectangle(drawn, (x1, y1), (x2, y2), col, 2)
            t = ORIG[c]
            (tw, th), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(drawn, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, max(0, y1)), col, -1)
            cv2.putText(drawn, t, (x1 + 2, max(th, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        both = cv2.hconcat([img, drawn])
        k = 520 / both.shape[0]
        both = cv2.resize(both, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        cv2.imwrite(f"/vol/samples/{i:02d}.jpg", both, [cv2.IMWRITE_JPEG_QUALITY, 85])
        meta.append({"file": f"{i:02d}.jpg", "group": focus, "image": stem, "size": [w, h],
                     "items": [ORIG[c] for c, *_ in labs_]})
    json.dump(meta, open("/vol/samples/meta.json", "w"), indent=1)
    vol.commit()
    print(f"wrote {len(meta)} sample images")


@app.local_entrypoint()
def smoke():
    smoke_gpu.remote()


@app.local_entrypoint()
def full(train_size: int = 20000, hours: float = 3.5, batch: int = 32):
    full_gpu.remote(train_size, hours, batch)

# ------------------------------------------------------------------ version 2 (9 classes, PIDray + HiXray)
V2_GPU = dict(gpu="A10G", cpu=8, memory=24 * 1024)


@app.function(image=image, volumes={"/vol": vol}, timeout=60 * 60, **V2_GPU)
def build_v2_gpu(pid_train: int = 20000, hix_train: int = 15000):
    import sys
    sys.path.insert(0, "/app")
    from prepare_v2 import build
    vol.reload()
    build("/vol/data", "/vol/hixray/HiXRay_YOLO_Dataset", "/vol/out/hazard_yolo11s.pt", "/vol/v2",
          pid_train=pid_train, hix_train=hix_train)
    vol.commit()


def _util_logger(path, stop):
    import psutil
    with open(path, "a") as f:
        f.write("time,gpu_util,gpu_mem_mb,cpu_util,ram_used_gb\n")
        psutil.cpu_percent(None)
        while not stop.wait(15):
            try:
                g = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                                    "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
                gu, gm = [x.strip() for x in g.strip().split(",")[:2]]
            except Exception:
                gu, gm = "", ""
            vm = psutil.virtual_memory()
            f.write(f"{time.time():.0f},{gu},{gm},{psutil.cpu_percent(None)},{vm.used / 2**30:.1f}\n")
            f.flush()


@app.function(image=image, volumes={"/vol": vol}, timeout=5 * 3600, **V2_GPU)
def train_v2_gpu(epochs: int = 40, hours: float = 2.5, batch: int = 32, workers: int = 14):
    import json, shutil, sys
    sys.path.insert(0, "/app")
    from prepare_v2 import materialize
    from ultralytics import YOLO
    vol.reload()
    OUT = "/vol/v2_out"
    os.makedirs(OUT, exist_ok=True)
    data = materialize("/vol/v2/manifest.json")
    stop = threading.Event()
    threading.Thread(target=_commit_loop, args=(stop,), daemon=True).start()
    threading.Thread(target=_util_logger, args=(f"{OUT}/util.csv", stop), daemon=True).start()
    try:
        last = f"{OUT}/runs/v2/weights/last.pt"
        if os.path.exists(last):
            print("[v2] resuming from", last, flush=True)
            try:
                YOLO(last).train(resume=True)
            except AssertionError as e:
                print("[v2] nothing to resume:", e, flush=True)
        else:
            # start from v1 weights: backbone already knows X-ray; head is rebuilt for 9 classes
            YOLO("/vol/out/hazard_yolo11s.pt").train(
                data=data, epochs=epochs, time=hours, imgsz=640, batch=batch, workers=workers, device=0,
                project=f"{OUT}/runs", name="v2", exist_ok=True, save_period=5, patience=15, cos_lr=True,
                seed=0, hsv_h=0.0, hsv_s=0.0, hsv_v=0.2, fliplr=0.5, flipud=0.5, degrees=10, scale=0.5,
                translate=0.1, mosaic=1.0, close_mosaic=8, mixup=0.0, erasing=0.0, plots=True)
        best = f"{OUT}/runs/v2/weights/best.pt"
        m = YOLO(best)
        res = {}
        for split in ("val", "test_pid", "test_hix"):
            r = m.val(data=f"/tmp/v2/data_{split}.yaml", split="val", imgsz=640, batch=batch, device=0,
                      project=f"{OUT}/runs", name=f"eval_{split}", exist_ok=True, plots=True)
            res[split] = {"mAP50": float(r.box.map50), "mAP50-95": float(r.box.map),
                          "precision": float(r.box.mp), "recall": float(r.box.mr),
                          "per_class_mAP50": {r.names[int(c)]: float(v) for c, v in zip(r.box.ap_class_index, r.box.ap50)}}
            print(f"[v2 eval] {split}:", json.dumps(res[split], indent=1), flush=True)
        json.dump(res, open(f"{OUT}/metrics_v2.json", "w"), indent=1)
        shutil.copy(best, f"{OUT}/hazard_v2.pt")
        try:
            shutil.copy(m.export(format="onnx", imgsz=640, simplify=True), f"{OUT}/hazard_v2.onnx")
        except Exception as e:
            print("[v2] onnx export failed:", e, flush=True)
    finally:
        stop.set()
        vol.commit()


@app.local_entrypoint()
def build_v2(pid_train: int = 20000, hix_train: int = 15000):
    build_v2_gpu.remote(pid_train, hix_train)


@app.local_entrypoint()
def train_v2(epochs: int = 40, hours: float = 2.5):
    train_v2_gpu.remote(epochs, hours)
