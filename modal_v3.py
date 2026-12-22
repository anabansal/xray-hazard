"""Version 3 on Modal: separate tool classes, safe look-alike classes, more scanners, colour-robust training.

Download + inspect (CPU only):  PYTHONUTF8=1 python -m modal run modal_v3.py::fetch
Build dataset (CPU only):       PYTHONUTF8=1 python -m modal run modal_v3.py::build
Train (A10G):                   PYTHONUTF8=1 python -m modal run --detach modal_v3.py::train
"""
import os
import subprocess
import threading
import time

import modal

app = modal.App("xray-hazard-v3")
vol = modal.Volume.from_name("xray-hazard-vol")
here = os.path.dirname(os.path.abspath(__file__))

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0", "unzip")
    .pip_install("ultralytics>=8.3.0", "onnx", "onnxslim", "onnxruntime", "kaggle", "six", "python-slugify",
                 "python-dateutil", "psutil", "pyyaml", "albumentations")
    .add_local_file(f"{here}/jobs/train/prepare_v3.py", "/app/prepare_v3.py")
)
kaggle_secret = modal.Secret.from_name("kaggle")

DATASETS = {  # volume folder -> kaggle slug
    "/vol/ldxray": "yuzheguocs/ldxray",
    "/vol/clcxray": "alirzaei/clcxray-yolo",
    "/vol/sixray": "alirzaei/sixray-yolov",
}


def _kaggle_login():
    os.makedirs("/root/.kaggle", exist_ok=True)
    with open("/root/.kaggle/access_token", "w") as f:
        f.write(os.environ["KAGGLE_API_TOKEN"].strip())
    os.chmod("/root/.kaggle/access_token", 0o600)


def _tree(root, max_files=3):
    """Print every folder with its file count, a few example names, and small text files in full."""
    for d, subs, files in sorted(os.walk(root)):
        subs.sort()
        exts = {}
        for f in files:
            e = os.path.splitext(f)[1].lower()
            exts[e] = exts.get(e, 0) + 1
        print(f"{d}  {exts}")
        for f in sorted(files)[:max_files]:
            p = os.path.join(d, f)
            print("    ", f, os.path.getsize(p))
            if f.endswith((".yaml", ".yml", ".txt", ".md")) and os.path.getsize(p) < 3000:
                print("      >", open(p, errors="replace").read().replace("\n", "\n      > ")[:1500])
            elif f.endswith(".json") and os.path.getsize(p) < 3000:
                print("      >", open(p).read()[:1500])
        for f in sorted(files):
            if f.endswith(".json") and os.path.getsize(os.path.join(d, f)) >= 3000:
                import json
                j = json.load(open(os.path.join(d, f)))
                if isinstance(j, dict):
                    print(f"    json {f}: keys {list(j)[:10]}")
                    if "categories" in j:
                        print("      categories:", j["categories"])
                    for k in ("images", "annotations"):
                        if k in j and j[k]:
                            print(f"      {k}: {len(j[k])}, first: {j[k][0]}")
                elif isinstance(j, list):
                    print(f"    json {f}: list of {len(j)}, first: {str(j[0])[:400]}")


@app.function(image=image, volumes={"/vol": vol}, secrets=[kaggle_secret], timeout=2 * 3600, cpu=4, memory=8192)
def fetch_cpu():
    _kaggle_login()
    for dst, slug in DATASETS.items():
        if os.path.exists(f"{dst}/.done"):
            print(f"{slug}: already on the volume")
            continue
        os.makedirs(dst, exist_ok=True)
        t = time.time()
        subprocess.run(["kaggle", "datasets", "download", slug, "-p", dst, "--unzip"], check=True)
        open(f"{dst}/.done", "w").close()
        print(f"{slug}: downloaded + unzipped in {time.time() - t:.0f}s", flush=True)
        vol.commit()
    subprocess.run("du -sh /vol/ldxray /vol/clcxray /vol/sixray", shell=True)
    for dst in DATASETS:
        print("\n" + "=" * 30, dst)
        _tree(dst)
    # what colour/augmentation options this Ultralytics version offers
    import ultralytics, inspect
    from ultralytics.cfg import get_cfg
    from ultralytics.data import augment
    print("\nultralytics", ultralytics.__version__)
    cfg = vars(get_cfg())
    print({k: cfg[k] for k in cfg if k in ("bgr", "augmentations", "hsv_h", "hsv_s", "hsv_v", "cache")})
    print(inspect.getsource(augment.Albumentations.__init__)[:3500])


@app.local_entrypoint()
def fetch():
    fetch_cpu.remote()


@app.function(image=image, timeout=600, cpu=1, memory=2048)
def src_cpu():
    import inspect, ultralytics
    from ultralytics.utils import loss
    from ultralytics.data import augment, dataset
    from ultralytics.nn import tasks
    print("ultralytics", ultralytics.__version__)
    for name in ("get_params", "get_indexes", "__init__"):
        for cls in (augment.Mosaic, augment.BaseMixTransform):
            if name in vars(cls):
                print(f"==== {cls.__name__}.{name}")
                print(inspect.getsource(getattr(cls, name)))
    from ultralytics.cfg import get_cfg
    cfg = vars(get_cfg())
    print({k: cfg[k] for k in ("bgr", "augmentations", "hsv_h", "cache", "close_mosaic") if k in cfg})


@app.local_entrypoint()
def src():
    src_cpu.remote()



# ------------------------------------------------------------------ build / smoke / train
def _extract(dst="/tmp/v3"):
    """Unpack the built dataset (one tar on the volume) to local disk and write one data yaml per split."""
    import shutil, tarfile, sys
    sys.path.insert(0, "/app")
    from prepare_v3 import NAMES
    shutil.rmtree(dst, ignore_errors=True)
    t = time.time()
    with tarfile.open("/vol/v3/data.tar") as tf:
        tf.extractall(os.path.dirname(dst))
    print(f"[v3] extracted dataset in {time.time() - t:.0f}s", flush=True)
    for split in sorted(os.listdir(dst)):
        if os.path.isdir(f"{dst}/{split}/images"):
            with open(f"{dst}/data_{split}.yaml", "w") as f:
                f.write(f"path: {dst}\ntrain: train/images\nval: {split}/images\nnames: {list(NAMES)}\n")


@app.function(image=image, volumes={"/vol": vol}, timeout=60 * 60, cpu=8, memory=16384)
def build_cpu():
    import sys
    sys.path.insert(0, "/app")
    from prepare_v3 import build as _build
    vol.reload()
    _build()
    vol.commit()


@app.local_entrypoint()
def build():
    build_cpu.remote()


def _train(device, epochs, batch, workers, imgsz, out, budget_h, smoke):
    import sys
    sys.path.insert(0, "/app")
    import prepare_v3 as P
    from ultralytics import YOLO
    P.install_patches()
    model = YOLO("/vol/v2_out/hazard_v2.pt")  # starts from v2: backbone already knows X-ray; head rebuilt for 12 classes
    t0 = {"t": time.time()}

    def on_train_start(tr):
        tr.model.criterion = P.masked_criterion(tr.model)
        t0["t"] = time.time()
        print("[v3] masked loss installed", flush=True)

    def on_epoch_end(tr):
        el = time.time() - t0["t"]
        per = el / (tr.epoch + 1)
        print(f"[v3] epoch {tr.epoch + 1}/{tr.epochs}: {per / 60:.1f} min/epoch, "
              f"projected {per * tr.epochs / 3600:.2f} h", flush=True)
        if tr.epoch == 0 and budget_h and per * tr.epochs > budget_h * 3600:
            n = max(tr.epoch + 2, int(budget_h * 3600 / per))
            print(f"[v3] over the {budget_h} h budget: cutting to {n} epochs", flush=True)
            tr.epochs = tr.args.epochs = n
            try:
                tr._setup_scheduler()
                tr.scheduler.last_epoch = tr.epoch
            except Exception as e:
                print("[v3] scheduler reset failed (epochs still cut):", e, flush=True)

    model.add_callback("on_train_start", on_train_start)
    model.add_callback("on_fit_epoch_end", on_epoch_end)
    model.train(data="/tmp/v3/data_val.yaml", epochs=epochs, imgsz=imgsz, batch=batch, workers=workers,
                device=device, project=f"{out}/runs", name="v3", exist_ok=True, save_period=5, patience=8,
                cos_lr=True, seed=0, hsv_h=0.01, hsv_s=0.3, hsv_v=0.3, fliplr=0.5, flipud=0.5, degrees=10,
                scale=0.5, translate=0.1, mosaic=1.0, close_mosaic=5, mixup=0.0, erasing=0.0,
                plots=not smoke, val=not smoke, amp=not smoke, fraction=0.005 if smoke else 1.0)
    return P


@app.function(image=image, volumes={"/vol": vol}, timeout=30 * 60, cpu=4, memory=8192)
def smoke_cpu():
    """A few CPU batches: checks the mosaic source tags, the loss mask and the augmentations before paying for a GPU."""
    vol.reload()
    import sys
    sys.path.insert(0, "/app")
    _extract()
    _train("cpu", 1, 8, 2, 320, "/tmp/smoke_out", None, True)


def _evaluate(P, best, out, batch):
    import json, shutil
    from ultralytics import YOLO
    m = YOLO(best)
    res = {}
    for split in ("val", "test_pid", "test_hix", "test_ld", "test_clc", "test_six"):
        if not os.path.exists(f"/tmp/v3/data_{split}.yaml"):
            continue
        r = m.val(data=f"/tmp/v3/data_{split}.yaml", split="val", imgsz=640, batch=batch, device=0,
                  project=f"{out}/runs", name=f"eval_{split}", exist_ok=True, plots=True)
        src = split.split("_")[-1]
        keep = P.LABELLED.get(src, set(range(len(P.NAMES))))
        per = {r.names[int(c)]: (float(a50), float(a)) for c, a50, a in zip(r.box.ap_class_index, r.box.ap50, r.box.ap)
               if int(c) in keep}
        res[split] = {"classes_scored": sorted(per), "mAP50": sum(v[0] for v in per.values()) / max(1, len(per)),
                      "mAP50-95": sum(v[1] for v in per.values()) / max(1, len(per)),
                      "per_class_mAP50": {k: round(v[0], 3) for k, v in per.items()}}
        print(f"[v3 eval] {split}:", json.dumps(res[split]), flush=True)
    json.dump(res, open(f"{out}/metrics_v3.json", "w"), indent=1)
    shutil.copy(best, f"{out}/hazard_v3.pt")
    try:
        shutil.copy(m.export(format="onnx", imgsz=640, simplify=True), f"{out}/hazard_v3.onnx")
    except Exception as e:
        print("[v3] onnx export failed:", e, flush=True)


@app.function(image=image, volumes={"/vol": vol}, timeout=150 * 60, gpu="A10G", cpu=8, memory=24 * 1024)
def train_gpu(epochs: int = 30, budget_h: float = 1.6, batch: int = 32, workers: int = 14):
    vol.reload()
    OUT = "/vol/v3_out"
    os.makedirs(OUT, exist_ok=True)
    import sys
    sys.path.insert(0, "/app")
    _extract()
    stop = threading.Event()
    threading.Thread(target=_commit_loop, args=(stop,), daemon=True).start()
    threading.Thread(target=_util_logger, args=(f"{OUT}/util.csv", stop), daemon=True).start()
    try:
        P = _train(0, epochs, batch, workers, 640, OUT, budget_h, False)
        _evaluate(P, f"{OUT}/runs/v3/weights/best.pt", OUT, batch)
    finally:
        stop.set()
        vol.commit()


def _commit_loop(stop):
    while not stop.wait(300):
        try:
            vol.commit()
        except Exception as e:
            print("commit failed:", e, flush=True)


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


@app.local_entrypoint()
def smoke():
    smoke_cpu.remote()


@app.local_entrypoint()
def train(epochs: int = 30, budget_h: float = 1.6):
    train_gpu.remote(epochs, budget_h)


@app.function(image=image, volumes={"/vol": vol}, timeout=30 * 60, gpu="A10G", cpu=8, memory=24 * 1024)
def eval_gpu(weights: str = "/vol/v3_out/runs/v3/weights/best.pt"):
    """Test a finished checkpoint on every split (scores only the classes each dataset labels) and export ONNX."""
    import sys
    sys.path.insert(0, "/app")
    import prepare_v3 as P
    vol.reload()
    _extract()
    try:
        _evaluate(P, weights, "/vol/v3_out", 32)
    finally:
        vol.commit()


@app.local_entrypoint()
def evaluate():
    eval_gpu.remote()


# ------------------------------------------------------------------ step 2: "new station" few-shot test on SIXray
BEST_V3 = "/vol/v3_out/runs/v3/weights/best.pt"
AUG = dict(hsv_h=0.01, hsv_s=0.3, hsv_v=0.3, fliplr=0.5, flipud=0.5, degrees=10, scale=0.5, translate=0.1,
           mosaic=1.0, mixup=0.0, erasing=0.0)


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def _gt(img_path):
    out = []
    for line in open(img_path.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"):
        q = line.split()
        if len(q) == 5:
            c, x, y, w, h = int(q[0]), *map(float, q[1:])
            out.append((c, [x - w / 2, y - h / 2, x + w / 2, y + h / 2]))
    return out


def _ft_eval(weights, test, normal, names):
    import collections
    from ultralytics import YOLO
    m = YOLO(weights)
    alarm_check = set(range(7))
    res = {}
    preds = {}
    allp = test + normal
    for i in range(0, len(allp), 64):  # a list source is warmed up as one batch: keep chunks small
        for r in m.predict(allp[i:i + 64], conf=0.1, imgsz=640, device=0, half=True, verbose=False):
            preds[r.path] = [(int(c), float(s), b) for c, s, b in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(),
                                                                      r.boxes.xyxyn.tolist())]
    for thr in (0.25, 0.5):
        st = collections.defaultdict(collections.Counter)
        for p in test:
            P = [q for q in preds[p] if q[1] >= thr]
            for c, box in _gt(p):
                n = names[c]
                st[n]["boxes"] += 1
                st[n]["right"] += any(q[0] == c and _iou(q[2], box) >= 0.5 for q in P)
                st[n]["flagged"] += any(q[0] in alarm_check and _iou(q[2], box) >= 0.3 for q in P)
        fa = sum(any(q[0] in alarm_check and q[1] >= thr for q in preds[p]) for p in normal) / len(normal)
        res[str(thr)] = {"sixray": {n: {"boxes": c["boxes"], "right": round(c["right"] / c["boxes"], 3),
                                        "flagged": round(c["flagged"] / c["boxes"], 3)} for n, c in st.items()},
                         "false_alarm_rate_normal_bags": round(fa, 4)}
    for split, yml in (("sixray_mAP50", "/tmp/ft/data_test_six.yaml"), ("pidray_mAP50", "/tmp/ft/data_test_pid.yaml")):
        r = m.val(data=yml, split="val", imgsz=640, batch=32, device=0, plots=False, verbose=False)
        per = {r.names[int(c)]: round(float(a), 3) for c, a in zip(r.box.ap_class_index, r.box.ap50)}
        res[split] = {"mean": round(sum(per.values()) / max(1, len(per)), 3), "per_class": per}
    return res


@app.function(image=image, volumes={"/vol": vol}, timeout=80 * 60, gpu="A10G", cpu=8, memory=24 * 1024)
def ft_gpu(ks: str = "0,100,500,1500", epochs: int = 15):
    import glob, json, random, sys
    sys.path.insert(0, "/app")
    import prepare_v3 as P
    from ultralytics import YOLO
    vol.reload()
    _extract()
    rnd = random.Random(0)
    six = sorted(glob.glob("/tmp/v3/test_six/images/*.jpg")); rnd.shuffle(six)
    test, val, pool = six[:2000], six[2000:2300], six[2300:]
    replay = sorted(glob.glob("/tmp/v3/train/images/*.jpg")); rnd.shuffle(replay); replay = replay[:2000]
    normal = sorted(glob.glob("/tmp/v3/test_hix/images/*.jpg"))[:1000] + sorted(glob.glob("/tmp/v3/test_ld/images/*.jpg"))[:1000]
    pid = sorted(glob.glob("/tmp/v3/test_pid/images/*.jpg")); rnd.shuffle(pid); pid = pid[:1500]
    os.makedirs("/tmp/ft", exist_ok=True)

    def write_list(name, paths):
        open(f"/tmp/ft/{name}.txt", "w").write("\n".join(paths) + "\n")

    write_list("test_six", test); write_list("val_six", val); write_list("test_pid", pid)
    for t in ("test_six", "test_pid"):
        open(f"/tmp/ft/data_{t}.yaml", "w").write(
            f"path: /tmp/ft\ntrain: {t}.txt\nval: {t}.txt\nnames: {list(P.NAMES)}\n")
    print("[ft] code version: chunked-predict", flush=True)
    print(f"[ft] SIXray scans: test {len(test)}, val {len(val)}, pool {len(pool)}; replay {len(replay)}; "
          f"normal bags {len(normal)}; pidray check {len(pid)}", flush=True)
    P.install_patches()
    OUT = "/vol/v3_ft"
    os.makedirs(OUT, exist_ok=True)
    results = {}
    for k in [int(x) for x in ks.split(",")]:
        t0 = time.time()
        if k == 0:
            weights = BEST_V3
        else:
            sx = pool[:k]
            rep = max(1, round(800 / k))  # oversample the few target-scanner bags to ~800 per epoch
            write_list(f"train_k{k}", replay + sx * rep)
            yml = f"/tmp/ft/data_k{k}.yaml"
            open(yml, "w").write(f"path: /tmp/ft\ntrain: train_k{k}.txt\nval: val_six.txt\nnames: {list(P.NAMES)}\n")
            model = YOLO(BEST_V3)
            model.add_callback("on_train_start", lambda tr: setattr(tr.model, "criterion", P.masked_criterion(tr.model)))
            model.train(data=yml, epochs=epochs, imgsz=640, batch=32, workers=14, device=0, project=f"{OUT}/runs",
                        name=f"k{k}", exist_ok=True, optimizer="SGD", lr0=0.002, lrf=0.1, warmup_epochs=1, cos_lr=True,
                        close_mosaic=3, seed=0, plots=False, **AUG)
            weights = f"{OUT}/runs/k{k}/weights/best.pt"
        results[k] = _ft_eval(weights, test, normal, P.NAMES)
        results[k]["minutes"] = round((time.time() - t0) / 60, 1)
        print(f"[ft] k={k}: " + json.dumps(results[k]), flush=True)
        json.dump(results, open(f"{OUT}/results.json", "w"), indent=1)
        vol.commit()
