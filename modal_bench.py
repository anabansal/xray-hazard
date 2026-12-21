"""GPU / CPU cost-efficiency benchmark for YOLO11s training on our X-ray data (Modal).

Same data (4,000 PIDray train images), same model, 3 short epochs per configuration.
Measures steady-state images/sec (epochs 2-3), GPU utilisation, CPU utilisation, then cost per epoch.

  PYTHONUTF8=1 python -m modal run modal_bench.py::build_data   # once, CPU only
  PYTHONUTF8=1 python -m modal run modal_bench.py::bench         # runs all configs in parallel
"""
import json
import os

import modal

app = modal.App("xray-bench")
vol = modal.Volume.from_name("xray-hazard-vol", create_if_missing=True)
here = os.path.dirname(os.path.abspath(__file__))

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("ultralytics>=8.3.0", "psutil")
    .add_local_file(f"{here}/jobs/train/prepare.py", "/app/prepare.py")
)

# Modal list prices (modal.com/pricing, read 2026-12-13), per second.
GPU_PRICE = {"T4": 0.000150, "L4": 0.000206, "A10G": 0.000275, "L40S": 0.000553,
             "A100-40GB": 0.000608, "H100": 0.001192}
CORE_PRICE, GIB_PRICE = 0.0000131, 0.00000222


@app.function(image=image, volumes={"/vol": vol}, timeout=30 * 60, cpu=4, memory=8192)
def build_data():
    import subprocess
    subprocess.run(["python", "/app/prepare.py", "--src", "/vol/data", "--dst", "/vol/bench",
                    "--train-size", "4000", "--val-size", "50", "--test-size", "50",
                    "--out", "/vol/bench_meta"], check=True)
    vol.commit()


def _bench(tag, gpu, cores, mem_gib, batch):
    import glob, shutil, subprocess, threading, time
    from concurrent.futures import ThreadPoolExecutor
    import psutil

    vol.reload()
    t0 = time.time()
    files = [p for p in glob.glob("/vol/bench/**/*", recursive=True) if os.path.isfile(p)]

    def cp(p):
        d = p.replace("/vol/bench", "/tmp/bench", 1)
        os.makedirs(os.path.dirname(d), exist_ok=True)
        shutil.copyfile(p, d)

    with ThreadPoolExecutor(32) as ex:
        list(ex.map(cp, files))
    yml = open("/tmp/bench/data.yaml").read().replace("path: /vol/bench", "path: /tmp/bench")
    open("/tmp/bench/data.yaml", "w").write(yml)
    copy_s = time.time() - t0
    n_train = len(glob.glob("/tmp/bench/train/images/*"))

    from ultralytics import YOLO
    model = YOLO("yolo11s.pt")
    marks = []
    model.add_callback("on_train_epoch_start", lambda tr: marks.append(("start", time.time())))
    model.add_callback("on_train_epoch_end", lambda tr: marks.append(("end", time.time())))

    samples, stop = [], threading.Event()

    def sampler():
        psutil.cpu_percent(None)
        while not stop.wait(1.0):
            try:
                g = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                                    "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
                gu, gm = [float(x) for x in g.strip().split(",")[:2]]
            except Exception:
                gu, gm = float("nan"), float("nan")
            samples.append((time.time(), gu, gm, psutil.cpu_percent(None)))

    threading.Thread(target=sampler, daemon=True).start()
    vcpus = os.cpu_count() or cores * 2
    workers = max(2, min(vcpus - 2, 24))
    model.train(data="/tmp/bench/data.yaml", epochs=3, imgsz=640, batch=batch, workers=workers,
                device=0, val=False, plots=False, project="/tmp/runs", name=tag, exist_ok=True,
                hsv_h=0.0, hsv_s=0.0, hsv_v=0.2, fliplr=0.5, flipud=0.5, degrees=10, mosaic=1.0,
                amp=True, verbose=False)
    stop.set()

    starts = [t for k, t in marks if k == "start"]
    ends = [t for k, t in marks if k == "end"]
    w0, w1 = starts[1], ends[2]  # epochs 2-3 = steady state
    win = [s for s in samples if w0 <= s[0] <= w1]
    epoch_s = (w1 - w0) / 2
    ips = n_train / epoch_s
    per_sec = GPU_PRICE[gpu] + cores * CORE_PRICE + mem_gib * GIB_PRICE
    res = {
        "tag": tag, "gpu": gpu, "cores": cores, "vcpus_seen": vcpus, "workers": workers,
        "mem_gib": mem_gib, "batch": batch, "train_images": n_train,
        "copy_s": round(copy_s), "epoch_s": round(epoch_s, 1), "images_per_s": round(ips, 1),
        "gpu_util_mean": round(sum(s[1] for s in win) / max(1, len(win)), 1),
        "gpu_mem_mb_max": max((s[2] for s in win), default=0),
        "cpu_util_mean": round(sum(s[3] for s in win) / max(1, len(win)), 1),
        "usd_per_hour": round(per_sec * 3600, 3),
        "usd_per_1k_images": round(per_sec * 1000 / ips, 5),
    }
    print(json.dumps(res), flush=True)
    return res


def _fn(gpu, cores, mem):
    return dict(image=image, gpu=gpu, cpu=cores, memory=mem * 1024, volumes={"/vol": vol}, timeout=40 * 60)


@app.function(**_fn("T4", 8, 32))
def b_t4_8(): return _bench("t4_8", "T4", 8, 32, 32)

@app.function(**_fn("L4", 8, 32))
def b_l4_8(): return _bench("l4_8", "L4", 8, 32, 32)

@app.function(**_fn("L4", 16, 48))
def b_l4_16(): return _bench("l4_16", "L4", 16, 48, 32)

@app.function(**_fn("A10G", 8, 32))
def b_a10_8(): return _bench("a10_8", "A10G", 8, 32, 32)

@app.function(**_fn("A10G", 16, 48))
def b_a10_16(): return _bench("a10_16", "A10G", 16, 48, 32)

@app.function(**_fn("L40S", 16, 48))
def b_l40s_16(): return _bench("l40s_16", "L40S", 16, 48, 64)

@app.function(**_fn("A100-40GB", 16, 48))
def b_a100_16(): return _bench("a100_16", "A100-40GB", 16, 48, 64)

@app.function(**_fn("H100", 16, 48))
def b_h100_16(): return _bench("h100_16", "H100", 16, 48, 64)

@app.function(**_fn("H100", 32, 64))
def b_h100_32(): return _bench("h100_32", "H100", 32, 64, 64)


@app.local_entrypoint()
def bench():
    fns = [b_t4_8, b_l4_8, b_l4_16, b_a10_8, b_a10_16, b_l40s_16, b_a100_16, b_h100_16, b_h100_32]
    calls = [f.spawn() for f in fns]
    results = []
    for c in calls:
        try:
            results.append(c.get())
        except Exception as e:
            print("config failed:", e)
    os.makedirs("results", exist_ok=True)
    json.dump(results, open("results/gpu_bench.json", "w"), indent=1)
    print("\nconfig      img/s   GPU%  CPU%   $/h    $/1k img")
    for r in sorted(results, key=lambda r: r["usd_per_1k_images"]):
        print(f"{r['tag']:10s} {r['images_per_s']:7.1f} {r['gpu_util_mean']:5.0f} {r['cpu_util_mean']:5.0f} "
              f"{r['usd_per_hour']:6.2f}  {r['usd_per_1k_images']:.5f}")
