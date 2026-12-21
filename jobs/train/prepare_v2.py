"""Version 2 dataset: PIDray + HiXray, 9 classes, with v1 pseudo-labels for hazards HiXray never labels.

v2 classes
  alarm   : 0 firearm, 1 ammunition, 2 knife, 3 flammable
  inspect : 4 tool_weapon, 5 powerbank
  safe    : 6 phone, 7 laptop_tablet, 8 liquid_cosmetic

Splits
  train      : PIDray train subset (rare-class images first) + HiXray *train* subset
  val        : small PIDray val sample + 1,000 images from HiXray *val*   (model selection only)
  test_pid   : full PIDray test split
  test_hix   : the rest of HiXray val (never seen in training or model selection)

Output: one manifest JSON (image path on the volume + YOLO label lines per split) and a stats JSON.
"""
import collections, glob, json, os, random, shutil, time
from concurrent.futures import ThreadPoolExecutor

NAMES = ["firearm", "ammunition", "knife", "flammable", "tool_weapon", "powerbank",
         "phone", "laptop_tablet", "liquid_cosmetic"]
GROUP = {"firearm": "alarm", "ammunition": "alarm", "knife": "alarm", "flammable": "alarm",
         "tool_weapon": "inspect", "powerbank": "inspect",
         "phone": "safe", "laptop_tablet": "safe", "liquid_cosmetic": "safe"}

# PIDray: Baton Pliers Hammer Powerbank Scissors Wrench Gun Bullet Sprayer HandCuffs Knife Lighter
PID_MAP = {0: 4, 1: 4, 2: 4, 3: 5, 4: 4, 5: 4, 6: 0, 7: 1, 8: 3, 9: None, 10: 2, 11: 3}
HIX_BY_NAME = {"Portable_Charger_1": 5, "Portable_Charger_2": 5, "Nonmetallic_Lighter": 3,
               "Mobile_Phone": 6, "Laptop": 7, "Tablet": 7, "Cosmetic": 8, "Water": 8}
# v1 model classes: firearm ammunition knife tool_weapon powerbank flammable
V1_TO_V2_PSEUDO = {0: 0, 1: 1, 2: 2, 3: 4}  # only hazards HiXray does not label
RARE = {0, 1, 2, 3}


def _read(path):
    out = []
    if os.path.exists(path):
        for line in open(path):
            p = line.split()
            if len(p) >= 5:
                out.append((int(float(p[0])), *map(float, p[1:5])))
    return out


def _load(img_glob, pool):
    imgs = sorted(glob.glob(img_glob))
    lbls = [p.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt" for p in imgs]
    labs = list(pool.map(_read, lbls))
    return list(zip(imgs, labs))


def _iou_xywh(a, b):
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw, ih = max(0, min(ax2, bx2) - max(ax1, bx1)), max(0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    u = a[2] * a[3] + b[2] * b[3] - inter
    return inter / u if u > 0 else 0


def _lines(boxes):
    return [f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for c, x, y, w, h in boxes]


def build(pid_root, hix_root, v1_weights, out_dir, pid_train=20000, hix_train=15000,
          pid_val=1000, hix_val=1000, pseudo_conf=0.6, seed=0):
    import yaml
    rnd = random.Random(seed)
    t0 = time.time()
    hy = yaml.safe_load(open(f"{hix_root}/dataset.yaml"))["names"]
    hnames = {int(k): v for k, v in hy.items()} if isinstance(hy, dict) else dict(enumerate(hy))
    hmap = {i: HIX_BY_NAME[n] for i, n in hnames.items()}

    with ThreadPoolExecutor(64) as pool:
        pid = {s: _load(f"{pid_root}/{s}/images/*.png", pool) for s in ("train", "val", "test")}
        hix = {s: _load(f"{hix_root}/images/{s}/*.jpg", pool) for s in ("train", "val")}
    print(f"[v2] labels read in {time.time() - t0:.0f}s", flush=True)

    def pid_conv(items):
        return [(p, [(PID_MAP[c], *b) for c, *b in lab if PID_MAP.get(c) is not None]) for p, lab in items]

    def hix_conv(items):
        return [(p, [(hmap[c], *b) for c, *b in lab if c in hmap]) for p, lab in items]

    # train: PIDray rare-first, HiXray random
    ptr = pid_conv(pid["train"])
    rare = [it for it in ptr if any(b[0] in RARE for b in it[1])]
    rest = [it for it in ptr if not any(b[0] in RARE for b in it[1])]
    rnd.shuffle(rare); rnd.shuffle(rest)
    pid_tr = (rare + rest)[:pid_train]
    htr = hix_conv(hix["train"]); rnd.shuffle(htr)
    hix_tr = htr[:hix_train]

    hv = hix_conv(hix["val"]); rnd.shuffle(hv)
    splits = {
        "train": pid_tr + hix_tr,
        "val": rnd.sample(pid_conv(pid["val"]), pid_val) + hv[:hix_val],
        "test_pid": pid_conv(pid["test"]),
        "test_hix": hv[hix_val:],
    }

    # pseudo-label the HiXray training images with v1 (hazards HiXray never labels)
    from ultralytics import YOLO
    model = YOLO(v1_weights)
    tmp = "/tmp/pseudo"
    os.makedirs(tmp, exist_ok=True)
    with ThreadPoolExecutor(32) as pool:
        local = list(pool.map(lambda it: shutil.copyfile(it[0], f"{tmp}/{os.path.basename(it[0])}"), hix_tr))
    added, dropped_overlap = collections.Counter(), 0
    idx = {f"{tmp}/{os.path.basename(p)}": i for i, (p, _) in enumerate(hix_tr)}
    paths = list(idx)
    t1 = time.time()
    for k in range(0, len(paths), 64):
        for r in model.predict(paths[k:k + 64], imgsz=640, conf=pseudo_conf, device=0, half=True, verbose=False):
            i = idx[r.path]
            p, boxes = hix_tr[i]
            for (x, y, w, h), c in zip(r.boxes.xywhn.tolist(), r.boxes.cls.tolist()):
                v2 = V1_TO_V2_PSEUDO.get(int(c))
                if v2 is None:
                    continue
                if any(_iou_xywh((x, y, w, h), b[1:]) > 0.3 for b in boxes):
                    dropped_overlap += 1  # sits on an item HiXray already labelled (e.g. a phone): not a knife
                    continue
                boxes.append((v2, x, y, w, h))
                added[NAMES[v2]] += 1
    print(f"[v2] pseudo-labelled {len(paths)} HiXray images in {time.time() - t1:.0f}s: "
          f"added {dict(added)}, dropped {dropped_overlap} overlapping known items", flush=True)

    def stats(items):
        c = collections.Counter(NAMES[b[0]] for _, bs in items for b in bs)
        return {"images": len(items), "empty_images": sum(1 for _, bs in items if not bs),
                "from_pidray": sum(1 for p, _ in items if "/hixray/" not in p),
                "from_hixray": sum(1 for p, _ in items if "/hixray/" in p),
                "instances": {n: c.get(n, 0) for n in NAMES}}

    S = {s: stats(v) for s, v in splits.items()}
    S["pseudo_labels_added"] = dict(added)
    S["pseudo_dropped_overlap"] = dropped_overlap
    os.makedirs(out_dir, exist_ok=True)
    manifest = {"names": NAMES, "group": GROUP,
                "splits": {s: [[p, _lines(bs)] for p, bs in v] for s, v in splits.items()}}
    json.dump(manifest, open(f"{out_dir}/manifest.json", "w"))
    json.dump(S, open(f"{out_dir}/stats.json", "w"), indent=1)
    print(json.dumps(S, indent=1), flush=True)
    return S


def materialize(manifest_path, dst="/tmp/v2"):
    """Copy images from the volume to local disk and write labels + one data yaml per eval split."""
    m = json.load(open(manifest_path))
    shutil.rmtree(dst, ignore_errors=True)
    jobs = []
    for split, items in m["splits"].items():
        os.makedirs(f"{dst}/{split}/images", exist_ok=True)
        os.makedirs(f"{dst}/{split}/labels", exist_ok=True)
        for src, lines in items:
            pre = "hix_" if "/hixray/" in src else "pid_"
            stem = pre + os.path.splitext(os.path.basename(src))[0]
            ext = os.path.splitext(src)[1]
            jobs.append((src, f"{dst}/{split}/images/{stem}{ext}", f"{dst}/{split}/labels/{stem}.txt", lines))

    def one(j):
        src, di, dl, lines = j
        shutil.copyfile(src, di)
        with open(dl, "w") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))

    t = time.time()
    with ThreadPoolExecutor(48) as pool:
        list(pool.map(one, jobs))
    print(f"[v2] materialized {len(jobs)} images in {time.time() - t:.0f}s", flush=True)
    names = json.dumps(m["names"])
    for test in ("val", "test_pid", "test_hix"):
        with open(f"{dst}/data_{test}.yaml", "w") as f:
            f.write(f"path: {dst}\ntrain: train/images\nval: {test}/images\nnames: {names}\n")
    return f"{dst}/data_val.yaml"
