"""Version 3 dataset: separate tool classes + safe look-alikes, four scanners for training, SIXray held out.

v3 classes
  alarm : 0 gun, 1 ammunition, 2 knife
  check : 3 scissors, 4 pliers, 5 wrench, 6 hammer
  safe  : 7 powerbank, 8 phone, 9 laptop_tablet, 10 umbrella, 11 bottle_can
Anything else in a bag (keys, zips, rods, cables, batons, lighters, handcuffs) is background.

Training scanners: PIDray, HiXray, LDXray, CLCXray.  SIXray is never trained on: it is the unseen-scanner test.
Images are resized once (longest side 640) and stored on the volume, so training reads small JPEGs.
v2 fills missing labels (pseudo-labels at high confidence) for classes a dataset never annotates.
"""
import collections, glob, json, os, random, re, shutil, time
from concurrent.futures import ThreadPoolExecutor

NAMES = ["gun", "ammunition", "knife", "scissors", "pliers", "wrench", "hammer",
         "powerbank", "phone", "laptop_tablet", "umbrella", "bottle_can"]
GROUP = {n: ("alarm" if i < 3 else "check" if i < 7 else "safe") for i, n in enumerate(NAMES)}
ALARM_CHECK = set(range(7))



def norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


# Every class name of every dataset must appear here: mapped to a v3 class by meaning, or None = deliberately ignored.
# Names are compared after lower-casing and dropping spaces/underscores, so "Mobile_Phone" == "mobile phone".
CLASS_TABLE = {
    "pid": {"baton": None, "pliers": 4, "hammer": 6, "powerbank": 7, "scissors": 3, "wrench": 5, "gun": 0,
            "bullet": 1, "sprayer": 11, "handcuffs": None, "knife": 2, "lighter": None},
    "hix": {"portablecharger1": 7, "portablecharger2": 7, "mobilephone": 8, "laptop": 9, "tablet": 9,
            "cosmetic": 11, "water": 11, "nonmetalliclighter": None},
    "ld": {"mobilephone": 8, "orangeliquid": 11, "chargerwithoutcell": 7, "laptop": 9, "greenliquid": 11,
           "chargerwithcell": 7, "tablet": 9, "blueliquid": 11, "cylindricalorangeliquid": 11,
           "nonmetalliclighter": None, "umbrella": 10, "cylindricalgreenliquid": 11},
    "clc": {"blade": 2, "scissors": 3, "knife": 2, "dagger": 2, "swissarmyknife": 2, "plasticbottle": 11,
            "cans": 11, "vacuumcup": 11, "glassbottle": 11, "cartondrinks": 11, "tin": 11, "spraycans": 11},
    "six": {"gun": 0, "knife": 2, "pliers": 4, "scissors": 3, "wrench": 5},
}
PID_NAMES = ["Baton", "Pliers", "Hammer", "Powerbank", "Scissors", "Wrench", "Gun", "Bullet", "Sprayer",
             "HandCuffs", "Knife", "Lighter"]


def resolve(src, names):
    """Map a dataset's own class ids to v3 ids by name; refuse to continue on any name not in CLASS_TABLE."""
    table, out, unknown = CLASS_TABLE[src], {}, []
    for i, n in names.items():
        k = norm(n)
        if k not in table:
            unknown.append(n)
        else:
            out[i] = table[k]
    if unknown:
        raise SystemExit(f"[v3] {src}: class names not in CLASS_TABLE: {unknown}. Map or ignore them explicitly.")
    print(f"[v3] {src} classes: " + ", ".join(f"{names[i]} -> {NAMES[v] if v is not None else 'ignored'}"
                                              for i, v in sorted(out.items())), flush=True)
    return out


def read_yolo(path):
    out = []
    if os.path.exists(path):
        for line in open(path):
            q = line.split()
            if len(q) == 5:
                out.append((int(float(q[0])), *map(float, q[1:5])))
            elif len(q) > 5:  # polygon -> box
                v = list(map(float, q[1:]))
                xs, ys = v[0::2], v[1::2]
                x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
                out.append((int(float(q[0])), (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))
    return out


def iou_xywh(a, b):
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw, ih = max(0, min(ax2, bx2) - max(ax1, bx1)), max(0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    u = a[2] * a[3] + b[2] * b[3] - inter
    return inter / u if u > 0 else 0


def lines(boxes):
    return [f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for c, x, y, w, h in boxes]


def remap(boxes, m):
    return [(m[c], *b) for c, *b in boxes if m.get(c) is not None]


def yolo_pairs(img_glob, img_dir_name="images", lbl_dir_name="labels"):
    imgs = sorted(p.replace("\\", "/") for p in glob.glob(img_glob))
    return [(p, p.replace(f"/{img_dir_name}/", f"/{lbl_dir_name}/").rsplit(".", 1)[0] + ".txt") for p in imgs]


def load_pairs(pairs, pool):
    labs = list(pool.map(lambda pl: read_yolo(pl[1]), pairs))
    return [(p, lab) for (p, _), lab in zip(pairs, labs)]


def stats(items):
    c = collections.Counter(NAMES[b[0]] for _, _, bs in items for b in bs)
    return {"images": len(items), "empty_images": sum(1 for _, _, bs in items if not bs),
            "by_source": dict(collections.Counter(s for s, _, _ in items)),
            "instances": {n: c.get(n, 0) for n in NAMES}}


# ------------------------------------------------------------------ label gaps between datasets
# For each source: classes whose *absence* we trust (labelled when present, or truly absent from that
# dataset's bags). Any other class is "unknown" there: the loss ignores it on unlabelled parts of the
# image, so an unlabelled phone in a PIDray bag is never taught as background.
#   pid : labels every threat + tools + powerbank; phones/laptops/umbrellas/bottles exist but unlabelled
#   hix : real airport bags; v1 found only 26 threat-like objects in 15,000 bags -> threats are absent
#   ld  : labels safe items; guns/ammo absent; knives/scissors/tools unknown
#   clc : labels cutters + liquid containers; guns/ammo absent; the rest unknown
KNOWN = {
    "pid": {0, 1, 2, 3, 4, 5, 6, 7},
    "hix": {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11},
    "ld": {0, 1, 7, 8, 9, 10, 11},
    "clc": {0, 1, 2, 3, 11},
    "six": {0, 2, 3, 4, 5},  # SIXray labels guns, knives, scissors, pliers, wrenches only
}
# classes each test set really labels (scores are reported only for these)
LABELLED = {"pid": {0, 1, 2, 3, 4, 5, 6, 7}, "hix": {7, 8, 9, 11}, "ld": {7, 8, 9, 10, 11},
            "clc": {2, 3, 11}, "six": {0, 2, 3, 4, 5}}


def source_of(name):
    return os.path.basename(name).split("_", 1)[0]


def install_patches(nc=len(NAMES), gray_p=0.2):
    """Mosaic remembers which files it combined; Albumentations gets X-ray-relevant colour/compression transforms."""
    import albumentations as A
    from ultralytics.data import augment, base

    orig_cat = augment.Mosaic._cat_labels

    def cat(self, mosaic_labels):
        out = orig_cat(self, mosaic_labels)
        if out:
            out["srcs"] = "|".join(os.path.basename(l["im_file"]) for l in mosaic_labels)
        return out

    augment.Mosaic._cat_labels = cat

    # mosaic partners come from the same dataset, so each mosaic keeps that dataset's trusted negatives
    orig_gp = augment.Mosaic.get_params

    def get_params(self, labels):
        self._cur_src = source_of(labels["im_file"])
        return orig_gp(self, labels)

    def get_indexes(self):
        if not hasattr(self, "_by_src"):
            d = collections.defaultdict(list)
            for i, f in enumerate(self.dataset.im_files):
                d[source_of(f)].append(i)
            self._by_src = d
        pool = self._by_src.get(getattr(self, "_cur_src", None)) or range(len(self.dataset))
        return [random.choice(pool) for _ in range(self.n - 1)]

    augment.Mosaic.get_params = get_params
    augment.Mosaic.get_indexes = get_indexes

    orig_getitem = base.BaseDataset.__getitem__

    def getitem(self, i):
        lab = orig_getitem(self, i)
        lab.setdefault("srcs", os.path.basename(lab["im_file"]))
        return lab

    base.BaseDataset.__getitem__ = getitem

    try:
        jpeg = A.ImageCompression(quality_range=(40, 90), p=0.25)
    except TypeError:
        jpeg = A.ImageCompression(quality_lower=40, quality_upper=90, p=0.25)
    tfms = [A.ToGray(p=gray_p), jpeg, A.Blur(blur_limit=(3, 5), p=0.05), A.CLAHE(p=0.02)]
    orig_init = augment.Albumentations.__init__

    def init(self, p=1.0, transforms=None, flip_idx=None):
        orig_init(self, p=p, transforms=transforms if transforms is not None else tfms, flip_idx=flip_idx)

    augment.Albumentations.__init__ = init


def known_mask(batch, nc, device):
    import torch
    srcs = batch.get("srcs") or [os.path.basename(f) for f in batch["im_file"]]
    rows = []
    for s in srcs:
        k = set(range(nc))
        for f in s.split("|"):
            k &= KNOWN.get(source_of(f), set(range(nc)))  # mosaic of several datasets: trust only what all trust
        rows.append([c in k for c in range(nc)])
    return torch.tensor(rows, dtype=torch.bool, device=device)


def masked_criterion(model):
    """v8DetectionLoss whose class BCE skips unknown classes on background anchors (labelled objects stay fully supervised)."""
    import torch
    from ultralytics.utils.loss import v8DetectionLoss

    crit = v8DetectionLoss(model)
    raw = crit.bce
    state = {"known": None, "calls": 0, "masked_frac": []}

    def bce(pred, target):
        l = raw(pred, target)
        k = state["known"]
        if k is not None:
            fg = target.sum(-1, keepdim=True) > 0
            m = fg | k[:, None, :]
            if state["calls"] < 20:
                state["masked_frac"].append(1 - m.float().mean().item())
            l = l * m.to(l.dtype)
        return l

    crit.bce = bce
    orig_loss = crit.loss

    def loss(preds, batch):
        state["known"] = known_mask(batch, crit.nc, crit.device)
        try:
            return orig_loss(preds, batch)
        finally:
            state["known"] = None
            state["calls"] += 1
            if state["calls"] == 20:
                f = state["masked_frac"]
                mixed = sum(len({source_of(x) for x in str(t).split("|")}) > 1 for t in batch.get("srcs", []))
                print(f"[v3] loss mask active: on average {100 * sum(f) / len(f):.1f}% of class-anchor terms "
                      f"ignored over the first 20 batches; batch has srcs: {'srcs' in batch}; "
                      f"mixed-source mosaics in last batch: {mixed}/{len(batch.get('srcs', []))}", flush=True)

    crit.loss = loss
    return crit



# ------------------------------------------------------------------ build
def _names_from_yaml(path):
    import yaml
    n = yaml.safe_load(open(path))["names"]
    return {int(k): v for k, v in n.items()} if isinstance(n, dict) else dict(enumerate(n))


def _quota_sample(items, n, rnd, target, priority):
    """Pick n images: classes in `priority` take turns adding one image each until they reach `target` boxes
    (or run out), so no class is starved when most bags hold one item; then fill the rest at random."""
    cls_sets = [{b[0] for b in bs} for _, bs in items]
    cand = {c: [i for i, cs in enumerate(cls_sets) if c in cs] for c in priority}
    for c in cand:
        rnd.shuffle(cand[c])
    have, chosen, order = collections.Counter(), set(), []
    active = [c for c in priority if cand[c]]
    while active and len(order) < n:
        for c in list(active):
            while cand[c] and cand[c][-1] in chosen:
                cand[c].pop()
            if not cand[c] or have[c] >= target:
                active.remove(c)
                continue
            i = cand[c].pop()
            chosen.add(i); order.append(i)
            have.update(b[0] for b in items[i][1])
            if len(order) >= n:
                break
    rest = [i for i in range(len(items)) if i not in chosen]
    rnd.shuffle(rest)
    order += rest[:max(0, n - len(order))]
    return [items[i] for i in order[:n]]


def build(out_dir="/tmp/v3", tar_path="/vol/v3/data.tar", pid_train=18000, hix_train=6000, ld_train=7000,
          val_per_source=400, hix_test=3000, ld_test_n=3000, seed=0, cache="/vol/v3/labels_cache.json"):
    import cv2, tarfile, yaml
    rnd = random.Random(seed)
    t0 = time.time()
    pool = ThreadPoolExecutor(64)


    if os.path.exists(cache):
        C = json.load(open(cache))
        pid, hix, clc, ld, six = C["pid"], C["hix"], C["clc"], C["ld"], C["six"]
        print("[v3] using cached labels", flush=True)
    else:
        # --- PIDray (YOLO txt, original 12 ids)
        pid_map = resolve("pid", dict(enumerate(PID_NAMES)))
        pid = {s: [(p, remap(lab, pid_map)) for p, lab in load_pairs(yolo_pairs(f"/vol/data/{s}/images/*.png"), pool)]
               for s in ("train", "val", "test")}
        # --- HiXray (YOLO txt)
        hroot = "/vol/hixray/HiXRay_YOLO_Dataset"
        hix_map = resolve("hix", _names_from_yaml(f"{hroot}/dataset.yaml"))
        hix = {s: [(p, remap(lab, hix_map)) for p, lab in load_pairs(yolo_pairs(f"{hroot}/images/{s}/*.jpg"), pool)]
               for s in ("train", "val")}
        # --- CLCXray (YOLO txt, folder "Images")
        croot = "/vol/clcxray/CLCXray"
        clc_map = resolve("clc", _names_from_yaml(f"{croot}/datasetCD.yaml"))
        clc = {}
        for s in ("train", "val", "test"):
            pairs = [pl for pl in yolo_pairs(f"{croot}/{s}/Images/*.png", "Images", "labels") if os.path.exists(pl[1])]
            clc[s] = [(p, remap(lab, clc_map)) for p, lab in load_pairs(pairs, pool)]
        # --- LDXray (COCO json, view A only)
        ld = {}
        for s, js in (("train", "train.json"), ("test", "test.json")):
            j = json.load(open(f"/vol/ldxray/{js}"))
            ld_map = resolve("ld", {c["id"]: c["name"] for c in j["categories"]})
            boxes = collections.defaultdict(list)
            for a in j["annotations"]:
                boxes[a["image_id"]].append(a)
            items = []
            for im in j["images"]:
                W, H = im["width"], im["height"]
                bs = []
                for a in boxes.get(im["id"], []):
                    v = ld_map.get(a["category_id"])
                    if v is None:
                        continue
                    x, y, w, h = a["bbox"]
                    bs.append((v, (x + w / 2) / W, (y + h / 2) / H, w / W, h / H))
                items.append((f"/vol/ldxray/dataset/{s}_A/{im['file_name']}", bs))
            ld[s] = items
            del j
        # --- SIXray (YOLO txt, Roboflow copies: one image per original scan id, all splits; never trained on)
        six_map = resolve("six", _names_from_yaml("/vol/sixray/SIXray/data.yaml"))
        six, seen = [], set()
        for s in ("test", "valid", "train"):
            for p, lab in load_pairs(yolo_pairs(f"/vol/sixray/SIXray/{s}/images/*.jpg"), pool):
                sid = re.split(r"_jpg\.rf\.", os.path.basename(p))[0]
                if sid not in seen:
                    seen.add(sid)
                    six.append((p, remap(lab, six_map)))
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        json.dump({"pid": pid, "hix": hix, "clc": clc, "ld": ld, "six": six}, open(cache, "w"))
    print(f"[v3] labels read in {time.time() - t0:.0f}s", flush=True)

    def shuf(x):
        x = list(x); rnd.shuffle(x); return x

    hix_val = shuf(hix["val"])
    ld_test = shuf(ld["test"])
    splits = {
        "train": [("pid", it) for it in _quota_sample(pid["train"], pid_train, rnd, 2600, [0, 1, 2, 3, 4, 5, 6])]
                 + [("hix", it) for it in shuf(hix["train"])[:hix_train]]
                 + [("ld", it) for it in _quota_sample(ld["train"], ld_train, rnd, 2000, [10, 7, 9, 8, 11])]
                 + [("clc", it) for it in clc["train"]],
        "val": [("pid", it) for it in shuf(pid["val"])[:val_per_source]]
               + [("hix", it) for it in hix_val[:val_per_source]]
               + [("ld", it) for it in ld_test[:val_per_source]]
               + [("clc", it) for it in clc["val"][:val_per_source]],
        "test_pid": [("pid", it) for it in pid["test"]],
        "test_hix": [("hix", it) for it in hix_val[val_per_source:val_per_source + hix_test]],
        "test_ld": [("ld", it) for it in ld_test[val_per_source:val_per_source + ld_test_n]]
                   + [("ld", it) for it in ld_test[val_per_source + ld_test_n:] if any(b[0] == 10 for b in it[1])],
        "test_clc": [("clc", it) for it in clc["test"]],
        "test_six": [("six", it) for it in six],
    }
    S = {k: stats([(src, p, bs) for src, (p, bs) in v]) for k, v in splits.items()}
    print(json.dumps(S, indent=1), flush=True)

    # resize once (longest side 640) and write YOLO folders locally
    shutil.rmtree(out_dir, ignore_errors=True)
    jobs = []
    for split, items in splits.items():
        os.makedirs(f"{out_dir}/{split}/images", exist_ok=True)
        os.makedirs(f"{out_dir}/{split}/labels", exist_ok=True)
        for src, (p, bs) in items:
            stem = f"{src}_" + os.path.splitext(os.path.basename(p))[0]
            jobs.append((p, f"{out_dir}/{split}/images/{stem}.jpg", f"{out_dir}/{split}/labels/{stem}.txt", bs))

    def one(j):
        src, di, dl, bs = j
        img = cv2.imread(src)
        if img is None:
            return False
        h, w = img.shape[:2]
        k = 640 / max(h, w)
        if k < 1:
            img = cv2.resize(img, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(di, img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        with open(dl, "w") as f:
            f.write("\n".join(lines(bs)) + ("\n" if bs else ""))
        return True

    t1 = time.time()
    ok = list(pool.map(one, jobs))
    bad = [j[0] for j, o in zip(jobs, ok) if not o]
    print(f"[v3] wrote {sum(ok)} images in {time.time() - t1:.0f}s; unreadable: {len(bad)} {bad[:5]}", flush=True)
    S["unreadable"] = bad
    S["known_negatives"] = {k: sorted(NAMES[c] for c in v) for k, v in KNOWN.items()}
    json.dump(S, open(f"{out_dir}/stats.json", "w"), indent=1)

    os.makedirs(os.path.dirname(tar_path), exist_ok=True)
    t2 = time.time()
    with tarfile.open(tar_path, "w") as tf:
        tf.add(out_dir, arcname="v3")
    shutil.copy(f"{out_dir}/stats.json", os.path.join(os.path.dirname(tar_path), "stats.json"))
    print(f"[v3] tar {os.path.getsize(tar_path) / 2**30:.2f} GB written in {time.time() - t2:.0f}s", flush=True)
    return S
