"""Cross-scanner test: our PIDray-trained model on HiXray (never seen in training), CPU only.

Reports (1) detection of the hazards HiXray has (power banks, lighters) and
(2) false alarms on images that contain ONLY legal items (laptop, phone, tablet, cosmetic, water).
"""
import argparse, collections, glob, json, os, random, time

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=3000, help="max images to score (random sample)")
ap.add_argument("--conf", type=float, default=0.25)
a = ap.parse_args()
random.seed(0)

OURS = ["firearm", "ammunition", "knife", "tool_weapon", "powerbank", "flammable"]

yaml_path = next(iter(glob.glob("/kaggle/input/**/dataset.yaml", recursive=True)), None)
assert yaml_path, "HiXray not attached"
root = os.path.dirname(yaml_path)
print("HiXray root:", root, flush=True)
print(open(yaml_path).read(), flush=True)

import yaml
names = yaml.safe_load(open(yaml_path))["names"]
names = {int(k): v for k, v in names.items()} if isinstance(names, dict) else dict(enumerate(names))
print("HiXray classes:", names, flush=True)


def to_ours(n):
    n = n.lower()
    if "charger" in n or "power" in n:
        return "powerbank"
    if "lighter" in n:
        return "flammable"
    return None  # laptop / phone / tablet / cosmetic / water = legal items for our purposes


gt_map = {i: to_ours(n) for i, n in names.items()}
print("mapping:", {names[i]: gt_map[i] for i in names}, flush=True)

imgs = sorted(glob.glob(f"{root}/images/*/*.jpg") + glob.glob(f"{root}/images/*/*.png"))
print("total images:", len(imgs), collections.Counter(p.split("/")[-2] for p in imgs), flush=True)


def label_path(p):
    return p.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"


def read_gt(p):
    lp = label_path(p)
    out = []
    if os.path.exists(lp):
        for line in open(lp):
            q = line.split()
            if len(q) >= 5:
                out.append((int(float(q[0])), *map(float, q[1:5])))
    return out


random.shuffle(imgs)
imgs = imgs[: a.n]


def iou(b1, b2):
    x1 = max(b1[0], b2[0]); y1 = max(b1[1], b2[1]); x2 = min(b1[2], b2[2]); y2 = min(b1[3], b2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    u = (b1[2] - b1[0]) * (b1[3] - b1[1]) + (b2[2] - b2[0]) * (b2[3] - b2[1]) - inter
    return inter / u if u > 0 else 0


def xyxy(cx, cy, w, h):
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


from ultralytics import YOLO
model = YOLO(next(iter(glob.glob("/kaggle/input/**/hazard_yolo11s.pt", recursive=True))))

THRS = [0.25, 0.5, 0.7]
haz_total = {"powerbank": 0, "flammable": 0}
haz_hit = {t: {"powerbank": 0, "flammable": 0} for t in THRS}
legal_imgs = 0
legal_alarm = {t: 0 for t in THRS}
legal_alarm_cls = {t: collections.Counter() for t in THRS}
legal_by_item = collections.defaultdict(lambda: [0, {t: 0 for t in THRS}])
haz_imgs = 0
haz_img_hit = {t: 0 for t in THRS}
haz_img_other_alarm = {t: 0 for t in THRS}
t0 = time.time()
for k, p in enumerate(imgs):
    gt = read_gt(p)
    r = model.predict(p, conf=0.25, imgsz=640, device="cpu", verbose=False)[0]
    H, W = r.orig_shape
    preds = [(OURS[int(c)], float(s), tuple(b)) for b, c, s in zip(
        (r.boxes.xyxyn.tolist()), r.boxes.cls.tolist(), r.boxes.conf.tolist())]
    hz = [(gt_map[c], xyxy(*rest)) for c, *rest in gt if gt_map.get(c)]
    if hz:
        haz_imgs += 1
        for t in THRS:
            ok_img = False
            for cls, gb in hz:
                if t == THRS[0]:
                    haz_total[cls] += 1
                hit = any(pc == cls and ps >= t and iou(pb, gb) >= 0.5 for pc, ps, pb in preds)
                if hit:
                    haz_hit[t][cls] += 1
                    ok_img = True
            haz_img_hit[t] += ok_img
    else:
        legal_imgs += 1
        legal_items = sorted({names[c] for c, *_ in gt})
        for t in THRS:
            al = [pc for pc, ps, _ in preds if ps >= t]
            if al:
                legal_alarm[t] += 1
                legal_alarm_cls[t].update(set(al))
        for it in legal_items:
            legal_by_item[it][0] += 1
            for t in THRS:
                if any(ps >= t for _, ps, _ in preds):
                    legal_by_item[it][1][t] += 1
    if (k + 1) % 250 == 0:
        print(f"[{k+1}/{len(imgs)}] {time.time()-t0:.0f}s", flush=True)

res = {
    "images_scored": len(imgs), "hazard_images": haz_imgs, "legal_only_images": legal_imgs,
    "hazard_boxes": haz_total,
    "box_recall_iou50": {str(t): {c: (haz_hit[t][c] / haz_total[c] if haz_total[c] else None) for c in haz_total} for t in THRS},
    "image_level_hazard_detection_rate": {str(t): (haz_img_hit[t] / haz_imgs if haz_imgs else None) for t in THRS},
    "legal_image_false_alarm_rate": {str(t): (legal_alarm[t] / legal_imgs if legal_imgs else None) for t in THRS},
    "false_alarms_per_1000_legal_images": {str(t): (1000 * legal_alarm[t] / legal_imgs if legal_imgs else None) for t in THRS},
    "false_alarm_classes": {str(t): dict(legal_alarm_cls[t]) for t in THRS},
    "false_alarm_by_legal_item": {k: {"images": v[0], **{str(t): v[1][t] for t in THRS}} for k, v in legal_by_item.items()},
}
os.makedirs("/kaggle/working", exist_ok=True)
json.dump(res, open("/kaggle/working/hixray_eval.json", "w"), indent=1)
print(json.dumps(res, indent=1), flush=True)
