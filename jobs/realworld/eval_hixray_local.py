"""Cross-scanner test: our PIDray-trained model on HiXray (never seen in training), CPU only.

Reports (1) detection of the hazards HiXray has (power banks, lighters) and
(2) false alarms on images that contain ONLY legal items (laptop, phone, tablet, cosmetic, water).
"""
import argparse, collections, glob, json, os, random, time

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=3000, help="max images to score (random sample)")
ap.add_argument("--conf", type=float, default=0.25)
ap.add_argument("--root", required=True, help="folder containing dataset.yaml (HiXRay_YOLO_Dataset)")
ap.add_argument("--onnx", required=True)
ap.add_argument("--out", default=".")
a = ap.parse_args()
random.seed(0)

OURS = ["firearm", "ammunition", "knife", "tool_weapon", "powerbank", "flammable"]

yaml_path = next(iter(glob.glob(os.path.join(a.root, "**", "dataset.yaml"), recursive=True)), None)
assert yaml_path, "dataset.yaml not found under --root"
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

root = root.replace("\\", "/")
imgs = sorted(p.replace("\\", "/") for p in glob.glob(f"{root}/images/*/*.jpg") + glob.glob(f"{root}/images/*/*.png"))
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
_found = sum(os.path.exists(label_path(p)) for p in imgs[:200])
print(f"label files found for {_found}/200 sampled images", flush=True)
assert _found > 150, "label paths are wrong - refusing to score"


def iou(b1, b2):
    x1 = max(b1[0], b2[0]); y1 = max(b1[1], b2[1]); x2 = min(b1[2], b2[2]); y2 = min(b1[3], b2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    u = (b1[2] - b1[0]) * (b1[3] - b1[1]) + (b2[2] - b2[0]) * (b2[3] - b2[1]) - inter
    return inter / u if u > 0 else 0


def xyxy(cx, cy, w, h):
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


import cv2, numpy as np, onnxruntime as ort
sess = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
inp = sess.get_inputs()[0].name


def predict(path, conf=0.25, nms_iou=0.7, size=640):
    """Letterbox -> ONNX -> NMS. Returns [(class_name, score, (x1,y1,x2,y2) normalised)]."""
    img = cv2.imread(path)
    h, w = img.shape[:2]
    s = min(size / h, size / w)
    nw, nh = round(w * s), round(h * s)
    canvas = np.full((size, size, 3), 114, np.uint8)
    px, py = (size - nw) // 2, (size - nh) // 2
    canvas[py:py + nh, px:px + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    x = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    out = sess.run(None, {inp: np.ascontiguousarray(x)})[0][0].T  # (8400, 4+nc)
    scores = out[:, 4:]
    cls = scores.argmax(1)
    sc = scores.max(1)
    keep = sc >= conf
    out, cls, sc = out[keep], cls[keep], sc[keep]
    if not len(sc):
        return []
    boxes = np.stack([out[:, 0] - out[:, 2] / 2, out[:, 1] - out[:, 3] / 2, out[:, 2], out[:, 3]], 1)
    res = []
    for c in np.unique(cls):
        m = cls == c
        idx = cv2.dnn.NMSBoxes(boxes[m].tolist(), sc[m].tolist(), conf, nms_iou)
        for i in np.array(idx).reshape(-1):
            bx, by, bw, bh = boxes[m][i]
            x1, y1, x2, y2 = (bx - px) / s / w, (by - py) / s / h, (bx + bw - px) / s / w, (by + bh - py) / s / h
            res.append((OURS[int(c)], float(sc[m][i]), (max(0, x1), max(0, y1), min(1, x2), min(1, y2))))
    return res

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
    preds = predict(p, conf=0.25)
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
os.makedirs(a.out, exist_ok=True)
json.dump(res, open(os.path.join(a.out, "hixray_eval.json"), "w"), indent=1)
print(json.dumps(res, indent=1), flush=True)
