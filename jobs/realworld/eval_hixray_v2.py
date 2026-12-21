"""HiXray cross-scanner evaluation, v2 (local, ONNX, CPU).

Phase 1 (infer): run the model once per sampled image, store predictions + ground truth in a
JSONL file (resumable). Phase 2 (analyse): all metrics computed offline from that file.
Phase 3 (audit): draw false alarms and misses so a human can check them.

Design notes (see conversation review):
- HiXray labels only 8 classes. Hazards we can verify: Portable_Charger_1/2 -> powerbank,
  Nonmetallic_Lighter -> flammable. Everything our model says about firearm / ammunition / knife /
  tool_weapon is UNVERIFIABLE here (not labelled) and is reported separately for visual audit.
- 'Cosmetic' may include aerosols, which our 'flammable' class (trained on PIDray Sprayer) is meant
  to catch, so flammable-on-cosmetic is reported separately as "debatable", not as a plain false alarm.
- Phones/tablets/laptops hold lithium batteries: powerbank-on-electronics is reported separately.
- Strict detection = right class + IoU>=0.5 (one-to-one matching). Lenient = any alarm on the image.
- 'Legal-only' HiXray images deliberately contain electronics, so their alarm rate is a hard-negative
  rate, not a false-alarm rate for a normal stream of bags.
"""
import argparse, collections, glob, html, json, os, random, time

import cv2
import numpy as np

OURS = ["firearm", "ammunition", "knife", "tool_weapon", "powerbank", "flammable"]
UNVERIFIABLE = {"firearm", "ammunition", "knife", "tool_weapon"}
ELECTRONICS = {"Mobile_Phone", "Tablet", "Laptop"}
THRS = [0.25, 0.5, 0.7]


def to_ours(n):
    n = n.lower()
    if "charger" in n or "power" in n:
        return "powerbank"
    if "lighter" in n:
        return "flammable"
    return None


# ---------------------------------------------------------------- inference
class OnnxYolo:
    def __init__(self, path):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, (os.cpu_count() or 4) - 2)  # leave the laptop usable
        self.sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        shape = self.sess.get_outputs()[0].shape
        assert shape[1] == 4 + len(OURS), f"unexpected ONNX output shape {shape}"

    def __call__(self, img, conf=0.10, nms_iou=0.7, size=640):
        h, w = img.shape[:2]
        s = min(size / h, size / w)
        nw, nh = round(w * s), round(h * s)
        canvas = np.full((size, size, 3), 114, np.uint8)
        px, py = (size - nw) // 2, (size - nh) // 2
        canvas[py:py + nh, px:px + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        x = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        out = self.sess.run(None, {self.inp: np.ascontiguousarray(x)})[0][0].T
        scores = out[:, 4:]
        cls, sc = scores.argmax(1), scores.max(1)
        keep = sc >= conf
        out, cls, sc = out[keep], cls[keep], sc[keep]
        res = []
        if not len(sc):
            return res
        boxes = np.stack([out[:, 0] - out[:, 2] / 2, out[:, 1] - out[:, 3] / 2, out[:, 2], out[:, 3]], 1)
        for c in np.unique(cls):
            m = cls == c
            idx = cv2.dnn.NMSBoxes(boxes[m].tolist(), sc[m].tolist(), conf, nms_iou)
            for i in np.array(idx).reshape(-1):
                bx, by, bw, bh = boxes[m][i]
                x1, y1 = (bx - px) / s / w, (by - py) / s / h
                x2, y2 = (bx + bw - px) / s / w, (by + bh - py) / s / h
                res.append([OURS[int(c)], round(float(sc[m][i]), 4),
                            [round(max(0.0, x1), 5), round(max(0.0, y1), 5), round(min(1.0, x2), 5), round(min(1.0, y2), 5)]])
        return res


def read_gt(lp, names):
    out = []
    if os.path.exists(lp):
        for line in open(lp):
            q = line.split()
            if len(q) >= 5:
                c, cx, cy, bw, bh = int(float(q[0])), *map(float, q[1:5])
                out.append([names[c], [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]])
    return out


def infer(a, root, names):
    imgs = sorted(p.replace("\\", "/") for p in glob.glob(f"{root}/images/*/*.jpg") + glob.glob(f"{root}/images/*/*.png"))
    random.Random(0).shuffle(imgs)
    imgs = imgs[: a.n]
    lp = lambda p: p.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
    found = sum(os.path.exists(lp(p)) for p in imgs[:200])
    print(f"label files found for {found}/200 sampled images", flush=True)
    assert found > 150, "label paths are wrong - refusing to score"

    done = set()
    if os.path.exists(a.preds):
        done = {json.loads(l)["image"] for l in open(a.preds)}
        print(f"resuming: {len(done)} images already scored", flush=True)
    model = OnnxYolo(a.onnx)
    t0, n_new = time.time(), 0
    with open(a.preds, "a") as f:
        for k, p in enumerate(imgs):
            if p in done:
                continue
            img = cv2.imread(p)
            rec = {"image": p, "gt": read_gt(lp(p), names), "pred": model(img)}
            f.write(json.dumps(rec) + "\n")
            n_new += 1
            if n_new % 100 == 0:
                f.flush()
                el = time.time() - t0
                print(f"[{len(done) + n_new}/{len(imgs)}] {el:.0f}s, {el / n_new:.2f}s/img", flush=True)


# ---------------------------------------------------------------- analysis
def iou(b1, b2):
    x1, y1, x2, y2 = max(b1[0], b2[0]), max(b1[1], b2[1]), min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    u = (b1[2] - b1[0]) * (b1[3] - b1[1]) + (b2[2] - b2[0]) * (b2[3] - b2[1]) - inter
    return inter / u if u > 0 else 0


def match(gts, preds):
    """One-to-one greedy matching by score. gts: [(cls, box)], preds: [(cls, score, box)] -> matched gt idx set."""
    used, hit = set(), set()
    for pc, ps, pb in sorted(preds, key=lambda x: -x[1]):
        best, bi = 0.5, None
        for gi, (gc, gb) in enumerate(gts):
            if gi in hit or gc != pc:
                continue
            v = iou(pb, gb)
            if v >= best:
                best, bi = v, gi
        if bi is not None:
            hit.add(bi)
    return hit


def analyse(a):
    recs = [json.loads(l) for l in open(a.preds)]
    R = {"images_scored": len(recs), "notes": [
        "HiXray-only labels: firearm/ammunition/knife/tool_weapon alarms cannot be verified without looking.",
        "legal_only images deliberately contain electronics: hard-negative rate, not a normal-bag false-alarm rate.",
        "flammable on Cosmetic is 'debatable' (aerosols); powerbank on phone/tablet/laptop reported separately."]}
    haz_recs, legal_recs = [], []
    for r in recs:
        gts = [(to_ours(c), b) for c, b in r["gt"] if to_ours(c)]
        (haz_recs if gts else legal_recs).append((r, gts))
    R["hazard_images"], R["legal_only_images"] = len(haz_recs), len(legal_recs)

    per_t = {}
    for t in THRS:
        tot, hit = collections.Counter(), collections.Counter()
        img_strict = img_lenient = 0
        for r, gts in haz_recs:
            preds = [p for p in r["pred"] if p[1] >= t]
            h = match(gts, preds)
            for gi, (gc, _) in enumerate(gts):
                tot[gc] += 1
                hit[gc] += gi in h
            img_strict += bool(h)
            img_lenient += bool(preds)
        alarm_imgs = 0
        by_pred = collections.Counter()
        by_item_pred = collections.defaultdict(collections.Counter)
        item_imgs = collections.Counter()
        plain_fa = 0  # alarm that is not flammable-on-cosmetic and not powerbank-on-electronics and verifiable
        for r, _ in legal_recs:
            items = {c for c, _ in r["gt"]}
            for it in items:
                item_imgs[it] += 1
            preds = [p for p in r["pred"] if p[1] >= t]
            if preds:
                alarm_imgs += 1
            classes = {p[0] for p in preds}
            for c in classes:
                by_pred[c] += 1
                for it in items:
                    by_item_pred[it][c] += 1
            explained = set()
            if "Cosmetic" in items:
                explained.add("flammable")
            if items & ELECTRONICS:
                explained.add("powerbank")
            if classes - explained - UNVERIFIABLE:
                plain_fa += 1
        n_leg = len(legal_recs) or 1
        per_t[str(t)] = {
            "hazard_box_recall_strict": {c: round(hit[c] / tot[c], 3) for c in tot},
            "hazard_boxes": dict(tot),
            "hazard_image_detect_strict": round(img_strict / (len(haz_recs) or 1), 3),
            "hazard_image_detect_lenient_any_alarm": round(img_lenient / (len(haz_recs) or 1), 3),
            "legal_only_any_alarm_rate": round(alarm_imgs / n_leg, 3),
            "legal_only_clear_false_alarm_rate": round(plain_fa / n_leg, 3),
            "legal_only_alarms_by_predicted_class": dict(by_pred),
            "legal_items_x_predicted_class(images)": {it: dict(v) for it, v in by_item_pred.items()},
            "legal_item_image_counts": dict(item_imgs),
        }
    R["by_threshold"] = per_t
    json.dump(R, open(os.path.join(a.out, "hixray_eval_v2.json"), "w"), indent=1)
    print(json.dumps(R, indent=1), flush=True)
    return recs, haz_recs, legal_recs


# ---------------------------------------------------------------- audit images
def audit(a, haz_recs, legal_recs, t=0.5, k=24):
    d = os.path.join(a.out, "audit")
    os.makedirs(d, exist_ok=True)
    rnd = random.Random(1)
    fa = [r for r, _ in legal_recs if any(p[1] >= t for p in r["pred"])]
    miss = []
    for r, gts in haz_recs:
        preds = [p for p in r["pred"] if p[1] >= t]
        if len(match(gts, preds)) < len(gts):
            miss.append(r)
    hitlist = [r for r, gts in haz_recs if len(match(gts, [p for p in r["pred"] if p[1] >= t])) == len(gts)]
    groups = [("False alarms on legal-only bags", rnd.sample(fa, min(k, len(fa)))),
              ("Missed power banks / lighters", rnd.sample(miss, min(k // 2, len(miss)))),
              ("Correct detections (sanity check of the ONNX pipeline)", rnd.sample(hitlist, min(8, len(hitlist))))]
    pal = {"firearm": (0, 0, 255), "ammunition": (0, 140, 255), "knife": (255, 0, 255),
           "tool_weapon": (255, 200, 0), "powerbank": (0, 200, 255), "flammable": (0, 90, 220)}
    page = ['<!doctype html><meta charset="utf-8"><title>HiXray audit</title><style>body{font:15px system-ui;background:#111;color:#eee;margin:24px}'
            'img{width:100%;max-width:1400px;border-radius:6px}p{color:#aaa;margin:4px 0 22px}</style>',
            f'<h1>HiXray audit (threshold {t})</h1><p>Green = HiXray ground truth (its own 8 classes). '
            'Coloured = our model. HiXray does not label knives, guns, tools or ammunition, so check those by eye.</p>']
    n = 0
    for title, rs in groups:
        page.append(f"<h2>{html.escape(title)} ({len(rs)})</h2>")
        for r in rs:
            img = cv2.imread(r["image"])
            h, w = img.shape[:2]
            for c, b in r["gt"]:
                x1, y1, x2, y2 = int(b[0] * w), int(b[1] * h), int(b[2] * w), int(b[3] * h)
                cv2.rectangle(img, (x1, y1), (x2, y2), (60, 200, 60), 2)
                cv2.putText(img, c, (x1, min(h - 4, y2 + 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (60, 200, 60), 2, cv2.LINE_AA)
            for c, s, b in r["pred"]:
                if s < t:
                    continue
                x1, y1, x2, y2 = int(b[0] * w), int(b[1] * h), int(b[2] * w), int(b[3] * h)
                cv2.rectangle(img, (x1, y1), (x2, y2), pal[c], 2)
                cv2.putText(img, f"{c} {s:.2f}", (x1, max(14, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, pal[c], 2, cv2.LINE_AA)
            sc = 700 / max(h, w)
            img = cv2.resize(img, None, fx=sc, fy=sc) if sc < 1 else img
            fn = f"{n:03d}.jpg"
            cv2.imwrite(os.path.join(d, fn), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
            gt_s = ", ".join(sorted({c for c, _ in r["gt"]})) or "none"
            pr_s = ", ".join(f"{c} {s:.2f}" for c, s, _ in r["pred"] if s >= t) or "none"
            page.append(f'<img src="{fn}" loading="lazy"><p>{html.escape(os.path.basename(r["image"]))} &middot; '
                        f'truth: {html.escape(gt_s)} &middot; model: {html.escape(pr_s)}</p>')
            n += 1
    open(os.path.join(d, "index.html"), "w", encoding="utf-8").write("\n".join(page))
    print(f"audit page: {os.path.join(d, 'index.html')} ({n} images)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--out", default="results")
    ap.add_argument("--analyse-only", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    a.preds = os.path.join(a.out, "hixray_preds.jsonl")
    import yaml
    yp = next(iter(glob.glob(os.path.join(a.root, "**", "dataset.yaml"), recursive=True)))
    root = os.path.dirname(yp).replace("\\", "/")
    nm = yaml.safe_load(open(yp))["names"]
    names = {int(k): v for k, v in nm.items()} if isinstance(nm, dict) else dict(enumerate(nm))
    print("classes:", names, "| mapping:", {v: to_ours(v) for v in names.values()}, flush=True)
    if not a.analyse_only:
        infer(a, root, names)
    _, haz, leg = analyse(a)
    audit(a, haz, leg)
