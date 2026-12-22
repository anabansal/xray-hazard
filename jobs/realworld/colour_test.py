"""Does the model rely on colour, or on shape and density?

Runs v2 on the same held-out bags three times:
  original   - as the scanner showed it
  grey       - colour removed (brightness = density kept, shapes kept)
  hue-swap   - colours changed (orange<->blue, green stays) but brightness and shapes kept
If recall barely moves, the model uses shape/density. If it collapses, it depends on colour.

usage: python jobs/realworld/colour_test.py
"""
import collections
import json
import os
import sys

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "stream"))
from detector import Detector  # noqa: E402

NAMES = ["firearm", "ammunition", "knife", "flammable", "tool_weapon", "powerbank", "phone", "laptop_tablet", "liquid_cosmetic"]


def grey(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def hue_swap(img):
    return img[:, :, ::-1].copy()  # BGR -> RGB: orange shows as blue, blue as orange


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def main():
    m = json.load(open("data/pid_sample/manifest.json"))
    bags = []
    for p, lines in json.load(open("data/pid_test60/list.json")):  # PIDray threats
        bags.append(("data/pid_test60/" + p.split("/")[-1], lines))
    for p, lines in m["splits"]["test_hix"][:150]:  # HiXray electronics, liquids, lighters
        bags.append(("data/hixray/HiXRay_YOLO_Dataset/images/val/" + p.split("/")[-1], lines))
    bags = [b for b in bags if os.path.exists(b[0])]
    print("bags:", len(bags))

    det = Detector("modal-out-v2/hazard_v2.onnx")
    res = {v: collections.Counter() for v in ("original", "grey", "hue-swap")}
    tot = collections.Counter()
    for k, (path, lines) in enumerate(bags):
        img = cv2.imread(path)
        h, w = img.shape[:2]
        gt = []
        for l in lines:
            c, cx, cy, bw, bh = l.split()
            cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
            gt.append((NAMES[int(c)], [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]))
        for name, _ in gt:
            tot[name] += 1
        for v, f in (("original", lambda x: x), ("grey", grey), ("hue-swap", hue_swap)):
            dets, _ = det(f(img), conf=0.5)
            for name, box in gt:
                if any(d[0] == name and iou(d[2], box) >= 0.5 for d in dets):
                    res[v][name] += 1
        if k % 50 == 0:
            print(f"  {k}/{len(bags)}", flush=True)

    rows = {n: {"items": tot[n], **{v: round(res[v][n] / tot[n], 2) for v in res}} for n in NAMES if tot[n]}
    print(f"\n{'class':16s} {'items':>5s} {'original':>9s} {'grey':>6s} {'hue-swap':>9s}")
    for n, r in rows.items():
        print(f"{n:16s} {r['items']:5d} {r['original']:9.2f} {r['grey']:6.2f} {r['hue-swap']:9.2f}")
    json.dump(rows, open("results/colour_test.json", "w"), indent=1)
    # save one example of each variant for the README / user
    ex = cv2.imread(bags[0][0])
    cv2.imwrite("results/colour_variants.jpg", cv2.hconcat([cv2.resize(x, (400, 400)) for x in (ex, grey(ex), hue_swap(ex))]))


if __name__ == "__main__":
    main()
