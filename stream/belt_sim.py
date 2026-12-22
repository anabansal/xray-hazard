"""Make a fake scanner-monitor video: bags scroll in from the right like on a belt.

Lets us test the stream pipeline before we have a real scanner feed. Each bag scan is scaled to the
screen height and laid on one long white strip with gaps; the screen window slides along it. A grey
toolbar on top imitates the scanner UI, so --roi has to be used to skip it, as on a real screen.
Also writes the list of bags and their ground-truth labels to <out>.bags.json.

usage: python stream/belt_sim.py --out belt.mp4 --hixray 8 --sixray 4
"""
import argparse
import glob
import json
import random

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="belt.mp4")
    ap.add_argument("--hixray", type=int, default=8)
    ap.add_argument("--sixray", type=int, default=4)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=640)
    ap.add_argument("--speed", type=int, default=10, help="belt pixels per frame")
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--gap", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--list", default=None, help="JSON list of {file, source, labels}: use exactly these bags")
    a = ap.parse_args()
    random.seed(a.seed)

    hix = sorted(glob.glob("data/hixray/HiXRay_YOLO_Dataset/images/val/*.jpg"))
    six = []
    for p in sorted(glob.glob("data/sixray_color/SIXray/test/images/*.jpg")):
        lp = p.replace("\\", "/").replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
        try:
            if any(l.split()[0] == "0" for l in open(lp)):  # contains a gun
                six.append(p)
        except OSError:
            pass
    bags = random.sample(hix, min(a.hixray, len(hix))) + random.sample(six, min(a.sixray, len(six)))
    given = {}
    if a.list:
        given = {e["file"]: e for e in json.load(open(a.list))}
        bags = list(given)
    random.shuffle(bags)

    H, W, toolbar = a.height, a.width, 40
    parts, meta, x = [np.full((H, W, 3), 255, np.uint8)], [], W
    for p in bags:
        img = cv2.imread(p)
        img = cv2.resize(img, (round(img.shape[1] * H / img.shape[0]), H))
        lp = p.replace("\\", "/").replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
        try:
            labels = [l.split()[0] for l in open(lp)]
        except OSError:
            labels = []
        e = given.get(p, {})
        meta.append(dict(file=p.replace("\\", "/"), x_on_strip=x, width=img.shape[1],
                         source=e.get("source", "sixray" if "sixray" in p else "hixray"),
                         labels=e.get("labels"), label_ids=labels))
        parts += [img, np.full((H, a.gap, 3), 255, np.uint8)]
        x += img.shape[1] + a.gap
    parts.append(np.full((H, W, 3), 255, np.uint8))
    strip = np.hstack(parts)

    vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (W, H + toolbar))
    n = 0
    for off in range(0, strip.shape[1] - W, a.speed):
        bar = np.full((toolbar, W, 3), 60, np.uint8)
        cv2.putText(bar, "SCANNER 1   BELT >   HI-PEN  ORGANIC  INV   " + time_str(n / a.fps), (10, 27),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1)
        vw.write(np.vstack([bar, strip[:, off:off + W]]))
        n += 1
    vw.release()
    json.dump(meta, open(a.out + ".bags.json", "w"), indent=1)
    print(f"wrote {a.out}: {n} frames ({n / a.fps:.0f}s), {len(bags)} bags, ROI = 0,{toolbar},{W},{H}")


def time_str(s):
    return f"00:{int(s) // 60:02d}:{int(s) % 60:02d}"


if __name__ == "__main__":
    main()
