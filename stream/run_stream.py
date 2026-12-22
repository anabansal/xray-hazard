"""Live hazard detection on an X-ray scanner's video stream.

Source can be:
  a capture-card / webcam index   --source 0      (HDMI/VGA splitter on the operator monitor -> USB capture card)
  a network stream                --source rtsp://...  or http://...
  a recorded video                --source belt.mp4

Pipeline per processed frame:
  1. crop the image area of the screen (--roi), skipping the scanner's own toolbars
  2. estimate how far the belt moved since the last frame (phase correlation, horizontal only)
  3. detect items (tiled ONNX YOLO on CPU)
  4. track items across frames, shifting old boxes by the belt motion, so one item = one track
  5. an item is CONFIRMED only after it is seen in --confirm frames (kills one-frame flicker)
  6. each confirmed alarm/inspect item fires exactly one event: logged to events.jsonl + snapshot

usage:
  python stream/run_stream.py --source belt.mp4 --save out.mp4
  python stream/run_stream.py --source 0 --roi 0,60,1280,640 --show --beep
"""
import argparse
import json
import os
import sys
import threading
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from detector import Detector, group_of  # noqa: E402

COLOR = {"alarm": (0, 0, 255), "inspect": (0, 165, 255), "safe": (60, 180, 60)}


class LatestFrame:
    """For live sources: keep only the newest frame so processing never falls behind the belt."""

    def __init__(self, cap):
        self.cap, self.frame, self.ok = cap, None, True
        self.lock = threading.Lock()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.ok:
            ok, f = self.cap.read()
            if not ok:
                self.ok = False
                break
            with self.lock:
                self.frame = f

    def read(self):
        with self.lock:
            f, self.frame = self.frame, None
        return f


def overlap(a, b):
    """Intersection over the SMALLER box: a half-visible item (entering the screen, or cut by a
    tile edge) still matches its full box, which plain IoU would not."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy / (small + 1e-9)


class Tracker:
    def __init__(self, confirm=2, max_miss=4, match_iou=0.5):
        self.tracks, self.next_id = [], 1
        self.fired = []  # boxes of items that already raised an event, moved with the belt
        self.confirm, self.max_miss, self.match_iou = confirm, max_miss, match_iou

    def update(self, dets, dx, width):
        for t in self.tracks:  # move every known item with the belt
            t["box"] = [t["box"][0] + dx, t["box"][1], t["box"][2] + dx, t["box"][3]]
        self.fired = [(g, [b[0] + dx, b[1], b[2] + dx, b[3]]) for g, b in self.fired if b[2] + dx > 0 and b[0] + dx < width]
        used = set()
        for t in sorted(self.tracks, key=lambda t: -t["conf"]):
            best, bi = 0, None
            for i, (n, p, b) in enumerate(dets):
                if i in used or group_of(n) != t["group"]:
                    continue
                v = overlap(t["box"], b)
                if v > best:
                    best, bi = v, i
            if bi is not None and best >= self.match_iou:
                n, p, b = dets[bi]
                used.add(bi)
                t.update(box=b, hits=t["hits"] + 1, miss=0)
                if p > t["conf"]:
                    t.update(conf=p, name=n)
            else:
                t["miss"] += 1
        for i, (n, p, b) in enumerate(dets):
            if i not in used:
                self.tracks.append(dict(id=self.next_id, name=n, group=group_of(n), conf=p, box=b,
                                        hits=1, miss=0, fired=False))
                self.next_id += 1
        # drop items that left the screen or were lost
        self.tracks = [t for t in self.tracks if t["miss"] <= self.max_miss and t["box"][2] > 0 and t["box"][0] < width]
        return [t for t in self.tracks if t["hits"] >= self.confirm]

    def should_fire(self, t):
        """One event per physical item, even if its track broke and restarted."""
        if t["fired"]:
            return False
        t["fired"] = True
        if any(g == t["group"] and overlap(b, t["box"]) >= 0.3 for g, b in self.fired):
            return False
        self.fired.append((t["group"], list(t["box"])))
        return True


def belt_shift(prev, cur):
    """Horizontal belt motion in pixels between two grey frames (negative = moving left)."""
    if prev is None or prev.shape != cur.shape:
        return 0.0
    k = 4  # estimate on a 1/4-size image: fast and plenty precise
    a = cv2.resize(prev, None, fx=1 / k, fy=1 / k).astype(np.float32)
    b = cv2.resize(cur, None, fx=1 / k, fy=1 / k).astype(np.float32)
    win = cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(a, b, win)
    return float(dx * k) if resp > 0.05 else 0.0


def draw(roi, confirmed, fps):
    out = roi.copy()
    for t in confirmed:
        x1, y1, x2, y2 = map(int, t["box"])
        c = COLOR[t["group"]]
        cv2.rectangle(out, (x1, y1), (x2, y2), c, 3 if t["group"] != "safe" else 1)
        cv2.putText(out, f"{t['name']} {t['conf']:.2f}", (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)
    alarms = sorted({t["name"] for t in confirmed if t["group"] == "alarm"})
    checks = sorted({t["name"] for t in confirmed if t["group"] == "inspect"})
    if alarms:
        text, c = "ALARM: " + ", ".join(alarms), (0, 0, 255)
    elif checks:
        text, c = "CHECK: " + ", ".join(checks), (0, 140, 255)
    else:
        text, c = "CLEAR", (40, 160, 40)
    bar = np.full((44, out.shape[1], 3), c, np.uint8)
    cv2.putText(bar, text, (12, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    cv2.putText(bar, f"{fps:4.1f} fps", (out.shape[1] - 120, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return np.vstack([bar, out])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="camera/capture index, rtsp/http URL, or video file")
    ap.add_argument("--model", default="modal-out-v3/hazard_v3.onnx")
    ap.add_argument("--roi", default=None, help="x,y,w,h of the image area on the screen")
    ap.add_argument("--conf", type=float, default=0.25, help="raw detection threshold")
    ap.add_argument("--alarm-conf", type=float, default=0.5, help="an item must reach this once to raise an event")
    ap.add_argument("--confirm", type=int, default=2, help="frames an item must be seen in")
    ap.add_argument("--every", type=int, default=3, help="video files: process every Nth frame")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--save", default=None, help="write the annotated stream to this mp4")
    ap.add_argument("--log", default="stream_log")
    ap.add_argument("--beep", action="store_true")
    a = ap.parse_args()

    src = int(a.source) if a.source.isdigit() else a.source
    live = isinstance(src, int) or "://" in str(src)
    cap = cv2.VideoCapture(src, cv2.CAP_DSHOW) if isinstance(src, int) and os.name == "nt" else cv2.VideoCapture(src)
    if not cap.isOpened():
        sys.exit(f"cannot open source {a.source}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25
    reader = LatestFrame(cap) if live else None

    det = Detector(a.model)
    trk = Tracker(confirm=a.confirm)
    os.makedirs(f"{a.log}/snapshots", exist_ok=True)
    events = open(f"{a.log}/events.jsonl", "a")
    writer, prev, n_frame, n_proc, t0 = None, None, 0, 0, time.time()
    fps = 0.0

    while True:
        if live:
            frame = reader.read()
            if frame is None:
                if not reader.ok:
                    break
                time.sleep(0.005)
                continue
        else:
            ok, frame = cap.read()
            if not ok:
                break
            n_frame += 1
            if n_frame % a.every:
                continue
        x, y, w, h = map(int, a.roi.split(",")) if a.roi else (0, 0, frame.shape[1], frame.shape[0])
        roi = frame[y:y + h, x:x + w]
        tic = time.time()
        grey = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        dx = belt_shift(prev, grey)
        prev = grey
        dets, ntiles = det(roi, conf=a.conf)
        confirmed = trk.update(dets, dx, roi.shape[1])
        fps = 0.9 * fps + 0.1 / max(1e-3, time.time() - tic) if n_proc else 1 / max(1e-3, time.time() - tic)
        n_proc += 1

        for t in confirmed:
            if t["group"] == "safe" or t["conf"] < a.alarm_conf or not trk.should_fire(t):
                continue
            ev = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), frame=n_frame or n_proc, item=t["id"],
                      cls=t["name"], group=t["group"], conf=round(t["conf"], 3), box=[int(v) for v in t["box"]])
            snap = f"{a.log}/snapshots/{n_proc:06d}_{t['id']}_{t['name']}.jpg"
            cv2.imwrite(snap, draw(roi, [t], fps))
            ev["snapshot"] = snap
            events.write(json.dumps(ev) + "\n")
            events.flush()
            print(f"[{ev['time']}] {t['group'].upper()}: {t['name']} {t['conf']:.2f} (item {t['id']})", flush=True)
            if a.beep and t["group"] == "alarm" and os.name == "nt":
                import winsound
                winsound.Beep(1500, 200)

        vis = draw(roi, confirmed, fps)
        if a.save:
            if writer is None:
                out_fps = src_fps if live else src_fps / a.every
                writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"), out_fps, vis.shape[1::-1])
            writer.write(vis)
        if a.show:
            cv2.imshow("x-ray hazard", vis)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break

    if reader:
        reader.ok = False
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print(f"processed {n_proc} frames in {time.time() - t0:.0f}s, ~{fps:.1f} processed fps, "
          f"{trk.next_id - 1} item tracks, events in {a.log}/events.jsonl")


if __name__ == "__main__":
    main()
