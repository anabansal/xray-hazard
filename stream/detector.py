"""ONNX YOLO detector for X-ray frames, CPU only (onnxruntime + OpenCV, no torch).

Scanner screens are wide strips (the belt scrolls sideways), but the model was trained on single
bags at 640x640. Squashing a 2:1 strip into 640 would halve every object, so wide frames are cut into
overlapping square tiles the height of the frame, and the tile results are merged.
"""
import ast
import os

import cv2
import numpy as np

# v3 names (gun ... hammer) and the older v2 names (firearm, tool_weapon, ...) both map to a group.
# Power banks are a check item for the v2 model and a safe item for v3.
ALARM = {"gun", "firearm", "ammunition", "knife", "flammable"}
INSPECT = {"scissors", "pliers", "wrench", "hammer", "tool_weapon"}


_V2 = {"model": False}  # set when a v2 model is loaded


def group_of(name):
    if name == "powerbank" and _V2["model"]:
        return "inspect"
    return "alarm" if name in ALARM else "inspect" if name in INSPECT else "safe"


class Detector:
    def __init__(self, path, threads=None, size=640):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads or max(1, (os.cpu_count() or 4) - 2)
        self.sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        names = self.sess.get_modelmeta().custom_metadata_map.get("names")
        self.names = [v for _, v in sorted(ast.literal_eval(names).items())]
        _V2["model"] = "tool_weapon" in self.names
        self.size = size

    def _run(self, img, conf):
        """One square-ish image -> [(name, conf, [x1, y1, x2, y2] in img pixels)]."""
        h, w = img.shape[:2]
        size = self.size
        s = min(size / h, size / w)
        nw, nh = round(w * s), round(h * s)
        canvas = np.full((size, size, 3), 114, np.uint8)
        px, py = (size - nw) // 2, (size - nh) // 2
        canvas[py:py + nh, px:px + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        x = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        out = self.sess.run(None, {self.inp: np.ascontiguousarray(x)})[0][0].T
        cls, sc = out[:, 4:].argmax(1), out[:, 4:].max(1)
        keep = sc >= conf
        out, cls, sc = out[keep], cls[keep], sc[keep]
        res = []
        for b, c, p in zip(out, cls, sc):
            cx, cy, bw, bh = b[:4]
            res.append((self.names[int(c)], float(p),
                        [(cx - bw / 2 - px) / s, (cy - bh / 2 - py) / s, (cx + bw / 2 - px) / s, (cy + bh / 2 - py) / s]))
        return res

    def __call__(self, frame, conf=0.25, nms_iou=0.5):
        h, w = frame.shape[:2]
        if w <= 1.3 * h:
            tiles = [0]
            side = w
        else:
            side = h
            step = side // 2  # 50% overlap: any item narrower than half a tile is whole in some tile
            tiles = list(range(0, w - side, step)) + [w - side]
        dets = []
        m = 4  # px
        for x0 in tiles:
            for name, p, b in self._run(frame[:, x0:x0 + side], conf):
                # an item cut by an inner tile edge is seen whole by the neighbouring tile: skip the cut copy
                cut_left = x0 > 0 and b[0] < m
                cut_right = x0 + side < w and b[2] > side - m
                if (cut_left or cut_right) and (b[2] - b[0]) < side / 2:
                    continue
                dets.append((name, p, [b[0] + x0, b[1], b[2] + x0, b[3]]))
        # merge overlapping tile results per class
        out = []
        for name in {d[0] for d in dets}:
            ds = [d for d in dets if d[0] == name]
            boxes = [[d[2][0], d[2][1], d[2][2] - d[2][0], d[2][3] - d[2][1]] for d in ds]
            for i in np.array(cv2.dnn.NMSBoxes(boxes, [d[1] for d in ds], conf, nms_iou)).reshape(-1):
                n, p, b = ds[i]
                out.append((n, p, [max(0, b[0]), max(0, b[1]), min(w, b[2]), min(h, b[3])]))
        return _one_label_per_object(out), len(tiles)


RANK = {"alarm": 0, "inspect": 1, "safe": 2}


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def _one_label_per_object(dets, iou_same=0.6):
    """Two classes on the same object (e.g. 'gun' and 'wrench'): keep the more serious group, then the higher score."""
    keep = []
    for d in sorted(dets, key=lambda d: (RANK[group_of(d[0])], -d[1])):
        if all(_iou(d[2], k[2]) < iou_same for k in keep):
            keep.append(d)
    return keep
