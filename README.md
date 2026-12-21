# X-ray Hazard Detection

A prototype AI layer for X-ray baggage scanners, aimed first at railways and metros, where most scanners have no automatic threat detection. It's a YOLO11s detector fine-tuned on public X-ray datasets. It flags threats (alarm), items that need a second look (inspect), and recognises common safe items so they don't raise false alarms.

## Classes (v2)

| Group | Classes |
|---|---|
| Alarm | firearm, ammunition, knife, flammable |
| Inspect | tool_weapon, powerbank |
| Safe | phone, laptop_tablet, liquid_cosmetic |

## Results

### v2 (PIDray 20k + HiXray 15k, initialised from v1, 50 epochs on one A10G, ~2.5 h)

| Test set | mAP50 | mAP50-95 |
|---|---|---|
| PIDray test (4,768 images) | 0.969 | 0.849 |
| HiXray held-out (8,069 images) | 0.773 | 0.444 |

Per-class mAP50:

- **PIDray:** firearm 0.990, tool 0.986, powerbank 0.975, ammunition 0.968, knife 0.965, flammable 0.929
- **HiXray:** phone 0.975, laptop 0.971, powerbank 0.957, liquid/cosmetic 0.726, plastic lighter 0.234

### v1 (PIDray only, 6 classes)

- **PIDray test:** mAP50 0.966.
- **Cross-scanner HiXray** (never seen in training, conf 0.5):
  - 75% of power banks detected
  - 81% of bags containing a hazard raised an alarm
  - 5.3% false alarms on bags holding only legal items, mostly edge-on phones mistaken for power banks

### Caveats

- PIDray uses a random 80/10/10 split, not the official hidden test split.
- HiXray is no longer an unseen scanner for v2.
- Plastic lighters are still weak.
- No explosives, gas cylinder or fireworks data yet.

## Layout

```
jobs/train/prepare.py        v1 dataset builder (PIDray -> 6 classes)
jobs/train/prepare_v2.py     v2 builder: PIDray + HiXray -> 9 classes, pseudo-labels HiXray hazards with v1
jobs/train/train.py          YOLO11s training with X-ray-safe augmentation (no hue/saturation shifts)
modal_train.py               Modal GPU jobs: download, build_v2, train_v2 (+ GPU/CPU/RAM logger)
modal_bench.py               GPU-size benchmark (cost vs throughput)
jobs/realworld/eval_hixray_v2.py  local ONNX evaluation on HiXray: strict + lenient scoring, false-alarm audit
results/, modal-out*/        metrics, training curves, utilisation logs
```

## Running

```bash
pip install modal && modal setup
modal secret create kaggle KAGGLE_API_TOKEN="<your kaggle token>"
modal run modal_train.py::build_v2   # build the 9-class dataset on the volume
modal run modal_train.py::train_v2   # train on an A10G, writes metrics_v2.json + ONNX
python jobs/realworld/eval_hixray_v2.py   # CPU-only ONNX evaluation
```

Datasets: PIDray and HiXray (Kaggle YOLO mirrors). Both have academic/non-commercial licences, so neither they nor weights trained on them are included here.

## Licence note

Ultralytics YOLO is AGPL-3.0. A commercial product would need an Ultralytics licence or a switch to an Apache-licensed detector such as RF-DETR or YOLOX.
