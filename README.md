# X-ray Hazard Detection

A prototype AI layer for X-ray baggage scanners, aimed first at railways and metros, where most scanners have no automatic threat detection. It's a YOLO11s detector fine-tuned on public X-ray datasets. It flags threats (alarm), items that need a second look (inspect), and recognises common safe items so they don't raise false alarms.

![v2 detections on held-out HiXray bags](docs/images/test_hix_val_batch0_pred.jpg)
*v2 on HiXray test bags it never trained on: phones, laptops, power banks and liquids found in cluttered trays.*

**How the model works, the loss function, what is fixed vs. tuned, and the fine-tuning options we chose between: [docs/model-and-training.md](docs/model-and-training.md)**

## Classes (v2)

| Group | Classes |
|---|---|
| Alarm | firearm, ammunition, knife, flammable |
| Inspect | tool_weapon, powerbank |
| Safe | phone, laptop_tablet, liquid_cosmetic |

Safe classes are there to give the model a "this is a phone" answer, so a phone isn't forced into a hazard class.

## Results

### v2 (PIDray 20k + HiXray 15k, starting from v1, 50 epochs on one A10G, ~2.5 h, ~$4)

| Test set | mAP50 | mAP50-95 |
|---|---|---|
| PIDray test (4,768 images) | 0.969 | 0.849 |
| HiXray held-out (8,069 images) | 0.773 | 0.444 |

| Class | PIDray test | HiXray held-out |
|---|---|---|
| firearm | 0.990 | (not labelled) |
| ammunition | 0.968 | (not labelled) |
| knife | 0.965 | (not labelled) |
| tool_weapon | 0.986 | (not labelled) |
| powerbank | 0.975 | 0.957 |
| flammable | 0.929 | 0.234 (plastic lighters only) |
| phone | – | 0.975 |
| laptop_tablet | – | 0.971 |
| liquid_cosmetic | – | 0.726 |

Training curves: losses fall steadily, and validation mAP rises then flattens around epoch 40. The step at epoch 43 is where mosaic augmentation switches off.

![v2 training curves](docs/images/v2_results.png)

Confusion matrix on held-out HiXray. Columns are the true class. Phones, laptops and power banks are 98–99% correct. The weak spot is plastic lighters: only 56% are found and 39% are missed. The rightmost column shows what the model predicts on empty background. Most of those false detections are "flammable" (38%) or "liquid_cosmetic" (31%).

![HiXray confusion matrix](docs/images/test_hix_confusion_matrix_normalized.png)

### v1 (PIDray only, 6 classes, 75 epochs on an L4)

PIDray test mAP50: 0.966.

![v1 predictions on PIDray test bags](docs/images/v1_test_pred.jpg)

**Cross-scanner check on HiXray** (never seen in training, confidence 0.5, run locally on CPU):
- 75% of power banks detected
- 81% of bags containing a hazard raised an alarm
- 5.3% false alarms on bags holding only legal items

Most v1 false alarms were phones seen edge-on and called power banks. Green is the ground truth; yellow is the wrong prediction. This is why v2 learned "phone" as a class.

![v1 false alarm: phone flagged as power bank](docs/images/v1_false_alarm_phone.jpg)

### Training data (v2)

| Class | Train boxes |
|---|---|
| phone | 17,903 |
| powerbank | 8,642 |
| flammable | 8,630 |
| tool_weapon | 5,995 |
| laptop_tablet | 5,001 |
| knife | 4,492 |
| liquid_cosmetic | 4,314 |
| firearm | 3,034 |
| ammunition | 2,353 |

![label distribution](docs/images/v2_labels.jpg)

### Caveats

- PIDray uses a random 80/10/10 split, not the official hidden test split, so its scores are optimistic.
- HiXray is no longer an unseen scanner for v2. A truly unseen scanner (LDXray, EDS) is still to be tested.
- Plastic lighters are weak.
- No explosives, gas cylinder or fireworks data yet.

## Layout

```
jobs/train/prepare.py        v1 dataset builder (PIDray -> 6 classes)
jobs/train/prepare_v2.py     v2 builder: PIDray + HiXray -> 9 classes, pseudo-labels HiXray hazards with v1
jobs/train/train.py          YOLO11s training with X-ray-safe augmentation (no hue/saturation shifts)
modal_train.py               Modal GPU jobs: download, build_v2, train_v2 (+ GPU/CPU/RAM logger)
modal_bench.py               GPU-size benchmark (cost vs throughput)
jobs/realworld/eval_hixray_v2.py  local ONNX evaluation on HiXray: strict + lenient scoring, false-alarm audit
results/, modal-out*/        metrics, training logs (CSV), utilisation logs
docs/                        model + training guide, images
```

## Running

```bash
pip install modal && modal setup
modal secret create kaggle KAGGLE_API_TOKEN="<your kaggle token>"
modal run modal_train.py::build_v2   # build the 9-class dataset on the volume
modal run modal_train.py::train_v2   # train on an A10G, writes metrics_v2.json + ONNX
python jobs/realworld/eval_hixray_v2.py   # CPU-only ONNX evaluation
```

Datasets: PIDray and HiXray (Kaggle YOLO mirrors). Both have academic/non-commercial licences. The full datasets and trained weights are not in this repo. The example images in `docs/images` come from them, so check the licences before making this repo public.

## Licence note

Ultralytics YOLO is AGPL-3.0. A commercial product would need an Ultralytics licence or a switch to an Apache-licensed detector such as RF-DETR or YOLOX.
