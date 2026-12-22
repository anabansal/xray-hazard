# X-ray Hazard Detection

A prototype AI layer for X-ray baggage scanners, aimed first at railways and metros, where most scanners have no automatic threat detection. A small box reads the scanner's monitor feed and marks threats on the moving belt image as they pass. The model is a YOLO11s detector fine-tuned on four public X-ray datasets. It raises an **ALARM** for weapons, a **CHECK** for tools, and recognises common safe items so they don't set it off.

## Demo film

[![Watch the SENTINEL AI demo film](docs/media/sentinel_ai_film.jpg)](docs/media/sentinel_ai_film.mp4)

*Click to watch (55 s, with sound). SENTINEL AI is the product concept built on this prototype. Every box, score and alert is recorded v3 output on the simulated belt below; bottle_can boxes are hidden because the model draws many false ones on dense bags. The opening station scene is 3D, and the operator dashboard is a concept, not part of this repo. [Credits](docs/media/sentinel_ai_film_credits.md).*

## Scanner demo

![Scanner demo: v3 on a simulated belt](docs/media/scanner_demo_v3.gif)

*v3 on a simulated scanner screen. The bags are held-out PIDray and HiXray test bags the model never trained on, scrolling at belt speed. Full video: [docs/media/scanner_demo_v3.mp4](docs/media/scanner_demo_v3.mp4).*

On that belt, v3 raised 7 alerts for the 7 threats (2 guns, 2 knives, ammunition and 2 pairs of scissors), with no duplicates. It raised 0 alarms on the 5 bags holding only phones, laptops and power banks. The demo runs on a laptop CPU at about 2.5 processed frames per second.

**How the model works, the loss function, what is fixed vs. tuned, and the fine-tuning options: [docs/model-and-training.md](docs/model-and-training.md)**

## Classes (v3)

| Group | Classes | Operator sees |
|---|---|---|
| ALARM | gun, ammunition, knife | red box and red status bar |
| CHECK | scissors, pliers, wrench, hammer | orange box |
| SAFE | powerbank, phone, laptop_tablet, umbrella, bottle_can | thin green box, no alert |

Anything else in a bag (keys, zips, trolley rods, cables, batons, lighters, handcuffs) is background. The safe classes are things that are common in luggage and look like threats on X-ray. An umbrella can look like a barrel or blade, a steel flask like a pipe, a phone like an ammunition box. Labelling them gives the model a confident "this is an umbrella" answer, so it doesn't force them into a threat class.

## Results (v3)

Each test set is held out from training. Scores count only the classes that dataset actually labels (see "Label gaps" below).

| Test set (scanner) | Bags | mAP50 | mAP50-95 |
|---|---|---|---|
| PIDray | 4,768 | **0.981** | 0.870 |
| HiXray | 3,000 | 0.887 | 0.569 |
| LDXray | 3,171 | 0.850 | 0.529 |
| CLCXray | 956 | 0.876 | 0.741 |

| Class | mAP50 | Measured on |
|---|---|---|
| gun | 0.994 | PIDray |
| ammunition | 0.966 | PIDray |
| knife | 0.958 / 0.869 | PIDray / CLCXray |
| scissors | 0.979 / 0.842 | PIDray / CLCXray |
| pliers | 0.997 | PIDray |
| wrench | 0.995 | PIDray |
| hammer | 0.989 | PIDray |
| powerbank | 0.97 / 0.96 / 0.96 | PIDray / HiXray / LDXray |
| phone | 0.97 / 0.95 | HiXray / LDXray |
| laptop_tablet | 0.97 / 0.97 | HiXray / LDXray |
| umbrella | 0.79 | LDXray |
| bottle_can | 0.92 / 0.65 / 0.59 | CLCXray / HiXray / LDXray |

On 2,000 ordinary HiXray and LDXray bags (no threats), v3 raised **no ALARM or CHECK at confidence 0.5**.

Example predictions on held-out bags:

![v3 on PIDray test bags](docs/images/v3_test_pid_pred.jpg)
*PIDray: guns, knives, ammunition and the four tool classes, each named separately.*

![v3 on LDXray test bags](docs/images/v3_test_ld_pred.jpg)
*LDXray (a scanner added in v3): phones, laptops, power banks and liquids in airport trays.*

![v3 on CLCXray test bags](docs/images/v3_test_clc_pred.jpg)
*CLCXray (added in v3): knives, scissors and many kinds of bottles and cans.*

![v3 training curves](docs/images/v3_training.png)

## What v3 was trained on

38,652 bags from four scanners, starting from v2's weights.

| Dataset | Bags | What it adds |
|---|---|---|
| PIDray | 18,000 | All seven threat classes. Sampled with per-class quotas, so each has about 2,400–3,200 boxes |
| HiXray | 6,000 | Phones, laptops, power banks and liquids in real airport bags (almost no threats) |
| LDXray | 7,000 | Umbrellas, phones, laptops, power banks and liquids (view A of its dual-view scans) |
| CLCXray | 7,652 | Knives, daggers, blades, scissors, bottles, cans and flasks |

Validation used 1,600 bags (400 per dataset). Every test set above is separate from both.

### Problems with mixing datasets, and how v3 handles them

**1. Different names for the same thing.** Each dataset's own class list is mapped by meaning through one table (`CLASS_TABLE` in `jobs/train/prepare_v3.py`). For example, "Bullet" becomes ammunition, "Charger_With_Cell" and "Portable_Charger_1" become powerbank, "Vacuum Cup" becomes bottle_can, and "Dagger" and "Blade" become knife. A name that isn't in the table stops the build, so nothing is dropped silently.

**2. Label gaps.** A class can be labelled in one dataset and present but unlabelled in another. PIDray bags contain unlabelled phones, for example. Training on those would teach "this phone is background", which fights with HiXray teaching "this is a phone". Pseudo-labelling with the previous model wasn't worth it: v1 found only 26 threat-like objects in 15,000 HiXray bags. Instead:

- Every dataset and class pair is marked **labelled**, **absent** or **unknown** (`KNOWN` in `prepare_v3.py`).
- For unknown pairs, the classification loss **ignores that class on unlabelled parts of the image only**. Labelled objects stay fully supervised, so "this labelled umbrella is not a knife" is still learned.
- HiXray's real airport bags are marked **absent** for threats, so they still teach "ordinary bags don't alarm".
- Mosaic augmentation stitches bags from the **same dataset**, so each mosaic keeps that dataset's trusted negatives.
- About 36% of class-loss terms ended up ignored.

**3. Scoring.** A correct detection of an unlabelled object counts as a false positive in a standard test. So each test set is scored only on the classes it labels.

### Augmentation

Shape matters more than colour, and the input comes from a screen capture:
- 20% greyscale, 25% JPEG compression (quality 40–90), light blur and CLAHE
- small hue and saturation shifts, brightness shifts
- flips, ±10° rotation, scale and translation
- mosaic, switched off for the last 5 epochs

### Training run

- YOLO11s at 640 px, batch 32, cosine learning-rate schedule, on one Modal A10G (about 205 images/s, 3.1 min per epoch).
- The run was planned for 29 epochs and stopped at epoch 26. The best checkpoint (epoch 24) is the released model.
- Total cost was about $3, including the downloads and the dataset build.

## Scanner stream pipeline

`stream/run_stream.py` turns the detector into a live scanner add-on.

- **Input:** a capture card on the scanner monitor's HDMI/VGA output, an RTSP stream, or a video file.
- **ROI:** crops the monitor to the X-ray image area.
- **Tiling:** wide belt strips are cut into overlapping square tiles the height of the frame, so items aren't squashed. Boxes cut by a tile edge are dropped, because the neighbouring tile sees the item whole.
- **Belt tracking:** the horizontal belt movement is measured between frames (phase correlation). Tracks are shifted with it, so each item raises **one** event, confirmed in 2 frames.
- **One label per object:** if an ALARM class and a lower class land on the same object, only the ALARM is kept.
- **Output:** a status bar showing ALARM / CHECK / CLEAR, an optional beep, and `events.jsonl` with a snapshot of each event.

```bash
# live: capture card at index 0, image area at x=0,y=60,w=1280,h=640
python stream/run_stream.py --source 0 --roi 0,60,1280,640 --show --beep

# recorded video (the demo above)
python stream/belt_sim.py --list <bags.json> --out belt.mp4        # build a simulated scanner screen
python stream/run_stream.py --source belt.mp4 --roi 0,40,1280,640 --save belt_annotated.mp4
```

It needs only `onnxruntime`, `opencv-python` and `numpy`, with no PyTorch. Download the model from the [v3 release](https://github.com/anabansal/xray-hazard/releases/tag/v3) and put it at `modal-out-v3/hazard_v3.onnx` (the default path).

## Earlier versions

**v2** (PIDray 20k + HiXray 15k, 9 classes with one merged "tool_weapon" class, 50 epochs, about $4). PIDray test mAP50 0.969; held-out HiXray 0.773. It added phones, laptops and liquids as safe classes after v1 kept calling edge-on phones power banks.

![v1 false alarm: phone flagged as power bank](docs/images/v1_false_alarm_phone.jpg)

**v1** (PIDray only, 6 classes, 75 epochs on an L4). PIDray test mAP50 0.966.

## Caveats

- PIDray's Kaggle copy uses a random 80/10/10 split, not the official hidden test split, so its scores are optimistic.
- The demo video uses scanners the model trained on. Accuracy on a different scanner brand has to be checked on that scanner before deployment, using a few hundred labelled scans from it.
- No flammables, explosives, gas cylinders or fireworks yet (no suitable public data).
- bottle_can and umbrella are the weakest classes.

## Layout

```
jobs/train/prepare_v3.py     v3 dataset builder: class-name table, label-gap table, per-class quotas, masked loss
modal_v3.py                  Modal jobs for v3: fetch datasets, build (CPU), smoke test (CPU), train + evaluate (A10G)
stream/                      scanner add-on: detector.py (tiled ONNX), run_stream.py (tracking, alerts), belt_sim.py
jobs/train/prepare_v2.py     v2 builder (PIDray + HiXray, pseudo-labels from v1)
jobs/train/prepare.py, train.py, modal_train.py   v1/v2 training
jobs/realworld/              local CPU evaluations (HiXray audit, colour-dependence test)
vol_fetch.py                 fast parallel download from the Modal volume
modal-out*/                  metrics and training logs per version (weights not in git)
docs/                        model and training guide, images, demo video
```

## Running training

```bash
pip install modal && modal setup
modal secret create kaggle KAGGLE_API_TOKEN="<your kaggle token>"
modal run modal_v3.py::fetch            # LDXray, CLCXray onto the volume (PIDray, HiXray: modal_train.py)
modal run modal_v3.py::build            # CPU: map classes, sample, resize to 640, write one tar
modal run modal_v3.py::smoke            # CPU: a few batches to check the loss mask and augmentation
modal run --detach modal_v3.py::train   # A10G: train, test per dataset, export ONNX
```

## Data and licences

- **Datasets:** PIDray, HiXray, LDXray and CLCXray (Kaggle mirrors). Most are academic or non-commercial; LDXray's mirror is Apache-2.0.
- **Not in this repo:** the datasets. The trained v3 model is attached to the v3 release.
- **Before making this repo public:** the example images, demo video and GIF in `docs/` are made from these datasets, so check their licences.
- **Ultralytics YOLO is AGPL-3.0.** A commercial product needs an Ultralytics licence, or a switch to an Apache-licensed detector such as RF-DETR or YOLOX.
