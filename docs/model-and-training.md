# How the model works and how we fine-tuned it

## 1. YOLO11s at a glance

| | |
|---|---|
| Family | Ultralytics YOLO11 (2024); one-stage, anchor-free object detector |
| Size we use | **s** (small). Sizes: n 2.6M, **s 9.4M**, m 20M, l 25M, x 57M parameters |
| Parameters | 9.43 M (181 layers; 100 after Conv+BatchNorm fusing for inference) |
| Compute | 21.5 GFLOPs per 640×640 image |
| Input | 640×640 RGB, letterboxed (resized with grey padding, value 114), pixels / 255 |
| Output | `(1, 4 + classes, 8400)`: 8,400 candidate boxes, each with x, y, w, h and one score per class; non-maximum suppression (NMS) keeps the best ones |
| Speed | Runs on a laptop CPU with ONNX Runtime (we evaluated 2,000 HiXray images that way); a few ms per image on a GPU. CPU latency not benchmarked yet |

### Architecture

```mermaid
flowchart LR
    I["Image 640x640x3"] --> S["Stem: 2 stride-2 convs<br/>320 -> 160"]
    subgraph B["Backbone: what is in the image"]
      S --> C1["C3k2 + stride-2 conv<br/>P3: 80x80, 256 ch"]
      C1 --> C2["C3k2 + stride-2 conv<br/>P4: 40x40, 256 ch"]
      C2 --> C3["C3k2 + stride-2 conv<br/>P5: 20x20, 512 ch"]
      C3 --> SP["SPPF<br/>multi-scale pooling"]
      SP --> PSA["C2PSA<br/>self-attention"]
    end
    subgraph N["Neck: PAN-FPN mixes scales"]
      PSA --> U1["upsample + concat P4 -> C3k2"]
      U1 --> U2["upsample + concat P3 -> C3k2"]
      U2 --> D1["downsample + concat -> C3k2"]
      D1 --> D2["downsample + concat -> C3k2"]
    end
    subgraph H["Detect head: anchor-free, decoupled"]
      U2 --> H3["P3 80x80: small objects<br/>(bullets, lighters)"]
      D1 --> H4["P4 40x40: medium<br/>(knives, phones)"]
      D2 --> H5["P5 20x20: large<br/>(guns, laptops)"]
    end
    H3 & H4 & H5 --> O["8,400 boxes x (4 + classes)<br/>-> NMS -> detections"]
```

**Backbone** (layers 0–10) turns pixels into features. It halves the resolution five times (640 → 20) while increasing channels.
- **Conv** = convolution + BatchNorm + SiLU activation.
- **C3k2** is YOLO11's main building block, a "cross-stage partial" block. It splits the channels, sends one half through small bottleneck blocks, then joins both halves again. You get a deep network for little compute.
- **SPPF** max-pools the same feature map three times and joins the results, so every location "sees" a wide area.
- **C2PSA** is new in YOLO11: a small self-attention block on the coarsest map. It lets distant parts of the bag inform each other. For example, the barrel and grip of a gun can be far apart.

**Neck** (layers 11–22) is a feature pyramid (FPN + PAN). It sends the deep, meaning-rich features back up to higher resolutions and the sharp, detailed features down. Each output scale then has both "what" and "where".

**Head** (layer 23) predicts at three scales: strides 8, 16 and 32, giving 80×80 + 40×40 + 20×20 = 8,400 grid points.
- **Anchor-free:** each point directly predicts the distance from itself to the box's left, top, right and bottom edges. No preset anchor box shapes are needed.
- **Decoupled:** separate branches predict the box and the class. YOLO11's class branch uses cheaper depthwise-separable convolutions.
- **DFL box encoding:** each edge distance is a probability spread over 16 bins rather than a single number. The final distance is the expected value. This copes better with blurry or overlapping edges, which are common in X-ray.

## 2. The loss function

The same loss is used in pre-training and fine-tuning. We did not change it.

```
total loss = 7.5 × box loss  +  0.5 × class loss  +  1.5 × DFL loss
```

| Part | What it measures | Formula |
|---|---|---|
| **Box loss** | How well the predicted box overlaps the true box | CIoU = 1 − IoU + centre-distance penalty + aspect-ratio penalty |
| **Class loss** | Whether the class scores are right | Binary cross-entropy per class. The target is the box's actual IoU with the ground truth (a "soft" label), so confidence comes to mean "how good is this box" |
| **DFL loss** | Whether the 16-bin edge distributions peak at the true edge | Distribution focal loss |

**Which predictions get trained against which object?** A *task-aligned assigner* decides. For every true object it scores each grid point inside the box by `class_score^0.5 × IoU^6` and picks the top 10. Those points learn to predict the object. All other points learn "background" (scores → 0).

These are the three curves `train/box_loss`, `train/cls_loss` and `train/dfl_loss` in the [training plot](images/v2_results.png). The sudden drop at epoch 43 is where mosaic augmentation switches off, so training images look like real, unaugmented ones.

## 3. What was fixed, what we kept as default, and what we decided

| | Item | Our setting |
|---|---|---|
| **Fixed by the model** (changing it means a different model) | Layers, channel widths, attention block, anchor-free head, DFL with 16 bins | YOLO11s as designed |
| | Loss formula and assigner | as above |
| | Output decoding and NMS | standard |
| **Changed automatically when fine-tuning** | Final class-score layers in the head | resized to our class count: COCO 80 → 6 (v1) → 9 (v2) |
| **Library defaults we kept** | Loss weights | box 7.5, cls 0.5, dfl 1.5 |
| | Optimizer | `auto`. Our runs had >10k steps, so it picked Ultralytics' SGD-based optimizer (MuSGD), lr 0.01, momentum 0.9, weight decay 0.0005 |
| | Warm-up | first 3 epochs, learning rate ramps up from low |
| | EMA, mixed precision | model weights averaged over steps (EMA); fp16 training (AMP) |
| | Image size | 640 |
| **Our decisions** | Starting weights | v1: COCO-pretrained. v2: v1's weights (already knows X-ray) |
| | Which layers train | **all** (full fine-tuning, no freezing) |
| | Classes | 6 → 9, merged from the datasets' own classes (e.g. PIDray's baton, pliers, hammer, scissors, wrench, sprayer → tool_weapon / flammable) |
| | Data mix | v1: PIDray, rare classes first. v2: 20k PIDray + 15k HiXray, shuffled together |
| | Pseudo-labels | v1 labelled guns, knives and ammo in HiXray images, where they were never annotated |
| | Augmentation | see section 5 |
| | Learning-rate schedule | cosine decay from 0.01 to 0.0001 |
| | Length | v1: 75 epochs / ~3.5 h. v2: 50 epochs / 2.5 h time budget, early stop after 15–20 epochs without improvement |
| | Batch, GPU, workers | 32 images, L4 (v1) / A10G (v2), 6–14 data workers |
| | Model size | s: best accuracy per cost for CPU deployment |

## 4. Ways to fine-tune a detector, and which we used

| Approach | How it works | When it fits | Used? |
|---|---|---|---|
| Train from scratch | Random weights | Huge dataset, very different domain | No. Needs far more data and GPU time |
| Frozen backbone ("linear probe") | Freeze layers 0–10 (`freeze=10`), train only neck and head | Target images look like the pre-training images; very little compute | No. X-ray looks nothing like COCO photos: colour means material, objects overlap and are transparent. The backbone's features need to change |
| Partial freeze / gradual unfreezing | Freeze early layers first, unfreeze later | Small datasets, to avoid overfitting | No. We have 35k+ images, enough to train everything |
| **Full fine-tuning** | All 9.4M weights train, starting from pre-trained ones | Different domain, decent data | **Yes (v1 and v2).** Pre-training still helps with edges, shapes and objectness. The model is small, so it costs only a few dollars |
| Parameter-efficient (LoRA, adapters) | Train small extra matrices, keep the rest frozen | Very large models (ViTs, DINO, SAM, VLMs) | No. YOLO11s is already small. LoRA only helps when full fine-tuning is too big |
| Sequential multi-dataset | Fine-tune on A, then on B | – | No. The model forgets A ("catastrophic forgetting") |
| **Joint multi-dataset** | Mix A and B in every batch | Several datasets, shared classes | **Yes (v2).** PIDray scores did not drop (0.966 → 0.969) |
| **Continue from a fine-tuned model** | Start v2 from v1 instead of COCO | Iterating on a model | **Yes (v2).** Faster convergence, already knows X-ray |
| **Pseudo-labelling / self-training** | A trained model labels un-annotated data | Datasets with missing labels | **Yes, lightly**: 26 boxes, confidence ≥ 0.6 |
| Knowledge distillation | A big "teacher" model trains a small "student" | Small fast model, accuracy of a big one | Not yet. A future option |
| Hyperparameter search (`model.tune`) | Many short runs to tune lr, loss weights and augmentation | Squeezing the last few % | Not yet. It costs 10–50× a single run |
| Domain adaptation | Style-transfer between scanners, scanner-specific fine-tuning | Deploying to a new scanner brand | Next step, once we have scans from the target railway scanner |

## 5. Augmentation for X-ray

![training batch with augmentation](images/v2_train_batch0.jpg)

| Setting | Value | Why |
|---|---|---|
| Hue / saturation shift | **0 (off)** | X-ray colour encodes material: orange = organic, green = mixed, blue = metal. Shifting hue would teach the model that a metal gun can be orange |
| Brightness | ±20% | Scanner gain and bag density vary |
| Flips | left-right **and** up-down | Bags lie on the belt in any orientation (up-down is off by default for photos) |
| Rotation | ±10° | Items are rarely axis-aligned |
| Scale / translate | ±50% / ±10% | Different bag sizes and positions |
| Mosaic | on, off for the last 8–10 epochs | Four images per sample, so many objects and contexts. Turned off at the end so the model also sees normal single bags |
| MixUp, random erasing | off | Blending two X-rays looks like real overlap but makes labels ambiguous. Erasing can delete a small threat yet keep its label |
