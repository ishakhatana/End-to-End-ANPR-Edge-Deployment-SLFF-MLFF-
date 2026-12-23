# Task 2 - Model Selection, Training & Edge Optimisation (NVIDIA Orin NX 16 GB)

> **How to read this.** Section 0 gives the whole answer on one page.
> Sections 1-4 explain *why* each model was chosen, starting from the
> Task 1 data. Sections 5-6 show *how* each model was trained and what the
> results mean, including what did not work. Section 7 is the edge
> deployment plan. Every number links back to a file in this repository.

## 0. The answer on one page

**The problem in one sentence.** Read Indian plates, 1-line and 2-line, on
vehicles that fill only a small part of a 1080p gantry frame, for many
cameras on one Orin NX.

**The pipeline.** Three small models in a cascade:

```
1080p frame --> [Vehicle detector]  --> full-resolution vehicle crop --> [Plate detector] --> plate crop --> [Fold-CTC OCR] --> grammar repair --> plate text
                YOLO11n @ 640 px          (+ one whole-frame pass)        YOLO11n @ 512 px                    0.9 M params, reads 1- and 2-line
```

The whole-frame plate pass was added after the Task 3 evaluation showed
that, on near-field (SLFF) images, plates were lost whenever the vehicle
detector missed their vehicle (Task 3, section 3.2).

| Stage | Model | Why this one, in one line | Result on held-out data | Status |
|---|---|---|---|---|
| Vehicle detection | YOLO11n, 8 Indian classes | smallest modern detector; the frame is only used to *find* vehicles, so 640 px is enough | mAP50 **0.495** (car 0.84, 2W 0.79, truck 0.36) | **not converged** - CPU budget ran out; needs a GPU run |
| Plate detection | YOLO11n, 1 class, on vehicle crops | runs on the crop at native resolution, where a 12 px plate becomes ~33 px | own val mAP50 **0.978**; unseen highway video **63%** recall (v1: 31%) | converged; v2 is the default |
| Plate reading | **Fold-CTC** (our design) | one model reads both layouts; conv-only, so it fits the Orin's DLA and INT8 | on hand-labelled plate crops: **71.5%** exact plates, **5.9%** character error; 1-line 72.5% / 2-line 68.3%. Full pipeline: 69.0% (Task 3) | converged |

**Three decisions carry the design:**

1. **Cascade instead of one big detector** - the only option that keeps
   MLFF plates big enough to detect (section 2).
2. **One OCR for both layouts, with no layout router** - Task 1 showed box
   shape cannot tell 1-line from 2-line plates; Fold-CTC reads a stacked
   plate top line first, without being told it is stacked (section 4).
3. **Everything conv-only and small** - the OCR can run on the DLA, the
   detectors in INT8 on the GPU. The estimate is 5-7 ms of GPU per frame,
   roughly 5-8 cameras at 25 fps per Orin NX (section 7.2).

**What is not done, stated up front:** all training ran on a 2-core CPU, so
each model is trained on a scoped subset; the vehicle detector is still
improving; Orin latency figures are estimates from published benchmarks,
not measurements on a device; tracking and multi-frame voting are designed
but not implemented.

---

## 1. From the data to requirements

Every design choice traces back to a Task 1 finding:

| Task 1 finding | What it forces |
|---|---|
| In MLFF views a car plate is ~**12 px** tall at 1080p (Finding 3) | No stage may downscale the region that contains the plate -> **cascade** (section 2) |
| Box shape tells 1-line from 2-line plates only on clean frontal photos (15 of 46 right elsewhere, Finding 1) | **One OCR for both layouts**, no router (section 4) |
| Label noise is look-alike characters: 0/O, 8/B, D/0 (Finding 2) | OCR output goes through **Indian grammar repair**; metrics reported raw and repaired |
| Night is a different domain; heavy vehicles are rare (Findings 5, 6) | Blur/photometric augmentation; results sliced by day/night and class |
| A median of 10 vehicles per CCTV frame | Per-vehicle and per-plate work must be tiny and **batchable** |
| Several cameras per Orin NX | Small detectors, INT8-friendly layers, hardware video decode |
| The plate detector misses plates on unseen highway video (Finding 9) | More, MLFF-like plate data; train on crops cut the way deployment cuts them (section 6.2) |

## 2. Decision 1 - a cascade, not one big detector

The deciding fact is pixels. A median car in a UVH-26 1080p frame is about
167x132 px, and its plate is about **12 px** tall (Task 1, Finding 3).

| Option | What happens to that 12 px plate | Verdict |
|---|---|---|
| A. One detector for vehicles + plates on the whole frame at 640 px | 1920 -> 640 is a 3x downscale: the plate becomes **~4 px**, below what any detector can find (YOLO's finest grid cell is 8 px) | rejected |
| A'. Same at 1280 px | plate ~8 px - still at the limit - and ~4x the compute of 640 px on *every* frame | rejected |
| B. Plate detector only, on the whole frame | same resolution problem; also loses the vehicle class (toll category) and the plate-to-vehicle link (needed to catch plate-less or "ghost" vehicles) | rejected |
| **C. Cascade: find vehicles at 640 px, cut each vehicle from the original frame, find the plate on the crop** | the crop (~180 px) is resized to 512 px, so the plate becomes **~33 px**: a comfortable object for a detector | **selected** |
| D. One end-to-end network (detector + reading head) | needs vehicle + plate + text labels in the same gantry frames; no open dataset has them | future work |

The cascade costs three engines instead of one, but the plate stage only
runs on vehicles in the trigger zone, and with tracking only a few times per
vehicle (section 7.2). Resizing a crop up does not add detail; it gives the
plate enough grid cells in the detector. The detail itself comes from cutting
the crop out of the **full-resolution** frame, which is why the cascade never
reads plates from the 640 px image.

Implementation: [`anpr/models/pipeline.py`](../anpr/models/pipeline.py).

## 3. Decision 2 - YOLO11n for both detectors

| Candidate | Why not / why |
|---|---|
| YOLOv8n | close second; YOLO11n has similar latency with slightly better accuracy at the same size |
| YOLOv8s / YOLO11s | ~3x the compute of the "n" model; the vehicle detector runs on every frame of every camera, so this multiplies directly into fewer cameras per Orin |
| RT-DETR-R18 | strong and Apache-2.0, but transformer attention is heavier and less INT8-friendly on Orin; kept as the licence-safe swap (below) |
| **YOLO11n** | 2.6 M parameters, 6.6 GFLOPs at 640 px; anchor-free; exports cleanly to ONNX/TensorRT; same model for both detectors means one toolchain |

**Evidence for the edge budget.** Ultralytics' own TensorRT benchmarks on
Orin NX put YOLOv8s at 640 px at 7.9 ms (FP16) / 5.5 ms (INT8). YOLO11n
has about a third of the FLOPs, so the vehicle stage costs a few ms per
frame (section 7.2).

**Licence note.** Ultralytics is AGPL-3.0: fine for this assignment, not
for a closed toll product. The pipeline code does not depend on YOLO; a
product would swap in an Apache-2.0 detector such as RT-DETR-R18.

## 4. Decision 3 - the OCR: Fold-CTC

### 4.1 The problem the OCR has to solve

Standard plate readers squeeze the image to **one row** of features and read
it left to right. That works for single-line plates but not for stacked
ones: in one row, the top and bottom lines sit on top of each other. The
usual fix is to detect the layout, cut a 2-line plate into its two lines,
and glue them side by side. Task 1 showed the layout cannot be detected
reliably from the box, so that fix would fail exactly where it is needed.

| Recogniser | Two-line plates | Edge fit (TensorRT, DLA, INT8) | Verdict |
|---|---|---|---|
| LPRNet | not supported; needs a layout-driven split | very fast, conv-only | rejected |
| CRNN (CNN + BiLSTM + CTC) | collapses height to 1 row; same problem | the LSTM cannot run on the DLA and is harder to quantise | rejected |
| PARSeq / TrOCR (attention) | yes, natively | tens of millions of parameters, step-by-step decoding, fragile in INT8 | best accuracy; kept as the upgrade path |
| **Fold-CTC (ours)** | **yes, with one model** | conv + batch-norm + ReLU + pooling only: all DLA-eligible, fixed latency, clean INT8 | **selected** |

### 4.2 How Fold-CTC works

The idea is to keep **two rows** of features instead of one, then read the
top row and then the bottom row as one long sequence.

1. The plate crop is resized to **48x144** px.
2. A small CNN (the first layers of an ImageNet ResNet-18) turns it into a
   feature map, which is averaged down to exactly **2 rows x 36 columns**.
   The top row looks at the top half of the plate, the bottom row at the
   bottom half.
3. Two 1x3 convolutions (one dilated) give each column some context from its
   neighbours.
4. A 1x1 convolution predicts, at each of the 72 positions, one of the 36
   characters or "blank".
5. The 72 positions are read **top row first, then bottom row**, and decoded
   with CTC (Connectionist Temporal Classification): repeated characters
   collapse and blanks drop out.

A 2-line plate therefore comes out as line 1 followed by line 2, which is
exactly how the label is written. For a 1-line plate the model learns to
put all characters on one row and blanks on the other. Nobody tells it the
layout; it learns this from the CTC loss alone. The figure below shows
what the trained model actually outputs:

![Fold-CTC emissions on a real two-line and single-line plate](assets/task2/fold_ctc_explained.png)

*Top: a two-line plate. "TG07" is emitted on the top row and "X7052" on the
bottom row. Bottom: a single-line plate. All characters come out on one row
(here the bottom one) and the other row is blank. Grey cells are blanks.
Rendered from the trained model by `scripts/make_task2_figures.py`.*

### 4.3 Why these numbers

| Choice | Reason |
|---|---|
| 48x144 input | 3:1 matches a plate; a 2-line plate gets ~20 px per line, enough for the stroke detail; the cost is only 0.41 GFLOPs |
| 36 steps per row | CTC needs at least one step per character, plus a blank between two equal neighbours ("1515"). The longest Indian plate has 10 characters, so 21 steps on one row is the worst case; 36 leaves room for slanted and badly cropped plates |
| ResNet-18 stem, ImageNet weights | the first attempt (a plain CNN from random weights, real data only) got stuck for 20 epochs predicting the most common prefix ("MH0...") for every plate - a known CTC trap with small data. Pretrained low-level filters plus synthetic plates got it out by epoch 3 (section 6.1) |
| Horizontal stride 1 in the ResNet's 2nd block | keeps 36 columns, so narrow characters don't merge |
| Conv-only, no LSTM or attention | everything can run on the DLA; fixed latency; quantises cleanly |
| ImageNet normalisation inside the model | the deployed engine takes plain [0, 1] RGB; no preprocessing to get wrong on the device |

**Grammar repair** ([`anpr/data/plate_text.py`](../anpr/data/plate_text.py)).
If the read breaks the Indian plate format, look-alike characters are swapped
(0/O, 8/B, 1/I, 5/S, 2/Z, 6/G) at the positions where the format demands a
letter or a digit. The smallest fix that yields a valid plate wins; if none
does, the raw read is kept. The same logic flags noisy labels in Task 1.

## 5. How every model is trained

Everything is driven by YAML configs in [`configs/`](../configs) and
reproducible from a clean checkout with `bash scripts/train_all.sh`.

| Principle | How it is enforced | Why it matters |
|---|---|---|
| **No leakage between train and val** | every model uses the Task 1 split: grouped by video, near-duplicate image and plate number (`anpr.data.registry`) | Task 1 found that a naive split puts 20 duplicate pairs in val, which inflates every score |
| **Augmentation tied to findings** | `anpr.train.augment`: box jitter (detector boxes are not perfect), yaw/perspective (side lanes), down-and-up sampling to 10-24 px (MLFF resolution), motion blur, night photometrics | each transform simulates a condition the EDA measured, not generic "more data" |
| **Synthetic plates for the rare cases** | `anpr.train.synth`: grammar-valid plates, 50% two-line, every character equally likely (incl. rare Q/X/Z/V) | real data is 70% single-line and skewed to a few states |
| **Reproducible runs** | seeded Python/NumPy/Torch; each run saves `meta.json` (config, git commit, environment), per-epoch `metrics.csv`, `best.pt`/`last.pt`, curves | anyone can rerun and get the same split and comparable numbers |
| **Export is checked** | `anpr.models.export`: ONNX opset 17 with a numerical comparison to PyTorch before an export is accepted | the OCR ONNX matches PyTorch to 2e-5, with identical predicted characters |

**Compute scope.** All runs used a 2-core CPU with no GPU. Each model was
therefore trained to convergence on a well-defined subset, as the brief
allows. Each config states the CPU values and the one-line change for a
full GPU run.

**Metrics used below.** *Exact match*: the whole plate is right.
*CER*: character error rate (edits / reference length). *mAP50*: detection
average precision with a box counted as correct at 50% overlap.
*Recall*: share of labelled objects found.

## 6. Training results and what they mean

### 6.1 OCR - Fold-CTC

**Setup.** 1,849 real plate crops for training, 460 for validation (all
plate sources, grouped split). Phase 1 (14 epochs): real crops plus 5,000
new synthetic plates every epoch. Phase 2 (26 epochs): real only.
AdamW, one-cycle learning rate (peak 1e-3), batch 32, CTC loss. Best model
chosen on validation exact match. About 25 minutes on the CPU.

**Result (best epoch 37 of 40, 460 validation plates):**

| Metric | Raw model output | + grammar repair |
|---|---|---|
| Exact match | 71.3% | **71.5%** |
| Character error rate | 5.9% | 5.9% |
| Off by 1 / 2 / 3+ characters | 15.9% / 6.7% / 6.1% | 16.1% / 5.9% / 6.5% |
| Exact, single-line (356) / two-line (104) | | **72.5% / 68.3%** |
| Exact, trucks (Witvix) / web+video (Sai Sirisha) / DataCluster | | 75.0% / 70.3% / 66.7% (n=3) |
| Exact, day / night (Witvix) | | 80.0% / 68.0% |

![OCR training curves](assets/task2/ocr_curves.png)

**Reading the curve.**

* **The early plateau is solved.** Exact match is 0% at epochs 1-3, 51% at
  epoch 5 and 68% by epoch 14. Without the pretrained stem and synthetic
  plates, the same model stayed at the plateau for 20 epochs.
* **The step at epoch 15 is expected.** Training switches from
  synthetic+real to real only. Accuracy dips 2 points, then climbs past
  the phase-1 level within 5 epochs.
* **Converged, and not over-fitting.** Validation flattens after epoch 25.
  Training and validation loss are equal (0.26 vs 0.25), so the model is
  limited by data and capacity, not memorising. More real data is the lever,
  not more epochs.

**What the numbers mean.**

* **One model reads both layouts.** Two-line plates are only 4 points behind
  single-line, with no router and no splitting step. That is the main design
  goal of section 4, met.
* **Most errors are one character.** 16% of plates are off by exactly one
  character. Reading the same vehicle in several frames and voting
  (section 7) is designed to recover much of this.
* **Grammar repair adds little here (+0.2 pt).** Some *reference labels*
  contain the same 0/O and 8/B slips (Task 1), so the model learns them and
  repair cannot help. It matters more on clean labels; Task 3 (section 5)
  separates label errors from model errors.
* **11 validation labels break the Indian format** and score 0% by
  construction. On format-valid labels the exact match is 73%.

**What the errors look like.**

![OCR examples](assets/task2/ocr_examples.png)

The four error kinds in the bottom rows are typical:

* **A character dropped at the edge** ("RJ11GB160"): the last character is
  cut off by a tight crop. The detector's box margin matters.
* **Look-alikes on worn, blurred or stylised fonts**: G read as 6, V as W,
  D as T.
* **An occluding wire across the top line** of a two-line plate ("RJ"
  read as "T3").
* **A non-standard plate** ("TN 19 (TC) 91", a trade-certificate plate):
  the bracket is read as an extra "1". Grammar repair cannot fix it,
  because this plate type is outside the standard format.

#### Experiment: synthetic two-wheeler, auto and hand-painted plates - not adopted

Task 1 (section 8.1) found that two-wheeler plates are 1% of the real data
and auto plates are absent. The synthetic generator got three new styles,
drawn character by character (`anpr/train/synth.py`):

* **two-wheeler:** small, tightly stacked;
* **auto:** yellow commercial, bold, stacked;
* **painted:** letters painted on a coloured body, with no border and uneven
  size and spacing.

The retrain (`configs/ocr_fold_ctc_styles.yaml`) is identical except for the
synthetic mix: car 40%, two-wheeler 25%, auto 15%, painted 20%.

| Validation slice (460 plates) | Baseline | Styles | Paired test (plates right in only one model) |
|---|---|---|---|
| All | **71.5%** | 68.7% | baseline-only 35, styles-only 22, p = 0.11 |
| Single-line (356) | **72.5%** | 67.7% | 31 vs 14, **p = 0.016** |
| Two-line (104) | 68.3% | **72.1%** | 4 vs 8, p = 0.39 |
| Two-wheeler (6) | 1/6 | 2/6 | too few to test |

Tables: [`docs/assets/task2/ocr_eval`](assets/task2/ocr_eval) (`python -m anpr.eval.ocr_eval`).

**Verdict.** The new styles helped two-line plates a little but cost
single-line plates significantly. The cause: 60% of the synthetic budget
moved away from the car-style plates that make up most real traffic. The
two-wheeler gain is one plate out of six and proves nothing. Without real
two-wheeler plates with text, the styles cannot be shown to help where they
are meant to, so the baseline stays the default. The styles stay available
through `synthetic.style_p`.

### 6.2 Plate detector - YOLO11n, 1 class

**v1 setup.** 800 training / 300 validation images (stable subset of the
grouped split, all plate sources), 512 px, 15 epochs, COCO-pretrained,
AdamW with a cosine schedule, **no horizontal flip** (a mirrored plate is not
a plate). About 57 minutes on the CPU.

**v1 result: mAP50 0.986**, mAP50-95 0.771, precision 0.962, recall 0.929
(326 plates).

![plate detector v1 training](assets/task2/plate_results.svg)

*Reading the curve:* mAP50 rises from 0.78 to 0.93 by epoch 4 and holds at
0.96-0.99 over the last five epochs. The losses are still falling slowly, so
a full GPU run would mainly tighten the boxes (mAP50-95).

**Why there is a v2.** A score of 0.986 on validation data from the same
sources says little about a new camera. Task 1 (section 8.2) tested v1 on
two unseen public-domain (CC0) datasets: close-up photos and 1080p
multi-lane highway video. On close-ups it held up (0.910), but on the
highway, through the full cascade, it found only **31%** of the plates.

**v2 setup.** Fine-tuned from v1 for 8 epochs (learning rate 1e-3) on the
same 800 images, plus 500 close-ups and 212 highway vehicle crops from two
of the three videos. The third video is held out for testing. The highway
crops are **cut by our own vehicle detector with the cascade's 5% padding**,
so the detector trains on exactly what it will see in deployment
(`configs/plate_det_yolo11n_v2.yaml`). About 72 minutes on the CPU.

| mAP50 unless stated | v1 | v2 |
|---|---|---|
| Own validation set (300 images) | **0.986** | 0.978 (recall 0.929 -> 0.936) |
| Unseen close-ups (300) | 0.910 | **0.987** |
| Held-out highway video, vehicle crops (105) | 0.125 | **0.443** |
| Held-out highway video, full cascade: recall at 50% / 30% overlap | 0.31 / 0.70 | **0.63 / 0.82** |
| ... recall at 30% overlap for plates 16-24 / 24-40 / 40+ px tall | 4/12, 25/37, 30/35 | 7/12, 31/37, 31/35 |

Tables: [`docs/assets/task2/plate_eval`](assets/task2/plate_eval) (`python -m anpr.eval.plate_eval`).

![plate detector v2 training](assets/task2/plate_v2_results.svg)

**What it means.**

* **v2 roughly doubles highway recall** while the original validation score
  stays at 0.98. It is the default (`checkpoints/plate_yolo11n_512_v2_best.pt`).
* **Read the 30%-overlap row as the honest one.** The highway labels draw
  looser boxes than our sources. Part of v2's gain at 50% overlap is simply
  learning that box style. At 30% overlap, real misses fall from 30% to 18%.
* **Small plates are still the weak point** (7 of 12 found at 16-24 px),
  which is Task 1 Finding 3 again. The levers are a higher plate-detector
  input size and better camera optics, not more epochs.

### 6.3 Vehicle detector - YOLO11n, 8 classes

**Setup.** 600 training / 300 validation UVH-26 frames (official split,
10,722 boxes), 640 px, 10 epochs, COCO-pretrained, 14 UVH-26 classes mapped
to 8 toll classes. About 57 minutes on the CPU.

**Result: mAP50 0.495**, mAP50-95 0.365, precision 0.630, recall 0.477.

| Class | 2W | 3W | car | van/LCV | bus | truck | bicycle | other |
|---|---|---|---|---|---|---|---|---|
| AP50 | 0.79 | 0.78 | 0.84 | 0.44 | 0.46 | 0.36 | 0.29 | 0.00 |

![vehicle detector training](assets/task2/vehicle_results.svg)

**What it means.**

* **Not converged.** mAP50 was still rising (0.44 -> 0.50 over the last
  three epochs) when the CPU budget ended. The full UVH-26 training split is
  35x larger than the subset used. This is the model that most needs the
  GPU run.
* **The class pattern matches the data.** Common classes (two-wheeler,
  auto, car) already reach 0.78-0.84. The rare, toll-critical ones (truck
  0.36, bus 0.46, LCV 0.44) lag, exactly as the Task 1 class imbalance
  predicts. "Other" (18 boxes) cannot be learned. Next steps: class-balanced
  sampling, more truck and bus data, and treating "other" as an ignore region.
* **What matters most for tolling is finding the vehicle.** The plate stage
  needs a vehicle box to crop; the class only sets the toll category. On
  the highway test, the vehicle stage found the vehicle for **98.5%** of
  labelled plates, so it is already good enough to feed the cascade. Task 3
  measures how many plates are lost at the vehicle stage separately from the
  8-class mAP (its stage funnel).

### 6.4 Scorecard

| Model | Converged? | Main limit now | What a GPU run would change |
|---|---|---|---|
| OCR | yes | real data, especially two-wheeler and auto plates | little without more data; more real plates is the lever |
| Plate detector v2 | yes | small (<24 px) and distant plates | full data, larger input size; tighter boxes |
| Vehicle detector | **no** | training time; rare heavy classes | the biggest gain: full UVH-26, ~100 epochs, class-balanced sampling |

## 7. Edge deployment on NVIDIA Orin NX 16 GB

```mermaid
flowchart LR
  CAM[Camera H.265 1080p] --> DEC[NVDEC decode]
  DEC --> VD["Vehicle detector<br/>YOLO11n @640, INT8, GPU"]
  VD --> TRK[Tracker]
  TRK -->|vehicle in trigger zone,<br/>no confident read yet| CROP[Full-res vehicle crop]
  CROP --> PD["Plate detector<br/>YOLO11n @512, INT8, GPU"]
  DEC -->|whole-frame pass| PD
  PD --> OCR["Fold-CTC OCR 48x144<br/>FP16, DLA"]
  OCR --> PP["CTC decode -> grammar repair<br/>-> per-track vote"]
  PP --> OUT[Toll event: plate, class, confidence]
```

### 7.1 Platform facts that drive the design

| Resource (Orin NX 16 GB) | Value | Design consequence |
|---|---|---|
| AI compute | 100 TOPS (INT8, sparse) at 10-25 W; up to 157 TOPS in "Super" mode at up to 40 W | INT8 for the detectors is the main lever |
| GPU | 1024-core Ampere, 32 Tensor Cores | all three engines fit; batch plates and vehicles to keep the Tensor Cores busy |
| DLA | 2x NVDLA v2 | offload candidates must use DLA-supported layers (7.5) |
| Memory | 16 GB LPDDR5, 102.4 GB/s, **shared by CPU and GPU** | weights are tiny; bandwidth and frame buffers, not capacity, are the limit |
| Video decode (NVDEC) | ~18x 1080p30 H.265 (module datasheet) | hard ceiling on streams per box; always decode on NVDEC, never on the CPU |

### 7.2 Latency and throughput budget (estimate, to be confirmed with `trtexec`)

Measured here: parameters, FLOPs and ONNX-Runtime CPU latency (2-core x86,
useful only as *relative* cost). Orin figures are **estimates** scaled from
published Orin NX TensorRT benchmarks (YOLOv8s-640: 7.9 ms FP16, 5.5 ms
INT8; YOLO11n-640 FP16 ~4-5 ms), not measurements. Section 7.6 gives the
commands to measure them on a device.

| Model | Params | GFLOPs | ONNX-RT CPU (this workspace) | Orin NX FP16 (est.) | Orin NX INT8 (est.) |
|---|---|---|---|---|---|
| Vehicle YOLO11n @640 | 2.6 M | 6.6 | 60 ms | ~4-5 ms | ~3 ms (GPU) |
| Plate YOLO11n @512 (per vehicle crop) | 2.6 M | 4.2 | 51 ms | ~3 ms | ~2 ms (GPU) |
| Fold-CTC OCR @48x144 | 0.88 M | 0.41 | 3.0 ms (batch 1), 39 ms (batch 16) | < 1 ms (batch 16) | FP16 on DLA |

Per lane camera at 25 fps (40 ms per frame):

* vehicle detector on every frame: ~3 ms (INT8);
* plate detector only for vehicles in the trigger zone without a confident
  read yet. Tracking turns "every vehicle, every frame" into "each vehicle
  3-5 times": ~1-2 ms per frame on average;
* OCR: < 0.5 ms per frame on average (batched, 0.4 GFLOPs per plate);
* whole-frame plate pass (the pipeline default since the Task 3
  evaluation, where it recovered plates on vehicles the vehicle detector
  missed): ~2 ms per frame; it can be switched off per camera.

| Configuration | GPU time per frame (est.) | Cameras per Orin NX at 25 fps |
|---|---|---|
| vehicle crops only (MLFF, whole-frame pass off) | ~5 ms | **6-8** (12-16 at 12.5 fps) |
| vehicle crops + whole-frame pass (default) | ~7 ms | **~5** |

The binding limits are the GPU time of the vehicle stage and NVDEC
(~18 x 1080p30 streams) for decoding, not memory. The budget assumes a
tracker, so that each vehicle's plate is read 3-5 times rather than in every
frame; tracking is designed but not yet implemented (section 8).

### 7.3 Memory footprint

| Item | Size |
|---|---|
| YOLO11n engines (vehicle, plate), FP16 | ~6 MB of weights each, plus a few tens of MB of activations |
| OCR engine, FP16 | ~2 MB of weights |
| TensorRT / CUDA context | ~0.3-0.5 GB |
| Video buffers per 1080p stream (decode + batching) | ~50 MB |
| **16 streams in total** | **< 2-3 GB of the 16 GB** |

Capacity is not the constraint; shared-memory *bandwidth* is. That is why
plates are cropped from GPU video buffers (`nvvideoconvert` / VPI) instead
of copying full frames to the CPU.

### 7.4 Quantisation plan

| Model | Precision | Why |
|---|---|---|
| Vehicle detector | **INT8** (post-training, calibrated on ~500 frames covering day, night and all classes) | the largest per-frame cost; detection mAP is robust to INT8 (YOLOv8s on Orin NX: 7.9 -> 5.5 ms) |
| Plate detector | **INT8**; keep the detection head in FP16 if mAP drops > 1 pt | small objects are the most sensitive to quantisation |
| OCR | **FP16** first; INT8 only after quantisation-aware training | its cost is already negligible, and INT8 errors flip 0/O and 8/B - exactly the errors that cost tolls |

**Acceptance rule.** An INT8 engine ships only if mAP50 drops < 1 pt and
OCR exact match < 0.5 pt versus FP16 on the validation set, checked
separately for day/night and 1-line/2-line. Calibration data must include
night and two-line plates, otherwise the value ranges are fit to bright
single-line plates.

### 7.5 DLA offload

* The DLA supports convolution, pooling, batch-norm and ReLU/Sigmoid-style
  activations. YOLO's SiLU is a Sigmoid followed by an element-wise
  multiply, which DeepStream logs show as "unsupported on DLA" and sends back
  to the GPU, splitting the engine. **The detectors therefore stay on the
  GPU** (moving them would need a ReLU retrain).
* **The OCR was designed for the DLA.** It uses only convolution, batch-norm,
  ReLU and pooling - no SiLU, attention or RNN. With the final `log_softmax`
  dropped from the engine (it does not change the predicted character),
  the whole network is DLA-eligible. That moves the per-plate work off the
  GPU at no accuracy cost.
* Version caveat: Orin on JetPack 6.x uses TensorRT 10.x. NVIDIA lists 10.7
  as the last 10.x release with DLA support, so the DLA path pins the
  JetPack/TensorRT version.

### 7.6 How to measure on the device

```bash
python -m anpr.models.export --ocr checkpoints/ocr_fold_ctc_best.pt \
    --plate checkpoints/plate_yolo11n_512_v2_best.pt --plate-imgsz 512 \
    --vehicle checkpoints/vehicle_yolo11n_640_best.pt --vehicle-imgsz 640 --out exports
# on the Orin NX (sudo nvpmodel -m 0 && sudo jetson_clocks):
trtexec --onnx=exports/vehicle_yolo11n_640.onnx --fp16 --saveEngine=veh_fp16.engine
trtexec --onnx=exports/vehicle_yolo11n_640.onnx --int8 --fp16 --calib=veh.cache --saveEngine=veh_int8.engine
trtexec --onnx=exports/ocr_fold_ctc.onnx --fp16 --useDLACore=0 --allowGPUFallback \
    --shapes=input:16x3x48x144 --saveEngine=ocr_dla.engine
tegrastats --interval 500   # GPU/DLA/memory utilisation and power while the pipeline runs
```

Deployment graph (DeepStream): `nvurisrcbin` (NVDEC) -> `nvstreammux` ->
`nvinfer` (vehicle, primary) -> `nvtracker` -> `nvinfer` (plate, secondary on
vehicle objects, with a minimum-height gate) -> `nvinfer` (OCR, secondary on
plate objects, DLA) -> probe: CTC decode + grammar repair + per-track vote ->
message broker.

## 8. Limitations and next steps

| Limitation | Effect | Next step |
|---|---|---|
| CPU-only training on subsets | vehicle detector not converged; truck/bus weak | GPU run on the full UVH-26 split with class-balanced sampling |
| Orin numbers are estimates | throughput claim unverified | build the engines and run `trtexec` + `tegrastats` on a device (7.6) |
| No tracking or multi-frame voting yet | single-frame reads; 16% of plates off by one character | ByteTrack on vehicle boxes, majority vote per track |
| Two-wheeler and auto plates are ~1% of the OCR data | their accuracy is unknown (1 of 6 two-wheeler plates read exactly) | transcribe the two-wheeler close-ups already in the CC0 data |
| No open gantry data with plate text | end-to-end MLFF accuracy cannot be measured | Task 3 stress tests (blur, angle, occlusion); a small labelled gantry set |

## 9. Reproducing

With Docker, using the committed checkpoints:

```bash
docker compose run --rm evaluate     # evaluation of all three models + the full pipeline (Task 3)
docker compose run --rm infer        # run the pipeline on your own images in ./input
```

Retraining from scratch:

```bash
make setup-train
make data && make data-extras       # core sources + the two CC0 detector-only sources
bash scripts/train_all.sh           # OCR, plate detector, vehicle detector (CPU-scoped configs)
python -m anpr.train.train_detector --config configs/plate_det_yolo11n_v2.yaml
python -m anpr.eval.ocr_eval --checkpoint checkpoints/ocr_fold_ctc_best.pt --out reports/ocr_eval/baseline
python -m anpr.eval.plate_eval --checkpoint v1=checkpoints/plate_yolo11n_512_best.pt \
    --checkpoint v2=checkpoints/plate_yolo11n_512_v2_best.pt --out reports/plate_eval
python scripts/make_task2_figures.py   # the Fold-CTC and OCR example figures
```

Code map: models in [`anpr/models/`](../anpr/models) (`ocr.py`, `pipeline.py`,
`export.py`), training in [`anpr/train/`](../anpr/train), evaluation in
[`anpr/eval/`](../anpr/eval), configs in [`configs/`](../configs).
