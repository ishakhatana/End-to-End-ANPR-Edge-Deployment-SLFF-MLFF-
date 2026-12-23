# ANPR for Indian Highway Tolling (SLFF & MLFF)

End-to-end **Automatic Number Plate Recognition** for Indian toll plazas:
**vehicle detection -> plate detection -> OCR for 1-line and 2-line plates**,
with a deployment plan for **NVIDIA Orin NX (16 GB)** in single-lane (SLFF)
and multi-lane free-flow (MLFF) tolling. Everything is built from public
data and runs with one Docker command.

> **Before you start.** I trained every model on a 2-core CPU (I had no GPU),
> so each one was trained on a defined subset, and the vehicle detector had
> not finished converging. The Orin NX latency figures are estimates from
> published benchmarks, not measurements on a device. I flag both points
> wherever they affect a number.

## Key results

On the **461 labelled validation plates** (441 images that no model saw in
training), running the full pipeline exactly as it would be deployed:

| Metric | Result |
|---|---|
| End-to-end exact match | **69.0%** (character error rate 7.7%; 15% of plates off by one character) |
| 2-line vs 1-line plates | **71.2% vs 68.3%** exact; no read ever swapped the two lines |
| Plate detection recall | **98.1%** |
| Billing precision | 73.8% of format-valid reads fully right; **88%** when only reads with OCR confidence >= 0.95 are billed (57% of plates), the rest go to manual review |
| MLFF limits | plates **>= 20 px** tall; exposure **<= 0.5 ms** at 100 km/h (stress tests) |
| Orin NX budget (estimate) | **5-7 ms GPU per frame**: about **5-8 cameras at 25 fps** per module |

![where plates are lost in the pipeline](docs/assets/task3/funnel.png)

## Evaluation criteria map

This table shows where I address each criterion of the three evaluation
pillars.

| Pillar (weight) | Criterion | Location |
|---|---|---|
| **1. Data analysis & problem framing (35%)** | depth of EDA | [Task 1](docs/task1_data_analysis.md): 9 findings, each with its evidence, an example image and the design consequence; full results in its section 5 |
| | 1-line vs 2-line plates | Task 1, Finding 1 and section 5.2: aspect-ratio calibration on labelled plates + a 96-plate manual audit ([`data_audits/`](data_audits)) |
| | anomaly / noise discovery | Task 1, sections 5.3-5.9: 13 anomaly rules with a reference image each; label noise and grammar repair; train/val leakage |
| | visualisation clarity | [`docs/assets/eda`](docs/assets/eda) (16 charts, per-finding examples) and the HTML dashboard `reports/eda/index.html` |
| | self-contained Docker | `docker compose run --rm eda` ([Dockerfile](docker/Dockerfile)); built and tested in CI |
| **2. Model architecture & edge readiness (35%)** | detection + OCR architecture | [Task 2](docs/task2_model_and_edge.md), sections 2-4: why a cascade, why YOLO11n, why Fold-CTC, each compared with alternatives |
| | NVIDIA Orin NX reasoning | Task 2, section 7: latency and camera budget, memory, INT8 / FP16 plan, DLA placement, `trtexec` commands |
| | clean training / data loader | Task 2, sections 5-6; code in [`anpr/train/`](anpr/train); YAML [`configs/`](configs); weights in [`checkpoints/`](checkpoints); logs and curves in [`docs/assets/task2`](docs/assets/task2) |
| | handling of 2-line plates | Task 2, section 4 (one OCR reads both layouts, with a figure of what it emits); Task 3 measures it end to end |
| **3. Metrics, error analysis & documentation (30%)** | CER, edit distance, mAP | [Task 3](docs/task3_evaluation.md), sections 2-3: each metric defined and justified, per stage and end to end |
| | GT vs prediction visuals | Task 3, section 4: wins, and three failures per cluster |
| | failure clustering + next steps | Task 3, sections 5-7: rule-based clusters, MLFF stress tests, a prioritised fix table |
| | PEP 8 / test hygiene | [Task 4](docs/task4_code_quality.md): ruff + black clean, mypy 0 errors, pylint 10/10, 133 tests at 84% coverage, CI |

## Quick start

Needs Docker only. No account or token: all data comes from public Kaggle and
Hugging Face repositories.

```bash
git clone https://github.com/ishakhatana/End-to-End-ANPR-Edge-Deployment-SLFF-MLFF-.git
cd End-to-End-ANPR-Edge-Deployment-SLFF-MLFF-

docker compose run --rm eda          # Task 1: download the data and run the EDA (~3-4 min the first time)
open reports/eda/index.html          #   the EDA dashboard: figures, galleries, tables

docker compose run --rm evaluate     # Tasks 2-3: full evaluation with the trained weights (~10 min on CPU)
                                     #   reproduces the headline numbers above exactly (318 / 461 plates)

mkdir -p input && cp your_photos*.jpg input/
docker compose run --rm infer        # run the pipeline on your own photos (see "Run on your own photos")

docker compose run --rm tests        # unit tests (slim image, no PyTorch)
docker compose run --rm tests-models # full test suite, including the models
```

There are two images: a slim **data image** (no PyTorch) for the EDA, and a
**model image** (CPU PyTorch, Ultralytics, the trained weights) for
evaluation and inference.

Without Docker (Python >= 3.10): `make setup setup-train` (dependencies),
`make data eda` (Task 1), `make evaluate` (Task 3), `make check` (every
quality gate).

## Run on your own photos

**With Docker** (no other setup):

```bash
mkdir -p input
cp ~/Pictures/traffic/*.jpg input/      # any photos or video frames; sub-folders are searched too
docker compose run --rm infer
open reports/infer                       # macOS; on Linux: xdg-open reports/infer
```

**Without Docker** (after `make setup setup-train`):

```bash
python -m anpr.models.infer photo1.jpg photo2.png my_folder/ --out reports/infer
python -m anpr.models.infer frames/ --no-whole-frame --out reports/infer_mlff   # wide multi-lane frames
```

**Output.** For each photo, `reports/infer/<name>.jpg` shows:

* **blue** boxes: vehicles, labelled with class and confidence;
* **green** boxes: plates whose read fits the Indian plate format (state, RTO, series, number);
* **orange** boxes: reads that do not fit the format, which a toll system would send to review.

![example output](docs/assets/infer_example.jpg)

*Example on a highway frame from the held-out video of the CC0 deepakat002
set (`vid-3/frame-2600`, never used in training): both car plates are read and
fit the plate format (green). The blue "three_wheeler" boxes on the roadside
bins are vehicle-detector false positives, a sign of the detector that had
not finished training.*

`reports/infer/results.jsonl` has one line per photo, for scripts and
spreadsheets (one vehicle of this frame shown):

```json
{"image": "input/frame-2600.jpg",
 "vehicles": [{"vehicle_box": [491, 566, 889, 850], "vehicle_class": "car", "vehicle_conf": 0.666,
               "plates": [{"box": [581, 701, 678, 729], "text": "OD02BG1396", "raw_text": "OD02BG1396",
                           "valid_format": true, "det_conf": 0.84, "ocr_conf": 0.974}]}]}
```

A vehicle with an empty `plates` list is a **no-read**: seen, but no plate read.

**Options.**

| Option | Effect |
|---|---|
| `--no-whole-frame` | search for plates only inside detected vehicles: faster, and the right setting for wide multi-lane (MLFF) frames |
| `--vehicle`, `--plate`, `--ocr` | use other checkpoints (defaults: the trained weights in `checkpoints/`) |
| `--out` | output folder (default `reports/infer`) |

**For good results.** The models were trained on Indian plates. They work
best when the plate is at least **20 px tall** and sharp; very small, blurred
or angled plates (> 30 degrees) are read poorly (Task 3, section 6). Supported
formats: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`. Treat reads with
`ocr_conf` < 0.95 as needing review: at 0.95 and above, 88% of reads are
fully right (Task 3, section 3.4).

## Architecture

```mermaid
flowchart LR
  CAM["camera frame<br/>1080p"] --> VD["Vehicle detector<br/>YOLO11n @640<br/>8 Indian classes"]
  VD -->|"each vehicle, cut from the<br/>full-resolution frame"| PD["Plate detector<br/>YOLO11n @512"]
  CAM -->|"one whole-frame pass"| PD
  PD -->|"duplicates removed (NMS)"| OCR["Fold-CTC OCR<br/>48x144, 0.9 M params<br/>reads 1-line and 2-line"]
  OCR --> GR["Indian plate grammar:<br/>repair + format check"]
  GR --> EV["toll event: vehicle, class, plate<br/>(or a no-read for review)"]
```

Key design decisions, each driven by a Task 1 finding:

1. **A cascade, not one big detector.** A typical car plate is only about
   **12 px** tall in a 1080p multi-lane frame. Shrinking the frame to 640 px
   for a single detector would make it ~4 px, too small to find. Instead,
   vehicles are found on the small frame and each one is cut out of the
   *full-resolution* frame; resized to 512 px, the same plate is ~33 px.
   One extra plate search over the whole frame catches plates on vehicles
   the vehicle detector missed (decisive on near-field SLFF images).
2. **One OCR for both layouts.** Box shape cannot tell a 1-line from a
   2-line plate (a manual audit found the shape rule right only 15 of 46
   times). Standard readers squeeze a plate into one row of features, so the
   two lines of a stacked plate end up on top of each other. **Fold-CTC**
   keeps two rows and reads the top row, then the bottom row, as one
   sequence. It learns the layout by itself:

   ![What Fold-CTC emits for a two-line and a single-line plate](docs/assets/task2/fold_ctc_explained.png)

3. **Small and edge-friendly.** YOLO11n detectors (2.6 M parameters) run in
   INT8 on the Orin's GPU; the OCR (0.9 M parameters, convolutions only, no
   LSTM or attention) runs in FP16 on the Orin's separate deep-learning
   accelerator (DLA), leaving the GPU to the detectors.

## Task 1: Data analysis

No single open dataset covers Indian vehicles, plate boxes, plate text,
2-line plates and a multi-lane camera view, so each stage is trained on the
source that is strongest for it:

| Source | Role | Size used | Strength | Licence |
|---|---|---|---|---|
| [UVH-26](https://huggingface.co/datasets/iisc-aim/UVH-26) (IISc AIM) | vehicle detection | 600 train + 300 val of 26.6k frames | Bengaluru CCTV, 14 Indian vehicle classes, dense traffic: the closest open stand-in for an MLFF gantry | CC BY 4.0 |
| [Witvix Indian Truck Plates](https://www.kaggle.com/datasets/witvixsystem/indian-truck-license-plates-sample) | plates + OCR | 470 images, 589 plates | 69% two-line, 43% night, layout labelled per plate | CC BY-NC 4.0 |
| [Indian vehicle licence plates](https://www.kaggle.com/datasets/saisirishan/indian-vehicle-dataset) (Sai Sirisha N. et al.) | plates + OCR | 1,697 images | 40 state codes; web photos and video frames; mostly cars | CC BY-NC-ND 4.0 |
| [DataCluster Indian Number Plates](https://huggingface.co/datasets/Dataclusterlabspvtltd/indian-number-plates-dataset) (sample) | plates + OCR | 47 images | two-wheelers, autos, tractors at 1080p+ | CC BY-NC-ND 4.0 |
| [Indian License Plates with Labels](https://www.kaggle.com/datasets/kedarsai/indian-license-plates-with-labels) (kedarsai) | plate detection only | 2,021 images | close-ups with many two-wheelers | CC0 1.0 |
| [Indian vehicle number plate YOLO annotation](https://www.kaggle.com/datasets/deepakat002/indian-vehicle-number-plate-yolo-annotation) (deepakat002) | plate detection only | 160 frames | 1080p multi-lane highway video: the only open MLFF-like plate boxes found | CC0 1.0 |

The datasets are **downloaded, never committed** (their licences forbid
redistribution). The docs show only a few small, credited excerpts.

**Findings** (numbered as in the [Task 1 doc](docs/task1_data_analysis.md)):

| # | Finding | Design impact |
|---|---|---|
| 1 | Box shape cannot tell 1-line from 2-line plates outside clean frontal photos (shape rule right 15 of 46 times) | one OCR for both layouts; no routing by box shape |
| 2 | 3.1% of plate labels break the Indian plate format; 68% of those are look-alike slips (0/O, 8/B, D/0) | the format check and repair become OCR post-processing; suspicious labels go to review |
| 3 | In multi-lane views a car plate is ~12 px tall at 1080p | never read plates from a downscaled frame: cascade with full-resolution crops |
| 4 | 69 near-duplicate image pairs and 219 repeated plate numbers; a random split leaks 20 pairs into validation | splits grouped by video, duplicate cluster and plate number: 0 leaks |
| 5 | Night plate crops are ~45% less sharp than day | blur / low-light augmentation; every result reported for day and night |
| 6 | Toll-critical vehicles are rare: trucks 3.8%, buses 3.4% of boxes | results per class; class-balanced sampling is the first change for a GPU run |
| 7 | The sources differ: median plate 37, 90 or ~290 px tall | results reported per source, never one pooled number |
| 8 | Two-wheeler plates are 1% of the plate data, autos ~0% | tested synthetic two-wheeler / auto / painted plates (rejected, Task 2); real ones are the top data gap |
| 9 | The plate detector scored 0.99 on its own data but found only 31% of plates in unseen highway video | two CC0 datasets added for the plate detector: 63% |

![aspect ratio by layout](docs/assets/eda/06_aspect_ratio.png)

## Task 2: Models and edge deployment

Full write-up: [`docs/task2_model_and_edge.md`](docs/task2_model_and_edge.md).

| Model | Validation result | Converged | Bottleneck | Expected GPU-run gain |
|---|---|---|---|---|
| Vehicle detector (YOLO11n, 8 classes) | mAP50 0.495 (car 0.84, two-wheeler 0.79, truck 0.36) | **no** - still improving when the CPU budget ran out | training time; rare heavy classes | the biggest gain: full UVH-26, class-balanced sampling |
| Plate detector v2 (YOLO11n) | mAP50 0.978 on its validation set; 63% recall on unseen highway video (v1: 31%) | yes | plates under 24 px | full data, larger input size |
| OCR (Fold-CTC) | 71.5% exact on hand-labelled plate crops; 1-line 72.5%, 2-line 68.3% | yes | real two-wheeler / auto plates | little without more data |

**Training insights:**

* **OCR.** The first attempt (a plain CNN on real data) predicted "MH0..."
  for every plate for 20 epochs, a known trap of CTC training on small data.
  Pretrained ImageNet filters plus synthetic Indian plates got it out by
  epoch 3. Training and validation loss end up equal (0.26 vs 0.25), so more
  real data, not more epochs, is the lever.
* **Plate detector.** v1 looked excellent on its own validation data (0.986)
  but failed on unseen highway video. v2 adds two public-domain datasets,
  with the highway frames cut into vehicle crops exactly the way the
  pipeline cuts them, and doubles highway recall while keeping the original
  score (0.978).
* **A rejected experiment.** Synthetic two-wheeler, auto and hand-painted
  plates helped two-line plates slightly (68.3% -> 72.1%) but significantly
  hurt single-line plates (72.5% -> 67.7%, paired test p = 0.016), so the
  I kept the original OCR.

**Edge plan (Orin NX).** Detectors in INT8 on the GPU, the OCR in FP16 on
the DLA; INT8 engines ship only if accuracy drops < 1 point. Estimated cost:

| Model | Params | GFLOPs | CPU, ONNX Runtime (measured) | Orin NX (estimated) |
|---|---|---|---|---|
| Vehicle YOLO11n @640 | 2.6 M | 6.6 | 60 ms | ~3 ms INT8 |
| Plate YOLO11n @512, per crop | 2.6 M | 4.2 | 51 ms | ~2 ms INT8 |
| Fold-CTC OCR @48x144 | 0.88 M | 0.41 | 3 ms | < 1 ms FP16 on DLA |
| **Per frame** | | | 0.19 s (whole pipeline, PyTorch) | **5-7 ms GPU -> 5-8 cameras at 25 fps** |

The limits are video decoding and the vehicle stage, not the 16 GB of
memory. The Task 2 doc gives the `trtexec` commands to confirm the estimates
on a device.

## Task 3: Evaluation and failure analysis

Full write-up: [`docs/task3_evaluation.md`](docs/task3_evaluation.md).

| Metric (461 validation plates, full pipeline) | Result |
|---|---|
| Exact plate match | **69.0%** |
| Character error rate (CER) | 7.7% |
| Off by 1 / 2 / 3+ characters | 15.0% / 7.6% / 8.5% |
| 1-line vs 2-line exact | 68.3% vs 71.2% |
| Plates detected (IoU >= 0.5) | 98.1% |
| Format-valid reads: on a real plate / text fully right | 98.4% / 73.8% (88% at OCR confidence >= 0.95) |
| Same OCR on hand-labelled boxes (for comparison) | 71.5% - detection costs only 2.5 points |

**Key findings:**

* **A design flaw, found and fixed.** Originally the plate detector looked
  only inside detected vehicles. On close-up images the vehicle detector
  missed a quarter of the vehicles, and their plates were never searched:
  49% exact. One whole-frame plate pass raised it to **69%**, and it does not
  hurt highway video (recall 62% -> 64%). It is now the default.
* **The OCR is the bottleneck, not detection.** 102 of the 143 failures are
  wrong even when the OCR gets a perfect, hand-labelled crop.
* **Single-frame reads are not yet billing-grade.** The plate-format check
  removes 94% of spurious detections, but a quarter of format-valid reads
  still have a wrong character (often a digit swap that is itself a valid
  plate). The OCR's confidence helps: billing only reads >= 0.95 gives 88%
  precision for 57% of plates; multi-frame voting is the main lever.
* **Failure clusters**, each assigned by measured rules: multi-character
  errors on worn, painted or blurred plates (41%); one or two
  digit-for-digit or letter-for-letter swaps that the format check cannot
  catch (36%); wrong reference labels (6%); missed hand-painted plates (6%);
  look-alikes such as Q/O (4%); two-line line errors (3.5%). **Blur doubles
  the failure rate** (48% vs 27%); night and small plates do not raise it in
  this data.
* **MLFF limits, measured by simulation:** below 20 px plate height, two-line
  plates collapse; at 100 km/h an exposure of 1 ms already halves accuracy.
  These are camera requirements, not model settings.

![failures by cluster](docs/assets/task3/failures.png)

**Priority fixes:** read each vehicle over several frames and
vote (15% of plates are off by one character); stronger motion-blur
augmentation; a wider OCR input so the narrow "1" is not lost; plate boxes
that always cover the whole plate; real painted and two-wheeler plates.

## Task 4: Code quality

Full write-up: [`docs/task4_code_quality.md`](docs/task4_code_quality.md).

| Quality gate | Result | Command |
|---|---|---|
| Formatting and lint: black + ruff (11 rule families, incl. docstrings and type annotations) | 0 findings | `make lint` |
| Static types: mypy on `anpr/`, `scripts/`, `tests/` | 0 errors | `make typecheck` |
| pylint on `anpr/` and `scripts/` | **10.00 / 10** | `make pylint` |
| pytest: 133 tests, offline, ~40 s on CPU | **84% coverage** (CI fails under 80%) | `make cov` |
| Architecture: lower layers may not import higher ones; data/EDA code runs without PyTorch | enforced by tests | `pytest tests/test_architecture.py` |

GitHub Actions runs every gate plus both Docker images on each push, and
pre-commit runs ruff, black and mypy on each commit. I wrote the code with
an AI coding assistant and put every change through the same loop: run it on
real data, inspect the output, test, lint and type-check. The Task 4 doc
lists the 16 defects this loop caught.

## SLFF vs MLFF

| | SLFF (single lane, near field) | MLFF (multi-lane gantry, up to 100 km/h) |
|---|---|---|
| Plate size in the frame | 30-300 px | ~12 px for a car at 1080p |
| Pipeline setting | whole-frame plate pass **on**: 49% -> 69% exact | vehicle crops **essential**: whole-frame detection alone finds 23-38% of highway plates, with crops 64% |
| What limits accuracy | blur, worn or painted plates, digit swaps | resolution (>= 20 px needed), exposure (<= 0.5 ms at 100 km/h), occlusion by tailgating trucks |
| Evidence | Task 3, sections 3-5 | Task 1, section 8; Task 3, section 6 |

**Missed reads and plate evasion.** The pipeline returns every *vehicle*
with the plates found on it, so a vehicle without a valid plate read is an
explicit **no-read event**, not a silent drop. That is the hook for manual
review or a FASTag cross-check against vehicles with hidden or missing
plates.

## Plate obfuscation and occlusion

Two real-world failure sources that none of the open datasets labels, so I
could not measure them directly. The design handles both at the vehicle level:
a vehicle that is seen but not read is reported, never dropped.

| Scenario | Current behaviour | Mitigation | Status |
|---|---|---|---|
| **Deliberate obfuscation**: plate covered, smeared with mud or paint, tinted or reflective covers, bent plates, removed plates | The plate detector misses it or the OCR misreads it (the missed-plate examples in Task 3 are hand-painted or low-contrast); most broken reads fail the plate-format check | the vehicle becomes a **no-read event** for review; 850 nm IR illumination, which sees through many tinted covers; a classifier separating "no plate", "plate unreadable" and "plate read" | no-read reporting built; the rest designed |
| **Cloned or forged plates**: a valid-looking plate copied from another vehicle | The read passes the format check, so the pipeline alone cannot detect it | cross-check with FASTag (RFID): a plate-tag mismatch, or a detected class that differs from the tag's class (a truck carrying a car tag), flags the transaction; compare front and rear plates where both cameras exist | designed; the vehicle class comes from the vehicle detector |
| **Non-standard plates**: decorative fonts, stickers, regional script | The OCR misreads them (Task 3 cluster `multi_error`); reads outside the format are withheld | manual validation for non-standard plates; more real examples in training | partly built (format check) |
| **A large vehicle hides a smaller one**: a truck in the next lane, or tailgating, covers a car or two-wheeler for some frames | In that frame the hidden vehicle or plate cannot be detected; the stress test shows the OCR fails once more than 20% of the plate is hidden | **tracking across frames**: the vehicle is usually visible before or after the occlusion, and reads accumulate per track; per-lane overhead cameras plus a rear-facing camera reduce cross-lane occlusion; radar or laser vehicle profiling counts and separates vehicles optics cannot see, so a hidden vehicle still produces a no-read event; FASTag reads do not depend on line of sight | occlusion measured by simulation only (Task 3, section 6); tracking and sensor fusion designed, not built |

## Results against production targets

The numbers are strong for a CPU-trained prototype but **not yet production
grade**:

| Component | This project | Reference point | Verdict |
|---|---|---|---|
| Vehicle detector | mAP50 **0.495** (YOLO11n, 600 training frames, 8 classes) | UVH-26 paper, full training set, 14 classes: YOLO11-S 0.49, YOLO11-X 0.53, RT-DETR-X 0.74 mAP50 ([arXiv 2511.02563](https://arxiv.org/abs/2511.02563)) | in line with published YOLO baselines despite 2% of the data; a transformer detector is the upgrade path |
| Plate detector | **98.1%** recall end to end; 0.978 mAP50 | - | strong on near-field images; highway recall 64% is the weak point |
| OCR, end to end | **69.0%** exact; **74.0%** on the 242 "clean standard" plates (format-valid, >= 24 px, not blurred) | NHAI / IHMCL MLFF tenders ask for reading accuracy up to **99.5%** on standard plates visible to the human eye ([IHMCL pre-bid response, 2025](https://ihmcl.co.in/wp-content/uploads/2025/06/Gharaunda-Responsetoprebid-20062025.pdf)) | **large gap** |

The tender figure is per vehicle, from purpose-built global-shutter cameras
with IR lighting and several frames per vehicle; my figure is a single frame
from mixed web, video and truck photos. Even allowing for that, the OCR is
the gap to close. The levers, in order of expected impact:

1. **Real OCR training data.** The OCR learned from 1,849 real plate crops;
   production systems use hundreds of thousands. Training and validation loss
   are already equal, so the model is data-limited, not under-trained.
2. **Multi-frame voting per vehicle track.** 15% of plates are off by one
   character, which voting over 3-5 frames largely removes.
3. **A stronger recogniser** once data allows, such as an attention-based
   reader (PARSeq-style) in FP16, kept within the Orin budget.
4. **Camera specification:** plates >= 20 px tall and exposure <= 0.5 ms at
   100 km/h (Task 3, section 6).

## Limitations and next steps

| Limitation | Effect | Next step |
|---|---|---|
| CPU-only training on subsets | vehicle detector not converged; trucks and buses weakest | GPU run on full UVH-26 with class-balanced sampling |
| Orin NX figures are estimates | camera budget unverified | build the TensorRT engines; measure with `trtexec` and `tegrastats` |
| No tracking or multi-frame voting yet | one read per vehicle; 15% of plates are off by one character | ByteTrack on vehicle boxes, majority vote per track |
| Two-wheeler and auto plates ~1% of the OCR data | their accuracy is unknown (1 of 6 two-wheeler plates read exactly) | transcribe the two-wheeler close-ups already in the CC0 data |
| No open gantry data with plate text | MLFF OCR accuracy measured only by simulation | a small labelled gantry set |

## Glossary

| Term | Meaning |
|---|---|
| **SLFF / MLFF** | Single-Lane / Multi-Lane Free Flow tolling: a camera per lane at a plaza vs a gantry over several open lanes at highway speed |
| **1-line / 2-line plate** | the plate text on one row, or stacked on two rows (common on two-wheelers, autos and trucks) |
| **IoU** | intersection over union: how much a predicted box overlaps the labelled one (0-1) |
| **mAP50** | detection accuracy: average precision with a box counted as correct at IoU >= 0.5, averaged over classes |
| **Exact match** | the whole plate string is right |
| **CER** | character error rate: character edits needed to fix the read, divided by the plate length |
| **CTC** | Connectionist Temporal Classification: a way to train a model to read a sequence without per-character positions |
| **Fold-CTC** | my OCR design: keeps two rows of features and reads them top row first, so one model reads 1-line and 2-line plates |
| **Grammar repair / format check** | rules for the Indian plate format (state, RTO district, series, number; BH series): fix look-alike slips such as 0/O, and only bill reads that fit the format |
| **INT8 / FP16** | 8-bit integer / 16-bit float inference: faster and smaller than 32-bit, at a small accuracy risk |
| **DLA** | Deep Learning Accelerator: a separate low-power inference engine on the Orin, next to the GPU |
| **NMS** | non-maximum suppression: keeps the best of several overlapping boxes |

## Repository layout

```
anpr/
  data/        Task 1: one schema; parsers (CSV, Pascal VOC, COCO, YOLO); plate grammar; splits; downloader
  eda/         Task 1: tables, anomaly rules, statistics, plots, galleries, HTML report
  models/      Task 2: Fold-CTC OCR, the deployed cascade, ONNX export, inference CLI
  train/       Task 2: datasets, augmentation, synthetic plates, trainers
  eval/        Task 3: metrics, end-to-end runner, failure clustering, MLFF stress tests
configs/       one YAML per training run
checkpoints/   trained weights (small; evaluation use only)
data_audits/   human audit labels (layout audit, plate-vehicle checks)
docker/        data image (no PyTorch), model image (CPU PyTorch + weights), one entrypoint
docs/          the four task reports + their figures and result tables
scripts/       training and evaluation drivers, figure scripts
tests/         pytest, with synthetic fixtures in each dataset's real format
```

## Licence

Code: MIT. Data and the trained weights: see each source's licence above
(non-commercial). Ultralytics YOLO is AGPL-3.0. This project is for research
and evaluation only.
