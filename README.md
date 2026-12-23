# ANPR for Indian Highway Tolling (SLFF & MLFF)

End-to-end Automatic Number Plate Recognition - **vehicle detection -> plate
localisation -> OCR for 1-line and 2-line Indian plates** - with an analysis
of deployment on **NVIDIA Orin NX (16 GB)** for Single-Lane and Multi-Lane
Free Flow tolling.

| Task | Status | Docs |
|---|---|---|
| 1. Dataset sourcing & data analysis (EDA, Docker) | **done** | [`docs/task1_data_analysis.md`](docs/task1_data_analysis.md) |
| 2. Model selection, training & edge optimisation (Orin NX) | **done** (CPU-scoped training) | [`docs/task2_model_and_edge.md`](docs/task2_model_and_edge.md) |
| 3. Evaluation, error clustering, qualitative analysis | **done** | [`docs/task3_evaluation.md`](docs/task3_evaluation.md) |
| 4. Code quality (modules, PEP 8, typing, pytest, CI) | **done** | [`docs/task4_code_quality.md`](docs/task4_code_quality.md) |

## For reviewers: where each rubric item is answered

| Pillar (weight) | What the panel looks for | Where to find it |
|---|---|---|
| **1. Data analysis & problem framing (35%)** | depth of EDA | [Task 1 doc](docs/task1_data_analysis.md): 9 findings with evidence and an example image each; the dashboard `reports/eda/index.html` |
| | 1-line vs 2-line plates | Task 1 Finding 1 + section 5.2 (aspect-ratio calibration, 96-plate manual audit, [`data_audits/`](data_audits)) |
| | anomaly / noise discovery | Task 1 sections 5.3-5.9: 13 anomaly rules with a reference image each, label noise + grammar repair, leakage, missing files |
| | visualisation clarity | [`docs/assets/eda`](docs/assets/eda): 16 charts, galleries, per-finding examples |
| | self-contained Docker | `docker compose run --rm eda` ([Dockerfile](docker/Dockerfile)), tested in CI |
| **2. Model architecture & edge readiness (35%)** | detection + OCR architecture | [Task 2 doc](docs/task2_model_and_edge.md) sections 2-4: why a cascade, why YOLO11n, why Fold-CTC, each against alternatives |
| | NVIDIA Orin NX reasoning | Task 2 section 7: latency and stream budget, memory, INT8 / FP16 plan, DLA placement, `trtexec` commands |
| | clean training / data loader | Task 2 sections 5-6, [`anpr/train/`](anpr/train), YAML [`configs/`](configs), checkpoints + logs in [`checkpoints/`](checkpoints) and [`docs/assets/task2`](docs/assets/task2) |
| | handling of 2-line plates | Task 2 section 4 (Fold-CTC reads both layouts with one model - figure of what it emits); Task 3: 2-line 71.2% vs 1-line 68.3% |
| **3. Metrics, error analysis & documentation (30%)** | CER, edit distance, mAP | [Task 3 doc](docs/task3_evaluation.md) sections 2-3: every metric defined and justified, per stage and end to end |
| | GT vs prediction visuals | Task 3 section 4: wins and failures, three per cluster |
| | failure clustering + next steps | Task 3 sections 5-7: measured cluster rules, MLFF stress tests, a prioritised fix table |
| | PEP 8 / test hygiene | [Task 4 doc](docs/task4_code_quality.md): ruff + black clean, mypy 0 errors, pylint 10/10, 132 tests at 84% coverage, CI |

## Quick start (zero local setup)

```bash
git clone https://github.com/ishakhatana/End-to-End-ANPR-Edge-Deployment-SLFF-MLFF-.git && cd End-to-End-ANPR-Edge-Deployment-SLFF-MLFF-
docker compose run --rm eda          # Task 1: downloads open data, runs the EDA (~3-4 min first time)
open reports/eda/index.html          #   self-contained dashboard: figures, galleries, tables
docker compose run --rm evaluate     # Tasks 2-3: full evaluation with the committed checkpoints (~10 min, CPU)
mkdir -p input && cp your_photos*.jpg input/
docker compose run --rm infer        # run the ANPR pipeline on ./input -> reports/infer (annotated images + JSON)
docker compose run --rm tests        # unit tests in the slim data image (no torch)
docker compose run --rm tests-models # full test suite in the model image
```

Two images: a slim **data image** (no PyTorch) for the EDA, and a **model image**
(CPU PyTorch, Ultralytics, the committed checkpoints) for evaluation and
inference. The `evaluate` run reproduces the Task 3 headline numbers exactly
(318 / 461 plates read exactly).

Without Docker (Python >= 3.10):

```bash
make setup && make setup-train   # dev + training dependencies (CPU torch)
make data && make eda            # download + EDA
make evaluate                    # Task 3 end to end
make check                       # lint, types, pylint, tests with coverage
```

No account or token is required: all data comes from public Kaggle and
Hugging Face repositories (`HF_TOKEN` is used if set, for higher rate limits).

## Data (Task 1)

No single open dataset covers Indian vehicles + plates + transcriptions + 2-line
plates + an MLFF-like viewpoint, so each stage is supervised by the source that
is strongest for it (full selection rationale and rejected candidates in the
Task 1 doc):

| Source | Stage | Size used | Why | Licence |
|---|---|---|---|---|
| [UVH-26](https://huggingface.co/datasets/iisc-aim/UVH-26) (IISc AIM) | vehicle detection | 600 train + 300 val of 26.6k | Bengaluru CCTV, 14 Indian classes, dense traffic - closest open MLFF proxy | CC BY 4.0 |
| [Witvix Indian Truck Plates](https://www.kaggle.com/datasets/witvixsystem/indian-truck-license-plates-sample) | plates + OCR | 470 imgs / 589 plates | 69% two-line, 43% night, **explicit layout labels** | CC BY-NC 4.0 |
| [Indian vehicle licence plates](https://www.kaggle.com/datasets/saisirishan/indian-vehicle-dataset) (Sai Sirisha N. et al.) | plates + OCR | 1,697 imgs | 40 state codes, mostly cars, web + video frames | CC BY-NC-ND 4.0 |
| [DataCluster Indian Number Plates](https://huggingface.co/datasets/Dataclusterlabspvtltd/indian-number-plates-dataset) (sample) | plates + OCR | 47 imgs | 2W / 3W / tractors, 1080p+ | CC BY-NC-ND 4.0 |
| [Indian License Plates with Labels](https://www.kaggle.com/datasets/kedarsai/indian-license-plates-with-labels) (kedarsai) | plate detection only | 2,021 imgs | close-ups, many two-wheelers; added after an out-of-distribution test | CC0 1.0 |
| [Indian vehicle number plate YOLO annotation](https://www.kaggle.com/datasets/deepakat002/indian-vehicle-number-plate-yolo-annotation) (deepakat002) | plate detection only | 160 frames | 1080p multi-lane highway video - the only open MLFF-like plate boxes found | CC0 1.0 |

The datasets are **downloaded, never committed** (licences forbid redistribution); the docs show only a few small, credited example excerpts.

### Key EDA findings

1. **Box shape cannot route plates to a 1-line or 2-line reader.** Aspect ratio separates layouts perfectly on frontal truck photos (threshold 2.40, inside a 0.05-wide gap). On the unlabelled sources a manual audit found the rule's "two-line" calls right only **15/46** times. -> The OCR is designed to be layout-agnostic.
2. **Label noise is confusable-character noise.** 3.1% of transcriptions violate the Indian plate grammar. **68%** of those become valid after 1-2 grammar-guided swaps (`0->O`, `8->B`, `D->0`, ...). -> The same repair logic becomes the OCR post-processor, and noisy labels go to review.
3. **MLFF is resolution-bound.** Projecting a physical plate onto UVH-26 vehicle boxes gives a median car plate height of about **12 px** at 1080p. -> Plates are read from full-resolution crops, and camera optics need to be sized per lane.
4. **Leakage hides in plain sight.** There are 69 near-duplicate image pairs and 219 plate numbers that appear in several images. A naive split leaks 20 duplicate pairs into val. -> Splits are grouped by video, by duplicate cluster and by plate number, which gives 0 leaked pairs.
5. **Night is a separate domain** (night plate crops are about 45% less sharp). **Heavy vehicles are rare** (truck 3.8%, bus 3.4%). -> Every metric is reported per day/night and per class; class-balanced sampling is the first change for the full GPU run.
6. **Two-wheeler plates are 1% of the plate data** (cars 52%, trucks/buses 40%), and the OCR reads only 1 of 6 of them exactly. Synthetic two-wheeler/auto/painted plates did not fix it (Task 2, 4.1.1); real labelled two-wheeler plates are the top data gap.
7. **The plate detector did not transfer to highway video** (31% recall on an unseen CC0 highway set, vs 0.99 mAP50 on its own val). Adding two CC0 detector-only sources raised it to 63% (Task 1, section 8).

![aspect ratio by layout](docs/assets/eda/06_aspect_ratio.png)

## Architecture

```mermaid
flowchart LR
  CAM["camera frame<br/>1080p"] --> VD["Vehicle detector<br/>YOLO11n @640<br/>8 Indian classes"]
  VD -->|"each vehicle, cut from the<br/>full-resolution frame"| PD["Plate detector<br/>YOLO11n @512"]
  CAM -->|"whole-frame pass<br/>(near-field cameras)"| PD
  PD -->|"NMS across crops"| OCR["Fold-CTC OCR<br/>48x144, 0.9 M params<br/>1-line and 2-line"]
  OCR --> GR["Indian plate grammar<br/>repair + format gate"]
  GR --> EV["toll event:<br/>vehicle + class + plate text<br/>(or a no-read to review)"]
```

| Stage | Code | Orin NX placement |
|---|---|---|
| Vehicle detection | [`anpr/models/pipeline.py`](anpr/models/pipeline.py) | INT8, GPU |
| Plate detection on vehicle crops (+ one whole-frame pass) | same | INT8, GPU |
| OCR (row-unfolded CTC) | [`anpr/models/ocr.py`](anpr/models/ocr.py) | FP16, DLA |
| Grammar repair + format gate | [`anpr/data/plate_text.py`](anpr/data/plate_text.py) | CPU, microseconds |

## Benchmarks

**Accuracy** (validation split, never seen in training):

| Stage | Metric | Result |
|---|---|---|
| Vehicle detection (300 UVH-26 frames) | mAP50 / mAP50-95 / P / R | 0.495 / 0.365 / 0.630 / 0.477 (not converged, CPU budget) |
| Plate detection (300 images) | mAP50 / mAP50-95 / P / R | 0.978 / 0.766 / 0.930 / 0.936 |
| Plate detection, unseen highway video (84 plates) | recall @IoU 0.5 / 0.3 | 0.64 / 0.83 |
| OCR on hand-labelled crops (460 plates) | exact / CER / off-by-1 | 71.5% / 5.9% / 16.1% |
| **End to end** (461 plates) | exact / CER / off-by-1 / off-by-2 | **69.0%** / 7.7% / 15.0% / 7.6% |
| End to end, 1-line vs 2-line | exact | 68.3% vs 71.2% |
| End to end, billable reads | precision of format-valid reads | 98.4% |

**Cost** (CPU numbers measured here; Orin NX numbers are estimates from
published TensorRT benchmarks, to be confirmed with `trtexec` - see the Task 2 doc):

| Model | Params | GFLOPs | ONNX Runtime, 2-core CPU | Orin NX (est.) |
|---|---|---|---|---|
| Vehicle YOLO11n @640 | 2.6 M | 6.6 | 60 ms | ~3 ms INT8 |
| Plate YOLO11n @512, per crop | 2.6 M | 4.2 | 51 ms | ~2 ms INT8 |
| Fold-CTC OCR @48x144 | 0.88 M | 0.41 | 3 ms (batch 1) | < 1 ms FP16, DLA |
| **Pipeline per frame** | | | 0.19 s (PyTorch) | **~5-7 ms GPU -> ~5-8 cameras at 25 fps** |

## SLFF vs MLFF: one pipeline, two settings

| | SLFF (single lane, near field) | MLFF (multi-lane gantry, up to 100 km/h) |
|---|---|---|
| Plate size in the frame | 30-300 px | ~12 px for a car at 1080p (Task 1, Finding 3) |
| Pipeline setting | **whole-frame plate pass on** - recovers plates on vehicles the detector misses: 49% -> 69% exact | **vehicle crops essential** - whole-frame detection alone finds 23-38% of highway plates, with crops 64% |
| What limits accuracy | blur, worn / painted plates, same-class digit swaps | resolution (OCR needs >= 20 px), exposure (<= 0.5 ms at 100 km/h), occlusion by tailgating trucks |
| Evidence | Task 3 sections 3-5 | Task 1 section 8, Task 3 section 6 (stress tests) |

**Missed reads and plate evasion.** The pipeline returns every *vehicle*
with the plates found on it, so a vehicle without a format-valid plate is an
explicit **no-read event**, not a silent drop: the hook for manual review or a
FASTag cross-check against "ghost" vehicles with hidden or missing plates.
The format gate keeps wrong bills rare (98.4% precision of billable reads).
Tracking with multi-frame voting is the next step (designed, not built; 15% of
plates are off by one character).

## Models (Task 2)

Full write-up: [`docs/task2_model_and_edge.md`](docs/task2_model_and_edge.md).
This section is the short version.

**The problem in one sentence.** Read Indian plates, 1-line and 2-line, on
vehicles that fill only a small part of a 1080p gantry frame, for many
cameras on one Orin NX.

```
1080p frame -> [vehicle YOLO11n @640] -> full-res vehicle crop -> [plate YOLO11n @512]
            -> plate crop -> [Fold-CTC OCR 48x144, reads 1-line AND 2-line] -> Indian grammar repair -> plate text
```

| Stage | Model | Why this one | Result on held-out data | Status |
|---|---|---|---|---|
| Vehicle detection | YOLO11n, 8 Indian classes, 2.6 M params | smallest modern detector; the frame is only used to *find* vehicles, so 640 px is enough | mAP50 **0.495** (car 0.84, 2W 0.79, truck 0.36); finds the vehicle for 98.5% of plates on unseen highway video | **not converged** (CPU budget); needs the GPU run |
| Plate detection | YOLO11n, 1 class, on vehicle crops | runs on the crop at native resolution, where a 12 px plate becomes ~33 px | v2: own val mAP50 **0.978**, unseen close-ups 0.987, unseen highway recall **63%** (v1: 31%) | converged |
| OCR | **Fold-CTC** (our design), conv-only, 0.88 M params | one model reads both layouts; every layer runs on the Orin's DLA and quantises cleanly | **71.5%** exact plates, **5.9%** character error; 1-line 72.5% / 2-line 68.3% | converged |

### Why it is built this way - three decisions

1. **A cascade, not one big detector.** A typical car plate is ~12 px tall
   in a 1080p frame (Task 1). Shrinking the frame to 640 px for one detector
   makes it ~4 px - too small to find; even 1280 px gives ~8 px at 4x the
   compute. Cutting each vehicle from the *full-resolution* frame and
   resizing the crop to 512 px turns that plate into ~33 px.
2. **One OCR for both layouts, no router.** Task 1 showed box shape cannot
   tell 1-line from 2-line plates (15 of 46 right). Standard readers (LPRNet,
   CRNN) squeeze the plate into one row, so stacked lines overlap. Fold-CTC
   keeps **two feature rows** and reads the top row, then the bottom row, as
   one 72-step CTC sequence. A two-line plate comes out line 1 then line 2;
   a single-line plate uses one row. The model learns this alone - nobody
   tells it the layout:

   ![Fold-CTC on a real two-line and single-line plate](docs/assets/task2/fold_ctc_explained.png)

3. **Small and conv-only, for the edge.** YOLO11n detectors in INT8 on the
   GPU; the OCR (convolution, batch-norm, ReLU, pooling only - no LSTM or
   attention) in FP16 on the DLA. Estimate: ~5 ms of GPU per frame, roughly
   **6-8 cameras at 25 fps per Orin NX**; the limits are video decoding and
   the vehicle stage, not the 16 GB of memory.

### Training - what the results mean

All training ran on a 2-core CPU, each model on a defined subset, with the
same leakage-free split as the EDA and augmentation tied to Task 1 findings
(blur, night, low resolution, side-lane perspective).

* **OCR - converged.** The first attempt (plain CNN, real data only) was stuck
  for 20 epochs predicting "MH0..." for every plate. An ImageNet ResNet-18
  stem plus synthetic Indian plates fixed it by epoch 3. Train and val loss
  are equal (0.26 vs 0.25), so more real data, not more epochs, is the lever.
  16% of plates are off by one character - the share that multi-frame voting
  is designed to recover.

  ![OCR examples: correct reads and typical errors](docs/assets/task2/ocr_examples.png)

* **Plate detector - v2 adopted after an out-of-distribution test.** v1
  scored 0.986 on its own validation data but found only 31% of plates on
  unseen highway video. v2 adds two public-domain datasets, with highway
  frames cut into vehicle crops exactly as the cascade cuts them: highway
  recall 63%, own validation unchanged (0.978). Plates under 24 px remain
  the weak point.
* **Vehicle detector - not converged.** mAP50 was still rising when the CPU
  budget ended; rare toll-critical classes (truck 0.36, bus 0.46) lag, as the
  Task 1 class imbalance predicts. This is the model that most needs a GPU.
* **An experiment that was rejected.** Synthetic two-wheeler, auto and
  hand-painted plates helped two-line plates slightly (68.3% -> 72.1%) but
  significantly hurt single-line plates (72.5% -> 67.7%, p = 0.016), so the
  baseline OCR stays. Real labelled two-wheeler plates are the missing piece.

| Model | Converged? | Main limit now | What a GPU run would change |
|---|---|---|---|
| OCR | yes | real two-wheeler / auto plates | little without more data |
| Plate detector v2 | yes | small (<24 px) plates | full data, larger input size |
| Vehicle detector | **no** | training time; rare heavy classes | the biggest gain: full UVH-26, class-balanced |

**Not done yet, stated plainly:** Orin latency is estimated from published
benchmarks, not measured on a device; tracking and multi-frame voting are
designed but not implemented.

```bash
make setup-train && bash scripts/train_all.sh       # all three trainings + ONNX export (CPU ~2.5 h)
make data-extras && python -m anpr.train.train_detector --config configs/plate_det_yolo11n_v2.yaml
python -m anpr.train.train_ocr --config configs/ocr_fold_ctc.yaml device=cuda batch_size=256 epochs=150
python -m anpr.train.train_detector --config configs/vehicle_det_yolo11n.yaml device=0 epochs=100 imgsz=960
```

Trained weights are in [`checkpoints/`](checkpoints) (default plate
detector: `plate_yolo11n_512_v2_best.pt`). They were trained on
non-commercial data and are for evaluation only. Logs, curves and
evaluation tables are in [`docs/assets/task2`](docs/assets/task2).

## Evaluation (Task 3)

Full write-up: [`docs/task3_evaluation.md`](docs/task3_evaluation.md).

The deployed pipeline (vehicle -> plate -> OCR -> grammar repair) was run on
the **461 labelled validation plates** (441 images, grouped split, never seen
in training). A missed plate counts as a wrong read.

| | Result |
|---|---|
| Plates read **exactly**, end to end | **69.0%**, CER 7.7%; off by 1 / 2 / 3+: 15.0 / 7.6 / 8.5% |
| 1-line vs 2-line | **68.3% vs 71.2%** - no line was ever read in the wrong order |
| Plates found by the detector | 98.1% |
| Precision of format-valid reads (what a toll system would bill) | **98.4%** (99.5% with containment NMS) |
| Same OCR on hand-labelled boxes | 71.5% - detection costs only 2.5 points |

![where plates are lost](docs/assets/task3/funnel.png)

What the evaluation found and changed:

* **A design fix, measured.** The MLFF design looked for plates only inside
  detected vehicles. On close-up images the vehicle detector misses a quarter
  of the vehicles, and their plates were lost (49% exact). One extra
  whole-frame plate pass recovers them (**69%**) and does not hurt highway
  video (recall 62% -> 64%). It is now the pipeline default.
* **Failure clusters** (143 failures, each assigned by measured rules): digit-for-digit /
  letter-for-letter swaps the grammar cannot catch (36%), multi-character
  errors on worn, painted or blurred plates (41%), wrong reference labels (6%),
  missed hand-painted plates (6%), two-line line errors (3.5%),
  look-alikes such as Q/O (4%). **Blur doubles the failure rate**
  (48% vs 27%); night and small plates do not raise it in this data.
* **MLFF limits, by simulation:** the OCR needs plates **>= 20 px** tall
  (two-line plates collapse below that) and an exposure of **<= 0.5 ms** at
  100 km/h - camera requirements, not model settings.
* **Top fixes:** multi-frame voting per vehicle track (15% of plates are off
  by one character), stronger motion-blur augmentation, a wider OCR input for
  the narrow "1", boxes that always cover the whole plate, and real
  painted / two-wheeler plates.

![failures by cluster](docs/assets/task3/failures.png)

```bash
python -m anpr.eval.e2e --out reports/e2e/whole      # end-to-end, ~3 min on CPU
python -m anpr.eval.failures && python -m anpr.eval.stress && python scripts/make_task3_figures.py
```

## Repository layout

```
anpr/
  data/                 # Task 1: sourcing, parsing, schema, splitting
    schema.py           #   BBox / PlateAnnotation / VehicleAnnotation / ImageRecord
    parsers/            #   one parser per source (CSV, Pascal VOC, COCO, YOLO)
    plate_text.py       #   normalisation, Indian grammar (standard + BH), confusable repair
    layout.py           #   1-line / 2-line resolution with provenance
    taxonomy.py         #   14 UVH-26 classes -> 8 toll-relevant classes
    splits.py, dedup.py #   deterministic, stratified, leakage-group-aware splits
    audit.py            #   manual layout audit (data_audits/layout_audit.csv)
    download.py         #   reproducible download of all sources
  eda/                  # tables, anomaly rules, stats, plots, galleries, HTML report
  models/               # Task 2: Fold-CTC OCR, charset/CTC codec, cascade pipeline, ONNX export,
                        #   infer.py (run the pipeline on images -> annotated images + JSON)
  train/                # Task 2: YOLO export, OCR crop cache, augmentation, synthetic plates, trainers
  eval/                 # Task 3: metrics (exact match, CER, edit script), end-to-end runner (e2e.py),
                        #   failure clustering (failures.py), MLFF stress tests (stress.py), detector checks
configs/                # YAML configs for every training run
scripts/                # train_all.sh, run_evaluation.sh, result collection, figure scripts
checkpoints/            # trained weights (small; evaluation use only)
docker/                 # Dockerfile (slim data image), Dockerfile.models (CPU torch + checkpoints),
                        #   entrypoint (eda | test | lint | evaluate | infer | train)
.pre-commit-config.yaml # ruff, black, mypy + hygiene hooks on every commit
data_audits/            # human audit labels (committed, small)
docs/                   # technical reports + committed EDA charts
tests/                  # pytest; synthetic fixtures in each source's native format
```

## Engineering standards (Task 4)

Full write-up: [`docs/task4_code_quality.md`](docs/task4_code_quality.md).

| Gate | Result | Command |
|---|---|---|
| Formatting + lint: **black** + **ruff** (pycodestyle, pyflakes, isort, bugbear, pyupgrade, naming, docstrings, simplify, pylint rules, annotations) | 0 findings | `make lint` |
| Static types: **mypy** on `anpr/`, `scripts/`, `tests/` | 0 errors | `make typecheck` |
| **pylint** on `anpr/` and `scripts/` | **10.00 / 10** | `make pylint` |
| **pytest**: 132 tests, offline, ~40 s on CPU | **84% coverage** (CI fails under 80%) | `make cov` |
| Architecture: layers may not import upwards; `data/` + `eda/` import without torch | enforced by tests | `pytest tests/test_architecture.py` |
| All of the above | | **`make check`** |

* **Layers:** `data` -> `eda`; `data` -> `models` -> `train`; everything -> `eval`. One schema in the
  middle, so the EDA, trainers and evaluation never see a source format.
* **Tests** cover every parser (on synthetic files in each source's real format, with planted
  anomalies), the plate grammar and repair, all metrics and failure-cluster rules, OCR and ONNX
  inference shapes, the cascade, and smoke runs of both trainers and the evaluation CLIs.
* **Automation:** GitHub Actions runs every gate plus a Docker build and test on each push;
  pre-commit runs ruff, black and mypy on each commit.
* **AI-assisted code accountability:** written with an AI assistant; every change was run on real
  data, inspected, tested, linted and type-checked. The doc logs 15 defects this process caught,
  from a dataset whose documentation disagreed with its files to a learning-rate override that YAML
  silently parsed as text.

## Licence

Code: MIT. Data and the trained checkpoints: see each source's licence above
(non-commercial). Ultralytics YOLO is AGPL-3.0. This project is for research
and evaluation only.
