# ANPR for Indian Highway Tolling (SLFF & MLFF)

End-to-end Automatic Number Plate Recognition - **vehicle detection -> plate
localisation -> OCR for 1-line and 2-line Indian plates** - with an analysis
of deployment on **NVIDIA Orin NX (16 GB)** for Single-Lane and Multi-Lane
Free Flow tolling.

| Task | Status | Docs |
|---|---|---|
| 1. Dataset sourcing & data analysis (EDA, Docker) | **done** | [`docs/task1_data_analysis.md`](docs/task1_data_analysis.md) |
| 2. Model selection, training & edge optimisation (Orin NX) | **done** (CPU-scoped training) | [`docs/task2_model_and_edge.md`](docs/task2_model_and_edge.md) |
| 3. Evaluation, error clustering, qualitative analysis | planned | - |
| 4. Code quality (modules, PEP 8, typing, pytest, CI) | ongoing | this README |

## Quick start (zero local setup)

```bash
git clone https://github.com/ishakhatana/End-to-End-ANPR-Edge-Deployment-SLFF-MLFF-.git && cd End-to-End-ANPR-Edge-Deployment-SLFF-MLFF-
docker compose run --rm eda      # downloads open data, runs the EDA (~3-4 min first time)
open reports/eda/index.html      # self-contained dashboard: figures, galleries, tables
docker compose run --rm tests    # unit tests (data-free); model tests run where torch is installed
```

Without Docker (Python >= 3.10):

```bash
make setup     # pip install -r requirements-dev.txt && pip install -e .
make data      # python -m anpr.data.download --data-root datasets
make eda       # python -m anpr.eda.run --data-root datasets --out reports/eda
make test lint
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
5. **Night is a separate domain** (night plate crops are about 45% less sharp). **Heavy vehicles are rare** (truck 3.8%, bus 3.4%). -> Every metric is reported sliced by day/night, and training uses class-balanced sampling.
6. **Two-wheeler plates are 1% of the plate data** (cars 52%, trucks/buses 40%), and the OCR reads only 1 of 6 of them exactly. Synthetic two-wheeler/auto/painted plates did not fix it (Task 2, 4.1.1); real labelled two-wheeler plates are the top data gap.
7. **The plate detector did not transfer to highway video** (31% recall on an unseen CC0 highway set, vs 0.99 mAP50 on its own val). Adding two CC0 detector-only sources raised it to 63% (Task 1, section 8).

![aspect ratio by layout](docs/assets/eda/06_aspect_ratio.png)

## Models (Task 2)

```
frame (1080p) -> vehicle YOLO11n @640 -> full-res vehicle crop -> plate YOLO11n @512
              -> Fold-CTC OCR 48x144 (1-line AND 2-line, one model) -> Indian grammar repair
```

| Stage | Model | Val result (CPU-scoped training) | Orin NX plan |
|---|---|---|---|
| Vehicle detection | YOLO11n, 8 Indian classes, 2.6 M params | mAP50 0.495 (still rising after 10 CPU epochs; needs the GPU run) | INT8, GPU, ~3 ms |
| Plate detection | YOLO11n, 1 class, on vehicle crops | v2: mAP50 0.978 own val, 0.987 unseen close-ups; 63% recall on unseen highway video (v1: 31%) | INT8, GPU, ~2 ms per crop |
| OCR | **Fold-CTC**: ResNet-18 stem, 2 feature rows unfolded into one CTC sequence, conv-only, 0.88 M params | **71.5% exact, 5.9% CER**; 1-line 72.5% / 2-line 68.3% (converged) | FP16 on DLA |

Why it is built this way:

* **Cascade instead of one detector.** EDA projection: MLFF plates are about 12-20 px tall at 1080p. Only a full-resolution vehicle crop keeps them readable.
* **No 1-line/2-line router.** Box shape proved unreliable for telling layouts apart. The Fold-CTC OCR reads stacked plates top row then bottom row, which is the label order, so one model handles both layouts.
* **Conv + BN + ReLU only in the OCR.** That makes it DLA-eligible and INT8-friendly with deterministic latency. The detectors' SiLU layers fall back to the GPU on DLA, so the detectors stay on the GPU.
* **Synthetic Indian plates + ImageNet stem.** These broke a 20-epoch CTC plateau on the small real set.

```bash
make setup-train && bash scripts/train_all.sh       # all three trainings + ONNX export (CPU ~2.5 h)
python -m anpr.train.train_ocr --config configs/ocr_fold_ctc.yaml device=cuda batch_size=256 epochs=150
python -m anpr.train.train_detector --config configs/vehicle_det_yolo11n.yaml device=0 epochs=100 imgsz=960
```

Trained weights are in [`checkpoints/`](checkpoints). They were trained on
non-commercial data and are for evaluation only. Training logs and curves
are in [`docs/assets/task2`](docs/assets/task2).

![OCR training curves](docs/assets/task2/ocr_curves.png)

## Repository layout

```
anpr/
  data/                 # Task 1: sourcing, parsing, schema, splitting
    schema.py           #   BBox / PlateAnnotation / VehicleAnnotation / ImageRecord
    parsers/            #   one parser per source (CSV, Pascal VOC, COCO)
    plate_text.py       #   normalisation, Indian grammar (standard + BH), confusable repair
    layout.py           #   1-line / 2-line resolution with provenance
    taxonomy.py         #   14 UVH-26 classes -> 8 toll-relevant classes
    splits.py, dedup.py #   deterministic, stratified, leakage-group-aware splits
    audit.py            #   manual layout audit (data_audits/layout_audit.csv)
    download.py         #   reproducible download of all sources
  eda/                  # tables, anomaly rules, stats, plots, galleries, HTML report
  models/               # Task 2: Fold-CTC OCR, charset/CTC codec, cascade pipeline, ONNX export
  train/                # Task 2: YOLO export, OCR crop cache, augmentation, synthetic plates, trainers
  eval/                 # metrics (exact match, CER, edit-distance buckets); Task 3 evaluation
configs/                # YAML configs for every training run
scripts/                # train_all.sh, collect_task2_results.py
checkpoints/            # trained weights (small; evaluation use only)
docker/                 # Dockerfile + entrypoint (eda | test | lint)
data_audits/            # human audit labels (committed, small)
docs/                   # technical reports + committed EDA charts
tests/                  # pytest; synthetic fixtures in each source's native format
```

## Engineering standards

* PEP 8 via **black** + **ruff** (pycodestyle, pyflakes, isort, bugbear, pydocstyle, pylint rules); type hints and docstrings on all public functions.
* **pytest** covers parsers (against synthetic files in each native format, including planted anomalies), plate grammar and repair, layout resolution, split determinism and leakage grouping, anomaly rules, and an end-to-end EDA run. On the model side it covers OCR output shapes, a tiny-batch overfit check, the CTC codec, the metrics, augmentation and synthetic data, YOLO export, ONNX parity and a smoke test of the cascade.
* GitHub Actions runs lint, tests and the Docker build on every push.
* **AI-assisted code accountability:** code was written with an AI assistant and reviewed line by line. Each heuristic and threshold carries its reasoning next to it in the code. Every parser was checked against the real files, not just the dataset cards; that check caught two documentation-vs-data mismatches, described in the Task 1 doc.

## Licence

Code: MIT. Data and the trained checkpoints: see each source's licence above
(non-commercial). Ultralytics YOLO is AGPL-3.0. This project is for research
and evaluation only.
