# ANPR for Indian Highway Tolling (SLFF & MLFF)

End-to-end Automatic Number Plate Recognition - **vehicle detection -> plate
localisation -> OCR for 1-line and 2-line Indian plates** - with an analysis
of deployment on **NVIDIA Orin NX (16 GB)** for Single-Lane and Multi-Lane
Free Flow tolling.

| Task | Status | Docs |
|---|---|---|
| 1. Dataset sourcing & data analysis (EDA, Docker) | **done** | [`docs/task1_data_analysis.md`](docs/task1_data_analysis.md) |
| 2. Model selection, training & edge optimisation | planned | - |
| 3. Evaluation, error clustering, qualitative analysis | planned | - |
| 4. Code quality (modules, PEP 8, typing, pytest, CI) | ongoing | this README |

## Quick start (zero local setup)

```bash
git clone https://github.com/ishakhatana/End-to-End-ANPR-Edge-Deployment-SLFF-MLFF-.git && cd End-to-End-ANPR-Edge-Deployment-SLFF-MLFF-
docker compose run --rm eda      # downloads open data, runs the EDA (~3-4 min first time)
open reports/eda/index.html      # self-contained dashboard: figures, galleries, tables
docker compose run --rm tests    # 53 unit tests, no data or network needed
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

Images are **downloaded, never committed** (licences forbid redistribution).

### Key EDA findings

1. **Box shape cannot route plates to a 1-line or 2-line reader.** Aspect ratio separates layouts perfectly on frontal truck photos (threshold 2.40, inside a 0.05-wide gap). On the unlabelled sources a manual audit found the rule's "two-line" calls right only **15/46** times. -> The OCR is designed to be layout-agnostic.
2. **Label noise is confusable-character noise.** 3.1% of transcriptions violate the Indian plate grammar. **68%** of those become valid after 1-2 grammar-guided swaps (`0->O`, `8->B`, `D->0`, ...). -> The same repair logic becomes the OCR post-processor, and noisy labels go to review.
3. **MLFF is resolution-bound.** Projecting a physical plate onto UVH-26 vehicle boxes gives a median car plate height of about **12 px** at 1080p. -> Plates are read from full-resolution crops, and camera optics need to be sized per lane.
4. **Leakage hides in plain sight.** There are 69 near-duplicate image pairs and 219 plate numbers that appear in several images. A naive split leaks 20 duplicate pairs into val. -> Splits are grouped by video, by duplicate cluster and by plate number, which gives 0 leaked pairs.
5. **Night is a separate domain** (night plate crops are about 45% less sharp). **Heavy vehicles are rare** (truck 3.8%, bus 3.4%). -> Every metric is reported sliced by day/night, and training uses class-balanced sampling.

![aspect ratio by layout](docs/assets/eda/06_aspect_ratio.png)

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
  models/ train/ eval/  # Tasks 2-3 (coming)
docker/                 # Dockerfile + entrypoint (eda | test | lint)
data_audits/            # human audit labels (committed, small)
docs/                   # technical reports + committed EDA charts
tests/                  # pytest; synthetic fixtures in each source's native format
```

## Engineering standards

* PEP 8 via **black** + **ruff** (pycodestyle, pyflakes, isort, bugbear, pydocstyle, pylint rules); type hints and docstrings on all public functions.
* **pytest** (53 tests) covers parsers (against synthetic files in each native format, including planted anomalies), plate grammar and repair, layout resolution, split determinism and leakage grouping, anomaly rules, and an end-to-end EDA run.
* GitHub Actions runs lint, tests and the Docker build on every push.
* **AI-assisted code accountability:** code was written with an AI assistant and reviewed line by line. Each heuristic and threshold carries its reasoning next to it in the code. Every parser was checked against the real files, not just the dataset cards; that check caught two documentation-vs-data mismatches, described in the Task 1 doc.

## Licence

Code: MIT. Data: see each source's licence above. This project is for
research and evaluation only.
