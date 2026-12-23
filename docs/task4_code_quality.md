# Task 4 - Code Quality & Engineering Standards

> **How to read this.** Section 0 lists what Task 4 asks for, how I meet
> each point, and the command you can run to check it. Section 1 shows how
> the code is organised and the rules that keep it that way. Sections 2-4
> cover the standards, the tests and the automation. Section 5 explains how
> I held AI-assisted code accountable, with the defects that process caught.
> Section 6 tells you where to start reading the code for each design
> decision.

## 0. What Task 4 asks for, and how I meet it

| What Task 4 asks for | How I meet it | How you can check it |
|---|---|---|
| Clean, modular architecture: `data/`, `models/`, `train/`, `eval/`, `docker/` | One package, `anpr/`, with five layers (`data`, `eda`, `models`, `train`, `eval`) plus `docker/`, `configs/`, `scripts/`, `tests/`. The largest module is 451 lines; every training, evaluation and download step is a module with a CLI (`python -m anpr.<layer>.<module>`) | **architecture tests** (`tests/test_architecture.py`) fail the build if a layer imports upwards |
| PEP 8, consistent formatting | **black** (line length 110) + **ruff** with 11 rule families: pycodestyle, pyflakes, isort, bugbear, pyupgrade, pep8-naming, pydocstyle, simplify, pylint rules, annotations | `make lint`: 0 findings |
| pylint | **pylint 10.00/10** on `anpr/` and `scripts/` | `make pylint` (CI fails under 9.5) |
| Type hints | Every function in `anpr/` and `scripts/` is annotated (ruff `ANN`); **mypy** checks `anpr/`, `scripts/` and `tests/` | `make typecheck`: 0 errors in 67 files |
| Clear docstrings | Every public module, class and function has one (ruff `D`: summary line in the imperative); module docstrings explain *why* (the design reason, the Task 1 finding behind a threshold) | `make lint` |
| Unit tests for parsers, metrics, regex / post-processing, inference shapes | **133 tests** in 10 files, **84% line coverage**, ~40 s on a laptop CPU, no network or real data needed (synthetic fixtures in each source's native format) | `make cov` (CI fails under 80%) |
| AI code accountability | I put every change through the same loop: run on real data, look at the output, test, lint, type-check. Section 5 lists the defects this caught | CI on every push; the log in section 5 |

One command runs every gate locally, exactly as CI does: **`make check`**.

## 1. Architecture

### 1.1 The package

```
anpr/
  data/       sources -> one schema. Parsers (CSV, Pascal VOC, COCO, YOLO), plate grammar + repair,
              layout resolution, leakage-aware splits, near-duplicate detection, downloader, registry
  eda/        Task 1: per-object tables, anomaly rules, statistics, plots, galleries, HTML/Markdown report
  models/     Task 2: Fold-CTC OCR + its input format, CTC charset/codec, the deployed cascade, ONNX export,
              the inference CLI (annotated images + JSON)
  train/      Task 2: YOLO dataset export, OCR crop cache + datasets, augmentation, synthetic plates, trainers
  eval/       Task 3: metrics, end-to-end runner, OCR / plate-detector evaluation, failure clustering, stress tests
docker/       two images - slim data (no torch) and models (CPU torch + checkpoints) - and one entrypoint
              (eda | test | lint | evaluate | infer | train), used by docker-compose.yml
configs/      one YAML per training run (CPU values + the one-line GPU overrides in comments)
scripts/      thin figure/report scripts and train_all.sh; all logic lives in anpr/
tests/        pytest; synthetic native-format fixtures in conftest.py
```

### 1.2 Layering, enforced by tests

```mermaid
flowchart LR
  data --> eda
  data --> models
  models --> train
  data --> train
  metrics["eval.metrics<br/>(leaf)"] --> train
  data & eda & models & train --> eval
```

An arrow means "may be imported by". `tests/test_architecture.py` parses
every file's imports, lazy ones included, and fails if a layer imports
upwards. It also imports all of `data/` and `eda/` **with torch and
Ultralytics blocked**. That guarantee is what keeps the Task 1 Docker image
small (no PyTorch) and its tests runnable without a GPU stack.

The rule caught one real violation during Task 4. The deployed pipeline
(`models/`) imported its image preprocessing from the training code
(`train/`), so deployment depended on training code. The function
(`to_tensor`) now lives with the model that defines the input format
([`anpr/models/ocr.py`](../anpr/models/ocr.py)), and the training dataset
imports it from there.

### 1.3 Design conventions

* **One schema in the middle.** Every parser returns `ImageRecord` /
  `PlateAnnotation` / `VehicleAnnotation` ([`schema.py`](../anpr/data/schema.py)),
  so the EDA, the trainers and the evaluation never see a source format.
  Adding a source = one parser + one registry entry.
* **Configuration, not code edits.** Training runs are YAML files with
  `key=value` command-line overrides (`epochs=100 device=0`). Every run saves
  its config, git commit and environment in `meta.json`.
* **Determinism.** Splits use stable hashes, not random draws. Seeds are set
  for Python, NumPy and Torch. Synthetic plates are a pure function of
  `(seed, index)`. The same inputs give the same files.
* **Thresholds carry their reason.** Every heuristic constant
  (`DEFAULT_AR_THRESHOLD = 2.4`, `SMALL_PX = 24`, `GLARE_FRACTION = 0.05`, ...)
  sits next to a comment or docstring naming the measurement it came from.
* **Heavy dependencies load lazily.** torch, Ultralytics and
  huggingface_hub are imported inside the functions that need them, so
  importing a module stays fast and the data layer stays torch-free.

## 2. Standards and tools

| Tool | Configuration ([`pyproject.toml`](../pyproject.toml)) | Result |
|---|---|---|
| **black** | line length 110, Python 3.10 target | formatted |
| **ruff** | `E W F I B UP N D SIM PL ANN`; tests exempt from `D`, `ANN`, magic numbers | 0 findings |
| **mypy** | `check_untyped_defs`, `no_implicit_optional`, `warn_unused_ignores`; OpenCV, Ultralytics and torchvision treated as untyped (their stubs are incomplete), so mypy checks *our* code | 0 errors (67 files) |
| **pylint** | same line length; torch / cv2 allowed as C extensions | **10.00 / 10** |
| **pre-commit** | [`.pre-commit-config.yaml`](../.pre-commit-config.yaml): whitespace / YAML / merge-conflict / file-size hooks + ruff, black, mypy | runs on every commit |

**Rules switched off, and why.** Each exception is listed once in
`pyproject.toml` with its reason; there are no blanket `noqa` comments.

| Rule | Why it is off |
|---|---|
| too-many-arguments / positional args | domain signatures carry boxes, image sizes and thresholds (`yolo_line(cls, box, width, height)`); wrapping them in objects would hide, not remove, the parameters |
| too-many-locals / statements / branches | a few orchestration functions (the EDA run, the trainers) read top to bottom as a recipe; splitting them would scatter one procedure over many files |
| import-outside-toplevel | deliberate lazy imports of heavy optional dependencies (section 1.3) |
| magic values | thresholds in plotting and evaluation are named where they matter and documented |
| `Any` in annotations (ANN401) | only for genuinely dynamic values: JSON payloads and YAML configs |

## 3. Tests

### 3.1 What is tested

| Area (Task 4 wording) | Tests | What they pin down |
|---|---|---|
| **Data parsers** | `test_parsers_eda.py`, `test_extras_and_linking.py` | each of the 6 parsers on synthetic files in its real on-disk format: Witvix CSV, DataCluster VOC (both attribute styles), Sai Sirisha (text in the object name, video grouping), UVH-26 COCO (missing images, class mapping), both YOLO plate sets (unlabelled images skipped, split fixed by video); missing sources skipped |
| **Regex / post-processing** | `test_plate_text.py` | normalisation, the standard + BH plate grammar, line separators, character-class patterns, look-alike groups, grammar repair (fixes look-alikes, leaves valid and unfixable strings alone) |
| **Metrics** | `test_models_training.py`, `test_eval_task3.py`, `test_extras_and_linking.py` | edit distance, CER and the off-by-1/2/3+ buckets; the edit script (its cost equals the edit distance and it rebuilds both strings); one-to-one IoU matching; every failure-cluster rule and their order |
| **Inference shapes** | `test_models_training.py`, `test_eval_task3_pipeline.py`, `test_infer.py` | the OCR maps `[B, 3, H, W]` to `[2*W/4, B, 37]` for several sizes; it can overfit a tiny batch; ONNX output matches PyTorch; the full cascade runs on a frame and returns typed results; NMS, box clipping, vehicle ownership; stress transforms keep shape and dtype; the inference CLI's JSON records and drawing |
| Data integrity | `test_schema_layout.py`, `test_parsers_eda.py` | box geometry and IoU, layout-resolution priority, taxonomy, deterministic stratified splits, duplicates and video frames never straddle train/val, anomaly rules find planted problems |
| Runners (smoke) | `test_runners.py` | OCR training for 2 epochs on fixtures (checkpoints, metrics, phases), detector training for 1 epoch, OCR evaluation, end-to-end matching / funnel / slices with a stub pipeline, the failure-clustering CLI, the downloader's failure handling (no network) |
| Architecture | `test_architecture.py` | layering (section 1.2); data/eda import without torch |

### 3.2 Coverage

| Layer | Statements | Covered |
|---|---|---|
| `data` | 830 | 87% |
| `eda` | 881 | 91% |
| `models` | 357 | 77% |
| `train` | 722 | 87% |
| `eval` | 615 | 69% |
| **total** | **3,406** | **84%** |

What is *not* unit-tested, on purpose: network downloads (the downloader's
logic is tested with the network stubbed out) and the parts of the
evaluation that need trained checkpoints and the real datasets. Those are
exercised by running the evaluation itself, whose outputs are committed
under `docs/assets/`.

### 3.3 How the tests stay fast and offline

[`tests/conftest.py`](../tests/conftest.py) writes a few small images in
each source's **real on-disk layout**: CSV, Pascal VOC with both attribute
styles, COCO JSON with a missing image, and YOLO folders. It plants known
problems in them (a tiny plate, an unknown state code, a BH-series plate,
a dark image, a duplicate), and the tests assert that the pipeline finds
them. Models in tests are tiny or untrained, with no pretrained weights
downloaded; the two tests that need the base YOLO weights skip themselves
when the file is absent.

## 4. Automation

| Where | What runs |
|---|---|
| **GitHub Actions**, every push and pull request ([`ci.yml`](../.github/workflows/ci.yml)) | job 1: ruff + black -> mypy -> pylint -> pytest with coverage >= 80%. Job 2: builds the data image and runs the test suite inside it (no torch). Job 3: builds the model image, runs the full suite and an inference smoke test |
| **pre-commit**, every commit | the same formatting, lint and type checks on changed files |
| **Make** | `make lint`, `make typecheck`, `make pylint`, `make cov`, and `make check` for all four |
| **Docker** | data image: `docker compose run --rm eda` (Task 1), `... tests`, `docker run anpr-eda lint`. Model image: `... evaluate` (Task 3 end to end), `... infer` (pipeline on your images), `... tests-models` (full suite). CI builds both images and runs their tests, plus an inference smoke test |

## 5. AI code accountability

I wrote this code with an AI coding assistant. I put every change through
the same loop, and I did not accept anything just because it ran without
errors:

1. **Read the real data before writing a parser.** I checked each dataset
   card against the files on disk.
2. **Run on real data and look at the output** - counts, figures, sample
   images - not only the exit code.
3. **Test the behaviour that matters**, including the failure paths.
4. **Lint, type-check and pylint** every change; CI repeats all of it.
5. **Record what was wrong** when one of these steps catches something.

**Defects this process caught** (what was wrong, how I caught it, what I changed):

| Defect | Caught by | Fix |
|---|---|---|
| UVH-26's documentation describes `images/` folders and `2-Wheeler` class names; the released files use `data/<shard>/` and `Two-wheeler` | reading the real files (Task 1) | parsers written against the files; taxonomy accepts both spellings |
| An example of "grammar repair is right" in the Task 1 doc was a German plate | looking at the figure | example replaced; the doc explains why some "invalid" plates are real |
| The fine-tuned vehicle detector labelled close-up trucks as buses (1 of 17 "three-wheeler" calls correct) | a 40-plate hand check (Task 1, section 8.1) | plate-to-vehicle linking uses COCO YOLO11n plus a source prior; accuracy reported per group |
| The out-of-distribution test folder linked only 177 of 2,016 images, so the first result was on 8% of the data | checking file counts before trusting a metric | linking loop fixed; result re-run on all images (0.786 -> 0.873 mAP50) |
| OCR stuck predicting the label prior ("MH0...") for 20 epochs | training curves | ImageNet ResNet-18 stem + synthetic pre-training; plateau ends at epoch 3 |
| Synthetic two-wheeler / auto / painted plates looked like a win | a paired significance test on the same plates | not adopted: single-line accuracy fell significantly (p = 0.016) |
| The pipeline read one plate twice when two vehicle boxes overlapped | end-to-end evaluation (Task 3) | NMS across all crops before the OCR |
| The pipeline crashed on a plate box outside the frame (empty crop) | end-to-end evaluation | boxes clipped to the frame; degenerate boxes dropped |
| The vehicle gate lost 25% of plates on near-field images | the stage funnel (Task 3) | whole-frame plate pass, now the default (+20 points exact match) |
| A Task 3 figure drew a box *inside* the ground truth as "the detection" instead of the detector's actual box | reviewing the figure against the data | the evaluation now stores predicted boxes; figures draw the real ones |
| Task 3 tests imported torch, breaking the torch-free Docker test job | CI | tests split into torch-free and model-stack files |
| **`lr=1e-3` on the command line became the string `"1e-3"`** (YAML 1.1 needs a dot), so a learning-rate override would fail | a new unit test (Task 4) | override parser falls back to float for numeric strings |
| `assign_cluster` kept a `blur_threshold` argument it no longer used after a refactor | pylint (Task 4) | parameter removed |
| `models/` (deployment) imported preprocessing from `train/` | the new architecture test (Task 4) | `to_tensor` moved to `models/ocr.py` |
| Missing `None` handling: unreadable images in the EDA table builder and plate evaluation, a `None` worker info in the data loader, optional indices in the end-to-end matcher | mypy (Task 4) | explicit checks; typed `Batch` for collated OCR batches |
| The Task 3 docs called a *box-level* precision (98.4% of format-valid reads sit on a real plate) the "wrong bill" rate; the share of format-valid reads with fully correct *text* is 73.8% | re-reading the final documentation against the result files | metric renamed and split in two; a billing table by OCR-confidence threshold added (88% precision at 0.95) |

## 6. Where to start reading the code

| To discuss | Start here | The trade-off in one line |
|---|---|---|
| How messy sources become one dataset | [`data/schema.py`](../anpr/data/schema.py), [`data/registry.py`](../anpr/data/registry.py) | one schema in the middle vs per-source code everywhere |
| Leakage-free splits | [`data/splits.py`](../anpr/data/splits.py), [`data/dedup.py`](../anpr/data/dedup.py) | grouping by video + pixels + plate number costs a less even split, but scores are honest |
| 1-line vs 2-line plates | [`data/layout.py`](../anpr/data/layout.py), [`models/ocr.py`](../anpr/models/ocr.py) | no router (box shape is unreliable); the OCR reads both by folding two rows into one sequence |
| Indian plate grammar | [`data/plate_text.py`](../anpr/data/plate_text.py) | repair only where the format decides, never across same-class characters |
| The deployed cascade | [`models/pipeline.py`](../anpr/models/pipeline.py) | full-resolution vehicle crops for MLFF + one whole-frame pass for near-field |
| Training | [`train/train_ocr.py`](../anpr/train/train_ocr.py), [`train/synth.py`](../anpr/train/synth.py) | synthetic plates to escape the CTC plateau, then real-only fine-tuning |
| Evaluation and failure clusters | [`eval/e2e.py`](../anpr/eval/e2e.py), [`eval/failures.py`](../anpr/eval/failures.py) | measured, ordered rules instead of manual tags, so the clusters are reproducible |
| Edge deployment | [`docs/task2_model_and_edge.md`](task2_model_and_edge.md) section 7 | INT8 detectors on GPU, FP16 OCR on DLA; estimates, to be measured with `trtexec` |

## 7. Known gaps

* **Coverage of `eval/` is 69%.** The checkpoint-dependent paths (cascade
  evaluation on highway video, the stress-test runner) are run as part of
  Task 3 rather than unit-tested.
* **mypy treats OpenCV and Ultralytics as untyped.** Their stubs are
  incomplete, so calls into them are not type-checked; the project code is.
* **No GPU in CI.** Training and evaluation are exercised on CPU with tiny
  models; TensorRT engines are not built in CI.
