# Task 1 - Dataset Sourcing & Data Analysis

This document explains **which data was chosen and why**, how it is parsed into
one schema, what the EDA measures, and what the findings imply for the model
and edge design in Task 2. Numbers marked _(see report)_ come from the
generated EDA report (`reports/eda/index.html`, snapshot in
[`docs/assets/eda`](assets/eda)); every number is reproducible with
`docker compose run --rm eda`.

## TL;DR - what the data says and what it changes downstream

| # | Finding | Evidence | Consequence for Task 2/3 |
|---|---|---|---|
| 1 | **Box geometry is not a reliable layout label in the wild.** On 589 annotated truck plates AR < 2.40 separates layouts perfectly - but the gap is razor-thin (two-line max 2.37, single-line min 2.42). A manual audit of the rule on the unlabelled sources: `single_line` precision 48/48, `two_line` precision **15/46 (33%)** - perspective-squeezed and loosely cropped single-line plates look "square". | Fig. 6, `data_audits/layout_audit.csv` | OCR must be **layout-agnostic** (one recogniser reading both layouts), not a box-shape router into two OCR heads. Two-line counts for unlabelled sources are upper bounds. |
| 2 | **Label noise = confusable-character noise.** 71 of 2,311 transcriptions (3.1%) violate the Indian grammar; **48 of them (68%) become valid with <= 2 grammar-guided swaps**, mostly `0->O` (27), `8->B` (7), `D->0`, `1->I`, `S->5`. | `anpr.data.plate_text.repair`, anomalies.csv | Same 0/O/D/Q, 8/B pairs the OCR will struggle with. Noisy labels are flagged for review; the grammar repair becomes the OCR post-processor; CER is reported both raw and after repair. |
| 3 | **MLFF is resolution-bound, not detector-bound.** UVH-26 vehicles are not tiny (median sqrt(area) 120 px at 1080p, only ~1% COCO-small), but projecting a physical plate onto each vehicle box gives a **median car plate height of ~12 px; 66% of car plates and ~40% overall would be < 16 px** in these CCTV views. | Fig. 3, `stats.projected_plate_height` | Detect vehicles on a downscaled frame, but crop the plate region from the **full-resolution** frame; an MLFF gantry needs higher pixel density per lane than city CCTV (camera spec requirement, not just a model choice). |
| 4 | **Leakage is real and invisible to a random split.** 69 near-duplicate image pairs (re-uploaded web photos, video frames) and 219 registration numbers that occur in several images (932 images). A naive per-image hash split leaks **20** near-duplicate pairs into val. | Section 5.4 | Splits are grouped by video, by pixel-duplicate cluster **and by plate identity** -> 0 leaked pairs. The published UVH-26 split itself has 1 cross-split near-duplicate (static camera) - documented, kept as published. |
| 5 | **Night is a separate domain.** 43% of Witvix photos are night; median plate-crop sharpness 1,303 vs 2,366 by day; brightness/sharpness clusters separate cleanly. | Figs. 12, 13 | Report every metric sliced day/night; photometric + blur augmentation; IR-specific data is the #1 data-collection ask. |
| 6 | **Toll-critical classes are rare.** 2W 47%, car 21%, 3W 16%, LCV 7%, truck 3.8%, bus 3.4% (282x max/min incl. bicycle). | Fig. 2 | Class-balanced sampling / loss weighting; per-class AP, not just mAP; heavy-vehicle recall is a release gate. |
| 7 | **Sources differ systematically** (median plate height 37 px web/OLX vs 90 px trucks vs 289 px DataCluster close-ups; transcriptions 100% / 100% / 48%). | Fig. 7, overview table | Evaluate per source; never report a single pooled number that hides the hard source. |



## 1. Requirements the data has to satisfy

The assignment asks for data covering three stages - **vehicle detection,
plate localisation, plate OCR** - ideally with **1-line and 2-line plates**
and **varied vehicle classes**, for **Indian highway tolling** (SLFF and MLFF).
Translated into concrete selection criteria:

| # | Criterion | Why it matters for SLFF / MLFF |
|---|---|---|
| C1 | Indian plates (fonts, formats, state codes) | Models trained on CCPD/UFPR transfer poorly to Indian fonts and layouts (Tanwar et al. 2021) |
| C2 | Plate **transcriptions**, not just boxes | OCR needs sequence labels; CER/exact-match need GT |
| C3 | A real share of **two-line plates** | 2W, 3W, trucks and buses use stacked plates; this is where OCR fails |
| C4 | Heavy vehicles, 2W, 3W - not only cars | Toll classes; trucks tailgating in MLFF; plate layout depends on class |
| C5 | Elevated / CCTV viewpoint, many vehicles per frame | MLFF gantry geometry: small objects, many lanes, occlusion |
| C6 | Day **and night** | Tolls run 24x7; IR glare and motion blur dominate night failures |
| C7 | Licence permits evaluation/research use, download without manual approval | The reviewer must be able to rebuild everything with zero manual steps |

## 2. Candidates considered

| Dataset | Indian | Plate text | 2-line | Vehicles | Access | Decision |
|---|---|---|---|---|---|---|
| Indian LP Dataset in the wild (Tanwar et al., 16k imgs) | yes | yes | yes | car/bike/truck/3W | **not public** (authors cite legal issues) | rejected (C7) |
| IDD (IIIT-H driving) | yes | no | - | yes | registration required | rejected (C2, C7) |
| CCPD / UFPR-ALPR / RodoSol | no | yes | few / BR only | yes | form or GDrive | rejected (C1, C7) |
| Kaggle "Indian vehicle licence plates" (Sai Sirisha et al.) | yes | yes | few | mostly cars | Kaggle | kept as a future OCR add-on |
| VisionPlate / IND-VNP (IEEE DataPort) | yes | yes | yes | yes | DataPort subscription | rejected (C7) |
| **UVH-26** (IISc AIM, 26.6k imgs) | yes | - | - | **14 Indian classes, CCTV** | public HF, CC BY 4.0 | **selected - vehicles** |
| **Witvix Indian Truck Plates** (470 imgs, 589 plates) | yes | **yes** | **69%** | trucks/buses/vans | public Kaggle, CC BY-NC 4.0 | **selected - plates + OCR** |
| **DataCluster Indian Number Plates** (sample) | yes | **yes** | yes | 2W/3W/car/truck/tractor | public HF, CC BY-NC-ND 4.0 | **selected - plates + OCR** |

No single open dataset satisfies C1-C7, so the pipeline is supervised by a
**combination**, each source covering the stage it is strongest at:

* **UVH-26 -> vehicle detector.** 1080p frames from ~2,800 Bengaluru
  Safe-City CCTV cameras: elevated viewpoint, dense mixed traffic, many small
  objects - the closest open proxy for an MLFF gantry. Its 14 classes include
  Indian-specific 2-wheeler, 3-wheeler, LCV, tempo-traveller, mini-bus. Labels
  are multi-annotator consensus (majority vote). We use a reproducible
  600-image subset of the validation split (configurable) - enough for EDA and
  small enough for a zero-setup container.
* **Witvix -> plate localisation + OCR, hard cases.** Commercial vehicles at
  logistics gates (an SLFF-like single-lane, near-field view), 43% night,
  69% two-line, 29 state codes, and - uniquely - an **explicit layout label**
  per plate. That label is what lets us *measure* how reliable geometry-based
  layout inference is (Section 5.2), instead of assuming it.
* **DataCluster -> plate localisation + OCR, vehicle diversity.** Two-wheelers,
  autos, cars, trucks and tractors in 1080p+ - covers the vehicle classes
  Witvix lacks.

**Known gaps (stated up front):** (1) no open Indian dataset links vehicle
boxes, plate boxes and text in the *same* MLFF-style frame - the end-to-end
evaluation in Task 3 therefore combines a vehicle-stage evaluation (UVH-26)
with a plate+OCR evaluation (plate sources); (2) the plate sources are
small (a few hundred images each), so the EDA also asks whether they are big
enough and what to synthesise or collect next; (3) licences are
non-commercial - fine for this assignment, not for production. **Images are
never committed to the repository**; the downloader fetches them.

## 3. Pipeline architecture

```
datasets/<source>/...            native formats (CSV / Pascal VOC / COCO JSON)
        |  anpr/data/parsers/*   one small parser per source
        v
ImageRecord / PlateAnnotation / VehicleAnnotation   (anpr/data/schema.py)
        |  anpr/data/layout.py      layout = annotation > text separator > aspect ratio
        |  anpr/data/plate_text.py  normalise + Indian grammar (standard, BH series)
        |  anpr/data/taxonomy.py    14 UVH classes -> 8 canonical toll-relevant classes
        |  anpr/data/splits.py      deterministic, stratified train/val
        v
EdaTables: images / plates / vehicles DataFrames    (anpr/eda/tables.py)
        |  anomalies.py  stats.py  plots.py  gallery.py
        v
reports/eda/{index.html, eda_report.md, summary.json, figures/, tables/*.csv}
```

Design decisions:

* **One schema, many parsers.** Adding a source = one parser + one registry
  entry; training and evaluation code (Tasks 2-3) consume `ImageRecord` only.
* **Provenance is data.** Every plate records *where its layout came from*
  (`annotation`, `text`, `aspect_ratio`). The EDA reports metrics per
  provenance so inferred labels are never silently mixed with ground truth.
* **Deterministic splits.** Sources without an official split are split by a
  SHA-1 rank of the image uid inside each (source, dominant-layout) stratum -
  identical on every machine, stable as images are added, and two-line plates
  appear in both splits. UVH-26 keeps its official split.
* **Failure-tolerant.** A missing source, an unreadable image or a malformed
  XML is logged and reported as an anomaly; it never aborts the run.

## 4. What the EDA measures (and why)

| Analysis | Question it answers | Downstream decision |
|---|---|---|
| Images per source x split | Is val representative? | Stratification, metric reporting per source |
| Vehicle class counts / sizes / density | Class imbalance? Object scale? | Loss weighting / sampling, input resolution, tiling |
| Layout counts per source + provenance | How many two-line plates, and how sure are we? | OCR design must handle 2-line natively |
| Aspect ratio by layout + calibration | Can box shape route plates to a 1-line/2-line OCR? | Single unified OCR vs routed OCR |
| Plate pixel height | Is OCR resolution-limited? | Detector input size, crop upsampling, ROI cropping |
| Text length / per-position digit share / char frequency | Grammar, class imbalance of characters | Post-processing grammar, sampling of rare letters |
| State codes | Geographic coverage | Expected generalisation gaps |
| Brightness / sharpness / plate-crop sharpness by light | Night & blur sub-domains | Augmentation, separate night metrics |
| Plate centre positions | Framing bias (SLFF vs MLFF) | Crop/augmentation strategy |
| Anomaly rules + near-duplicates | Label noise, leakage | Cleaning list, trusted val split |

Anomaly rules (`anpr/eda/anomalies.py`), each with the threshold's reason in
the code: degenerate / out-of-image boxes; plates < 16 px tall (unreadable as
two-line) and < 24 px (marginal); extreme plate aspect ratios; missing text;
text failing the Indian grammar or with an unknown state code; implausible
text length; layout label vs geometry disagreement; overlapping duplicate
boxes and **class-conflicting duplicate boxes** (consensus noise in UVH-26);
tiny vehicles; unreadable / size-mismatched / very dark images;
**near-duplicate images (dHash) and whether they cross train/val (leakage)**.

## 5. Results

All numbers below come from the default run (`docker compose run --rm eda`):
UVH-26 subset of 600 train + 300 val images, plus all images of the three
plate sources. Charts are committed in [`docs/assets/eda`](assets/eda);
the sample galleries (plate crops) are generated locally only, because two of
the licences forbid redistributing derivatives.

### 5.1 Overview

| Source | Role | Images (train / val) | Plates | Two-line | With text | Vehicle boxes |
|---|---|---|---|---|---|---|
| UVH-26 (subset) | vehicles | 600 / 300 | - | - | - | 10,722 |
| Witvix trucks | plates + OCR | 376 / 94 | 589 | 404 (68.6%, annotated) | 100% | - |
| Sai Sirisha et al. | plates + OCR | 1,358 / 339 | 1,697 | 185 (10.9%, inferred/audited, upper bound) | 100% | - |
| DataCluster sample | plates + OCR | 37 / 10 | 52 | 30 (57.7%, inferred) | **48%** | - |

![splits](assets/eda/01_splits.png)

### 5.2 One-line vs two-line plates

![layout](assets/eda/05_layout.png)
![aspect ratio](assets/eda/06_aspect_ratio.png)

* Witvix carries an explicit layout label, so it calibrates the geometric
  rule: the balanced-accuracy plateau is a single threshold, **2.40**, sitting
  in a 0.05-wide gap (two-line max AR 2.37, single-line min 2.42). The rule
  is perfect on near-frontal truck photos and fragile everywhere else.
* Under yaw, apparent AR shrinks by ~cos(yaw): a single-line plate at AR 3.2
  falls below 2.40 at ~41 deg - common in MLFF side lanes.
* Audit of 96 inferred labels on the unlabelled sources: 48/48 inferred
  single-line plates were correct, but only 15/46 inferred two-line plates
  (2 unclear). Audited labels override the rule for those plates
  (`layout_source = audit`).
  To see the audited plates, run the EDA and open
  `reports/eda/figures/g7_layout_audit_two_line.png` and
  `g7_layout_audit_single_line.png`, or the *Layout audit* panels in
  `reports/eda/index.html`. Each crop is labelled `#n`, its row in
  `data_audits/layout_audit.csv`, and coloured by whether the rule agreed
  with the audit. The crops are generated locally from the downloaded data
  and not committed, for licence reasons.
* Two-line plates also differ in *where* the text breaks (`MH47A / V6753`
  vs `NL01 / AC8010`): the split point is not fixed, another reason to
  avoid a hard-coded "split the crop in half" pre-processor.

**Decision for Task 2:** a single recogniser that reads both layouts (e.g.
a CTC/attention recogniser on a near-square input, or a 2-D attention
decoder), trained with layout-balanced sampling and evaluated per layout.

### 5.3 Text, grammar and label noise

![char length](assets/eda/08_char_length.png)
![char freq](assets/eda/09_char_freq.png)
![states](assets/eda/10_states.png)

* Lengths: 10 chars 1,632 (`LLDDLLDDDD`), 9 chars 583, 8 chars 71, 7/11 chars
  19 - shorter plates come from 1-letter series and 1-digit RTO codes
  (`DL3C...`), plus a few temporary/old formats (`HP2020TR6255G`).
* Digit share per position is ~0 or ~1 everywhere except the 4th-6th
  characters (0.97 / 0.04 / 0.28), where RTO and series lengths vary - exactly where 0/O and 8/B confusions
  occur. The grammar therefore constrains OCR output strongly *except* in
  the series block.
* Character frequencies are heavily skewed: digits and state letters (M, H)
  are common; `I` (1), `O` (24), `Z` (49), `X` (68), `Q` (71), `V` (74) are rare.
  `I`/`O` are rare by design (avoided in series), which is itself a useful
  prior for the OCR decoder; the others need synthetic augmentation.
* 40 state/UT codes are present, but MH dominates (802 plates), then HR, TN,
  RJ, KL, KA, UP (~80-145 each).
* Invalid transcriptions: 71 (3.1%). Grammar-guided repair fixes 48 of them
  with 1-2 swaps (`0->O` x27, `8->B` x7, `D->0`, `1->I`, `S->5`). The rest
  are genuine non-standard plates (temporary registrations, a Devanagari-script
  plate, truncated labels) or unrecoverable typos. Every one is listed in
  `tables/anomalies.csv` with its suggested fix.
* DataCluster: the dataset card promises a transcription for every plate,
  but only 25 of 52 plates (48%) carry `number_plate_text` - a
  documentation-vs-data mismatch the EDA caught automatically.

### 5.4 Leakage

* Exact or near-exact duplicates (dHash <= 4 bits): 69 pairs, almost all in
  the web/OLX/video source - the same photo uploaded under different names,
  and consecutive video frames.
* Vehicle identity: 219 plate numbers appear in more than one image.
* Our splitter merges *video*, *pixel-duplicate cluster* and *plate number*
  into one leakage group (union-find) before the stratified hash split.
  Result: 0 leaked pairs vs 20 for a naive per-image split.

### 5.5 Resolution - the main bottleneck

![plate height](assets/eda/07_plate_height.png)
![vehicle sizes](assets/eda/03_vehicle_sizes.png)

* Plate height (px): single-line p5/p50/p95 = 14 / 38 / 180; two-line
  31 / 96 / 379. 161 plates (6.9%) are < 16 px, 367 more are < 24 px - all
  in the web/OLX/video source.
* Using HSRP geometry (65 mm characters on 120 mm / 200 mm plates), 7.1% of
  single-line and 1.3% of two-line plates have an estimated character height
  < 8 px - roughly where CRNN-style recognisers break down.
* MLFF projection (UVH-26): projecting a physical plate onto every vehicle box
  gives median plate heights of 12 px (cars), 17 px (3W), 19 px (trucks/buses)
  at 1080p; 66% of car plates would be < 16 px. City CCTV is a pessimistic
  MLFF proxy (cameras are farther away), but the direction is clear: **read
  plates from full-resolution crops, size the gantry optics for >= ~25 px
  plate height per lane, and never run OCR on a 640-px resized frame.**

### 5.6 Vehicles

![classes](assets/eda/02_vehicle_classes.png)
![density](assets/eda/04_density.png)

* 10,722 boxes, median 10 vehicles per frame (max 44): dense, heavily
  occluded traffic - MLFF-like crowding.
* 14 fine-grained classes -> 8 canonical classes. Heavy vehicles (truck 3.8%,
  bus 3.4%) are rare but toll-critical; "Others" (18 boxes) is noise-prone.
* No class-conflicting duplicate boxes were found (consensus labels are clean);
  2 images have annotated sizes different from the decoded image.
* Docs vs data: the UVH-26 report describes `images/` folders and `2-Wheeler`
  style class names; the Hub release uses `data/<shard>/` and `Two-wheeler`,
  `Three-wheeler`, `Others`. Parsers were written against the real files
  (and the taxonomy accepts both spellings).

### 5.7 Image quality, lighting, framing

![quality](assets/eda/12_image_quality.png)
![plate sharpness](assets/eda/13_plate_sharpness.png)
![positions](assets/eda/11_plate_positions.png)
![resolutions](assets/eda/14_resolutions.png)

* Night photos form their own brightness/sharpness cluster; night plate crops
  are ~45% less sharp (median Laplacian variance 1,303 vs 2,366).
* Plate centres: trucks/web photos are centred (handheld, SLFF-like); UVH-26
  is the only MLFF-like source, and it has no plates - the gap noted in
  Section 2.
* Resolutions range from 272x363 web thumbnails to 2448x3264 phone photos;
  training must resize by plate size, not by image size.

### 5.8 Anomaly summary

![anomalies](assets/eda/15_anomalies.png)

| Kind | Count | Action |
|---|---|---|
| plate_small (16-24 px) / plate_too_small (< 16 px) | 367 / 161 | keep for detection; exclude < 16 px from OCR training, report separately in eval |
| invalid_format / unknown_state_code | 69 / 2 | review queue with suggested grammar fix |
| missing_text | 27 | detection-only samples |
| near_duplicate / split_leakage | 68 / 1 | grouped split; the 1 leak is in the published UVH-26 split |
| very_dark | 34 | night slice |
| size_mismatch / unreadable_image | 4 / 1 | excluded |
| extreme_aspect_ratio, text_length_outlier, vehicle_too_small | 3 / 5 / 2 | manual check |

## 6. What I would do next (data-centric)

1. **Collect / label gantry-view plate data.** No open dataset links
   vehicle + plate + text in MLFF geometry; 1-2k labelled gantry frames
   (day + IR night) would close the biggest gap.
2. **Synthetic two-line and rare-character plates** rendered in HSRP fonts with
   perspective, blur and IR-glare augmentation, to balance layouts and the
   Q/X/Z/V tail.
3. **Pseudo-label plates on UVH-26** with the Task 2 plate detector and audit
   a sample, to get MLFF-like plate boxes.
4. **Finish the review queue**: accept/reject the 48 suggested grammar
   repairs, extend the layout audit beyond 96 plates.

## 7. Reproducing

```bash
docker compose run --rm eda                # download + EDA, writes ./reports/eda
open reports/eda/index.html                # dashboard (figures, galleries, tables)
docker compose run --rm tests              # unit tests, no data needed
# without Docker
make setup && make data && make eda
```

Knobs: `UVH_TRAIN_IMAGES`, `UVH_VAL_IMAGES` (subset sizes), `HF_TOKEN`
(optional). The EDA itself runs in ~1 min on a laptop CPU once data is cached.

