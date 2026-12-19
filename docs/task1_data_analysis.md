# Task 1 - Dataset Sourcing & Data Analysis

This document explains **which data was chosen and why**, how it is parsed into
one schema, what the EDA measures, and what the findings imply for the model
and edge design in Task 2. Numbers marked _(see report)_ come from the
generated EDA report (`reports/eda/index.html`, snapshot in
[`docs/assets/eda`](assets/eda)); every number is reproducible with
`docker compose run --rm eda`.

<!-- FINDINGS_PLACEHOLDER -->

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

<!-- RESULTS_PLACEHOLDER -->
