# Task 3 - Evaluation, Error Clustering & Qualitative Visualisation

> **Structure.** Section 0 summarises the results.
> Sections 1-2 define what is measured and why. Section 3 gives the
> numbers, stage by stage and end to end. Section 4 shows wins and failures.
> Section 5 groups the failures into clusters. Section 6 stress-tests the
> MLFF conditions the data barely covers. Section 7 turns all of it into a
> prioritised list of fixes. Every number comes from a file under
> `reports/` that one command regenerates (section 9); the tables used here
> are snapshotted in [`docs/assets/task3`](assets/task3).

## 0. Summary

**The full pipeline** (vehicle detector -> plate detector -> Fold-CTC OCR ->
grammar repair), run on the **461 labelled plates of the validation split**
(441 images, never seen in training):

| | Result |
|---|---|
| Plates read **exactly** end to end | **69.0%** (318 / 461) |
| Character error rate (CER), end to end | **7.7%** |
| Off by 1 / 2 / 3+ characters | 15.0% / 7.6% / 8.5% |
| 1-line vs 2-line plates, exact | **68.3% vs 71.2%** - two-line plates are *not* worse |
| Plates found by the detector (IoU >= 0.5) | **98.1%** |
| Reads that pass the plate-format check and sit on a real plate | **98.4%** - the check removes 94% of spurious detections |
| Reads that pass the plate-format check and are fully right | **73.8%**; **88%** if only reads with OCR confidence >= 0.95 are billed automatically (57% of plates), the rest going to review |
| Same OCR on hand-labelled boxes (for comparison) | 71.5% - detection costs 2.5 points |

**Key findings:**

1. **The vehicle gate loses a quarter of the plates on near-field images.**
   As designed for MLFF, the plate detector only looked inside detected
   vehicles. On close-up photos the vehicle detector (trained on CCTV)
   often misses the vehicle, and its plate is lost: 71% of plates found,
   49% read. Also running the plate detector on the whole frame fixes this:
   **98% found, 69% read**. On highway video it costs nothing (recall 62% -> 64%).
   This is now the pipeline default (`whole_frame=True`), for both camera
   types.
2. **The OCR, not detection, is now the bottleneck.** Detector boxes lose
   only 2.5 points against perfect hand-labelled boxes (69.0% vs 71.5%).
   Of the 143 failures, 102 are wrong even on the hand-labelled crop.
3. **Most errors are ones the plate grammar cannot catch.** The two largest
   failure clusters are reads with several mixed errors on worn, painted or
   blurred plates (41%) and one or two digit-for-digit or letter-for-letter
   swaps such as 5<->6, 8<->9, N<->H (36%). Such a wrong read is often
   still a valid plate. The classic look-alike pairs (0/O, 8/B), which
   grammar repair handles, are only 16% of character substitutions.
4. **Two-line plates are read in the right order.** Not one read swapped
   the two lines. Of the 5 line-level failures, one is a detector box that
   covered only the top line; in the other four one line was unreadable
   (worn, painted or blurred).
5. **MLFF limits, measured by simulation:** the OCR needs plates **>= 20 px
   tall** (two-line plates collapse below that). At 100 km/h it needs an
   exposure of **<= 0.5 ms**: at 1 ms, exact match halves. These are camera
   requirements, not model settings.
6. **Single-frame reads are not yet billing-grade.** The plate-format check
   is an excellent filter for spurious detections, but a quarter of the reads
   that pass it still have a wrong character. Billing automatically only
   above an OCR confidence of 0.95 gives 88% precision for 57% of plates;
   multi-frame voting is the main lever (section 3.4).

---

## 1. Evaluation protocol

| Aspect | Approach |
|---|---|
| Which data? | The validation split of the three plate sources from Task 1: 441 images, 467 plates, 461 with a transcription. The split is grouped by video, near-duplicate image and plate number, so no validation plate or photo was seen in training |
| Which code? | Exactly what would be deployed: [`AnprPipeline`](../anpr/models/pipeline.py) with the default checkpoints (vehicle YOLO11n, plate YOLO11n v2, Fold-CTC OCR) and grammar repair. The evaluation calls the pipeline on whole images, as a camera would |
| How are predictions matched to labels? | Greedy one-to-one, highest IoU first, a match needs IoU >= 0.5 ([`greedy_match`](../anpr/eval/e2e.py)) |
| What if a plate is missed? | It counts as an empty read: exact match fails and every character counts as an error. End-to-end numbers therefore include detection misses, as a toll system would feel them |
| What about MLFF? | No open dataset has plate *text* on gantry-style video. MLFF is covered by (a) detection on held-out highway video (Task 1, section 8.2) and (b) controlled stress tests of the OCR (section 6) |

Two pipeline modes are compared throughout:

* **vehicle-gated** (the Task 2 MLFF design): the plate detector runs only
  on vehicle crops, plus the whole frame when no vehicle is found at all;
* **whole-frame added**: the plate detector also runs once on the whole
  frame; all candidates are merged by NMS. Unless stated, results are for
  this mode.

## 2. Metrics

| Stage | Metric | Definition | Rationale |
|---|---|---|---|
| Detection | **mAP50** | area under the precision-recall curve, a box is correct at IoU >= 0.5, averaged over classes | standard and comparable with published detectors; independent of the confidence threshold, which deployment tunes later |
| Detection | **mAP50-95** | mAP averaged over IoU 0.50 ... 0.95 | rewards tight boxes, which matter because a clipped box cuts characters off |
| Detection | **Precision / Recall** at the deployed threshold (0.25) | share of predicted boxes that are right / share of labelled objects found | a missed plate is a lost toll (recall); a false plate is a wrong bill (precision). mAP hides the operating point |
| OCR | **Exact match** | the whole plate string is right | the only thing a toll system can bill on |
| OCR | **CER** | edit distance / reference length, over all plates | smooth: shows *how* wrong reads are, which exact match hides |
| OCR | **Off-by-1 / off-by-2 / 3+** | share of plates at edit distance 1, 2, 3+ | off-by-1 is what multi-frame voting can still rescue; 3+ usually means a wrong crop or a layout failure |
| OCR | **1-line vs 2-line** | every metric split by layout | the central design risk of Task 2: one model for both layouts |
| End to end | **Funnel** | labelled -> vehicle found -> plate detected -> read exactly | shows at which stage each plate is lost |
| End to end | **Box precision of format-valid reads** | of the reads that pass the Indian plate-format check, the share that sit on a labelled plate (IoU >= 0.5), right text or not | measures how well the format check filters spurious detections (truck lettering, partial boxes) |
| End to end | **Text precision of format-valid reads**, by OCR confidence | of the format-valid reads billed at a given OCR-confidence threshold, the share whose whole text is right | the "wrong bill" rate, and how a confidence threshold trades automatic billing against manual review |

All OCR metrics are reported after grammar repair (raw numbers are in the
tables). Slices by source, day/night and plate height are in
[`docs/assets/task3/e2e`](assets/task3/e2e).

## 3. Quantitative results

### 3.1 Detector results

| Detector | Validation data | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|---|
| Vehicle, 8 classes | 300 UVH-26 CCTV frames | 0.495 | 0.365 | 0.630 | 0.477 |
| Plate (v2) | 300 images, plate sources | 0.978 | 0.766 | 0.930 | 0.936 |
| Plate (v2), full cascade | 50 frames of held-out highway video (84 plates) | - | - | - | 0.63 at IoU 0.5, 0.82 at 0.3 |

The vehicle detector is weakest on the rare, toll-critical classes (truck
AP50 0.36, bus 0.46; car 0.84). Task 2 (section 6.3) covers why: it had
not converged on the CPU budget.

### 3.2 End-to-end funnel

![funnel](assets/task3/funnel.png)

| Mode | Plate found (IoU >= 0.5) | Read exactly | CER | Off by 1 | Format-valid false reads | CPU s / image |
|---|---|---|---|---|---|---|
| vehicle-gated | 70.7% | 48.8% | 33.7% | 11.1% | 7 | 0.16 |
| **whole-frame added** | **98.1%** | **69.0%** | **7.7%** | 15.0% | 7 | 0.19 |
| whole-frame + containment NMS | 97.4% | 68.5% | 8.2% | 15.0% | **2** | 0.24 |

**Funnel analysis.** In the vehicle-gated mode, 117 of 461 plates sit
on a vehicle the vehicle detector did not find. These are close-up truck
and car photos, unlike the CCTV frames it was trained on. Because the
detector found *some other* vehicle in the frame, the whole-frame fallback
never ran, and those plates were never looked for. Adding one whole-frame
plate pass recovers almost all of them.

**Does the fix hurt MLFF?** No. On the held-out highway video
([`highway_modes.json`](assets/task3/e2e/highway_modes.json)):

| Highway video, 84 plates | Recall @IoU 0.5 | Recall @IoU 0.3 |
|---|---|---|
| plate detector on the whole frame only, 512 px | 22.6% | 25.0% |
| plate detector on the whole frame only, 1280 px | 38.1% | 65.5% |
| vehicle-gated cascade | 61.9% | 82.1% |
| **cascade + whole-frame pass** | **64.3%** | **83.3%** |

The table confirms both halves of the Task 2 design. On highway video the
vehicle crops are essential: whole-frame detection alone finds 23-38% of the
plates. The extra whole-frame pass adds a little more and costs one plate
detection per frame (~2 ms INT8 on Orin NX, Task 2 section 7.2). It can be
switched off per camera if the GPU budget is tight.

### 3.3 End-to-end OCR results

| | n | Exact | CER | Off by 1 | Off by 2 | Off by 3+ |
|---|---|---|---|---|---|---|
| **All plates, end to end** | 461 | **69.0%** | 7.7% | 15.0% | 7.6% | 8.5% |
| Single-line | 357 | 68.3% | 7.8% | 15.1% | 8.1% | 8.4% |
| **Two-line** | 104 | **71.2%** | 7.3% | 14.4% | 5.8% | 8.7% |
| Witvix trucks (day / night) | 70 / 50 | 72.9% / 70.0% | 6.8% / 9.5% | | | |
| Web, OLX and video frames (Sai Sirisha) | 338 | 67.8% | 7.7% | | | |
| Plates < 16 px / 16-24 / 24-40 / 40-80 / >= 80 px | 54 / 89 / 90 / 115 / 113 | 64.8 / 74.2 / 64.4 / 62.6 / 77.0% | | | | |
| "Clean standard" plates: format-valid reference, >= 24 px, not blurred | 242 | 74.0% | | | | |
| *For comparison: OCR on hand-labelled boxes* | 460 | 71.5% | 5.9% | 16.1% | 5.9% | 6.5% |

**Interpretation.**

* **Detection costs only 2.5 points.** On 36 plates the detector's box
  turns a correct read into a wrong one, and on 25 plates the detector's box
  turns a wrong read into a correct one; net -11 plates. Most of the
  remaining gap to a perfect system is the OCR itself.
* **Two-line plates hold up.** The Fold-CTC design goal from Task 2 holds
  end to end: two-line plates are read as well as single-line ones.
* **Night is barely worse** on the truck images (70.0% vs 72.9%); their
  flash-lit night shots are sharp. The real problem is blur, not darkness
  (section 5.3).
* **Plate height in real data is not the problem it is in MLFF.** Small
  plates in this validation set are sharp web photos, and the OCR was
  trained with low-resolution augmentation. Section 6 measures the real
  resolution limit under controlled conditions.
* **8 "failures" are wrong labels.** On those plates the model's read is
  right and the reference breaks the plate format (cluster `label_noise`,
  section 5). Corrected, end-to-end exact match is 70.7%.

### 3.4 False reads and billing precision

A toll system bills only reads that pass the Indian plate-format check. Two
different questions follow, and they have very different answers.

**Spurious detections: filtered.** The detector
produced 109 plate boxes that match no labelled plate: mostly real but
unlabelled plates (second plates on trucks, cars in the background), painted
lettering on truck bodies, and single lines of two-line plates boxed on their
own. Only 7 of the 109 read as a valid plate, so the check removes 94% of
them: **98.4%** of format-valid reads sit on a real plate.

**Text accuracy: 73.8%.** Of
431 format-valid reads, 318 are exactly right. Many errors are digit-for-digit
swaps (section 5.2) that still form a valid plate, so the format check cannot
catch them. The check does catch the clearly broken reads: the 29 reads that
fail it are all wrong (0 exact), and they are rightly withheld.

**Operating point.** The OCR's confidence separates right from wrong
reads well enough to set a billing threshold
([`billing.csv`](assets/task3/e2e/whole/billing.csv)):

| Min. OCR confidence | Reads billed | Correct | Text precision | Plates billed correctly (of 461) |
|---|---|---|---|---|
| 0 (any format-valid read) | 424 | 318 | 73.8% | 69.0% |
| 0.90 | 383 | 313 | 80.3% | 67.9% |
| **0.95** | **290** | **262** | **88.2%** | **56.8%** |
| 0.98 | 166 | 154 | 89.0% | 33.4% |

(The 7 format-valid false reads are counted as wrong at every threshold, so
precision is a lower bound.) A single-frame read is therefore not yet
billing-grade on its own: at a 0.95 threshold, 57% of plates are billed
automatically with 88% precision, and the rest go to manual review. Reading
each vehicle over several frames and voting (section 7, fix 2) is the main
lever for both numbers.

**Containment NMS.** Ordinary NMS keeps a box that covers only one line of
a two-line plate, because its IoU with the full box is low. Suppressing boxes
that lie >= 70% inside a stronger box removes 23 false reads and cuts
format-valid false reads from 7 to 2 (box precision 99.5%). It loses 2
correct reads where the partial box had won. For billing, fewer spurious
reads usually outweigh two extra manual reviews. It is an option (`nms_containment=0.7`),
off by default until multi-frame voting is in place.

## 4. Qualitative results

### 4.1 Wins

![wins](assets/task3/wins.png)

Strong cases cover what the data asks for: a two-line truck plate at night
with headlight glare, a two-line plate on a decorated truck, a single-line
truck plate, a video frame, a web photo, and a plate under 20 px tall.

### 4.2 Failures by cluster

![failures](assets/task3/failures.png)

What the pictures show, row by row:

* **missed plate** - all three are hand-painted or low-contrast truck plates:
  hand-painted characters, common on Indian trucks and a known hard case.
* **label noise** - the model is right ("DN09D1438" is on the plate); the
  reference dropped or changed a character.
* **two-line mapping** - left: the detector boxed only the top line, so the
  OCR read "AR11" correctly but nothing else. Middle: the detector produced
  separate boxes for the two lines of a worn plate. Right: an angled
  single-line plate that the aspect-ratio rule had labelled two-line (Task 1,
  Finding 1), read wrong at the start. No read swapped the lines.
* **edge truncation** - the detector's box is narrower than the plate and
  cuts off the last or first characters.
* **confusable chars** - Q read as O on clear plates: Q is one of the rarest
  characters in the training data.
* **same-class swap** - 9 for 4, 4 for 1 on worn, dirty or stylised truck
  plates.
* **multi error** - decorated, painted, or very blurred plates.

## 5. Failure clustering

### 5.1 Method

[`anpr/eval/failures.py`](../anpr/eval/failures.py) describes each of the
143 failed plates on two independent axes, using measurements only:

* **What went wrong: one cluster per plate.** The first rule that holds, in
  pipeline order (a missed plate is a detection failure, whatever else is
  true of it). The rules use the box overlap, the character-level edit script
  between read and reference, and the plate grammar.
* **Under which conditions: flags.** Small (< 24 px), blurred (sharpness, the
  variance of the Laplacian, in the lowest 20% of validation plates) and
  night/glare (night image or >= 5% saturated pixels).

Each failure is also attributed to a **stage**. *Detection* means no box
with IoU >= 0.5. *Crop* means the OCR reads the hand-labelled box correctly
but not the detector's box. *OCR* means the OCR fails on the hand-labelled
box too.

### 5.2 Clusters

| Cluster | Rule | Plates | Share of failures | Exact-match headroom | Stage: detection / crop / OCR |
|---|---|---|---|---|---|
| missed_plate | no box overlaps the plate (IoU < 0.3) | 8 | 5.6% | 1.7 pt | 8 / 0 / 0 |
| loose_box | best overlap 0.3-0.5 | 0 | 0% | - | - |
| label_noise | the reference breaks the plate grammar, the read does not | 8 | 5.6% | 1.7 pt | 0 / 0 / 8 |
| two_line_mapping | lines swapped, one line dropped, or one line wrong while the other is right | 5 | 3.5% | 1.1 pt | 0 / 1 / 4 |
| edge_truncation | only the first / last characters missing | 4 | 2.8% | 0.9 pt | 0 / 3 / 1 |
| repeated_char_collapse | a doubled character read once ("11" -> "1") | 2 | 1.4% | 0.4 pt | 0 / 1 / 1 |
| confusable_chars | only letter/digit look-alike swaps (0/O/D/Q, 8/B, 1/I, 5/S, 2/Z, 6/G, 7/T, 4/A) | 6 | 4.2% | 1.3 pt | 0 / 1 / 5 |
| **same_class_swap** | 1-2 swaps of digit for digit or letter for letter | **51** | **35.7%** | **11.1 pt** | 0 / 15 / 36 |
| **multi_error** | anything else (3+ mixed errors) | **59** | **41.3%** | **12.8 pt** | 0 / 12 / 47 |

*Headroom* = how much end-to-end exact match would rise if that cluster
were fixed completely. Full table:
[`clusters.csv`](assets/task3/failures/clusters.csv); every failure with its
cluster: [`failures.csv`](assets/task3/failures/failures.csv).

**Line-level two-line errors:** 4 "one line garbled", 1 "line dropped",
**0 line swaps**. Fold-CTC never read the bottom line first.

### 5.3 Failure conditions

![conditions](assets/task3/conditions.png)

* **Blur is the condition that matters:** 48% of blurred plates fail versus
  27% of the rest. Among the two big clusters, 19 of 51 same-class swaps and
  17 of 59 multi-error reads are on blurred plates.
* **A wrong reference always "fails"** (12 of 12): every metric here is a
  floor, because label noise is counted against the model.
* **Small, night and two-line plates are *not* worse in this data**
  (29-30% vs 31-32%). They were covered by augmentation and by the
  two-row design. Section 6 shows where small size *does* break the OCR.

### 5.4 Character confusions

![char confusions](assets/task3/char_confusions.png)

Over the 135 detected failures: 195 substitutions, 54 lost characters and
19 extra characters ([`char_confusions.csv`](assets/task3/failures/char_confusions.csv)).

* **The single most common error is a lost "1"** (15 times). It happens
  mostly in "11" pairs or next to wide digits ("5514" -> "554"). CTC needs a
  blank step between two equal characters, and a narrow "1" gets few of the
  36 columns.
* **Digit-for-digit swaps dominate** (83 of 195 substitutions: 6->8, 5->9,
  5->6, 5->7, 3->5), then letter-for-letter (74). These are the stroke
  patterns of worn or stylised digits, and the grammar cannot catch them.
* **Classic look-alikes are only 16%** of substitutions (32 of 195), led by
  Q->O. Grammar repair already fixes the letter-digit ones in places where
  the format decides; Q vs O are both letters, so it cannot.

## 6. MLFF stress tests

The validation data has few tiny, motion-blurred, angled or occluded
plates. [`anpr/eval/stress.py`](../anpr/eval/stress.py) therefore takes the
228 validation plates that are clean (>= 40 px tall) and degrades them one
condition at a time, at increasing strength, then scores the same OCR.

![stress](assets/task3/stress.png)

| Condition | Robust range | Failure point | Implication |
|---|---|---|---|
| **Resolution** | >= 20 px tall: 61-65% (vs 71% clean); two-line 53-58% | 16 px: 44%; 12 px (a typical MLFF car plate): 28%. Two-line plates: 22% at 16 px, 3% at 12 px | **Plates must be >= 20 px tall** at the sensor. On a 1080p MLFF camera that means more pixels per lane (a narrower field of view, or 4K) |
| **Motion blur** (100 km/h) | 3% of plate width (0.5 ms exposure): 68% | 6% (1.1 ms): 34%; 11% (2 ms): 0% | **Exposure <= 0.5 ms**, i.e. a global-shutter camera with IR flash; the OCR's blur augmentation is also too weak |
| **View angle** (yaw) | up to 30 degrees: 58-70% | 45 degrees: 16% | side-lane cameras must keep plates within ~30 degrees |
| **Occlusion** (from the left) | up to 10% of width hidden: 70% | 20%: 27%; 30%: 3% | the state code is on the left, so an occluded left edge breaks the read; multi-frame voting across a track is the defence |

Two-line plates tolerate blur and occlusion *better* than single-line ones
(their characters are wider and a left-side occlusion hides fewer of them),
but they collapse first when resolution drops: each line is only half the
plate height.

## 7. Prioritised fixes

| # | Failure mode (evidence) | Data-centric fix | Architectural fix | Verification |
|---|---|---|---|---|
| 1 | **Vehicle gate drops plates** when the vehicle detector misses the vehicle (117 plates, 3.2) | close-up vehicle images in the vehicle detector's training data | **done**: whole-frame plate pass (`whole_frame=True`): 49% -> 69% exact, no cost on highway | funnel, 3.2 |
| 2 | **Same-class swaps and blur** (51 + 59 plates; blur doubles the failure rate, 5.3) | more real plates of worn / stylised truck fonts; stronger motion-blur augmentation (the current one is weaker than 1 ms at 100 km/h, section 6) | **multi-frame voting per vehicle track** - character-wise majority over 3-5 reads, weighted by OCR confidence; 15% of plates are off by one character | e2e on video sequences; off-by-1 share should fall |
| 3 | **Lost "1" in doubled characters** (15 deletions, 5.4) | synthetic plates rich in "11", "111", "1" next to wide digits | wider OCR input (48x192 -> 48 CTC steps per row) so a narrow "1" and its blank get more columns | char confusion table: "1 -> missing" count |
| 4 | **Partial plate boxes** - one line of a two-line plate, a narrow box that cuts characters (5 two-line + 4 truncation failures, 23 partial false reads) | train the plate detector with labels that always cover the whole plate; add hard examples of two-line plates | containment NMS (**done**, optional: format-valid false reads 7 -> 2); pad detected boxes a little more before the OCR (training already jitters boxes outward by up to 10%) | clusters `two_line_mapping`, `edge_truncation` |
| 5 | **Hand-painted plates missed** (all 3 missed-plate examples) | collect painted truck / auto plates; the synthetic `painted` style exists (Task 2, 4.1.1) and can be used for the *detector* | - | detector recall on a painted-plate slice |
| 6 | **Rare characters** (Q -> O is the top look-alike) | class-balanced synthetic characters (Q, X, Z, V) | a "Q vs O" check by position is not possible (both are letters), so it needs data | Q recall in the confusion table |
| 7 | **Label noise** (8 plates where the model is right; 71 invalid labels in Task 1) | send the review queue from Task 1 for correction; report metrics on corrected labels | - | exact match on corrected labels (70.7% today) |
| 8 | **MLFF resolution and blur limits** (section 6) | - | camera spec: plate >= 20 px, exposure <= 0.5 ms, IR flash; plate detector at higher input size for distant vehicles | stress curves; highway recall by plate height |

**Recommended order:** 2 (multi-frame voting) has the largest headroom
(off-by-1 alone is 15% of plates) and needs no new data. 3 and 4 are cheap
code and training changes. 5 and 6 need data, and 8 needs the camera to
be specified with the numbers above.

**Until multi-frame voting exists**, the safe operating point is to bill
automatically only format-valid reads with OCR confidence >= 0.95 (88%
precision, 57% of plates; section 3.4) and to send every other read, and
every vehicle without a valid plate, to manual review.

## 8. Evaluation limits

* **No end-to-end MLFF text.** The highway video has plate boxes but no
  text, so MLFF OCR is measured only by simulation (section 6). Simulation
  isolates causes but is not real footage.
* **Small validation slices.** Night (50 plates), two-wheeler (6) and
  DataCluster (3) results have wide confidence intervals; a difference of
  5 points on 100 plates is within noise.
* **References contain errors.** At least 8 failures are label errors, so
  every OCR number is a slight underestimate.
* **One frame per vehicle.** Without tracking, every plate gets one read;
  a deployed system gets several and votes.
* **Far from a production target.** NHAI / IHMCL MLFF tenders ask for
  reading accuracy up to 99.5% on standard plates visible to the eye. The
  closest slice here, 242 "clean standard" plates, reaches 74.0% from a
  single frame. The tender figure comes from dedicated cameras and several
  frames per vehicle, but the OCR remains the gap to close (README,
  "Results against production targets").

## 9. Reproduction

One command, with zero setup, from a clean checkout (downloads the data,
builds the EDA tables, runs everything below and renders the figures into
`reports/`; reproduces 318 / 461 exactly):

```bash
docker compose run --rm evaluate          # or, without Docker: bash scripts/run_evaluation.sh
```

Step by step:

```bash
python -m anpr.eval.e2e --no-whole-frame --out reports/e2e/gated    # vehicle-gated cascade
python -m anpr.eval.e2e --out reports/e2e/whole                      # + whole-frame plate pass (default)
python -m anpr.eval.e2e --nms-containment 0.7 --out reports/e2e/whole_contain
python -m anpr.eval.failures --e2e reports/e2e/whole --out reports/failures
python -m anpr.eval.stress --out reports/stress
python -m anpr.eval.plate_eval --checkpoint v2=checkpoints/plate_yolo11n_512_v2_best.pt --out reports/plate_eval
python scripts/make_task3_figures.py                                  # all figures in docs/assets/task3
```

About 10 minutes on a 2-core CPU. Code:
[`anpr/eval/e2e.py`](../anpr/eval/e2e.py) (end-to-end runner and matching),
[`anpr/eval/failures.py`](../anpr/eval/failures.py) (clustering),
[`anpr/eval/stress.py`](../anpr/eval/stress.py) (stress tests),
[`anpr/eval/metrics.py`](../anpr/eval/metrics.py) (exact match, CER, edit
script), tested in [`tests/test_eval_task3.py`](../tests/test_eval_task3.py).
