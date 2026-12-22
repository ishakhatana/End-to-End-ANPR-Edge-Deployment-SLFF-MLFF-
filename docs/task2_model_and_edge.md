# Task 2 - Model Selection, Training & Edge Optimisation (NVIDIA Orin NX 16 GB)

**Summary.**

* **Pipeline:** a three-stage cascade. Vehicles are detected at 640 px. Plates
  are then detected on full-resolution vehicle crops. A layout-agnostic,
  conv-only **Fold-CTC OCR** reads 1-line and 2-line plates with one model,
  followed by Indian-grammar repair.
* **Trained on CPU** on scoped subsets, with checkpoints in
  [`checkpoints/`](../checkpoints) and logs/curves in
  [`docs/assets/task2`](assets/task2):
  * **OCR:** 71.5% exact, 5.9% CER;
    1-line 72.5%, 2-line
    68.3%. Converged.
  * **Plate detector:** v1 mAP50 0.986 on its own val, but only 31% recall
    on unseen highway video. **v2** adds two CC0 detector-only sources:
    own val 0.978, close-ups 0.987, highway recall **63%** (section 4.2).
  * **Vehicle detector:** mAP50 0.495. Still improving, and the
    stage that needs a GPU run.
* **Orin NX 16 GB plan:** INT8 detectors on the GPU and the FP16 OCR on the
  DLA. The estimate is about 5 ms of GPU per frame, i.e. roughly 6-8 lane
  cameras at 25 fps per module. The binding limits are NVDEC and the
  vehicle stage, not the 16 GB of memory.
* **ONNX:** all three models are exported. The OCR export is checked for
  numerical parity with PyTorch (max |diff| 2e-5, argmax agreement 100%).

## 1. Requirements derived from the data (Task 1)

| EDA finding | Requirement on the architecture |
|---|---|
| MLFF plates are ~12-20 px tall at 1080p (projected on UVH-26 vehicles) | Plates must be found and read at **full sensor resolution**; no stage may downscale the region that contains the plate |
| Box aspect ratio is not a reliable 1-line / 2-line signal in the wild (2-line precision 15/46) | **One OCR model for both layouts**; no geometry-based router |
| 0/O/D/Q and 8/B confusions dominate label noise | OCR output goes through the **Indian grammar repair**; metrics reported raw and repaired |
| Night is a separate domain; heavy vehicles are rare | Photometric/blur augmentation; per-class and per-light reporting; class-balanced sampling |
| Several plates/vehicles per frame (median 10 vehicles in CCTV) | Per-plate cost must be tiny and **batchable** |
| Multiple cameras per Orin NX | Detector at modest input size, INT8-friendly ops, hardware video decode |

## 2. Candidate pipelines

| Option | How it works | Pros | Cons | Verdict |
|---|---|---|---|---|
| A. Single detector (vehicles + plates) on the full frame | one YOLO at ~1280 px with plate as an extra class | one engine, simplest graph | 1080p -> 1280-px input keeps a 12 px plate at ~8 px: below the detectable size; high-res input costs ~4x of a 640 model on every frame | rejected |
| B. Plate detector on the full frame, no vehicle stage | YOLO for plates only, high res | fewer stages | same resolution problem; loses vehicle class (toll category) and vehicle-plate association (needed against plate evasion / "ghost" vehicles) | rejected |
| **C. Cascade: vehicles (low res) -> plates on full-res vehicle crops -> OCR** | vehicle YOLO at 640; crop each vehicle from the **original** frame; plate YOLO on the crop; OCR on the plate crop | plate seen at native resolution; vehicle class for tolling; plate-to-vehicle link; plate stage only runs on vehicles in the trigger zone | 3 engines, variable work per frame | **selected** |
| D. End-to-end detector + recogniser (e.g. single network with an OCR head) | joint training | lowest latency on paper | needs joint labels we do not have (no open dataset links vehicle + plate + text in gantry frames); harder to debug | future work |

### OCR candidates

| Recogniser | 2-line handling | Edge (TensorRT / DLA / INT8) | Verdict |
|---|---|---|---|
| LPRNet | none (1-line) - needs a split-and-concatenate pre-processor driven by layout, which the EDA shows is unreliable | very fast, conv-only | rejected |
| CRNN (CNN + BiLSTM + CTC) | collapses height to 1 row -> 2-line plates fail without a split step | LSTM runs on GPU only (not DLA), sequential, harder to quantise | rejected |
| Attention / transformer (PARSeq, TrOCR) | native (2-D attention) | heavy (tens of M params), autoregressive decode, INT8 fragile | best accuracy, kept as the upgrade path if budget allows |
| **Fold-CTC (ours)** | the CNN keeps **2 feature rows**; rows are unfolded top-then-bottom into one CTC sequence, so a two-line plate is read line 1 then line 2; for single-line plates the network learns to emit on one row | conv + BN + ReLU + pooling only: every layer is DLA-eligible, deterministic latency, clean INT8 | **selected** |

## 3. Selected pipeline

```mermaid
flowchart LR
  CAM[Camera H.265 1080p] --> DEC[NVDEC decode]
  DEC --> VD["Vehicle detector<br/>YOLO11n @640, INT8, GPU"]
  VD --> TRK[Tracker]
  TRK -->|vehicle in trigger zone,<br/>no confident read yet| CROP[Full-res vehicle crop]
  CROP --> PD["Plate detector<br/>YOLO11n @512, INT8, GPU"]
  PD --> OCR["Fold-CTC OCR 48x144<br/>FP16, DLA"]
  OCR --> PP["CTC decode -> grammar repair<br/>-> per-track vote"]
  PP --> OUT[Toll event: plate, class, confidence]
```

```
 camera (H.265, 1080p)                       NVDEC (hardware decode)
        |
        v
 [1] Vehicle detector  YOLO11n, 640 px, 8 Indian classes   -> vehicle boxes + toll class
        |  tracker (IOU / ByteTrack-style) - plates are read once per track, best frames only
        v
 [2] Full-resolution vehicle crop (+5% pad) from the decoded frame
        |
        v
 [3] Plate detector    YOLO11n, 512 px, 1 class, batched over vehicles
        |
        v
 [4] Plate crop -> 48x144 -> Fold-CTC OCR (~0.9 M params), batched over plates
        |
        v
 [5] CTC greedy decode -> Indian grammar repair -> per-track multi-frame voting
```

Implementation: [`anpr/models/pipeline.py`](../anpr/models/pipeline.py)
(reference cascade, used by the Task 3 evaluation),
[`anpr/models/ocr.py`](../anpr/models/ocr.py) (OCR),
[`anpr/models/export.py`](../anpr/models/export.py) (ONNX export + parity
check), [`anpr/train/`](../anpr/train) (data export, augmentation, synthetic
plates, trainers).

### Why YOLO11n for both detectors

* Smallest current Ultralytics model; anchor-free head; clean TensorRT export.
* On Orin NX 16 GB, Ultralytics' own TensorRT benchmarks put YOLOv8s at
  640 px at 7.9 ms (FP16) / 5.5 ms (INT8) per image, and YOLO11n is ~3x
  fewer FLOPs than v8s - so the vehicle stage costs a few ms per frame.
* Licence note: Ultralytics is AGPL-3.0. For a commercial toll product the
  same cascade would use an Apache-2.0 detector (e.g. RT-DETR-R18 or
  DAMO-YOLO) - the pipeline code is detector-agnostic.

## 4. Training & validation pipeline

Everything is driven by YAML configs in [`configs/`](../configs) and
reproducible from a clean checkout with `bash scripts/train_all.sh`.

| Piece | Where | What it guarantees |
|---|---|---|
| Records, splits | `anpr.data.registry.load_all` | the same leakage-grouped, stratified train/val split as the EDA (video, duplicate and plate-identity groups) for every model |
| Detector data | `anpr.train.yolo_export` | YOLO folders built by **symlink** from the unified records; boxes clipped, degenerate boxes counted; stable-hash subsets for CPU-scoped runs |
| OCR data | `anpr.train.ocr_data` | one-off plate-crop cache with 15% context (an epoch reads small PNGs, not 3-12 MP JPEGs); layout-balanced sampler (two-line x2) |
| Augmentation | `anpr.train.augment` | each transform tied to an EDA finding: outward box jitter (detector boxes), yaw/perspective (MLFF side lanes), 10-24 px down-up sampling (MLFF resolution), motion blur, night photometrics |
| Synthetic plates | `anpr.train.synth` | grammar-valid 1- and 2-line plates (50/50), uniform characters incl. the Q/X/Z/V tail, 5 colour schemes |
| Trainers | `anpr.train.train_ocr`, `anpr.train.train_detector` | seeded (Python/NumPy/Torch, deterministic cuDNN), `meta.json` with config + git commit + environment, per-epoch `metrics.csv`, `best.pt`/`last.pt`, curves |
| Export | `anpr.models.export` | ONNX opset 17, **numerical parity check vs PyTorch** before an export is accepted |

**Compute scope.** All runs below were trained in a 2-core CPU workspace with
no GPU, so each model is trained **to convergence on a well-scoped subset**
(as the brief allows). The configs state the CPU-scoped values and the
one-line overrides for a full GPU run.

### 4.1 OCR - Fold-CTC recogniser

* Data: 1,849 real train crops / 460 val crops (all plate sources, grouped
  split) + 5,000 freshly rendered synthetic plates per epoch for the first
  14 epochs, then 26 epochs of real-only fine-tuning.
* Optimiser: AdamW, one-cycle LR (max 1e-3), batch 32, CTC loss; model
  selection on validation exact match (after grammar repair).
* The first attempt (plain CNN, from scratch, real data only) sat on the CTC
  plateau - predicting the label prior ("MH0...") - for 20 epochs. Two changes
  fixed it: an ImageNet-initialised ResNet-18 stem and synthetic
  pre-training. With both, the plateau ends at epoch 3.

Results (best epoch 37 of 40, 460 validation crops, grouped split):

| Metric | Raw CTC | + grammar repair |
|---|---|---|
| Exact match | 71.3% | **71.5%** |
| CER | 5.9% | 5.9% |
| Edit distance 1 / 2 / 3+ | 15.9% / 6.7% / 6.1% | 16.1% / 5.9% / 6.5% |
| Exact, single-line / two-line | | 72.5% / 68.3% |
| Exact, Witvix trucks / web+OLX+video / DataCluster | | 75.0% / 70.3% / 66.7% (n=3) |

![OCR curves](assets/task2/ocr_curves.png)

* **Converged.** Validation loss and exact match flatten after ~epoch 25.
  The visible step at epoch 15 is the switch from synthetic+real to real-only.
  There is no train/val gap (CTC loss 0.26 train vs 0.25 val), so the model is
  capacity- and data-limited, not over-fitting.
* **One model reads both layouts.** Two-line exact match is only ~4 pt
  behind single-line, with no layout router.
* **Grammar repair adds little here (+0.2 pt).** Some reference labels
  themselves contain the 0/O and 8/B confusions (Task 1), and the model
  learns them. Repair matters more on cleaner labels and in deployment.
  Task 3 splits these error sources apart.
* 16% of reads are off by exactly one character. That is the share that
  per-track multi-frame voting can recover in deployment.
* The 11 validation labels that fail the Indian grammar get 0% exact by
  construction (the model is forced towards valid plates). 73% exact on
  grammar-valid labels.

#### 4.1.1 Experiment: synthetic two-wheeler, auto and hand-painted plates

Task 1 (section 8.1) found that two-wheeler plates are 1% of the real data
and auto plates are absent. The synthetic generator got three new styles,
drawn character by character with style-specific geometry
(`anpr/train/synth.py`): **two-wheeler** (small, tightly stacked),
**auto** (yellow commercial, bold, stacked) and **painted** (letters painted
on a coloured body, no border, uneven size and spacing). The retrain
(`configs/ocr_fold_ctc_styles.yaml`) is identical to the baseline except the
synthetic mix: car 40%, two-wheeler 25%, auto 15%, painted 20%.

| Val slice (460 crops) | Baseline | Styles | Paired test (plates right in one model only) |
|---|---|---|---|
| All | **71.5%** | 68.7% | baseline-only 35, styles-only 22, p = 0.11 |
| Single-line (356) | **72.5%** | 67.7% | 31 vs 14, **p = 0.016** |
| Two-line (104) | 68.3% | **72.1%** | 4 vs 8, p = 0.39 |
| Two-wheeler (6) | 1/6 | 2/6 | too few to test |
| Heavy (160) / car (279) | 75.6% / 71.3% | 73.8% / 67.7% | |

(`python -m anpr.eval.ocr_eval`, tables in [`docs/assets/task2/ocr_eval`](assets/task2/ocr_eval).)

**Verdict: not adopted.** The styles help two-line plates a little, but
single-line accuracy drops significantly: 60% of the synthetic budget moved
away from the car-style plates that make up most of the real data. The
two-wheeler gain is 1 plate out of 6, which proves nothing. Without real
two-wheeler plates with text, there is no way to show the styles help
where they are meant to. The baseline stays the default; the styles remain
available through `synthetic.style_p` for when such data exists.

### 4.2 Plate detector - YOLO11n, 1 class

* Data: 800 train / 300 val images (stable-hash subset of the grouped
  split; all three plate sources), 512 px, 15 epochs, AdamW, cosine LR, no
  horizontal flip (mirrored text is not a plate). COCO-initialised.
* **Validation: mAP50 0.986, mAP50-95 0.771, precision
  0.962, recall 0.929** (326 plates).
* Converged: mAP50 rises 0.78 -> 0.93 by epoch 4 and holds 0.96-0.99 over
  the last five epochs; the losses are still slowly falling, so a full-data
  GPU run should mainly improve box tightness (mAP50-95).

![plate training](assets/task2/plate_results.svg)

**v2 - after an out-of-distribution test (Task 1, section 8.2).** On unseen
1080p highway video, v1 found only 31% of plates through the full cascade
(IoU 0.5). v2 fine-tunes v1 for 8 epochs (lr 1e-3) on the same 800 core
images plus 500 `kedarsai_plates` close-ups and 212 vehicle crops from
2 highway videos (`deepakat002_highway`). The crops are cut by our vehicle
detector with the cascade's 5% padding, so training sees what deployment
sees (`configs/plate_det_yolo11n_v2.yaml`).

| mAP50 unless stated | v1 | v2 |
|---|---|---|
| Own val (core, 300 images) | **0.986** | 0.978 (recall 0.929 -> 0.936) |
| Close-ups (kedarsai val, 300) | 0.910 | **0.987** |
| Highway vehicle crops (held-out video, 105) | 0.125 | **0.443** |
| Highway, full cascade: recall @IoU 0.5 / 0.3 | 0.31 / 0.70 | **0.63 / 0.82** |
| Highway, full cascade: recall @0.3 for plates 16-24 / 24-40 / >=40 px | 4/12, 25/37, 30/35 | 7/12, 31/37, 31/35 |

v2 (`checkpoints/plate_yolo11n_512_v2_best.pt`) is the default plate
detector. Part of the IoU-0.5 gain is learning the highway labels' looser
box style, so the IoU-0.3 row is the fairer measure of real misses. Small
plates (< 24 px) remain the weak point, which matches Task 1 Finding 3.

### 4.3 Vehicle detector - YOLO11n, 8 canonical classes

* Data: 600 train / 300 val UVH-26 frames (official split, 10,722 boxes),
  640 px, 10 epochs, COCO-initialised, 8 canonical classes.
* **Validation: mAP50 0.495, mAP50-95 0.365, precision
  0.630, recall 0.477.**

| Class | 2W | 3W | car | van/LCV | bus | truck | bicycle | other |
|---|---|---|---|---|---|---|---|---|
| AP50 | 0.79 | 0.78 | 0.84 | 0.44 | 0.46 | 0.36 | 0.29 | 0.00 |

![vehicle training](assets/task2/vehicle_results.svg)

* **Not converged - stated plainly.** mAP50 is still rising (0.44 -> 0.50 over
  the last three epochs) when the CPU budget ends. This is the stage that
  most needs a GPU: the full UVH-26 train split is 35x larger than the
  subset used here.
* The per-class pattern matches the EDA imbalance. Frequent classes (2W, 3W,
  car) are already at 0.78-0.84 AP50. The rare, toll-critical classes (truck
  0.36, bus 0.46, LCV 0.44) lag, and "other" (18 boxes) is not learnable.
  Next steps: class-balanced sampling, more truck/bus data, and folding
  "other" into an ignore region.
* In a toll gantry the vehicle stage mainly has to *localise* vehicles for
  plate cropping; the class only sets the toll category. Task 3 therefore
  reports class-agnostic recall and the number of plates lost to vehicle
  misses separately from the 8-class mAP.

## 5. Handling 1-line vs 2-line plates (summary)

1. **No router.** The detector finds "a plate"; layout is never predicted
   from box shape (Task 1 audit: 33% precision for "two-line" by geometry).
2. **Fold-CTC reads both.** Two feature rows, unfolded top-then-bottom, so
   label order = reading order for stacked plates; single-line plates are
   emitted on one row.
3. **Training balance.** The real data is ~70% single-line, so two-line
   crops are oversampled x2 and synthetic plates are 50% two-line, with
   realistic break points (after the RTO code, or after the series).
4. **Measured separately.** Every OCR metric is reported per layout.


## 6. Edge deployment on NVIDIA Orin NX 16 GB

### 6.1 Platform facts that drive the design

| Resource (Orin NX 16 GB) | Value | Design consequence |
|---|---|---|
| AI compute | 100 TOPS (INT8, sparse) at 10-25 W; up to 157 TOPS in "Super" mode at up to 40 W | INT8 for the detectors is the main lever |
| GPU | 1024-core Ampere, 32 Tensor Cores | all three engines fit; batch plates/vehicles to keep Tensor Cores busy |
| DLA | 2x NVDLA v2 | offload candidates must be DLA-compatible (see 6.4) |
| Memory | 16 GB LPDDR5, 128-bit, 102.4 GB/s, **shared CPU/GPU** | weights are tiny; bandwidth and frame buffers, not capacity, are the limit |
| Video decode (NVDEC) | ~18x 1080p30 H.265 (module datasheet) | hard ceiling on streams per box; decode on NVDEC, never on CPU |

### 6.2 Latency and throughput budget (estimate, to be confirmed with `trtexec`)

Measured here: parameters, FLOPs and ONNX-Runtime CPU latency of the trained
models (2-core x86 workspace - only useful as a *relative* cost). Orin
figures are **estimates** scaled from published Orin NX TensorRT benchmarks
(YOLOv8s-640: 7.9 ms FP16, 5.5 ms INT8; YOLO11n-640 FP16 ~4-5 ms) - not
measurements; section 6.6 gives the exact commands to measure them on a device.

| Model | Params | GFLOPs | ONNX-RT CPU (2 cores, this workspace) | Orin NX FP16 (est.) | Orin NX INT8 (est.) |
|---|---|---|---|---|---|
| Vehicle YOLO11n @640 | 2.6 M | 6.6 | 60 ms | ~4-5 ms | ~3 ms (GPU) |
| Plate YOLO11n @512 (per vehicle crop) | 2.6 M | 4.2 | 51 ms | ~3 ms | ~2 ms (GPU) |
| Fold-CTC OCR @48x144 | 0.88 M | 0.41 | 3.0 ms (batch 1), 39 ms (batch 16) | < 1 ms (batch 16) | FP16 on DLA |

Per-stream budget for an MLFF lane camera at 25 fps (40 ms/frame):

* vehicle detector on every frame: ~3 ms (INT8);
* plate detector only on vehicles inside the trigger zone that do not yet
  have a confident read (tracking turns "every vehicle every frame" into
  "each vehicle 3-5 times"); amortised ~1-2 ms/frame;
* OCR: < 0.5 ms/frame amortised (batched, 0.4 GFLOPs per plate);
* => **~5 ms GPU per frame**, i.e. one Orin NX GPU can serve roughly
  **6-8 streams at 25 fps** (or 12-16 at 12.5 fps, which tracking makes
  sufficient below ~60 km/h). The binding limits are the GPU for the vehicle
  stage and NVDEC (~18 x 1080p30) for decode - not memory.

### 6.3 Memory footprint

| Item | Size |
|---|---|
| YOLO11n engines (vehicle, plate), FP16 | ~6 MB weights each (+ a few tens of MB activations/workspace) |
| OCR engine, FP16 | ~2 MB weights |
| TensorRT / CUDA context | ~0.3-0.5 GB |
| DeepStream surfaces per 1080p stream (NV12 ~3 MB, decode + mux buffers) | ~50 MB |
| **16 streams total** | **< 2-3 GB of 16 GB** |

Memory capacity is not the constraint; shared-memory *bandwidth* is, which is
another reason to crop plates from NVMM buffers on the GPU (`nvvideoconvert`
/ VPI) instead of copying full frames to the CPU.

### 6.4 Quantisation plan

| Model | Precision | Why |
|---|---|---|
| Vehicle detector | **INT8** (PTQ, entropy calibration on ~500 frames covering day/night, all classes) | largest per-frame cost; detection mAP is robust to INT8 (YOLOv8s on Orin NX: 7.9 -> 5.5 ms) |
| Plate detector | **INT8**, keep the Detect head in FP16 if mAP drops > 1 pt | small objects are the most quantisation-sensitive |
| OCR | **FP16** first, INT8 only after QAT | per-plate cost is already negligible; INT8 errors move 0/O and 8/B decisions, i.e. exactly the errors that cost tolls |

Acceptance: an INT8 engine ships only if mAP50 drops < 1 pt and OCR exact match
< 0.5 pt vs FP16 on the val split, sliced by day/night and 1-line/2-line.
Calibration data must include night and two-line plates, otherwise the
activation ranges are fit to bright, single-line plates.

### 6.5 DLA offload

* TensorRT's DLA supports convolution, pooling, BN and ReLU/Sigmoid-style activations, but YOLO's SiLU is a Sigmoid followed by an element-wise Mul. In practice DeepStream logs show those layers "Unsupported on DLA" and falling back to the GPU, which fragments the engine. **Detectors therefore stay on the GPU** (or would need a ReLU retrain to move to DLA).
* **The OCR was designed for DLA.** It uses only Conv, BN, ReLU and Max/AvgPool, with no SiLU, no attention and no RNN. With `log_softmax` dropped from the engine (argmax is unchanged by it), the whole network is DLA-eligible. That moves per-plate work off the GPU at zero accuracy cost.
* Version caveat: Orin on JetPack 6.x stays on TensorRT 10.x. NVIDIA's docs list 10.7 as the last 10.x release with DLA support, so the DLA path pins the JetPack/TensorRT version.

### 6.6 How to measure on the device

```bash
python -m anpr.models.export --ocr runs/ocr/fold_ctc_48x144/best.pt \
    --plate runs/detect/plate_yolo11n_512/weights/best.pt --plate-imgsz 512 \
    --vehicle runs/detect/vehicle_yolo11n_640/weights/best.pt --vehicle-imgsz 640 --out exports
# on the Orin NX (sudo nvpmodel -m 0 && sudo jetson_clocks):
trtexec --onnx=exports/vehicle_yolo11n_640.onnx --fp16 --saveEngine=veh_fp16.engine
trtexec --onnx=exports/vehicle_yolo11n_640.onnx --int8 --fp16 --calib=veh.cache --saveEngine=veh_int8.engine
trtexec --onnx=exports/ocr_fold_ctc.onnx --fp16 --useDLACore=0 --allowGPUFallback \
    --shapes=input:16x3x48x144 --saveEngine=ocr_dla.engine
tegrastats --interval 500   # GPU/DLA/EMC utilisation and power while a DeepStream pipeline runs
```

Deployment graph (DeepStream): `nvurisrcbin` (NVDEC) -> `nvstreammux` ->
`nvinfer` (vehicle, PGIE) -> `nvtracker` -> `nvinfer` (plate, SGIE on
vehicle objects, `input-object-min-height` gate) -> `nvinfer` (OCR, SGIE on
plate objects, DLA) -> probe: CTC decode + grammar repair + per-track vote ->
message broker.

