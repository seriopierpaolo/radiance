# Constants and hyperparameters

Every fixed number used to produce the results of the paper, with where it is defined.
Values passed on the command line are the ones used by [`scripts/reproduce.sh`](scripts/reproduce.sh).

## Data and split

| Constant | Value | Location |
| --- | --- | --- |
| Vehicle classes | `car, van, truck, bus` (+ background) | `dataset.VEHICLE_NAMES`, `model.NUM_CLASSES` |
| Excluded sequence (duplicate of `fog_6_0`) | `tiny_foggy` | `dataset.EXCLUDED_SEQUENCES` |
| Native radar raster | 1152 × 1152 px | `dataset.NATIVE_RADAR_SIZE`, `fusion.geometry.NATIVE_RADAR_SIZE` |
| Maximum input side (both detectors) | 512 px, aspect ratio kept | `--image_size`, `dataset.RadiateDataset` |
| Split seed | 42 | `dataset.weather_split(seed)`, `train.py --seed` |
| Validation fraction per weather group | 0.15 (at least one sequence) | `dataset.weather_split(val_fraction)` |
| Detector split | weather split with `rain` train/val sequences swapped | `train.py --swap_weathers rain` |
| Fusion-head split | default weather split | `fusion.cache_detections`, `fusion.camera_roi` |
| Validation sequence excluded from head epoch selection | `rain_2_0` (in the detectors' training split) | `fusion.experiment --selection_exclude` |
| Vehicle heights for camera targets / cuboids | 1.5, 2.0, 2.5, 3.0 m | `preprocess_calibrated.CLASS_HEIGHTS_M`, `fusion.geometry.CLASS_HEIGHTS_M` |

## Detector training (`train.py`, `config.py`)

| Constant | Value |
| --- | --- |
| Architecture | Faster R-CNN, ResNet-50 FPN, ImageNet init, 3 trainable backbone stages (`model.TRAINABLE_BACKBONE_LAYERS`) |
| Optimizer | AdamW, lr 1e-4, weight decay 1e-4 |
| Batch size | 8 per GPU |
| Schedule | linear warmup over 100 steps (from 0.1 × lr), cosine decay to 1e-6 |
| Mixed precision | BF16 when supported, else FP16 with gradient scaling |
| Gradient clipping | max norm 5 |
| Epochs / early stopping | 20 / patience 5 on validation mAP@0.5 |
| Clear-weather subsampling | 30 % of each clear sequence per epoch, all adverse frames kept (`--clear_fraction 0.3`) |
| Radar augmentation | horizontal flip, vertical flip, 180° rotation, each p = 0.5 |
| Camera augmentation | horizontal flip p = 0.5; brightness, contrast, saturation factors in [0.8, 1.2] |

## Detection caches and radar flip views

| Constant | Value | Location |
| --- | --- | --- |
| Cached detections: score threshold / NMS IoU / max per image | 0.001 / 0.7 / 300 | `fusion.cache_detections.CACHE_*` |
| Flip views | identity, h, v, hv (180°) | `fusion.tta.VIEWS` |
| Per-view post-processing before fusion | score 0.001, class-wise NMS 0.5, 300 boxes | `fusion.tta` CLI defaults |
| Weighted-box-fusion IoU | 0.6 (selected on validation) | `fusion.tta --wbf_iou` |
| Common post-processing (all baselines, features, ablations) | score 0.001, class-wise NMS 0.3, 100 boxes | `PostProcess(0.001, 0.3, 100)`; `build_features`, `camera_roi`, `evaluate_cache` defaults |
| Evaluation | COCO-style AP at IoU 0.5, 101 recall points | `evaluation.py`, `fusion/cached_ap.py` |
| True-positive label for the head | same-class IoU ≥ 0.5, greedy in score order | `fusion.protocol.greedy_match`, `build_features --iou` |

## Geometry (`fusion/geometry.py`, `fusion/camera_projection.py`)

| Constant | Value |
| --- | --- |
| Road height below the radar | −1.7 m |
| Radar range cells / resolution | 576 / 0.173611 m per px (from the SDK config) |
| Class lengths for the camera footprint | 4.5, 5.2, 8.0, 10.5 m |
| Class widths (prior) | 1.8, 2.0, 2.5, 2.6 m |
| Valid camera-footprint depth | 1 – 100 m |
| Footprint uncertainty | 0.5 m + 0.04 m per metre of depth |

## Features (81 per candidate)

| Constant | Value | Location |
| --- | --- | --- |
| Block sizes | radar geometry 18, camera detections 13, camera geometry 11, radar temporal 10, view agreement 12, RoI posterior 12, camera history 5 | `fusion/features.py`, `camera_geometry.py`, `temporal.py`, `tta.py`, `camera_roi.py` |
| Minimum camera score for camera-detection evidence | 0.05 | `fusion.features.CAMERA_EVIDENCE_MIN_SCORE` |
| Minimum IoU to match a camera detection | 0.1 | `fusion.features.CAMERA_MATCH_MIN_IOU` |
| Neighbour radius | 10 m | `fusion.features.NEIGHBOUR_RADIUS_M` |
| Minimum camera score for camera geometry | 0.2 | `fusion.camera_geometry.MIN_CAMERA_SCORE` |
| Camera-footprint matching gate | 6 m | `fusion.camera_geometry.MATCH_GATE_M` |
| Temporal window | t−1 … t−4 (1 s at 4 Hz) | `fusion.temporal.CAUSAL_OFFSETS` |
| Temporal agreement threshold | IoU 0.5 | `fusion.temporal.temporal_features` |
| Camera history: minimum track overlap | IoU 0.3 | `fusion.temporal.camera_history_features(min_iou)` |
| Box-delta weights (RoI regression, head correction) | 10, 10, 5, 5 | `fusion.relational.BOX_DELTA_WEIGHTS`, `fusion/camera_roi.py` |

## Synthetic night (`fusion/degrade.py`)

| Constant | Value |
| --- | --- |
| Severity s | uniform in [0.15, 1.0] per frame, seeded by the frame token |
| Gamma / gain | 1.6 + 1.8 s / 0.55 − 0.35 s |
| Tint (R, G, B) | 0.80, 0.90, 1.15 |
| Light blooming | pixels above 0.72 mean intensity, box blur radius 3, colour (1.0, 0.92, 0.70), strength 0.5 + 0.5 s |
| Sensor noise σ | 0.012 + 0.030 s |
| Frames | clear training sequences only (22,025 frames in the paper); radar unchanged |

## Fusion head (`fusion/relational.py`, `fusion/experiment.py`)

| Constant | Value |
| --- | --- |
| Head | `set`: 2 pre-norm transformer blocks, width 96, 4 heads, GELU, dropout 0.1, batch-norm input, learned summary token |
| Output | residual on the detector logit, weight initialized to 1; gated 4-D box correction |
| Parameters | 0.19 M |
| Loss | BCE with positive weight = negatives/positives; box objective weight 2.0 |
| Box-loss weights | 1 for near misses (IoU 0.3–0.5), 0.3 for matched boxes, 0.05 otherwise |
| Optimizer | AdamW, lr 3e-3, weight decay 1e-4, cosine annealing |
| Epochs / batch | 6 / 64 frames |
| Epoch selection | best validation mAP@0.5 on adverse frames, excluding `rain_2_0` |
| Seeds | 0, 1, 2, 3, 4, 5; the ensemble averages the six heads |
