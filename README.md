# Weather-Aware Multimodal Sensor Fusion for Robust Perception

Code for the paper *Weather-Aware Multimodal Sensor Fusion for Robust Perception*
(M. Borgo, M. Curri, O. Zaroual, P. Serio, G. Pisaneschi, M. G. C. A. Cimino).

A radar-native camera-radar fusion for vehicle detection on
[RADIATE](https://pro.hw.ac.uk/radiate/). A frozen radar detector proposes and localizes
the candidates; a frozen camera detector supplies semantic evidence; a lightweight
transformer head (0.19 M parameters) rescores every candidate using radar geometry,
agreement across four flipped radar views, projected camera detections, the camera RoI
class posterior and causal radar/camera history.

![Overview of the fusion model](assets/overview.png)

## Results

mAP@0.5 on the official RADIATE test partition (11,272 frames). The single head is the mean
of six seeds; adverse aggregates night, rain, fog and snow.

| Model | Overall | Adverse | Clear | Night | Rain | Fog | Snow |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Radar only | 0.462 | 0.400 | 0.495 | 0.459 | 0.177 | 0.475 | 0.395 |
| Camera only | 0.282 | 0.146 | 0.367 | 0.054 | 0.178 | 0.045 | 0.356 |
| **Fusion, single head** | **0.545** ± 0.004 | 0.453 | 0.578 | 0.472 | 0.223 | 0.512 | 0.565 |
| **Fusion, six-head ensemble** | **0.550** | 0.454 | 0.583 | 0.476 | 0.221 | 0.519 | 0.571 |

| Ablation | Overall | Adverse |
| --- | --- | --- |
| Single-view radar | 0.462 | 0.400 |
| Four-view radar WBF, no head | 0.495 | 0.440 |
| Fusion head, no camera features | 0.496 | 0.437 |
| Fusion head, aligned camera | 0.540 | 0.450 |
| Final model (+ synthetic night, camera history) | 0.545 | 0.453 |

![Detections per weather condition](assets/detections.jpg)

*Camera detector, radar detector and fusion model in each condition. Green: correct detections,
red: false positives, white dashed: ground truth.*

## Repository layout

| Path | Content |
| --- | --- |
| `preprocess_calibrated.py` | Rectified camera images and camera-plane targets (radar boxes lifted to class-height cuboids) |
| `train.py`, `config.py`, `dataset.py`, `model.py` | Single-modality Faster R-CNN detectors (radar BEV, left camera) |
| `infer.py`, `evaluation.py` | Detector evaluation on the official test split |
| `fusion/cache_detections.py` | Frozen-detector predictions per split, flip view and synthetic night |
| `fusion/tta.py` | Weighted box fusion of the four radar flip views |
| `fusion/camera_roi.py` | Camera RoI posterior for every projected radar candidate |
| `fusion/build_features.py` | The 81 features per candidate (`features.py`, `camera_geometry.py`, `temporal.py`, ...) |
| `fusion/experiment.py`, `fusion/relational.py` | Fusion-head training and evaluation |
| `fusion/ensemble_heads.py`, `fusion/summarize.py`, `fusion/evaluate_cache.py` | Ensemble, result tables, detector baselines |
| `radiate_sdk/` | Vendored subset of the official RADIATE SDK (MIT), used for calibration and projection |
| `scripts/reproduce.sh` | End-to-end reproduction |

## Setup

Python ≥ 3.10. A CUDA GPU is needed to train the detectors and to cache their predictions; the
fusion head trains on CPU.

```bash
uv sync                      # or: pip install -e .
uv run pytest                # unit tests, no data required
```

`pyproject.toml` pins PyTorch 2.5.1 from the CUDA 12.1 wheel index; change `[tool.uv.sources]`
for another CUDA version.

## Data

Download the RADIATE sequences into `data/radiate/` (one folder or `.zip` per sequence).
The code reads one manifest per sequence, `data/radiate_preprocessed/<sequence>/samples.jsonl`,
with one JSON object per radar keyframe:

```json
{
  "sample_token": "city_1_0_000001",
  "set": "train_good_weather",          // or "train_good_and_bad_weather", "test" (official split)
  "weather": "clear",                    // clear, night, rain, fog or snow
  "source_files": {                      // paths inside the sequence folder/zip
    "radar": "Navtech_Cartesian/000001.png",
    "zed_left": "zed_left/000001.png",   // closest camera frame
    "zed_right": "zed_right/000001.png"
  },
  "radar_annotations": {                 // in native 1152x1152 radar pixels
    "boxes": [[x1, y1, x2, y2]],         // axis-aligned envelope of the rotated box
    "labels": ["car"],                   // car, van, truck, bus (other classes are ignored)
    "rotated": [[x, y, width, height, angle]]   // RADIATE annotation (position, rotation)
  }
}
```

`preprocess_calibrated.py` then writes `data/radiate_calibrated/`, which adds the rectified left
image and the `camera_annotations` used to train the camera detector; every later step reads these
calibrated manifests.

## Reproducing the paper

```bash
bash scripts/reproduce.sh                 # all stages
bash scripts/reproduce.sh features head   # or a subset, in order
```

| Stage | What it does | Hardware |
| --- | --- | --- |
| `preprocess` | camera images and targets | CPU |
| `detectors` | radar and camera Faster R-CNN (20 epochs, early stopping) | GPU |
| `cache` | radar detector on 4 flip views, camera detector on real and synthetically darkened frames | GPU |
| `fuse` | weighted box fusion of the flip views (IoU 0.6) | CPU |
| `roi` | camera RoI posterior for every fused radar candidate | GPU |
| `features` | 81 features per candidate, plus the synthetic-night training copy | CPU |
| `head` | six fusion heads (seeds 0–5), per-class tables and the six-head ensemble | CPU |
| `baselines` | single-view radar, four-view radar and camera under the common post-processing | CPU |

Paths and checkpoints are set through environment variables (`DATA_ROOT`, `RUNS`, `RADAR_CKPT`,
`CAMERA_CKPT`); see the header of the script.

**Splits.** The official test partition is never used for training or selection. The official
training sequences are split into train and validation per weather group (seed 42). The detectors
use this split with the two rain sequences swapped (`train.py --swap_weathers rain`, default);
the fusion head uses the unswapped split and therefore excludes `rain_2_0`, seen by both
detectors, from epoch selection.

**Ablations.** From the same feature files:

- no camera features: `fusion.experiment ... --drop "^camera_,^envelope,^best_,^iou_weighted,^overlapping,^cam_"`;
- aligned camera without synthetic night and history: build features without `--camera_history`
  and train without `--extra_train`;
- camera from a different frame of the same sequence: `fusion.camera_roi --shuffle_seed 0` and
  `fusion.build_features --variant shuffled --shuffle_seed 0`;
- two-view operating point: `fusion.tta --views v --output_suffix _tta2v`, then RoI and features on
  `_tta2v` with `--tta_views _det,_det_v`.


