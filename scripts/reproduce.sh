#!/usr/bin/env bash
# Reproduce the results of the paper from the RADIATE data.
#
#   bash scripts/reproduce.sh [stage ...]
#
# Stages (default: all, in this order):
#   preprocess  rectified camera images and camera-plane targets
#   detectors   train the radar and camera detectors (GPU)
#   cache       cache frozen-detector predictions, incl. flip views and synthetic night (GPU)
#   fuse        fuse the four radar flip views with weighted box fusion (CPU)
#   roi         camera RoI posterior for every fused radar candidate (GPU)
#   features    per-candidate features (CPU)
#   head        train/evaluate six fusion heads and their ensemble (CPU)
#   baselines   detector baselines under the common post-processing (CPU)
#
# Configuration through environment variables (defaults in brackets):
#   DATA_ROOT [data]   RADIATE root containing radiate/ and radiate_preprocessed/
#   RUNS [runs]        output root
#   RADAR_CKPT / CAMERA_CKPT  detector checkpoints [$RUNS/radar/best.pth, $RUNS/camera/best.pth]
#   NUM_WORKERS [8], BATCH_SIZE [8]  data loading for the caching stages
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-data}"
RUNS="${RUNS:-runs}"
MANIFESTS="${MANIFESTS:-$DATA_ROOT/radiate_calibrated}"
RADAR_CKPT="${RADAR_CKPT:-$RUNS/radar/best.pth}"
CAMERA_CKPT="${CAMERA_CKPT:-$RUNS/camera/best.pth}"
CACHE="$RUNS/fusion_cache"
FEATURES="$RUNS/features"
HEAD="$RUNS/head"
NUM_WORKERS="${NUM_WORKERS:-8}"
BATCH_SIZE="${BATCH_SIZE:-8}"
SPLITS=(train val test)
PY="${PYTHON:-python}"

common=(--data_root "$DATA_ROOT" --manifest_root "$MANIFESTS" --batch_size "$BATCH_SIZE" --num_workers "$NUM_WORKERS")

stage_preprocess() {
  "$PY" preprocess_calibrated.py --data_root "$DATA_ROOT" --output_root "$MANIFESTS" \
    --sdk_root radiate_sdk --workers 0
}

stage_detectors() {
  "$PY" train.py --modality radar_bev --data_root "$DATA_ROOT" --manifest_root "$MANIFESTS" \
    --output_dir "$RUNS/radar"
  "$PY" train.py --modality camera_left --data_root "$DATA_ROOT" --manifest_root "$MANIFESTS" \
    --output_dir "$RUNS/camera"
}

stage_cache() {
  for split in "${SPLITS[@]}"; do
    for view in id h v hv; do
      suffix=_det
      [[ "$view" != id ]] && suffix="_det_$view"
      "$PY" -m fusion.cache_detections "${common[@]}" --checkpoint "$RADAR_CKPT" --modality radar_bev \
        --split "$split" --flip "$view" --output "$CACHE/${split}_radar_bev${suffix}.pt"
    done
    "$PY" -m fusion.cache_detections "${common[@]}" --checkpoint "$CAMERA_CKPT" --modality camera_left \
      --split "$split" --output "$CACHE/${split}_camera_left_det.pt"
  done
  # Synthetic night: clear training frames with a darkened camera image.
  "$PY" -m fusion.cache_detections "${common[@]}" --checkpoint "$CAMERA_CKPT" --modality camera_left \
    --split train --synthetic night --sequences_weather clear \
    --output "$CACHE/train_camera_left_det_synnight.pt"
}

stage_fuse() {
  "$PY" -m fusion.tta --cache_dir "$CACHE" --base_suffix _det --views h,v,hv \
    --output_suffix _tta --wbf_iou 0.6
}

stage_roi() {
  for split in "${SPLITS[@]}"; do
    "$PY" -m fusion.camera_roi "${common[@]}" --checkpoint "$CAMERA_CKPT" --split "$split" \
      --radar_cache "$CACHE/${split}_radar_bev_tta.pt" --output "$CACHE/${split}_camera_roi_det_on_tta.pt"
  done
  "$PY" -m fusion.camera_roi "${common[@]}" --checkpoint "$CAMERA_CKPT" --split train \
    --synthetic night --sequences_weather clear \
    --radar_cache "$CACHE/train_radar_bev_tta.pt" --output "$CACHE/train_camera_roi_det_on_tta_synnight.pt"
}

feature_flags=(--cache_dir "$CACHE" --radar_cache_suffix _tta --tta_views _det,_det_h,_det_v,_det_hv
  --temporal causal --camera_geometry --camera_history)

stage_features() {
  "$PY" -m fusion.build_features "${feature_flags[@]}" --output_dir "$FEATURES/final" \
    --camera_cache_suffix _det --camera_roi_suffix _det_on_tta
  "$PY" -m fusion.build_features "${feature_flags[@]}" --output_dir "$FEATURES/final_synnight" \
    --splits train --only_camera_frames --weather_override night \
    --camera_cache_suffix _det_synnight --camera_roi_suffix _det_on_tta_synnight
}

stage_head() {
  "$PY" -m fusion.experiment --feature_dir "$FEATURES/final" --feature_prefix feat \
    --names_file "$FEATURES/final/feat_names.json" --output "$HEAD/final.json" --tag final \
    --head set --layers 2 --dim 96 --dropout 0.1 --batch_norm --lr 3e-3 --weight_decay 1e-4 \
    --epochs 6 --batch_size 64 --seeds 0,1,2,3,4,5 --box_weight 2.0 \
    --selection_weather adverse --selection_exclude rain_2_0 \
    --extra_train "$FEATURES/final_synnight/feat_train.pt"
  "$PY" -m fusion.summarize "$HEAD/final.json" --baseline
  for condition in overall fog night rain snow; do
    "$PY" -m fusion.summarize "$HEAD/final.json" --baseline --per_class "$condition"
  done
  "$PY" -m fusion.ensemble_heads --feature_dir "$FEATURES/final" --members "$HEAD/final.json" \
    --tag final_ensemble
}

stage_baselines() {
  for cache in test_radar_bev_det test_radar_bev_tta test_camera_left_det; do
    "$PY" -m fusion.evaluate_cache "$CACHE/$cache.pt" --output "$RUNS/baselines/$cache.json"
  done
}

stages=("$@")
[[ ${#stages[@]} -eq 0 ]] && stages=(preprocess detectors cache fuse roi features head baselines)
for stage in "${stages[@]}"; do
  echo "=== $stage ==="
  "stage_$stage"
done
