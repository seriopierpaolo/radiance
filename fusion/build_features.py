"""Build the per-candidate feature sets read by the fusion head (paper, Table I).

Each candidate box in the radar cache (the four flip views fused by ``fusion.tta``)
is described by blocks of evidence, each switched on by a flag:

    radar geometry and frame statistics        always               fusion.features
    camera detections at the projected box     always               fusion.features
    radar temporal support, t-1..t-4           --temporal causal    fusion.temporal
    camera geometry (camera footprint)         --camera_geometry    fusion.camera_geometry
    agreement between flip views               --tta_views          fusion.tta
    camera RoI posterior on the radar box      --camera_roi_suffix  fusion.camera_roi
    camera RoI posterior along the track       --camera_history     fusion.temporal

No box is moved, added or removed, and the temporal blocks read only past sweeps.
``--variant shuffled`` takes the camera evidence from a different frame of the same
sequence (the temporal-alignment control); ``--variant radar`` drops the camera.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from tqdm import tqdm

from fusion.camera_geometry import CAMERA_GEOMETRY_FEATURE_NAMES, camera_geometry_features
from fusion.camera_roi import CAMERA_ROI_FEATURE_NAMES
from fusion.features import FEATURE_NAMES, build_frame_features
from fusion.geometry import load_calibration
from fusion.protocol import PostProcess, greedy_match, load_cache, shuffled_partners
from fusion.temporal import (
    CAMERA_HISTORY_FEATURE_NAMES,
    CAUSAL_OFFSETS,
    camera_history_features,
    temporal_feature_names,
    temporal_features,
)
from fusion.tta import view_agreement, view_agreement_feature_names

WINDOWS = {"causal": CAUSAL_OFFSETS}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache_dir", type=Path, default=Path("runs/fusion_cache"))
    parser.add_argument("--radar_cache_suffix", default="_tta", help="Radar cache: <split>_radar_bev<suffix>.pt")
    parser.add_argument(
        "--camera_cache_suffix",
        default="_det",
        help="Camera cache: <split>_camera_left<suffix>.pt (e.g. '_det_synnight' for synthetic night)",
    )
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--prefix", default="feat")
    parser.add_argument("--splits", default="train,val,test")
    parser.add_argument("--variant", default="fusion", choices=("radar", "fusion", "shuffled"))
    parser.add_argument(
        "--temporal",
        default="causal",
        choices=("none", "causal"),
        help="'causal' reads the radar detections of sweeps t-1..t-4",
    )
    parser.add_argument(
        "--camera_geometry",
        action="store_true",
        help="Append the camera geometry block (fusion/camera_geometry.py)",
    )
    parser.add_argument(
        "--tta_views",
        default="",
        help="Comma-separated radar cache suffixes, one per flip view "
        "(e.g. '_det,_det_h,_det_v,_det_hv'). Appends the "
        "view-agreement block (fusion/tta.py)",
    )
    parser.add_argument(
        "--camera_roi_suffix",
        default=None,
        help="Append the camera RoI posterior block read from "
        "<cache_dir>/<split>_camera_roi<suffix>.pt (written by fusion.camera_roi)",
    )
    parser.add_argument(
        "--camera_history",
        action="store_true",
        help="With --camera_roi_suffix: append the camera history block (posterior of the "
        "same radar track in the four previous sweeps)",
    )
    parser.add_argument(
        "--only_camera_frames",
        action="store_true",
        help="Skip radar frames the camera cache does not hold (synthetic-night caches "
        "only cover the clear training sequences)",
    )
    parser.add_argument(
        "--weather_override",
        default="",
        help="Relabel every written frame with this condition, e.g. 'night' for synthetic night",
    )
    parser.add_argument("--shuffle_seed", type=int, default=0)
    parser.add_argument("--score_threshold", type=float, default=0.001)
    parser.add_argument("--nms_iou", type=float, default=0.3)
    parser.add_argument("--detections_per_image", type=int, default=100)
    parser.add_argument("--iou", type=float, default=0.5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    post = PostProcess(args.score_threshold, args.nms_iou, args.detections_per_image)
    calibration = load_calibration()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    offsets = WINDOWS.get(args.temporal)
    names = list(FEATURE_NAMES)
    if offsets is not None:
        names += list(temporal_feature_names(offsets))
    if args.camera_geometry:
        names += list(CAMERA_GEOMETRY_FEATURE_NAMES)
    view_suffixes = [item.strip() for item in args.tta_views.split(",") if item.strip()]
    if view_suffixes:
        names += list(view_agreement_feature_names(len(view_suffixes)))
    if args.camera_roi_suffix is not None:
        names += list(CAMERA_ROI_FEATURE_NAMES)
    if args.camera_history:
        if args.camera_roi_suffix is None:
            raise ValueError("--camera_history needs --camera_roi_suffix")
        names += list(CAMERA_HISTORY_FEATURE_NAMES)
    (args.output_dir / f"{args.prefix}_names.json").write_text(json.dumps(names, indent=2))

    for split in [item.strip() for item in args.splits.split(",") if item.strip()]:
        radar = load_cache(args.cache_dir / f"{split}_radar_bev{args.radar_cache_suffix}.pt")
        camera = (
            load_cache(args.cache_dir / f"{split}_camera_left{args.camera_cache_suffix}.pt")
            if args.variant != "radar"
            else None
        )
        camera_by_token = camera.by_token if camera else {}
        if args.variant == "shuffled":
            partner = shuffled_partners(radar.frames, args.shuffle_seed)
            camera_by_token = {
                token: camera_by_token[other]
                for token, other in partner.items()
                if other in camera_by_token
            }

        block = temporal_features(radar, post, offsets) if offsets is not None else None
        views = [
            load_cache(args.cache_dir / f"{split}_radar_bev{suffix}.pt").by_token for suffix in view_suffixes
        ]
        roi_rows = None
        if args.camera_roi_suffix is not None:
            roi = torch.load(
                args.cache_dir / f"{split}_camera_roi{args.camera_roi_suffix}.pt", weights_only=False
            )
            if list(roi["names"]) != list(CAMERA_ROI_FEATURE_NAMES):
                raise ValueError("camera RoI cache was written with a different feature layout")
            roi_rows = roi["rows"]
        history = (
            camera_history_features(radar, post, roi_rows, CAMERA_ROI_FEATURE_NAMES)
            if args.camera_history
            else None
        )
        frames = []
        for frame in tqdm(radar.frames, desc=f"{args.prefix}/{split}", mininterval=5.0):
            if args.only_camera_frames and frame.token not in camera_by_token:
                continue
            boxes, scores, labels = post.apply(frame.pred_boxes, frame.pred_scores, frame.pred_labels)
            matched = greedy_match(boxes, labels, frame.gt_boxes, frame.gt_labels, args.iou)
            described = build_frame_features(
                frame, camera_by_token.get(frame.token), boxes, scores, labels, matched, calibration
            )
            if block is not None:
                described.features = torch.cat((described.features, block[frame.token]), dim=-1)
            if args.camera_geometry:
                described.features = torch.cat(
                    (
                        described.features,
                        camera_geometry_features(
                            boxes, labels, frame.image_size, camera_by_token.get(frame.token), calibration
                        ),
                    ),
                    dim=-1,
                )
            if views:
                seen = [view[frame.token] for view in views]
                agreement = view_agreement(
                    boxes, labels, [post.apply(v.pred_boxes, v.pred_scores, v.pred_labels) for v in seen]
                )
                described.features = torch.cat((described.features, agreement), dim=-1)
            if roi_rows is not None:
                rows = roi_rows.get(frame.token)
                if rows is None:
                    rows = torch.zeros(len(boxes), len(CAMERA_ROI_FEATURE_NAMES))
                if len(rows) != len(boxes):
                    raise ValueError(f"{frame.token}: {len(rows)} camera RoI rows for {len(boxes)} detections")
                described.features = torch.cat((described.features, rows.to(described.features.dtype)), dim=-1)
            if history is not None:
                described.features = torch.cat((described.features, history[frame.token]), dim=-1)
            if args.weather_override:
                described.weather = args.weather_override
            frames.append(described)
        assert frames[0].features.shape[1] == len(names), (frames[0].features.shape, len(names))
        torch.save(frames, args.output_dir / f"{args.prefix}_{split}.pt")
        print(f"{split}: {len(frames)} frames, {frames[0].features.shape[1]} features", flush=True)


if __name__ == "__main__":
    main()
