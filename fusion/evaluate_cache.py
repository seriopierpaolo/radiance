"""Score a detection cache under the common post-processing of the paper.

Reports mAP@0.5 overall, on adverse weather (every condition except clear), per
condition and per class, plus car AP per condition. Used for the detector baselines:
the single-view radar detector (``<split>_radar_bev_det.pt``), the four-view fusion
without a head (``<split>_radar_bev_tta.pt``) and the camera detector.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from fusion.protocol import PostProcess, load_cache, score_cache


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cache", type=Path, help="A cache written by fusion.cache_detections or fusion.tta")
    parser.add_argument("--score_threshold", type=float, default=0.001)
    parser.add_argument("--nms_iou", type=float, default=0.3)
    parser.add_argument("--detections_per_image", type=int, default=100)
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON with the full report")
    args = parser.parse_args()

    post = PostProcess(args.score_threshold, args.nms_iou, args.detections_per_image)
    report = score_cache(load_cache(args.cache), post)

    def fmt(value: float | None) -> str:
        return "  -  " if value is None else f"{value:.4f}"

    print(f"{args.cache.name}  ({post})")
    print(f"{'scope':<10} {'mAP@0.5':>8} " + " ".join(f"{name:>7}" for name in report["overall"]["per_class"]))
    scopes = [("overall", report["overall"]), ("adverse", report["corrupted"])]
    scopes += sorted(report["weather"].items())
    for name, summary in scopes:
        classes = " ".join(f"{fmt(ap):>7}" for ap in summary["per_class"].values())
        print(f"{name:<10} {fmt(summary['map_50']):>8} {classes}")
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
