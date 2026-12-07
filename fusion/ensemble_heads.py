"""Average several trained fusion heads over the same features (six-head ensemble).

The heads process the same candidate features; their refined confidences and, when
they predict a box correction, their corrected boxes are averaged, while the candidate
labels are retained (paper, end of Section III-B).

    python -m fusion.ensemble_heads --feature_dir runs/features/final \
        --members runs/head/final.json --tag final_ensemble
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import torch

from fusion.experiment import VEHICLE_NAMES, load_split, metric_for, predict
from fusion.relational import build_head, masked_standardizer


def load_members(result_files: list[Path], train_features: list[torch.Tensor], num_features: int):
    """Rebuild every seed's head from the experiment JSON and its saved state dicts."""
    mean, std = masked_standardizer(train_features)
    heads = []
    for path in result_files:
        config = json.loads(path.read_text())["config"]
        seeds = [int(item) for item in str(config["seeds"]).split(",") if item.strip()]
        for seed in seeds:
            head = build_head(
                config["head"],
                num_features,
                mean,
                std,
                dim=config["dim"],
                layers=config["layers"],
                dropout=config["dropout"],
                residual=not config["no_residual"],
                batch_norm=config["batch_norm"],
                summary_token=not config["no_summary_token"],
                box_outputs=config["box_weight"] > 0,
            )
            head.load_state_dict(torch.load(path.parent / f"{config['tag']}_seed{seed}.pt"))
            heads.append((f"{config['tag']}_seed{seed}", head))
    return heads


def ensemble(split, heads) -> tuple[list[torch.Tensor], list[torch.Tensor] | None]:
    scores_sum: list[torch.Tensor] | None = None
    boxes_sum: list[torch.Tensor] | None = None
    moved = 0
    for _, head in heads:
        scores, boxes = predict(head, split, 64)
        scores_sum = scores if scores_sum is None else [a + b for a, b in zip(scores_sum, scores, strict=True)]
        if boxes is not None:
            moved += 1
            boxes_sum = boxes if boxes_sum is None else [a + b for a, b in zip(boxes_sum, boxes, strict=True)]
    assert scores_sum is not None
    scores = [item / len(heads) for item in scores_sum]
    if boxes_sum is None:
        return scores, None
    if moved != len(heads):
        raise ValueError("cannot average boxes when only some members move them")
    return scores, [item / moved for item in boxes_sum]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--feature_dir", type=Path, required=True)
    parser.add_argument("--feature_prefix", default="feat")
    parser.add_argument("--members", required=True, help="comma-separated fusion.experiment result JSONs")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--selection_exclude", default="rain_2_0")
    args = parser.parse_args()

    members = [Path(item.strip()) for item in args.members.split(",") if item.strip()]
    first = json.loads(members[0].read_text())
    drop = first["config"].get("drop") or ""
    names = json.loads((args.feature_dir / f"{args.feature_prefix}_names.json").read_text())
    patterns = [item.strip() for item in drop.split(",") if item.strip()]
    columns = torch.tensor(
        [i for i, name in enumerate(names) if not any(re.search(p, name) for p in patterns)], dtype=torch.long
    )
    for path in members[1:]:
        if (json.loads(path.read_text())["config"].get("drop") or "") != drop:
            raise ValueError("members must read the same feature columns")
    splits = {
        name: load_split(args.feature_dir / f"{args.feature_prefix}_{name}.pt", name, context_mode="none", columns=columns)
        for name in ("train", "val", "test")
    }
    heads = load_members(members, splits["train"].features, splits["train"].num_features)
    excluded = {item.strip() for item in args.selection_exclude.split(",") if item.strip()}
    results: dict[str, Any] = {"members": [name for name, _ in heads], "config": vars(args) | {"feature_dir": str(args.feature_dir)}}
    for name in ("val", "test"):
        split = splits[name]
        scores, boxes = ensemble(split, heads)
        metric = split.metric if boxes is None else metric_for(split, boxes)
        groups = dict(split.groups)
        groups["selection"] = [i for i, s in enumerate(split.sequence) if s not in excluded]
        groups["selection_adverse"] = [i for i in groups["selection"] if split.weather[i] != "clear"]
        results[name] = metric.evaluate(scores, groups, VEHICLE_NAMES)
        print(
            f"{args.tag} {name}: overall={results[name]['overall']:.4f} "
            f"selection={results[name]['selection']:.4f} adverse={results[name]['corrupted']:.4f}",
            flush=True,
        )
    output = args.output or members[0].parent / f"{args.tag}.json"
    output.write_text(json.dumps(results, indent=2, default=str))
    print(f"wrote {output}", flush=True)

if __name__ == "__main__":
    main()
