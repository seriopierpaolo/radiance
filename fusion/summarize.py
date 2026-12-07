"""Summarize ``fusion.experiment`` results: mean and spread across seeds, per condition.

``--per_class`` prints per-class AP, which is more informative than the class average on
the adverse partitions, whose class distribution is highly imbalanced.
"""

from __future__ import annotations

import argparse
import json
from math import isnan
from pathlib import Path
from statistics import mean, pstdev

CONDITIONS = ("overall", "corrupted", "clear", "night", "rain", "fog", "snow")


def summarize(path: Path, split: str) -> tuple[str, dict[str, tuple[float, float]], int]:
    payload = json.loads(path.read_text())
    seeds = payload.get("seeds") or payload.get("variants", {}).get("fusion", [])
    values: dict[str, tuple[float, float]] = {}
    for condition in CONDITIONS:
        numbers = [
            entry[split][condition]
            for entry in seeds
            if entry.get(split, {}).get(condition) is not None
        ]
        if numbers:
            values[condition] = (mean(numbers), pstdev(numbers))
    return path.stem, values, len(seeds)


VEHICLES = ("car", "van", "truck", "bus")


def _class_keys(condition: str, name: str) -> tuple[str, str]:
    prefix = "" if condition == "overall" else f"{condition}/"
    return f"{prefix}class/{name}", f"{prefix}support/{name}"


def print_per_class(paths: list[Path], split: str, condition: str, baseline: bool) -> None:
    """One row per run, one column per vehicle class, with the instance count beneath."""
    header = f"{'run':<28}{'n':>3}{condition:>12}" + "".join(f"{name:>16}" for name in VEHICLES)
    print(header)
    print("-" * len(header))
    printed_support = False
    printed_baseline = False
    for path in paths:
        if not path.is_file():
            continue
        payload = json.loads(path.read_text())
        seeds = payload.get("seeds") or payload.get("variants", {}).get("fusion", [])
        if baseline and not printed_baseline and "baseline" in payload:
            base = payload["baseline"].get(split, {})
            row = f"{'detector (no rescoring)':<28}{'-':>3}{base.get(condition, float('nan')):>12.4f}"
            for name in VEHICLES:
                value = base.get(_class_keys(condition, name)[0])
                shown = isinstance(value, float) and not isnan(value)
                row += f"{value:>16.3f}" if shown else f"{'-':>16}"
            print(row)
            printed_baseline = True
            if not printed_support:
                support = f"{'  instances in this split':<28}{'':>3}{'':>12}"
                for name in VEHICLES:
                    count = base.get(_class_keys(condition, name)[1])
                    support += f"{int(count):>16d}" if isinstance(count, float) else f"{'?':>16}"
                print(support)
                printed_support = True
        if not seeds:
            continue
        cells = []
        for name in VEHICLES:
            key = _class_keys(condition, name)[0]
            values = [e[split][key] for e in seeds if isinstance(e.get(split, {}).get(key), float)]
            # A class absent from a condition scores NaN; dropping it keeps the mean
            # over the seeds that measured something.
            values = [v for v in values if not isnan(v)]
            cells.append(f"{mean(values):>16.3f}" if values else f"{'-':>16}")
        overall = [e[split][condition] for e in seeds if e.get(split, {}).get(condition) is not None]
        mean_cell = f"{mean(overall):>12.4f}" if overall else f"{'-':>12}"
        print(f"{path.stem:<28}{len(seeds):>3}{mean_cell}" + "".join(cells))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--split", default="test")
    parser.add_argument("--baseline", action="store_true", help="Also print the detector's own numbers")
    parser.add_argument("--markdown", action="store_true", help="Emit a table ready to paste into a document")
    parser.add_argument("--names", default="", help="Comma-separated display names, in the order given")
    parser.add_argument(
        "--per_class",
        default="",
        help="Print the per-class terms and their support for this condition "
        "(overall, clear, night, rain, fog, snow) instead of the condition means",
    )
    args = parser.parse_args()

    if args.per_class:
        print_per_class(args.paths, args.split, args.per_class, args.baseline)
        return

    if args.markdown:
        display = [item.strip() for item in args.names.split(",")] if args.names else []
        print("| run | n | " + " | ".join(CONDITIONS) + " |")
        print("| --- " * (len(CONDITIONS) + 2) + "|")
        printed = False
        for position, path in enumerate(args.paths):
            if not path.is_file():
                continue
            payload = json.loads(path.read_text())
            if args.baseline and not printed and "baseline" in payload:
                base = payload["baseline"].get(args.split, {})
                cells = [f"{base[c]:.4f}" if isinstance(base.get(c), float) else "-" for c in CONDITIONS]
                print("| detector, no rescoring | - | " + " | ".join(cells) + " |")
                printed = True
            name, values, count = summarize(path, args.split)
            label = display[position] if position < len(display) else name
            cells = [
                f"{values[c][0]:.4f}" + (f" ±{values[c][1]:.3f}" if values[c][1] else "")
                if c in values else "-"
                for c in CONDITIONS
            ]
            print(f"| {label} | {count} | " + " | ".join(cells) + " |")
        return

    header = f"{'run':<28}{'n':>3}" + "".join(f"{name:>16}" for name in CONDITIONS)
    print(header)
    print("-" * len(header))
    printed_baseline = False
    for path in args.paths:
        if not path.is_file():
            continue
        payload = json.loads(path.read_text())
        if args.baseline and not printed_baseline and "baseline" in payload:
            base = payload["baseline"].get(args.split, {})
            row = f"{'detector (no rescoring)':<28}{'-':>3}"
            for condition in CONDITIONS:
                value = base.get(condition)
                row += f"{value:>16.4f}" if isinstance(value, float) else f"{'-':>16}"
            print(row)
            printed_baseline = True
        name, values, count = summarize(path, args.split)
        row = f"{name:<28}{count:>3}"
        for condition in CONDITIONS:
            if condition in values:
                average, spread = values[condition]
                row += f"{average:>10.4f}±{spread:.3f}"
            else:
                row += f"{'-':>16}"
        print(row)


if __name__ == "__main__":
    main()
