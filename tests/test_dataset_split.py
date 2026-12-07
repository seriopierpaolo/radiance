from __future__ import annotations

import json
from pathlib import Path

import pytest

from dataset import weather_split


def _write_sequence(root: Path, name: str, official_set: str, weather: str, rows: int = 2) -> None:
    directory = root / name
    directory.mkdir()
    records = [
        {
            "set": official_set,
            "weather": weather,
            "sample_token": f"{name}-{index}",
        }
        for index in range(rows)
    ]
    (directory / "samples.jsonl").write_text("".join(json.dumps(record) + "\n" for record in records))


def test_weather_split_preserves_official_test_and_splits_only_training(tmp_path: Path) -> None:
    _write_sequence(tmp_path, "clear_a", "train_good_weather", "clear")
    _write_sequence(tmp_path, "clear_b", "train_good_weather", "clear")
    _write_sequence(tmp_path, "clear_c", "train_good_weather", "clear")
    _write_sequence(tmp_path, "fog_a", "train_good_and_bad_weather", "fog")
    _write_sequence(tmp_path, "fog_b", "train_good_and_bad_weather", "fog")
    _write_sequence(tmp_path, "official_test_a", "test", "clear")
    _write_sequence(tmp_path, "official_test_b", "test", "snow")

    train, val, test = weather_split(tmp_path, seed=42, val_fraction=0.34)
    other_train, other_val, other_test = weather_split(tmp_path, seed=7, val_fraction=0.34)

    official_training = {"clear_a", "clear_b", "clear_c", "fog_a", "fog_b"}
    assert set(train).isdisjoint(val)
    assert set(train) | set(val) == official_training
    assert test == ["official_test_a", "official_test_b"]
    assert other_test == test
    assert set(other_train) | set(other_val) == official_training
    assert set(train + val).isdisjoint(test)


def test_weather_split_rejects_inconsistent_sequence_metadata(tmp_path: Path) -> None:
    _write_sequence(tmp_path, "train_a", "train_good_weather", "clear")
    _write_sequence(tmp_path, "test_a", "test", "rain")
    manifest = tmp_path / "train_a" / "samples.jsonl"
    records = [json.loads(line) for line in manifest.read_text().splitlines()]
    records[1]["set"] = "test"
    manifest.write_text("".join(json.dumps(record) + "\n" for record in records))

    with pytest.raises(ValueError, match="Inconsistent sequence metadata"):
        weather_split(tmp_path)


def test_weather_split_requires_official_set_metadata(tmp_path: Path) -> None:
    _write_sequence(tmp_path, "train_a", "train_good_weather", "clear")
    _write_sequence(tmp_path, "test_a", "test", "rain")
    manifest = tmp_path / "train_a" / "samples.jsonl"
    records = [json.loads(line) for line in manifest.read_text().splitlines()]
    records[0].pop("set")
    manifest.write_text("".join(json.dumps(record) + "\n" for record in records))

    with pytest.raises(ValueError, match="Invalid or missing official RADIATE set"):
        weather_split(tmp_path)


def test_swap_weathers_exchanges_train_and_validation_of_one_group(tmp_path: Path) -> None:
    for name in ("clear_a", "clear_b", "clear_c"):
        _write_sequence(tmp_path, name, "train_good_weather", "clear")
    _write_sequence(tmp_path, "rain_a", "train_good_and_bad_weather", "rain")
    _write_sequence(tmp_path, "rain_b", "train_good_and_bad_weather", "rain")
    _write_sequence(tmp_path, "test_a", "test", "snow")

    train, val, test = weather_split(tmp_path)
    swapped_train, swapped_val, swapped_test = weather_split(tmp_path, swap_weathers=("rain",))

    rain = {"rain_a", "rain_b"}
    assert set(swapped_train) & rain == set(val) & rain
    assert set(swapped_val) & rain == set(train) & rain
    assert set(swapped_train) - rain == set(train) - rain
    assert swapped_test == test
    with pytest.raises(ValueError, match="Cannot swap"):
        weather_split(tmp_path, swap_weathers=("fog",))


def test_clear_subsample_sampler_keeps_adverse_and_a_fraction_of_clear() -> None:
    from dataset import ClearSubsampleSampler, Sample

    def sample(sequence: str, weather: str, index: int) -> Sample:
        return Sample(sequence, weather, f"{sequence}_{index}", {}, {}, (1, 1))

    samples = [sample("clear_a", "clear", i) for i in range(10)]
    samples += [sample("rain_a", "rain", i) for i in range(4)]
    sampler = ClearSubsampleSampler(samples, 0.3, seed=0)
    sampler.set_epoch(0)
    first = list(sampler)
    assert len(first) == len(sampler) == 3 + 4
    assert set(range(10, 14)) <= set(first)
    assert len(set(first)) == len(first)

    shards = [ClearSubsampleSampler(samples, 0.3, num_replicas=2, rank=rank, seed=0) for rank in (0, 1)]
    assert sum(len(list(shard)) for shard in shards) == 8  # 7 padded to a multiple of 2
