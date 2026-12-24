from __future__ import annotations

import concurrent.futures
import os
import pickle
from collections import OrderedDict
from pathlib import Path

import pytest
import torch
import avoid_cheap.preparedataset as preparedataset_module

from avoid_cheap.reward_dataset import (
    AISRasterRewardDataset,
    _RASTER_KEYS,
    _RASTER_CACHE_VERSION,
)
from avoid_cheap.preparedataset import AISScenarioDataset as BaseAISScenarioDataset


def _raster(size=5, *, fill=0.0):
    return {
        "reward_land_sdf": torch.full((size, size), fill, dtype=torch.float32),
        "reward_land_mask": torch.zeros((size, size), dtype=torch.bool),
        "reward_geodesic": torch.full((size, size), fill, dtype=torch.float32),
        "reward_raster_origin": torch.tensor([-2.0, -2.0], dtype=torch.float32),
        "reward_raster_cell_size": torch.tensor(1.0, dtype=torch.float32),
        "reward_raster_half_extent": torch.tensor(2.0, dtype=torch.float32),
        "reward_geodesic_valid": torch.tensor(True, dtype=torch.bool),
        "reward_hull_buffer_m": torch.tensor(10.0, dtype=torch.float32),
    }


@pytest.fixture
def cache_dataset(tmp_path):
    source = tmp_path / "scenario.xml"
    source.write_text("<scenario>one</scenario>", encoding="utf-8")
    dataset = AISRasterRewardDataset.__new__(AISRasterRewardDataset)
    dataset.index_map = [{"file_path": str(source), "ego_id": 7, "start_frame": 3}]
    dataset.obs_frames = 2
    dataset.pred_frames = 3
    dataset.build_reward_rasters = True
    dataset.reward_raster_cell_size_m = 1.0
    dataset.reward_raster_half_extent_m = 2.0
    dataset.reward_land_margin_m = 0.0
    from avoid_cheap.maritime_raster import RasterFieldSpec
    dataset._reward_raster_spec = RasterFieldSpec(1.0, 2.0)
    dataset.reward_raster_cache_dir = str(tmp_path / "cache")
    Path(dataset.reward_raster_cache_dir).mkdir()
    dataset.reward_raster_cache_items = 4
    dataset._reward_raster_cache = OrderedDict()
    dataset._reward_source_fingerprints = {}
    dataset._reward_cache_pid = os.getpid()
    import threading
    dataset._reward_cache_lock = threading.Lock()
    return dataset, source


def test_memory_and_disk_cache_hits_do_not_rebuild(cache_dataset, monkeypatch):
    dataset, _ = cache_dataset
    expected = _raster()
    calls = 0

    def build(self, index, *, build_reward_rasters=None):
        nonlocal calls
        sample = {"ego_history": torch.zeros(1)}
        if build_reward_rasters is not False:
            calls += 1
            sample.update(expected)
        return sample

    monkeypatch.setattr(BaseAISScenarioDataset, "_get_sample", build)
    first = dataset[0]
    second = dataset[0]
    assert calls == 1
    assert torch.equal(first["reward_land_sdf"], second["reward_land_sdf"])

    dataset._reward_raster_cache.clear()
    third = dataset[0]
    assert calls == 1
    assert torch.equal(first["reward_land_sdf"], third["reward_land_sdf"])


def test_source_rewrite_invalidates_cache_even_at_same_size(cache_dataset, monkeypatch):
    dataset, source = cache_dataset
    calls = 0

    def build(self, index, *, build_reward_rasters=None):
        nonlocal calls
        sample = {"ego_history": torch.zeros(1)}
        if build_reward_rasters is not False:
            calls += 1
            sample.update(_raster(fill=float(calls)))
        return sample

    monkeypatch.setattr(BaseAISScenarioDataset, "_get_sample", build)
    first = dataset[0]
    stat = source.stat()
    replacement = "<scenario>two</scenario>"
    if len(replacement.encode()) != stat.st_size:
        replacement = replacement.replace("two", "x" * (stat.st_size - len("<scenario></scenario>")))
    assert len(replacement.encode()) == stat.st_size
    source.write_text(replacement, encoding="utf-8")
    os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    dataset._reward_raster_cache.clear()

    second = dataset[0]
    assert calls == 2
    assert not torch.equal(first["reward_land_sdf"], second["reward_land_sdf"])


def test_unchanged_source_reuses_content_fingerprint(cache_dataset, monkeypatch):
    dataset, source = cache_dataset
    real_open = open
    source_reads = 0

    def counting_open(path, *args, **kwargs):
        nonlocal source_reads
        if Path(path) == source and args and args[0] == "rb":
            source_reads += 1
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr("builtins.open", counting_open)
    first = dataset._raster_cache_key(0)
    second = dataset._raster_cache_key(0)

    assert first == second
    assert source_reads == 1


@pytest.mark.parametrize(
    "malformation",
    [
        "wrong_version",
        "wrong_key",
        "wrong_shape",
        "wrong_dtype",
        "wrong_float_dtype",
        "wrong_origin",
        "nonfinite_sdf",
        "infinite_geodesic",
    ],
)
def test_malformed_disk_entries_are_ignored(cache_dataset, monkeypatch, malformation):
    dataset, _ = cache_dataset
    key = dataset._raster_cache_key(0)
    raster = _raster()
    if malformation == "wrong_shape":
        raster["reward_land_sdf"] = torch.zeros((3, 3))
    if malformation == "wrong_dtype":
        raster["reward_land_mask"] = torch.zeros((5, 5), dtype=torch.float32)
    if malformation == "wrong_float_dtype":
        raster["reward_land_sdf"] = raster["reward_land_sdf"].double()
    if malformation == "wrong_origin":
        raster["reward_raster_origin"] = torch.tensor([-3.0, -2.0])
    if malformation == "nonfinite_sdf":
        raster["reward_land_sdf"][0, 0] = float("nan")
    if malformation == "infinite_geodesic":
        raster["reward_geodesic"][0, 0] = float("inf")
    entry = {
        "cache_version": _RASTER_CACHE_VERSION,
        "cache_key": key,
        "raster": raster,
    }
    if malformation == "wrong_version":
        entry["cache_version"] -= 1
    if malformation == "wrong_key":
        entry["cache_key"] = ("different",)
    torch.save(entry, dataset._raster_cache_path(key))

    calls = 0

    def build(self, index, *, build_reward_rasters=None):
        nonlocal calls
        sample = {"ego_history": torch.ones(1)}
        if build_reward_rasters is not False:
            calls += 1
            sample.update(_raster(fill=9.0))
        return sample

    monkeypatch.setattr(BaseAISScenarioDataset, "_get_sample", build)
    result = dataset[0]
    assert calls == 1
    assert float(result["reward_land_sdf"][0, 0]) == 9.0


def test_concurrent_atomic_writers_leave_one_valid_entry(cache_dataset):
    dataset, _ = cache_dataset
    key = dataset._raster_cache_key(0)

    def write(value):
        dataset._save_disk_raster(key, _raster(fill=float(value)))

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(write, range(32)))

    loaded = dataset._load_disk_raster(key)
    assert loaded is not None
    assert set(loaded) == set(_RASTER_KEYS)
    assert not list(Path(dataset.reward_raster_cache_dir).glob("*.tmp.*"))


def test_pickle_and_pid_change_reset_worker_local_state(cache_dataset):
    dataset, _ = cache_dataset
    dataset._reward_raster_cache[("sentinel",)] = _raster()
    dataset._reward_source_fingerprints["sentinel"] = ((1,), "digest")

    restored = pickle.loads(pickle.dumps(dataset))
    assert not restored._reward_raster_cache
    assert not restored._reward_source_fingerprints
    assert restored._reward_cache_pid == os.getpid()

    restored._reward_raster_cache[("sentinel",)] = _raster()
    restored._reward_source_fingerprints["sentinel"] = ((1,), "digest")
    restored._reward_cache_pid = os.getpid() - 1
    restored._ensure_worker_cache()
    assert not restored._reward_raster_cache
    assert not restored._reward_source_fingerprints


def test_malformed_sliding_window_index_cache_is_rebuilt(tmp_path, monkeypatch):
    scenario_dir = tmp_path / "scenarios"
    scenario_dir.mkdir()
    cache_path = scenario_dir / ".index_cache.pkl"
    cache_path.write_bytes(b"not-a-pickle")
    builds = []

    def fake_build(self, files_to_process=None):
        builds.append(files_to_process)
        self.index_map = []

    monkeypatch.setattr(BaseAISScenarioDataset, "_build_index_map", fake_build)
    dataset = BaseAISScenarioDataset(scenario_dir, obs_frames=1, pred_frames=1)

    assert builds == [None]
    assert dataset.index_map == []


def test_concurrent_sliding_window_cache_writers_publish_valid_pickle(tmp_path):
    cache_path = tmp_path / "index.pkl"
    dataset = BaseAISScenarioDataset.__new__(BaseAISScenarioDataset)
    dataset.cache_file = str(cache_path)
    dataset.cache_key = {"version": 5}
    dataset.scenario_files = []
    dataset.index_map = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(lambda _: dataset._save_cache(), range(8)))

    with cache_path.open("rb") as stream:
        payload = pickle.load(stream)
    assert payload["cache_key"] == dataset.cache_key
    assert payload["index_map"] == []
    assert not cache_path.with_suffix(".pkl.lock").exists()


def test_stale_sliding_window_cache_lock_is_recovered(tmp_path, monkeypatch):
    cache_path = tmp_path / "index.pkl"
    lock_path = Path(str(cache_path) + ".lock")
    lock_path.touch()
    monkeypatch.setattr(preparedataset_module, "INDEX_CACHE_STALE_LOCK_SECONDS", 0.0)

    dataset = BaseAISScenarioDataset.__new__(BaseAISScenarioDataset)
    dataset.cache_file = str(cache_path)
    dataset.cache_key = {"version": 5}
    dataset.scenario_files = []
    dataset.index_map = []
    dataset._save_cache()

    assert cache_path.is_file()
    assert not lock_path.exists()
