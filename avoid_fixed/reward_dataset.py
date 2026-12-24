#!/usr/bin/env python3
"""Dataset adapter that adds full-resolution raster fields for RL rewards.

The wrapped dataset still emits the exact capped ``map_lines`` tensor consumed
by the epoch-71 model. Raster fields are built separately from the uncapped
CommonOcean static polygons, in the same fixed-anchor local frame.
"""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import os
from pathlib import Path
import threading
from typing import Any

import numpy as np
import torch
from torch.utils.data._utils.collate import default_collate

from .maritime_raster import (
    DEFAULT_CELL_SIZE_M,
    DEFAULT_HALF_EXTENT_M,
    RasterFieldSpec,
)
from .preparedataset import AISScenarioDataset as _BaseAISScenarioDataset


_RASTER_CACHE_VERSION = 2
_RASTER_KEYS = (
    "reward_land_sdf",
    "reward_land_mask",
    "reward_geodesic",
    "reward_raster_origin",
    "reward_raster_cell_size",
    "reward_raster_half_extent",
    "reward_geodesic_valid",
    "reward_hull_buffer_m",
)


_VARIABLE_PHYSICAL_GEOMETRY_KEYS = frozenset({
    "static_obstacle_geometry",
    "static_obstacle_lines",
    "static_obstacle_dimensions",
    "static_obstacle_mask",
    "static_obstacle_point_mask",
    "dynamic_obstacle_anchor_positions",
    "dynamic_obstacle_anchor_mask",
    "dynamic_obstacle_future_positions",
    "dynamic_obstacle_future_mask",
    "dynamic_obstacle_dimensions",
    "dynamic_obstacle_mask",
    "dynamic_obstacle_positions",
    "dynamic_obstacle_position_mask",
})


def raster_reward_collate(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Stack RL inputs while omitting unrelated variable-size geometry.

    The base dataset intentionally carries every raw obstacle for absolute
    SFT supervision. RL land rewards use fixed raster fields instead, so padding
    those variable polygons/tracks would waste memory and default collation
    would fail whenever two scenes have different geometry sizes.
    """
    if not samples:
        raise ValueError("cannot collate an empty sample list")
    fixed_samples = [
        {key: value for key, value in sample.items() if key not in _VARIABLE_PHYSICAL_GEOMETRY_KEYS}
        for sample in samples
    ]
    batch = default_collate(fixed_samples)
    required = {
        "reward_land_sdf",
        "reward_geodesic",
        "reward_raster_origin",
        "reward_raster_cell_size",
        "reward_geodesic_valid",
    }
    missing = sorted(required - batch.keys())
    if missing:
        raise KeyError("raster reward sample is missing " + ", ".join(missing))
    return batch


class AISRasterRewardDataset(_BaseAISScenarioDataset):
    """Add fixed-shape SDF/geodesic tensors to the established dataset.

    A small per-worker LRU avoids reparsing/rebuilding when the same indexed
    window is revisited during an epoch. It is deliberately process-local so
    DataLoader workers do not need shared mutable state or cache locking.
    """

    def __init__(
        self,
        *args: Any,
        reward_raster_cell_size_m: float = DEFAULT_CELL_SIZE_M,
        reward_raster_half_extent_m: float = DEFAULT_HALF_EXTENT_M,
        reward_land_margin_m: float = 0.0,
        reward_raster_cache_items: int = 32,
        reward_raster_cache_dir: str | None = None,
        **kwargs: Any,
    ) -> None:
        self.reward_raster_cell_size_m = float(reward_raster_cell_size_m)
        self.reward_raster_half_extent_m = float(reward_raster_half_extent_m)
        self.reward_land_margin_m = float(reward_land_margin_m)
        self._reward_raster_spec = RasterFieldSpec(
            cell_size_m=self.reward_raster_cell_size_m,
            half_extent_m=self.reward_raster_half_extent_m,
        )
        super().__init__(
            *args,
            build_reward_rasters=True,
            reward_raster_cell_size_m=self.reward_raster_cell_size_m,
            reward_raster_half_extent_m=self.reward_raster_half_extent_m,
            reward_land_margin_m=self.reward_land_margin_m,
            **kwargs,
        )
        self.reward_raster_cache_items = int(reward_raster_cache_items)
        cache_override = os.environ.get("REWARD_RASTER_CACHE_DIR")
        cache_dir = reward_raster_cache_dir or cache_override
        if cache_dir is None:
            cache_dir = os.path.join(self.scenario_dir, ".reward_raster_cache_v2")
        self.reward_raster_cache_dir = str(Path(cache_dir).expanduser().resolve())
        os.makedirs(self.reward_raster_cache_dir, exist_ok=True)
        values = (
            self.reward_raster_cell_size_m,
            self.reward_raster_half_extent_m,
            self.reward_land_margin_m,
        )
        if (
            not all(np.isfinite(value) for value in values)
            or self.reward_raster_cell_size_m <= 0.0
            or self.reward_raster_half_extent_m <= 0.0
            or self.reward_land_margin_m < 0.0
        ):
            raise ValueError("reward raster dimensions/margin must be finite and valid")
        if self.reward_raster_cache_items < 0:
            raise ValueError("reward_raster_cache_items cannot be negative")
        self._reward_raster_cache: OrderedDict[tuple[Any, ...], dict[str, torch.Tensor]] = OrderedDict()
        self._reward_source_fingerprints: dict[str, tuple[tuple[int, ...], str]] = {}
        self._reward_cache_pid = os.getpid()
        self._reward_cache_lock = threading.Lock()

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_reward_raster_cache"] = OrderedDict()
        state["_reward_source_fingerprints"] = {}
        state["_reward_cache_pid"] = None
        state["_reward_cache_lock"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._reward_raster_cache = OrderedDict()
        self._reward_source_fingerprints = {}
        self._reward_cache_pid = os.getpid()
        self._reward_cache_lock = threading.Lock()

    def _ensure_worker_cache(self) -> None:
        pid = os.getpid()
        if self._reward_cache_pid != pid:
            self._reward_raster_cache = OrderedDict()
            self._reward_source_fingerprints = {}
            self._reward_cache_pid = pid
            self._reward_cache_lock = threading.Lock()

    def _source_fingerprint(self, source_path: str) -> tuple[tuple[int, ...], str]:
        """Return metadata plus a cached content digest for stale detection.

        Stat metadata is checked on every lookup. The XML body is hashed only
        when that metadata changes, avoiding a complete source-file read for
        repeated windows while still detecting same-size rewrites whose mtime
        is restored but whose ctime changes.
        """
        stat = os.stat(source_path)
        signature = (
            int(stat.st_dev),
            int(stat.st_ino),
            int(stat.st_size),
            int(stat.st_mtime_ns),
            int(stat.st_ctime_ns),
        )
        with self._reward_cache_lock:
            cached = self._reward_source_fingerprints.get(source_path)
        if cached is not None and cached[0] == signature:
            return cached
        digest = hashlib.sha256()
        with open(source_path, "rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        fingerprint = (signature, digest.hexdigest())
        with self._reward_cache_lock:
            self._reward_source_fingerprints[source_path] = fingerprint
        return fingerprint

    def _raster_cache_key(self, index: int) -> tuple[Any, ...]:
        mapping = self.index_map[index]
        source_path = str(Path(mapping["file_path"]).expanduser().resolve())
        source_signature, source_digest = self._source_fingerprint(source_path)
        return (
            _RASTER_CACHE_VERSION,
            source_path,
            source_signature,
            source_digest,
            int(mapping["ego_id"]),
            int(mapping.get("start_frame", 0)),
            self.obs_frames,
            self.pred_frames,
            self.reward_raster_cell_size_m,
            self.reward_raster_half_extent_m,
            self.reward_land_margin_m,
        )

    def _raster_cache_path(self, key: tuple[Any, ...]) -> str:
        digest = hashlib.sha256(repr(key).encode("utf-8")).hexdigest()
        return os.path.join(self.reward_raster_cache_dir, digest + ".pt")

    def _valid_cached_raster(self, value: Any, key: tuple[Any, ...]) -> bool:
        if not isinstance(value, dict):
            return False
        if value.get("cache_version") != _RASTER_CACHE_VERSION:
            return False
        if value.get("cache_key") != key:
            return False
        raster = value.get("raster")
        if not isinstance(raster, dict) or not set(_RASTER_KEYS).issubset(raster):
            return False
        sdf = raster["reward_land_sdf"]
        land_mask = raster["reward_land_mask"]
        geodesic = raster["reward_geodesic"]
        expected_size = self._reward_raster_spec.size
        origin = raster["reward_raster_origin"]
        cell_size = raster["reward_raster_cell_size"]
        half_extent = raster["reward_raster_half_extent"]
        geodesic_valid = raster["reward_geodesic_valid"]
        hull_buffer = raster["reward_hull_buffer_m"]
        return (
            torch.is_tensor(sdf)
            and sdf.dtype == torch.float32
            and torch.is_tensor(land_mask)
            and torch.is_tensor(geodesic)
            and geodesic.dtype == torch.float32
            and sdf.ndim == 2
            and tuple(sdf.shape) == (expected_size, expected_size)
            and land_mask.shape == sdf.shape
            and land_mask.dtype == torch.bool
            and geodesic.shape == sdf.shape
            and bool(torch.isfinite(sdf).all())
            and bool((torch.isfinite(geodesic) | torch.isnan(geodesic)).all())
            and torch.is_tensor(origin)
            and origin.dtype == torch.float32
            and origin.shape == (2,)
            and bool(torch.isfinite(origin).all())
            and bool(torch.allclose(
                origin,
                torch.tensor(
                    self._reward_raster_spec.origin_xy,
                    dtype=torch.float32,
                ),
                rtol=0.0,
                atol=1e-5,
            ))
            and torch.is_tensor(cell_size)
            and cell_size.dtype == torch.float32
            and cell_size.numel() == 1
            and bool(torch.isclose(
                cell_size.reshape(()),
                torch.tensor(self.reward_raster_cell_size_m, dtype=torch.float32),
            ))
            and torch.is_tensor(half_extent)
            and half_extent.dtype == torch.float32
            and half_extent.numel() == 1
            and bool(torch.isclose(
                half_extent.reshape(()),
                torch.tensor(self.reward_raster_half_extent_m, dtype=torch.float32),
            ))
            and torch.is_tensor(geodesic_valid)
            and geodesic_valid.dtype == torch.bool
            and geodesic_valid.numel() == 1
            and torch.is_tensor(hull_buffer)
            and hull_buffer.dtype == torch.float32
            and hull_buffer.numel() == 1
            and bool(torch.isfinite(hull_buffer).all())
            and bool((hull_buffer >= 0).all())
        )

    def _load_disk_raster(self, key: tuple[Any, ...]) -> dict[str, torch.Tensor] | None:
        path = self._raster_cache_path(key)
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        except (FileNotFoundError, OSError, RuntimeError, ValueError, TypeError):
            return None
        if not self._valid_cached_raster(payload, key):
            return None
        return payload["raster"]

    def _save_disk_raster(self, key: tuple[Any, ...], raster: dict[str, torch.Tensor]) -> None:
        return  # Disabled disk caching: 1.02M rasters (~1.5TB) exceeds 500GB scratch quota
        path = self._raster_cache_path(key)
        temporary = f"{path}.tmp.{os.getpid()}.{threading.get_ident()}"
        try:
            with open(temporary, "wb") as handle:
                torch.save(
                    {
                        "cache_version": _RASTER_CACHE_VERSION,
                        "cache_key": key,
                        "raster": raster,
                    },
                    handle,
                )
                handle.flush()
                os.fsync(handle.fileno())
            # Multiple workers may compute the same missing key. Atomic replace
            # makes either complete copy valid and never publishes a partial file.
            os.replace(temporary, path)
        finally:
            try:
                if os.path.exists(temporary):
                    os.remove(temporary)
            except OSError:
                pass

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        self._ensure_worker_cache()
        key = self._raster_cache_key(index)
        with self._reward_cache_lock:
            raster = self._reward_raster_cache.pop(key, None)
        if raster is None:
            raster = self._load_disk_raster(key)
        if raster is None:
            sample = super().__getitem__(index)
            raster = {field: sample[field] for field in _RASTER_KEYS}
            self._save_disk_raster(key, raster)
        else:
            # Avoid rebuilding fields on a disk-cache hit while retaining every
            # fixed encoder/traffic output from the local epoch-71 dataset.
            sample = super()._get_sample(index, build_reward_rasters=False)
        if self.reward_raster_cache_items:
            with self._reward_cache_lock:
                self._reward_raster_cache[key] = raster
                while len(self._reward_raster_cache) > self.reward_raster_cache_items:
                    self._reward_raster_cache.popitem(last=False)
        sample.update(raster)
        return sample


__all__ = ["AISRasterRewardDataset", "raster_reward_collate"]
