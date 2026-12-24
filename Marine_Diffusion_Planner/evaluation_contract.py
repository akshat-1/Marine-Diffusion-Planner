"""Shared, dependency-light contracts for evaluation jobs.

The evaluation scripts intentionally keep their result JSON shape unchanged:
the provenance and cache contract live in a sidecar file instead.  This module
also provides the small amount of compatibility glue needed while inference
moves from its original metric names to the versioned result contract.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import subprocess
import tempfile
from typing import Any, Iterable, Mapping, Optional, Sequence


EVALUATION_SCHEMA_VERSION = 2
CHECKPOINT_SCHEMA_VERSION = 2
COLLISION_METRIC_LABEL = "contiguous_reentry_events"


class CacheCompatibilityError(RuntimeError):
    """Raised when a metrics cache does not describe the requested run."""


class CheckpointContractError(ValueError):
    """Raised when a checkpoint is not valid for the evaluation contract."""


def _json_safe(value: Any) -> Any:
    """Convert common config values into deterministic JSON-compatible values."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        values = [_json_safe(v) for v in value]
        return sorted(values) if isinstance(value, set) else values
    if hasattr(value, "item"):
        try:
            return _json_safe(value.item())
        except Exception:
            pass
    return repr(value)


def _canonical_json(value: Any) -> str:
    return json.dumps(_json_safe(value), sort_keys=True, separators=(",", ":"))


def sha256_file(path: os.PathLike[str] | str) -> str:
    """Return the SHA256 digest of a file without loading it all into memory."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _manifest_name(path: os.PathLike[str] | str, root: Optional[str] = None) -> str:
    absolute = os.path.abspath(os.fspath(path))
    if root:
        try:
            return os.path.relpath(absolute, os.path.abspath(root))
        except ValueError:
            pass
    return absolute


def file_manifest(paths: Iterable[os.PathLike[str] | str], root: Optional[str] = None) -> list[dict[str, Any]]:
    """Build a sorted name/hash manifest, recording missing files explicitly."""
    entries = []
    seen = set()
    for path in paths:
        absolute = os.path.abspath(os.fspath(path))
        name = _manifest_name(absolute, root=root)
        if name in seen:
            continue
        seen.add(name)
        try:
            digest = sha256_file(absolute)
            entries.append({"name": name, "sha256": digest})
        except OSError as exc:
            entries.append({"name": name, "sha256": None, "read_error": type(exc).__name__})
    return sorted(entries, key=lambda entry: entry["name"])


def _git_status(repo_root: Optional[str], paths: Optional[Iterable[str]] = None) -> str:
    try:
        command = [
            "git", "-C", repo_root or os.getcwd(), "status", "--porcelain", "--untracked-files=all"
        ]
        if paths:
            command.extend(["--", *[os.path.abspath(os.fspath(path)) for path in paths]])
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
        )
        return completed.stdout if completed.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def source_fingerprint(paths: Iterable[os.PathLike[str] | str], root: Optional[str] = None) -> tuple[list[dict[str, Any]], str]:
    """Hash selected source files and return both manifest and aggregate digest."""
    manifest = file_manifest(paths, root=root)
    digest = hashlib.sha256(_canonical_json(manifest).encode("utf-8")).hexdigest()
    return manifest, digest


def evaluation_source_files(*script_paths: os.PathLike[str] | str) -> list[str]:
    """Return the runtime source set used to fingerprint evaluation results."""
    base = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(base, "evaluation_contract.py"),
        os.path.join(base, "checkpoint_contract.py"),
        os.path.join(base, "inference.py"),
        os.path.join(base, "model", "modeling_dp_vla.py"),
        os.path.join(base, "model", "configuration_dp_vla.py"),
        os.path.join(base, "model", "diffusion_utils", "diffusion_sde.py"),
        os.path.join(base, "model", "diffusion_utils", "dpm_solver_pytorch.py"),
        os.path.join(base, "utils", "__init__.py"),
        os.path.join(base, "model", "dit", "decoder.py"),
        os.path.join(base, "model", "dit", "DiT.py"),
    ]
    candidates.extend(os.path.abspath(os.fspath(path)) for path in script_paths)
    return list(dict.fromkeys(candidates))


def build_evaluation_metadata(
    *,
    checkpoint_path: Optional[os.PathLike[str] | str],
    scenario_paths: Iterable[os.PathLike[str] | str],
    config: Mapping[str, Any],
    seed: int,
    use_ema: bool,
    source_files: Iterable[os.PathLike[str] | str],
    repo_root: Optional[str] = None,
    extra: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Create immutable provenance for a metrics JSON sidecar."""
    checkpoint_abs = os.path.abspath(os.fspath(checkpoint_path)) if checkpoint_path else None
    checkpoint_hash = sha256_file(checkpoint_abs) if checkpoint_abs and os.path.isfile(checkpoint_abs) else None
    source_files = list(source_files)
    source_manifest, code_fingerprint = source_fingerprint(source_files, root=repo_root)
    git_status = _git_status(repo_root, source_files)
    dirty_fingerprint = hashlib.sha256(
        (git_status + "\n" + code_fingerprint).encode("utf-8")
    ).hexdigest()
    metadata = {
        "schema_version": EVALUATION_SCHEMA_VERSION,
        "kind": "maritime_swarm_evaluation",
        "checkpoint_path": checkpoint_abs,
        "checkpoint_sha256": checkpoint_hash,
        "file_manifest": file_manifest(scenario_paths, root=repo_root),
        "config": _json_safe(dict(config)),
        "seed": int(seed),
        "ema": bool(use_ema),
        "code_source_manifest": source_manifest,
        "code_fingerprint": code_fingerprint,
        "git_dirty": bool(git_status.strip()),
        "git_dirty_fingerprint": dirty_fingerprint,
    }
    try:
        revision = subprocess.run(
            ["git", "-C", repo_root or os.getcwd(), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=False,
        )
        metadata["git_revision"] = revision.stdout.strip() if revision.returncode == 0 else None
    except OSError:
        metadata["git_revision"] = None
    if extra:
        metadata["extra"] = _json_safe(dict(extra))
    return metadata


def metadata_mismatches(expected: Mapping[str, Any], actual: Mapping[str, Any]) -> list[str]:
    """Return top-level metadata fields that differ."""
    keys = sorted(set(expected) | set(actual))
    return [key for key in keys if _json_safe(expected.get(key)) != _json_safe(actual.get(key))]


def load_compatible_cache(
    metrics_path: os.PathLike[str] | str,
    metadata_path: os.PathLike[str] | str,
    expected_metadata: Mapping[str, Any],
    *,
    recompute: bool = False,
    allow_scenario_growth: bool = False,
) -> Optional[Any]:
    """Load a cache when its sidecar matches, allowing appended scenarios.

    With ``allow_scenario_growth=True``, the existing scenario manifest may be
    a strict prefix/subset of the requested manifest, but every old file entry
    must still exist unchanged. All runtime, checkpoint, and configuration
    metadata must remain identical.
    """
    if recompute or not os.path.exists(metrics_path):
        return None
    if not os.path.exists(metadata_path):
        raise CacheCompatibilityError(
            f"Metrics cache '{metrics_path}' has no provenance sidecar; rerun with recompute enabled."
        )
    try:
        with open(metadata_path, "r", encoding="utf-8") as handle:
            actual_metadata = json.load(handle)
    except Exception as exc:
        raise CacheCompatibilityError(
            f"Cannot read cache provenance '{metadata_path}'; rerun with recompute enabled."
        ) from exc
    if not isinstance(actual_metadata, dict):
        raise CacheCompatibilityError("Invalid cache sidecar; recompute required")
    metrics_hash = actual_metadata.pop("metrics_sha256", None)
    if allow_scenario_growth:
        mismatches = metadata_mismatches(
            expected_metadata,
            actual_metadata,
        )
        mismatches = [mismatch for mismatch in mismatches if mismatch != "file_manifest"]
        old_manifest = actual_metadata.get("file_manifest")
        new_manifest = expected_metadata.get("file_manifest")
        if not isinstance(old_manifest, list) or not isinstance(new_manifest, list):
            mismatches.append("file_manifest")
        else:
            new_by_name = {entry.get("name"): entry for entry in new_manifest}
            manifest_changed = any(
                not isinstance(entry, dict)
                or entry.get("name") not in new_by_name
                or new_by_name[entry.get("name")] != entry
                for entry in old_manifest
            )
            if manifest_changed:
                mismatches.append("file_manifest_changed")
    else:
        mismatches = metadata_mismatches(expected_metadata, actual_metadata)
    if mismatches:
        raise CacheCompatibilityError(
            "Stale evaluation cache rejected; mismatched metadata fields: "
            + ", ".join(mismatches)
            + ". Rerun with recompute enabled."
        )
    if metrics_hash != sha256_file(metrics_path):
        raise CacheCompatibilityError("Metrics/sidecar digest mismatch; recompute required")
    try:
        with open(metrics_path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError) as exc:
        raise CacheCompatibilityError("Invalid metrics JSON; recompute required") from exc


def _atomic_write(path: os.PathLike[str] | str, content: str) -> None:
    target = os.path.abspath(os.fspath(path))
    directory = os.path.dirname(target) or os.curdir
    fd, temporary = tempfile.mkstemp(prefix=".evaluation_", suffix=".tmp", dir=directory, text=True)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def save_results_with_metadata(
    metrics_path: os.PathLike[str] | str,
    metadata_path: os.PathLike[str] | str,
    results: Any,
    metadata: Mapping[str, Any],
) -> None:
    """Atomically save the legacy-shaped metrics JSON and its sidecar."""
    content = json.dumps(_json_safe(results), indent=2, allow_nan=False) + "\n"
    sidecar = dict(metadata, metrics_sha256=hashlib.sha256(content.encode("utf-8")).hexdigest())
    _atomic_write(metrics_path, content)
    _atomic_write(metadata_path, json.dumps(_json_safe(sidecar), indent=2, sort_keys=True) + "\n")


def validate_checkpoint(checkpoint: Mapping[str, Any], *, allow_legacy: bool = False) -> None:
    """Validate schema-2 checkpoints, rejecting legacy checkpoints by default."""
    from checkpoint_contract import validate_checkpoint as validate
    try:
        # False means explicit legacy opt-in was accepted, not validation failure.
        validate(checkpoint, allow_legacy=allow_legacy)
    except ValueError as exc:
        raise CheckpointContractError(str(exc)) from exc
    if not isinstance(get_online_state_dict(checkpoint), Mapping):
        raise CheckpointContractError("Checkpoint does not contain an online model state_dict")


def get_online_state_dict(checkpoint: Mapping[str, Any]) -> Optional[Mapping[str, Any]]:
    """Find the online weights across legacy and schema-2 field names."""
    for key in ("model", "state_dict", "model_state_dict", "online_state_dict"):
        value = checkpoint.get(key)
        if isinstance(value, Mapping):
            return value
    return None


def get_ema_shadow(checkpoint: Mapping[str, Any]) -> Optional[Mapping[str, Any]]:
    """Find EMA shadow weights without assuming the EMA wrapper shape."""
    ema = checkpoint.get("ema")
    if isinstance(ema, Mapping):
        for key in ("shadow", "shadow_state_dict", "state_dict"):
            value = ema.get(key)
            if isinstance(value, Mapping):
                return value
    for key in ("ema_shadow", "ema_state_dict"):
        value = checkpoint.get(key)
        if isinstance(value, Mapping):
            return value
    return None


def load_checkpoint_file(path: os.PathLike[str] | str, *, device: Any = "cpu", allow_legacy: bool = False) -> Mapping[str, Any]:
    """Load and validate a torch checkpoint; torch remains an optional import here."""
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - evaluation itself requires torch
        raise CheckpointContractError("PyTorch is required to load a model checkpoint") from exc
    checkpoint = torch.load(path, map_location=device)
    validate_checkpoint(checkpoint, allow_legacy=allow_legacy)
    return checkpoint


def load_model_weights(model: Any, checkpoint: Mapping[str, Any], *, use_ema: bool = False) -> None:
    """Load online weights first, then overlay EMA keys when requested.

    Overlaying is important for RL checkpoints whose EMA intentionally omits
    frozen encoder parameters: those parameters remain populated from the
    online state dict instead of being left randomly initialized.
    """
    online = get_online_state_dict(checkpoint)
    if online is None:
        raise CheckpointContractError("No online model weights found in checkpoint")
    model.load_state_dict(online, strict=False)
    if use_ema:
        shadow = get_ema_shadow(checkpoint)
        if shadow is None:
            raise CheckpointContractError("--use-ema requested but checkpoint has no EMA shadow state_dict")
        if not shadow or set(shadow) - set(online):
            raise CheckpointContractError("EMA shadow is empty or contains unknown online parameter keys")
        model.load_state_dict(shadow, strict=False)


def checkpoint_model_kwargs(checkpoint: Mapping[str, Any], defaults: Mapping[str, Any]) -> dict[str, Any]:
    """Merge schema-2 model kwargs while ignoring unrelated checkpoint metadata."""
    allowed = {
        "encoder_name", "with_encoder", "hidden_size", "depth", "num_heads",
        "num_actions", "dim_action", "dim_y", "dim_goal", "mlp_ratio", "cfg_scale",
        "model_type", "kinematic_type", "lora_r", "lora_alpha", "lora_dropout",
    }
    merged = {key: value for key, value in defaults.items() if key in allowed}
    raw = checkpoint.get("model_config", checkpoint.get("config"))
    if isinstance(raw, Mapping):
        merged.update({key: raw[key] for key in allowed if key in raw})
    return merged


def failed_outcome(xml_path: os.PathLike[str] | str, error: str, *, exception: Optional[BaseException] = None, **context: Any) -> dict[str, Any]:
    """Create an explicit failed record for a selected scenario."""
    record = {
        "xml_path": os.fspath(xml_path),
        "status": "failed",
        "processing_failed": True,
        "goal_failed": True,
        "evaluation_failed": True,
        "failure_reason": "processing_error",
        "error": str(error),
        "error_type": type(exception).__name__ if exception is not None else None,
        "collision_metric": COLLISION_METRIC_LABEL,
    }
    for key in (
        "final_goal_dist", "min_goal_dist", "static_collisions", "dynamic_collisions",
        "total_collisions", "static_collision_timesteps", "dynamic_collision_timesteps",
        "static_unique_obstacles", "dynamic_unique_obstacles", "min_static_clearance_m",
        "min_dynamic_clearance_m", "environment_extrapolated_steps", "predicted_steps",
        "ego_id", "goal_source", "goal_target_pos", "dt", "arrival_reached",
        "goal_region_reached", "goal_reached",
    ):
        record[key] = None
    record["termination_reason"] = "processing_error"
    record.update(_json_safe(context))
    return record


def normalize_inference_result(
    result: Optional[Mapping[str, Any]],
    xml_path: os.PathLike[str] | str,
    *,
    arrival_dist: Optional[float] = None,
    exception: Optional[BaseException] = None,
    error: Optional[str] = None,
) -> dict[str, Any]:
    """Normalize old/new inference results without changing existing record keys."""
    if exception is not None or result is None:
        return failed_outcome(
            xml_path,
            error or (str(exception) if exception is not None else "inference returned None"),
            exception=exception,
        )
    if not isinstance(result, Mapping):
        return failed_outcome(xml_path, f"inference returned {type(result).__name__}, expected mapping")

    record = dict(result)
    record["xml_path"] = os.fspath(xml_path)
    engine_status = record.get("status")
    status_text = str(engine_status or "success").lower()
    processing_failed = bool(record.get("processing_failed")) or status_text in {"failed", "error", "failure"}
    if record.get("error"):
        processing_failed = True

    arrival_reached = record.get("arrival_reached")
    goal_region_reached = record.get("goal_region_reached")
    if arrival_reached is None and record.get("final_goal_dist") is not None and arrival_dist is not None:
        try:
            arrival_reached = float(record["final_goal_dist"]) <= float(arrival_dist)
        except (TypeError, ValueError):
            arrival_reached = None
    goal_reached = arrival_reached if arrival_reached is not None else goal_region_reached
    goal_failed = processing_failed or goal_reached is not True
    collision_failed = any((_numeric(record.get(key)) or 0) > 0 for key in (
        "total_collisions", "static_collisions", "dynamic_collisions"
    ))

    record.setdefault("status", "success" if not processing_failed else "failed")
    record["engine_status"] = engine_status
    record["processing_failed"] = processing_failed
    record["goal_failed"] = goal_failed
    record["collision_failed"] = collision_failed
    record["evaluation_failed"] = goal_failed or collision_failed
    record["arrival_reached"] = arrival_reached
    record["goal_region_reached"] = goal_region_reached
    record["goal_reached"] = goal_reached
    record["collision_metric"] = COLLISION_METRIC_LABEL
    record.setdefault("error", None)
    if processing_failed:
        record["status"] = "failed"
        record.setdefault("failure_reason", "processing_error")
    elif goal_failed:
        record["status"] = "goal_failed"
        record.setdefault("failure_reason", "goal_not_reached")
    elif collision_failed:
        record["status"] = "collision_failed"
        record.setdefault("failure_reason", "collision_events")
    else:
        record.setdefault("failure_reason", None)

    # New names are optional so old inference output remains readable.
    for key in (
        "ego_id", "goal_source", "goal_target_pos", "dt", "termination_reason",
        "min_goal_dist", "static_collision_timesteps", "dynamic_collision_timesteps",
        "static_unique_obstacles", "dynamic_unique_obstacles", "min_static_clearance_m",
        "min_dynamic_clearance_m", "environment_extrapolated_steps",
    ):
        record.setdefault(key, None)
    for key in ("static_collisions", "dynamic_collisions", "total_collisions", "predicted_steps"):
        record.setdefault(key, None)
    return _json_safe(record)


def _numeric(value: Any) -> Optional[float]:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    if isinstance(value, (list, tuple, set)):
        return float(len(value))
    return None


def processing_records(records: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [record for record in records if not bool(record.get("processing_failed"))
            and record.get("status") not in {"failed", "error", "failure"} and not record.get("error")]


def is_evaluation_failure(record: Mapping[str, Any], arrival_dist: Optional[float] = None) -> bool:
    if bool(record.get("processing_failed")) or record.get("status") in {"failed", "error", "failure"} or record.get("error"):
        return True
    if any((_numeric(record.get(key)) or 0) > 0 for key in ("total_collisions", "static_collisions", "dynamic_collisions")):
        return True
    if record.get("evaluation_failed") is not None:
        return bool(record["evaluation_failed"])
    if record.get("goal_failed") is not None:
        return bool(record["goal_failed"])
    if record.get("arrival_reached") is not None:
        return not bool(record["arrival_reached"])
    if arrival_dist is not None and record.get("final_goal_dist") is not None:
        try:
            return float(record["final_goal_dist"]) > float(arrival_dist)
        except (TypeError, ValueError):
            pass
    return False


def summarize_records(records: Sequence[Mapping[str, Any]], *, arrival_dist: Optional[float] = None) -> dict[str, Any]:
    """Compute coverage/failure counts and numeric collision averages."""
    processed = processing_records(records)
    numeric = [record for record in processed if record.get("total_collisions") is not None]
    failures = [record for record in records if is_evaluation_failure(record, arrival_dist=arrival_dist)]
    processing_failure_count = len(records) - len(processed)
    goal_failure_count = processing_failure_count + sum(
        bool(record.get("goal_failed", record.get("arrival_reached") is not True)) for record in processed
    )

    def average(key: str) -> float:
        values = [_numeric(record.get(key)) for record in numeric]
        values = [value for value in values if value is not None]
        return sum(values) / len(values) if values else 0.0

    return {
        "selected": len(records),
        "evaluated": len(processed),
        "numeric_evaluated": len(numeric),
        "processing_failures": processing_failure_count,
        "goal_failures": goal_failure_count,
        "failures": len(failures),
        "coverage": len(processed) / len(records) if records else 0.0,
        "failure_rate": len(failures) / len(records) if records else 0.0,
        "avg_total_collisions": average("total_collisions"),
        "avg_static_collisions": average("static_collisions"),
        "avg_dynamic_collisions": average("dynamic_collisions"),
    }


def validate_checkpoint_file(path: os.PathLike[str] | str, *, allow_legacy: bool = False) -> None:
    """Validate a checkpoint path without exposing torch to callers."""
    load_checkpoint_file(path, allow_legacy=allow_legacy)


def seed_evaluation(seed: int, xml_path: str, mode: str = "") -> int:
    """Use a path-stable per-run seed so resumed jobs reproduce uninterrupted jobs."""
    run_seed = derived_run_seed(seed, xml_path, mode)
    import numpy as np
    import torch
    random.seed(run_seed)
    np.random.seed(run_seed)
    torch.manual_seed(run_seed)
    return run_seed


def derived_run_seed(seed: int, xml_path: str, mode: str = "") -> int:
    """Return a stable uint32 seed for a scenario/mode subprocess."""
    digest = hashlib.sha256(f"{seed}:{os.path.abspath(xml_path)}:{mode}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def validate_case_records(results: Any, cases: Mapping[str, Sequence[str]]) -> None:
    """Reject duplicate/unselected cache records while permitting resumable prefixes."""
    if not isinstance(results, dict) or set(results) - set(cases):
        raise CacheCompatibilityError("Invalid cached cases; recompute required")
    for case, records in results.items():
        if not isinstance(records, list) or any(not isinstance(record, dict) for record in records):
            raise CacheCompatibilityError("Invalid cached records; recompute required")
        paths = [record.get("xml_path") for record in records]
        if len(set(paths)) != len(paths) or set(paths) - set(cases[case]):
            raise CacheCompatibilityError("Duplicate or unselected cache records; recompute required")
        if any("processing_failed" not in record or "evaluation_failed" not in record for record in records):
            raise CacheCompatibilityError("Incomplete outcome contract; recompute required")
