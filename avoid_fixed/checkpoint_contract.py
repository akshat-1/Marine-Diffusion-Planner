"""Checkpoint compatibility contract shared by the training entry points.

The contract is intentionally dependency-free.  Checkpoints are often inspected
before the training stack (and its CUDA dependencies) is available, so the
metadata and validation logic must remain usable with the Python standard
library alone.
"""

import os

# State sign convention (see FIXES.md "Mirrored sway / yaw-rate signs").
# The scenario XMLs written by scenerio_gen/aisdatageneratoroffline.py store
#   velocity_y = sog * sin(COG - HDG)      -> sway, POSITIVE TO STARBOARD (nautical)
#   yaw_rate   = d(HDG_nautical)/dt        -> POSITIVE CLOCKWISE (nautical)
# while orientation = 90deg - HDG is the math (counter-clockwise) angle.  Contract <= 5 read
# both as counter-clockwise quantities, which mirrored every drift and flipped every yaw rate.
#   ccw              (default) negate both on read: sway +port, yaw rate +CCW, consistent with
#                    orientation, positions, anchor_planner and reward_fn.   -> contract 6
#   legacy_mirrored  the old reading, ONLY to evaluate/compare contract-5 checkpoints.
STATE_SIGNS = os.environ.get("AVOID_FIXED_STATE_SIGNS", "ccw").strip().lower()
if STATE_SIGNS not in ("ccw", "legacy_mirrored"):
    raise ValueError(f"AVOID_FIXED_STATE_SIGNS must be 'ccw' or 'legacy_mirrored', got {STATE_SIGNS!r}")
LEGACY_STATE_SIGNS = STATE_SIGNS == "legacy_mirrored"
SCENARIO_SWAY_SIGN = 1.0 if LEGACY_STATE_SIGNS else -1.0       # multiplies scenario velocity_y
SCENARIO_YAW_RATE_SIGN = 1.0 if LEGACY_STATE_SIGNS else -1.0   # multiplies scenario yaw_rate

# Versioned semantics for this standalone 7D package.
CONTRACT_VERSION = 5 if LEGACY_STATE_SIGNS else 6
CHECKPOINT_CONTRACT_VERSION = CONTRACT_VERSION

_LEGACY_GUIDANCE = (
    "This checkpoint uses the legacy mathematical contract. Retrain it with the "
    "current trainer to produce a compatible checkpoint; use "
    "--allow-legacy-checkpoint only when deliberately fine-tuning a legacy model."
)


def checkpoint_metadata():
    """Return a new description of the model/action/loss checkpoint contract.

    A fresh nested dictionary is returned on every call so callers can safely
    add run-specific fields without changing metadata for later checkpoints.
    """

    meta = {
        "contract_version": CONTRACT_VERSION,
        "action_frame": "fixed_anchor",
        "action_channels": ["vx", "vy", "relative_heading", "yaw_rate"],
        "action_normalization": {
            "kind": "z_score",
            "state_channel_slice": "2:6",
            "state_channels": [2, 3, 4, 5],
            "physical_velocity_channels": ["vx", "vy"],
        },
        "diffusion_timestep": {
            "kind": "continuous",
            "prediction": "x_start",
            "sample_time": "t_continuous",
            "model_input": "diffusion_sde.model_input_time(t_continuous)",
        },
        "diffusion_timestep_mapping": (
            "t_model = diffusion_sde.model_input_time(t_continuous)"
        ),
        "normalizers": {
            "state": {
                "kind": "z_score",
            "mean": [0.0, 0.0, 3.5, 0.0, 0.0, 0.0, 0.0],
            "std": [100.0, 100.0, 3.0, 1.0, 1.0, 0.05, 0.5],
            "position_channels": [0, 1],
            "action_channels": [2, 3, 4, 5],
            "context_channels": [
                "x", "y", "vx_anchor", "vy_anchor",
                "relative_heading", "yaw_rate", "drift_angle",
            ],
            },
            "map": {
                "kind": "z_score",
                "mean": [0.0, 0.0],
                "std": [2000.0, 2000.0],
            },
        },
        "physical_spatial_loss": {
            "coordinate_units": "meters",
            "residual_scale_m": 100.0,
            "normalized_squared_scale_m2": 10000.0,
            "waypoint": {
                "helper": "physical_waypoint_loss",
                "scale_m": 100.0,
                "divisor_m2": 10000.0,
            },
            "goal": {
                "helper": "physical_waypoint_loss",
                "scale_m": 100.0,
                "divisor_m2": 10000.0,
            },
            "obstacle": {
                "helper": "compute_ic_rcdl_obstacle_loss",
                "input_units": "metres",
                "geometry": "capped_conditioning_map_against_expert_path",
                "aggregation": "relative_clearance_deficit_per_sample_then_batch_mean",
                "margin": "boundary_factor_times_ego_length",
                "boundary_factor_default": 4.0,
                "padding": "map_and_map_point_masks",
                "normalization": "squared_deficit_divided_by_10000",
            },
        },
        "clearance_supervision": {
            "kind": "relative_ic_rcdl_capped_map",
            "ego_dimensions": ["length"],
            "context_feature_dim": 7,
            "raw_geometry_is_variable_size": False,
            "raw_geometry_is_separate_from_conditioning_caps": False,
            "conditioning_geometry_is_augmented": True,
            "supervision_geometry_is_conditioning_map": True,
            "uses_dynamic_geometry": False,
            "obstacle_loss_weight_default": 0.5,
            "boundary_factor_default": 4.0,
            "normalization_default": 10000.0,
        },
    }
    if not LEGACY_STATE_SIGNS:
        meta["state_sign_convention"] = {
            "sway": "port_positive (scenario velocity_y negated)",
            "yaw_rate": "ccw_positive (scenario yaw_rate negated)",
        }
    return meta


def _legacy_error(reason):
    return ValueError(f"{reason} {_LEGACY_GUIDANCE}")


def _get_metadata(checkpoint):
    """Read the canonical key, accepting the short-lived generic alias."""

    metadata = checkpoint.get("checkpoint_contract")
    if metadata is None:
        metadata = checkpoint.get("metadata")
    return metadata


def validate_checkpoint(checkpoint, allow_legacy=False):
    """Validate a checkpoint against the current mathematical contract.

    Returns ``True`` for a current checkpoint.  When ``allow_legacy`` is true,
    a checkpoint without current metadata or with an older contract version is
    explicitly accepted and returns ``False``.  By default those checkpoints
    raise a clear error so a trainer cannot silently restart or mix contracts.
    """

    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint must be a dictionary containing checkpoint metadata.")

    metadata = _get_metadata(checkpoint)
    if not isinstance(metadata, dict):
        if allow_legacy:
            return False
        raise _legacy_error("Checkpoint has no checkpoint_contract metadata.")

    version = metadata.get("contract_version")
    if version != CONTRACT_VERSION:
        is_older = isinstance(version, int) and not isinstance(version, bool) and version < CONTRACT_VERSION
        is_future = isinstance(version, int) and not isinstance(version, bool) and version > CONTRACT_VERSION
        if allow_legacy and is_older:
            return False
        if version == 5 and not LEGACY_STATE_SIGNS:
            raise ValueError(
                "Checkpoint uses contract 5, trained on MIRRORED sway / yaw-rate signs (see FIXES.md). "
                "Retrain on contract 6, or set AVOID_FIXED_STATE_SIGNS=legacy_mirrored to evaluate it "
                "with the data convention it was trained on."
            )
        if is_future:
            raise ValueError(
                f"Checkpoint contract version {version} is newer than this code "
                f"(version {CONTRACT_VERSION}); upgrade avoid_fixed before loading it."
            )
        raise _legacy_error(
            f"Checkpoint contract version {version!r} is not supported; "
            f"expected version {CONTRACT_VERSION}."
        )

    expected = checkpoint_metadata()
    missing = [key for key in expected if key not in metadata]
    if missing:
        raise ValueError(
            "Checkpoint contract metadata is incomplete; missing "
            f"{', '.join(missing)}. {_LEGACY_GUIDANCE}"
        )

    # Versioned metadata must describe the exact current semantics.  This
    # catches a hand-edited or partially migrated checkpoint even when its
    # numeric version was copied forward.
    for key in expected:
        if metadata.get(key) != expected[key]:
            raise ValueError(
                f"Checkpoint contract metadata field {key!r} does not match "
                f"contract version {CONTRACT_VERSION}. {_LEGACY_GUIDANCE}"
            )

    return True


__all__ = [
    "LEGACY_STATE_SIGNS",
    "SCENARIO_SWAY_SIGN",
    "SCENARIO_YAW_RATE_SIGN",
    "STATE_SIGNS",
    "CHECKPOINT_CONTRACT_VERSION",
    "CONTRACT_VERSION",
    "checkpoint_metadata",
    "validate_checkpoint",
]
