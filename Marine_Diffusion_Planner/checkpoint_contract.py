"""Checkpoint compatibility contract shared by the training entry points.

The contract is intentionally dependency-free.  Checkpoints are often inspected
before the training stack (and its CUDA dependencies) is available, so the
metadata and validation logic must remain usable with the Python standard
library alone.
"""

CONTRACT_VERSION = 3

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

    return {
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
                "input_units": "m2",
                "divisor_m2": 10000.0,
                "boundary": "four_ego_lengths",
                "boundary_factor": 4.0,
            },
        },
    }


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
        if allow_legacy:
            return False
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


__all__ = ["CONTRACT_VERSION", "checkpoint_metadata", "validate_checkpoint"]
