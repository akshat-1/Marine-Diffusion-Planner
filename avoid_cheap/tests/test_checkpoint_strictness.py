from __future__ import annotations

import copy

import pytest
import torch

from avoid_cheap.checkpoint_contract import (
    CHECKPOINT_CONTRACT_VERSION,
    checkpoint_metadata,
    validate_checkpoint,
)
from avoid_cheap.utils import ExponentialMovingAverage


def _checkpoint(version=CHECKPOINT_CONTRACT_VERSION):
    return {
        "model": {},
        "checkpoint_contract": {
            **checkpoint_metadata(),
            "contract_version": version,
        },
    }


def test_current_contract_is_accepted_and_future_contract_is_always_rejected():
    assert validate_checkpoint(_checkpoint(), allow_legacy=False)
    with pytest.raises(ValueError, match="newer than this code"):
        validate_checkpoint(_checkpoint(CHECKPOINT_CONTRACT_VERSION + 1), allow_legacy=True)


def test_legacy_opt_in_only_accepts_older_versions():
    legacy = _checkpoint(CHECKPOINT_CONTRACT_VERSION - 1)
    assert not validate_checkpoint(legacy, allow_legacy=True)
    with pytest.raises(ValueError, match="contract version"):
        validate_checkpoint(legacy, allow_legacy=False)


@pytest.mark.parametrize("mutation", ["missing", "unexpected", "shape"])
def test_model_load_state_dict_is_strict(mutation):
    model = torch.nn.Sequential(torch.nn.Linear(2, 3), torch.nn.Linear(3, 1))
    state = copy.deepcopy(model.state_dict())
    if mutation == "missing":
        state.pop(next(iter(state)))
    elif mutation == "unexpected":
        state["not_a_parameter"] = torch.zeros(1)
    else:
        key = next(iter(state))
        state[key] = torch.zeros(99)

    with pytest.raises(RuntimeError):
        model.load_state_dict(state, strict=True)


@pytest.mark.parametrize("mutation", ["missing", "unexpected", "shape", "nontensor", "decay"])
def test_ema_restore_rejects_malformed_state(mutation):
    model = torch.nn.Linear(2, 3)
    ema = ExponentialMovingAverage(model)
    state = copy.deepcopy(ema.state_dict())
    first = next(iter(state["shadow"]))
    if mutation == "missing":
        state["shadow"].pop(first)
    elif mutation == "unexpected":
        state["shadow"]["other"] = torch.zeros(1)
    elif mutation == "shape":
        state["shadow"][first] = torch.zeros(99)
    elif mutation == "nontensor":
        state["shadow"][first] = "bad"
    else:
        state["decay"] = float("nan")

    with pytest.raises((RuntimeError, ValueError)):
        ema.load_state_dict(state, strict=True)


def test_optimizer_restore_errors_are_not_silently_ignored():
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters())

    with pytest.raises((ValueError, KeyError, TypeError)):
        optimizer.load_state_dict({"state": {}})
