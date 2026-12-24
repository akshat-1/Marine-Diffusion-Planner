from __future__ import annotations

from pathlib import Path

import pytest

from avoid_cheap import inference
from avoid_cheap import inference_apf_astar


def test_checkpoint_discovery_includes_local_epoch_71_and_prefers_rl(tmp_path, monkeypatch):
    package_dir = tmp_path / "avoid_cheap"
    local_dir = package_dir / "weights"
    pretrain_dir = package_dir / "weights_avoid_cheap"
    rl_dir = package_dir / "weights_avoid_cheap_rl"
    for directory in (local_dir, pretrain_dir, rl_dir):
        directory.mkdir(parents=True, exist_ok=True)
    local = local_dir / "checkpoint_epoch_71.pt"
    pretrain = pretrain_dir / "checkpoint_epoch_99.pt"
    rl = rl_dir / "checkpoint_epoch_1.pt"
    for checkpoint in (local, pretrain, rl):
        checkpoint.touch()

    class Engine:
        def run_inference_engine(self):
            return None

    engine = Engine()
    monkeypatch.setattr(inference_apf_astar, "AVOID_CHEAP_DIR", str(package_dir))
    monkeypatch.setattr(inference_apf_astar, "_load_roadmap_inference", lambda: engine)
    monkeypatch.setattr(inference_apf_astar, "_build_diffusion", lambda device: object())

    inference_apf_astar.configure_apf_astar_runtime()

    assert Path(engine._latest_epoch_checkpoint()) == rl
    rl.unlink()
    assert Path(engine._latest_epoch_checkpoint()) == pretrain
    pretrain.unlink()
    assert Path(engine._latest_epoch_checkpoint()) == local


def test_legacy_run_single_goal_name_delegates_to_safe_engine(monkeypatch):
    calls = []
    monkeypatch.setattr(inference, "configure_apf_astar_runtime", lambda: calls.append("configured"))
    monkeypatch.setattr(
        inference,
        "run_inference_engine",
        lambda *args, **kwargs: (args, kwargs),
    )

    args, kwargs = inference.run_single_goal(
        "scenario.xml",
        goal_x=10.0,
        goal_y=20.0,
        checkpoint_path="checkpoint.pt",
        diffusion_steps=8,
    )

    assert calls == ["configured"]
    assert args == ("scenario.xml",)
    assert kwargs["stages"] == 8
    assert kwargs["allow_legacy_checkpoint"] is False
    with pytest.raises(ValueError, match="model_bundle is unsupported"):
        inference.run_single_goal("scenario.xml", model_bundle=object())
