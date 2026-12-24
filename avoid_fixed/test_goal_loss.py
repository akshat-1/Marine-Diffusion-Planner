"""goal_loss.py must equal train_goal.py's inline objective.  Runs the block extracted from train_goal.py's own
source on the same batch and RNG state.   python -m avoid_fixed.test_goal_loss  (or pytest)"""
import os
import re
import textwrap

import torch

from . import goal_loss as gl
from .model import DpVlaModel
from .utils import (clamp_normalized_goal, compute_ic_rcdl_obstacle_loss, normalize_xy,
                    normalized_velocity_to_physical_waypoints)

SRC = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_goal.py")).read().splitlines(True)


def _block(start_pat, end_pat, include_end=False):
    i = next(k for k, l in enumerate(SRC) if re.search(start_pat, l))
    j = next(k for k in range(i + 1, len(SRC)) if re.search(end_pat, SRC[k]))
    return textwrap.dedent("".join(SRC[i:j + (1 if include_end else 0)]))


def _batch(B=6, seed=1):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)
    hist = r(B, 15, 7) * torch.tensor([200, 200, 3, 1, 1, .05, .5])
    tgt = r(B, 15, 7) * torch.tensor([300, 300, 3, 1, 1, .05, .5])
    return {"ego_history": hist, "ego_target": tgt, "agents_history": r(B, 10, 15, 7) * 300,
            "map_lines": r(B, 20, 20, 2) * 800, "agent_mask": torch.rand(B, 10, generator=g) < .3,
            "map_mask": torch.rand(B, 20, generator=g) < .4, "map_point_mask": torch.rand(B, 20, 20, generator=g) < .2,
            "local_goal": tgt[:, -1, :2] + r(B, 2) * 50, "dt": torch.full((B,), 10.0),
            "ego_length": torch.full((B,), 120.0), "expert_clear": torch.tensor([1, 1, 0, 1, 1, 1][:B]).bool()}


def test_constructors_match_train_goal():
    ns = {"torch": torch, "math": __import__("math")}
    exec("from avoid_fixed.model import DpVlaConfig, DiffusionSDE, NoiseScheduleVP, TimeSampler\n"
         "from avoid_fixed.utils import ZScoreNormalizer\nPRED_FRAMES = 15\ndevice = 'cpu'\n", ns)
    exec(_block(r"config = DpVlaConfig\(", r"^\s*\)\s*$", include_end=True), ns)
    exec(_block(r"state_normalizer = ZScoreNormalizer\(", r"^\s*# Official VP SDE"), ns)
    exec(_block(r"alphas_cumprod = torch.cos", r"^\s*# 3\. Optimizer"), ns)
    mine = gl.make_config()
    for k in ("with_encoder", "hidden_size", "depth", "num_heads", "num_actions", "dim_action", "dim_y", "dim_goal",
              "model_type", "kinematic_type"):
        assert getattr(mine, k) == getattr(ns["config"], k), k
    s, m = gl.make_normalizers("cpu")
    for a, b in ((s, ns["state_normalizer"]), (m, ns["map_normalizer"])):
        for (ka, ta), (kb, tb) in zip(a.state_dict().items(), b.state_dict().items()):
            assert ka == kb and torch.equal(ta, tb)
    a, b = gl.make_diffusion_sde().sde, ns["diffusion_sde"].sde
    tt = torch.linspace(1e-3, 1.0, 257)
    assert torch.equal(a.marginal_alpha(tt), b.marginal_alpha(tt)) and torch.equal(a.marginal_std(tt), b.marginal_std(tt))


def _setup():
    torch.manual_seed(0)
    config = gl.make_config(hidden_size=64, depth=2, num_heads=2)
    model = DpVlaModel(config).eval()
    state, mapn = gl.make_normalizers("cpu")
    return config, model, state, mapn, gl.make_diffusion_sde()


def test_loss_matches_train_goal_block():
    config, model, state, mapn, sde = _setup()
    batch = _batch()
    code = _block(r'ego_target_phys = batch\["ego_target"\]\.to\(', r"if not _all_ranks_finite\(torch\.isfinite\(loss\)")
    code = code.replace("if not _all_ranks_finite(finite_inputs, device, is_distributed):\n    continue\n", "")
    ns = dict(torch=torch, batch=batch, device="cpu", state_normalizer=state, map_normalizer=mapn,
              diffusion_sde=sde, raw_model=model, model=model, config=config, use_amp=False,
              amp_dtype=torch.float32, device_type="cpu", OBSTACLE_LOSS_WEIGHT=0.5, OBSTACLE_BOUNDARY_FACTOR=4.0,
              OBSTACLE_LOSS_NORMALIZATION=10000.0, clamp_normalized_goal=clamp_normalized_goal,
              normalize_xy=normalize_xy, compute_ic_rcdl_obstacle_loss=compute_ic_rcdl_obstacle_loss,
              normalized_velocity_to_physical_waypoints=normalized_velocity_to_physical_waypoints)
    assert "continue" not in code
    with torch.no_grad():
        torch.manual_seed(7)
        exec(code, ns)
        torch.manual_seed(7)
        out = gl.goal_losses(model, model, batch, config=config, state_normalizer=state, map_normalizer=mapn,
                             diffusion_sde=sde, device="cpu", use_amp=False, amp_dtype=torch.float32,
                             device_type="cpu", **gl.OBSTACLE_DEFAULTS)
    for k in ("loss", "loss_vel", "loss_wpt", "loss_goal", "loss_obstacle"):
        assert torch.equal(out[k], ns[k]), (k, out[k], ns[k])
    # fixed (t, noise) path == the random path with the same draws
    with torch.no_grad():
        torch.manual_seed(7)
        acts = state.normalize(batch["ego_target"])[:, :, 2:6]
        t = sde.time_sampler.sample(acts.shape[0]).to(acts.device)
        z = torch.randn_like(acts)
        fixed = gl.goal_losses(model, model, batch, config=config, state_normalizer=state, map_normalizer=mapn,
                               diffusion_sde=sde, device="cpu", use_amp=False, amp_dtype=torch.float32,
                               device_type="cpu", t_cont=t, noise=z, **gl.OBSTACLE_DEFAULTS)
    assert torch.allclose(fixed["loss"], out["loss"], rtol=1e-6, atol=1e-7), (fixed["loss"], out["loss"])
    return float(out["loss"])


if __name__ == "__main__":
    test_constructors_match_train_goal()
    print("constructors OK")
    print("loss OK", test_loss_matches_train_goal_block())
