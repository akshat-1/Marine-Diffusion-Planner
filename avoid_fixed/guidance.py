"""Sampling-time land guidance for the x_start diffusion planner (2026-12-15).

At every denoising step the model's clean-trajectory prediction x0_hat is moved by a few normalised-gradient steps down
the land barrier of the v5 rule (tier buffer B = 4L / 2L / confined L from the start clearance, goal corridor when the
goal lies inside the buffer), optionally plus a pull towards the goal.  Held-out test (8,871 winnable + corridor
scenes, eta 0.3 x 8 steps): safe_reach 27.6% -> 79.6%, violation 69.6% -> 8.3%, reached 87.3% -> 83.6%.
Goal pull (select_v5, 1,304 scenes): 0.3x8 -> 0.3x8g0.5 safe_reach 75.0% -> 84.1%, reached 81.1% -> 96.4%; best-of-4
(0.3x8g0.5n4) 88.0% / 97.6% at 2.4x the sampling cost.  Default everywhere: 0.3x8g0.5 (one plan per sample).

All callers (train_midtrain_v2 eval modes, eval_buffer, train_rl candidate slots) use this module so guidance is
identical everywhere.  The caller supplies ``clearance_fn(points [B, N, 2]) -> centre clearance [B, N]`` for its own
raster layout.

Spec strings (``parse_spec``): "0" / "" = off; "<eta>x<iters>" e.g. "0.3x8"; optional "g<w>" goal-pull weight and
"n<N>" best-of-N candidates, e.g. "0.3x8g0.5n4".
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import torch

from .buffer_rule import corridor_required, hull_radius, tier_buffer
from .utils import normalized_velocity_to_physical_waypoints

__all__ = ["GuideSpec", "parse_spec", "path_points", "barrier_loss", "rule_margin", "rule_terms", "land_guide",
           "pick_best"]


@dataclass(frozen=True)
class GuideSpec:
    eta: float = 0.0          # normalised step size in x0 space (per guidance iteration)
    iters: int = 0            # guidance iterations per denoising step
    goal_w: float = 0.0       # weight of the goal-pull term relative to the land barrier
    best_of: int = 1          # sample N guided plans per scene and keep the best (pick_best)

    @property
    def on(self) -> bool:
        return self.eta > 0 and self.iters > 0

    def __str__(self) -> str:
        if not self.on and self.best_of <= 1:
            return "0"
        s = f"{self.eta:g}x{self.iters}" if self.on else "0"
        if self.goal_w:
            s += f"g{self.goal_w:g}"
        if self.best_of > 1:
            s += f"n{self.best_of}"
        return s


def parse_spec(s: str | None) -> GuideSpec:
    s = (s or "").strip()
    if s in ("", "0", "off", "none"):
        return GuideSpec()
    m = re.fullmatch(r"(?:(?P<eta>[0-9.]+)x(?P<it>\d+)|0)(?:g(?P<g>[0-9.]+))?(?:n(?P<n>\d+))?", s)
    if not m:
        raise ValueError(f"bad guidance spec {s!r}; expected e.g. '0.3x8', '0.3x8g0.5', '0.3x8n4'")
    return GuideSpec(eta=float(m["eta"] or 0.0), iters=int(m["it"] or 0), goal_w=float(m["g"] or 0.0),
                     best_of=int(m["n"] or 1))


def path_points(wpt: torch.Tensor, sub: int) -> torch.Tensor:
    """Anchor + waypoints + ``sub`` interior points per segment: [B, 1 + 15 * (sub + 1), 2] (as train_midtrain_v2)."""
    anchor = torch.zeros_like(wpt[:, :1])
    pts = torch.cat([anchor, wpt], dim=1)
    seg_a, seg_b = pts[:, :-1], pts[:, 1:]
    fr = torch.linspace(0.0, 1.0, sub + 2, device=wpt.device, dtype=wpt.dtype)[1:]
    inner = seg_a[:, :, None] + fr[None, None, :, None] * (seg_b - seg_a)[:, :, None]
    return torch.cat([anchor, inner.reshape(wpt.shape[0], -1, 2)], dim=1)


def _required(pts, L_eff, tier, goal_xy, goal_clr):
    B = tier_buffer(L_eff, tier).clamp_min(1.0)[:, None]
    dist = torch.sqrt(((pts - goal_xy[:, None].to(pts.dtype)) ** 2).sum(-1) + 1e-6)
    return corridor_required(dist, B, goal_clr[:, None]), B


def barrier_loss(wpt, clearance_fn, L_eff, tier, goal_xy, goal_clr, sub=4):
    """Per-row per-waypoint barrier [B] (identical to train_midtrain_v2.barrier_terms(per_waypoint=True) with the goal
    corridor): sum over points of (relu(required + hull radius - clearance) / B)^2 * 15 / (sub + 1 points per segment)."""
    pts = path_points(wpt, sub)
    d = clearance_fn(pts)
    req, B = _required(pts, L_eff, tier, goal_xy, goal_clr)
    deficit = torch.relu(req + hull_radius(L_eff)[:, None] - d) / B
    bar = deficit.square().mean(dim=1) * (deficit.shape[1] / (sub + 1))
    return bar * (tier > 0)


def rule_margin(wpt, clearance_fn, L_eff, tier, goal_xy, goal_clr, sub=4):
    """[B] min over the path of (hull-edge clearance - required clearance, corridor rule); >= 0 <=> compliant."""
    pts = path_points(wpt, sub)
    d = clearance_fn(pts) - hull_radius(L_eff)[:, None]
    req, _ = _required(pts, L_eff, tier, goal_xy, goal_clr)
    return (d - req).amin(dim=1)


def rule_terms(wpt, clearance_fn, L_eff, tier, goal_xy, goal_clr, sub=4):
    """For the RL reward (reward_fn rule_margin_m / rule_deficit): [B] margin (as rule_margin; +inf where tier 0, i.e.
    the rule does not apply) and [B] mean deficit over the path points of relu(required + hull radius - clearance) / B
    (0 where tier 0)."""
    pts = path_points(wpt, sub)
    d = clearance_fn(pts) - hull_radius(L_eff)[:, None]
    req, B = _required(pts, L_eff, tier, goal_xy, goal_clr)
    act = tier > 0
    margin = torch.where(act, (d - req).amin(dim=1), torch.full_like(d[:, 0], float("inf")))
    deficit = torch.where(act, (torch.relu(req - d) / B).mean(dim=1), torch.zeros_like(d[:, 0]))
    return margin, deficit


def reach_tolerance(goal_xy):
    """Goal reached <=> final-waypoint error < max(0.1 * goal distance, 50 m) (same as every eval in the project)."""
    return torch.clamp(0.1 * goal_xy.norm(dim=-1), min=50.0)


def land_guide(spec: GuideSpec, clearance_fn, L_eff, tier, goal_xy, goal_clr, dt, state_norm, sub=4):
    """Callable x0_hat -> guided x0_hat for DpVlaModel.generate(x0_guide=...), or None when the spec is off.
    Rows already compliant (barrier 0) and inside the goal tolerance are left untouched."""
    if not spec.on:
        return None
    tol = reach_tolerance(goal_xy)

    def guide(x0):
        with torch.enable_grad(), torch.autocast(x0.device.type, enabled=False):
            x = x0.detach().float()
            for _ in range(spec.iters):
                x = x.requires_grad_(True)
                w = normalized_velocity_to_physical_waypoints(x, state_norm, dt, detach_window_size=x.shape[1])
                loss = barrier_loss(w, clearance_fn, L_eff, tier, goal_xy, goal_clr, sub)
                if spec.goal_w > 0:
                    miss = torch.relu((w[:, -1] - goal_xy).norm(dim=-1) - 0.8 * tol) / tol
                    loss = loss + spec.goal_w * miss.square()
                on = loss > 0
                if not bool(on.any()):
                    break
                gx, = torch.autograd.grad(loss.sum(), x)
                gn = gx.flatten(1).norm(dim=1).clamp_min(1e-12)[:, None, None]
                x = (x - spec.eta * on[:, None, None].float() * gx / gn).detach()
            return x.detach().to(x0.dtype)
    return guide


def pick_best(wpt, n, clearance_fn, L_eff, tier, goal_xy, goal_clr, sub=4):
    """wpt [B * n, 15, 2] with the n candidates of each scene adjacent (repeat_interleave order) -> index [B] into
    0..B*n-1 of the kept candidate: compliant and reached first, then compliant, then the largest margin; ties by goal
    error.  Scene tensors (L_eff, tier, goal_xy, goal_clr) are per scene [B]; clearance_fn takes [B * n, N, 2]."""
    rep = lambda t: t.repeat_interleave(n, 0)
    m = rule_margin(wpt, clearance_fn, rep(L_eff), rep(tier), rep(goal_xy), rep(goal_clr), sub)
    err = (wpt[:, -1] - rep(goal_xy)).norm(dim=-1)
    reach = err < rep(reach_tolerance(goal_xy))
    ok = m >= 0
    # lexicographic score: (ok & reach) >> ok >> margin (capped) >> -goal error
    score = (ok & reach).float() * 1e6 + ok.float() * 1e5 + m.clamp(-1e4, 0.0) * 10.0 - err.clamp(max=1e4) * 1e-3
    best = score.view(-1, n).argmax(dim=1)
    return torch.arange(best.shape[0], device=wpt.device) * n + best
