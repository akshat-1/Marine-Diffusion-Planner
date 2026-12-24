"""guidance.py must reproduce the barrier / guidance that produced the 2026-12-15 results (train_midtrain_v2 make_guide)."""
import torch

from .buffer_rule import sample_clearance
from .guidance import GuideSpec, barrier_loss, land_guide, parse_spec, pick_best, rule_margin
from .train_midtrain_v2 import barrier_terms
from .utils import ZScoreNormalizer, normalized_velocity_to_physical_waypoints

HALF, CELL, SUB = 3000.0, 25.0, 4


def _scene(B=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    S = 241
    ys = torch.linspace(-HALF, HALF, S)
    # land: half-plane y > 300 m with a bump, clearance = signed distance (positive in water)
    sdf = (300.0 - ys)[:, None].repeat(1, S)[None].repeat(B, 1, 1) + 40 * torch.rand(B, 1, 1, generator=g)
    L = torch.tensor([20.0, 50.0, 80.0, 120.0, 30.0, 60.0])[:B]
    tier = torch.tensor([4.0, 4.0, 2.0, 1.0, 4.0, 0.0])[:B]
    goal = torch.stack([torch.full((B,), 1500.0), torch.linspace(-200, 250, B)], -1)
    gclr = torch.tensor([float("inf"), 80.0, float("inf"), 40.0, -10.0, float("inf")])[:B]
    return sdf, L, tier, goal, gclr


def _old_make_guide(sdf, L, tier, goal, gclr, dt, norm, eta, iters):
    """Verbatim logic of train_midtrain_v2.make_guide as run for the 2026-12-15 evaluations."""
    def guide(x0):
        x = x0.detach().float()
        for _ in range(iters):
            x = x.requires_grad_(True)
            w = normalized_velocity_to_physical_waypoints(x, norm, dt, detach_window_size=x.shape[1])
            bar, _ = barrier_terms(w, sdf, HALF, CELL, L, tier, SUB, per_waypoint=True, goal_xy=goal, goal_clr=gclr)
            on = bar > 0
            if not bool(on.any()):
                break
            gx, = torch.autograd.grad(bar.sum(), x)
            gn = gx.flatten(1).norm(dim=1).clamp_min(1e-12)[:, None, None]
            x = (x - eta * on[:, None, None].float() * gx / gn).detach()
        return x.detach()
    return guide


def _norm():
    return ZScoreNormalizer(mean=[0.0, 0.0, 3.5, 0.0, 0.0, 0.0, 0.0], std=[100.0, 100.0, 3.0, 1.0, 1.0, 0.05, 0.5])


def test_parse_spec():
    assert not parse_spec("0").on and not parse_spec("").on
    s = parse_spec("0.3x8g0.5n4")
    assert (s.eta, s.iters, s.goal_w, s.best_of) == (0.3, 8, 0.5, 4) and str(s) == "0.3x8g0.5n4"
    assert parse_spec("0n4").best_of == 4 and not parse_spec("0n4").on
    assert str(parse_spec("0.15x15")) == "0.15x15"


def test_barrier_matches_trainer():
    sdf, L, tier, goal, gclr = _scene()
    w = torch.randn(6, 15, 2) * 150 + torch.linspace(100, 1500, 15)[None, :, None] * torch.tensor([1.0, 0.1])
    clr = lambda p: sample_clearance(sdf, p, HALF, CELL)
    bar_old, _ = barrier_terms(w, sdf, HALF, CELL, L, tier, SUB, per_waypoint=True, goal_xy=goal, goal_clr=gclr)
    assert torch.allclose(barrier_loss(w, clr, L, tier, goal, gclr, SUB), bar_old, rtol=1e-5, atol=1e-7)


def test_guide_matches_old_and_reduces_violation():
    sdf, L, tier, goal, gclr = _scene()
    norm, dt = _norm(), torch.full((6,), 10.0)
    torch.manual_seed(1)
    x0 = torch.randn(6, 15, 4) * 0.5
    x0[:, :, 1] += 1.5                                  # drift towards the land at y > 300 m
    clr = lambda p: sample_clearance(sdf, p, HALF, CELL)
    new = land_guide(GuideSpec(0.3, 8), clr, L, tier, goal, gclr, dt, norm, SUB)(x0)
    old = _old_make_guide(sdf, L, tier, goal, gclr, dt, norm, 0.3, 8)(x0)
    assert torch.allclose(new, old, atol=1e-5)
    to_w = lambda x: normalized_velocity_to_physical_waypoints(x, norm, dt, detach_window_size=3)
    m0, m1 = rule_margin(to_w(x0), clr, L, tier, goal, gclr), rule_margin(to_w(new), clr, L, tier, goal, gclr)
    act = tier > 0
    assert (m1[act] >= m0[act] - 1e-3).all() and (m1[act] > m0[act]).any()
    assert torch.equal(new[~act], x0[~act])             # tier 0: untouched


def test_goal_pull_moves_towards_goal():
    sdf, L, tier, goal, gclr = _scene()
    sdf = sdf + 1e4                                       # no land in reach: only the goal term acts
    norm, dt = _norm(), torch.full((6,), 10.0)
    x0 = torch.zeros(6, 15, 4)                            # 3.5 m/s along x -> ~525 m, goal at 1500 m
    clr = lambda p: sample_clearance(sdf, p, HALF, CELL)
    to_w = lambda x: normalized_velocity_to_physical_waypoints(x, norm, dt, detach_window_size=3)
    e0 = (to_w(x0)[:, -1] - goal).norm(dim=-1)
    g = land_guide(GuideSpec(0.3, 8, goal_w=1.0), clr, L, tier, goal, gclr, dt, norm, SUB)(x0)
    e1 = (to_w(g)[:, -1] - goal).norm(dim=-1)
    assert (e1 < e0).all()
    assert land_guide(GuideSpec(0.3, 8), clr, L, tier, goal, gclr, dt, norm, SUB)(x0).equal(x0)   # no land, no goal


def test_pick_best_prefers_safe_then_reached():
    sdf, L, tier, goal, gclr = _scene(B=2)
    sdf, L, tier, goal, gclr = sdf[:2], L[:2], torch.tensor([4.0, 4.0]), goal[:2], torch.full((2,), float("inf"))
    n = 3
    line = lambda y_end, x_end: torch.stack([torch.linspace(x_end / 15, x_end, 15),
                                             torch.linspace(y_end / 15, y_end, 15)], -1)
    # scene 0: [unsafe & reached, safe & short, safe & reached]; scene 1: [unsafe, unsafe deeper, safe & short]
    c = torch.stack([line(goal[0, 1] + 400, 1500), line(-400, 700), line(-300, 1500),
                     line(250, 1500), line(320, 1500), line(-400, 600)])
    rep_sdf = sdf.repeat_interleave(n, 0)
    clr = lambda p: sample_clearance(rep_sdf, p, HALF, CELL)
    goal_ = goal.clone()
    goal_[0] = torch.tensor([1500.0, -300.0])
    idx = pick_best(c, n, clr, L, tier, goal_, gclr)
    assert idx.tolist() == [2, 5]


def _reward_inputs(B=3):
    from .reward_fn import compute_maritime_rewards  # noqa: F401
    H = W = 81
    cell = 50.0
    origin = torch.tensor([[-2000.0, -2000.0]]).repeat(B, 1)
    ys = origin[0, 1] + cell * torch.arange(H)
    land = (300.0 - ys)[:, None].repeat(1, W)[None].repeat(B, 1, 1)        # land for y > 300 m (rows = y)
    t = torch.linspace(0, 1, 15)
    xs = 1500 * t
    trajs = torch.stack([torch.stack([xs, torch.full_like(xs, y), torch.zeros(15), torch.zeros(15)], -1)
                         for y in (-500.0, 150.0, 200.0)][:B])              # far / inside buffer / inside buffer
    goals = trajs[:, -1, :2].clone()
    return trajs, goals, land, origin, torch.full((B,), cell)


def test_reward_legacy_unchanged_and_v5_flags():
    from .reward_fn import compute_maritime_rewards
    trajs, goals, land, origin, cell = _reward_inputs()
    kw = dict(pred_trajectories=trajs, local_goals=goals, land_sdf=land, raster_origin_xy=origin,
              raster_cell_size_m=cell, dt=10.0, return_components=True)
    r0, c0 = compute_maritime_rewards(**kw)
    r1, c1 = compute_maritime_rewards(**kw, rule_margin_m=None, rule_deficit=None)
    assert torch.equal(r0, r1) and not c0["rule_violation"].any()
    margin = torch.tensor([200.0, -60.0, float("inf")])        # compliant / breaks buffer / rule n/a (tier 0)
    deficit = torch.tensor([0.0, 0.4, 0.0])
    r2, c2 = compute_maritime_rewards(**kw, rule_margin_m=margin, rule_deficit=deficit)
    assert c2["rule_violation"].tolist() == [False, True, False]
    assert r2[1] < r0[1]                                      # buffer breach now penalised like a crossing
    assert torch.allclose(r2[2], r0[2])                       # rule not applicable -> legacy terms
    assert not c2["crossing_flag"][1]                         # physical crossing flag itself unchanged


def test_rule_terms_consistent_with_margin():
    sdf, L, tier, goal, gclr = _scene()
    w = torch.randn(6, 15, 2) * 150 + torch.linspace(100, 1500, 15)[None, :, None] * torch.tensor([1.0, 0.1])
    clr = lambda p: sample_clearance(sdf, p, HALF, CELL)
    m, d = __import__("avoid_fixed.guidance", fromlist=["rule_terms"]).rule_terms(w, clr, L, tier, goal, gclr)
    m_ref = rule_margin(w, clr, L, tier, goal, gclr)
    act = tier > 0
    assert torch.allclose(m[act], m_ref[act]) and torch.isinf(m[~act]).all() and (d[~act] == 0).all()
    assert ((d[act] > 0) == (m[act] < 0)).all()               # positive deficit exactly when the rule is broken


def test_anchor_v5_refine_pushes_route_out_to_buffer():
    """train_rl --anchor-v5-refine: a straight geodesic-style route that respects only hull + 25 m (here: it runs
    ~100-150 m off the coast) is pushed out to the v5 tier buffer by the refine spec, and nothing gets worse."""
    sdf, L, tier, goal, gclr = _scene()
    norm, dt = _norm(), torch.full((6,), 10.0)
    clr = lambda p: sample_clearance(sdf, p, HALF, CELL)
    to_w = lambda x: normalized_velocity_to_physical_waypoints(x, norm, dt, detach_window_size=x.shape[1])
    # route: origin -> (1500, 180): constant velocity, i.e. a smoothed geodesic shortcut hugging the coast at y > 300
    v = torch.tensor([1500.0, 180.0]) / 150.0
    x0 = torch.zeros(6, 15, 4)
    x0[:, :, 0] = (v[0] - 3.5) / 3.0
    x0[:, :, 1] = v[1] / 1.0
    goal = torch.tensor([1500.0, 0.0]).repeat(6, 1)              # goal in open water: no corridor relief
    gclr = torch.full((6,), float("inf"))
    m0 = rule_margin(to_w(x0), clr, L, tier, goal, gclr)
    out = land_guide(parse_spec("0.3x30"), clr, L, tier, goal, gclr, dt, norm, SUB)(x0)
    m1 = rule_margin(to_w(out), clr, L, tier, goal, gclr)
    act = tier > 0
    assert (m0[act] < 0).any()                                   # the raw route breaks the buffer somewhere
    assert (m1[act] >= m0[act] - 1e-3).all()
    assert int((m1[act] >= 0).sum()) > int((m0[act] >= 0).sum())  # refinement makes more anchors v5-compliant
    assert torch.equal(out[~act], x0[~act])
