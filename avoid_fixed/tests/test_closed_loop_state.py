"""Closed-loop state update of inference_direct (2026-12-23 review, §5.9 / approved fix (e)).

The planner predicts, per step, [vx, vy] in the plan frame, the heading RELATIVE to that frame and the yaw rate.
The written state must (a) accumulate the turn (heading = frame + relative heading, as synth_rollout.py, which
produced the training rollouts), (b) carry the body velocity that reproduces the executed position step, and
(c) store the yaw rate in the scenario sign so ``scenario_body_motion`` reads back the model's value.  Before the
fix the heading was ``anchor + one step of yaw`` (never accumulating) and sway / yaw rate were written as 0.
"""
import math
import os
import sys
import types

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from avoid_fixed.inference_direct import _closed_loop_step, _make_state, _state_values  # noqa: E402
from avoid_fixed.synth_rollout import body_state_row, wrap  # noqa: E402
from avoid_fixed.checkpoint_contract import SCENARIO_YAW_RATE_SIGN  # noqa: E402


def _arc_plan(frame_theta, omega, speed, dt, n=15, slip=0.0):
    """Actions of a constant-rate turn expressed in the plan frame: heading relative to the frame grows by
    omega*dt per step; the course leads the heading by ``slip`` (sideslip)."""
    acts = []
    for k in range(1, n + 1):
        rel_h = omega * dt * k
        course = rel_h + slip
        acts.append([speed * math.cos(course), speed * math.sin(course), rel_h, omega])
    return np.asarray(acts, np.float64)


def _execute(prev_pos, frame_theta, anchor_theta, acts, dt, mode, steps):
    pos, out = np.asarray(prev_pos, np.float64), []
    for a in acts[:steps]:
        pos, heading, u, v_store, r_store = _closed_loop_step(pos, frame_theta, anchor_theta, a, dt, mode)
        out.append((pos.copy(), heading, u, v_store, r_store))
    return out


def test_heading_accumulates_like_synth_rollout():
    dt, omega, speed, frame, anchor = 10.0, math.radians(1.5), 6.0, 0.7, 0.62     # frame = steered anchor
    acts = _arc_plan(frame, omega, speed, dt)
    out = _execute([100.0, -50.0], frame, anchor, acts, dt, "rollout", 15)
    for k, (_, heading, _, _, _) in enumerate(out, 1):
        assert abs(wrap(heading - (frame + omega * dt * k))) < 1e-9, (k, heading)
        assert abs(wrap(heading - wrap(frame + acts[k - 1, 2]))) < 1e-12          # synth_rollout.py: wrap(theta + rel_h)
    # the old update kept the heading at anchor + one step of yaw: after 15 steps 21 deg of turn were missing
    old = _execute([100.0, -50.0], frame, anchor, acts, dt, "legacy", 15)
    assert abs(wrap(old[-1][1] - (anchor + omega * dt))) < 1e-9
    assert math.degrees(abs(wrap(out[-1][1] - old[-1][1]))) > 15.0


def test_body_velocity_reproduces_the_position_step():
    dt, frame = 10.0, -2.9                                           # near the +-pi wrap
    acts = _arc_plan(frame, math.radians(-2.0), 5.0, dt, slip=math.radians(4.0))
    prev = np.array([0.0, 0.0])
    for pos, heading, u, v_store, r_store in _execute(prev, frame, frame, acts, dt, "rollout", 15):
        st = _make_state(pos, heading, u, v_store, r_store, 20)
        u_b, v_b, theta, r, p = _state_values(st)
        v_world = np.array([u_b * math.cos(theta) - v_b * math.sin(theta), u_b * math.sin(theta) + v_b * math.cos(theta)])
        assert np.allclose(v_world, (pos - prev) / dt, atol=1e-9), (v_world, (pos - prev) / dt)
        assert np.allclose(p, pos)
        assert abs(r - math.radians(-2.0)) < 1e-12                   # model yaw rate read back (CCW convention)
        assert abs(r_store - SCENARIO_YAW_RATE_SIGN * math.radians(-2.0)) < 1e-12
        assert np.allclose((u, v_store), body_state_row(pos, heading, (pos - prev) / dt))   # = synth_rollout
        prev = pos


def test_positions_unchanged_by_the_fix():
    """Only the written heading / body motion change; the executed positions are the same in both modes."""
    dt, frame = 10.0, 1.1
    acts = _arc_plan(frame, math.radians(3.0), 7.0, dt)
    new = _execute([5.0, 5.0], frame, 1.0, acts, dt, "rollout", 15)
    old = _execute([5.0, 5.0], frame, 1.0, acts, dt, "legacy", 15)
    assert all(np.allclose(a[0], b[0]) for a, b in zip(new, old))
    assert old[0][3] == 0.0 and old[0][4] == 0.0                     # legacy: sway / yaw rate not written


def test_steps_per_plan_signature():
    import inspect
    from avoid_fixed.inference_direct import run_single_goal
    sig = inspect.signature(run_single_goal).parameters
    assert sig["steps_per_plan"].default == 15 and sig["state_update"].default == "rollout"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and isinstance(fn, types.FunctionType):
            fn()
            print("ok", name)
