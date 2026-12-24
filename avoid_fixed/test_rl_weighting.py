import unittest

try:
    import torch
except ModuleNotFoundError as exc:  # pragma: no cover - environment-dependent
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from avoid_fixed.model.rl_utils import (
        _group_weights_2d,
        reward_weighted_diffusion_loss,
    )
    from avoid_fixed.reward_fn import REWARD_VERSION, compute_maritime_rewards


def _legacy_weights(rewards, beta=1.0, threshold=1.0e-5):
    """The pre-gate formula, written out independently of the implementation."""
    mean = rewards.mean(dim=1, keepdim=True)
    std = rewards.std(dim=1, keepdim=True, unbiased=False)
    weights = torch.exp(torch.clamp(beta * (rewards - mean) / (std + 1.0e-6), -20.0, 20.0))
    return torch.where(std > threshold, weights, torch.zeros_like(weights))


@unittest.skipUnless(torch is not None, "PyTorch is unavailable")
class GroupWeightTests(unittest.TestCase):
    def _weights(self, rewards, valid=None, **kwargs):
        rewards = torch.tensor(rewards, dtype=torch.float32)
        valid = None if valid is None else torch.tensor(valid, dtype=torch.bool)
        defaults = dict(
            beta=1.0, discard_identical_groups=True, valid_mask=valid,
            min_group_std=1.0e-5, solo_weight=1.0,
        )
        defaults.update(kwargs)
        return _group_weights_2d(rewards, **defaults)[0]

    def test_no_mask_matches_previous_behaviour(self):
        rewards = torch.tensor([[3.1, 2.4, 1.9, 0.8], [2.0, 2.0, 2.0, 2.0]])
        got = _group_weights_2d(rewards, 1.0, True, None, 1.0e-5, 1.0)[0]
        torch.testing.assert_close(got, _legacy_weights(rewards))

    def test_group_with_no_safe_sample_has_no_weight(self):
        weights = self._weights([[-20.0, -20.4, -21.1, -22.0]], [[False] * 4])
        self.assertTrue(bool((weights == 0).all()))

    def test_single_safe_sample_is_trained_toward(self):
        weights = self._weights([[-20.0, 3.0, -21.1, -22.0]], [[False, True, False, False]])
        self.assertEqual(weights.tolist(), [[0.0, 1.0, 0.0, 0.0]])

    def test_unsafe_sample_never_gets_weight_even_with_best_reward(self):
        weights = self._weights([[10.0, 1.0, 2.0, 3.0]], [[False, True, True, True]])
        self.assertEqual(float(weights[0, 0]), 0.0)
        self.assertTrue(bool((weights[0, 1:] > 0).all()))
        # statistics come from the safe samples only: ordering follows reward
        self.assertLess(float(weights[0, 1]), float(weights[0, 2]))
        self.assertLess(float(weights[0, 2]), float(weights[0, 3]))

    def test_tie_threshold_discards_noise_only_groups(self):
        noisy = [[3.1, 3.0001, 2.9999, 3.00005]]
        self.assertTrue(bool((self._weights(noisy, min_group_std=0.05) == 0).all()))
        self.assertTrue(bool((self._weights(noisy, min_group_std=1.0e-5) > 0).any()))

    def test_gated_batch_has_zero_loss_and_zero_gradient(self):
        torch.manual_seed(0)
        pred = torch.randn(4, 15, 4, requires_grad=True)
        target = torch.randn(4, 15, 4)
        rewards = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
        loss, stats = reward_weighted_diffusion_loss(
            pred, target, rewards, valid_mask=torch.zeros(1, 4, dtype=torch.bool),
            return_stats=True,
        )
        loss.backward()
        self.assertEqual(float(loss), 0.0)
        self.assertEqual(float(pred.grad.abs().sum()), 0.0)
        self.assertEqual(float(stats["active_groups"]), 0.0)

    def test_stats_report_active_groups(self):
        torch.manual_seed(0)
        pred = torch.randn(8, 15, 4)
        target = torch.randn(8, 15, 4)
        rewards = torch.tensor([[1.0, 2.0, 3.0, 4.0], [2.0, 2.0, 2.0, 2.0]])
        _, stats = reward_weighted_diffusion_loss(pred, target, rewards, return_stats=True)
        self.assertEqual(float(stats["active_groups"]), 1.0)
        self.assertEqual(float(stats["groups"]), 2.0)

    def test_weight_scale_caps_the_anchor_column_only(self):
        torch.manual_seed(0)
        pred = torch.randn(5, 15, 4)
        target = torch.randn(5, 15, 4)
        rewards = torch.tensor([[1.0, 2.0, 3.0, 4.0, 10.0]])
        valid = torch.ones(1, 5, dtype=torch.bool)
        _, plain = reward_weighted_diffusion_loss(
            pred, target, rewards, valid_mask=valid, return_stats=True
        )
        scale = torch.tensor([[1.0, 1.0, 1.0, 1.0, 0.5]])
        _, capped = reward_weighted_diffusion_loss(
            pred, target, rewards, valid_mask=valid, weight_scale=scale, return_stats=True
        )
        torch.testing.assert_close(capped["weights"][:, :4], plain["weights"][:, :4])
        torch.testing.assert_close(capped["weights"][:, 4], 0.5 * plain["weights"][:, 4])

    def test_weight_scale_is_validated(self):
        pred = torch.zeros(4, 15, 4)
        rewards = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
        with self.assertRaises(ValueError):
            reward_weighted_diffusion_loss(
                pred, pred, rewards, weight_scale=torch.ones(1, 3)
            )
        with self.assertRaises(ValueError):
            reward_weighted_diffusion_loss(
                pred, pred, rewards, weight_scale=-torch.ones(1, 4)
            )

    def test_lone_safe_anchor_slot_is_trained_toward_at_full_strength(self):
        # Four land-crossing policy samples + one safe anchor: only the anchor
        # carries weight, and the (not-capped) scale keeps it at 1.0.
        rewards = torch.tensor([[-20.0, -21.0, -22.0, -23.0, 1.5]])
        valid = torch.tensor([[False, False, False, False, True]])
        weights = _group_weights_2d(rewards, 1.0, True, valid, 0.05, 1.0)[0]
        self.assertEqual(weights.tolist(), [[0.0, 0.0, 0.0, 0.0, 1.0]])

    def test_valid_mask_requires_two_dimensional_rewards(self):
        with self.assertRaises(ValueError):
            reward_weighted_diffusion_loss(
                torch.zeros(4, 15, 4), torch.zeros(4, 15, 4), torch.zeros(4),
                valid_mask=torch.ones(1, 4, dtype=torch.bool),
            )


def _trajectory(step_m, steps=15):
    x = step_m * torch.arange(1, steps + 1, dtype=torch.float32)
    points = torch.stack((x, torch.zeros_like(x)), dim=-1)[None]
    return torch.cat((points, torch.zeros(1, steps, 2)), dim=-1)


@unittest.skipUnless(torch is not None, "PyTorch is unavailable")
class RewardFixTests(unittest.TestCase):
    def test_reward_version_is_two(self):
        self.assertEqual(REWARD_VERSION, 2)

    def test_cpa_penalises_collision_course_that_legacy_formula_missed(self):
        # Ego sails 5 m/s toward a stationary vessel 600 m ahead.
        agents = torch.zeros(1, 1, 15, 6)
        agents[..., 0] = 600.0
        agents[..., 4] = 1.0
        kwargs = dict(
            surrounding_agents=agents, dt=10.0, return_components=True,
        )
        _, fixed = compute_maritime_rewards(
            _trajectory(50.0), torch.zeros(1, 2), legacy_cpa=False, **kwargs
        )
        _, legacy = compute_maritime_rewards(
            _trajectory(50.0), torch.zeros(1, 2), legacy_cpa=True, **kwargs
        )
        self.assertLess(float(fixed["r_cpa"]), float(legacy["r_cpa"]) - 1.0)

    def test_out_of_raster_waypoints_give_finite_failclosed_reward(self):
        land_sdf = torch.full((1, 41, 41), 1000.0)         # covers +-1 km, all water
        common = dict(
            land_sdf=land_sdf,
            raster_origin_xy=torch.tensor([[-1000.0, -1000.0]]),
            raster_cell_size_m=50.0,
            dt=10.0,
            return_components=True,
        )
        reward, info = compute_maritime_rewards(
            _trajectory(500.0), torch.zeros(1, 2), **common      # leaves the raster
        )
        self.assertTrue(bool(torch.isfinite(reward).all()))
        self.assertTrue(bool(info["out_of_raster_flag"].all()))

        inside_reward, inside = compute_maritime_rewards(
            _trajectory(10.0), torch.zeros(1, 2), **common       # stays inside
        )
        self.assertTrue(bool(torch.isfinite(inside_reward).all()))
        self.assertFalse(bool(inside["out_of_raster_flag"].any()))
        self.assertFalse(bool(inside["crossing_flag"].any()))
        self.assertGreater(float(inside_reward), float(reward))

    def test_component_floor_bounds_runaway_kinematics(self):
        fast = _trajectory(2000.0)                                # ~200 m/s
        _, unbounded = compute_maritime_rewards(
            fast, torch.zeros(1, 2), dt=10.0, return_components=True
        )
        _, bounded = compute_maritime_rewards(
            fast, torch.zeros(1, 2), dt=10.0, return_components=True,
            component_floor=-5.0,
        )
        self.assertLess(float(unbounded["r_kinematics"]), -5.0)
        self.assertGreaterEqual(float(bounded["r_kinematics"]), -5.0)


if __name__ == "__main__":
    unittest.main()
