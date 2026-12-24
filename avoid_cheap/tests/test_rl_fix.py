import unittest

import torch

from avoid_cheap.model.rl_utils import reward_weighted_diffusion_loss
from avoid_cheap.rl_fix_utils import (
    choose_anchor_training_mask,
    compose_dp_ranking_rewards,
    group_signal_diagnostics,
)


class DPRankingTests(unittest.TestCase):
    def test_safe_dp_progress_can_outrank_higher_maritime_reward(self):
        maritime = torch.tensor([[10.0, 9.0]])
        progress = torch.tensor([[0.0, 0.2]])
        valid = torch.ones(1, 2, dtype=torch.bool)

        ranking, eligible = compose_dp_ranking_rewards(
            maritime,
            progress,
            torch.ones_like(valid),
            valid,
            geodesic_bonus=20.0,
        )

        self.assertTrue(bool(eligible.all()))
        self.assertGreater(float(ranking[0, 1]), float(ranking[0, 0]))

    def test_static_unsafe_candidate_never_becomes_eligible(self):
        maritime = torch.tensor([[1000.0, 1.0]])
        progress = torch.tensor([[1.0, 0.0]])
        eligible = torch.tensor([[False, True]])

        _, effective = compose_dp_ranking_rewards(
            maritime,
            progress,
            torch.ones_like(eligible),
            eligible,
        )

        self.assertEqual(effective.tolist(), [[False, True]])

    def test_invalid_dp_query_is_excluded_when_a_valid_safe_option_exists(self):
        maritime = torch.tensor([[100.0, 1.0, 2.0]])
        progress = torch.tensor([[0.0, 0.1, 0.2]])
        query_valid = torch.tensor([[False, True, True]])
        eligible = torch.ones(1, 3, dtype=torch.bool)

        _, effective = compose_dp_ranking_rewards(
            maritime, progress, query_valid, eligible
        )

        self.assertEqual(effective.tolist(), [[False, True, True]])

    def test_maritime_fallback_keeps_safe_options_when_no_dp_query_is_valid(self):
        maritime = torch.tensor([[3.0, 2.0]])
        progress = torch.zeros_like(maritime)
        eligible = torch.tensor([[True, True]])

        ranking, effective = compose_dp_ranking_rewards(
            maritime, progress, torch.zeros_like(eligible), eligible
        )

        torch.testing.assert_close(ranking, maritime)
        self.assertTrue(bool(effective.all()))


class AnchorSelectionTests(unittest.TestCase):
    def test_needed_or_dp_better_anchor_is_injected_at_full_strength(self):
        # Rows: materially better, not materially better, needed, random only.
        safe = torch.tensor(
            [
                [True, True, True],
                [True, True, True],
                [False, False, True],
                [True, True, True],
            ]
        )
        costs = torch.tensor(
            [
                [400.0, 350.0, 300.0],
                [300.0, 330.0, 290.0],
                [float("nan"), float("nan"), 500.0],
                [300.0, 330.0, 320.0],
            ]
        )
        query_valid = torch.isfinite(costs)
        result = choose_anchor_training_mask(
            safe,
            anchor_exists=torch.ones(4, dtype=torch.bool),
            geodesic_end_m=costs,
            geodesic_query_valid=query_valid,
            random_inject=torch.tensor([False, False, False, True]),
            policy_slots=2,
            capped_scale=0.5,
            better_margin_m=25.0,
        )

        self.assertEqual(result["anchor_inject"].tolist(), [True, False, True, True])
        self.assertEqual(result["anchor_dp_better"].tolist(), [True, False, False, False])
        self.assertEqual(result["anchor_needed"].tolist(), [False, False, True, False])
        self.assertEqual(result["anchor_full_strength"].tolist(), [True, False, True, False])
        torch.testing.assert_close(
            result["weight_scale"][:, 2], torch.tensor([1.0, 0.5, 1.0, 0.5])
        )
        self.assertEqual(
            result["valid_mask"][:, 2].tolist(), [True, False, True, True]
        )

    def test_unsafe_or_missing_anchor_is_never_injected(self):
        safe = torch.tensor([[True, False], [False, True]])
        result = choose_anchor_training_mask(
            safe,
            anchor_exists=torch.tensor([True, False]),
            geodesic_end_m=torch.tensor([[100.0, 50.0], [float("nan"), 50.0]]),
            geodesic_query_valid=torch.tensor([[True, True], [False, True]]),
            random_inject=torch.ones(2, dtype=torch.bool),
            policy_slots=1,
        )
        self.assertEqual(result["anchor_inject"].tolist(), [False, False])


class GroupSignalTests(unittest.TestCase):
    def test_diagnostics_separate_no_solo_tie_and_active_groups(self):
        rewards = torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [1.0, 9.0, 9.0],
                [2.0, 2.0, 9.0],
                [1.0, 2.0, 3.0],
            ]
        )
        eligible = torch.tensor(
            [
                [False, False, False],
                [True, False, False],
                [True, True, False],
                [True, True, True],
            ]
        )
        stats = group_signal_diagnostics(
            rewards, eligible, min_group_std=1.0e-5
        )

        self.assertEqual(float(stats["no_eligible_groups"]), 1.0)
        self.assertEqual(float(stats["solo_eligible_groups"]), 1.0)
        self.assertEqual(float(stats["multi_eligible_groups"]), 2.0)
        self.assertEqual(float(stats["tie_groups"]), 1.0)
        self.assertEqual(float(stats["expected_active_groups"]), 2.0)
        self.assertEqual(float(stats["tie_groups_at_5e-02"]), 1.0)

    def test_numerical_tie_floor_retains_small_real_reward_difference(self):
        pred = torch.zeros(2, 2, 4, requires_grad=True)
        target = torch.ones_like(pred)
        rewards = torch.tensor([[1.0, 1.02]])
        valid = torch.ones(1, 2, dtype=torch.bool)

        loss, stats = reward_weighted_diffusion_loss(
            pred,
            target,
            rewards,
            valid_mask=valid,
            min_group_std=1.0e-5,
            return_stats=True,
        )

        self.assertGreater(float(loss.detach()), 0.0)
        self.assertEqual(float(stats["active_groups"]), 1.0)


if __name__ == "__main__":
    unittest.main()
