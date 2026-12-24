import unittest

try:
    import torch
except ModuleNotFoundError as exc:  # pragma: no cover - environment-dependent
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from avoid_fixed.rl_fix_utils import (
        choose_anchor_training_mask,
        compose_dp_ranking_rewards,
        group_signal_diagnostics,
    )

NAN = float("nan")


def _t(x, dtype=torch.float32):
    return torch.tensor(x, dtype=dtype)


def _b(x):
    return torch.tensor(x, dtype=torch.bool)


@unittest.skipUnless(torch is not None, "PyTorch is unavailable")
class ComposeRankingTests(unittest.TestCase):
    def test_adds_progress_only_where_query_valid(self):
        rewards = _t([[1.0, 2.0, 3.0]])
        progress = _t([[0.5, 0.25, 9.0]])
        valid = _b([[True, True, False]])
        eligible = _b([[True, True, True]])
        ranked, eff = compose_dp_ranking_rewards(
            rewards, progress, valid, eligible, geodesic_bonus=2.0)
        torch.testing.assert_close(ranked, _t([[2.0, 2.5, 3.0]]))
        # group has DP information, so the candidate without a query is excluded
        self.assertEqual(eff.tolist(), [[True, True, False]])

    def test_no_dp_information_keeps_all_eligible(self):
        rewards = _t([[1.0, 2.0]])
        ranked, eff = compose_dp_ranking_rewards(
            rewards, _t([[0.0, 0.0]]), _b([[False, False]]), _b([[True, True]]),
            geodesic_bonus=20.0)
        torch.testing.assert_close(ranked, rewards)
        self.assertEqual(eff.tolist(), [[True, True]])

    def test_ineligible_stays_ineligible_and_nan_progress_is_invalid(self):
        rewards = _t([[1.0, 2.0, 3.0]])
        progress = _t([[0.1, NAN, 0.3]])
        ranked, eff = compose_dp_ranking_rewards(
            rewards, progress, _b([[True, True, True]]), _b([[True, True, False]]),
            geodesic_bonus=1.0)
        self.assertTrue(torch.isfinite(ranked).all())
        self.assertEqual(eff.tolist(), [[True, False, False]])

    def test_validation(self):
        with self.assertRaises(ValueError):
            compose_dp_ranking_rewards(_t([1.0, 2.0]), _t([0.0, 0.0]), _b([True, True]),
                                       _b([True, True]), geodesic_bonus=1.0)
        with self.assertRaises(ValueError):
            compose_dp_ranking_rewards(_t([[1.0]]), _t([[0.0]]), _b([[True]]), _b([[True]]),
                                       geodesic_bonus=-1.0)
        with self.assertRaises(ValueError):
            compose_dp_ranking_rewards(_t([[NAN]]), _t([[0.0]]), _b([[True]]), _b([[True]]),
                                       geodesic_bonus=1.0)


@unittest.skipUnless(torch is not None, "PyTorch is unavailable")
class AnchorMaskTests(unittest.TestCase):
    def _choose(self, safe, exists, end, qvalid, chance, **kw):
        return choose_anchor_training_mask(
            _b(safe), _b(exists), _t(end), _b(qvalid), _b(chance), policy_slots=2, **kw)

    def test_needed_anchor_full_strength(self):
        out = self._choose([[False, False, True]], [True], [[NAN, NAN, 100.0]],
                           [[False, False, True]], [False])
        self.assertEqual(out["anchor_inject"].tolist(), [True])
        self.assertEqual(out["anchor_needed"].tolist(), [True])
        self.assertAlmostEqual(float(out["weight_scale"][0, 2]), 1.0)
        self.assertEqual(out["valid_mask"].tolist(), [[False, False, True]])

    def test_random_only_anchor_is_capped(self):
        out = self._choose([[True, False, True]], [True], [[500.0, NAN, 490.0]],
                           [[True, False, True]], [True], capped_scale=0.5)
        self.assertEqual(out["anchor_inject"].tolist(), [True])
        self.assertFalse(bool(out["anchor_dp_better"][0]))        # only 10 m better < 25 m margin
        self.assertAlmostEqual(float(out["weight_scale"][0, 2]), 0.5)

    def test_dp_better_anchor_injected_without_chance_at_full_strength(self):
        out = self._choose([[True, True, True]], [True], [[800.0, 700.0, 400.0]],
                           [[True, True, True]], [False])
        self.assertEqual(out["anchor_inject"].tolist(), [True])
        self.assertTrue(bool(out["anchor_dp_better"][0]))
        self.assertAlmostEqual(float(out["weight_scale"][0, 2]), 1.0)

    def test_no_injection_when_not_chosen_or_not_better(self):
        out = self._choose([[True, True, True]], [True], [[300.0, 350.0, 290.0]],
                           [[True, True, True]], [False])
        self.assertEqual(out["anchor_inject"].tolist(), [False])
        self.assertEqual(out["valid_mask"].tolist(), [[True, True, False]])

    def test_unsafe_or_missing_anchor_never_injected(self):
        out = self._choose([[False, False, False]], [True], [[NAN, NAN, 10.0]],
                           [[False, False, True]], [True])
        self.assertEqual(out["anchor_inject"].tolist(), [False])
        out = self._choose([[False, False, True]], [False], [[NAN, NAN, 10.0]],
                           [[False, False, True]], [True])
        self.assertEqual(out["anchor_inject"].tolist(), [False])

    def test_wrong_slot_count_rejected(self):
        with self.assertRaises(ValueError):
            choose_anchor_training_mask(
                _b([[True, True]]), _b([True]), _t([[1.0, 1.0]]), _b([[True, True]]),
                _b([True]), policy_slots=2)


@unittest.skipUnless(torch is not None, "PyTorch is unavailable")
class SignalDiagnosticTests(unittest.TestCase):
    def test_counts(self):
        rewards = _t([[1.0, 1.0, 1.0],      # tie
                      [1.0, 2.0, 3.0],      # active multi
                      [5.0, 0.0, 0.0],      # solo (only first eligible)
                      [1.0, 2.0, 3.0]])     # no eligible
        eligible = _b([[True, True, True], [True, True, True],
                       [True, False, False], [False, False, False]])
        out = group_signal_diagnostics(rewards, eligible, min_group_std=1e-5)
        self.assertEqual(float(out["tie_groups"]), 1.0)
        self.assertEqual(float(out["solo_eligible_groups"]), 1.0)
        self.assertEqual(float(out["no_eligible_groups"]), 1.0)
        self.assertEqual(float(out["multi_eligible_groups"]), 2.0)
        self.assertEqual(float(out["expected_active_groups"]), 2.0)   # solo + active multi

    def test_threshold_counterfactual(self):
        rewards = _t([[1.0, 1.02, 1.04]])
        eligible = _b([[True, True, True]])
        loose = group_signal_diagnostics(rewards, eligible, min_group_std=0.05)
        tight = group_signal_diagnostics(rewards, eligible, min_group_std=1e-5)
        self.assertEqual(float(loose["tie_groups"]), 1.0)
        self.assertEqual(float(tight["tie_groups"]), 0.0)


if __name__ == "__main__":
    unittest.main()
