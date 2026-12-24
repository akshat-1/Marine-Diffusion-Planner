import unittest

import numpy as np

from .mixed_data import MixedSampler, speed_weights


class MixedSamplerTest(unittest.TestCase):
    def test_fraction_and_rank_split(self):
        s0 = MixedSampler(1000, 500, 0.2, num_replicas=2, rank=0)
        s1 = MixedSampler(1000, 500, 0.2, num_replicas=2, rank=1)
        a, b = list(iter(s0)), list(iter(s1))
        self.assertEqual(len(a), len(b))
        self.assertEqual(sum(i >= 1000 for i in a + b), 200)

    def test_max_reuse_caps_small_pool_and_update_grows(self):
        s = MixedSampler(1000, 10, 0.2, max_reuse=2.0)
        self.assertAlmostEqual(s.syn_frac, 0.02)
        s.update(500)
        self.assertAlmostEqual(s.syn_frac, 0.2)
        self.assertEqual(len(s), 1000)                        # epoch length never changes

    def test_weights_only_draw_positive(self):
        w = np.r_[np.ones(50), np.zeros(50)]
        idx = MixedSampler(1000, 100, 0.2, syn_weights=w).epoch_indices()
        self.assertTrue(np.all(idx[idx >= 1000] - 1000 < 50))

    def test_speed_weights_match_distribution(self):
        rng = np.random.default_rng(0)
        real, syn = rng.gamma(3, 1, 20000), rng.gamma(5, 1, 20000)
        w = speed_weights(real, syn)
        self.assertAlmostEqual(w.mean(), 1.0, places=6)
        self.assertLess(abs(np.average(syn, weights=w) - real[real >= 0.5].mean()), 0.25)


if __name__ == "__main__":
    unittest.main()
