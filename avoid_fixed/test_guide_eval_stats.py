"""guide_eval_stats: exact McNemar, the blocked bootstrap (same draws as one big call) and the paired summary.

    PYTHONPATH=<parent> python -m unittest avoid_fixed.test_guide_eval_stats
"""
import unittest
from math import comb
from unittest import mock

import numpy as np

from avoid_fixed import guide_eval_stats as G


def boot_ci_one_call(x, reps, rng, alpha=0.05):
    """boot_ci as written before the blocked version (2026-12-24): one [reps, N] draw."""
    n = x.size
    if n == 0:
        return [None, None]
    m = x[rng.integers(0, n, size=(reps, n))].mean(axis=1)
    return [float(np.quantile(m, alpha / 2)), float(np.quantile(m, 1 - alpha / 2))]


class McNemar(unittest.TestCase):
    def test_against_the_binomial_definition(self):
        for b in range(0, 25):
            for c in range(0, 25):
                n, k = b + c, min(b, c)
                want = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
                self.assertAlmostEqual(G.mcnemar_exact(b, c), want, places=12)

    def test_known_values_and_large_n(self):
        self.assertEqual(G.mcnemar_exact(0, 0), 1.0)
        self.assertEqual(G.mcnemar_exact(5, 5), 1.0)
        self.assertEqual(G.mcnemar_exact(0, 10), 2 / 1024)
        p = G.mcnemar_exact(1000, 1100)                       # 2100 discordant scenes: no float overflow
        self.assertTrue(0.0 < p < 0.05)
        self.assertEqual(G.mcnemar_exact(3, 7), G.mcnemar_exact(7, 3))


class BootstrapBlocks(unittest.TestCase):
    def test_blocks_match_one_call(self):
        for n, reps, block in [(8871, 300, 100_000), (101, 997, 1000), (7, 50, 3), (5, 40, 1)]:
            x = np.random.default_rng(n).random(n)
            with mock.patch.object(G, "BOOT_BLOCK_ELEMENTS", block):
                got = G.boot_ci(x, reps, np.random.default_rng(0))
            self.assertEqual(got, boot_ci_one_call(x, reps, np.random.default_rng(0)))

    def test_empty(self):
        self.assertEqual(G.boot_ci(np.zeros(0), 10, np.random.default_rng(0)), [None, None])


class Paired(unittest.TestCase):
    def test_identical_nets(self):
        rng = np.random.default_rng(0)
        a = rng.random((1, 200)) < 0.5
        gib = rng.random(200) < 0.3
        r = G.paired(a, a.copy(), gib, 200, np.random.default_rng(0))
        self.assertEqual((r["diff"], r["only_a"], r["only_b"], r["mcnemar_p"]), (0.0, 0, 0, 1.0))
        self.assertEqual(r["diff_ci95"], [0.0, 0.0])
        self.assertEqual(r["goal_in_buffer"]["n"] + r["goal_clear"]["n"], 200)

    def test_discordant_counts(self):
        a = np.array([[True, True, False, False, True]])
        b = np.array([[True, False, True, False, False]])
        r = G.paired(a, b, np.zeros(5, bool), 50, np.random.default_rng(0))
        self.assertEqual((r["only_a"], r["only_b"]), (2, 1))
        self.assertAlmostEqual(r["diff"], 0.2)
        self.assertEqual(r["mcnemar_p"], G.mcnemar_exact(2, 1))


if __name__ == "__main__":
    unittest.main()
