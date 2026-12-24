"""The evaluation hold-out has one implementation (splits.py); every user must give the same answer as the rule.

    PYTHONPATH=<parent> python -m unittest avoid_fixed.test_splits
"""
import importlib
import os
import random
import string
import unittest
import zlib

from avoid_fixed import splits


def reference(path, frac):
    """The rule as it was written in every copy before splits.py (2026-12-24): do not edit."""
    return (zlib.crc32(os.path.basename(str(path)).encode("utf-8")) % 10000) < int(round(frac * 10000))


def _names(n=4000, seed=0):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        stem = "".join(rng.choice(string.ascii_letters + string.digits + "_-") for _ in range(rng.randint(5, 30)))
        out.append(f"complex_scenario_{i:06d}.xml" if i % 3 == 0 else f"lo2_ais-2023-07-0{i % 9}_{stem}.xml")
    return out


class HoldoutSplit(unittest.TestCase):
    FRACS = (0.3, 0.1, 0.05, 0.5, 0.0, 1.0)

    def test_matches_the_rule(self):
        for name in _names():
            for frac in self.FRACS:
                for p in (name, f"/data/run/{name}", f"rel/dir/{name}"):
                    self.assertEqual(splits.eval_holdout(p, frac), reference(name, frac))
        self.assertEqual(splits.EVAL_HOLDOUT_FRAC, 0.3)

    def test_fraction_is_about_right(self):
        names = _names(20000, seed=1)
        self.assertAlmostEqual(sum(splits.eval_holdout(n) for n in names) / len(names), 0.3, delta=0.02)

    def test_every_user_agrees(self):
        users = [("train_midtrain_v2", "eval_holdout", True), ("sample_cache", "eval_holdout", True),
                 ("synth_apf_astar", "is_holdout", False), ("run_inference_batch", "is_holdout", True),
                 ("eval_buffer", "holdout", True), ("train_rl", "_is_holdout_file", False),
                 # independent copies, kept on purpose: they must still agree with the rule
                 ("diagnose_synth_flags", "is_holdout", True), ("audit_history_land", "holdout", True)]
        names = _names(600, seed=2)
        for mod, fn, has_default in users:
            with self.subTest(module=mod):
                try:
                    f = getattr(importlib.import_module(f"avoid_fixed.{mod}"), fn)
                except ImportError as err:            # optional dependency missing in this environment
                    self.skipTest(f"{mod}: {err}")
                for name in names:
                    for frac in (0.3, 0.1):
                        self.assertEqual(f(f"x/{name}", frac), reference(name, frac))
                    if has_default:
                        self.assertEqual(f(name), reference(name, 0.3))


if __name__ == "__main__":
    unittest.main()
