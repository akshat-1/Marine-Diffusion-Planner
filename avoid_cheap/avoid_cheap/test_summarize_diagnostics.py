"""Tests for summarize_diagnostics.py (stdlib only; no torch needed)."""
import json
import tempfile
import unittest
from pathlib import Path

from avoid_cheap import summarize_diagnostics as S

# Values copied from a real cluster run so the derivation is checked on real numbers.
OLD_BASE = (
    "[00:18:56][INFO] 📏 EVAL (300 batches on rank 0, checkpoint=/x/base.pt, ema=False) | "
    "policy_reward=2.6283 | policy_reward_feasible=5.9266 | policy_crossing_all=0.1419 | "
    "policy_crossing_feasible=0.0413 | spread_m=8.27\n"
    "[00:18:56][INFO] 📏 EVAL-BLOCKED scenes=4800 | blocked_fraction=0.1406 | policy_crossing_blocked=0.9830 | "
    "policy_crossing_open=0.0043 | anchor_exists_blocked=0.2519 | start_in_buffered_land=0.0883 | "
    "policy_crossing_when_start_in_land=1.0000 | goal_in_buffered_land=0.0965\n"
    "[00:18:56][INFO] 📏 EVAL-ANCHOR-REASONS(all)=goal_invalid:0.0000,ok:0.8948,start_not_clear:0.0883 | "
    "(blocked)=goal_invalid:0.0000,ok:0.2519,start_not_clear:0.6281\n"
)
NEW_RL = (
    "📏 EVAL (300 batches on rank 0, checkpoint=/x/rl.pt, ema=False) | policy_reward=2.8 | "
    "policy_reward_feasible=6.1 | policy_crossing_all=0.1346 | policy_crossing_feasible=0.03 | spread_m=8.8\n"
    "📏 EVAL-BLOCKED scenes=4800 | blocked_fraction=0.1406 | policy_crossing_blocked=0.9493 | "
    "policy_crossing_open=0.0013 | anchor_exists_blocked=0.2519 | start_in_buffered_land=0.0883 | "
    "policy_crossing_when_start_in_land=0.9976 | goal_in_buffered_land=0.0965 | "
    "detour_fraction=0.0523 | policy_crossing_detour=0.8700 | anchor_exists_detour=0.6800\n"
    "📏 EVAL-ANCHOR-REASONS(all)=ok:0.8948,start_not_clear:0.0883 | (blocked)=ok:0.2519,start_not_clear:0.6281 "
    "| (detour)=ok:0.6772,descent_failed:0.3000\n"
)


def _write(directory, name, text):
    Path(directory, name).write_text(text, encoding="utf-8")


class DerivationTests(unittest.TestCase):
    def test_old_log_derives_detour_numbers(self):
        with tempfile.TemporaryDirectory() as d:
            _write(d, "eval_base_seed0_raw.node0.log", OLD_BASE)
            runs = S.collect_runs(Path(d))
        m = runs[("base", 0, "raw")]
        # (0.9830*0.1406 - 1.0*0.0883) / (0.1406 - 0.0883) = 0.9543
        self.assertAlmostEqual(m["policy_crossing_detour"], 0.9543, places=3)
        self.assertAlmostEqual(m["detour_fraction"], 0.0523, places=4)
        self.assertAlmostEqual(m["anchor_exists_detour"], 0.2519 * 0.1406 / 0.0523, places=4)
        self.assertEqual(m["_derived"], {"policy_crossing_detour", "detour_fraction", "anchor_exists_detour"})
        self.assertEqual(m["reasons_blocked"]["start_not_clear"], 0.6281)
        self.assertNotIn("reasons_detour", m)

    def test_new_log_uses_direct_values_and_detour_reasons(self):
        with tempfile.TemporaryDirectory() as d:
            _write(d, "eval_rl_seed0_raw.node0.log", NEW_RL)
            m = S.collect_runs(Path(d))[("rl", 0, "raw")]
        self.assertEqual(m["policy_crossing_detour"], 0.87)          # NOT re-derived
        self.assertNotIn("_derived", m)
        self.assertEqual(m["reasons_detour"]["descent_failed"], 0.3)
        self.assertEqual(m["reasons_blocked"]["ok"], 0.2519)         # blocked group not swallowed by (detour)

    def test_no_derivation_when_start_equals_blocked(self):
        m = {"blocked_fraction": 0.1, "start_in_buffered_land": 0.1, "policy_crossing_blocked": 1.0,
             "policy_crossing_when_start_in_land": 1.0}
        S.add_derived(m)
        self.assertNotIn("policy_crossing_detour", m)                # would divide by zero


class ReportTests(unittest.TestCase):
    def _report(self, files, records=None):
        """Run the summarizer exactly as the job does (own process).

        In-process capture is unreliable: importing train_rl2/train_rl_fix elsewhere in the
        same test run replaces ``builtins.print`` with a logger-backed version.
        """
        import os
        import subprocess
        import sys
        package_parent = os.path.dirname(os.path.dirname(os.path.abspath(S.__file__)))
        with tempfile.TemporaryDirectory() as d:
            for name, text in files.items():
                _write(d, name, text)
            if records is not None:
                _write(d, "anchor_diagnostic_records.jsonl", "\n".join(json.dumps(r) for r in records))
            env = dict(os.environ, PYTHONPATH=package_parent, PYTHONDONTWRITEBYTECODE="1")
            done = subprocess.run(
                [sys.executable, "-m", "avoid_cheap.summarize_diagnostics", "--dir", d],
                capture_output=True, text=True, env=env, check=True,
            )
        return done.stdout

    def test_pair_table_decomposition_and_footnote(self):
        out = self._report({"eval_base_seed0_raw.node0.log": OLD_BASE,
                            "eval_rl_seed0_raw.node0.log": NEW_RL})
        self.assertIn("DETOUR scenes (routing)", out)
        self.assertIn("start-in-land 424 + detour 251", out)
        self.assertIn("crossing decomposition [base]", out)
        # base: 0.0883 + 0.0523*0.9543 + (1-0.1406)*0.0043 ~ crossing_all (0.1419) within rounding
        self.assertIn("start-in-land 0.0883 (62%)", out)
        self.assertIn("derived from older log lines", out)           # base row is derived

    def test_records_breakdown(self):
        base = dict(straight_blocked=False, hardened_reason="ok", hardened_anchor_exists=True, anchor_exists=True,
                    start_in_buffered_land_exact=False, start_sdf_m=300.0, straight_min_clearance_m=300.0,
                    goal_distance_m=500.0, goal_in_buffered_land_exact=False)
        records = [
            dict(base),
            dict(base, straight_blocked=True, straight_min_clearance_m=-70.0, anchor_exists=False),       # detour, new-only success
            dict(base, straight_blocked=True, hardened_reason="descent_failed", hardened_anchor_exists=False,
                 anchor_exists=False, straight_min_clearance_m=-20.0),                                      # detour failure
            dict(base, straight_blocked=True, hardened_reason="start_not_clear", hardened_anchor_exists=False,
                 anchor_exists=False, start_in_buffered_land_exact=True, start_sdf_m=-25.0, goal_distance_m=40.0),
            dict(base, straight_blocked=True, hardened_reason="start_not_clear", hardened_anchor_exists=False,
                 anchor_exists=False, start_in_buffered_land_exact=False, start_sdf_m=-25.0),                # raster-only
        ]
        out = self._report({}, records)
        self.assertIn("start-in-land 2 + DETOUR 2", out)
        self.assertIn("legacy 0/2 (0%) -> hardened 1/2 (50%)", out)
        self.assertIn("exact-inside 1 + raster-only artifact 1", out)

    def test_exact_geometry_table(self):
        base = dict(straight_blocked=False, hardened_reason="ok", hardened_anchor_exists=True, anchor_exists=True,
                    start_in_buffered_land_exact=False, start_sdf_m=300.0, straight_min_clearance_m=300.0,
                    goal_distance_m=500.0, goal_in_buffered_land_exact=False, hull_radius_m=40.0,
                    expert_hits_buffered_exact=False, expert_hits_land_exact=False,
                    straight_hits_land_exact=False, expert_min_land_distance_m=400.0)
        records = [
            dict(base),
            dict(base, straight_blocked=True, straight_min_clearance_m=-70.0,
                 expert_hits_buffered_exact=True, expert_min_land_distance_m=20.0),          # detour, margin only
            dict(base, straight_blocked=True, straight_min_clearance_m=-90.0, hardened_reason="descent_failed",
                 hardened_anchor_exists=False, expert_hits_buffered_exact=True,
                 expert_hits_land_exact=True, straight_hits_land_exact=True,
                 expert_min_land_distance_m=0.0),                                            # detour, no route, real land
            dict(base, straight_blocked=True, hardened_reason="start_not_clear", hardened_anchor_exists=False,
                 start_in_buffered_land_exact=True, start_sdf_m=-25.0, expert_hits_buffered_exact=True,
                 expert_min_land_distance_m=None),                                           # start-in-land, no land dist
        ]
        out = self._report({}, records)
        self.assertIn("does the EXPERT pass the reward's buffer", out)
        line = next(l for l in out.splitlines() if l.startswith("DETOUR (blocked, start clear)"))
        self.assertIn("100%", line)                 # both detour windows: expert > buffer
        self.assertIn("50%", line)                  # one of two touches real land
        self.assertTrue(line.rstrip().endswith("0.50"))   # ratios {20/40, 0/40}: the (upper) median is 0.50
        noroute = next(l for l in out.splitlines() if l.startswith("  of which no route in raster"))
        self.assertIn("100%", noroute)

    def test_exact_geometry_denominator_excludes_windows_without_land(self):
        base = dict(straight_blocked=False, hardened_reason="ok", hardened_anchor_exists=True, anchor_exists=True,
                    start_in_buffered_land_exact=False, start_sdf_m=300.0, straight_min_clearance_m=300.0,
                    goal_distance_m=500.0, goal_in_buffered_land_exact=False, hull_radius_m=40.0,
                    expert_hits_buffered_exact=None, expert_hits_land_exact=None,
                    straight_hits_land_exact=None, expert_min_land_distance_m=None)   # no land in range
        with_land_hit = dict(base, expert_hits_buffered_exact=True, expert_hits_land_exact=True,
                             straight_hits_land_exact=True, expert_min_land_distance_m=0.0)
        with_land_miss = dict(base, expert_hits_buffered_exact=False, expert_hits_land_exact=False,
                              straight_hits_land_exact=False, expert_min_land_distance_m=500.0)
        out = self._report({}, [dict(base)] * 8 + [with_land_hit, with_land_miss])
        line = next(l for l in out.splitlines() if l.startswith("all windows"))
        cols = line.split()
        # name tokens: all windows | n=10 | w/land=2 | then percentages over the 2 windows that have land
        self.assertEqual(cols[2:5], ["10", "2", "50%"])
        self.assertIn("w/land", out)

    def test_old_records_without_exact_fields_do_not_crash(self):
        base = dict(straight_blocked=False, hardened_reason="ok", hardened_anchor_exists=True, anchor_exists=True,
                    start_in_buffered_land_exact=False, start_sdf_m=300.0, straight_min_clearance_m=300.0,
                    goal_distance_m=500.0, goal_in_buffered_land_exact=False)
        out = self._report({}, [dict(base)])
        self.assertNotIn("does the EXPERT pass", out)

    def test_expert_clear_rows_are_parsed_and_shown(self):
        line = ("📏 EVAL-BLOCKED scenes=4800 | blocked_fraction=0.1406 | policy_crossing_blocked=0.9493 | "
                "policy_crossing_open=0.0013 | anchor_exists_blocked=0.2519 | start_in_buffered_land=0.0883 | "
                "policy_crossing_when_start_in_land=0.9976 | goal_in_buffered_land=0.0965 | detour_fraction=0.0523 | "
                "policy_crossing_detour=0.8700 | anchor_exists_detour=0.6800 | expert_clear_fraction=0.8900 | "
                "detour_expert_clear_fraction=0.0150 | policy_crossing_detour_expert_clear=0.6500 | "
                "anchor_exists_detour_expert_clear=0.9000\n")
        head = ("📏 EVAL (300 batches on rank 0, checkpoint=/x.pt, ema=False) | policy_reward=2.8 | "
                "policy_reward_feasible=6.1 | policy_crossing_all=0.13 | policy_crossing_feasible=0.03 | spread_m=8.8\n")
        with tempfile.TemporaryDirectory() as d:
            _write(d, "eval_rl_seed0_raw.node0.log", head + line)
            m = S.collect_runs(Path(d))[("rl", 0, "raw")]
        self.assertEqual(m["policy_crossing_detour_expert_clear"], 0.65)
        self.assertEqual(m["detour_expert_clear_fraction"], 0.015)
        self.assertNotIn("_derived", m)
        base = head.replace("ckpt", "ckpt") + line.replace("0.6500", "0.9000")
        out = self._report({"eval_base_seed0_raw.node0.log": base, "eval_rl_seed0_raw.node0.log": head + line})
        row = next(l for l in out.splitlines() if l.startswith("crossing | DETOUR & expert clear"))
        self.assertIn("0.9000", row)
        self.assertIn("0.6500", row)
        self.assertIn("-0.2500", row)

    def test_missing_files_do_not_crash(self):
        out = self._report({})
        self.assertIn("no eval logs found", out)


if __name__ == "__main__":
    unittest.main()
