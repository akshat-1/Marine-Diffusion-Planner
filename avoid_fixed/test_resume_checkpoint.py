"""train_goal resume: an unreadable or NaN newest checkpoint falls back to an older one, never to a silent restart.

    PYTHONPATH=<parent> python -m unittest avoid_fixed.test_resume_checkpoint
"""
import contextlib
import io
import os
import shutil
import tempfile
import unittest

import torch

from avoid_fixed import train_goal as T


def _save(path, epoch, nan=False, loss=0.5):
    w = torch.full((3,), float("nan") if nan else 1.0)
    torch.save({"model": {"w": w, "steps": torch.tensor(5)}, "epoch": epoch, "loss": loss}, path)


class ResumeChoice(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.load = lambda p: torch.load(p, map_location="cpu", weights_only=False)

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def _p(self, name):
        return os.path.join(self.d, name)

    def _pick(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return T._newest_usable_checkpoint(T._checkpoint_candidates([self.d, self.d]), self.load)

    def test_candidates_newest_first_and_unique(self):
        for ep in (2, 10, 9):
            _save(self._p(f"checkpoint_epoch_{ep}.pt"), ep)
        open(self._p("checkpoint_epoch_11.pt.tmp"), "w").close()          # a half-written save is not a candidate
        open(self._p("other.pt"), "w").close()
        got = T._checkpoint_candidates([self.d, self.d, self._p("missing")])
        self.assertEqual([e for e, _ in got], [10, 9, 2])

    def test_newest_good_one_is_used(self):
        _save(self._p("checkpoint_epoch_3.pt"), 3)
        _save(self._p("checkpoint_epoch_4.pt"), 4)
        path, ck, bad = self._pick()
        self.assertEqual((os.path.basename(path), ck["epoch"], bad), ("checkpoint_epoch_4.pt", 4, []))

    def test_unreadable_and_nan_fall_back_to_older(self):
        _save(self._p("checkpoint_epoch_3.pt"), 3)
        _save(self._p("checkpoint_epoch_4.pt"), 4, nan=True)
        with open(self._p("checkpoint_epoch_5.pt"), "wb") as fh:
            fh.write(b"truncated")
        path, ck, bad = self._pick()
        self.assertEqual(ck["epoch"], 3)
        self.assertEqual([os.path.basename(p) for p, _ in bad], ["checkpoint_epoch_5.pt", "checkpoint_epoch_4.pt"])
        self.assertTrue(bad[0][1].startswith("unreadable"))
        self.assertEqual(bad[1][1], "NaN weights")

    def test_nothing_usable(self):
        _save(self._p("checkpoint_epoch_7.pt"), 7, loss=float("inf"))
        path, ck, bad = self._pick()
        self.assertIsNone(path)
        self.assertIsNone(ck)
        self.assertEqual(bad[0][1], "non-finite loss inf")

    def test_problem_detection(self):
        self.assertIsNone(T._checkpoint_problem({"model": {"w": torch.ones(2)}, "loss": 0.1}))
        self.assertEqual(T._checkpoint_problem({"model": {}, "loss": "nan"}), "non-finite loss nan")
        self.assertIsNone(T._checkpoint_problem("not a dict"))          # left to the contract check

    def test_cli_flag_exists(self):
        import inspect
        self.assertIn("--fresh-on-unusable-checkpoint", inspect.getsource(T))


if __name__ == "__main__":
    unittest.main()
