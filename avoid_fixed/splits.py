"""The evaluation hold-out split, in one place for every trainer, evaluator and generator that must agree on it.

A scenario FILE is held out when ``crc32(basename) % 10000 < round(frac * 10000)``: every window of a file is on the
same side, and keying on the basename keeps the split identical across machines and directory layouts.  The default
fraction 0.3 is train_rl's label hold-out.  The independent audits (audit_*.py, diagnose_synth_flags.py) keep their
own copy on purpose: they check this rule instead of reusing it.
"""
import os
import zlib

EVAL_HOLDOUT_FRAC = 0.3


def eval_holdout(path, frac=EVAL_HOLDOUT_FRAC) -> bool:
    """True when the scenario file ``path`` (a path or a basename) belongs to the evaluation hold-out."""
    return (zlib.crc32(os.path.basename(str(path)).encode("utf-8")) % 10000) < int(round(frac * 10000))


__all__ = ["EVAL_HOLDOUT_FRAC", "eval_holdout"]
