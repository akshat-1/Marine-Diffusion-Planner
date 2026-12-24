"""Useful-window yield of screened scenario pools (eval_buffer --screen-out features), under the old (v4) and the
current (v5) land-buffer rule.

    python -m avoid_fixed.compare_screens "real train=runs/data_audit/screen_train_s*.npz" \
        "coastal=runs/data_audit/coastal_cal_s*.npz" "hot=runs/data_audit/coastal_hotp_s*.npz"

Every screened window is re-classified from its saved features (ship length, start / goal / straight-line clearance),
so pools screened under different rules are compared under the same one:
  * tier from the start clearance c0: 4 if c0 >= max(4L, 100), 2 if >= max(2L, 100), (v5 only) 1 if >= max(L, 30), else 0
  * open        straight line to the goal keeps the tier buffer B
  * near-coast  open, but the straight line passes within 2B
  * detour      straight line enters B; split by the goal's own clearance: clear (winnable) / in the buffer (approach
                corridor) / on land
  * phantom     the real path crosses land on our map (map error)
"""
import argparse
import glob

import numpy as np

KEYS = ("id", "code", "L", "B", "start_margin", "goal_margin", "straight_clear", "speed")
PHANTOM = 3


def load(pattern):
    files = sorted(glob.glob(pattern))
    if not files:
        return None
    return {k: np.concatenate([np.load(f)[f"feat_{k}"] for f in files]) for k in KEYS}


def window_masks(F, rule="v5"):
    """Per-window boolean masks of the categories below (same definitions as classify)."""
    L = F["L"].astype(float)
    c0 = F["start_margin"] + F["B"]
    gclr = F["goal_margin"] + F["B"]
    sc = F["straight_clear"]
    b4, b2, b1 = np.maximum(4 * L, 100.0), np.maximum(2 * L, 100.0), np.maximum(L, 30.0)
    tier = np.where(c0 >= b4, 4, np.where(c0 >= b2, 2, np.where((c0 >= b1) & (rule == "v5"), 1, 0)))
    Bt = np.select([tier == 4, tier == 2, tier == 1], [b4, b2, b1], 0.0)
    ok = (tier > 0) & (F["code"] != PHANTOM)
    moving = F["speed"] >= 0.5
    det = ok & (sc < Bt)
    return {"open": ok & (sc >= Bt), "near_open": ok & (sc >= Bt) & (sc < 2 * Bt),
            "winnable": det & (gclr >= Bt), "corridor": det & (gclr >= 0) & (gclr < Bt),
            "goal_on_land": det & (gclr < 0), "phantom": F["code"] == PHANTOM, "tier0": tier == 0,
            "useful": det & (gclr >= 0) & moving}


def classify(F, rule):
    L = F["L"].astype(float)
    c0 = F["start_margin"] + F["B"]                 # start hull-edge clearance (B of whichever rule screened it)
    gclr = F["goal_margin"] + F["B"]
    sc = F["straight_clear"]
    b4, b2, b1 = np.maximum(4 * L, 100.0), np.maximum(2 * L, 100.0), np.maximum(L, 30.0)
    tier = np.where(c0 >= b4, 4, np.where(c0 >= b2, 2, np.where((c0 >= b1) & (rule == "v5"), 1, 0)))
    Bt = np.select([tier == 4, tier == 2, tier == 1], [b4, b2, b1], 0.0)
    ok = (tier > 0) & (F["code"] != PHANTOM)
    moving = F["speed"] >= 0.5
    det = ok & (sc < Bt)
    out = {
        "windows": len(L),
        "moving": moving.mean(),
        "open water": (ok & (sc >= Bt)).mean(),
        "near-coast open (<2B)": (ok & (sc >= Bt) & (sc < 2 * Bt)).mean(),
        "detour, goal clear (winnable)": (det & (gclr >= Bt)).mean(),
        "detour, goal in buffer (corridor)": (det & (gclr >= 0) & (gclr < Bt)).mean(),
        "detour, goal on land": (det & (gclr < 0)).mean(),
        "phantom (map error)": (F["code"] == PHANTOM).mean(),
        "start too close (tier 0)": (tier == 0).mean(),
        "moving detour, goal in water": (det & (gclr >= 0) & moving).mean(),
    }
    if rule == "v5":
        out["  share of detours in confined tier"] = (det & (tier == 1)).sum() / max(1, det.sum())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pools", nargs="+", help="name=glob of screen npz files")
    args = ap.parse_args()
    data = {}
    for spec in args.pools:
        name, pattern = spec.split("=", 1)
        F = load(pattern)
        if F is None:
            print(f"(no files for {name}: {pattern})")
            continue
        data[name] = F
    for rule in ("v4", "v5"):
        res = {n: classify(F, rule) for n, F in data.items()}
        names = list(res)
        print(f"\n=== rule {rule}")
        print(f"{'':38s}" + "".join(f"{n:>16s}" for n in names))
        for k in res[names[0]]:
            vals = [res[n][k] for n in names]
            print(f"{k:38s}" + "".join(f"{v:16,d}" if k == "windows" else f"{100 * v:15.2f}%" for v in vals))


if __name__ == "__main__":
    main()
