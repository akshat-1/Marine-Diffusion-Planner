"""What does the RL weighting actually reward?  Analyses a train_rl component dump.

    RL_DUMP_COMPONENTS=dump.npz RL_DUMP_MAX_SCENES=600 python -m avoid_fixed.train_rl --eval-only ...
    python -m avoid_fixed.diagnose_rl_weighting dump.npz [--beta 1.0]

Recomputes the trainer's weights on POLICY slots (safety gate, then z-score among safe samples,
then exp(beta*z); solo safe sample = 1; ties with std <= 0.05 are discarded) and reports:
  * how often a scene gives any policy signal at all, by open / blocked,
  * which weighted reward components explain the within-group spread of the total (variance share,
    and correlation with the total),
  * whether the weighting moves toward the goal: weighted vs unweighted goal error of safe samples,
    and the goal error of the top-weight sample vs the other safe samples.
"""
import argparse

import numpy as np

# reward_fn.compute_maritime_rewards defaults (train_rl passes none of these)
WEIGHTS = {"r_safe_dist": 4.0, "r_upright": 3.0, "r_goal": 0.5, "r_kinematics": 2.0, "r_comfort": 1.5,
           "r_colregs": 3.5, "r_geodesic": 1.0}


def group_weights(total, safe, beta, min_std=0.05):
    w = np.zeros_like(total)
    cnt = safe.sum(1)
    for i in range(total.shape[0]):
        m = safe[i]
        if cnt[i] == 1:
            w[i, m] = 1.0
        elif cnt[i] >= 2:
            r = total[i, m]
            sd = r.std()
            if sd > min_std:
                w[i, m] = np.exp(np.clip(beta * (r - r.mean()) / (sd + 1e-6), -20, 20))
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("--beta", type=float, default=1.0)
    args = ap.parse_args()
    d = np.load(args.dump)
    pol = ~d["anchor_slot"][0]
    total, safe = d["total"][:, pol], d["safe"][:, pol].astype(bool)
    gerr, goal_m, blocked = d["goal_err_m"][:, pol], d["goal_m"][:, 0], d["blocked"][:, 0].astype(bool)
    S, G = total.shape
    w = group_weights(total, safe, args.beta)
    cnt = safe.sum(1)
    print(f"scenes={S} G={G} beta={args.beta}")
    for name, m in (("all", np.ones(S, bool)), ("open", ~blocked), ("blocked", blocked)):
        if m.sum() == 0:
            continue
        print(f"  {name:8s} n={m.sum():4d}  safe samples {safe[m].mean():.3f} | scenes with 0 safe {np.mean(cnt[m] == 0):.3f}, "
              f"1 safe (solo) {np.mean(cnt[m] == 1):.3f}, >=2 safe {np.mean(cnt[m] >= 2):.3f}, "
              f"of those tied/discarded {np.mean([(cnt[i] >= 2) and w[i].sum() == 0 for i in np.where(m)[0]]):.3f}")

    multi = np.where((cnt >= 2) & (w.sum(1) > 0))[0]
    print(f"\n=== within-group spread among SAFE policy samples ({multi.size} groups with >=2 safe, not tied)")
    comps = [c for c in WEIGHTS if c in d.files]
    share, corr = {c: [] for c in comps}, {c: [] for c in comps}
    var_tot = []
    for i in multi:
        m = safe[i]
        t = total[i, m]
        vt = t.var()
        var_tot.append(vt)
        for c in comps:
            x = WEIGHTS[c] * d[c][i, pol][m]
            share[c].append(x.var())
            if x.std() > 1e-9 and t.std() > 1e-9:
                corr[c].append(np.corrcoef(x, t)[0, 1])
    vt = np.sum(var_tot)
    print(f"  {'component (x weight)':22s} {'var share':>9s} {'corr w/ total':>13s}")
    for c in sorted(comps, key=lambda c: -np.sum(share[c])):
        print(f"  {c + ' x' + str(WEIGHTS[c]):22s} {np.sum(share[c]) / max(vt, 1e-12):9.3f} "
              f"{(np.mean(corr[c]) if corr[c] else float('nan')):13.3f}")
    print("  (var shares need not sum to 1: components co-vary)")

    print("\n=== does the weighting pull toward the goal? (safe policy samples)")
    for name, sel in (("all", multi), ("open", multi[~blocked[multi]]), ("blocked", multi[blocked[multi]])):
        if sel.size == 0:
            continue
        unw = np.mean([gerr[i, safe[i]].mean() for i in sel])
        wtd = np.mean([(gerr[i] * w[i]).sum() / w[i].sum() for i in sel])
        top = np.array([gerr[i, np.argmax(w[i])] for i in sel])
        rest = np.array([gerr[i, safe[i] & (np.arange(G) != np.argmax(w[i]))].mean() for i in sel])
        print(f"  {name:8s} n={sel.size:4d}  goal err: unweighted {unw:6.1f} m  weighted {wtd:6.1f} m  "
              f"| top-weight sample {top.mean():6.1f} m vs other safe {rest.mean():6.1f} m  "
              f"(top is closer to goal in {np.mean(top < rest):.2f} of groups)")
    far = multi[goal_m[multi] > 450]
    if far.size:
        top = np.array([gerr[i, np.argmax(w[i])] for i in far])
        rest = np.array([gerr[i, safe[i] & (np.arange(G) != np.argmax(w[i]))].mean() for i in far])
        print(f"  goal>450m n={far.size:4d}  top-weight {top.mean():6.1f} m vs other safe {rest.mean():6.1f} m "
              f"(top closer in {np.mean(top < rest):.2f})")
    ess = np.array([w[i].sum() ** 2 / (w[i] ** 2).sum() for i in multi])
    print(f"\n  ESS among groups with >=2 safe: mean {ess.mean():.2f} of {G}; "
          f"max weight share mean {np.mean([w[i].max() / w[i].sum() for i in multi]):.2f}")


if __name__ == "__main__":
    main()
