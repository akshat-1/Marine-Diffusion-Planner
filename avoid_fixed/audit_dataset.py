"""Data-centric audit of the synthetic pools (stage 2 of audit_synthetic.py; same independence rule: nothing from the
generator, the planner or the training code is imported).

Reference data: real windows sampled straight from the scenario XMLs of the pools' source dirs, split by the eval's
crc32 rule into REF_train (files training may use) and REF_holdout (files the evaluation uses).  Reference windows
follow the generator's seed conditions (30 contiguous frames, mean speed >= 0.5 m/s, max <= 25 m/s, start tier >= 1)
and are labelled open / detour with the same straight-line rule; windows whose real track crosses land (map errors,
"phantom" in eval_buffer) are counted and left out.

Questions answered per pool (and for REF_train as the baseline a perfect pool would reach):
  1 redundancy   windows per real seed window, near-duplicates among them (mean point distance < max(25 m, 5 % of
                 path)), effective sample count, overlapping contexts (same ship, starts < 15 frames apart), files,
                 ships, days / batches (effective number = exp(entropy)), top-10 file share, seeds shared across pools
  2 coverage     per-feature quantiles vs REF_holdout, normalised Wasserstein-1, held-out mass in bins the pool
                 barely covers, pool mass outside the held-out range; ship types (total variation distance)
  3 diversity    per-feature spread ratio pool / REF_holdout; nearest-neighbour spread of trajectory shapes
  4 eval match   precision / recall / density / coverage (Naeem et al. 2020, k = 5) of the pool against REF_holdout on
                 standardised descriptors and on trajectory shapes; a domain classifier (synthetic vs held-out) AUC
                 with permutation importances (0.5 = indistinguishable); all also for detour windows only
  5 balance      kind, tier, rotated / scaled goals, inserted land; vs REF_holdout
  6 label noise  map-error seeds, history jumps, defaulted lengths, speed spikes, zig-zag, slow ships, goals inside
                 the buffer, bad anchor headings (flags from stage 1), vs REF
Not computed here: training value (needs a GPU ablation: train with / without each pool, evaluate on held-out).
"""
import glob
import json
import math
import os
import random
import zlib
from collections import Counter, defaultdict
from multiprocessing import Pool

import numpy as np

from . import audit_synthetic as A

NUM = ("speed_mean", "speed_cv", "accel_max", "L", "start_clear", "goal_clear", "min_clear", "chord_m",
       "path_over_chord", "lat_dev_max", "total_turn_deg", "max_turn_deg", "zigzag", "max_hdg_rate_dps",
       "max_drift_deg", "line_clear_minus_B", "traffic_n3km", "traffic_min_m", "tier", "detour")
LOGF = {"start_clear", "goal_clear", "min_clear", "chord_m", "lat_dev_max", "traffic_min_m"}
CAP = {"start_clear": 8000.0, "goal_clear": 8000.0, "min_clear": 8000.0, "traffic_min_m": 20000.0,
       "line_clear_minus_B": 8000.0, "path_over_chord": 10.0}
REF_TR, REF_HO = "REF_train", "REF_holdout"
# scene context (what the seed selection decides) vs behaviour (what the generator's teacher does)
CONTEXT = ("speed_mean", "L", "start_clear", "traffic_n3km", "traffic_min_m", "tier")
BEHAVIOUR = tuple(k for k in NUM if k not in CONTEXT)
CI = [NUM.index(k) for k in CONTEXT]
BI = [NUM.index(k) for k in BEHAVIOUR]


# ------------------------------------------------------------------ reference sampling
def _ref_file(args):
    path, split, n_win, seed = args
    rng = random.Random(zlib.crc32(os.path.basename(path).encode()) ^ seed)
    out = []
    meta = {}
    try:
        dt, land_pts, ships = A.load_scene(path, meta)
    except Exception:
        return out, Counter({"unreadable": 1})
    cnt = Counter()
    cands = []
    for sid, (L, W, arr) in ships.items():
        if len(arr) < A.WIN:
            continue
        for sf in range(0, len(arr) - A.WIN + 1, 5):
            cands.append((sid, sf))
    rng.shuffle(cands)
    import shapely
    for tried, (sid, sf) in enumerate(cands):
        if len(out) >= n_win or tried >= 60:
            break
        st = ships[sid][2][sf:sf + A.WIN]
        if np.any(np.diff(st[:, 0]) != 1):
            continue
        P = st[:, 1:3]
        sp = np.linalg.norm(np.diff(P[A.OBS - 1:], axis=0), axis=1) / dt
        if not np.all(np.isfinite(sp)) or sp.max() > 25.0 or sp.mean() < 0.5:
            cnt["not_moving"] += 1
            continue
        L = A.eff_len(float(ships[sid][0]))
        anchor = P[A.OBS - 1]
        land, _ = A.land_geom(land_pts, anchor)
        if land is None:
            cnt["no_land"] += 1
            continue
        c0 = float(shapely.distance(land, shapely.points(anchor[None]))[0]) - 0.5 * L
        tier = A.tier_of(c0, L)
        if tier <= 0:
            cnt["tier0"] += 1
            continue
        hc = math.atan2(*(P[A.OBS - 1] - P[A.OBS - 2])[::-1]) if np.linalg.norm(P[A.OBS - 1] - P[A.OBS - 2]) > 1.0 \
            else st[A.OBS - 1, 3]
        t_lo = int(st[0, 0])
        ships_xy = []
        for oid, (Lo, _, arr) in ships.items():
            if oid == sid or len(arr) == 0:
                continue
            tt = {int(a[0]): a for a in arr}
            for k in range(A.PRED):
                a = tt.get(t_lo + A.OBS + k)
                if a is not None:
                    ships_xy.append((k, a[1:3], A.eff_len(float(Lo))))
        m, _ = A.track_metrics(anchor, hc, st[A.OBS - 1, 3], P[A.OBS:], st[A.OBS:, 3], st[A.OBS:, 4], st[A.OBS:, 5],
                               st[A.OBS:, 6], dt, land, 0.5 * L, L, tier, ships_xy)
        if m["min_clear"] < 0.0:
            cnt["phantom"] += 1                    # real track crosses land: map error, excluded like eval_buffer
            continue
        ctx = A.window_context(path, meta, ships, sid, sf, st, anchor, dt)
        flags = []
        A.add_noise_flags(flags, m, None, ctx, P, dt)
        if np.linalg.norm(P[A.OBS - 1] - P[A.OBS - 2]) / dt >= A.MOVING_MPS and \
                abs(float(A.wrap(hc - st[A.OBS - 1, 3]))) > math.radians(30.0):
            flags.append("anchor_heading_bad")
        kind = "detour" if m["line_clear_minus_B"] < 0.0 else "open"
        out.append({"pool": split, "id": f"{os.path.basename(path)}:{sid}:{sf}", "kind": kind, "tier": tier,
                    "tier_recomputed": tier, "start_clear": c0, "rot": 0.0, "scale": 1.0, "flags": flags,
                    "syn": m, "ctx": ctx, "dir": os.path.dirname(path)})
        cnt["kept"] += 1
    return out, cnt


def sample_reference(ref_dirs, n_files, n_win, procs, seed):
    jobs = []
    rng = random.Random(seed)
    for pat in ref_dirs:
        for d in sorted(glob.glob(pat)):
            if not os.path.isdir(d):
                continue
            files = sorted(f for f in os.listdir(d) if f.endswith(".xml"))
            for split in (REF_TR, REF_HO):
                fs = [f for f in files if A.is_holdout(f) == (split == REF_HO)]
                for f in rng.sample(fs, min(n_files, len(fs))):
                    jobs.append((os.path.join(d, f), split, n_win, seed))
    print(f"[data] reference: {len(jobs)} files from {len(ref_dirs)} dir patterns", flush=True)
    refs, cnt = [], Counter()
    with Pool(procs) as pool:
        for out, c in pool.imap_unordered(_ref_file, jobs, chunksize=4):
            refs.extend(out)
            cnt.update(c)
    print(f"[data] reference windows: {Counter(r['pool'] for r in refs)} filter counts {dict(cnt)}", flush=True)
    return refs, dict(cnt)


# ------------------------------------------------------------------ features
def feat_matrix(rs):
    X = np.zeros((len(rs), len(NUM)))
    for i, r in enumerate(rs):
        m, c = r["syn"], r["ctx"]
        row = []
        for k in NUM:
            if k == "L":
                v = c["L"]
            elif k == "traffic_n3km":
                v = c["traffic_n3km"]
            elif k == "start_clear":
                v = r.get("start_clear", float("nan"))
            elif k == "tier":
                v = r.get("tier_recomputed", 0.0)
            elif k == "detour":
                v = 1.0 if r.get("kind") == "detour" else 0.0
            else:
                v = m.get(k, float("nan"))
            v = float(v) if v is not None else float("nan")
            if k in CAP and not math.isnan(v):
                v = float(np.clip(v, -CAP[k], CAP[k]))
            if k in LOGF:
                v = math.log1p(max(v, 0.0))
            elif k == "line_clear_minus_B":
                v = math.copysign(math.log1p(abs(v)), v)
            row.append(v)
        X[i] = row
    return X


def shapes(rs):
    return np.asarray([r["syn"]["shape"] for r in rs], float)


# ------------------------------------------------------------------ metrics
def wasserstein_norm(a, b):
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 5 or len(b) < 5:
        return None
    p = np.linspace(0.01, 0.99, 99)
    sd = float(np.std(b))
    return round(float(np.mean(np.abs(np.quantile(a, p) - np.quantile(b, p))) / (sd if sd > 1e-9 else 1.0)), 3)


def coverage_gaps(a, ref, nbins=20):
    """Held-out mass in quantile bins where the pool has < 20 % of the held-out density; pool mass outside the
    held-out [0.5 %, 99.5 %] range."""
    a, ref = a[np.isfinite(a)], ref[np.isfinite(ref)]
    if len(a) < 20 or len(ref) < 20:
        return None, None
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, nbins + 1)))
    if len(edges) < 3:
        return 0.0, round(float(np.mean((a < ref.min()) | (a > ref.max()))), 4)
    hr = np.histogram(np.clip(ref, edges[0], edges[-1]), edges)[0] / len(ref)
    ha = np.histogram(np.clip(a, edges[0], edges[-1]), edges)[0] / len(a)
    gap = float(hr[ha < 0.2 * hr].sum())
    lo, hi = np.quantile(ref, [0.005, 0.995])
    return round(gap, 4), round(float(np.mean((a < lo) | (a > hi))), 4)


def _pdist(X, Y, chunk=2048):
    out = np.empty((len(X), len(Y)), np.float32)
    yy = (Y ** 2).sum(1)
    for i in range(0, len(X), chunk):
        x = X[i:i + chunk]
        d = (x ** 2).sum(1)[:, None] + yy[None] - 2.0 * x @ Y.T
        out[i:i + chunk] = np.sqrt(np.maximum(d, 0.0))
    return out


def prdc(real, fake, k=5):
    """Precision / recall / density / coverage (Naeem et al. 2020)."""
    if len(real) <= k or len(fake) <= k:
        return None
    drr = _pdist(real, real)
    dff = _pdist(fake, fake)
    rr = np.partition(drr, k, axis=1)[:, k]
    rf = np.partition(dff, k, axis=1)[:, k]
    drf = _pdist(real, fake)
    prec = float((drf <= rr[:, None]).any(0).mean())
    rec = float((drf <= rf[None, :]).any(1).mean())
    dens = float((drf <= rr[:, None]).sum(0).mean() / k)
    cov = float((drf.min(1) <= rr).mean())
    return {"precision": round(prec, 3), "recall": round(rec, 3), "density": round(dens, 3), "coverage": round(cov, 3)}


def auc(y, s):
    order = np.argsort(s)
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    n1 = y.sum()
    n0 = len(y) - n1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1))


def domain_auc(Xa, Xb, seed=0, cols=None):
    """Classifier pool (1) vs held-out (0): test AUC and the features whose permutation costs the most AUC."""
    names = NUM if cols is None else [NUM[j] for j in cols]
    if cols is not None:
        Xa, Xb = Xa[:, cols], Xb[:, cols]
    n = min(len(Xa), len(Xb), 6000)
    if n < 100:
        return None
    rng = np.random.default_rng(seed)
    Xa, Xb = Xa[rng.choice(len(Xa), n, replace=False)], Xb[rng.choice(len(Xb), n, replace=False)]
    X = np.vstack([Xa, Xb])
    y = np.r_[np.ones(n), np.zeros(n)]
    X = np.where(np.isfinite(X), X, np.nanmedian(np.where(np.isfinite(X), X, np.nan), axis=0))
    idx = rng.permutation(len(X))
    cut = int(0.7 * len(X))
    tr, te = idx[:cut], idx[cut:]
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=31, random_state=seed)
        clf.fit(X[tr], y[tr])
        score = lambda Z: clf.predict_proba(Z)[:, 1]
        model = "hist_gradient_boosting"
    except Exception:
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        Z = (X[tr] - mu) / sd
        w = np.zeros(Z.shape[1])
        b = 0.0
        for _ in range(500):
            p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
            w -= 0.1 * (Z.T @ (p - y[tr]) / len(Z) + 1e-3 * w)
            b -= 0.1 * float(np.mean(p - y[tr]))
        score = lambda Q: 1.0 / (1.0 + np.exp(-(((Q - mu) / sd) @ w + b)))
        model = "logistic"
    base = auc(y[te], score(X[te]))
    imp = {}
    for j, name in enumerate(names):
        Xp = X[te].copy()
        Xp[:, j] = rng.permutation(Xp[:, j])
        imp[name] = round(base - auc(y[te], score(Xp)), 4)
    top = dict(sorted(imp.items(), key=lambda kv: -kv[1])[:6])
    return {"auc": round(base, 3), "model": model, "n_each": n, "top_features": top}


def near_duplicates(rs):
    """Within each real seed window: greedy clusters of variants whose trajectories are near-identical."""
    groups = defaultdict(list)
    for r in rs:
        c = r["ctx"]
        groups[(c["src"], c["ego"], c["start"])].append(np.asarray(r["syn"]["shape"], float).reshape(-1, 2))
    sizes = np.array([len(g) for g in groups.values()])
    n_pairs = n_dup_pairs = 0
    eff = 0
    for g in groups.values():
        reps = []
        for s in g:
            plen = float(np.linalg.norm(np.diff(np.vstack([[0, 0], s]), axis=0), axis=1).sum())
            thr = max(25.0, 0.05 * plen)
            dup = False
            for t in reps:
                if float(np.linalg.norm(s - t, axis=1).mean()) < thr:
                    dup = True
                    break
            if not dup:
                reps.append(s)
        eff += len(reps)
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                n_pairs += 1
                plen = float(np.linalg.norm(np.diff(np.vstack([[0, 0], g[i]]), axis=0), axis=1).sum())
                if float(np.linalg.norm(g[i] - g[j], axis=1).mean()) < max(25.0, 0.05 * plen):
                    n_dup_pairs += 1
    return {"seed_windows": int(len(groups)), "windows_per_seed_mean": round(float(sizes.mean()), 2),
            "windows_per_seed_p95": int(np.percentile(sizes, 95)), "windows_per_seed_max": int(sizes.max()),
            "near_duplicate_pairs_pct": round(100.0 * n_dup_pairs / max(n_pairs, 1), 2),
            "effective_windows_after_near_dup": int(eff)}


def concentration(rs):
    ctx = [r["ctx"] for r in rs]
    files = Counter(c["src"] for c in ctx)
    grp = Counter(c["group"] for c in ctx)
    p = np.array(list(grp.values()), float) / len(ctx)
    blocks = {(c["src"], c["ego"], c["start"] // A.OBS) for c in ctx}
    top10 = sum(v for _, v in files.most_common(10)) / len(ctx)
    return {"files": len(files), "ships": len({(c["src"], c["ego"]) for c in ctx}),
            "independent_contexts": len(blocks), "groups": len(grp),
            "effective_groups_exp_entropy": round(float(np.exp(-(p * np.log(p)).sum())), 1),
            "top10_files_share_pct": round(100.0 * top10, 2),
            "top_groups": [f"{g} {100.0 * v / len(ctx):.1f}%" for g, v in grp.most_common(5)]}


def tvd(a, b):
    ca, cb = Counter(a), Counter(b)
    na, nb = max(sum(ca.values()), 1), max(sum(cb.values()), 1)
    return round(0.5 * sum(abs(ca[k] / na - cb[k] / nb) for k in set(ca) | set(cb)), 3)


# ------------------------------------------------------------------ main analysis
def run(results, ref_dirs, out_dir, procs=8, ref_files=1200, ref_windows=3, seed=0, plots=True):
    syn = [r for r in results if "syn" in r and "ctx" in r]
    refs, ref_cnt = sample_reference(ref_dirs, ref_files, ref_windows, procs, seed)
    by = defaultdict(list)
    for r in syn + refs:
        by[r["pool"]].append(r)
    pools = sorted(p for p in by if not p.startswith("REF_"))
    ho = by.get(REF_HO, [])
    if len(ho) < 50:
        print(f"[data] too few held-out reference windows ({len(ho)}): eval-match metrics skipped", flush=True)
    rep = {"reference_dirs": ref_dirs, "reference_filter_counts": ref_cnt,
           "reference_windows": {k: len(v) for k, v in by.items() if k.startswith("REF_")}, "pools": {}}
    Xho = feat_matrix(ho) if ho else None
    sho = shapes(ho) / 500.0 if ho else None
    mu = np.nanmean(Xho, 0) if Xho is not None else None
    sd = np.nanstd(Xho, 0) + 1e-9 if Xho is not None else None
    rng = np.random.default_rng(seed)

    def std_(X):
        Z = (X - mu) / sd
        return np.where(np.isfinite(Z), Z, 0.0)

    def sub(X, n=3000):
        return X[rng.choice(len(X), min(n, len(X)), replace=False)] if len(X) else X

    all_seed_keys = {p: {(r["ctx"]["src"], r["ctx"]["ego"], r["ctx"]["start"]) for r in by[p]} for p in pools}
    for p in pools + [REF_TR, REF_HO]:
        rs = by.get(p, [])
        if not rs:
            continue
        X = feat_matrix(rs)
        e = {"windows": len(rs)}
        # 1 redundancy
        if not p.startswith("REF_"):
            e["redundancy"] = near_duplicates(rs)
            mine = all_seed_keys[p]
            e["redundancy"]["seeds_shared_with_other_pools_pct"] = {
                q: round(100.0 * len(mine & all_seed_keys[q]) / max(len(mine), 1), 1) for q in pools if q != p
                and mine & all_seed_keys[q]}
        e["concentration"] = concentration(rs)
        # 5 balance
        e["balance"] = {"kind_pct": {k: round(100.0 * v / len(rs), 1) for k, v in Counter(r["kind"] for r in rs).items()},
                        "tier_pct": {str(k): round(100.0 * v / len(rs), 1) for k, v in
                                     sorted(Counter(r.get("tier_recomputed") for r in rs).items())},
                        "rotated_goal_pct": round(100.0 * np.mean([abs(float(r.get("rot") or 0)) > 0 for r in rs]), 1),
                        "scaled_goal_pct": round(100.0 * np.mean([abs(float(r.get("scale") or 1) - 1) > 1e-6 for r in rs]), 1),
                        "ship_types": dict(Counter(r["ctx"]["type"] for r in rs).most_common(6))}
        # 6 label noise
        fl = Counter(f for r in rs for f in set(r["flags"]))
        e["label_noise_pct"] = {f: round(100.0 * fl.get(f, 0) / len(rs), 2) for f in
                                ("seed_map_error", "history_teleport", "length_defaulted", "accel_spike", "zigzag",
                                 "slow_ship", "goal_in_buffer", "anchor_heading_bad", "start_jump", "traffic_collision")}
        # 2-4 vs held-out
        if Xho is not None and len(ho) >= 50 and p != REF_HO:
            feats = {}
            for j, k in enumerate(NUM):
                gap, ood = coverage_gaps(X[:, j], Xho[:, j])
                feats[k] = {"w1_norm": wasserstein_norm(X[:, j], Xho[:, j]), "heldout_mass_uncovered": gap,
                            "pool_mass_outside_heldout": ood,
                            "spread_ratio": round(float(np.nanstd(X[:, j]) / (np.nanstd(Xho[:, j]) + 1e-9)), 3)}
            e["vs_heldout_features"] = feats
            e["ship_type_tvd_vs_heldout"] = tvd([r["ctx"]["type"] for r in rs], [r["ctx"]["type"] for r in ho])
            e["prdc_descriptors"] = prdc(sub(std_(Xho)), sub(std_(X)))
            e["prdc_shapes"] = prdc(sub(sho), sub(shapes(rs) / 500.0))
            e["domain_classifier"] = domain_auc(X, Xho, seed)
            e["domain_classifier_context"] = domain_auc(X, Xho, seed, CI)
            e["domain_classifier_behaviour"] = domain_auc(X, Xho, seed, BI)
            det = [i for i, r in enumerate(rs) if r["kind"] == "detour"]
            det_ho = [i for i, r in enumerate(ho) if r["kind"] == "detour"]
            if len(det) >= 50 and len(det_ho) >= 50:
                e["detour_only"] = {
                    "prdc_descriptors": prdc(sub(std_(Xho[det_ho])), sub(std_(X[det]))),
                    "prdc_shapes": prdc(sub(sho[det_ho]), sub(shapes([rs[i] for i in det]) / 500.0)),
                    "domain_classifier": domain_auc(X[det], Xho[det_ho], seed),
                    "domain_classifier_context": domain_auc(X[det], Xho[det_ho], seed, CI),
                    "domain_classifier_behaviour": domain_auc(X[det], Xho[det_ho], seed, BI),
                    "w1_norm": {k: wasserstein_norm(X[det, j], Xho[det_ho, j]) for j, k in enumerate(NUM)}}
            # 3 diversity of trajectory shapes: median distance to the nearest other window
            S = sub(shapes(rs) / 500.0, 2000)
            D = _pdist(S, S)
            np.fill_diagonal(D, np.inf)
            e["shape_nn_median"] = round(float(np.median(D.min(1))), 4)
        # generator effect alone: synthetic vs the REAL future of the very same seed windows (same scene context)
        seeds_real = [dict(r, syn=r["real"], kind=("detour" if r["real"]["line_clear_minus_B"] < 0.0 else "open"))
                      for r in rs if r.get("real")]
        if len(seeds_real) >= 100:
            Xs = feat_matrix(seeds_real)
            own = [i for i, r in enumerate(rs) if r.get("real")]
            e["vs_own_seed_real_futures"] = {
                "domain_classifier_behaviour": domain_auc(X[own], Xs, seed, BI),
                "w1_norm": {k: wasserstein_norm(X[own][:, j], Xs[:, j]) for j, k in enumerate(NUM) if k in BEHAVIOUR},
                "seed_real_detour_pct": round(100.0 * np.mean([r["kind"] == "detour" for r in seeds_real]), 1)}
        rep["pools"][p] = e
        print(f"[data] {p}: done", flush=True)
    if ho:
        S = sub(sho, 2000)
        D = _pdist(S, S)
        np.fill_diagonal(D, np.inf)
        rep["pools"].setdefault(REF_HO, {})["shape_nn_median"] = round(float(np.median(D.min(1))), 4)
    rep["feature_quantiles"] = {p: {k: A.q(feat_matrix(by[p])[:, j].tolist(), (5, 50, 95)) for j, k in enumerate(NUM)}
                                for p in pools + [REF_TR, REF_HO] if by.get(p)}
    rep["not_computed"] = "training value: needs a GPU ablation (mid-train with / without each pool, eval on held-out)"
    with open(os.path.join(out_dir, "data_centric.json"), "w") as fh:
        json.dump(rep, fh, indent=1, default=float)
    write_md(rep, os.path.join(out_dir, "data_centric.md"))
    if plots:
        plot_dists(by, pools, os.path.join(out_dir, "plots_data"))
    print(f"[data] report -> {out_dir}/data_centric.md", flush=True)
    return rep


def write_md(rep, path):
    P = rep["pools"]
    L = ["# Data-centric audit of the synthetic pools", "",
         f"Reference windows: {rep['reference_windows']} (filters: {rep['reference_filter_counts']})", "",
         "## 1 Redundancy and concentration", "",
         "| pool | windows | seed windows | per seed mean / p95 / max | near-dup pairs % | effective after near-dup | "
         "independent contexts | files | ships | groups (effective) | top-10 files % |", "|" + "---|" * 11]
    for p, e in P.items():
        if "concentration" not in e:
            continue
        r = e.get("redundancy", {})
        c = e["concentration"]
        L.append(f"| {p} | {e['windows']} | {r.get('seed_windows', '-')} | {r.get('windows_per_seed_mean', '-')} / "
                 f"{r.get('windows_per_seed_p95', '-')} / {r.get('windows_per_seed_max', '-')} | "
                 f"{r.get('near_duplicate_pairs_pct', '-')} | {r.get('effective_windows_after_near_dup', '-')} | "
                 f"{c['independent_contexts']} | {c['files']} | {c['ships']} | {c['groups']} ({c['effective_groups_exp_entropy']}) | "
                 f"{c['top10_files_share_pct']} |")
    L += ["", "## 2-4 Match with the held-out evaluation distribution", "",
          "PRDC: precision = share of the pool inside the held-out data's support (realism), recall / coverage = share "
          "of the held-out data the pool covers (diversity).  Domain AUC 0.5 = indistinguishable from held-out.", "",
          "| pool | desc P / R / D / C | shape P / R / D / C | domain AUC all / context / behaviour (top features) | "
          "detour-only AUC all / context / behaviour | detour-only shape R / C | vs own seeds' real futures: behaviour AUC "
          "(top) | shape NN median |", "|" + "---|" * 8]
    for p, e in P.items():
        if "prdc_descriptors" not in e:
            continue
        f = lambda d: " / ".join(str(d[k]) for k in ("precision", "recall", "density", "coverage")) if d else "-"
        g = lambda d: (d or {}).get("auc", "-")
        dc = e.get("domain_classifier") or {}
        do = e.get("detour_only", {})
        ds = do.get("prdc_shapes") or {}
        vs = (e.get("vs_own_seed_real_futures") or {}).get("domain_classifier_behaviour") or {}
        L.append(f"| {p} | {f(e['prdc_descriptors'])} | {f(e['prdc_shapes'])} | {g(dc)} / "
                 f"{g(e.get('domain_classifier_context'))} / {g(e.get('domain_classifier_behaviour'))} "
                 f"({', '.join(list(dc.get('top_features', {}))[:3])}) | {g(do.get('domain_classifier'))} / "
                 f"{g(do.get('domain_classifier_context'))} / {g(do.get('domain_classifier_behaviour'))} | "
                 f"{ds.get('recall', '-')} / {ds.get('coverage', '-')} | {vs.get('auc', '-')} "
                 f"({', '.join(list(vs.get('top_features', {}))[:3])}) | {e.get('shape_nn_median', '-')} |")
    if REF_HO in P:
        L.append(f"| {REF_HO} | - | - | - | - | - | - | {P[REF_HO].get('shape_nn_median', '-')} |")
    L += ["", "### Per-feature distance to held-out (W1 / held-out std; held-out mass the pool barely covers; "
          "spread ratio pool / held-out)", "",
          "| feature | " + " | ".join(p for p in P if "vs_heldout_features" in P[p]) + " |",
          "|---|" + "---|" * sum(1 for p in P if "vs_heldout_features" in P[p])]
    for k in NUM:
        cells = []
        for p, e in P.items():
            if "vs_heldout_features" not in e:
                continue
            v = e["vs_heldout_features"][k]
            cells.append(f"{v['w1_norm']}; {v['heldout_mass_uncovered']}; {v['spread_ratio']}")
        L.append(f"| {k} | " + " | ".join(cells) + " |")
    L += ["", "## 5 Balance", "", "| pool | kind % | tier % | rotated % | scaled % | ship types (TVD vs held-out) |",
          "|---|---|---|---|---|---|"]
    for p, e in P.items():
        if "balance" not in e:
            continue
        b = e["balance"]
        L.append(f"| {p} | {b['kind_pct']} | {b['tier_pct']} | {b['rotated_goal_pct']} | {b['scaled_goal_pct']} | "
                 f"{b['ship_types']} ({e.get('ship_type_tvd_vs_heldout', '-')}) |")
    L += ["", "## 6 Label noise and data-quality flags (% of windows)", ""]
    keys = ("seed_map_error", "history_teleport", "length_defaulted", "accel_spike", "zigzag", "slow_ship",
            "goal_in_buffer", "anchor_heading_bad", "start_jump", "traffic_collision")
    L += ["| pool | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
    for p, e in P.items():
        if "label_noise_pct" in e:
            L.append(f"| {p} | " + " | ".join(str(e["label_noise_pct"][k]) for k in keys) + " |")
    L += ["", f"Not computed: {rep['not_computed']}", ""]
    with open(path, "w") as fh:
        fh.write("\n".join(L))
    print("\n".join(L[:40]), flush=True)


def plot_dists(by, pools, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[data] plots skipped: {exc}", flush=True)
        return
    os.makedirs(out_dir, exist_ok=True)
    mats = {p: feat_matrix(by[p]) for p in pools + [REF_TR, REF_HO] if by.get(p)}
    for j, k in enumerate(NUM):
        allv = np.concatenate([m[:, j][np.isfinite(m[:, j])] for m in mats.values()])
        if not len(allv):
            continue
        lo, hi = np.percentile(allv, [0.5, 99.5])
        if hi <= lo:
            hi = lo + 1.0
        bins = np.linspace(lo, hi, 41)
        fig, ax = plt.subplots(figsize=(7, 4))
        for p, m in mats.items():
            v = np.clip(m[:, j][np.isfinite(m[:, j])], lo, hi)
            st = {"lw": 2.5, "color": "k"} if p == REF_HO else ({"lw": 1.5, "color": "0.5", "ls": "--"} if p == REF_TR
                                                                else {"lw": 1.0})
            ax.hist(v, bins, density=True, histtype="step", label=p, **st)
        ax.set_title(k + (" (log1p)" if k in LOGF else ""))
        ax.legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"dist_{k}.png"), dpi=90)
        plt.close(fig)
