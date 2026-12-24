"""Detour-usefulness audit of frozen training windows (2026-12-23).

Question: do the midv4 windows teach detours, and can the model see the land it has to go around?
Per window, from the stored model-input tensors only (nothing is rebuilt):

* goals: chord land (metres with clear_sdf < 0) on the straight line anchor -> syn goal (label endpoint) and
  anchor -> waypoint goal; goal bearing relative to the current heading (+x in the anchor frame).
* label: clearance margin to the rule (min raster distance along the label - (B + hull radius)); progress toward the
  waypoint goal; largest sideways deviation from the straight line to the goal; kinematics (speed, acceleration,
  heading rate, slip between course and heading; slip per moving step for slip-by-speed).
* other ships: number of agents, nearest ship at the anchor, closest approach of any agent's future to the label at
  the same step (agent masks are True = padded, as in modeling_dp_vla).  Agent futures are replayed AIS: they do not
  react to the rollout ship.
* visibility of the land in the two land inputs:
    - raster (`clear_sdf`, the midv4 land-map input): land on a blocked chord is in it by construction (the chord
      test reads the same raster);
    - polylines (`map_lines`, 20 pieces: the only land input of base / midv5c / midv7 / RL): distance from
      (a) the first land point on the blocked chord, (b) the coast cell nearest to the label, and (c) every coast
      cell within (B + hull radius + 300 m) of the label, to the nearest encoded polyline segment.  A coast cell
      counts as encoded when a segment passes within --vis-m (default 60 m: 25 m raster cells, the raster's ~20 m
      conservative offset, polyline resampling).

    python -m avoid_fixed.audit_detour_windows --records-dir DIR --plan plan.json --out audit.json [--render-dir R]
    python -m avoid_fixed.audit_detour_windows --frozen-dir A:B --per-stratum 300 --out audit.json   (cluster job)

plan.json (records mode): list of {stratum, shard, j, crc, meta}; the record bytes are DIR/<shard>_<j>.rec.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import zlib

import numpy as np

HALF_M, CELL_M = 3000.0, 25.0
FRINGE_M = 40.0          # a raster land cell this close to an encoded edge counts as covered
STRATA = ("L2_blocked", "L2_detour", "L1", "L0")


def wrap(a):
    return (np.asarray(a) + np.pi) % (2.0 * np.pi) - np.pi


def coast_cells(sdf, half_m=HALF_M, cell_m=CELL_M):
    """Centres (x, y) of land cells (sdf < 0) with at least one 4-neighbour in water.  Rows = y, cols = x."""
    land = np.asarray(sdf, np.float32) < 0.0
    water = ~land
    nb = np.zeros_like(land)
    nb[1:, :] |= water[:-1, :]
    nb[:-1, :] |= water[1:, :]
    nb[:, 1:] |= water[:, :-1]
    nb[:, :-1] |= water[:, 1:]
    r, c = np.nonzero(land & nb)
    return np.stack([-half_m + c * cell_m, -half_m + r * cell_m], 1).astype(np.float64)


def land_cells(sdf, half_m=HALF_M, cell_m=CELL_M):
    r, c = np.nonzero(np.asarray(sdf, np.float32) < 0.0)
    return np.stack([-half_m + c * cell_m, -half_m + r * cell_m], 1).astype(np.float64)


def encoded_polygons(map_lines, map_mask, map_point_mask):
    """matplotlib Paths of the encoded pieces (each valid polyline closed into a polygon, as perception_audit does)."""
    from matplotlib.path import Path
    ml = np.asarray(map_lines, np.float64)
    out = []
    for i in np.nonzero(~np.asarray(map_mask, bool))[0]:
        pts = ml[i][~np.asarray(map_point_mask, bool)[i]]
        if len(pts) >= 3:
            out.append(Path(np.vstack([pts, pts[:1]]), closed=True))
    return out


def polyline_segments(map_lines, map_mask, map_point_mask):
    """[S, 2, 2] segments between consecutive valid points of the valid polylines (anchor frame, metres)."""
    ml = np.asarray(map_lines, np.float64)
    ok_line = ~np.asarray(map_mask, bool)
    ok_pt = ~np.asarray(map_point_mask, bool)
    segs = []
    for i in np.nonzero(ok_line)[0]:
        pts = ml[i][ok_pt[i]]
        if len(pts) >= 2:
            segs.append(np.stack([pts[:-1], pts[1:]], 1))
        elif len(pts) == 1:
            segs.append(np.stack([pts, pts], 1))
    return np.concatenate(segs, 0) if segs else np.zeros((0, 2, 2))


def dist_to_segments(p, segs, chunk=4096):
    """Distance from each point p [N, 2] to the nearest segment; inf when there are none."""
    p = np.asarray(p, np.float64).reshape(-1, 2)
    if not len(segs) or not len(p):
        return np.full(len(p), np.inf)
    a, b = segs[:, 0], segs[:, 1]
    ab = b - a
    den = np.maximum((ab ** 2).sum(1), 1e-12)
    out = np.empty(len(p))
    for s in range(0, len(p), chunk):
        q = p[s:s + chunk, None, :]
        t = np.clip(((q - a[None]) * ab[None]).sum(2) / den[None], 0.0, 1.0)
        d = q - (a[None] + t[..., None] * ab[None])
        out[s:s + chunk] = np.sqrt((d ** 2).sum(2)).min(1)
    return out


def window_metrics(a, gw, meta, vis_m=60.0, rel_extra_m=300.0):
    from .buffer_rule import hull_radius
    from .freeze_windows import _dense, chord_land, raster_dist
    sdf = np.asarray(a["clear_sdf"], np.float32)
    et = np.asarray(a["ego_target"], np.float64)
    eh = np.asarray(a["ego_history"], np.float64)
    dt = float(a["dt"])
    anchor = np.zeros(2)
    off = float(meta["rule_B"]) + float(hull_radius(float(meta["L_eff"])))
    lab = np.vstack([anchor, et[:, :2]])
    lab_pts = _dense(lab)
    lab_d = raster_dist(sdf, lab_pts, HALF_M, CELL_M)
    gs = np.asarray(a["local_goal"], np.float64)
    m = {"level": meta.get("level"), "cat": meta.get("cat"), "kind": meta.get("kind"), "off": off,
         "blocked_by": meta.get("blocked_by"), "bow_clear": meta.get("bow_clear"), "turn": meta.get("turn"),
         "has_wp": gw is not None, "clear_margin": float(lab_d.min() - off)}
    # goals
    m["chord_syn_m"] = chord_land(sdf, anchor, gs, HALF_M, CELL_M)[1]
    m["goal_syn_dist"] = float(np.linalg.norm(gs))
    m["goal_syn_bearing"] = float(np.degrees(math.atan2(gs[1], gs[0])))
    blk_goal = gs if m["chord_syn_m"] >= 15.0 else None
    if gw is not None:
        gw = np.asarray(gw, np.float64)
        m["chord_wp_m"] = chord_land(sdf, anchor, gw, HALF_M, CELL_M)[1]
        m["goal_wp_dist"] = float(np.linalg.norm(gw))
        m["goal_wp_bearing"] = float(np.degrees(math.atan2(gw[1], gw[0])))
        m["wp_progress_m"] = float(np.linalg.norm(gw) - np.linalg.norm(gw - et[-1, :2]))
        m["wp_end_err_m"] = float(np.linalg.norm(gw - et[-1, :2]))
        u = gw / max(np.linalg.norm(gw), 1e-9)
        m["wp_lateral_max_m"] = float(np.abs(lab[:, 0] * u[1] - lab[:, 1] * u[0]).max())
        if blk_goal is None and m["chord_wp_m"] >= 15.0:
            blk_goal = gw
    # polylines vs coast
    segs = polyline_segments(a["map_lines"], a["map_mask"], a["map_point_mask"])
    m["n_polylines"] = int((~np.asarray(a["map_mask"], bool)).sum())
    cc = coast_cells(sdf)
    m["coast_cells"] = int(len(cc))
    if blk_goal is not None:
        n = max(2, int(math.ceil(np.linalg.norm(blk_goal) / 5.0)) + 1)
        line = np.linspace(0.0, 1.0, n)[:, None] * blk_goal[None]
        d = raster_dist(sdf, line, HALF_M, CELL_M)
        k = int(np.argmax(d < 0.0))
        entry = line[k]
        m["block_entry_dist_m"] = float(np.linalg.norm(entry))
        if len(cc):                              # the coast cell where the chord enters land
            entry = cc[int(np.argmin(((cc - entry) ** 2).sum(1)))]
        m["block_poly_dist_m"] = float(dist_to_segments(entry[None], segs)[0])
    # ship-centred: coastline (land/water edge) vs land area (incl. interior), as PERCEPTION_AUDIT P1 counts it
    land_xy = land_cells(sdf)
    polys = encoded_polygons(a["map_lines"], a["map_mask"], a["map_point_mask"])
    for R_ in (500.0, 1000.0):
        t = int(R_)
        if len(cc):
            sel = cc[np.hypot(cc[:, 0], cc[:, 1]) <= R_]
            if len(sel):
                m[f"coast{t}_encoded"] = float((dist_to_segments(sel, segs) <= vis_m).mean())
        lsel = land_xy[np.hypot(land_xy[:, 0], land_xy[:, 1]) <= R_]
        if len(lsel):
            inside = np.zeros(len(lsel), bool)
            for pth in polys:
                inside |= pth.contains_points(lsel, radius=1e-6)
            inside |= dist_to_segments(lsel, segs) <= FRINGE_M     # raster fringe: 25 m cells, ~20 m offset
            m[f"land{t}_covered"] = float(inside.mean())
            m[f"land{t}_any_missing"] = bool((~inside).sum() >= 2)          # >= 2 cells (1,250 m2) uncovered
            if len(cc) and (~inside).any():                                   # is the uncovered land coast or interior?
                miss = lsel[~inside]
                dcoast = np.sqrt(((miss[:, None, :] - cc[None, :, :]) ** 2).sum(2)).min(1) if len(miss) * len(cc) < 4e6 \
                    else dist_to_segments(miss, np.stack([cc, cc], 1))
                m[f"land{t}_missing_coastal_share"] = float((dcoast <= CELL_M * 1.01).mean())
    if len(cc):
        dl = dist_to_segments(cc, np.stack([lab_pts[:-1], lab_pts[1:]], 1))      # coast cell -> label path
        j = int(np.argmin(dl))
        m["near_coast_label_m"] = float(dl[j])
        m["near_coast_poly_dist_m"] = float(dist_to_segments(cc[j][None], segs)[0])
        rel = cc[dl <= off + rel_extra_m]
        m["rel_coast_cells"] = int(len(rel))
        if len(rel):
            dp = dist_to_segments(rel, segs)
            m["rel_coast_encoded"] = float((dp <= vis_m).mean())
    # kinematics (history + label, 10 s steps)
    path = np.vstack([eh[:, :2], et[:, :2]])
    hd = np.r_[eh[:, 4], et[:, 4]]
    stp = np.diff(path, axis=0)
    spd = np.linalg.norm(stp, axis=1) / dt
    lab_s = slice(eh.shape[0] - 1, None)                 # steps from the anchor on
    m["speed_mean"] = float(spd[lab_s].mean())
    m["accel_max"] = float(np.abs(np.diff(spd[eh.shape[0] - 2:])).max() / dt)
    m["hdg_rate_max_dps"] = float(np.degrees(np.abs(wrap(np.diff(hd[eh.shape[0] - 1:]))).max()) / dt)
    cog = np.arctan2(stp[:, 1], stp[:, 0])
    mv = spd >= 1.0
    slip = np.degrees(np.abs(wrap(cog - hd[:-1])))
    m["slip_max_deg"] = float((slip * mv)[lab_s].max())
    m["slip_steps"] = [[round(float(v), 2), round(float(sl), 2)] for v, sl in zip(spd[lab_s], slip[lab_s]) if v >= 1.0]
    # other ships (masks: True = padded)
    valid = ~np.asarray(a["agent_mask"], bool)
    ah, hpad = np.asarray(a["agents_history"], np.float64), np.asarray(a["agent_history_mask"], bool)
    af, fpad = np.asarray(a["agents_future"], np.float64), np.asarray(a["agent_future_mask"], bool)
    m["n_agents"] = int(valid.sum())
    d0 = [float(np.linalg.norm(ah[i, -1, :2])) for i in np.flatnonzero(valid) if not hpad[i, -1]]
    m["ship_anchor_min_m"] = min(d0) if d0 else None
    cpa = [float(np.linalg.norm(af[i, ~fpad[i], :2] - et[~fpad[i], :2], axis=1).min())
           for i in np.flatnonzero(valid) if (~fpad[i]).any()]
    m["ship_cpa_label_m"] = min(cpa) if cpa else None
    return m


def _q(a, ps=(10, 50, 90)):
    a = np.asarray([v for v in a if v is not None and np.isfinite(v)], float)
    return {f"p{p}": round(float(np.percentile(a, p)), 1) for p in ps} if len(a) else {}


def summarise(rows, vis_m):
    out = {}
    for s in STRATA:
        R = [r for r in rows if r["stratum"] == s]
        if not R:
            continue
        g = lambda k: [r.get(k) for r in R]
        blk = [r for r in R if r.get("block_poly_dist_m") is not None]
        out[s] = {
            "n": len(R),
            "goal_blocked_syn": round(float(np.mean([r["chord_syn_m"] >= 15.0 for r in R])), 3),
            "goal_blocked_wp": round(float(np.mean([r.get("chord_wp_m", 0.0) >= 15.0 for r in R if r["has_wp"]] or [0])), 3),
            "blocking_land_in_polylines": (round(float(np.mean([r["block_poly_dist_m"] <= vis_m for r in blk])), 3)
                                           if blk else None),
            "blocking_land_poly_dist_m": _q([r["block_poly_dist_m"] for r in blk]),
            "blocking_land_dist_from_ship_m": _q([r["block_entry_dist_m"] for r in blk]),
            "nearest_coast_in_polylines": round(float(np.mean([r.get("near_coast_poly_dist_m", np.inf) <= vis_m
                                                               for r in R if "near_coast_poly_dist_m" in r])), 3),
            "relevant_coast_encoded_share": _q(g("rel_coast_encoded"), (10, 25, 50, 75, 90)),
            "slots_full_20": round(float(np.mean([r["n_polylines"] >= 20 for r in R])), 3),
            **{f"{k}{t}": v for t in (500, 1000) for k, v in (
                ("ship_coast_encoded_", _q(g(f"coast{t}_encoded"), (10, 25, 50))),
                ("ship_coast_all_encoded_", round(float(np.mean([r[f"coast{t}_encoded"] >= 0.999 for r in R
                                                                if f"coast{t}_encoded" in r] or [np.nan])), 3)),
                ("ship_land_covered_", _q(g(f"land{t}_covered"), (10, 25, 50))),
                ("ship_land_any_missing_", round(float(np.mean([bool(r.get(f"land{t}_any_missing")) for r in R])), 3)),
                ("missing_land_coastal_share_", _q(g(f"land{t}_missing_coastal_share"), (10, 50, 90))))},
            "clear_margin_m": _q(g("clear_margin")),
            "wp_bearing_abs_deg": _q([abs(v) for v in g("goal_wp_bearing") if v is not None]),
            "wp_progress_m": _q(g("wp_progress_m")),
            "wp_end_err_m": _q(g("wp_end_err_m")),
            "wp_lateral_max_m": _q(g("wp_lateral_max_m")),
            "turn_deg": _q(g("turn")),
            "speed_mps": _q(g("speed_mean")),
            "accel_max_mps2": _q(g("accel_max"), (50, 90, 99)),
            "hdg_rate_max_dps": _q(g("hdg_rate_max_dps"), (50, 90, 99)),
            "slip_max_deg": _q(g("slip_max_deg"), (50, 90, 99)),
            **_slip_by_speed([st for r in R for st in r.get("slip_steps", [])]),
            "agents_p50": float(np.median(g("n_agents"))),
            "ship_within_1km_at_anchor": _share(R, "ship_anchor_min_m", 1000.0),
            "ship_cpa_lt_200m": _share(R, "ship_cpa_label_m", 200.0),
            "ship_cpa_lt_500m": _share(R, "ship_cpa_label_m", 500.0),
            "ship_cpa_m": _q(g("ship_cpa_label_m")),
        }
    return out


def _share(R, k, t):
    """Share of windows whose value k is below t (None = no ship = not below)."""
    return round(float(np.mean([r.get(k) is not None and r[k] < t for r in R])), 3)


def _slip_by_speed(steps, bins=((1, 2), (2, 3), (3, 5), (5, 99))):
    """Slip on moving label steps: share above 30 deg, and p90 per speed bin as [p90, n steps] (p90 only if n > 20)."""
    if not steps:
        return {}
    a = np.asarray(steps, float)
    sp, sl = a[:, 0], a[:, 1]
    out = {}
    for lo, hi in bins:
        k = (sp >= lo) & (sp < hi)
        out[f"{lo}-{hi}"] = [round(float(np.percentile(sl[k], 90)), 1) if k.sum() > 20 else None, int(k.sum())]
    return {"moving_label_steps": len(a), "slip_gt30_step_share": round(float((sl > 30).mean()), 4),
            "slip_p90_by_speed_mps": out}


def render(a, gw, meta, m, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sdf = np.asarray(a["clear_sdf"], np.float32)
    ext = (-HALF_M - CELL_M / 2, HALF_M + CELL_M / 2, -HALF_M - CELL_M / 2, HALF_M + CELL_M / 2)
    fig, ax = plt.subplots(figsize=(6.2, 6.2))
    ax.imshow(sdf < 0, origin="lower", extent=ext, cmap="Greys", vmin=0, vmax=1.6, alpha=0.8)
    ax.contour(np.linspace(-HALF_M, HALF_M, sdf.shape[1]), np.linspace(-HALF_M, HALF_M, sdf.shape[0]), sdf,
               levels=[m["off"]], colors=["orange"], linewidths=0.8, linestyles="--")
    segs = polyline_segments(a["map_lines"], a["map_mask"], a["map_point_mask"])
    for s in segs:
        ax.plot(s[:, 0], s[:, 1], color="tab:blue", lw=1.2)
    eh, et = np.asarray(a["ego_history"]), np.asarray(a["ego_target"])
    ax.plot(eh[:, 0], eh[:, 1], "k.-", ms=3, lw=1, label="history")
    ax.plot(np.r_[0, et[:, 0]], np.r_[0, et[:, 1]], "r.-", ms=3, lw=1.4, label="label")
    gs = np.asarray(a["local_goal"])
    ax.plot(*gs, "gx", ms=9, mew=2, label="syn goal (label end)")
    if gw is not None:
        ax.plot(*gw, "m*", ms=12, label="waypoint goal")
        ax.plot([0, gw[0]], [0, gw[1]], "m:", lw=1)
    r = max(600.0, 1.25 * max(np.abs(np.r_[et[:, :2].ravel(), gs, (gw if gw is not None else gs)]).max(), 1.0))
    ax.set_xlim(-r, r)
    ax.set_ylim(-r, r)
    ax.set_aspect("equal")
    vis = m.get("rel_coast_encoded")
    ax.set_title(f"{meta['id']}\n{m['cat']} L{m['level']} {meta.get('kind')}  turn {m['turn']:.0f}°  B+r {m['off']:.0f} m\n"
                 f"coast near label encoded in polylines: {('%.0f %%' % (100 * vis)) if vis is not None else 'n/a'}"
                 + (f";  blocking land -> polyline {m['block_poly_dist_m']:.0f} m" if "block_poly_dist_m" in m else ""),
                 fontsize=8)
    ax.legend(fontsize=7, loc="lower left")
    ax.set_xlabel("x along heading (m)")
    ax.set_ylabel("y (m, port +)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _records_mode(args):
    from .freeze_windows import decode_record
    plan = json.load(open(args.plan))
    for q in plan:
        b = open(os.path.join(args.records_dir, f"{q['shard']}_{q['j']}.rec"), "rb").read()
        if (zlib.crc32(b) & 0xFFFFFFFF) != (int(q["crc"]) & 0xFFFFFFFF):
            raise RuntimeError(f"{q['shard']}:{q['j']}: crc32 mismatch")
        arrs, gw, meta = decode_record(b)
        if meta["id"] != q["meta"]["id"]:
            raise RuntimeError(f"{q['shard']}:{q['j']}: id {meta['id']} != plan {q['meta']['id']}")
        yield q["stratum"], arrs, gw, dict(q["meta"])


def _frozen_mode(args):
    from .frozen_pool import FrozenWindowPool
    p = FrozenWindowPool(args.frozen_dir, levels="v3", l2_bow_clear_min=0.4, verify=not args.no_verify)
    strata = collections.defaultdict(list)
    for e in p.index_map:
        if e["wp"]:
            continue
        st = p.stores[e["st"]]
        mm = st.meta[e["rec"]]
        lv = int(st.v3[e["rec"]][0])
        s = {2: "L2_" + ("blocked" if mm.get("cat") == "blocked" else "detour"), 1: "L1", 0: "L0"}[lv]
        strata[s].append(e)
    rng = np.random.default_rng(args.seed)
    for s in STRATA:
        es = strata.get(s, [])
        for i in sorted(rng.choice(len(es), size=min(args.per_stratum, len(es)), replace=False)) if es else []:
            e = es[i]
            st = p.stores[e["st"]]
            arrs, gw, meta = st.record(e["rec"])
            meta.update({k: v for k, v in st.meta[e["rec"]].items() if k not in meta})
            yield s, arrs, gw, meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records-dir")
    ap.add_argument("--plan")
    ap.add_argument("--frozen-dir")
    ap.add_argument("--per-stratum", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--vis-m", type=float, default=60.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--render-dir")
    ap.add_argument("--render-per-stratum", type=int, default=4)
    args = ap.parse_args(argv)
    src = _records_mode(args) if args.records_dir else _frozen_mode(args)
    rows, n_render = [], collections.Counter()
    for s, arrs, gw, meta in src:
        m = window_metrics(arrs, gw, meta, vis_m=args.vis_m)
        m.update(stratum=s, id=meta["id"])
        rows.append(m)
        if args.render_dir and n_render[s] < args.render_per_stratum:
            os.makedirs(args.render_dir, exist_ok=True)
            render(arrs, gw, meta, m, os.path.join(args.render_dir, f"{s}_{n_render[s]:02d}_{meta['id']}.png"))
            n_render[s] += 1
    summ = summarise(rows, args.vis_m)
    json.dump({"summary": summ, "rows": rows, "vis_m": args.vis_m}, open(args.out, "w"), indent=1, default=float)
    print(json.dumps(summ, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
