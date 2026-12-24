import json, sys, glob, math, numpy as np, shapely
from shapely.geometry import LineString, Point, Polygon
from commonocean.common.file_reader import CommonOceanFileReader
from avoid_fixed.preparedataset import _obstacle_geometry, _ordered_states
from avoid_fixed.buffer_rule import hull_radius
src, files = sys.argv[1], sys.argv[2:]
R = [json.loads(l) for f in files for l in open(f)]
def wrap(a): return (a + math.pi) % (2 * math.pi) - math.pi
bad = []; agg = {"n": 0, "steps": 0, "rule_viol": 0, "no_land_on_line": 0, "speed_jump": 0, "ship_contact": 0, "far_from_goal": 0}
sp_all, turn_all, hd_all, dsp_all = [], [], [], []
for r in R:
    sc, _ = CommonOceanFileReader(src + "/" + r["src"]).open()
    geoms = [g for g in (_obstacle_geometry(o) for o in sc.static_obstacles) if g is not None]
    geoms += [shapely.Polygon(ring) for ring in r.get("inserted_land") or []]   # training-only island (2026-12-21)
    land = shapely.union_all(geoms)
    ego = sc.obstacle_by_id(r["ego"]); st = _ordered_states(ego)
    H = np.array([s.position[:2] for s in st[r["start"]:r["start"] + 15]])
    T = np.array([t[:2] for t in r["traj"]]); th = np.array([t[2] for t in r["traj"]])
    P = np.vstack([H[-1:], T]); dt = r["dt"]
    rh = hull_radius(r["L_eff"]); B = r["rule_B"]
    # dense check of every segment: 10 sub-points
    fr = np.linspace(0, 1, 11)
    sub = (P[:-1, None] + fr[None, :, None] * (P[1:] - P[:-1])[:, None]).reshape(-1, 2)
    d = shapely.distance(land, shapely.points(sub)) - rh
    marg = float(d.min() - B)
    lol = float(land.intersection(LineString([tuple(H[-1]), tuple(r["goal"])])).length)
    sp = np.linalg.norm(np.diff(P, axis=0), axis=1) / dt
    hsp = np.linalg.norm(np.diff(H, axis=0), axis=1) / dt
    cog = np.arctan2(*np.diff(P, axis=0).T[::-1])
    turn = np.abs([wrap(b - a) for a, b in zip(cog, cog[1:])]) / dt
    drift = np.abs([wrap(c - h) for c, h in zip(cog, th)])
    sp_all += list(sp); turn_all += list(np.degrees(turn)); hd_all += list(np.degrees(drift)); dsp_all += list(np.abs(np.diff(sp)))
    # ship contact (only while the other ship's track exists)
    contact = 0
    t0 = int(getattr(st[r["start"] + 14], "time_step", r["start"] + 14))
    others = [(o, {int(s.time_step): s for s in _ordered_states(o)}) for o in sc.dynamic_obstacles if o.obstacle_id != r["ego"]]
    for k, (p, h) in enumerate(zip(T, th)):
        c, s_ = math.cos(h), math.sin(h); L, W = r["L"] / 2, r["W"] / 2
        poly = Polygon([(p[0] + c * a - s_ * b, p[1] + s_ * a + c * b) for a, b in ((L, W), (L, -W), (-L, -W), (-L, W))])
        for o, mp in others:
            os_ = mp.get(t0 + 1 + k)
            if os_ is None: continue
            oc, osn = math.cos(os_.orientation), math.sin(os_.orientation); ol, ow = o.obstacle_shape.length / 2, o.obstacle_shape.width / 2
            op = Polygon([(os_.position[0] + oc * a - osn * b, os_.position[1] + osn * a + oc * b) for a, b in ((ol, ow), (ol, -ow), (-ol, -ow), (-ol, ow))])
            contact += int(poly.intersects(op))
    fg = float(np.linalg.norm(T[-1] - np.array(r["goal"])))
    agg["n"] += 1; agg["steps"] += len(T)
    flags = []
    if marg < -0.5: agg["rule_viol"] += 1; flags.append(f"rule {marg:.1f}")
    if lol < 1.0: agg["no_land_on_line"] += 1; flags.append("no land on line")
    if contact: agg["ship_contact"] += 1; flags.append(f"contact {contact}")
    if fg > 210: agg["far_from_goal"] += 1; flags.append(f"end {fg:.0f} m from goal")
    if np.abs(np.diff(sp)).max() > 2.0: agg["speed_jump"] += 1; flags.append(f"speed jump {np.abs(np.diff(sp)).max():.2f} m/s")
    r["_v"] = dict(margin=round(marg, 1), land_on_line=round(lol), first_step_dv=round(float(sp[0] - hsp[-1]), 2), hist_speed=round(float(hsp.mean()), 2),
                   roll_speed=round(float(sp.mean()), 2), path_ratio=r["path_ratio"], steps=len(T), flags=flags)
    if flags: bad.append((r.get("id"), flags))
q = lambda v: np.percentile(v, [50, 90, 99]).round(2).tolist()
print(json.dumps(agg))
print("rollout speed m/s p50/90/99", q(sp_all), "| |dspeed| per step", q(dsp_all))
print("course turn deg/s p50/90/99", q(turn_all), "| |course - heading| deg", q(hd_all))
print("first-step speed - history speed (m/s):", q(np.abs([r["_v"]["first_step_dv"] for r in R])))
print("min rule margin m p0/10/50:", np.percentile([r["_v"]["margin"] for r in R], [0, 10, 50]).round(1).tolist(),
      "| land on line m p10/50/90:", np.percentile([r["_v"]["land_on_line"] for r in R], [10, 50, 90]).round(0).tolist(),
      "| path ratio p50/90:", np.percentile([r["path_ratio"] for r in R], [50, 90]).round(2).tolist(),
      "| steps p50/90:", np.percentile([r["_v"]["steps"] for r in R], [50, 90]).round(0).tolist())
print("flagged:", bad)
