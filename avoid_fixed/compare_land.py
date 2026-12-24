#!/usr/bin/env python3
"""Compare land-avoidance across run_inference_batch result dirs (same scenes, same goals).

    python -m avoid_fixed.compare_land base=runs/base_tiles/inference_ep100_auto mid8=runs/midtrain_syn/inference_ep8_auto

"blocked" = the straight line from the anchor to the goal crosses land, so a detour is required.
detour_ok = blocked AND reached AND zero land-contact steps.
"""
import json
import os
import sys

import numpy as np

SCEN_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                        "downloaded_scenarios")
_LAND = {}


def land_of(scenario):
    if scenario not in _LAND:
        from commonocean.common.file_reader import CommonOceanFileReader
        from shapely.ops import unary_union
        sc, _ = CommonOceanFileReader(os.path.join(SCEN_DIR, scenario + ".xml")).open()
        geoms = [getattr(o.obstacle_shape, "shapely_object", None) for o in sc.static_obstacles]
        geoms = [g for g in geoms if g is not None]
        _LAND[scenario] = unary_union(geoms) if geoms else None
    return _LAND[scenario]


def anchor_of(xml_pred, ego_id):
    from commonocean.common.file_reader import CommonOceanFileReader
    sc, _ = CommonOceanFileReader(xml_pred).open()
    ego = next(o for o in sc.dynamic_obstacles if o.obstacle_id == ego_id)
    states = [ego.initial_state] + list(ego.prediction.trajectory.state_list)
    xy = np.array([s.position for s in states], dtype=float)
    return xy


def summarize(label, d):
    from shapely.geometry import LineString
    rows = [r for r in json.load(open(os.path.join(d, "results.json"))) if "plot" in r]
    out = []
    for r in rows:
        xy = anchor_of(r["output"], r["ego_id"])
        land = land_of(r["scenario"])
        blocked = bool(land is not None and LineString([xy[14], r["goal"]]).intersects(land))
        path_len = float(np.linalg.norm(np.diff(xy[14:], axis=0), axis=1).sum())
        straight = float(np.linalg.norm(np.asarray(r["goal"]) - xy[14]))
        out.append(dict(cat=r["category"], scen=r["scenario"], blocked=blocked, sc=r["static_collisions"],
                        dc=r["dynamic_collisions"], reached=r["reached_goal"], ratio=path_len / max(straight, 1.0)))
    return out


def main(argv):
    runs = [a.split("=", 1) for a in argv]
    data = {lab: summarize(lab, d) for lab, d in runs}
    print("| run | cat | n | land-contact runs | blocked n | blocked: contact runs | blocked: detour_ok "
          "| blocked: mean contact steps | blocked: median path/straight |")
    print("|---|---|---|---|---|---|---|---|---|")
    for lab, rows in data.items():
        for cat in ["medium", "complex", "all"]:
            rs = [x for x in rows if cat == "all" or x["cat"] == cat]
            b = [x for x in rs if x["blocked"]]
            ok = sum(x["reached"] and x["sc"] == 0 for x in b)
            print(f"| {lab} | {cat} | {len(rs)} | {sum(x['sc'] > 0 for x in rs)} | {len(b)} | "
                  f"{sum(x['sc'] > 0 for x in b)} | {ok}/{len(b)} | "
                  f"{np.mean([x['sc'] for x in b]) if b else 0:.1f} | "
                  f"{np.median([x['ratio'] for x in b]) if b else 0:.3f} |")
    # per-scene diff for blocked scenes vs the first run
    first = runs[0][0]
    base = {x["scen"]: x for x in data[first] if x["blocked"]}
    if len(runs) > 1 and base:
        print(f"\nPer blocked scene: land-contact steps ({' / '.join(l for l, _ in runs)})")
        for s in sorted(base):
            vals = []
            for lab, _ in runs:
                m = next((x for x in data[lab] if x["scen"] == s), None)
                vals.append("-" if m is None else f"{m['sc']}{'' if m['reached'] else '(nr)'}")
            print(f"  {s} [{base[s]['cat'][:3]}]: " + " / ".join(vals))


if __name__ == "__main__":
    main(sys.argv[1:])
