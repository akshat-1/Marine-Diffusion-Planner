#!/usr/bin/env python3
"""Render a random sample of FROZEN windows (freeze_windows.py) for inspection: the right panel is drawn from the
exact bytes training reads (FrozenWindowPool), the left panel is world context from the window's XML.

Folders: easy (L0), medium (L1), hard (L2) -- real-rollout windows -- and island (inserted-island windows, any level).

    python -m avoid_fixed.render_frozen --frozen FROZEN --out OUT [--per 30] [--seed 20261221]
"""
from __future__ import annotations

import argparse
import html
import json
import os
import random
import re

import numpy as np


def _poly_xy(g):
    if g.geom_type == "Polygon":
        return [np.asarray(g.exterior.coords)]
    if hasattr(g, "geoms"):
        return [c for p in g.geoms for c in _poly_xy(p)]
    return []


def _line_xy(g):
    if g.is_empty:
        return []
    if g.geom_type in ("LineString", "LinearRing"):
        return [np.asarray(g.coords)]
    if hasattr(g, "geoms"):
        return [c for p in g.geoms for c in _line_xy(p)]
    return []


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frozen", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per", type=int, default=30, help="windows per folder")
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--seq", type=int, default=15,
                    help="v3: detour_sequence/ pages (one whole detour rollout each, all its kept windows in order)")
    ap.add_argument("--levels", default="v2", choices=["v2", "v3"],
                    help="v3: levels from FROZEN_v3.json; folders easy / medium / hard (real) / hard_bow_clear "
                         "(any level 2 whose bow does not point at land) / dot_island; dropped windows skipped")
    args = ap.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from shapely.geometry import Point, box
    from commonocean.common.file_reader import CommonOceanFileReader
    from .build_rollout_pool import META_RE, Land, OBS, PRED
    from .frozen_pool import FrozenWindowPool
    pool = FrozenWindowPool(args.frozen, levels=args.levels)   # sha256-verified (and FROZEN_v3.json for v3)
    st = pool.store
    rng = random.Random(args.seed)
    lv3 = st.v3 if args.levels == "v3" else None
    if lv3 is None:
        folders = {"easy": [], "medium": [], "hard": [], "island": []}
    else:
        folders = {"easy": [], "medium": [], "hard": [], "hard_bow_clear": [], "dot_island": []}
    for i, m in enumerate(st.meta):
        if lv3 is not None:
            if not lv3[i, 3]:
                continue
            L = int(lv3[i, 0])
            if m.get("kind") == "island_rollout":
                folders["dot_island"].append(i)
            else:
                folders[{0: "easy", 1: "medium", 2: "hard"}[L]].append(i)
            if L == 2 and lv3[i, 2]:
                folders["hard_bow_clear"].append(i)
        elif m.get("kind") == "island_rollout":
            folders["island"].append(i)
        else:
            folders[{0: "easy", 1: "medium", 2: "hard"}[int(m["level"])]].append(i)
    wp_row = {e["rec"]: j for j, e in enumerate(pool.index_map) if e["wp"]}
    syn_row = {e["rec"]: j for j, e in enumerate(pool.index_map) if not e["wp"]}
    cards = []
    os.makedirs(args.out, exist_ok=True)
    for folder, ids in folders.items():
        pick = rng.sample(ids, min(args.per, len(ids)))
        os.makedirs(os.path.join(args.out, folder), exist_ok=True)
        for n, i in enumerate(pick):
            m = dict(st.meta[i])
            if lv3 is not None:
                m["level"] = int(lv3[i, 0])
                m["cat"] = "blocked" if lv3[i, 1] else ("obstruct" if m["level"] == 1 else m["cat"])
            s = pool[syn_row[i]]                                # exactly what training reads (syn row)
            g_wp = pool[wp_row[i]]["local_goal"].numpy() if i in wp_row else None
            off = float(m["off"])
            # ---- world context (XML)
            txt = open(m["src"], encoding="utf-8").read()
            meta = json.loads(META_RE.search(txt).group(1))
            sc, _ = CommonOceanFileReader(m["src"]).open()
            from .preparedataset import _ordered_states
            stt = _ordered_states(sc.obstacle_by_id(int(m["ego"])))
            P = np.array([x.position[:2] for x in stt], float)
            s0 = int(m["start_frame"])
            a = s0 + OBS - 1
            hist, lab = P[s0:a + 1], P[a + 1:a + 1 + PRED]
            fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 6.6))
            pts = np.vstack([hist, lab])
            c = (pts.min(0) + pts.max(0)) / 2
            half = max(900.0, 0.7 * float(np.max(pts.max(0) - pts.min(0))), 1.5 * off)
            land = Land(sc.static_obstacles, c, half * 1.5 + off)
            view = box(c[0] - half, c[1] - half, c[0] + half, c[1] + half)
            isl = [np.asarray(r_, float) for r_ in (meta.get("inserted_land") or [])]
            if land.geom is not None:
                lg = land.geom.intersection(view.buffer(off + 50))
                for xy in _poly_xy(lg):
                    ax.fill(xy[:, 0], xy[:, 1], color="#c9b28a", lw=0, zorder=1)
                for xy in _line_xy(lg.buffer(off, 16).boundary.intersection(view)):
                    ax.plot(xy[:, 0], xy[:, 1], color="#b5651d", lw=1, ls="--", zorder=2)
            for r_ in isl:
                ax.fill(r_[:, 0], r_[:, 1], facecolor="#e8a33d", edgecolor="#8a4b00", lw=1.2, zorder=2,
                        label="inserted island (training only)")
            ax.plot(P[:, 0], P[:, 1], color="#999999", lw=1, zorder=3, label="full rollout")
            rt = np.asarray(meta.get("route") or [[np.nan, np.nan]], float)
            ax.plot(rt[:, 0], rt[:, 1], color="#2e8b57", lw=1, alpha=0.7, zorder=3, label="A* route")
            ax.plot(hist[:, 0], hist[:, 1], "-o", color="#1f5fbf", ms=3, lw=2, zorder=5, label="history (15)")
            ax.plot(np.r_[P[a, 0], lab[:, 0]], np.r_[P[a, 1], lab[:, 1]], "-o", color="#d62728", ms=3, lw=2,
                    zorder=6, label="label (15)")
            ax.set_xlim(c[0] - half, c[0] + half)
            ax.set_ylim(c[1] - half, c[1] + half)
            ax.set_aspect("equal")
            ax.legend(fontsize=7, loc="lower left", framealpha=0.85)
            ax.set_title("world context from the XML (dashed = buffer B + hull radius)", fontsize=9)
            # ---- model input = the frozen bytes
            mp, pad_pt, pad_ln = s["map_lines"].numpy(), s["map_point_mask"].numpy(), s["map_mask"].numpy()
            for k in range(mp.shape[0]):
                if not pad_ln[k]:
                    q = mp[k][~pad_pt[k]]
                    if len(q) > 1:
                        bx.plot(q[:, 0], q[:, 1], color="#8c6d3f", lw=1.2)
            sdf = s["clear_sdf"].numpy().astype(np.float32)
            g = (np.arange(sdf.shape[0]) * 25.0) - 3000.0
            bx.contourf(g, g, sdf, levels=[-1e4, 0.0], colors=["#e5d3b3"], alpha=0.7)
            bx.contour(g, g, sdf, levels=[off], colors=["#b5651d"], linewidths=1, linestyles="--")
            eh, et = s["ego_history"].numpy(), s["ego_target"].numpy()
            v = eh[-1, :2] - eh[-2, :2]
            kk = np.arange(1, 21)[:, None] * v[None]
            kk = kk[np.linalg.norm(kk, axis=1) <= 1500.0]
            if len(kk):
                bx.plot(np.r_[0, kk[:, 0]], np.r_[0, kk[:, 1]], ":", color="#555555", lw=1.3,
                        label="straight ahead (20 steps)")
            ah, am = s["agents_history"].numpy(), s["agent_mask"].numpy()
            for k in np.flatnonzero(~am.astype(bool)):
                bx.plot(ah[k, :, 0], ah[k, :, 1], color="#2ca02c", lw=1, alpha=0.6)
            bx.plot(eh[:, 0], eh[:, 1], "-o", color="#1f5fbf", ms=3, lw=2, label="ego_history")
            bx.plot(np.r_[0, et[:, 0]], np.r_[0, et[:, 1]], "-o", color="#d62728", ms=3, lw=2, label="ego_target")
            g1 = s["local_goal"].numpy()
            bx.plot([0, et[-1, 0]], [0, et[-1, 1]], "--", color="black", lw=1.2, label="straight line start -> goal")
            bx.plot(*g1, marker="o", mfc="none", mec="#d62728", ms=13, mew=2, ls="none", label="goal: syn row")
            if g_wp is not None:
                bx.plot([0, g_wp[0]], [0, g_wp[1]], "--", color="#7b2cbf", lw=1.0, label="straight line start -> waypoint goal")
                bx.plot(*g_wp, marker="*", color="#7b2cbf", ms=15, ls="none", label="goal: waypoint row")
            pts2 = np.vstack([eh[:, :2], et[:, :2], g1[None]] + ([g_wp[None]] if g_wp is not None else []))
            c2 = (pts2.min(0) + pts2.max(0)) / 2
            h2 = max(700.0, 0.7 * float(np.max(pts2.max(0) - pts2.min(0))), 1.4 * off)
            bx.set_xlim(c2[0] - h2, c2[0] + h2)
            bx.set_ylim(c2[1] - h2, c2[1] + h2)
            bx.set_aspect("equal")
            bx.legend(fontsize=7, loc="lower left", framealpha=0.85)
            bx.set_title("model input = frozen training bytes (ego frame, +x = heading; tan = land on the raster)",
                         fontsize=9)
            head = (f"{m['cat'].upper()} L{m['level']}{' ONSET' if m.get('onset') else ''} | turn {m['turn']:.0f} deg"
                    f"  label-land {m['land_m']:.0f} m  straight-ahead clearance {m['obstruct_m']:+.0f} m vs buffer"
                    f" | B {m['rule_B']:.0f} m  off {off:.0f} m  tier {m.get('tier')}  v {m.get('speed_mean')} m/s")
            fig.suptitle(f"{head}\n{m['kind']}  {m['id']}", fontsize=10)
            fig.tight_layout()
            name = f"{folder}/{folder}_{n:03d}_{m['cat']}.png"
            fig.savefig(os.path.join(args.out, name), dpi=72)
            plt.close(fig)
            cards.append((folder, name, m))
            with open(os.path.join(args.out, folder, "windows.jsonl"), "a") as wf:
                wf.write(json.dumps(dict(m, image=os.path.basename(name))) + "\n")
    if lv3 is not None and args.seq > 0:
        cards += render_sequences(st, lv3, args, rng, plt, CommonOceanFileReader, Land, OBS, PRED)
        folders["detour_sequence"] = []
    with open(os.path.join(args.out, "index.html"), "w") as fh:
        fh.write("<!DOCTYPE html><html><head><meta charset='utf-8'><title>Frozen windows</title><style>"
                 "body{font-family:system-ui,sans-serif;margin:16px;background:#fafafa;color:#222}"
                 "img{max-width:100%;border:1px solid #ccc;background:#fff}.card{margin:0 0 22px}"
                 "button{margin:2px 4px;padding:4px 10px}.meta{font-size:13px;color:#444}</style></head><body>")
        fh.write(f"<h2>Frozen training windows: random sample ({html.escape(os.path.abspath(args.frozen))})</h2>")
        fh.write("<p>Right panel = the exact saved tensors training reads. Counts: "
                 f"{html.escape(json.dumps(st.manifest.get('counts', {})))}</p>")
        fh.write("<div>" + "".join(f"<button onclick=\"f('{k}')\">{k}</button>" for k in folders)
                 + "<button onclick=\"f('')\">all</button></div><hr>")
        for folder, name, m in cards:
            fh.write(f"<div class='card' data-t='{folder}'><div class='meta'>{folder} | {html.escape(m['cat'])} "
                     f"L{m['level']} | {html.escape(m['id'])}</div><img src='{name}' loading='lazy'></div>")
        fh.write("<script>function f(t){document.querySelectorAll('.card').forEach(c=>{c.style.display="
                 "(!t||c.dataset.t===t)?'':'none'})}</script></body></html>")
    print("rendered", len(cards), "->", os.path.join(args.out, "index.html"))


def render_sequences(st, lv3, args, rng, plt, CommonOceanFileReader, Land, OBS, PRED):
    """v3.1 detour_sequence/: one page per detour rollout (a rollout with kept 'detour' windows): the whole path,
    its turning steps, and the label of every kept window of that rollout in start order, with the share of
    turning steps the labels cover."""
    from collections import defaultdict
    from .build_rollout_pool import META_RE, turning_steps, wrap
    from .preparedataset import _ordered_states
    groups = defaultdict(list)
    for i, m in enumerate(st.meta):
        if lv3[i, 3]:
            groups[(m["src"], int(m["ego"]))].append(i)
    det = [k for k, ids in groups.items() if any(st.meta[i].get("detour") for i in ids)]
    pick = rng.sample(det, min(args.seq, len(det)))
    os.makedirs(os.path.join(args.out, "detour_sequence"), exist_ok=True)
    cards, cmap = [], plt.get_cmap("tab10")
    for n, key in enumerate(pick):
        ids = sorted(groups[key], key=lambda i: int(st.meta[i]["start_frame"]))
        src, ego = key
        txt = open(src, encoding="utf-8").read()
        meta = json.loads(META_RE.search(txt).group(1))
        sc, _ = CommonOceanFileReader(src).open()
        P = np.array([x.position[:2] for x in _ordered_states(sc.obstacle_by_id(ego))], float)
        stp = np.diff(P, axis=0)
        moving = np.linalg.norm(stp, axis=1) / float(sc.dt) >= 1.0
        cog = np.arctan2(stp[:, 1], stp[:, 0])
        n_roll = len(P) - OBS
        turn = set(int(t) for t in turning_steps(cog, moving) if OBS <= t < len(P))
        cov = set()
        for i in ids:
            s0 = int(st.meta[i]["start_frame"])
            cov.update(range(s0 + OBS, s0 + OBS + PRED))
        frac = 1.0 if not turn else len(turn & cov) / len(turn)
        c = (P.min(0) + P.max(0)) / 2
        half = max(700.0, 0.6 * float(np.max(P.max(0) - P.min(0))))
        fig, ax = plt.subplots(figsize=(11, 10))
        off = float(st.meta[ids[0]]["off"])
        land = Land(sc.static_obstacles, c, half * 1.5 + off)
        from shapely.geometry import box
        view = box(c[0] - half, c[1] - half, c[0] + half, c[1] + half)
        if land.geom is not None:
            lg = land.geom.intersection(view.buffer(off + 50))
            for xy in _poly_xy(lg):
                ax.fill(xy[:, 0], xy[:, 1], color="#c9b28a", lw=0, zorder=1)
            for xy in _line_xy(lg.buffer(off, 16).boundary.intersection(view)):
                ax.plot(xy[:, 0], xy[:, 1], color="#b5651d", lw=1, ls="--", zorder=2)
        for r_ in (meta.get("inserted_land") or []):
            r_ = np.asarray(r_, float)
            ax.fill(r_[:, 0], r_[:, 1], facecolor="#e8a33d", edgecolor="#8a4b00", lw=1.2, zorder=2)
        ax.plot(P[:OBS, 0], P[:OBS, 1], "-", color="#1f5fbf", lw=2, zorder=3, label="history before the rollout")
        ax.plot(P[OBS - 1:, 0], P[OBS - 1:, 1], "-", color="#888888", lw=1.2, zorder=3, label="rollout path")
        tt = np.array(sorted(turn), int)
        if len(tt):
            unc = np.array([t for t in tt if t not in cov], int)
            ax.plot(P[tt, 0], P[tt, 1], "o", ms=7, mfc="none", mec="#ff7f0e", mew=1.5, zorder=4,
                    label="turning steps")
            if len(unc):
                ax.plot(P[unc, 0], P[unc, 1], "x", ms=8, color="black", zorder=7, label="turning, no kept window (no land within the 2 km map, or kinematic slip)")
        for k, i in enumerate(ids):
            m = st.meta[i]
            s0 = int(m["start_frame"])
            lab = P[s0 + OBS - 1:s0 + OBS + PRED]
            blk = bool(lv3[i, 1])
            ax.plot(lab[:, 0], lab[:, 1], "-", color=cmap(k % 10), lw=3.2 if blk else 1.8, alpha=0.8, zorder=5)
            ax.annotate(str(s0), lab[0], fontsize=7, color=cmap(k % 10), zorder=6)
        ax.set_xlim(c[0] - half, c[0] + half)
        ax.set_ylim(c[1] - half, c[1] + half)
        ax.set_aspect("equal")
        ax.legend(fontsize=8, loc="lower left", framealpha=0.85)
        nb = int(sum(lv3[i, 1] for i in ids))
        ax.set_title(f"{os.path.basename(src)} ego {ego}: {len(ids)} kept windows ({nb} goal-blocked = thick, "
                     f"{len(ids) - nb} detour)\nlabels cover {100 * frac:.0f}% of {len(turn)} turning steps "
                     f"(numbers = window start step; colours cycle in start order)", fontsize=10)
        fig.tight_layout()
        name = f"detour_sequence/seq_{n:03d}.png"
        fig.savefig(os.path.join(args.out, name), dpi=72)
        plt.close(fig)
        cards.append(("detour_sequence", name, {"cat": "sequence", "level": 2,
                                                 "id": f"{os.path.basename(src)} ego {ego} cover {frac:.2f}"}))
    return cards


if __name__ == "__main__":
    main()
