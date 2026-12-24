"""Where do the useful windows of a --hot scenario pool come from: the useful ("hot") ships the filter selected, or
their neighbours (every moving ship of a scenario becomes a training ego)?

For each screened window (eval_buffer --screen-out features, same dataset constructor -> same window ids):
  ego state at the anchor frame -> lat/lon via the scenario's aeqd projection centred on the manifest origin, time =
  manifest t_start + 10 s x frame -> nearest AIS report of that day (+-60 s, <= 300 m) -> MMSI.
The day's hot rows are recomputed with gen_day.hot_rows on the filtered AIS rows (<work>/<day>/<day>.hot.csv.zst);
an ego is a HOT ego if its vessel has a hot row within the window's span (anchor -140 s .. +150 s).

    python -m avoid_fixed.analyze_hot_egos --scenario-dir ~/scratch/coastal_hot_partial \
        --screens 'runs/data_audit/coastal_hotp_s*.npz' --work-dir ~/scratch/coastal_hot_work
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

from .compare_screens import load, window_masks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario-dir", required=True)
    ap.add_argument("--screens", required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--shp", default=os.path.join(os.environ.get("SCRATCH_ROOT", f"/scratch/{os.environ.get('USER', '')}"), "Local_Temp_Data/coastlines-split-4326/lines.shp"))
    ap.add_argument("--max-dist-m", type=float, default=300.0)
    args = ap.parse_args()

    import pandas as pd
    import shapely
    from pyproj import Transformer
    from commonocean.common.file_reader import CommonOceanFileReader

    from .gen_day import hot_rows, read_lines
    from .preparedataset import AISScenarioDataset, _ordered_states

    F = load(args.screens)
    masks = window_masks(F, "v5")
    ds = AISScenarioDataset(args.scenario_dir, obs_frames=15, pred_frames=15, max_agents=10, max_polylines=20,
                            map_mode="local_tiles", map_crop_radius_m=2000.0, map_tile_m=300.0,
                            clearance_raster={"cell_size_m": 25.0, "half_extent_m": 3000.0, "visible_radius_m": None})
    manifests = {}
    for d in sorted(glob.glob(os.path.join(args.work_dir, "*", "manifest.partial.jsonl"))):
        tag = os.path.basename(os.path.dirname(d))
        with open(d) as fh:
            for line in fh:
                e = json.loads(line)
                manifests[(tag, e["scenario_id"])] = e

    # 1) every window -> (day, lat, lon, t)
    win = defaultdict(list)                           # day -> [(row in F, lat, lon, t_epoch_s)]
    cache_file, scen = None, None
    n_nomanifest = 0
    for row, wid in enumerate(F["id"].astype(np.int64)):
        e = ds.index_map[int(wid)]
        base = os.path.basename(e["file_path"])[:-4]            # <day>_scenario_XXXX
        tag, sid = base.split("_scenario_")
        man = manifests.get((tag, "scenario_" + sid))
        if man is None:
            n_nomanifest += 1
            continue
        if e["file_path"] != cache_file:
            scen, _ = CommonOceanFileReader(e["file_path"]).open()
            cache_file = e["file_path"]
        st = _ordered_states(scen.obstacle_by_id(e["ego_id"]))[int(e["start_frame"]) + 14]
        tr = Transformer.from_crs("epsg:4326", f"+proj=aeqd +lat_0={man['origin_lat']} +lon_0={man['origin_lon']} "
                                  "+units=m", always_xy=True)
        lon, lat = tr.transform(float(st.position[0]), float(st.position[1]), direction="INVERSE")
        t = pd.Timestamp(man["t_start"]).timestamp() + 10.0 * int(st.time_step)
        win[tag].append((row, lat, lon, t))

    hot_ego = np.zeros(len(F["id"]), bool)
    matched = np.zeros(len(F["id"]), bool)
    to_merc = Transformer.from_crs(4326, 3857, always_xy=True)
    for tag, items in sorted(win.items()):
        df = pd.read_csv(os.path.join(args.work_dir, tag, f"{tag}.hot.csv.zst"), compression="zstd")
        lat_r, lon_r = df["latitude"].to_numpy(float), df["longitude"].to_numpy(float)
        x, y = to_merc.transform(lon_r, lat_r)
        coslat = np.cos(np.radians(lat_r))
        pad = 0.2
        lines = read_lines(args.shp, (lon_r.min() - pad, lat_r.min() - pad, lon_r.max() + pad, lat_r.max() + pad))
        tree = shapely.STRtree(lines.to_crs(3857).geometry.values)
        hidx, t_rows, _ = hot_rows(df, np.arange(len(df)), x, y, coslat, tree, 150.0, 20.0)
        mmsi = df["mmsi"].to_numpy()
        hot_times = defaultdict(list)
        for i in hidx:
            hot_times[mmsi[i]].append(t_rows[i])
        hot_times = {k: np.sort(np.asarray(v)) for k, v in hot_times.items()}
        order = np.argsort(t_rows)
        ts = t_rows[order]
        for row, lat, lon, t in items:
            lo, hi = np.searchsorted(ts, t - 60.0), np.searchsorted(ts, t + 60.0)
            if hi <= lo:
                continue
            cand = order[lo:hi]
            dy = (lat_r[cand] - lat) * 111320.0
            dx = (lon_r[cand] - lon) * 111320.0 * np.cos(np.radians(lat))
            k = int(np.argmin(np.hypot(dx, dy)))
            if np.hypot(dx[k], dy[k]) > args.max_dist_m:
                continue
            matched[row] = True
            ht = hot_times.get(mmsi[cand[k]])
            if ht is not None:
                j = np.searchsorted(ht, t - 140.0)
                hot_ego[row] = j < ht.size and ht[j] <= t + 150.0
        print(f"[{tag}] windows {len(items)} | hot rows {hidx.size} | matched {int(matched[[r for r, *_ in items]].sum())}",
              flush=True)

    n = len(F["id"])
    print(f"\n{n} screened windows, {n_nomanifest} without manifest entry, matched to an AIS vessel: "
          f"{int(matched.sum())} ({matched.mean():.1%})")
    groups = {"hot-ship egos": matched & hot_ego, "neighbour egos": matched & ~hot_ego}
    print(f"{'':36s}" + "".join(f"{g:>18s}" for g in groups))
    print(f"{'windows':36s}" + "".join(f"{int(m.sum()):18,d}" for m in groups.values()))
    print(f"{'share of matched windows':36s}" + "".join(f"{m.sum() / max(1, matched.sum()):17.1%} " for m in groups.values()))
    for k in ("useful", "winnable", "corridor", "near_open", "open", "tier0", "phantom"):
        print(f"{k + ' rate':36s}" + "".join(f"{(masks[k] & m).sum() / max(1, m.sum()):17.2%} " for m in groups.values()))
    u = masks["useful"] & matched
    print(f"\nuseful windows (moving detour, goal in water): {int(u.sum())}, from hot-ship egos "
          f"{(u & hot_ego).sum() / max(1, u.sum()):.1%}")


if __name__ == "__main__":
    main()
