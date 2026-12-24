"""One raw AIS day -> real scenario XMLs for ONE time-of-day segment (input to synth_apf_astar.py).

Uses the unmodified Marine_Diffusion_Planner pipeline functions (format_noaa_dataset,
generate_dataset_from_ais); run it with that repo's python env:

    ~/miniforge3/envs/venv/bin/python avoid_fixed/gen_day.py --raw ~/scratch/raw_ais_data/ais-2021-01-02.csv.zst \
        --work ~/scratch/synthetic_work/ais-2021-01-02 --hours 6

Why a segment: a full day takes >6 h single-core to generate (~8 scenarios/min), while the synthetic
step only needs a few thousand scenarios per day.  The segment start is a deterministic hash of the
day name, so across days every time of day is covered (no night-only / day-only bias).
"""
import argparse
import hashlib
import json
import logging
import os
import sys
import time

GEN_DIR = os.environ.get("GEN_DIR", os.path.expanduser("~/Marine_Diffusion_Planner"))
sys.path.insert(0, GEN_DIR)


def incremental_manifest(path):
    """on_scenario_created callback: append the scenario's manifest entry (origin lat/lon - the XMLs store none) as soon
    as its XML is written.  The generator keeps its manifest in memory until the whole day finishes, so a job killed
    at walltime used to lose every origin.  The entry is read from the generator's frame (its local variables are the
    same ones it puts in its own manifest), so the generator stays unchanged."""
    import pandas as pd

    def cb(output_file):
        f = sys._getframe(1).f_locals
        e = dict(scenario_id=os.path.splitext(os.path.basename(output_file))[0],
                 t_start=str(pd.to_datetime(f["scene_t_sec"][0], unit="s")),
                 t_end=str(pd.to_datetime(f["scene_t_sec"][-1], unit="s")),
                 origin_lat=float(f["origin_lat"]), origin_lon=float(f["origin_lon"]),
                 mmsis=sorted(int(m) for m in f["current_fleet"]), n_vessels=int(f["n_obstacles_added"]))
        with open(path, "a") as fh:
            fh.write(json.dumps(e) + "\n")
    return cb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--shp", default=os.path.join(os.environ.get("SCRATCH_ROOT", f"/scratch/{os.environ.get('USER', '')}"), "Local_Temp_Data/coastlines-split-4326/lines.shp"))
    ap.add_argument("--hours", type=float, default=6.0, help="segment length; <=0 or >=24 -> whole day")
    ap.add_argument("--coast-km", type=float, default=0.0,
                    help=">0: keep only AIS rows within this distance (km) of the coastline before generation, so "
                         "the generator's density-first anchors land in coastal traffic (data-centric: open-water "
                         "windows are already ~80%% of the pool).  The generator itself is unchanged.")
    ap.add_argument("--hot", type=int, default=0,
                    help="1 (needs --coast-km): keep only the traffic around USEFUL rows - moving ships (2-40 kn) near "
                         "the coast whose straight 150 s track passes within the 4L buffer of land, or that turn by "
                         ">= --hot-turn-deg within 150 s - plus every vessel in the same +-1 cell / +-1 time bucket "
                         "(neighbours, whole 20-min generator windows).  Calibration 2026-12-14: the plain coastal "
                         "filter only raised the useful-window share 4.3%% -> 6.6%%.")
    ap.add_argument("--hot-horizon-s", type=float, default=150.0)
    ap.add_argument("--hot-turn-deg", type=float, default=20.0)
    ap.add_argument("--hot-cell-deg", type=float, default=0.02)
    ap.add_argument("--hot-bucket-s", type=float, default=600.0)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s][%(levelname)s] %(message)s", datefmt="%H:%M:%S",
                        stream=sys.stdout)
    import pandas as pd
    from PreprocessAISdata.convertformatmain import format_noaa_dataset
    from SceneriosGenerator import aisdatageneratoroffline as _gen
    from SceneriosGenerator.aisdatageneratoroffline import generate_dataset_from_ais
    glog = getattr(_gen, "log", None)
    if isinstance(glog, logging.Logger) and glog.handlers:
        glog.propagate = False                      # the generator has its own handler: stop every line printing twice

    tag = os.path.basename(args.raw).split(".")[0]
    scen = os.path.join(args.work, "scen")
    os.makedirs(scen, exist_ok=True)
    t0 = time.time()
    fmt = format_noaa_dataset(args.raw, os.path.join(args.work, f"{tag}.formatted.csv.zst"))
    if not fmt or not os.path.exists(fmt):
        print("FORMAT_FAILED"); return 2
    t1 = time.time()
    src, seg_info = fmt, {"hours": 24.0, "offset_h": 0.0}
    if 0 < args.hours < 24:
        df = pd.read_csv(fmt, compression="zstd")
        ts = pd.to_datetime(df["base_date_time"], errors="coerce", format="mixed")
        day0 = ts.min().floor("D")
        n_off = int(24 - args.hours) + 1
        off = int(hashlib.md5(tag.encode()).hexdigest(), 16) % n_off          # whole-hour offset
        lo, hi = day0 + pd.Timedelta(hours=off), day0 + pd.Timedelta(hours=off + args.hours)
        keep = (ts >= lo) & (ts < hi)
        src = os.path.join(args.work, f"{tag}.seg.csv.zst")
        df[keep.values].to_csv(src, index=False, compression="zstd")
        seg_info = {"hours": args.hours, "offset_h": off, "rows": int(keep.sum()), "rows_day": int(len(df))}
        del df, ts
        os.remove(fmt)
    print("SEGMENT", json.dumps(seg_info), flush=True)
    if args.coast_km > 0:
        src, cinfo = coastal_filter(src, args.raw, args.shp, args.coast_km * 1000.0, args.work, tag,
                                    hot=args if args.hot else None)
        seg_info["coastal"] = cinfo
        print("COASTAL", json.dumps(cinfo), flush=True)
        if cinfo["rows_kept"] == 0:
            print("NO_COASTAL_ROWS"); return 3
    stats = generate_dataset_from_ais(zst_filepath=src, shp_filepath=args.shp, output_dir=scen,
                                      sampling_strategy="density_first",
                                      manifest_path=os.path.join(args.work, "manifest.jsonl"),
                                      on_scenario_created=incremental_manifest(
                                          os.path.join(args.work, "manifest.partial.jsonl")))
    n = sum(f.endswith(".xml") for f in os.listdir(scen))
    out = {"day": tag, "segment": seg_info, "format_s": round(t1 - t0), "gen_s": round(time.time() - t1),
           "scenarios": n}
    if isinstance(stats, dict):
        out["stats"] = {k: int(v) for k, v in stats.items() if isinstance(v, (int, float))}
    print("GEN_DONE", json.dumps(out), flush=True)
    os.remove(src) if src != args.raw and os.path.exists(src) else None
    return 0 if n > 0 else 3


def read_lines(shp, bbox=None):
    """gpd.read_file with a pyogrio fallback (geopandas 0.14 + fiona 1.10 breaks on fiona.path in the cluster env)."""
    import geopandas as gpd
    try:
        return gpd.read_file(shp, bbox=bbox)
    except AttributeError:
        return gpd.read_file(shp, bbox=bbox, engine="pyogrio")


def hot_rows(df, near_idx, x, y, coslat, tree, horizon_s, turn_deg):
    """Indices (into df) of useful rows among near_idx: moving 2-40 kn and either the straight horizon_s track comes
    within max(4L, 100 m) + L/2 of the coastline, or the course turns >= turn_deg within horizon_s."""
    import numpy as np
    import pandas as pd
    import shapely
    sog = pd.to_numeric(df["sog"], errors="coerce").to_numpy(float)[near_idx]
    cog = pd.to_numeric(df["cog"], errors="coerce").to_numpy(float)[near_idx]
    L = pd.to_numeric(df["length"], errors="coerce").to_numpy(float)[near_idx]
    L = np.where(np.isfinite(L) & (L >= 5) & (L <= 500), L, 50.0)
    mov = np.isfinite(sog) & (sog >= 2.0) & (sog <= 40.0) & np.isfinite(cog) & (cog >= 0) & (cog < 360)
    # (a) straight track over the horizon passes within the 4L buffer (+ hull half-length) of land
    thr = np.maximum(4 * L, 100.0) + L / 2
    d_m = sog * 0.514444 * horizon_s / coslat                 # mercator units
    a = np.radians(cog)
    m = np.flatnonzero(mov)
    segs = shapely.linestrings(np.stack([np.stack([x[m], y[m]], -1),
                                         np.stack([x[m] + d_m[m] * np.sin(a[m]), y[m] + d_m[m] * np.cos(a[m])], -1)], 1))
    max_d = float(np.max(thr[m] / coslat[m])) if m.size else 0.0
    (qi, _), dist = tree.query_nearest(segs, max_distance=max_d, return_distance=True) if m.size else ((np.zeros(0, int),) * 2, np.zeros(0))
    close = np.zeros(len(near_idx), bool)
    close[m[qi[dist * coslat[m][qi] <= thr[m][qi]]]] = True
    # (b) course change within the horizon (same vessel, next report at >= t + horizon within 2 x horizon)
    ts = pd.to_datetime(df["base_date_time"].iloc[near_idx], errors="coerce", format="mixed").to_numpy("datetime64[ns]")
    t = np.where(np.isnat(ts), np.nan, ts.astype(np.int64) / 1e9)      # seconds, whatever unit pandas parsed to
    mov = mov & np.isfinite(t)
    code = pd.factorize(df["mmsi"].iloc[near_idx])[0].astype(np.int64)
    order = np.lexsort((t, code))
    key = code[order] * 1e7 + (t[order] - np.nanmin(t))
    j = np.searchsorted(key, key + horizon_s)
    jv = np.minimum(j, len(key) - 1)
    ok = (j < len(key)) & (code[order][jv] == code[order]) & (key[jv] - key <= 2 * horizon_s) & mov[order] & mov[order][jv]
    dc = np.abs((cog[order][jv] - cog[order] + 180.0) % 360.0 - 180.0)
    turn = np.zeros(len(near_idx), bool)
    turn[order[ok & (dc >= turn_deg)]] = True
    hot = mov & (close | turn)
    return near_idx[hot], t, {"moving_near": int(mov.sum()), "hot_close": int((mov & close).sum()),
                              "hot_turn": int((mov & turn).sum()), "hot": int(hot.sum())}


def coastal_filter(src, raw, shp, dist_m, work, tag, hot=None):
    """Keep AIS rows within dist_m of the (shapefile) coastline.  Distances: web-mercator distance x cos(lat)
    (exact enough at these ranges); STRtree nearest query bounded by max_distance, so far rows cost nothing.
    hot (gen_day args): keep instead only the near-coast traffic around useful rows (hot_rows), see --hot."""
    import geopandas as gpd
    import numpy as np
    import pandas as pd
    import shapely
    from pyproj import Transformer
    t0 = time.time()
    df = pd.read_csv(src, compression="zstd")
    lat, lon = df["latitude"].to_numpy(float), df["longitude"].to_numpy(float)
    ok = np.isfinite(lat) & np.isfinite(lon)
    pad = 0.2
    lines = read_lines(shp, (np.nanmin(lon[ok]) - pad, np.nanmin(lat[ok]) - pad,
                             np.nanmax(lon[ok]) + pad, np.nanmax(lat[ok]) + pad))
    keep = np.zeros(len(df), bool)
    if len(lines):
        geoms = lines.to_crs(3857).geometry.values
        tree = shapely.STRtree(geoms)
        x, y = Transformer.from_crs(4326, 3857, always_xy=True).transform(lon[ok], lat[ok])
        coslat = np.cos(np.radians(lat[ok]))
        max_d = dist_m / max(float(coslat.min()), 0.17)
        (qi, _), dist = tree.query_nearest(shapely.points(x, y), max_distance=max_d, return_distance=True)
        near = np.zeros(int(ok.sum()), bool)
        near[qi[dist * coslat[qi] <= dist_m]] = True
        keep[np.flatnonzero(ok)] = near
    hinfo = {}
    if hot is not None and keep.any():
        near_idx = np.flatnonzero(keep)
        sel = np.flatnonzero(ok)[near]
        assert np.array_equal(sel, near_idx)
        xs, ys, cl = x[near], y[near], coslat[near]
        hot_idx, t_near, hinfo = hot_rows(df, near_idx, xs, ys, cl, tree, hot.hot_horizon_s, hot.hot_turn_deg)
        # spatio-temporal neighbourhood of the useful rows: (time bucket, lat cell, lon cell), +-1 each
        cd, bs = hot.hot_cell_deg, hot.hot_bucket_s
        tb = np.where(np.isfinite(t_near), np.floor((t_near - np.nanmin(t_near)) / bs), -10 ** 6).astype(np.int64)
        ci = np.floor(lat[near_idx] / cd).astype(np.int64)
        cj = np.floor(lon[near_idx] / cd).astype(np.int64)
        enc = lambda b, i, j_: (b * 100003 + (i + 50000)) * 100003 + (j_ + 50000)
        pos = np.searchsorted(near_idx, hot_idx)
        hk = [enc(tb[pos] + db, ci[pos] + di, cj[pos] + dj) for db in (-1, 0, 1) for di in (-1, 0, 1) for dj in (-1, 0, 1)]
        keep_near = np.isin(enc(tb, ci, cj), np.unique(np.concatenate(hk)))
        # the useful ships themselves: whole track in their +-1 time buckets (a 20 kn ship leaves a 3-cell box
        # within the generator's 10-min minimum track length)
        vc = pd.factorize(df["mmsi"].iloc[near_idx])[0].astype(np.int64)
        vk = [(vc[pos] * 1_000_003 + tb[pos] + db) for db in (-1, 0, 1)]
        keep_near |= np.isin(vc * 1_000_003 + tb, np.unique(np.concatenate(vk)))
        keep[:] = False
        keep[near_idx[keep_near]] = True
        hinfo["rows_near"] = int(len(near_idx))
    out = os.path.join(work, f"{tag}.{'hot' if hot is not None else 'coast'}.csv.zst")
    df[keep].to_csv(out, index=False, compression="zstd")
    info = {"rows_in": int(len(df)), "rows_kept": int(keep.sum()), "vessels_in": int(df["mmsi"].nunique()),
            "vessels_kept": int(df.loc[keep, "mmsi"].nunique()), "dist_m": dist_m, "s": round(time.time() - t0),
            **hinfo}
    if src != raw and os.path.exists(src):
        os.remove(src)
    return out, info


if __name__ == "__main__":
    sys.exit(main())
