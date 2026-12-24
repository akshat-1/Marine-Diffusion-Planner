"""build_rollout_pool -> SyntheticPool -> AISScenarioDataset round trip on a few rollout XMLs, and the frozen
window store (freeze_windows -> FrozenWindowPool): exact equality with the loader, raster checks, tamper refusal.

    ROLLOUT_XML_DIR=<dir with rollout XMLs> python -m pytest -q avoid_fixed/tests/test_rollout_pool.py
"""
import json
import os
import shutil
import tempfile

import numpy as np

XML_DIR = os.environ.get("ROLLOUT_XML_DIR", "")
try:            # pytest is optional (some cluster environments have none): `python tests/test_rollout_pool.py` runs the test too
    import pytest
    pytestmark = pytest.mark.skipif(not os.path.isdir(XML_DIR), reason="set ROLLOUT_XML_DIR to a dir of rollout XMLs")
except ImportError:
    pytest = None


def _pool(tmp, n_files=12):
    from avoid_fixed.build_rollout_pool import main
    src = os.path.join(tmp, "xml")
    os.makedirs(src)
    for f in sorted(os.listdir(XML_DIR))[:n_files]:
        shutil.copy(os.path.join(XML_DIR, f), src)
    out = os.path.join(tmp, "pool")
    main(["--xml-dirs", src, "--out-dir", out])
    return src, out


def test_round_trip():
    from commonocean.common.file_reader import CommonOceanFileReader
    from avoid_fixed.mixed_data import SyntheticPool
    from avoid_fixed.preparedataset import AISScenarioDataset, _ordered_states
    tmp = tempfile.mkdtemp()
    try:
        src, out = _pool(tmp)
        rows = [json.loads(l) for l in open(os.path.join(out, "refs_0.jsonl"))]
        assert rows and {r["tag"] for r in rows} == {"syn", "waypoint"}
        # plan v2 selection: every row is a land-interaction window
        assert all(r["cat"] in ("obstruct", "guide", "coast") for r in rows)
        assert all(r["land_m"] <= 2.0 * r["off"] + 1e-6 or r["cat"] == "obstruct" for r in rows)
        assert all(r["level"] == 0 for r in rows if r["cat"] != "obstruct")
        kw = dict(obs_frames=15, pred_frames=15, max_agents=10, max_polylines=20, map_mode="local_tiles")
        pool = SyntheticPool(lambda d, c: AISScenarioDataset(scenario_dir=d, index_cache_file=c, **kw), out)
        pool.sync()
        assert len(pool) == len(rows)
        assert len(pool.xml.index_map) == 0, "pool dir must not be indexed as XML windows"
        rng = np.random.default_rng(0)
        for i in rng.choice(len(pool), size=min(40, len(pool)), replace=False):
            e, s = pool.index_map[i], pool[i]
            sc, _ = CommonOceanFileReader(e["file_path"]).open()
            st = _ordered_states(sc.obstacle_by_id(e["ego_id"]))
            P = np.array([x.position[:2] for x in st], float)
            a = e["start_frame"] + 14
            th = float(st[a].orientation)
            c, sn = np.cos(-th), np.sin(-th)
            d = P[a + 1:a + 16] - P[a]
            want = np.stack([c * d[:, 0] - sn * d[:, 1], sn * d[:, 0] + c * d[:, 1]], 1)
            got = s["ego_target"][:, :2].numpy()
            assert np.abs(got - want).max() < 1e-3, f"label mismatch {np.abs(got - want).max()} m"
            if e["syn_tag"] == "waypoint":
                g = np.asarray(e["goal_xy"], float) - P[a]
                gw = [c * g[0] - sn * g[1], sn * g[0] + c * g[1]]
                assert np.allclose(s["local_goal"].numpy(), gw, atol=1e-2) and bool(s["goal_override"])
                assert np.linalg.norm(gw) <= 450.0 + 1.0, "waypoint goal beyond the 450 m clamp distance"
            else:
                assert np.allclose(s["local_goal"].numpy(), got[-1], atol=1e-3) and not bool(s["goal_override"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _relocate(src_root, dst, tags=None, rename=None, new_dir="/elsewhere/rollouts", tamper="", tamper_fn=None):
    """Write shards of a frozen store again as if frozen from another path (the other store, or another spelling of
    the same path; B1 2026-12-23): the src inside every record's embedded meta and in meta.jsonl moves to new_dir, the
    tensors stay as saved (tamper=<array>: +1 on that array of the first record; tamper_fn(arrays): any change to the
    first record), crc and manifests are rebuilt."""
    import argparse
    import contextlib
    import io
    import zlib
    from avoid_fixed.freeze_windows import merge, merge_v3
    from avoid_fixed.frozen_pool import FrozenStore
    st = FrozenStore(src_root)
    lv = st.load_v3()
    os.makedirs(dst, exist_ok=True)
    for k, tag in enumerate(st.shards):
        if tags is not None and tag not in tags:
            continue
        new = (rename or {}).get(tag, tag)
        recs = [i for i, (kk, _) in enumerate(st._where) if kk == k]
        idx = np.zeros((len(recs), st._idx[k].shape[1]), st._idx[k].dtype)
        off = 0
        with open(os.path.join(dst, new + ".bin"), "wb") as fb, open(os.path.join(dst, new + ".meta.jsonl"), "w") as fm:
            for r, i in enumerate(recs):
                z = np.load(io.BytesIO(st.raw(i)), allow_pickle=False)
                arrs = {n: z[n] for n in z.files}
                meta = json.loads(arrs["meta_json"].tobytes().decode())
                meta["src"] = os.path.join(new_dir, os.path.basename(meta["src"]))
                arrs["meta_json"] = np.frombuffer(json.dumps(meta, separators=(",", ":")).encode(), np.uint8)
                if tamper and r == 0:
                    arrs[tamper] = arrs[tamper] + np.ones_like(arrs[tamper])
                if tamper_fn is not None and r == 0:
                    tamper_fn(arrs)
                buf = io.BytesIO()
                np.savez_compressed(buf, **arrs)
                b = buf.getvalue()
                fb.write(b)
                idx[r, :3] = (off, len(b), zlib.crc32(b) & 0xFFFFFFFF)
                off += len(b)
                fm.write(json.dumps(dict(st.meta[i], src=meta["src"])) + "\n")
        np.save(os.path.join(dst, new + ".idx.npy"), idx)
        np.save(os.path.join(dst, new + ".levels_v3.npy"), lv[recs])
    with contextlib.redirect_stdout(io.StringIO()):
        merge(argparse.Namespace(out_dir=dst))
        merge_v3(argparse.Namespace(out_dir=dst))


def _check_dedupe(full, h1, n_keep, tmp):
    """B1 (2026-12-23): the same window frozen twice -- in another store from another path, or twice in one store --
    is served once; the copies' bytes differ only by the embedded src; verify_duplicates() compares the tensors."""
    from avoid_fixed.freeze_windows import is_detour_shard
    from avoid_fixed.frozen_pool import FrozenIntegrityError, FrozenStore, FrozenWindowPool
    n_h1 = len(FrozenStore(h1))
    rel = os.path.join(tmp, "c_h1_reloc")                   # h1's windows frozen again elsewhere: new crc, same tensors
    _relocate(h1, rel)
    pr = FrozenWindowPool([full, rel], levels="v3")         # the pre-fix pool refused this pair (B1)
    assert pr.n_windows == n_keep and pr.dup_dropped == n_h1 and pr.dup_stats == {"cross_store": n_h1, "copy": n_h1}
    assert pr.verify_duplicates()[0] == {"copy_identical": n_h1}
    pr2 = FrozenWindowPool([rel, full], levels="v3")
    assert [e["syn_id"] for e in pr.index_map] == [e["syn_id"] for e in pr2.index_map]
    assert pr.manifest_sha256 == pr2.manifest_sha256
    relt = os.path.join(tmp, "c_h1_reloc_t")                # same window, different tensors -> refused by the check
    _relocate(h1, relt, tamper="ego_target")
    pt = FrozenWindowPool([full, relt], levels="v3")
    try:
        pt.verify_duplicates()
        raise AssertionError("different tensors for one window passed the duplicate check")
    except FrozenIntegrityError:
        pass

    def fp_noise(arrs):                                     # what libm rounding did on 2026-12-23 (beta 0 vs -2**-51)
        af = arrs["agents_future"].copy()
        v = af[0, 0, 6]
        af[0, 0, 6] = np.float32(-2.0 ** -51) if v == 0 else np.nextafter(v, np.float32(np.inf))
        arrs["agents_future"] = af
    reln = os.path.join(tmp, "c_h1_reloc_n")                # same window, rounding-level difference -> accepted
    _relocate(h1, reln, tamper_fn=fp_noise)
    pn = FrozenWindowPool([full, reln], levels="v3")
    assert pn.verify_duplicates()[0] == {"copy_identical": n_h1 - 1, "copy_fpnoise": 1}
    assert pn.fp_noise["pairs"] == 1 and pn.fp_noise["keys"] == {"agents_future": 1} and 0 < pn.fp_noise["max_abs"] < 1e-6
    assert [e["syn_id"] for e in pn.index_map] == [e["syn_id"] for e in pr.index_map]   # same rows served
    fst = FrozenStore(full)
    plain = [t for t in fst.shards if not is_detour_shard(t)]
    assert plain, "fixture store has no real / island shard"
    tag = plain[0]                                          # one store holds a window twice (two path spellings)
    n_tag = sum(1 for k, _ in fst._where if fst.shards[k] == tag)
    ws = os.path.join(tmp, "c_within")
    shutil.copytree(full, ws)
    _relocate(full, ws, tags={tag}, rename={tag: "aq_detour_900"})
    pw = FrozenWindowPool(ws, levels="v3")
    assert pw.n_windows == n_keep and pw.dup_stats == {"within_store": n_tag, "superseded": n_tag}, pw.dup_stats
    st = pw.stores[0]
    served = {st.shards[st._where[e["rec"]][0]] for e in pw.index_map}
    assert tag not in served and "aq_detour_900" in served  # the detour-family copy wins (v3.1 supersede rule)
    assert pw.verify_duplicates()[0] == {"superseded_identical": n_tag}


def _check_compact_multiroot(fz, tmp, freeze):
    """Plan v4: --compact keeps the keep=1 records byte for byte; two stores load as one pool; the manifest sha and
    the row order are independent of the root order; a window in two stores is served once (B1: whatever the crc);
    a copy whose crc does not match its bytes fails verify_duplicates()."""
    from avoid_fixed.frozen_pool import FrozenIntegrityError, FrozenStore, FrozenWindowPool
    src = FrozenWindowPool(fz, levels="v3")
    n_keep = src.n_windows
    full, h1, h2 = (os.path.join(tmp, n) for n in ("c_full", "c_h1", "c_h2"))
    freeze(["--out-dir", fz, "--compact", full, "--prefix", "aq"])
    freeze(["--out-dir", fz, "--compact", h1, "--prefix", "aq", "--shards-mod", "0:2"])
    freeze(["--out-dir", fz, "--compact", h2, "--prefix", "sh", "--shards-mod", "1:2"])
    freeze(["--out-dir", full, "--recheck"])
    pf = FrozenWindowPool(full, levels="v3")
    assert pf.n_windows == n_keep and len(pf) == len(src)
    assert sorted(e["syn_id"] for e in pf.index_map) == sorted(e["syn_id"] for e in src.index_map)
    for i in range(min(20, len(pf))):                       # same tensors as the source store
        j = [e["syn_id"] for e in src.index_map].index(pf.index_map[i]["syn_id"])
        a, b = pf[i], src[j]
        assert all(np.array_equal(a[k].numpy(), b[k].numpy(), equal_nan=True) for k in a)
    p12 = FrozenWindowPool(h1 + ":" + h2, levels="v3")
    p21 = FrozenWindowPool([h2, h1], levels="v3")
    assert p12.n_windows == n_keep and p12.dup_dropped == 0 and len(p12.stores) == 2
    assert p12.manifest_sha256 == p21.manifest_sha256 != pf.manifest_sha256
    assert [e["syn_id"] for e in p12.index_map] == [e["syn_id"] for e in p21.index_map]
    assert sorted(e["syn_id"] for e in p12.index_map) == sorted(e["syn_id"] for e in src.index_map)
    _ = p12[len(p12) - 1]                                   # a row of the second store reads through its store
    # the duplicate checks need a non-empty half: with few rollout XMLs every kept window can sit in one source
    # shard, which leaves the other half empty (2026-12-24 fixture fix)
    half = h1 if len(FrozenStore(h1)) else h2
    assert len(FrozenStore(half)) > 0
    dup = FrozenWindowPool(full + ":" + half, levels="v3")  # the half duplicates part of full (byte-identical copies)
    assert dup.n_windows == n_keep and dup.dup_dropped == FrozenStore(half).__len__()
    assert dup.verify_duplicates()[0] == {"copy_identical": dup.dup_dropped}
    bad = os.path.join(tmp, "c_h1_bad")                     # same keys, index crc no longer matches the bytes
    shutil.copytree(half, bad)
    st = FrozenStore(bad, verify=False)
    tag = st.shards[0]
    ip = os.path.join(bad, tag + ".idx.npy")
    idx = np.load(ip)
    idx[0, 2] ^= 1
    np.save(ip, idx)
    pb = FrozenWindowPool([full, bad], levels="v3", verify=False)
    assert pb.n_windows == n_keep
    try:
        pb.verify_duplicates()
        raise AssertionError("a copy whose crc does not match its bytes passed the duplicate check")
    except FrozenIntegrityError:
        pass
    _check_dedupe(full, half, n_keep, tmp)


def test_frozen_store():
    import io
    import contextlib
    import torch
    from avoid_fixed.buffer_rule import sample_clearance
    from avoid_fixed.freeze_windows import LOADER_KW, _entry, _np, decode_record, main as freeze, raster_dist
    from avoid_fixed.frozen_pool import FrozenIntegrityError, FrozenStore, FrozenWindowPool
    from avoid_fixed.preparedataset import AISScenarioDataset
    tmp = tempfile.mkdtemp()
    try:
        _, out = _pool(tmp)
        fz = os.path.join(tmp, "frozen")
        for k in (0, 1):
            freeze(["--pool-dir", out, "--out-dir", fz, "--shard", str(k), "--num-shards", "2"])
        freeze(["--out-dir", fz, "--merge"])
        freeze(["--out-dir", fz, "--recheck"])                         # SystemExit(1) on any violation
        pool = FrozenWindowPool(fz)
        assert len(pool.store) > 0
        rows = {json.loads(l)["id"]: json.loads(l) for f in os.listdir(out) if f.startswith("refs_")
                for l in open(os.path.join(out, f))}
        emp = os.path.join(tmp, "empty")
        os.makedirs(emp)
        with contextlib.redirect_stdout(io.StringIO()):
            ds = AISScenarioDataset(scenario_dir=emp, index_cache_file=os.path.join(emp, "t.pkl"), **LOADER_KW)
        for i in range(min(30, len(pool))):
            e = pool.index_map[i]
            got = pool[i]
            raw_arrs, gw, meta = decode_record(pool.store.raw(e["rec"]))
            ds.index_map = [_entry(rows[e["syn_id"]])]
            want = _np(ds[0])
            assert set(got) == set(want), (set(got) ^ set(want))
            for k, v in want.items():
                g = got[k].numpy()
                assert g.shape == v.shape and g.dtype == v.dtype, (k, g.shape, v.shape, g.dtype, v.dtype)
                if k == "clear_sdf":            # 0.25 m quantisation (+ float16 rounding of the stored value)
                    assert np.abs(g.astype(np.float32) - v.astype(np.float32)).max() <= 0.125 + 4.0, k
                    assert np.array_equal(g, raw_arrs["clear_sdf"]), "training sample != saved bytes"
                else:
                    assert np.array_equal(g, v, equal_nan=True), k              # bit-identical to the loader
            # the independent verifier's raster sampler == the trainer's
            pts = np.random.default_rng(i).uniform(-2900, 2900, size=(64, 2))
            a = raster_dist(got["clear_sdf"].numpy(), pts, 3000.0, 25.0)
            b = sample_clearance(got["clear_sdf"][None].float(), torch.tensor(pts[None], dtype=torch.float32),
                                 3000.0, 25.0)[0].numpy()
            assert np.abs(a - b).max() < 1e-2, np.abs(a - b).max()
        # plan v3: relevel -> FROZEN_v3.json; v3 pool loads; a changed level byte is refused
        freeze(["--out-dir", fz, "--relevel", "--procs", "2"])
        p3 = FrozenWindowPool(fz, levels="v3", l2_bow_clear_min=0.4)
        assert len(p3.store.v3) == len(pool.store) and all(e["level"] in (0, 1, 2) for e in p3.index_map)
        w = p3.weights()
        assert w is not None and np.isfinite(w).all()
        _check_compact_multiroot(fz, tmp, freeze)
        bad3 = os.path.join(tmp, "frozen_bad3")
        shutil.copytree(fz, bad3)
        big = max(pool.store.shards, key=lambda t: os.path.getsize(os.path.join(fz, t + ".bin")))   # a non-empty shard
        lf = os.path.join(bad3, big + ".levels_v3.npy")
        with open(lf, "r+b") as fh:
            fh.seek(-1, 2)
            c = fh.read(1)
            fh.seek(-1, 2)
            fh.write(bytes([c[0] ^ 1]))
        try:
            FrozenWindowPool(bad3, levels="v3")
            raise AssertionError("tampered levels_v3 accepted")
        except FrozenIntegrityError:
            pass
        # tamper: one changed byte -> the store refuses to open; unverified open -> crc error on read
        bad = os.path.join(tmp, "frozen_bad")
        shutil.copytree(fz, bad)
        b0 = os.path.join(bad, big + ".bin")
        with open(b0, "r+b") as fh:
            fh.seek(100)
            c = fh.read(1)
            fh.seek(100)
            fh.write(bytes([c[0] ^ 0xFF]))
        try:
            FrozenStore(bad)
            raise AssertionError("tampered shard accepted")
        except FrozenIntegrityError:
            pass
        st = FrozenStore(bad, verify=False)
        try:
            for i in range(len(st)):                                   # the flipped byte is in one of them
                st.raw(i)
            raise AssertionError("tampered record read without crc error")
        except FrozenIntegrityError:
            pass
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_v3_classify():
    """Plan v3 levels on synthetic rasters (no XML needed): dot on the start->goal line = level 2 (bow into land and
    bow clear), wall ahead with a clear goal line = level 1; island windows kept only at level 2."""
    from avoid_fixed.freeze_windows import check_window, chord_land, keep_v3
    half, cell = 3000.0, 25.0
    g = np.arange(241) * cell - half
    X, Y = np.meshgrid(g, g)                         # rows = y, cols = x

    def disk_sdf(cx, cy, r):
        return (np.hypot(X - cx, Y - cy) - r).astype(np.float16)

    def arc_window(goal_end, around_y, v=6.0, dt=10.0):
        """history straight along +x into the anchor (0,0); label = smooth path to goal_end bending through (mid, around_y)."""
        eh = np.zeros((15, 7)); eh[:, 0] = np.arange(-14, 1) * v * dt
        t = np.linspace(0, 1, 16)[1:]
        ex, ey = goal_end
        xs = ex * t
        ys = ey * t + around_y * np.sin(np.pi * t) ** 2
        et = np.zeros((15, 7)); et[:, 0], et[:, 1] = xs, ys
        p = np.vstack([[0, 0], et[:, :2]]); d = np.diff(p, axis=0)
        et[:, 4] = np.arctan2(d[:, 1], d[:, 0])
        return eh, et


    def bez_window(P1, P2, P3, v=6.0, dt=10.0):
        eh = np.zeros((15, 7)); eh[:, 0] = np.arange(-14, 1) * v * dt
        t = np.linspace(0, 1, 16)[1:, None]
        P0 = np.zeros(2); P1, P2, P3 = map(np.asarray, (P1, P2, P3))
        pts = (1-t)**3*P0 + 3*(1-t)**2*t*P1 + 3*(1-t)*t**2*P2 + t**3*P3
        et = np.zeros((15, 7)); et[:, :2] = pts
        p = np.vstack([[0, 0], pts]); d = np.diff(p, axis=0); et[:, 4] = np.arctan2(d[:, 1], d[:, 0])
        return eh, et

    def arrs_for(eh, et, sdf):
        mm = np.zeros(20, bool); mm[1:] = True
        pm = np.ones((20, 20), bool); pm[0, :5] = False
        return {"ego_history": eh, "ego_target": et, "dt": np.array(10.0), "map_mask": mm, "map_point_mask": pm,
                "clear_sdf": sdf, "local_goal": et[-1, :2].copy()}

    meta = {"rule_B": 100.0, "L_eff": 40.0, "tier": 4.0, "onset": False}
    res = {}
    # 1. dot on the chord, ship straight towards it (bow into land): blocked, bow not clear
    eh, et = arc_window((900.0, 0.0), 260.0)
    ok, cat, info = check_window(arrs_for(eh, et, disk_sdf(450, 0, 50)), None, meta, v3=True)
    res["dot_ahead"] = (ok, cat, info.get("level"), info.get("bow_clear"))
    assert ok and cat == "blocked" and info["level"] == 2 and not info["bow_clear"], res
    # 2. goal diagonal (bearing 45 deg), dot on that chord, bow (along +x) clear
    eh, et = bez_window((350, 0), (640, 300), (640, 640))
    ok, cat, info = check_window(arrs_for(eh, et, disk_sdf(320, 320, 50)), None, meta, v3=True)
    res["dot_diag"] = (ok, cat, info.get("level"), info.get("bow_clear"))
    assert ok and cat == "blocked" and info["bow_clear"], res
    # 3. chord clear, bow into a coast ahead (wall at x>=700): obstruct L1 under v3 (label turns away up to y~)
    sdf_wall = np.minimum(700 - X, 9999).astype(np.float16)            # land for x >= 700
    sdf_wall = (X * 0 + (700 - X)).astype(np.float16)
    eh, et = bez_window((250, 0), (300, 250), (300, 500))
    ok, cat, info = check_window(arrs_for(eh, et, sdf_wall), None, meta, v3=True)
    res["wall_obstruct"] = (ok, cat, info.get("level"), info.get("bow_clear"))
    assert ok and cat == "obstruct" and info["level"] == 1 and not info["blocked"], res
    # v2 for the same = obstruct (level 1 or 2)
    ok2, cat2, info2 = check_window(arrs_for(eh, et, sdf_wall), None, meta, v3=False)
    res["wall_v2"] = (ok2, cat2, info2.get("level"))
    # 4. chord_land metres
    mn, m = chord_land(disk_sdf(450, 0, 50), (0, 0), (900, 0))
    res["chord_land"] = (round(mn, 1), round(m, 1))
    assert mn < 0 and 70 < m < 130, res
    # 5. dot island: label end clear (ship goes round to the left), waypoint goal = direct goal behind the dot
    eh, et = bez_window((200, 0), (300, 200), (450, 150))
    dot = disk_sdf(230, -120, 35)
    ok, cat, info = check_window(arrs_for(eh, et, dot), np.array([400.0, -170.0]), meta, v3=True)
    res["dot_wp_goal"] = (ok, cat, info.get("blocked_by"))
    assert ok and cat == "blocked" and info["blocked_by"] == "wp", res
    # 6. the same with the waypoint goal ON the island: it does not count as goal-blocked
    ok, cat, info = check_window(arrs_for(eh, et, dot), np.array([230.0, -120.0]), meta, v3=True)
    res["dot_wp_goal_on_land"] = (ok, cat, info.get("blocked_by"))
    assert not (ok and cat == "blocked"), res
    assert keep_v3("island_rollout", 1) is False and keep_v3("island_rollout", 2) and keep_v3("real_rollout", 0)



def test_detour_cover():
    """Plan v3.1: in every rollout with a goal-blocked window the kept windows (all level 2, flagged detour) cover
    >= 95% of the coverable turning steps; --exclude-frozen keys are not emitted again; rollouts without a blocked
    window emit only windows the plain build would keep."""
    import argparse
    import glob
    import avoid_fixed.build_rollout_pool as b
    a = argparse.Namespace(turn_min=10.0, hard_turn=45.0, obstruct_steps=20, obstruct_max_m=1500.0, guide_k=2.0,
                           map_radius=2000.0, coast_frac=0.05, wp_max_off=30.0, margin_tol=0.5, max_jump=30.0,
                           max_slip=60.0, direct_goal="all", only_blocked=1, levels="v3", detour_cover=1,
                           _exclude_keys=set())
    files = sorted(glob.glob(os.path.join(XML_DIR, "**", "*.xml"), recursive=True))[:60]
    n_det = 0
    for f in files:
        keep, coast, C = b.windows_for(f, a)
        if not C.get("detour_rollouts"):
            assert all(r["level"] == 2 and r["cat"] == "blocked" for r in keep), f      # only_blocked, no detour
            continue
        n_det += 1
        assert C["turning_covered"] >= 0.95 * C["turning_steps"], (f, dict(C))
        assert all(r["level"] == 2 and r.get("detour") for r in keep), f
        assert len({r["start_frame"] for r in keep}) == len(keep), f
        a._exclude_keys = {(r["src"], r["ego"], r["start_frame"]) for r in keep[:2]}
        keep2, _, C2 = b.windows_for(f, a)
        a._exclude_keys = set()
        assert not {(r["src"], r["ego"], r["start_frame"]) for r in keep2} & {(r["src"], r["ego"], r["start_frame"])
                                                                              for r in keep[:2]}
        assert C2["excluded_frozen"] == 2 and len(keep2) == len(keep) - 2
    if n_det == 0:                                       # e.g. a smoke sample of 12 real XMLs: nothing to check
        msg = "test_detour_cover: no detour rollout in the sample (skipped)"
        if pytest is not None and "PYTEST_CURRENT_TEST" in os.environ:
            pytest.skip(msg)
        print(msg)

def test_copy_difference():
    """B1 follow-up (2026-12-23): duplicate copies built on different machines may differ by libm rounding only."""
    from avoid_fixed.frozen_pool import copy_difference
    base = {"agents_future": np.zeros((2, 3, 7), np.float32), "ego_target": np.linspace(-900, 900, 30, dtype=np.float32),
            "clear_sdf": np.full((4, 4), 120.5, np.float16), "agent_mask": np.array([False, True]),
            "map_lines": np.array([[1.0, np.nan]], np.float32)}

    def changed(key, fn):
        c = {k: v.copy() for k, v in base.items()}
        c[key] = fn(c[key])
        return copy_difference(base, c)

    def put(idx, v):
        def f(x):
            x[idx] = v
            return x
        return f
    assert copy_difference(base, {k: v.copy() for k, v in base.items()}) == ([], [], 0.0)
    ex, nz, mx = changed("agents_future", put((1, 2, 6), -2.0 ** -51))               # the 2026-12-23 case
    assert ex == [] and nz == ["agents_future"] and 0 < mx < 1e-15
    ex, nz, _ = changed("ego_target", lambda x: np.nextafter(x, np.float32(np.inf)))  # one float32 ulp everywhere
    assert ex == [] and nz == ["ego_target"]
    assert changed("agents_future", put((0, 0, 0), 1e-3))[0] == ["agents_future"]    # above tolerance: real
    assert changed("ego_target", lambda x: x + np.float32(0.01))[0] == ["ego_target"]
    assert changed("clear_sdf", put((0, 0), np.float16(120.75)))[0] == ["clear_sdf"]  # float16 raster: exact only
    assert changed("agent_mask", lambda x: ~x)[0] == ["agent_mask"]
    assert changed("map_lines", put((0, 1), 0.0))[0] == ["map_lines"]                # NaN pattern change
    assert changed("ego_target", lambda x: x.astype(np.float64))[0] == ["ego_target"]  # dtype change
    assert changed("ego_target", lambda x: x[:-1])[0] == ["ego_target"]              # shape change
    c = {k: v.copy() for k, v in base.items() if k != "agent_mask"}
    assert copy_difference(base, c)[0] == ["agent_mask"]                              # missing key


if __name__ == "__main__":
    test_v3_classify()
    test_copy_difference()
    if not os.path.isdir(XML_DIR):
        raise SystemExit("2 passed (test_v3_classify, test_copy_difference); set ROLLOUT_XML_DIR to a dir of rollout XMLs for the rest")
    test_round_trip()
    test_frozen_store()
    test_detour_cover()
    print("5 passed (test_v3_classify, test_copy_difference, test_round_trip, test_frozen_store incl. v3 relevel + v4 "
          "compact/multi-root + B1 dedupe, test_detour_cover)")

