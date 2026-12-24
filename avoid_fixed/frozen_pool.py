"""Read side of the frozen window store (freeze_windows.py; plan v2, 2026-12-21).

FrozenStore     opens FROZEN.json, checks the sha256 of every shard file against it (refuses on any mismatch) and
                serves records by index with a crc32 check per read.
FrozenWindowPool  drop-in for mixed_data.SyntheticPool in train_midtrain_v2.py (--frozen-dir): two rows per window
                (tag "syn": goal = label endpoint; tag "waypoint": the A* waypoint goal, goal_override True), the
                level / tier / kind saved with the record, nothing re-rendered from XML.  ``weights()`` caps the
                inserted-island share of the synthetic draw (--island-cap, default 0.4).
                levels="v3" (plan v3): levels / keep flags from <tag>.levels_v3.npy, verified against
                FROZEN_v3.json (which pins FROZEN.json's sha256); dropped windows are not served; within level 2
                the bow-clear windows (goal blocked while the bow does not point at land) get at least
                ``l2_bow_clear_min`` of the level-2 draw.
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import types
import zlib

import numpy as np
import torch
from torch.utils.data import Dataset

from .freeze_windows import decode_record, is_detour_shard, sha256_file


class FrozenIntegrityError(RuntimeError):
    pass


class FrozenStore:
    def __init__(self, root, verify=True):
        self.root = os.path.abspath(os.path.expanduser(str(root)))
        man_p = os.path.join(self.root, "FROZEN.json")
        if not os.path.isfile(man_p):
            raise FrozenIntegrityError(f"{man_p} missing (run freeze_windows.py --merge)")
        body = open(man_p, "rb").read()
        self.manifest_sha256 = hashlib.sha256(body).hexdigest()
        self.manifest = json.loads(body)
        if verify:
            for name, info in self.manifest["files"].items():
                p = os.path.join(self.root, name)
                if not os.path.isfile(p) or os.path.getsize(p) != info["bytes"] or sha256_file(p) != info["sha256"]:
                    raise FrozenIntegrityError(f"{p}: size/sha256 differs from FROZEN.json")
        self.shards = list(self.manifest["shards"])
        self._idx, self.meta, self._where = [], [], []
        for k, tag in enumerate(self.shards):
            idx = np.load(os.path.join(self.root, tag + ".idx.npy"))
            with open(os.path.join(self.root, tag + ".meta.jsonl")) as fh:
                meta = [json.loads(line) for line in fh if line.strip()]
            if len(meta) != len(idx):
                raise FrozenIntegrityError(f"{tag}: {len(idx)} index rows vs {len(meta)} meta rows")
            self._idx.append(idx)
            self.meta.extend(meta)
            self._where.extend((k, j) for j in range(len(idx)))
        self._fds, self._pid = {}, None
        self.v3 = None

    def load_v3(self, verify=True):
        """FROZEN_v3.json -> per-record int8 [level, blocked, bow_clear, keep]; refuses on any hash mismatch."""
        p = os.path.join(self.root, "FROZEN_v3.json")
        if not os.path.isfile(p):
            raise FrozenIntegrityError(f"{p} missing (run freeze_windows.py --relevel)")
        body = open(p, "rb").read()
        man = json.loads(body)
        if man.get("base_sha256") != self.manifest_sha256:
            raise FrozenIntegrityError("FROZEN_v3.json was built for a different FROZEN.json")
        parts = []
        for tag in self.shards:
            name = tag + ".levels_v3.npy"
            q = os.path.join(self.root, name)
            info = man["files"].get(name)
            if info is None or not os.path.isfile(q):
                raise FrozenIntegrityError(f"{name} missing from FROZEN_v3.json or disk")
            if verify and (os.path.getsize(q) != info["bytes"] or sha256_file(q) != info["sha256"]):
                raise FrozenIntegrityError(f"{q}: size/sha256 differs from FROZEN_v3.json")
            parts.append(np.load(q))
        lv = np.concatenate(parts) if parts else np.zeros((0, 4), np.int8)
        if len(lv) != len(self):
            raise FrozenIntegrityError(f"levels_v3 rows {len(lv)} != records {len(self)}")
        self.v3, self.v3_sha256 = lv, hashlib.sha256(body).hexdigest()
        return lv

    def __len__(self):
        return len(self._where)

    def _fd(self, k):
        if self._pid != os.getpid():                    # DataLoader workers: own descriptors per process
            self._fds, self._pid = {}, os.getpid()
        if k not in self._fds:
            self._fds[k] = os.open(os.path.join(self.root, self.shards[k] + ".bin"), os.O_RDONLY)
        return self._fds[k]

    def raw(self, i):
        k, j = self._where[i]
        off, n, crc = (int(v) for v in self._idx[k][j])
        b = os.pread(self._fd(k), n, off)
        if len(b) != n or (zlib.crc32(b) & 0xFFFFFFFF) != (crc & 0xFFFFFFFF):
            raise FrozenIntegrityError(f"{self.shards[k]} record {j}: crc32 mismatch")
        return b

    def record(self, i):
        arrs, gw, meta = decode_record(self.raw(i))
        if meta["id"] != self.meta[i]["id"]:
            raise FrozenIntegrityError(f"record {i}: id {meta['id']} != meta {self.meta[i]['id']}")
        return arrs, gw, meta


CLUSTER_PREFIXES = ("aq", "sh")                         # plan v4: compacted stores name shards <cluster>_<kind>_k
DUP_RULE = "dedupe1"            # row-selection rule, part of manifest_sha256: a resume never mixes two row sets


def window_key(m):
    """Cluster-independent identity of a frozen window (XML basename, ego, start frame)."""
    return os.path.basename(m["src"]), int(m["ego"]), int(m["start_frame"])


def _store_rank(st):
    """Canonical store order, independent of the root order and of paths: the "aq_" store, the "sh_" store, then
    stores without a prefix; ties by manifest sha256."""
    heads = {t.partition("_")[0] for t in st.shards}
    head = next(iter(heads)) if len(heads) == 1 else ""
    return (CLUSTER_PREFIXES.index(head) if head in CLUSTER_PREFIXES else len(CLUSTER_PREFIXES)), st.manifest_sha256


def _same_goal(a, b):
    return (a is None and b is None) or (a is not None and b is not None and np.array_equal(a, b, equal_nan=True))


# Two freezes of one window on different machines can differ by libm rounding: the drift angle
# beta = wrap(arctan2(u sin(theta), u cos(theta)) - theta) is 0 or +-2**-51 depending on the CPU's sin / cos / arctan2
# (2026-12-23: 8 of 76,943 copies, agents_future channel 6 only, |diff| 4.4e-16).  Such pairs are 'fpnoise'.  Any
# real content difference (another window, ship, goal, map) is orders of magnitude above this tolerance.
FP_NOISE_ATOL = 1e-6
FP_NOISE_RTOL = 1e-6


def copy_difference(a, b):
    """Compare two decoded copies of one window.  Returns (exact, noise, max_noise): `exact` = keys that differ for
    real (missing key, shape or dtype change, any change in an integer / bool / float16 array, or a float32/64
    change above FP_NOISE_ATOL + FP_NOISE_RTOL * |x|); `noise` = float32/64 keys that differ only within that
    tolerance; max_noise = their largest absolute difference."""
    exact, noise, max_noise = [], [], 0.0
    for k in sorted(set(a) | set(b)):
        if k not in a or k not in b:
            exact.append(k)
            continue
        x, y = np.asarray(a[k]), np.asarray(b[k])
        if x.shape != y.shape or x.dtype != y.dtype:
            exact.append(k)
            continue
        if np.array_equal(x, y, equal_nan=True) and x.tobytes() == y.tobytes():
            continue
        if x.dtype.kind == "f" and x.dtype.itemsize >= 4:
            xf, yf = x.astype(np.float64), y.astype(np.float64)
            nan_x, nan_y = np.isnan(xf), np.isnan(yf)
            ok = np.array_equal(nan_x, nan_y)
            if ok:
                d = np.abs(np.where(nan_x, 0.0, xf - yf))
                ok = bool(np.all(d <= FP_NOISE_ATOL + FP_NOISE_RTOL * np.abs(np.where(nan_y, 0.0, yf))))
            if ok:
                noise.append(k)
                max_noise = max(max_noise, float(d.max()))
                continue
        exact.append(k)
    return exact, noise, max_noise


class FrozenWindowPool(Dataset):
    """SyntheticPool interface over one or more FrozenStores (index_map, weights, sync, refs/xml views, __getitem__).

    ``root`` may be a list or a ':'-separated string (plan v4: both clusters' compacted stores).

    B1 (2026-12-23): every window is served once, in one store or several.  A window can be frozen twice: in both
    stores (some rollout sets were copied to both) or twice in one store (some shards were written through
    another spelling of the same directory).  The
    copies are the same sample; their bytes differ only by the absolute ``src`` path inside the embedded meta, so
    identity is ``window_key`` and never the crc.  The kept copy: a detour-family shard (dot_/realdir_/detour_,
    the v3.1 supersede rule), then the canonical store order (_store_rank), then shard and record order.  Rows
    are emitted in that store order, so the root order does not change the row set or its order.
    ``verify_duplicates()`` decodes every dropped copy and compares it with the kept one."""

    def __init__(self, root, island_cap=0.4, verify=True, levels="v2", l2_bow_clear_min=0.0):
        roots = [r for r in (root.split(":") if isinstance(root, str) else list(root)) if r]
        if not roots:
            raise FrozenIntegrityError("no frozen store given")
        self.stores = [FrozenStore(r, verify=verify) for r in roots]
        self.store = self.stores[0]
        self.island_cap = float(island_cap)
        self.levels = levels
        self.l2_bow_clear_min = float(l2_bow_clear_min)
        lvs = [st.load_v3(verify=verify) if levels == "v3" else None for st in self.stores]
        self.syn_dir = self.store.root
        self.real_speeds = None
        order = sorted(range(len(self.stores)), key=lambda s: _store_rank(self.stores[s]))
        win, losers = {}, []                            # window_key -> (priority, store, record); dropped copies
        for rank, si in enumerate(order):
            st, lv = self.stores[si], lvs[si]
            det = [is_detour_shard(t) for t in st.shards]
            for i, m in enumerate(st.meta):
                if lv is not None and not lv[i, 3]:
                    continue                            # plan v3: island windows without a blocked goal
                k, j = st._where[i]
                cand = ((0 if det[k] else 1, rank, k, j), si, i)
                key = window_key(m)
                old = win.get(key)
                if old is None:
                    win[key] = cand
                elif cand[0] < old[0]:
                    win[key] = cand
                    losers.append((key, old))
                else:
                    losers.append((key, cand))
        self._dup_pairs, T = [], collections.Counter()
        for key, (pri, si, i) in losers:
            kp, ks, ki = win[key]
            cls = "superseded" if kp[0] < pri[0] else "copy"     # a detour-family copy replaced a real / island one
            self._dup_pairs.append((ks, ki, si, i, cls))
            T["cross_store" if si != ks else "within_store"] += 1
            T[cls] += 1
        self.dup_dropped = len(losers)
        self.dup_stats = dict(T)
        rows = []
        for si in order:
            st, lv = self.stores[si], lvs[si]
            for i, m in enumerate(st.meta):
                if lv is not None and not lv[i, 3]:
                    continue
                w = win[window_key(m)]
                if w[1] != si or w[2] != i:
                    continue                            # another copy of this window is served
                base = {"file_path": m["src"], "ego_id": int(m["ego"]), "start_frame": int(m["start_frame"]),
                        "start_time": None, "category": "coastal", "kind": m.get("kind"),
                        "speed_mean": m.get("speed_mean"), "level": int(m["level"]), "tier": m.get("tier"),
                        "onset": m.get("onset"), "cat": m.get("cat"), "rec": i, "st": si}
                if lv is not None:
                    base.update(level=int(lv[i, 0]), blocked=bool(lv[i, 1]), bow_clear=bool(lv[i, 2]))
                rows.append(dict(base, syn_id=m["id"] + "_syn", syn_tag="syn", wp=False))
                if m.get("has_wp"):
                    rows.append(dict(base, syn_id=m["id"] + "_wp", syn_tag="waypoint", wp=True))
        self._rows = rows
        self.n_windows = sum(1 for e in rows if not e["wp"])
        self.xml = types.SimpleNamespace(index_map=[])
        self.refs = types.SimpleNamespace(index_map=rows)

    @property
    def manifest_sha256(self):
        """The per-store strings sorted and joined with '+', so the value does not depend on the root order or the
        paths (a resume file is portable between clusters), plus the row-selection rule (DUP_RULE)."""
        def one(st):
            if self.levels == "v3":                      # both hashes: the bytes and the level assignment
                return st.manifest_sha256 + ":" + st.v3_sha256
            return st.manifest_sha256
        parts = sorted(one(st) for st in self.stores)
        return "+".join(parts) + "#" + DUP_RULE

    def verify_duplicates(self, log_every=0, log=print):
        """Decode every dropped copy and the kept copy of its window.  'copy' pairs (same shard family) must hold
        the same tensors and waypoint goal: bit-identical ('copy_identical') or different only by floating-point
        rounding of the machine that froze them ('copy_fpnoise', see copy_difference); anything else is
        'copy_differ' and raises FrozenIntegrityError.  'superseded' pairs (a detour-family copy replaced a real /
        island copy, v3.1) may differ by design and are only counted.  Returns (counts, keys of the arrays that
        differed in superseded pairs); self.fp_noise holds the noise pairs' keys, count and largest difference."""
        T, diff, bad = collections.Counter(), collections.Counter(), []
        noise_keys, noise_ex, max_noise = collections.Counter(), [], 0.0
        for n, (ks, ki, ds, di, cls) in enumerate(self._dup_pairs):
            a, ga, ma = self.stores[ks].record(ki)
            b, gb, _ = self.stores[ds].record(di)
            dk, nk, mx = copy_difference(a, b)
            if not _same_goal(ga, gb):
                dk.append("local_goal_wp")
            if dk:
                T[f"{cls}_differ"] += 1
                if cls == "superseded":
                    diff.update(dk)
                elif len(bad) < 5:
                    bad.append((window_key(ma), dk))
            elif nk:
                T[f"{cls}_fpnoise"] += 1
                noise_keys.update(nk)
                max_noise = max(max_noise, mx)
                if len(noise_ex) < 5:
                    noise_ex.append((window_key(ma), nk, mx))
            else:
                T[f"{cls}_identical"] += 1
            if log_every and (n + 1) % log_every == 0:
                log(f"[dups] {n + 1}/{len(self._dup_pairs)} {dict(T)}")
        self.fp_noise = {"pairs": T["copy_fpnoise"] + T["superseded_fpnoise"], "keys": dict(noise_keys),
                         "max_abs": max_noise, "examples": noise_ex}
        if T["copy_differ"]:
            raise FrozenIntegrityError(f"{T['copy_differ']} duplicate copies hold different tensors, e.g. {bad}")
        return {k: v for k, v in T.items() if v}, dict(diff)

    @property
    def index_map(self):
        return self._rows

    @property
    def scenario_files(self):
        return []

    def sync(self):
        return 0                                        # frozen: never grows

    def refresh(self):
        return False

    def weights(self, mode="auto"):
        """Uniform, except inserted-island windows are scaled down to at most ``island_cap`` of the draw."""
        isl = np.array([e.get("kind") == "island_rollout" for e in self._rows], bool)
        w = np.ones(len(self._rows))
        share = isl.mean() if len(isl) else 0.0
        if 0.0 < self.island_cap < share < 1.0:
            w[isl] = self.island_cap * (1.0 - share) / ((1.0 - self.island_cap) * share)
        if self.levels == "v3" and self.l2_bow_clear_min > 0.0:
            l2 = np.array([e["level"] == 2 for e in self._rows], bool)
            bc = l2 & np.array([bool(e.get("bow_clear")) for e in self._rows], bool)
            wl2, wbc = w[l2].sum(), w[bc].sum()
            if wl2 > 0 and 0 < wbc < self.l2_bow_clear_min * wl2:
                q = self.l2_bow_clear_min
                f = q * (wl2 - wbc) / ((1.0 - q) * wbc)       # bow-clear share of level 2 -> exactly q
                tot = w[l2].sum()
                w[bc] *= f
                w[l2] *= tot / w[l2].sum()                    # level-2 total unchanged (curriculum sets it)
        return w / w.mean() if len(w) else None

    def __len__(self):
        return len(self._rows)

    def __getitem__(self, idx):
        e = self._rows[idx]
        arrs, gw, _ = self.stores[e.get("st", 0)].record(e["rec"])
        s = {k: torch.from_numpy(np.array(v)) for k, v in arrs.items()}       # np.array keeps 0-d scalars 0-d
        if e["wp"]:
            if gw is None:
                raise FrozenIntegrityError(f"{e['syn_id']}: waypoint row without a saved waypoint goal")
            s["local_goal"] = torch.from_numpy(np.asarray(gw, np.float32))
            s["goal_override"] = torch.tensor(True)
        else:
            s["goal_override"] = torch.tensor(False)
        return s
