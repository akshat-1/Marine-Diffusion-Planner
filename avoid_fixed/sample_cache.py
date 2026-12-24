"""Fixed-size tensor cache of the training windows, for fast training sweeps (train_scaling.py).

train_goal parses a whole scenario XML (~620 KB) for every sample, which caps it at ~150 samples/s on a
2-GPU node whatever the model size.  The samples themselves are deterministic and fixed-size (~9 KB of the
tensors training reads; augmentation happens later, on the batch), so they are built once here.

    prepare  freeze the window index (same dataset settings as configs/base_tiles.sh) into OUT/index_map.pkl,
             plus OUT/rows.npz (per-window file name and the eval hold-out flag) and OUT/meta.json
    build    build one contiguous shard of rows into OUT/shard_XXX/<key>.npy (+ ok.npy, DONE.json)
    check    rebuild random cached rows from the XMLs and require bit-identical tensors

    python -m avoid_fixed.sample_cache prepare --scenario-dir S --out C
    python -m avoid_fixed.sample_cache build --out C --shard 3 --num-shards 16 --workers 15
    python -m avoid_fixed.sample_cache check --out C --n 64
Cluster: job_sample_cache.cmd (prepare + shard array), see README.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
import sys
import time
import zlib

import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    __package__ = "avoid_fixed"

from .preparedataset import AISScenarioDataset  # noqa: E402
from .checkpoint_contract import STATE_SIGNS  # noqa: E402

FORMAT_VERSION = 1
# key -> (per-sample shape, numpy dtype).  Exactly the batch keys train_goal's loss and the augmentation read.
KEYS = {
    "ego_history": ((15, 7), np.float32),
    "ego_target": ((15, 7), np.float32),
    "agents_history": ((10, 15, 7), np.float32),
    "map_lines": ((20, 20, 2), np.float32),
    "agent_mask": ((10,), np.bool_),
    "map_mask": ((20,), np.bool_),
    "map_point_mask": ((20, 20), np.bool_),
    "local_goal": ((2,), np.float32),
    "dt": ((), np.float32),
    "ego_length": ((), np.float32),
    "expert_clear": ((), np.bool_),
}
# configs/base_tiles.sh
DATASET_KWARGS = dict(obs_frames=15, pred_frames=15, max_agents=10, max_polylines=20, map_mode="local_tiles",
                      map_crop_radius_m=2000.0, map_tile_m=300.0, expert_clear_check=True,
                      expert_clear_margin_m=25.0)
EVAL_HOLDOUT_FRAC = 0.3          # train_rl's label hold-out: crc32(basename) % 10000 < 3000


def eval_holdout(basename: str, frac: float = EVAL_HOLDOUT_FRAC) -> bool:
    return (zlib.crc32(basename.encode("utf-8")) % 10000) < int(round(frac * 10000))


def _dataset(scenario_dir: str, index_cache_file: str) -> AISScenarioDataset:
    return AISScenarioDataset(scenario_dir=scenario_dir, index_cache_file=index_cache_file, **DATASET_KWARGS)


def _shard_range(n_rows: int, shard: int, num_shards: int) -> tuple[int, int]:
    return n_rows * shard // num_shards, n_rows * (shard + 1) // num_shards


def prepare(args) -> int:
    out = os.path.abspath(os.path.expanduser(args.out))
    if os.path.exists(os.path.join(out, "meta.json")):
        print(f"[CACHE] {out} already prepared; refusing to re-freeze the index (delete it first)")
        return 1
    os.makedirs(out, exist_ok=True)
    src = args.index_cache or os.path.join(args.scenario_dir, ".index_cache_current.pkl")
    private = os.path.join(out, "index_cache_private.pkl")
    if os.path.isfile(src) and not os.path.exists(private):
        shutil.copyfile(src, private)
    t0 = time.time()
    ds = _dataset(args.scenario_dir, private)
    index_map = list(ds.index_map)
    if args.max_rows:
        index_map = index_map[: args.max_rows]
    names = np.array([os.path.basename(str(m["file_path"])) for m in index_map])
    hold = np.array([eval_holdout(n) for n in names], dtype=bool)
    with open(os.path.join(out, "index_map.pkl"), "wb") as f:
        pickle.dump(index_map, f)
    np.savez(os.path.join(out, "rows.npz"), file_name=names, eval_holdout=hold)
    meta = {"format_version": FORMAT_VERSION, "n_rows": len(index_map), "n_files": int(len(set(names.tolist()))),
            "scenario_dir": os.path.abspath(args.scenario_dir), "dataset_kwargs": DATASET_KWARGS,
            "state_signs": STATE_SIGNS, "keys": {k: [list(s), np.dtype(d).name] for k, (s, d) in KEYS.items()},
            "eval_holdout_frac": EVAL_HOLDOUT_FRAC, "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"[CACHE] prepared {len(index_map)} rows from {meta['n_files']} files "
          f"(eval hold-out rows {int(hold.sum())}) in {time.time() - t0:.0f}s -> {out}")
    return 0


class _Rows(torch.utils.data.Dataset):
    """Rows of the frozen index; a failed sample comes back as None instead of killing the loader."""

    def __init__(self, ds, rows):
        self.ds, self.rows = ds, rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = int(self.rows[i])
        try:
            s = self.ds[row]
            out = {}
            for k, (shape, dtype) in KEYS.items():
                v = s[k]
                a = v.numpy() if isinstance(v, torch.Tensor) else np.asarray(v)
                if tuple(a.shape) != shape:
                    raise ValueError(f"{k} shape {a.shape} != {shape}")
                out[k] = a.astype(dtype, copy=False)
            return row, out, None
        except Exception as exc:  # noqa: BLE001 - recorded per row, counted in DONE.json
            return row, None, f"{type(exc).__name__}: {exc}"[:300]


def _load_frozen(out: str):
    with open(os.path.join(out, "meta.json")) as f:
        meta = json.load(f)
    if meta["format_version"] != FORMAT_VERSION:
        raise ValueError(f"cache format {meta['format_version']} != {FORMAT_VERSION}")
    if meta["state_signs"] != STATE_SIGNS:
        raise ValueError(f"cache built with state signs {meta['state_signs']}, process uses {STATE_SIGNS}")
    with open(os.path.join(out, "index_map.pkl"), "rb") as f:
        index_map = pickle.load(f)
    ds = _dataset(meta["scenario_dir"], os.path.join(out, "index_cache_private.pkl"))
    ds.index_map = index_map                           # the frozen order, whatever the directory holds now
    return meta, ds


def build(args) -> int:
    out = os.path.abspath(os.path.expanduser(args.out))
    meta, ds = _load_frozen(out)
    lo, hi = _shard_range(meta["n_rows"], args.shard, args.num_shards)
    sdir = os.path.join(out, f"shard_{args.shard:03d}")
    if os.path.isfile(os.path.join(sdir, "DONE.json")):
        print(f"[CACHE] shard {args.shard} already done")
        return 0
    os.makedirs(sdir, exist_ok=True)
    n = hi - lo
    arrs = {k: np.lib.format.open_memmap(os.path.join(sdir, f"{k}.npy.part"), mode="w+", dtype=d, shape=(n, *s))
            for k, (s, d) in KEYS.items()}
    ok = np.zeros(n, dtype=bool)
    loader = torch.utils.data.DataLoader(_Rows(ds, np.arange(lo, hi)), batch_size=32, num_workers=args.workers,
                                         collate_fn=lambda b: b, prefetch_factor=4 if args.workers else None)
    t0, done, errors = time.time(), 0, {}
    for batch in loader:
        for row, sample, err in batch:
            j = row - lo
            if sample is None:
                errors[err] = errors.get(err, 0) + 1
                continue
            for k in KEYS:
                arrs[k][j] = sample[k]
            ok[j] = True
        done += len(batch)
        if done % 20000 < 32:
            rate = done / max(time.time() - t0, 1e-9)
            print(f"[CACHE] shard {args.shard}: {done}/{n} rows, {rate:.0f}/s, eta {(n - done) / rate / 60:.0f} min",
                  flush=True)
    for k, a in arrs.items():
        a.flush()
        del a
        os.replace(os.path.join(sdir, f"{k}.npy.part"), os.path.join(sdir, f"{k}.npy"))
    np.save(os.path.join(sdir, "ok.npy"), ok)
    info = {"shard": args.shard, "num_shards": args.num_shards, "lo": lo, "hi": hi, "ok": int(ok.sum()),
            "failed": int(n - ok.sum()), "errors": dict(sorted(errors.items(), key=lambda kv: -kv[1])[:20]),
            "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(sdir, "DONE.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(f"[CACHE] shard {args.shard} done: {info['ok']}/{n} ok in {info['seconds']:.0f}s; errors {info['errors']}")
    return 0


class CachedWindows:
    """Read side.  Rows keep the frozen index order; ``gather`` returns a batch dict like train_goal's loader."""

    def __init__(self, cache_dir: str, in_ram: bool = False):
        self.dir = os.path.abspath(os.path.expanduser(cache_dir))
        with open(os.path.join(self.dir, "meta.json")) as f:
            self.meta = json.load(f)
        if self.meta["state_signs"] != STATE_SIGNS:
            raise ValueError(f"cache state signs {self.meta['state_signs']} != process {STATE_SIGNS}")
        rows = np.load(os.path.join(self.dir, "rows.npz"))
        self.file_name, self.eval_holdout = rows["file_name"], rows["eval_holdout"]
        self.n = int(self.meta["n_rows"])
        shards = sorted(d for d in os.listdir(self.dir) if d.startswith("shard_"))
        self.lo, self.arrays, ok = [], [], np.zeros(self.n, dtype=bool)
        covered = 0
        for d in shards:
            sdir = os.path.join(self.dir, d)
            if not os.path.isfile(os.path.join(sdir, "DONE.json")):
                raise RuntimeError(f"{sdir} is not finished")
            with open(os.path.join(sdir, "DONE.json")) as f:
                info = json.load(f)
            self.lo.append(info["lo"])
            ok[info["lo"]:info["hi"]] = np.load(os.path.join(sdir, "ok.npy"))
            self.arrays.append({k: np.load(os.path.join(sdir, f"{k}.npy"), mmap_mode=None if in_ram else "r")
                                for k in KEYS})
            covered += info["hi"] - info["lo"]
        if covered != self.n:
            raise RuntimeError(f"shards cover {covered} of {self.n} rows")
        order = np.argsort(self.lo)
        self.lo = np.asarray(self.lo)[order]
        self.arrays = [self.arrays[i] for i in order]
        self.ok = ok

    def gather(self, idx) -> dict:
        idx = np.asarray(idx, dtype=np.int64)
        shard = np.searchsorted(self.lo, idx, side="right") - 1
        out = {k: np.empty((len(idx), *s), dtype=d) for k, (s, d) in KEYS.items()}
        for sh in np.unique(shard):
            sel = np.nonzero(shard == sh)[0]
            local = idx[sel] - self.lo[sh]
            o = np.argsort(local)                        # sorted reads are kinder to a memory map
            for k in KEYS:
                out[k][sel[o]] = self.arrays[sh][k][local[o]]
        return {k: torch.from_numpy(v) for k, v in out.items()}


def check(args) -> int:
    out = os.path.abspath(os.path.expanduser(args.out))
    meta, ds = _load_frozen(out)
    cw = CachedWindows(out)
    rng = np.random.default_rng(args.seed)
    cand = np.nonzero(cw.ok)[0]
    rows = rng.choice(cand, size=min(args.n, len(cand)), replace=False)
    got = cw.gather(rows)
    bad = 0
    for j, row in enumerate(rows):
        s = ds[int(row)]
        for k in KEYS:
            ref = s[k] if isinstance(s[k], torch.Tensor) else torch.as_tensor(s[k])
            if not torch.equal(ref.to(got[k].dtype).reshape(got[k][j].shape), got[k][j]):
                bad += 1
                print(f"[CHECK] row {row} key {k} differs")
                break
    print(f"[CHECK] {len(rows) - bad}/{len(rows)} rows identical; cache ok {int(cw.ok.sum())}/{cw.n} rows; "
          f"eval hold-out rows {int((cw.ok & cw.eval_holdout).sum())}")
    return 0 if bad == 0 else 1


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prepare")
    a.add_argument("--scenario-dir", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--index-cache", default=None, help="default <scenario-dir>/.index_cache_current.pkl (copied)")
    a.add_argument("--max-rows", type=int, default=0, help="tests only")
    b = sub.add_parser("build")
    b.add_argument("--out", required=True)
    b.add_argument("--shard", type=int, required=True)
    b.add_argument("--num-shards", type=int, required=True)
    b.add_argument("--workers", type=int, default=8)
    c = sub.add_parser("check")
    c.add_argument("--out", required=True)
    c.add_argument("--n", type=int, default=64)
    c.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    return {"prepare": prepare, "build": build, "check": check}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
