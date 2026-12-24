"""Real + synthetic (APF/A*) scenario mixing for train_goal.

MixedScenarioDataset concatenates the real AISScenarioDataset and a SyntheticPool (indices [0, n_real)
are real, [n_real, n_real + n_syn) synthetic).  MixedSampler draws a fixed fraction of every epoch from
the synthetic pool; the epoch size stays the real dataset's size, so steps/epoch and the LR schedule are
unchanged.  Each epoch: a fresh random subset of real windows without replacement, synthetic windows
without replacement while they last (with replacement beyond that) -- or, with ``syn_weights``, drawn with
probability proportional to their importance weight -- shuffled together and split across ranks like
DistributedSampler (same seed + epoch on every rank -> disjoint, equal-length shards).

SyntheticPool holds the two kinds of synthetic windows that synth_apf_astar.py writes into one directory:
  * trimmed XML copies (``<prefix>_NNNNNN.xml``; used for raw-AIS days whose scenarios are deleted), and
  * reference records (``refs_<prefix>.jsonl``: source scenario + ego + start frame + the 15 synthetic
    future states; used for sources that stay on disk, ~2 KB instead of ~600 KB per window).
The directory may still be GROWING while training runs: ``sync()`` (called at start-up and, with live
mode, at every epoch start) lets rank 0 alone scan for new XMLs / new complete reference lines and
broadcasts the new index entries, so every DDP rank holds an identical synthetic index (a rank-local scan
could see a different file count -> different epoch lengths -> a DDP hang).
"""
import glob
import json
import math
import os

import numpy as np
from torch.utils.data import Dataset, Sampler

_KNOWN_FILES = set()


def source_exists(path):
    """os.path.isfile with the positive answers cached: a rollout pool has ~40 refs rows per source XML, and
    stat() on Lustre costs ~1 ms (negatives are not cached, so a live pool still sees files that appear later)."""
    if path in _KNOWN_FILES:
        return True
    ok = bool(path) and os.path.isfile(path)
    if ok:
        _KNOWN_FILES.add(path)
    return ok

SPEED_BINS = np.array([0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8, 10, 12, 15, 30])
# target share of OPEN synthetic windows per |goal rotation| (deg); = synth_apf_astar's default
# --open-rotations, which matches real open-window course change (older runs used a harsher mix)
OPEN_ROT_TARGET = {0: 0.6, 10: 0.2, 20: 0.12, 30: 0.06, 45: 0.02}


def open_rotation_factors(kinds, rots):
    """Per-window factor (1 for non-open / unknown) so open windows' |rotation| shares match
    OPEN_ROT_TARGET; the open windows' total weight is preserved."""
    kinds = np.asarray(kinds, object)
    f = np.ones(len(kinds))
    keys = sorted(OPEN_ROT_TARGET)
    r = np.array([np.nan if x is None else float(x) for x in rots])
    m = (kinds == "open") & np.isfinite(r)
    if m.sum() < 20:
        return f
    b = np.array([keys[int(np.argmin([abs(abs(v) - k) for k in keys]))] for v in r[m]])
    emp = {k: np.mean(b == k) for k in keys}
    fac = np.array([OPEN_ROT_TARGET[k] / emp[k] if emp[k] > 0 else 0.0 for k in b])
    f[m] = fac * m.sum() / max(fac.sum(), 1e-12)
    return f


def speed_weights(real_speed, syn_speed, cap=5.0):
    """Importance weights (histogram ratio real/synthetic of the window mean speed over SPEED_BINS,
    capped, mean 1) so that the weighted synthetic speed distribution matches the real one.  Synthetic
    detours are naturally biased to faster ships (longer chords cross land more often)."""
    real_speed = np.asarray(real_speed, float)
    syn_speed = np.asarray(syn_speed, float)
    hr = np.histogram(np.clip(real_speed, 0.5, 29.9), SPEED_BINS)[0] + 1.0
    hs = np.histogram(np.clip(syn_speed, 0.5, 29.9), SPEED_BINS)[0] + 1.0
    ratio = np.minimum((hr / hr.sum()) / (hs / hs.sum()), cap)
    w = ratio[np.clip(np.digitize(np.clip(syn_speed, 0.5, 29.9), SPEED_BINS) - 1, 0, len(ratio) - 1)]
    return w / w.mean()


class SyntheticPool(Dataset):
    """XML + reference synthetic windows of ``syn_dir``; see the module docstring.

    ``make_dataset(scenario_dir, index_cache_file)`` must return an AISScenarioDataset with the training
    kwargs.  Only rank 0 touches ``syn_dir`` (listing, cache); other ranks get entries by broadcast."""

    def __init__(self, make_dataset, syn_dir, rank=0, distributed=False):
        self.syn_dir = os.path.abspath(os.path.expanduser(str(syn_dir)))
        self.rank, self.distributed = int(rank), bool(distributed)
        empty = os.path.join(self.syn_dir, ".empty")
        os.makedirs(empty, exist_ok=True)
        # a dataset object over an empty dir carries the kwargs (map mode, rasters, ...) for ref entries
        self.refs = make_dataset(empty, os.path.join(empty, f".cache_rank{self.rank}.pkl"))
        self.refs.index_map = []
        if self.rank == 0:
            self.xml = make_dataset(self.syn_dir, os.path.join(self.syn_dir, ".index_cache.pkl"))
        else:
            self.xml = make_dataset(empty, os.path.join(empty, f".cache_rank{self.rank}_x.pkl"))
            self.xml.index_map = []
        self._xml_shared = 0          # rank 0: xml entries already broadcast
        self._ref_offsets = {}        # rank 0: bytes consumed per refs_*.jsonl
        self._meta_speed = {}         # rank 0: file name -> mean speed (meta_*.jsonl)
        self._meta_offsets = {}
        self.real_speeds = None

    # ------------------------------------------------------------------ rank-0 scanning
    def _read_new_lines(self, pattern, offsets):
        out = []
        for path in sorted(glob.glob(os.path.join(self.syn_dir, pattern))):
            off = offsets.get(path, 0)
            try:
                with open(path, "rb") as fh:
                    fh.seek(off)
                    chunk = fh.read()
            except OSError:
                continue
            end = chunk.rfind(b"\n") + 1            # only complete lines (a writer may be mid-line)
            for line in chunk[:end].splitlines():
                if line.strip():
                    try:
                        out.append(json.loads(line))
                    except ValueError:
                        pass
            offsets[path] = off + end
        return out

    def _scan(self, first):
        for r in self._read_new_lines("meta_*.jsonl", self._meta_offsets):
            if "file" in r:
                self._meta_speed[r["file"]] = (r.get("speed_mean"), r.get("kind"), r.get("rot_deg"))
        if not first:
            self.xml.refresh()                       # incremental: new XMLs only (the writer renames atomically)
        xml_new = self.xml.index_map[self._xml_shared:]
        self._xml_shared = len(self.xml.index_map)
        for e in xml_new:
            e["speed_mean"], e["kind"], e["rot_deg"] = self._meta_speed.get(os.path.basename(str(e["file_path"])),
                                                                          (None, None, None))
        ref_new = []
        for r in self._read_new_lines("refs_*.jsonl", self._ref_offsets):
            if not source_exists(r.get("src", "")):
                continue
            # "fut" overrides the ego future of a real scene (synth_apf_astar refs).  Rollout-pool refs
            # (build_rollout_pool.py) have none -- the rollout XML already holds the ego's future -- and may carry
            # a world-frame goal override (goal_xy, waypoint rows), a source tag and a curriculum level.
            fut = r.get("fut")
            ref_new.append({"file_path": r["src"], "ego_id": int(r["ego"]), "start_frame": int(r["start_frame"]),
                            "start_time": None, "category": "coastal", "syn_id": r["id"], "kind": r.get("kind"),
                            "speed_mean": r.get("speed_mean"),
                            "rot_deg": r.get("rot_deg", self._meta_speed.get(r["id"], (None, None, None))[2]),
                            "syn_future": None if fut is None else np.asarray(fut, dtype=np.float32),
                            "extra_land": r.get("inserted_land"),
                            "goal_xy": r.get("goal_xy"), "syn_tag": r.get("tag"), "level": r.get("level"),
                            "onset": r.get("onset")})
        if self.real_speeds is None:
            p = os.path.join(self.syn_dir, "real_speeds.json")
            if os.path.isfile(p):
                with open(p) as fh:
                    self.real_speeds = np.asarray(json.load(fh), float)
        return xml_new, ref_new

    def sync(self):
        """Pick up new synthetic windows (rank 0 scans, everyone receives the same entries).
        Returns the number of new windows."""
        first = not hasattr(self, "_synced")
        self._synced = True
        payload = [None]
        if self.rank == 0:
            xml_new, ref_new = self._scan(first)
            payload = [(xml_new, ref_new, self.real_speeds)]
        if self.distributed:
            import torch.distributed as dist
            dist.broadcast_object_list(payload, src=0)
        xml_new, ref_new, real_speeds = payload[0]
        if self.rank != 0:
            self.xml.index_map.extend(xml_new)
            self.real_speeds = real_speeds
        self.refs.index_map.extend(ref_new)
        return len(xml_new) + len(ref_new)

    def weights(self, mode="auto"):
        """Per-window importance weights (speed matching x open-rotation matching), or None (uniform)."""
        if mode == "none" or self.real_speeds is None or len(self) == 0:
            return None
        im = self.index_map
        sp = np.array([np.nan if e.get("speed_mean") is None else float(e["speed_mean"]) for e in im])
        ok = np.isfinite(sp)
        if not ok.any():
            return None
        w = np.ones(len(sp))
        w[ok] = speed_weights(self.real_speeds, sp[ok])
        w *= open_rotation_factors([e.get("kind") for e in im], [e.get("rot_deg") for e in im])
        return w / w.mean()

    # ------------------------------------------------------------------ Dataset
    @property
    def index_map(self):
        return self.xml.index_map + self.refs.index_map

    @property
    def scenario_files(self):
        return list(getattr(self.xml, "scenario_files", []))

    def __len__(self):
        return len(self.xml.index_map) + len(self.refs.index_map)

    def __getitem__(self, idx):
        n_xml = len(self.xml.index_map)
        return self.xml[idx] if idx < n_xml else self.refs[idx - n_xml]

    def refresh(self):
        return False


class MixedScenarioDataset(Dataset):
    def __init__(self, real, synthetic):
        self.real, self.synthetic = real, synthetic

    @property
    def n_real(self):
        return len(self.real)

    @property
    def n_syn(self):
        return len(self.synthetic)

    @property
    def index_map(self):
        return list(self.real.index_map) + list(self.synthetic.index_map)

    @property
    def scenario_files(self):
        return list(getattr(self.real, "scenario_files", [])) + list(getattr(self.synthetic, "scenario_files", []))

    def __len__(self):
        return self.n_real + self.n_syn

    def __getitem__(self, idx):
        if idx < self.n_real:
            return self.real[idx]
        return self.synthetic[idx - self.n_real]

    def refresh(self):
        return False            # real part fixed for the run; the synthetic pool grows via SyntheticPool.sync()


class MixedSampler(Sampler):
    def __init__(self, n_real, n_syn, syn_frac, num_replicas=1, rank=0, seed=0, epoch_size=None, syn_weights=None,
                 max_reuse=None, real_weights=None):
        if not 0.0 <= syn_frac < 1.0:
            raise ValueError("syn_frac must be in [0, 1)")
        self.n_real = int(n_real)
        self.target_frac = float(syn_frac)
        self.max_reuse = None if max_reuse is None else float(max_reuse)
        self.num_replicas, self.rank, self.seed, self.epoch = int(num_replicas), int(rank), int(seed), 0
        total = int(epoch_size) if epoch_size else self.n_real
        self.num_samples = math.ceil(total / self.num_replicas)
        self.total_size = self.num_samples * self.num_replicas
        self.real_p = None
        if real_weights is not None:            # window-level selection of real rows (category weights)
            w = np.asarray(real_weights, float)
            if w.shape != (self.n_real,) or not np.all(np.isfinite(w)) or w.min() < 0 or w.sum() <= 0:
                raise ValueError("real_weights must be n_real finite non-negative values with a positive sum")
            self.real_p = w / w.sum()
        self.update(n_syn, syn_weights)

    def update(self, n_syn, syn_weights=None):
        """New synthetic pool size / weights (live generation).  The epoch length never changes; the
        synthetic fraction is ``syn_frac`` capped so no synthetic window is drawn more than ``max_reuse``
        times per epoch on average (a small early pool is not over-repeated)."""
        self.n_syn = int(n_syn)
        frac = self.target_frac if self.n_syn > 0 else 0.0
        if self.max_reuse is not None and self.n_syn > 0:
            frac = min(frac, self.max_reuse * self.n_syn / self.total_size)
        self.syn_frac = frac
        self.syn_p = None
        if syn_weights is not None and self.n_syn > 0:
            w = np.asarray(syn_weights, float)
            if w.shape != (self.n_syn,) or not np.all(np.isfinite(w)) or w.min() < 0 or w.sum() <= 0:
                raise ValueError("syn_weights must be n_syn finite non-negative values with a positive sum")
            self.syn_p = w / w.sum()

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return self.num_samples

    def epoch_indices(self):
        rng = np.random.default_rng(self.seed + 1000003 * self.epoch)
        n_syn = int(round(self.syn_frac * self.total_size))
        n_real = self.total_size - n_syn
        if self.real_p is not None:
            real = rng.choice(self.n_real, size=n_real, replace=True, p=self.real_p)
        else:
            real = rng.choice(self.n_real, size=n_real, replace=n_real > self.n_real)
        if n_syn and self.syn_p is not None:
            nz = int(np.count_nonzero(self.syn_p))
            syn = rng.choice(self.n_syn, size=n_syn, replace=n_syn > nz // 2, p=self.syn_p)
            idx = np.concatenate([real, self.n_real + syn])
        elif n_syn:
            if n_syn <= self.n_syn:
                syn = rng.choice(self.n_syn, size=n_syn, replace=False)
            else:
                syn = np.concatenate([rng.permutation(self.n_syn) for _ in range(n_syn // self.n_syn)]
                                     + [rng.choice(self.n_syn, size=n_syn % self.n_syn, replace=False)])
            idx = np.concatenate([real, self.n_real + syn])
        else:
            idx = real
        rng.shuffle(idx)
        return idx

    def __iter__(self):
        idx = self.epoch_indices()
        return iter(idx[self.rank:self.total_size:self.num_replicas].tolist())
