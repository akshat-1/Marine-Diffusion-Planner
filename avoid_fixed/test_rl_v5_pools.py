"""train_rl --scene-pools: v5 category pools are mapped onto dataset indices by (file, ego, start) and never contain
held-out (evaluation) files."""
import os
import tempfile
import types

import numpy as np

from avoid_fixed import train_rl
from avoid_fixed.make_real_weights import CATS


def _dataset(names):
    index_map = []
    for n in names:
        for ego in (1, 2):
            index_map.append({"file_path": f"/data/{n}", "ego_id": ego, "start_frame": 0})
    return types.SimpleNamespace(index_map=index_map)


def test_v5_pools_map_keys_and_drop_holdout():
    names = [f"scenario_{i:06d}.xml" for i in range(200)]
    ds = _dataset(names)
    hold = [n for n in names if train_rl._is_holdout_file(n, 0.3)]
    train = [n for n in names if not train_rl._is_holdout_file(n, 0.3)]
    assert hold and train
    base = [train[0], train[1], hold[0], "not_in_dataset.xml"]
    ego = [1, 2, 1, 1]
    cat = [CATS.index("winnable"), CATS.index("corridor"), CATS.index("winnable"), CATS.index("open")]
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "pools.npz")
        np.savez(p, base=np.array(base), ego=np.array(ego, np.int64), start=np.zeros(4, np.int64),
                 w=np.ones(4, np.float32), cat=np.array(cat, np.int8), cats=np.array(CATS))
        pools, missing, held = train_rl._load_v5_pools(p, ds, 0.3)
    lookup = {(os.path.basename(e["file_path"]), e["ego_id"]): i for i, e in enumerate(ds.index_map)}
    assert pools["winnable"].tolist() == [lookup[(train[0], 1)]]
    assert pools["corridor"].tolist() == [lookup[(train[1], 2)]]
    assert pools["open"].size == 0
    assert missing == 1 and held == 1
    assert set(CATS) == set(train_rl.V5_POOL_NAMES)


def test_v5_mix_names_validated():
    mix = train_rl._parse_mix("winnable:0.3,corridor:0.3,near_open:0.2,open:0.2", train_rl.V5_POOL_NAMES)
    assert abs(sum(mix.values()) - 1.0) < 1e-9
    try:
        train_rl._parse_mix("clean_detour:1", train_rl.V5_POOL_NAMES)
    except ValueError:
        pass
    else:
        raise AssertionError("old label name accepted for v5 pools")
