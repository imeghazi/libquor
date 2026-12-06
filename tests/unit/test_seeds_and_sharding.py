"""derive_run_seed and the by_instance_run sharding strategy."""

from types import SimpleNamespace

import pytest

from quantum_or_lib.experiments import derive_run_seed, sharding


def test_run_seed_is_stable_and_distinct():
    assert derive_run_seed(0, "inst", 3) == derive_run_seed(0, "inst", 3)
    seeds = {derive_run_seed(b, i, r) for b in (0, 1) for i in ("a", "b") for r in range(5)}
    assert len(seeds) == 20
    assert all(0 <= s < 2**32 for s in seeds)


def _items(n_instances=3, n_algos=2, n_runs=4):
    return [
        SimpleNamespace(instance_id=f"i{i}", algo=a, run_index=r)
        for i in range(n_instances)
        for a in range(n_algos)
        for r in range(n_runs)
    ]


@pytest.mark.parametrize("n_shards", [1, 5, 12])
def test_by_instance_run_partitions_pairs(n_shards):
    items = _items()
    shards = [sharding.by_instance_run(items, k, n_shards) for k in range(n_shards)]
    assert sorted(map(id, sum(shards, []))) == sorted(map(id, items))
    for shard in shards:
        assert shard
        pairs = {(it.instance_id, it.run_index) for it in shard}
        # every algorithm of a pair stays on the same shard
        assert len(shard) == 2 * len(pairs)


def test_by_instance_run_too_many_shards():
    with pytest.raises(ValueError):
        sharding.by_instance_run(_items(), 0, 13)
