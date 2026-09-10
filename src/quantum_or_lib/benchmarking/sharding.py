"""
quantum_or_lib/benchmarking/sharding.py

Pure work-splitting strategies for distributing a Benchmark's work items
across processes (e.g. SLURM array tasks). No execution or I/O logic here
— see Benchmark.run() for execution and io.py for output naming.

Typical usage:

    from quantum_or_lib.benchmarking import Benchmark, sharding

    benchmark = Benchmark(algorithms=[...], runner=runner, problems=problems, ...)
    all_items = benchmark.all_work_items()

    shard_id, n_shards = SLURM_ARRAY_TASK_ID, SLURM_ARRAY_TASK_COUNT
    my_items = sharding.by_instance(all_items, shard_id, n_shards)

    df = benchmark.run(work_items=my_items, shard_id=shard_id, n_shards=n_shards)
"""


def by_instance(items: list, shard_id: int, n_shards: int) -> list:
    """
    Default strategy: splits work items by whole instance_id, not by
    individual run. Each shard gets every run of a contiguous-in-selection
    subset of instances — never a partial slice of a single instance's runs.

    Instances are distributed round-robin (instance_ids[shard_id::n_shards]),
    so shard sizes differ by at most one instance even when n_instances is
    not a multiple of n_shards, and no instance is ever lost or duplicated.

    Keeping an instance whole on one shard also means any per-instance
    setup cost (e.g. ILP ground truth) is computed exactly once in total
    across all shards, never once per shard.

    Args:
        items:    full work item list (Benchmark.all_work_items()).
        shard_id: index of this shard, in [0, n_shards).
        n_shards: total number of shards.

    Returns:
        The subset of items belonging to this shard. Never empty.

    Raises:
        ValueError: if shard_id is not in [0, n_shards).
        ValueError: if n_shards exceeds the number of distinct instances —
                   some shards would receive no work at all, which usually
                   means a wasted SLURM array task and a shard output file
                   that will never be written (merge_shards would then fail
                   loudly looking for it, but better to fail here, before
                   any jobs are submitted).
    """
    if not (0 <= shard_id < n_shards):
        raise ValueError(f"shard_id must be in [0, {n_shards}), got {shard_id}.")

    instance_ids = list(dict.fromkeys(item.instance_id for item in items))

    if n_shards > len(instance_ids):
        raise ValueError(
            f"n_shards ({n_shards}) exceeds the number of distinct instances "
            f"({len(instance_ids)}). Some shards would receive no work. "
            f"Use n_shards <= {len(instance_ids)}, or switch to "
            f"sharding.round_robin if you specifically want to split "
            f"individual runs instead of whole instances."
        )

    shard_instances = set(instance_ids[shard_id::n_shards])
    return [item for item in items if item.instance_id in shard_instances]


def round_robin(items: list, shard_id: int, n_shards: int) -> list:
    """
    Alternative strategy: items[shard_id::n_shards], interleaved by
    individual run rather than kept whole by instance.

    Unlike by_instance, this can scatter a single instance's runs across
    every shard, which recomputes any per-instance setup cost (e.g. ILP)
    once per shard that touches that instance rather than once overall.
    Prefer by_instance unless a single instance's runs are so much slower
    than the rest that by_instance would badly unbalance shard runtimes.

    Args:
        items:    full work item list (Benchmark.all_work_items()).
        shard_id: index of this shard, in [0, n_shards).
        n_shards: total number of shards.

    Returns:
        The subset of items belonging to this shard. May be empty if
        n_shards exceeds len(items).

    Raises:
        ValueError: if shard_id is not in [0, n_shards).
    """
    if not (0 <= shard_id < n_shards):
        raise ValueError(f"shard_id must be in [0, {n_shards}), got {shard_id}.")
    return items[shard_id::n_shards]
