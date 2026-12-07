"""
quantum_or_lib/experiments/sharding.py

Pure work-splitting strategies for distributing an Experiment's work items
across processes (e.g. SLURM array tasks), plus ShardContext, which reads
the shard identity from the environment. No execution or I/O logic here
— see Experiment.run() for execution and io.py for output naming.

Typical usage:

    from quantum_or_lib.experiments import Experiment, ShardContext, sharding

    shard = ShardContext.from_env()          # SLURM array vars, or 0/1 locally
    experiment = Experiment(..., run_tag=shard.run_tag)
    my_items = sharding.by_instance(
        experiment.all_work_items(), shard.shard_id, shard.n_shards
    )
    df = experiment.run(
        work_items=my_items, shard_id=shard.shard_id, n_shards=shard.n_shards
    )
"""

import os
from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True)
class ShardContext:
    """
    Identity of the current process within a sharded experiment.

    Args:
        shard_id: index of this shard, in [0, n_shards).
        n_shards: total number of shards.
        run_tag:  identifier shared by all shards (SLURM array job id, or a
                  timestamp when running locally).
    """

    shard_id: int = 0
    n_shards: int = 1
    run_tag: str = ""

    @classmethod
    def from_env(cls, run_tag: str | None = None) -> "ShardContext":
        """
        Build from SLURM array environment variables.

        Reads SLURM_ARRAY_TASK_ID, SLURM_ARRAY_TASK_COUNT and
        SLURM_ARRAY_JOB_ID; outside SLURM falls back to a single shard and a
        timestamp tag. An explicit run_tag (or the QOR_RUN_TAG environment
        variable) takes precedence over both.

        Args:
            run_tag: optional explicit tag.
        """
        tag = (
            run_tag
            or os.environ.get("QOR_RUN_TAG")
            or os.environ.get("SLURM_ARRAY_JOB_ID")
            or new_run_tag()
        )
        return cls(
            shard_id=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)),
            n_shards=int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1)),
            run_tag=tag,
        )


def new_run_tag() -> str:
    """
    A fresh run tag: the current time, to the second (e.g. "20261204-153012").

    Generate it once per submission and share it with every shard and grid
    point (e.g. via QOR_RUN_TAG), so they all write under the same
    {output_dir}/{run_tag}/ folder.
    """
    return datetime.now().strftime("%Y%m%d-%H%M%S")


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
        items:    full work item list (Experiment.all_work_items()).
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
        items:    full work item list (Experiment.all_work_items()).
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


def by_item(items: list, shard_id: int, n_shards: int) -> list:
    """
    One shard per work item, i.e. per (instance, algorithm, run index): with
    n_shards = len(items) each SLURM task runs a single run of a single
    algorithm, the shortest tasks possible. Items are distributed
    round-robin, so any n_shards up to len(items) works.

    Paired comparisons are spread over several tasks but stay paired: the
    Experiment.run_seed-derived seed depends on (instance, run index) only,
    not on the algorithm. Per-instance setup (an ILP/exact optimum) is
    recomputed by every shard of the instance; prefer a known optimum.

    Args:
        items:    full work item list (Experiment.all_work_items()).
        shard_id: index of this shard, in [0, n_shards).
        n_shards: total number of shards.

    Returns:
        The subset of items belonging to this shard. Never empty.

    Raises:
        ValueError: if shard_id is not in [0, n_shards), or n_shards exceeds
                    the number of work items.
    """
    if not (0 <= shard_id < n_shards):
        raise ValueError(f"shard_id must be in [0, {n_shards}), got {shard_id}.")
    if n_shards > len(items):
        raise ValueError(
            f"n_shards ({n_shards}) exceeds the number of work items "
            f"({len(items)}). Some shards would receive no work."
        )
    return items[shard_id::n_shards]


def by_instance_run(items: list, shard_id: int, n_shards: int) -> list:
    """
    One shard per (instance, run index) pair, with every algorithm of that
    pair: with n_shards = instances x runs, each SLURM task runs a single
    seed of a single instance. Pairs are distributed round-robin, so any
    n_shards up to the number of pairs works.

    Paired comparisons stay on one task (same instance, same run index,
    hence the same Experiment.run_seed-derived seed). Per-instance setup
    (an ILP/exact optimum) is recomputed by every shard of the instance;
    prefer a known optimum (opt file, table) with this strategy.

    Args:
        items:    full work item list (Experiment.all_work_items()).
        shard_id: index of this shard, in [0, n_shards).
        n_shards: total number of shards.

    Returns:
        The subset of items belonging to this shard. Never empty.

    Raises:
        ValueError: if shard_id is not in [0, n_shards), or n_shards exceeds
                    the number of (instance, run) pairs.
    """
    if not (0 <= shard_id < n_shards):
        raise ValueError(f"shard_id must be in [0, {n_shards}), got {shard_id}.")
    pairs = list(dict.fromkeys((item.instance_id, item.run_index) for item in items))
    if n_shards > len(pairs):
        raise ValueError(
            f"n_shards ({n_shards}) exceeds the number of (instance, run) pairs "
            f"({len(pairs)}). Some shards would receive no work."
        )
    mine = set(pairs[shard_id::n_shards])
    return [item for item in items if (item.instance_id, item.run_index) in mine]
