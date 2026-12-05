"""
quantum_or_lib/experiments/computations.py

Extra computations attached to an Experiment.

A computation is *any callable* taking a single ComputationContext. The
Experiment calls it once per shard (after ILP ground truth, before the run
loop) and persists whatever it returns. Nothing here knows what the
computation does - it may need packages the lib never imports.

    def my_computation(ctx: ComputationContext):
        rows = []
        for instance_id, instance in ctx.instances.items():
            rows.append({"instance_id": instance_id, "value": ...})
        return rows                      # -> my_name-{i}_of_{n}.{fmt}

    Experiment(..., computations={"my_name": my_computation})

Return value handling:
    pl.DataFrame or list[dict] -> tabular file in the experiment's output
                                  format (mergeable across shards).
    None                       -> nothing written (the callable may have
                                  written its own files into ctx.exp_dir).
    anything else              -> {name}-{i}_of_{n}.result.json

A computation that raises never stops the experiment: the traceback is
written to {name}-{i}_of_{n}.error.txt and the run loop continues.
"""

import functools
import json
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field

import polars as pl
from tqdm import tqdm

from quantum_or_lib.io import OutputFormat, build_path, write_frame


@dataclass(frozen=True)
class ComputationContext:
    """
    Everything a computation may need about the shard it runs on.

    Args:
        work_items:      this shard's WorkItem list.
        instances:       {instance_id: instance} for the distinct instances
                         present in work_items.
        exp_dir:         experiment folder (all outputs live here).
        run_tag:         identifier shared by every shard of the experiment.
        experiment_name: experiment label.
        shard_id:        index of this shard, in [0, n_shards).
        n_shards:        total number of shards.
        output_format:   the experiment's tabular output format.
        optimal_costs:   {instance_id: optimal cost or None}, if computed.
    """

    work_items: list
    instances: dict
    exp_dir: str
    run_tag: str
    experiment_name: str
    shard_id: int
    n_shards: int
    output_format: OutputFormat
    optimal_costs: dict = field(default_factory=dict)

    def path(self, name: str, ext: str) -> str:
        """Canonical shard file path for an artifact `name` with extension `ext`."""
        return build_path(
            self.exp_dir,
            self.run_tag,
            self.experiment_name,
            ext,
            kind=name,
            shard_id=self.shard_id,
            n_shards=self.n_shards,
            include_id=False,
        )


def to_safe(value):
    """
    Reduce an arbitrary value to a YAML/JSON-serializable, stable form.

    Scalars pass through; dicts/lists/tuples are reduced recursively;
    objects exposing config_repr() use it; callables reduce to "<name>";
    anything else reduces to its class name, so this never raises.

    Args:
        value: any value.

    Returns:
        A structure made only of None/bool/int/float/str/list/dict.
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(k): to_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_safe(v) for v in value]
    if hasattr(value, "config_repr"):
        return to_safe(value.config_repr())
    if callable(value) and hasattr(value, "__name__"):
        return f"<{value.__name__}>"
    return value.__class__.__name__


def describe_callable(fn: Callable) -> dict | str:
    """
    YAML/JSON-safe description of a computation callable for metadata.

    functools.partial objects are unwrapped so their bound arguments are
    recorded (reduced with to_safe).

    Args:
        fn: the computation callable.

    Returns:
        {"callable": "module.qualname", ["args": [...]], ["kwargs": {...}]}.
    """
    if isinstance(fn, functools.partial):
        desc = describe_callable(fn.func)
        if isinstance(desc, dict):
            desc = dict(desc)
            if fn.args:
                desc["args"] = to_safe(fn.args)
            if fn.keywords:
                desc["kwargs"] = to_safe(fn.keywords)
        return desc
    name = getattr(fn, "__qualname__", None) or fn.__class__.__name__
    return {"callable": f"{getattr(fn, '__module__', '?')}.{name}"}


def run_computation(name: str, fn: Callable, ctx: ComputationContext) -> str | None:
    """
    Call one computation and persist its result.

    Args:
        name: computation name (used as the file `kind`).
        fn:   callable(ctx).
        ctx:  shard context.

    Returns:
        The path written (result or error file), or None if nothing was written.
    """
    try:
        result = fn(ctx)
    except Exception:
        path = ctx.path(name, "error.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write(traceback.format_exc())
        tqdm.write(
            f"  Warning: computation '{name}' failed - traceback in {path}. Continuing."
        )
        return path

    if result is None:
        return None

    if isinstance(result, list) and all(isinstance(r, dict) for r in result):
        result = pl.DataFrame(result)

    if isinstance(result, pl.DataFrame):
        path = ctx.path(name, ctx.output_format)
        nested = [
            c for c, dt in result.schema.items() if isinstance(dt, (pl.List, pl.Struct))
        ]
        write_frame(result, path, ctx.output_format, nested_columns=nested)
        return path

    path = ctx.path(name, "result.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=str)
    return path
