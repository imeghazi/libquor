"""
quantum_or_lib/benchmarking/sweep.py

Generates lists of AlgorithmConfig from the cartesian product of named axes,
so that combinatorial experiments (encoding x ansatz x ...) do not require
one hand-written AlgorithmConfig block per combination.

Pure config generation — no I/O, no dependency on sharding or output format.
See io.py for merging sharded output files.
"""

import inspect
from collections.abc import Callable
from itertools import product
from typing import Any

from quantum_or_lib.benchmarking.config import AlgorithmConfig


def sweep(
    cls: Any,
    axes: dict[str, dict[str, Any]],
    problem_wrapper_factory: Callable[..., Callable] | None = None,
    base_init_kwargs: dict | None = None,
    base_run_kwargs: dict | None = None,
    name_template: str | None = None,
) -> list[AlgorithmConfig]:
    """
    Builds one AlgorithmConfig per combination in the cartesian product of axes.

    Args:
        cls: algorithm class (e.g. FVQE).
        axes: mapping of axis name -> {value name: value}. The cartesian
              product of all axes defines the set of generated configs.
              Values are routed either to run_kwargs or to the problem
              wrapper, depending on problem_wrapper_factory's signature.
        problem_wrapper_factory: callable(**axis_values) -> problem_wrapper.
              Only receives the axis values whose names match its own
              parameter names; remaining axis values go to run_kwargs.
        base_init_kwargs: kwargs shared by every generated config at init time.
        base_run_kwargs: kwargs shared by every generated config at run time.
        name_template: format string for the config name, e.g.
              "FVQE-{encoding}-{ansatz}". Defaults to "{cls}-" followed by
              the axis value names joined with "-".

    Returns:
        List of AlgorithmConfig, one per combination, in product() order.
    """
    axis_names = list(axes.keys())
    axis_value_names = [list(values.keys()) for values in axes.values()]

    wrapper_params = (
        set(inspect.signature(problem_wrapper_factory).parameters)
        if problem_wrapper_factory
        else set()
    )

    configs = []
    for combo in product(*axis_value_names):
        axis_value_labels = dict(zip(axis_names, combo))
        resolved = {
            axis: axes[axis][label] for axis, label in axis_value_labels.items()
        }

        name = (
            name_template.format(cls=cls.__name__, **axis_value_labels)
            if name_template
            else f"{cls.__name__}-" + "-".join(axis_value_labels.values())
        )

        init_kwargs = dict(base_init_kwargs or {})
        run_kwargs = dict(base_run_kwargs or {})
        wrapper = None

        if problem_wrapper_factory:
            wrapper_kwargs = {k: v for k, v in resolved.items() if k in wrapper_params}
            non_wrapper_kwargs = {
                k: v for k, v in resolved.items() if k not in wrapper_params
            }
            wrapper = problem_wrapper_factory(**wrapper_kwargs)
            run_kwargs.update(non_wrapper_kwargs)
        else:
            run_kwargs.update(resolved)

        run_kwargs = {k: v for k, v in run_kwargs.items() if v is not None}

        configs.append(
            AlgorithmConfig(
                cls=cls,
                name=name,
                problem_wrapper=wrapper,
                init_kwargs=init_kwargs,
                run_kwargs=run_kwargs,
            )
        )

    return configs
