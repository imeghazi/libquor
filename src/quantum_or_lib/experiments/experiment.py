"""
quantum_or_lib/experiments/experiment.py

Experiment class - orchestrates algorithm runs across problem instances,
runs attached computations, and writes raw result records to disk.

Design principles:
    - Raw data only. No derived metrics, no stats. That is the caller's
      responsibility once they have the returned DataFrame.
    - Live JSONL backup: each run appended immediately so no data is lost
      on crash (see quantum_or_lib.io.append_jsonl / recover_from_jsonl).
    - Optional ILP ground truth run once per instance.
    - Optional extra computations: named callables run once per shard with a
      ComputationContext; their results are persisted next to the runs
      (see quantum_or_lib.experiments.computations).
    - Supports single instance, instance list, or factory-generated instances.
    - No built-in notion of sharding: Experiment.run() executes exactly the
      work items it is given (or everything, if none are given). Splitting
      work across processes (e.g. SLURM array tasks) is handled entirely
      outside this class — see quantum_or_lib.experiments.sharding.

Usage:

    from quantum_or_lib.experiments import Experiment, AlgorithmConfig, MetricsConfig
    from quantum_or_lib.algorithms import QAOA
    from quantum_or_lib.runners import AerRunner

    experiment = Experiment(
        algorithms=[AlgorithmConfig(cls=QAOA, run_kwargs=dict(p=1, num_shots=100))],
        runner=AerRunner(),
        problem=my_problem,
        n_runs_per_instance=20,
        optimum="ilp",                 # ground truth: "ilp", "exact" or None
        metrics=MetricsConfig(energy_history=True),
        computations={"my_analysis": my_analysis},   # callable(ctx) -> frame/rows/None
        output_dir="./results/",
    )
    results_df = experiment.run()

    # Sharded, e.g. from a SLURM array task:
    from quantum_or_lib.experiments import ShardContext, sharding

    shard = ShardContext.from_env()
    my_items = sharding.by_instance(
        experiment.all_work_items(), shard.shard_id, shard.n_shards
    )
    results_df = experiment.run(
        work_items=my_items, shard_id=shard.shard_id, n_shards=shard.n_shards
    )
"""

import dataclasses
import hashlib
import os
import random
import platform
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import polars as pl
import yaml
from tqdm import tqdm

from quantum_or_lib.experiments.computations import (
    ComputationContext,
    describe_callable,
    run_computation,
    to_safe,
)
from quantum_or_lib.experiments.records import RUNS, build_record, write_runs
from quantum_or_lib.io import append_jsonl, build_path, experiment_dir, experiment_label
from quantum_or_lib.io.frames import unique_tmp_path
from quantum_or_lib.experiments.config import (
    AlgorithmConfig,
    MetricsConfig,
    OutputFormat,
    assign_labels,
)
from quantum_or_lib.core.output import OutputLevel


# ---------------------------------------------------------------------------
# Metadata manifest helpers (see Experiment.to_metadata / write_metadata).
# Each helper is defensive: the goal is that building the manifest never
# raises, so an experiment can always record what it was about to do.
# ---------------------------------------------------------------------------


def _callable_meta(value):
    """
    Reduced descriptor for a factory callable (name + module), or None.
    """
    if value is None:
        return None
    if callable(value) and hasattr(value, "__name__"):
        return {"name": value.__name__, "module": getattr(value, "__module__", None)}
    return value.__class__.__name__


def _runner_meta(runner):
    """
    Reduced, JSON-safe descriptor of a runner: its class and, when available,
    its config_repr() payload (the same stable form used for config hashing).
    """
    if runner is None:
        return None
    meta = {"class": runner.__class__.__name__, "module": runner.__class__.__module__}
    if hasattr(runner, "config_repr"):
        meta["config"] = to_safe(runner.config_repr())
    return meta


def _dataclass_asdict(obj):
    """dataclass -> dict, falling back to vars() so it never raises."""
    try:
        return dataclasses.asdict(obj)
    except Exception:
        return {k: to_safe(v) for k, v in vars(obj).items()}


def _lib_version():
    """The installed quantum-or-lib version, or None if unavailable."""
    try:
        import importlib.metadata as _md

        return _md.version("quantum-or-lib")
    except Exception:
        try:
            import quantum_or_lib

            return getattr(quantum_or_lib, "__version__", None)
        except Exception:
            return None


def _lib_commit():
    """
    Best-effort git commit of this lib's own source tree, else None.

    The git lookup is constrained to the lib's package directory so that, when
    the lib is used from source, the commit recorded is the lib's (not the
    caller's repo's). Returns None for installed (site-packages) copies.
    """
    import shutil
    import subprocess

    if not shutil.which("git"):
        return None
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        pass
    return None


def _pkg_versions():
    """Versions of the packages the experiment output path depends on."""
    import importlib.metadata as _md

    out = {}
    for name in ("polars", "numpy", "tqdm", "pyyaml"):
        try:
            out[name] = _md.version(name)
        except Exception:
            out[name] = None
    return out


MANIFEST_SUFFIX = ".yaml"


def manifest_path(exp_dir) -> str:
    """Manifest of an experiment folder: <folder name>.yaml inside it."""
    exp_dir = os.path.normpath(str(exp_dir))
    return os.path.join(exp_dir, os.path.basename(exp_dir) + MANIFEST_SUFFIX)


def find_manifest(exp_dir) -> str | None:
    """The manifest of an experiment folder (legacy metadata.yaml too), or None."""
    for path in (manifest_path(exp_dir), os.path.join(str(exp_dir), "metadata.yaml")):
        if os.path.isfile(path):
            return path
    return None


@dataclass(frozen=True)
class WorkItem:
    """
    A single (instance, algorithm, run index) unit of work.

    Args:
        instance:      problem instance.
        instance_id:   string identifier for the instance.
        algo_config:   algorithm configuration to run.
        run_index:     index of this run within the instance/algorithm pair.
    """

    instance: object
    instance_id: str
    algo_config: AlgorithmConfig
    run_index: int



def derive_run_seed(base: int, instance_id: str, run_index: int) -> int:
    """
    Seed of one run: a 32-bit hash of (base, instance_id, run_index), stable
    across processes and machines (unlike hash()). It does not depend on the
    algorithm, so paired methods see the same random numbers.
    """
    digest = hashlib.sha256(f"{base}|{instance_id}|{run_index}".encode()).digest()
    return int.from_bytes(digest[:4], "little")


def _with_seed(extra: dict | None, seed: int | None) -> dict | None:
    """The algorithm's extra dict, plus run_seed when the run was seeded."""
    if seed is None:
        return extra or None
    return {**(extra or {}), "run_seed": seed}


class Experiment:
    """
    Orchestrates experiment runs across algorithms and problem instances.

    Instance sources (mutually exclusive, use one):
        problem:         single problem instance.
        problems:        list of problem instances (e.g. from from_directory()).
        problem_factory: callable(seed) -> problem, used with n_instances.
        instance_params: list of dicts passed to problem_factory as kwargs.
    """

    def __init__(
        self,
        algorithms: list[AlgorithmConfig],
        runner,
        problem=None,
        problems: list | None = None,
        problem_factory: Callable | None = None,
        instance_params: list | None = None,
        n_instances: int = 1,
        n_runs_per_instance: int = 10,
        optimum: str | None = None,
        include_ilp: bool = False,
        run_seed: int | None = None,
        ilp_solver=None,
        metrics: MetricsConfig | None = None,
        computations: dict[str, Callable] | None = None,
        output_dir: str = "./results/",
        output_format: OutputFormat = OutputFormat.PARQUET,
        output_level: OutputLevel = OutputLevel.COMPACT,
        experiment_name: str = "",
        run_tag: str = "",
        name_params: dict | None = None,
    ):
        """
        Args:
            algorithms:           list of AlgorithmConfig instances to run.
            runner:               default runner (can be overridden per AlgorithmConfig).
            problem:              single problem instance.
            problems:             list of problem instances.
            problem_factory:      callable(**kwargs) -> problem instance.
            instance_params:      list of dicts passed to problem_factory.
                                  If None and problem_factory is set, uses
                                  [{"seed": i} for i in range(n_instances)].
            n_instances:          number of random instances to generate
                                  (used with problem_factory when instance_params is None).
            n_runs_per_instance:  number of times each algorithm runs per instance.
            optimum:              ground truth, once per instance, only if asked
                                  (it can be extremely long): "ilp" runs
                                  instance.solve_ilp(), "exact" runs
                                  instance.solve_exactly(). None computes
                                  nothing: the instance's `known_optimum`
                                  ({"cost": ...}, e.g. read from a file) is
                                  used if it has one, else no optimal cost.
            include_ilp:          deprecated alias of optimum="ilp".
            run_seed:             base seed. If set, the global numpy and
                                  `random` generators are seeded before each
                                  run with derive_run_seed(run_seed,
                                  instance_id, run_index), recorded in the
                                  run's extra.run_seed: runs are
                                  reproducible, and every algorithm sees the
                                  same seed on the same (instance, run).
                                  Runners with their own generator (Aer...)
                                  are not affected. None: no seeding.
            ilp_solver:           BaseILPSolver instance. Defaults to PyomoSolver.
            metrics:              MetricsConfig controlling what is stored.
            computations:         optional {name: callable(ComputationContext)}.
                                  Each is called once per shard before the
                                  run loop; its result is written next to the
                                  runs (see experiments.computations).
            output_dir:           directory where output files are written.
            output_format:        OutputFormat.PARQUET (default), .CSV, or .JSON.
            output_level:         controls experiment progress output.
            experiment_name:      readable prefix of the experiment folder name.
                                  The folder name itself is built from its
                                  parts by io.experiment_label: this prefix,
                                  the algorithm classes and name_params, e.g.
                                  "tsp_ifvqe_FVQE+IterativeFVQE_size8".
            run_tag:              identifier shared by all shards of the same
                                  experiment (e.g. a SLURM job id or a timestamp
                                  generated once by the submitting script).
                                  Used verbatim as `uid` in output file names
                                  (see quantum_or_lib.io.experiment_dir) — not generated here,
                                  since concurrent SLURM shards must all agree on
                                  the same value. Output goes to
                                  {output_dir}/{run_tag}/{folder name}/.
            name_params:          parameters that distinguish this experiment
                                  from its siblings (e.g. grid values), shown
                                  in the folder name as {key}{value}.

        Raises:
            ValueError: if no instance source is provided.
            ValueError: if more than one instance source is provided.
        """
        sources = sum(
            [
                problem is not None,
                problems is not None,
                problem_factory is not None,
            ]
        )
        if sources == 0:
            raise ValueError(
                "Provide exactly one instance source: problem, problems, or problem_factory."
            )
        if sources > 1:
            raise ValueError(
                "Provide only one instance source: problem, problems, or problem_factory."
            )

        self.algorithms = algorithms
        assign_labels(self.algorithms)
        self.runner = runner
        self.n_runs_per_instance = n_runs_per_instance
        if optimum not in (None, "exact", "ilp"):
            raise ValueError(f"optimum must be 'exact', 'ilp' or None, got {optimum!r}.")
        self.optimum = optimum or ("ilp" if include_ilp else None)
        self.ilp_solver = ilp_solver
        self.run_seed = run_seed
        self.metrics = metrics or MetricsConfig()
        self.computations = dict(computations or {})
        self.output_dir = output_dir
        self.output_format = output_format
        self.output_level = output_level
        self.name_params = dict(name_params or {})
        self.experiment_name = experiment_label(
            experiment_name, self.algorithms, self.name_params
        )
        self.run_tag = run_tag
        self._problem_factory = problem_factory

        if problem is not None:
            self._instance_source = "problem"
            self._instance_params = None
            self._instances = [problem]
        elif problems is not None:
            self._instance_source = "problems"
            self._instance_params = None
            self._instances = problems
        else:
            self._instance_source = "problem_factory"
            self._instance_params = (
                instance_params or [{"seed": i} for i in range(n_instances)]
            )
            try:
                problem_factory(**self._instance_params[0])
            except NotImplementedError:
                raise TypeError(
                    f"{problem_factory} does not support generate_instance()."
                )
            self._instances = [
                problem_factory(**p) for p in self._instance_params
            ]

        os.makedirs(output_dir, exist_ok=True)

        self._all_records: list[dict] = []
        self._output_path = ""
        self._jsonl_path = ""

    # ------------------------------------------------------------------
    # Work item construction
    # ------------------------------------------------------------------

    def all_work_items(self) -> list[WorkItem]:
        """
        Builds the full, unsharded list of work items for this experiment.

        Order is deterministic (instance, then algorithm, then run index),
        which sharding strategies (see quantum_or_lib.experiments.sharding)
        rely on for reproducible splits across processes.

        Returns:
            List of WorkItem covering every (instance, algorithm, run) triple.
        """
        items = []
        for instance in self._instances:
            for algo_config in self.algorithms:
                for run_index in range(self.n_runs_per_instance):
                    items.append(
                        WorkItem(
                            instance=instance,
                            instance_id=instance.instance_id,
                            algo_config=algo_config,
                            run_index=run_index,
                        )
                    )
        return items

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self,
        work_items: list[WorkItem] | None = None,
        shard_id: int = 0,
        n_shards: int = 1,
    ) -> pl.DataFrame:
        """
        Executes work items and writes the results to disk.

        This method has no built-in sharding logic: it just runs whatever
        work_items it is given. shard_id/n_shards are used only for output
        file naming (see quantum_or_lib.io.build_path) — pass the same values
        you used to produce work_items via a sharding.* strategy, so the
        output file this shard writes matches what the merge helpers
        (experiments.merge) will later look for.

        Args:
            work_items: items to run. If None, runs the full unsharded plan
                       (all_work_items()) — the default, single-process
                       behavior.
            shard_id:   index of this shard, in [0, n_shards). Only affects
                       the output file name. Defaults to 0.
            n_shards:   total number of shards. Only affects the output file
                       name. Defaults to 1 (a single "0_out_of_1" file).

        Returns:
            Polars DataFrame containing the run records produced by this call.

        Raises:
            ValueError: if shard_id is not in [0, n_shards).
        """
        if not (0 <= shard_id < n_shards):
            raise ValueError(f"shard_id must be in [0, {n_shards}), got {shard_id}.")

        items = work_items if work_items is not None else self.all_work_items()

        exp_dir = experiment_dir(
            self.output_dir, self.run_tag, self.experiment_name
        )
        os.makedirs(exp_dir, exist_ok=True)
        self._output_path = build_path(
            exp_dir,
            self.run_tag,
            self.experiment_name,
            self.output_format,
            kind=RUNS,
            shard_id=shard_id,
            n_shards=n_shards,
            include_id=False,
        )
        self._jsonl_path = build_path(
            exp_dir,
            self.run_tag,
            self.experiment_name,
            "jsonl",
            kind=RUNS,
            shard_id=shard_id,
            n_shards=n_shards,
            include_id=False,
        )
        # Record the experiment manifest. Skip if a launching script already
        # wrote a richer one (e.g. carrying the CLI args / sweep).
        self.write_metadata()

        optimal_costs = self._resolve_optimal_costs(items)

        self._print_run_header(items, shard_id, n_shards)

        self._run_computations(items, exp_dir, shard_id, n_shards, optimal_costs)

        run_bar = tqdm(
            items,
            desc="  Experiment",
            unit="run",
            bar_format="{l_bar}{bar}| {n}/{total} runs [{elapsed}<{remaining}]",
        )
        n_failed = 0
        for item in run_bar:
            try:
                record = self._run_once(
                    item=item,
                    optimal_cost=optimal_costs.get(item.instance_id),
                    show_debug=self.output_level == OutputLevel.DEBUG,
                )
            except Exception as e:
                n_failed += 1
                tqdm.write(
                    f"  Warning: run failed - {item.algo_config.name} | "
                    f"instance={item.instance_id} | run={item.run_index} | "
                    f"{type(e).__name__}: {e}. Recording as failed, continuing."
                )
                record = self._build_failure_record(item, e)

            self._all_records.append(record)
            append_jsonl(record, self._jsonl_path)
            run_bar.set_postfix(
                best=f"{record['final_best_cost']:.4f}", failed=n_failed
            )
            if self.output_level != OutputLevel.COMPACT:
                tqdm.write(
                    f"    {item.algo_config.name} | instance={item.instance_id} | "
                    f"run={item.run_index} | cost={record['final_best_cost']:.4f} | "
                    f"time={record['time_to_solution']:.2f}s"
                )

        df = write_runs(
            self._all_records, self._output_path, fmt=self.output_format
        )

        if os.path.exists(self._jsonl_path):
            os.remove(self._jsonl_path)

        self._print_run_footer(df, n_failed)

        return df

    # ------------------------------------------------------------------
    # Experiment metadata (reproducibility manifest)
    # ------------------------------------------------------------------

    def to_metadata(self, extra: dict | None = None) -> dict:
        """
        Build the experiment manifest as a YAML/JSON-serializable dict.

        The manifest records everything needed to reproduce the experiment:
        the lib/environment, the experiment plan, the runner, the instance
        source, the algorithm configs, the attached computations, plus any
        caller-supplied ``extra`` (typically the resolved experiment spec).

        Args:
            extra: optional dict stored (reduced to safe values) under "extra".

        Returns:
            A YAML/JSON-serializable dict.
        """
        return {
            "schema_version": 2,
            "timestamp": datetime.now().isoformat(),
            "lib": {
                "name": "quantum-or-lib",
                "version": _lib_version(),
                "commit": _lib_commit(),
            },
            "experiment_name": self.experiment_name,
            "name_params": to_safe(self.name_params),
            "run_tag": self.run_tag,
            "experiment": {
                "output_dir": self.output_dir,
                "output_format": getattr(
                    self.output_format, "value", self.output_format
                ),
                "output_level": getattr(
                    self.output_level, "value", self.output_level
                ),
                "n_runs_per_instance": self.n_runs_per_instance,
                "optimum": self.optimum,
                "run_seed": self.run_seed,
                "metrics": _dataclass_asdict(self.metrics),
            },
            "runner": _runner_meta(self.runner),
            "instances": {
                "source": self._instance_source,
                "count": len(self._instances),
                "instance_params": to_safe(self._instance_params),
                "problem_factory": _callable_meta(self._problem_factory),
            },
            # Keyed by label: the `algorithm` column of the runs.
            "algorithms": {
                ac.name: {
                    "config_id": ac.config_id,
                    "tags": dict(ac.tags),
                    "class": ac.cls.__name__,
                    "module": ac.cls.__module__,
                    "init_kwargs": to_safe(ac.init_kwargs),
                    "run_kwargs": to_safe(ac.run_kwargs),
                    "runner": _runner_meta(ac.runner or self.runner),
                }
                for ac in self.algorithms
            },
            "computations": {
                name: describe_callable(fn) for name, fn in self.computations.items()
            },
            "environment": {
                "python": platform.python_version(),
                "packages": _pkg_versions(),
            },
            "extra": to_safe(extra) if extra else {},
        }

    def write_metadata(self, extra: dict | None = None, overwrite: bool = False) -> str:
        """
        Write the manifest <experiment folder name>.yaml into the experiment
        sub-folder (see manifest_path).

        This is the reproducibility manifest for the experiment. It is normally
        written once by the launcher (with ``extra`` carrying the resolved
        spec) before run(); Experiment.run() also calls it as a fallback
        and skips when the file already exists, so a richer script-provided
        manifest is preserved.

        Args:
            extra: optional dict stored under the "extra" key.
            overwrite: when True, replace an existing manifest.

        Returns:
            The manifest path.
        """
        exp_dir = experiment_dir(
            self.output_dir, self.run_tag, self.experiment_name
        )
        os.makedirs(exp_dir, exist_ok=True)
        path = manifest_path(exp_dir)
        if os.path.exists(path) and not overwrite:
            return path
        # Every SLURM task of the experiment gets here at about the same
        # time: each writes its own temporary file (a shared one made the
        # others' os.replace fail). The manifests are identical; the last
        # replace wins.
        tmp = unique_tmp_path(path)
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                yaml.safe_dump(
                    self.to_metadata(extra=extra), f, sort_keys=False, allow_unicode=True
                )
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
        return path

    # ------------------------------------------------------------------
    # Attached computations
    # ------------------------------------------------------------------

    def _run_computations(
        self,
        work_items: list[WorkItem],
        exp_dir: str,
        shard_id: int,
        n_shards: int,
        optimal_costs: dict,
    ) -> dict[str, str | None]:
        """
        Calls every attached computation once for this shard and persists
        its result (see experiments.computations.run_computation).

        Returns:
            {name: path written, or None}.
        """
        if not self.computations:
            return {}
        instances = {}
        for item in work_items:
            instances.setdefault(item.instance_id, item.instance)
        ctx = ComputationContext(
            work_items=work_items,
            instances=instances,
            exp_dir=exp_dir,
            run_tag=self.run_tag,
            experiment_name=self.experiment_name,
            shard_id=shard_id,
            n_shards=n_shards,
            output_format=self.output_format,
            optimal_costs=dict(optimal_costs),
        )
        written = {}
        for name, fn in self.computations.items():
            print(f"  [computation] {name} on {len(instances)} instance(s)...")
            written[name] = run_computation(name, fn, ctx)
            if written[name]:
                print(f"  [computation] {name} -> {written[name]}")
        return written

    # ------------------------------------------------------------------
    # Instance-level setup (ILP ground truth)
    # ------------------------------------------------------------------

    def _resolve_optimal_costs(
        self, work_items: list[WorkItem]
    ) -> dict[str, float | None]:
        """
        Optimal cost once per distinct instance present in the given work
        items: computed with self.optimum ("ilp" / "exact"), or else the
        instance's known_optimum, or else None.

        Args:
            work_items: work items about to be run.

        Returns:
            Mapping of instance_id -> optimal cost (or None if not requested
            or ILP failed).
        """
        if not self.metrics.optimal_cost:
            return {}

        seen_instances = {}
        for item in work_items:
            seen_instances.setdefault(item.instance_id, item.instance)

        show_verbose = self.output_level != OutputLevel.COMPACT
        optimal_costs = {}
        for instance_id, instance in seen_instances.items():
            if self.optimum == "ilp":
                optimal_costs[instance_id] = self._run_ilp(instance, show_verbose)
            elif self.optimum == "exact":
                optimal_costs[instance_id] = instance.solve_exactly()["cost"]
            else:
                known = getattr(instance, "known_optimum", None)
                optimal_costs[instance_id] = known["cost"] if known else None
        return optimal_costs

    # ------------------------------------------------------------------
    # Run execution
    # ------------------------------------------------------------------

    def _run_once(
        self,
        item: WorkItem,
        optimal_cost: float | None,
        show_debug: bool,
    ) -> dict:
        """
        Runs a single algorithm on a single instance and returns a run record.

        Circuit execution counts come directly from the algorithm's result
        (histories["n_circuit_executions_history"]), which every
        VariationalAlgorithm populates generically regardless of optimizer
        or gradient estimator used. No runner wrapping is needed here.

        Args:
            item:         work item describing the instance/algorithm/run index.
            optimal_cost: ILP ground truth cost for this instance, or None.
            show_debug:   whether to print debug info.

        Returns:
            Run record dict matching records.RUNS_SCHEMA.
        """
        algo_config = item.algo_config
        runner = algo_config.runner or self.runner

        problem = (
            algo_config.problem_wrapper(item.instance)
            if algo_config.problem_wrapper is not None
            else item.instance
        )
        algorithm = algo_config.cls(
            problem=problem,
            runner=runner,
            **algo_config.init_kwargs,
        )
        # Counts of every iteration are only kept in memory if they are saved.
        if hasattr(algorithm, "record_counts_history"):
            algorithm.record_counts_history = self.metrics.counts_history

        import time

        seed = None
        if self.run_seed is not None:
            seed = derive_run_seed(self.run_seed, item.instance_id, item.run_index)
            np.random.seed(seed)
            random.seed(seed)

        start = time.time()
        result = algorithm.run(
            **algo_config.run_kwargs,
            output_level=OutputLevel.SILENT,
        )
        elapsed = time.time() - start

        histories = result.histories or {}
        num_exec_history = histories.get("n_circuit_executions_history")
        num_circuit_executions = sum(num_exec_history) if num_exec_history else None

        if show_debug:
            tqdm.write(
                f"      circuit_executions={num_circuit_executions}  "
                f"energy_iters={len(histories.get('energy_history', []))}"
            )

        return build_record(
            algorithm=algo_config.name,
            problem_size=problem.num_decision_variables,
            num_qubits=problem.num_qubits,
            instance_id=item.instance_id,
            run_index=item.run_index,
            final_best_cost=result.final_best_cost,
            final_best_bitstring=result.final_best_bitstring,
            time_to_solution=elapsed,
            num_circuit_executions=num_circuit_executions
            if self.metrics.num_circuit_executions
            else None,
            optimal_cost=optimal_cost if self.metrics.optimal_cost else None,
            histories=self._filter_histories(histories),
            final_params=list(result.final_params)
            if self.metrics.final_params and result.final_params is not None
            else None,
            final_counts=result.final_counts if self.metrics.final_counts else None,
            extra=_with_seed(getattr(result, "extra", None), seed),
        )

    def _build_failure_record(self, item: WorkItem, error: Exception) -> dict:
        """
        Builds a placeholder record for a run that raised, so a failed run
        still occupies a row in the output (matching len(items)) instead of
        being silently dropped.

        `final_best_cost` is NaN rather than None/0.0 so a careless mean()
        over the column loudly propagates NaN instead of quietly treating
        a failure as a cost of 0. `extra.error` carries the exception type
        and message for downstream filtering (`extra` is Utf8-JSON per
        records.RUNS_SCHEMA, so this stays a string like every other extra
        payload). Fields that require having actually run the algorithm
        (num_qubits, histories, final_params, final_counts, circuit
        executions...) are left null since they were never produced.

        Args:
            item:  the work item that failed.
            error: the exception raised by _run_once.

        Returns:
            Run record dict matching records.RUNS_SCHEMA, with
            final_best_cost=NaN and extra={"error": "..."}.
        """
        algo_config = item.algo_config
        return build_record(
            algorithm=algo_config.name,
            problem_size=getattr(item.instance, "num_decision_variables", 0) or 0,
            num_qubits=0,
            instance_id=item.instance_id,
            run_index=item.run_index,
            final_best_cost=float("nan"),
            final_best_bitstring="",
            time_to_solution=0.0,
            num_circuit_executions=None,
            optimal_cost=None,
            histories=None,
            final_params=None,
            final_counts=None,
            extra={"error": f"{type(error).__name__}: {error}"},
        )

    def _filter_histories(self, histories: dict) -> dict | None:
        """
        Keeps only the history keys enabled by MetricsConfig, plus
        n_circuit_executions_history which is always kept (needed to
        derive n_circuit_executions and cheap to store).

        Args:
            histories: raw histories dict from the algorithm's result.

        Returns:
            Filtered histories dict, or None if empty.
        """
        keep = {}
        if self.metrics.energy_history and "energy_history" in histories:
            keep["energy_history"] = histories["energy_history"]
        if self.metrics.best_cost_history and "best_cost_history" in histories:
            keep["best_cost_history"] = histories["best_cost_history"]
        if self.metrics.counts_history and "counts_history" in histories:
            keep["counts_history"] = histories["counts_history"]
        if "n_circuit_executions_history" in histories:
            keep["n_circuit_executions_history"] = histories[
                "n_circuit_executions_history"
            ]
        return keep or None

    def _run_ilp(self, instance, show_verbose: bool) -> float | None:
        """
        Runs the ILP solver on the instance and returns the optimal cost.

        Args:
            instance:     problem instance implementing ILPMixin.
            show_verbose: whether to print ILP output.

        Returns:
            Optimal cost as float, or None if the ILP solver fails.

        Raises:
            NotImplementedError: if the problem has no ILP model (ILPMixin).
        """
        if not hasattr(instance, "solve_ilp"):
            raise NotImplementedError(f"{type(instance).__name__} has no ILP model (ILPMixin).")
        try:
            from quantum_or_lib.classical_solvers.pyomo_solver import PyomoSolver

            solver = self.ilp_solver or PyomoSolver()
            result = instance.solve_ilp(
                solver=solver,
                output_level=OutputLevel.VERBOSE
                if show_verbose
                else OutputLevel.COMPACT,
            )
            return float(result["cost"])
        except NotImplementedError:
            raise
        except Exception as e:
            tqdm.write(f"  Warning: ILP failed - {e}. Continuing without ground truth.")
            return None

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def _print_run_header(
        self, work_items: list[WorkItem], shard_id: int, n_shards: int
    ):
        """Prints the pre-run summary of what this call will execute."""
        print(f"\n{'=' * 60}")
        print(f"  Experiment   : {self.experiment_name or '-'} [{self.run_tag or '-'}]")
        print(f"  Shard        : {shard_id + 1}/{n_shards}")
        print(f"  Instances    : {len(self._instances)}")
        print(f"  Algorithms   : {[a.name for a in self.algorithms]}")
        print(f"  Runs/inst    : {self.n_runs_per_instance}")
        if self.computations:
            print(f"  Computations : {list(self.computations)}")
        print(f"  Items to run : {len(work_items)}")
        print(f"  Output       : {self._output_path}")
        print(f"{'=' * 60}\n")

    def _print_run_footer(self, df: pl.DataFrame, n_failed: int = 0):
        """Prints the post-run summary of output files, record count, and failures."""
        print(f"\n{'=' * 60}")
        print("  Experiment complete.")
        print(f"  Total runs : {len(self._all_records)}")
        if n_failed:
            print(f"  Failed runs: {n_failed}  (see 'extra' column for error details)")
        print(f"  Output     : {self._output_path}")
        print(f"{'=' * 60}\n")
