"""
quantum_or_lib/benchmarking/benchmark.py

Benchmark class - orchestrates algorithm runs across problem instances and
writes raw result records to disk.

Design principles:
    - Raw data only. No derived metrics, no stats. That is the caller's
      responsibility once they have the returned DataFrame.
    - Live JSONL backup: each run appended immediately so no data is lost
      on crash (see io.append_jsonl / io.recover_from_jsonl).
    - Optional ILP ground truth run once per instance.
    - Supports single instance, instance list, or factory-generated instances.
    - No built-in notion of sharding: Benchmark.run() executes exactly the
      work items it is given (or everything, if none are given). Splitting
      work across processes (e.g. SLURM array tasks) is handled entirely
      outside this class — see quantum_or_lib.benchmarking.sharding.

Usage:

    from quantum_or_lib.benchmarking import Benchmark, AlgorithmConfig, MetricsConfig
    from quantum_or_lib.algorithms import Grover, QAOA
    from quantum_or_lib.runners import AerRunner

    runner = AerRunner()

    benchmark = Benchmark(
        algorithms=[
            AlgorithmConfig(
                cls=Grover,
                init_kwargs=dict(cost_fn=problem.cost, feasibility_fn=problem.is_feasible),
                run_kwargs=dict(initial_threshold=6, num_shots=100),
            ),
        ],
        runner=runner,
        problem=my_problem,
        n_runs_per_instance=20,
        include_ilp=True,
        metrics=MetricsConfig(energy_history=True, counts=False),
        output_dir="./experiments/",
    )
    results_df = benchmark.run()

    # Sharded, e.g. from a SLURM array task:
    from quantum_or_lib.benchmarking import sharding

    all_items = benchmark.all_work_items()
    my_items = sharding.by_instance(all_items, shard_id=SLURM_ARRAY_TASK_ID,
                                     n_shards=SLURM_ARRAY_TASK_COUNT)
    results_df = benchmark.run(
        work_items=my_items,
        shard_id=SLURM_ARRAY_TASK_ID,
        n_shards=SLURM_ARRAY_TASK_COUNT,
    )
"""

import os
from collections.abc import Callable
from dataclasses import dataclass

import polars as pl
from tqdm import tqdm

from quantum_or_lib.benchmarking import io
from quantum_or_lib.benchmarking._record import build_record
from quantum_or_lib.benchmarking.config import (
    AlgorithmConfig,
    MetricsConfig,
    OutputFormat,
)
from quantum_or_lib.core.output import OutputLevel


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


class Benchmark:
    """
    Orchestrates benchmark runs across algorithms and problem instances.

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
        include_ilp: bool = False,
        ilp_solver=None,
        metrics: MetricsConfig | None = None,
        output_dir: str = "./experiments/",
        output_format: OutputFormat = OutputFormat.PARQUET,
        output_level: OutputLevel = OutputLevel.COMPACT,
        experiment_name: str = "",
        run_tag: str = "",
    ):
        """
        Args:
            algorithms:           list of AlgorithmConfig instances to benchmark.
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
            include_ilp:          if True, runs ILP once per instance for ground truth.
            ilp_solver:           BaseILPSolver instance. Defaults to PuLPSolver.
            metrics:              MetricsConfig controlling what is stored.
            output_dir:           directory where output files are written.
            output_format:        OutputFormat.PARQUET (default), .CSV, or .JSON.
            output_level:         controls benchmark progress output.
            experiment_name:      optional name used in output files.
            run_tag:              identifier shared by all shards of the same
                                  experiment (e.g. a SLURM job id or a timestamp
                                  generated once by the submitting script).
                                  Used verbatim as `uid` in output file names
                                  (see io.build_output_path) — not generated here,
                                  since concurrent SLURM shards must all agree on
                                  the same value.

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
        self.runner = runner
        self.n_runs_per_instance = n_runs_per_instance
        self.include_ilp = include_ilp
        self.ilp_solver = ilp_solver
        self.metrics = metrics or MetricsConfig()
        self.output_dir = output_dir
        self.output_format = output_format
        self.output_level = output_level
        self.experiment_name = experiment_name
        self.run_tag = run_tag

        if problem is not None:
            self._instances = [problem]
        elif problems is not None:
            self._instances = problems
        else:
            try:
                params = instance_params or [{"seed": i} for i in range(n_instances)]
                problem_factory(**params[0])
            except NotImplementedError:
                raise TypeError(
                    f"{problem_factory} does not support generate_instance()."
                )
            self._instances = [problem_factory(**p) for p in params]

        os.makedirs(output_dir, exist_ok=True)

        self._run_id = 0
        self._all_records: list[dict] = []
        self._output_path = ""
        self._jsonl_path = ""

    # ------------------------------------------------------------------
    # Work item construction
    # ------------------------------------------------------------------

    def all_work_items(self) -> list[WorkItem]:
        """
        Builds the full, unsharded list of work items for this benchmark.

        Order is deterministic (instance, then algorithm, then run index),
        which sharding strategies (see quantum_or_lib.benchmarking.sharding)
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
        file naming (see io.build_output_path) — pass the same values you
        used to produce work_items via a sharding.* strategy, so the output
        file this shard writes matches what io.merge_shards() will later
        look for.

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

        self._output_path = io.build_path(
            self.output_dir,
            self.run_tag,
            self.experiment_name,
            self.output_format,
            kind="runs",
            shard_id=shard_id,
            n_shards=n_shards,
        )
        self._jsonl_path = io.build_path(
            self.output_dir,
            self.run_tag,
            self.experiment_name,
            "jsonl",
            kind="runs",
            shard_id=shard_id,
            n_shards=n_shards,
        )

        optimal_costs = self._resolve_optimal_costs(items)

        self._print_run_header(items, shard_id, n_shards)

        run_bar = tqdm(
            items,
            desc="  Benchmark",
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
            io.append_jsonl(record, self._jsonl_path)
            run_bar.set_postfix(
                best=f"{record['final_best_cost']:.4f}", failed=n_failed
            )
            if self.output_level != OutputLevel.COMPACT:
                tqdm.write(
                    f"    {item.algo_config.name} | instance={item.instance_id} | "
                    f"run={item.run_index} | cost={record['final_best_cost']:.4f} | "
                    f"time={record['time_to_solution']:.2f}s"
                )

        df = io.write_records(
            self._all_records, self._output_path, df_type="runs", fmt=self.output_format
        )

        if os.path.exists(self._jsonl_path):
            os.remove(self._jsonl_path)

        self._print_run_footer(df, n_failed)

        return df

    # ------------------------------------------------------------------
    # Instance-level setup (ILP ground truth)
    # ------------------------------------------------------------------

    def _resolve_optimal_costs(
        self, work_items: list[WorkItem]
    ) -> dict[str, float | None]:
        """
        Computes ILP/exact optimal cost once per distinct instance present
        in the given work items.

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
            if self.include_ilp:
                optimal_costs[instance_id] = self._run_ilp(instance, show_verbose)
            else:
                optimal_costs[instance_id] = instance.cost(instance.solve_exactly())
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
            Run record dict matching the schema in _record.py.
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

        import time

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

        self._run_id += 1
        global_run_id = f"{item.instance_id}-{algo_config.config_id}-{self._run_id}"

        return build_record(
            run_id=global_run_id,
            config_id=algo_config.config_id,
            algorithm=algo_config.name,
            runner=runner.__class__.__name__,
            problem_name=problem.name,
            problem_size=problem.num_decision_variables,
            num_qubits=problem.num_qubits,
            num_shots=algo_config.run_kwargs["num_shots"],
            instance_id=item.instance_id,
            run_index=item.run_index,
            final_best_cost=result.final_best_cost,
            final_best_bitstring=result.final_best_bitstring,
            time_to_solution=elapsed,
            num_max_eval=algo_config.run_kwargs.get("max_eval", None),
            num_circuit_executions=num_circuit_executions
            if self.metrics.num_circuit_executions
            else None,
            optimal_cost=optimal_cost if self.metrics.optimal_cost else None,
            histories=self._filter_histories(histories),
            final_params=list(result.final_params)
            if self.metrics.final_params and result.final_params is not None
            else None,
            final_counts=result.final_counts if self.metrics.final_counts else None,
            extra=result.extra if getattr(result, "extra", None) else None,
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
        _record.SCHEMA, so this stays a string like every other extra
        payload). Fields that require having actually run the algorithm
        (num_qubits, histories, final_params, final_counts, circuit
        executions...) are left null since they were never produced.

        Args:
            item:  the work item that failed.
            error: the exception raised by _run_once.

        Returns:
            Run record dict matching the schema in _record.py, with
            final_best_cost=NaN and extra={"error": "..."}.
        """
        algo_config = item.algo_config
        self._run_id += 1
        global_run_id = f"{item.instance_id}-{algo_config.config_id}-{self._run_id}"

        return build_record(
            run_id=global_run_id,
            config_id=algo_config.config_id,
            algorithm=algo_config.name,
            runner=(algo_config.runner or self.runner).__class__.__name__,
            problem_name=getattr(item.instance, "name", item.instance_id),
            problem_size=getattr(item.instance, "num_decision_variables", 0) or 0,
            num_qubits=0,
            num_shots=algo_config.run_kwargs.get("num_shots", 0) or 0,
            instance_id=item.instance_id,
            run_index=item.run_index,
            final_best_cost=float("nan"),
            final_best_bitstring="",
            time_to_solution=0.0,
            num_max_eval=algo_config.run_kwargs.get("max_eval", None),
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
            Optimal cost as float, or None if ILP fails.
        """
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
        except Exception as e:
            tqdm.write(f"  Warning: ILP failed - {e}. Continuing without ground truth.")
            return None

    def _get_instance_id(self, instance) -> str:
        """Returns the problem instance's stable identifier."""
        return instance.instance_id

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def _print_run_header(
        self, work_items: list[WorkItem], shard_id: int, n_shards: int
    ):
        """Prints the pre-run summary of what this call will execute."""
        print(f"\n{'=' * 60}")
        print("  Benchmark")
        print(f"  Shard        : {shard_id}/{n_shards}")
        print(f"  Instances    : {len(self._instances)}")
        print(f"  Algorithms   : {[a.name for a in self.algorithms]}")
        print(f"  Runs/inst    : {self.n_runs_per_instance}")
        print(f"  Items to run : {len(work_items)}")
        print(f"  Output       : {self._output_path}")
        print(f"{'=' * 60}\n")

    def _print_run_footer(self, df: pl.DataFrame, n_failed: int = 0):
        """Prints the post-run summary of output files, record count, and failures."""
        print(f"\n{'=' * 60}")
        print("  Benchmark complete.")
        print(f"  Total runs : {len(self._all_records)}")
        if n_failed:
            print(f"  Failed runs: {n_failed}  (see 'extra' column for error details)")
        print(f"  Output     : {self._output_path}")
        print(f"{'=' * 60}\n")
