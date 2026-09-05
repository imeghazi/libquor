"""
quantum_or_lib/benchmarking/benchmark.py

Benchmark class - orchestrates multiple algorithm runs across problem instances,
collects raw metrics, and writes results to json (live) and Parquet (at end).

Design principles:
    - Raw data only. No derived metrics. Stats module handles those.
    - Live JSONL backup: each run appended immediately so no data is lost on crash.
    - Optional ILP ground truth run once per instance.
    - Supports single instance, instance list, or factory-generated instances.
    - Supports sharding: a single Benchmark can be split across independent
      processes (e.g. SLURM array tasks) via shard_id / n_shards in run().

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
    results_df = benchmark.run(shard_id=SLURM_ARRAY_TASK_ID, n_shards=SLURM_ARRAY_TASK_COUNT)
"""

import glob
import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

import polars as pl
from tqdm import tqdm

from quantum_or_lib.benchmarking._record import (
    build_record,
    records_to_dataframe,
)
from quantum_or_lib.benchmarking.config import AlgorithmConfig, MetricsConfig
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
        problems: Optional[list] = None,
        problem_factory: Optional[Callable] = None,
        instance_params: Optional[list] = None,
        n_instances: int = 1,
        n_runs_per_instance: int = 10,
        include_ilp: bool = False,
        ilp_solver=None,
        metrics: Optional[MetricsConfig] = None,
        output_dir: str = "./experiments/",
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
            output_dir:           directory where Parquet files are written.
            output_level:         controls benchmark progress output.
            experiment_name:      optional name prefix for output files.
            run_tag:              fixed identifier shared by all shards of the same experiment
                                  (e.g. a timestamp generated once by the submitting script).
                                  If empty, a timestamp is generated locally at run() time —
                                  only safe for single-process (unsharded) runs, since concurrent
                                  SLURM shards would each generate a different one.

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
        self._shard_id = 0
        self._n_shards = 1
        self._parquet_path = ""
        self._jsonl_path = ""

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, shard_id: int = 0, n_shards: int = 1) -> pl.DataFrame:
        """
        Runs this benchmark's share of work and writes results to disk.

        With default arguments, a single process runs the entire benchmark
        (all instances x algorithms x n_runs_per_instance), matching the
        unsharded behavior. With shard_id/n_shards set, only the work items
        assigned to this shard are run, and output files are namespaced per
        shard so that multiple processes can run concurrently without
        colliding on the same files (e.g. one process per SLURM array task).

        Args:
            shard_id: index of this shard, in [0, n_shards).
            n_shards: total number of shards the work is split across.

        Returns:
            Polars DataFrame containing the run records produced by this shard.

        Raises:
            ValueError: if shard_id is not in [0, n_shards).
        """
        if not (0 <= shard_id < n_shards):
            raise ValueError(f"shard_id must be in [0, {n_shards}), got {shard_id}.")

        self._shard_id = shard_id
        self._n_shards = n_shards
        self._parquet_path, self._jsonl_path = self._build_output_paths(
            shard_id, n_shards
        )

        work_items = self._build_work_items()[shard_id::n_shards]
        optimal_costs = self._resolve_optimal_costs(work_items)

        self._print_run_header(work_items, n_shards, shard_id)

        run_bar = tqdm(
            work_items,
            desc="  Benchmark",
            unit="run",
            bar_format="{l_bar}{bar}| {n}/{total} runs [{elapsed}<{remaining}]",
        )
        for item in run_bar:
            record = self._run_once(
                item=item,
                optimal_cost=optimal_costs.get(item.instance_id),
                show_debug=self.output_level == OutputLevel.DEBUG,
            )

            self._all_records.append(record)
            self._write_live_backup(record)
            run_bar.set_postfix(best=f"{record['best_cost']:.4f}")

            if self.output_level != OutputLevel.COMPACT:
                tqdm.write(
                    f"    {item.algo_config.name} | instance={item.instance_id} | "
                    f"run={item.run_index} | cost={record['best_cost']:.4f} | "
                    f"time={record['time_to_solution']:.2f}s"
                )

        df = records_to_dataframe(self._all_records)
        df.write_parquet(self._parquet_path)

        if os.path.exists(self._jsonl_path):
            os.remove(self._jsonl_path)

        self._print_run_footer(df)
        self._print_summary(df)

        return df

    # ------------------------------------------------------------------
    # Work item construction
    # ------------------------------------------------------------------

    def _build_work_items(self) -> list[WorkItem]:
        """
        Builds the full, unsharded list of work items for this benchmark.

        Order is deterministic (instance, then algorithm, then run index) so
        that slicing this list with [shard_id::n_shards] is reproducible
        across processes.

        Returns:
            List of WorkItem covering every (instance, algorithm, run) triple.
        """
        items = []
        for instance in self._instances:
            instance_id = self._get_instance_id(instance)
            for algo_config in self.algorithms:
                for run_index in range(self.n_runs_per_instance):
                    items.append(
                        WorkItem(
                            instance=instance,
                            instance_id=instance_id,
                            algo_config=algo_config,
                            run_index=run_index,
                        )
                    )
        return items

    def _resolve_optimal_costs(
        self, work_items: list[WorkItem]
    ) -> dict[str, Optional[float]]:
        """
        Computes ILP/exact optimal cost once per distinct instance present
        in this shard's work items.

        Args:
            work_items: work items assigned to this shard.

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
        optimal_cost: Optional[float],
        show_debug: bool,
    ) -> dict:
        """
        Runs a single algorithm on a single instance and returns a run record.

        Args:
            item:         work item describing the instance/algorithm/run index.
            optimal_cost: ILP ground truth cost for this instance, or None.
            show_debug:   whether to print debug info.

        Returns:
            Run record dict matching the Parquet schema.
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

        n_circuit_executions = 0
        original_execute = runner.execute
        original_execute_compiled = getattr(runner, "execute_compiled", None)

        def counting_execute(circuit, shots):
            nonlocal n_circuit_executions
            n_circuit_executions += 1
            return original_execute(circuit, shots)

        def counting_execute_compiled(compiled, params, shots):
            nonlocal n_circuit_executions
            n_circuit_executions += 1
            return original_execute_compiled(compiled, params, shots)

        runner.execute = counting_execute
        if original_execute_compiled:
            runner.execute_compiled = counting_execute_compiled

        start = time.time()
        result = algorithm.run(
            **algo_config.run_kwargs,
            output_level=OutputLevel.SILENT,
        )
        elapsed = time.time() - start

        runner.execute = original_execute
        if original_execute_compiled:
            runner.execute_compiled = original_execute_compiled

        if show_debug:
            tqdm.write(
                f"      circuit_executions={n_circuit_executions}  "
                f"energy_iters={len(result.energy_history)}"
            )

        self._run_id += 1
        global_run_id = f"{self._shard_id}-{self._run_id}"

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
            best_cost=result.best_cost,
            best_bitstring=result.best_bitstring,
            time_to_solution=elapsed,
            n_max_eval=algo_config.run_kwargs.get("max_eval", None),
            n_circuit_executions=n_circuit_executions
            if self.metrics.n_circuit_executions
            else None,
            optimal_cost=optimal_cost if self.metrics.optimal_cost else None,
            energy_history=result.energy_history
            if self.metrics.energy_history
            else None,
            best_cost_history=self._extract_best_cost_history(result)
            if self.metrics.best_cost_history
            else None,
            counts_history=result.counts_history
            if self.metrics.counts_history
            else None,
            optimal_params=list(result.optimal_params)
            if self.metrics.optimal_params and result.optimal_params is not None
            else None,
            counts=result.counts if self.metrics.counts else None,
        )

    def _run_ilp(self, instance, show_verbose: bool) -> Optional[float]:
        """
        Runs the ILP solver on the instance and returns the optimal cost.

        Args:
            instance:     problem instance implementing ILPMixin.
            show_verbose: whether to print ILP output.

        Returns:
            Optimal cost as float, or None if ILP fails.
        """
        try:
            from quantum_or_lib.classical_solvers.pulp_solver import PuLPSolver

            solver = self.ilp_solver or PuLPSolver()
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

    def _extract_best_cost_history(self, result) -> Optional[list]:
        """
        Extracts best-cost-so-far history from an OptimizationResult.

        For Grover: energy_history already tracks best cost per improvement.
        For variational: computes running minimum of energy_history.

        Args:
            result: OptimizationResult.

        Returns:
            List of best costs over iterations, or None if no history.
        """
        if not result.energy_history:
            return None
        best_so_far = []
        current_best = float("inf")
        for cost in result.energy_history:
            current_best = min(current_best, cost)
            best_so_far.append(current_best)
        return best_so_far

    def _get_instance_id(self, instance) -> str:
        """
        Returns a string identifier for a problem instance.

        Args:
            instance: problem instance.

        Returns:
            Filename-derived identifier if available, otherwise the
            instance's generated source id.
        """
        if hasattr(instance, "_source_file"):
            return instance._source_file
        return instance._source_id

    # ------------------------------------------------------------------
    # Output paths and persistence
    # ------------------------------------------------------------------

    def _build_output_paths(self, shard_id: int, n_shards: int) -> tuple[str, str, str]:
        """
        Builds Parquet/JSONL output paths for this run.

        A shard suffix is appended whenever n_shards > 1, so that concurrent
        shards never write to the same files. The unsharded case keeps the
        original naming.

        Args:
            shard_id: index of this shard.
            n_shards: total number of shards.

        Returns:
            Tuple of (parquet_path, jsonl_path).
        """
        tag = self.run_tag
        prefix = f"{tag}-{self.experiment_name}" if self.experiment_name else f"{tag}"
        suffix = f"shard{shard_id}of{n_shards}" if n_shards > 1 else ""
        base = f"{prefix}-runs-{suffix}"
        return (
            os.path.join(self.output_dir, f"{base}.parquet"),
            os.path.join(self.output_dir, f"{base}.jsonl"),
        )

    def _write_live_backup(self, record: dict):
        """
        Appends a single run record to the JSONL backup file.

        Args:
            record: run record to append.
        """
        with open(self._jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def _write_csv(self, df: pl.DataFrame):
        """
        Exports the full DataFrame to CSV. List columns are serialized as
        joined strings for readability.

        Args:
            df: full run DataFrame.
        """
        csv_df = df.with_columns(
            [
                pl.col("energy_history")
                .list.eval(pl.element().cast(pl.String))
                .list.join(", "),
                pl.col("best_cost_history")
                .list.eval(pl.element().cast(pl.String))
                .list.join(", "),
                pl.col("optimal_params")
                .list.eval(pl.element().cast(pl.String))
                .list.join(", "),
            ]
        )
        csv_df.write_csv(self._csv_path)

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def _print_run_header(
        self, work_items: list[WorkItem], n_shards: int, shard_id: int
    ):
        """Prints the pre-run summary of what this shard will execute."""
        print(f"\n{'=' * 60}")
        print("  Benchmark")
        print(f"  Shard        : {shard_id}/{n_shards}")
        print(f"  Instances    : {len(self._instances)}")
        print(f"  Algorithms   : {[a.name for a in self.algorithms]}")
        print(f"  Runs/inst    : {self.n_runs_per_instance}")
        print(f"  Shard runs   : {len(work_items)}")
        print(f"  Output       : {self._parquet_path}")
        print(f"{'=' * 60}\n")

    def _print_run_footer(self, df: pl.DataFrame):
        """Prints the post-run summary of output files and record count."""
        print(f"\n{'=' * 60}")
        print("  Benchmark complete.")
        print(f"  Total runs : {len(self._all_records)}")
        print(f"  Parquet    : {self._parquet_path}")
        print(f"  CSV        : {self._csv_path}")
        print(f"{'=' * 60}\n")

    def _print_summary(self, df: pl.DataFrame):
        """
        Prints a per-algorithm performance summary table for this shard's results.

        Args:
            df: this shard's run DataFrame.
        """
        configs = (
            df.select(["config_id", "algorithm"]).unique().sort("algorithm").to_dicts()
        )
        if not configs:
            return

        has_optimal = (
            "optimal_cost" in df.columns and df["optimal_cost"].drop_nulls().len() > 0
        )

        col_w, num_w = 22, 11
        headers = ["Algorithm", "Best cost", "Mean cost", "Std", "Mean time (s)"]
        if has_optimal:
            headers.append("Gap (%)")

        divider = "-" * (col_w + len(headers[1:]) * (num_w + 2))

        print(f"\n{'=' * len(divider)}")
        print("  Results summary")
        print(f"{'=' * len(divider)}")
        print(
            f"{'Algorithm':<{col_w}}" + "".join(f"  {h:>{num_w}}" for h in headers[1:])
        )
        print(divider)

        for cfg in configs:
            sub = df.filter(pl.col("config_id") == cfg["config_id"])
            algo = cfg["algorithm"]
            best_cost = sub["best_cost"].min()
            mean_cost = sub["best_cost"].mean()
            std_cost = sub["best_cost"].std() if len(sub["best_cost"]) > 1 else 0
            mean_time = sub["time_to_solution"].mean()

            row = (
                f"{algo:<{col_w}}"
                f"  {best_cost:>{num_w}.4f}"
                f"  {mean_cost:>{num_w}.4f}"
                f"  {std_cost:>{num_w}.4f}"
                f"  {mean_time:>{num_w}.2f}"
            )

            if has_optimal:
                optimal = sub["optimal_cost"].drop_nulls()
                if len(optimal) > 0:
                    optimal_value = optimal[0]
                    gap = (
                        (mean_cost - optimal_value) / abs(optimal_value) * 100
                        if optimal_value != 0
                        else float("nan")
                    )
                    row += f"  {gap:>{num_w}.2f}"
                else:
                    row += f"  {'n/a':>{num_w}}"

            print(row)

        print(divider)
        print(f"  Runs      : {df.height}")
        print(f"  Instances : {df['instance_id'].n_unique()}")
        print(f"{'=' * len(divider)}\n")
