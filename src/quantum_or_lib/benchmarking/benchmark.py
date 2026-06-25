"""
quantum_or_lib/benchmarking/benchmark.py

Benchmark class — orchestrates multiple algorithm runs across problem instances,
collects raw metrics, and writes results to Parquet (live) and CSV (at end).

Design principles:
    - Raw data only. No derived metrics. Stats module handles those.
    - Live Parquet writes: each run appended immediately so no data is lost on crash.
    - Optional ILP ground truth run once per instance.
    - Supports single instance, instance list, or factory-generated instances.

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
"""

import os
import time
import json
from datetime import datetime
from typing import Optional, Callable

import polars as pl
from tqdm import tqdm

from quantum_or_lib.benchmarking.config import MetricsConfig, AlgorithmConfig
from quantum_or_lib.benchmarking._record import (
    build_record,
    records_to_dataframe,
)
from quantum_or_lib.core.output import OutputLevel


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
            output_dir:           directory where Parquet and CSV files are written.
            output_level:         controls benchmark progress output.
            experiment_name:      optional name prefix for output files.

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

        # Resolve instance list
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
                    f"{problem.__class__.__name__} does not support generate_instance()."
                )
            self._instances = [problem_factory(**p) for p in params]

        # Output file paths
        os.makedirs(output_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y-%m-%d_%Hh%M")
        prefix = f"{experiment_name}_" if experiment_name else ""
        self._parquet_path = os.path.join(output_dir, f"{prefix}runs_{ts}.parquet")
        self._csv_path = os.path.join(output_dir, f"{prefix}runs_{ts}.csv")
        self._jsonl_path = os.path.join(output_dir, f"{prefix}runs_{ts}.jsonl")

        self._run_id = 0
        self._all_records: list[dict] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self) -> pl.DataFrame:
        """
        Runs all algorithms on all instances and writes results to disk.

        Returns:
            Polars DataFrame containing all run records.
        """
        n_total = len(self._instances) * len(self.algorithms) * self.n_runs_per_instance
        show_verbose = self.output_level != OutputLevel.COMPACT
        show_debug = self.output_level == OutputLevel.DEBUG

        print(f"\n{'=' * 60}")
        print("  Benchmark")
        print(f"  Instances  : {len(self._instances)}")
        print(f"  Algorithms : {[a.name for a in self.algorithms]}")
        print(f"  Runs/inst  : {self.n_runs_per_instance}")
        print(f"  Total runs : {n_total}")
        print(f"  Output     : {self._parquet_path}")
        print(f"{'=' * 60}\n")

        # outer_bar = tqdm(
        #     self._instances,
        #     desc="Instances",
        #     unit="instance",
        #     bar_format="{l_bar}{bar}| {n}/{total} [{elapsed}<{remaining}]",
        # )

        for i, instance in enumerate(self._instances):
            instance_id = self._get_instance_id(instance)
            optimal_cost = None
            print(f"\n[{i + 1}/{len(self._instances)}] Instance: {instance_id}")

            # ILP ground truth — run once per instance
            if self.include_ilp and self.metrics.optimal_cost:
                optimal_cost = self._run_ilp(instance, show_verbose)
            elif self.metrics.optimal_cost:
                optimal_cost = instance.cost(instance.solve_exactly())

            # Run each algorithm
            for algo_config in self.algorithms:
                if show_verbose:
                    tqdm.write(f"\n  Algorithm: {algo_config.name}")

                run_bar = tqdm(
                    range(self.n_runs_per_instance),
                    desc=f"    {algo_config.name}",
                    unit="run",
                    leave=False,
                    bar_format="{l_bar}{bar}| {n}/{total} runs [{elapsed}<{remaining}]",
                )

                for run_index in run_bar:
                    record = self._run_once(
                        instance=instance,
                        instance_id=instance_id,
                        algo_config=algo_config,
                        run_index=run_index,
                        optimal_cost=optimal_cost,
                        show_debug=show_debug,
                    )
                    self._all_records.append(record)
                    self._write_live_backup(record)
                    run_bar.set_postfix(best=f"{record['best_cost']:.4f}")

                    if show_verbose:
                        tqdm.write(
                            f"    Run {run_index:3d} | "
                            f"cost={record['best_cost']:.4f} | "
                            f"time={record['time_to_solution']:.2f}s"
                        )

            self._print_instance_summary(instance_id, optimal_cost)

        # Final CSV export
        df = records_to_dataframe(self._all_records)
        self._write_csv(df)
        df.write_parquet(self._parquet_path)

        if os.path.exists(self._jsonl_path):
            os.remove(self._jsonl_path)
        print(f"\n{'=' * 60}")
        print("  Benchmark complete.")
        print(f"  Total runs : {len(self._all_records)}")
        print(f"  Parquet    : {self._parquet_path}")
        print(f"  CSV        : {self._csv_path}")
        print(f"{'=' * 60}\n")

        self._print_summary(df)

        return df

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _run_once(
        self,
        instance,
        instance_id: str,
        algo_config: AlgorithmConfig,
        run_index: int,
        optimal_cost: Optional[float],
        show_debug: bool,
    ) -> dict:
        """
        Runs a single algorithm on a single instance and returns a run record.

        Args:
            instance:     problem instance.
            instance_id:  string identifier for the instance.
            algo_config:  algorithm configuration.
            run_index:    index of this run within the instance.
            optimal_cost: ILP ground truth cost, or None.
            show_debug:   whether to print debug info.

        Returns:
            Run record dict matching the Parquet schema.
        """
        runner = algo_config.runner or self.runner

        # Instantiate algorithm

        problem = (
            algo_config.problem_wrapper(instance)
            if algo_config.problem_wrapper is not None
            else instance
        )
        algorithm = algo_config.cls(
            problem=problem,
            runner=runner,
            **algo_config.init_kwargs,
        )

        # Track circuit executions by wrapping runner.execute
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

        # Build record
        self._run_id += 1
        return build_record(
            run_id=self._run_id,
            config_id=algo_config.config_id,
            algorithm=algo_config.name,
            runner=algo_config.runner.__class__.__name__,
            problem_name=problem.name,
            problem_size=problem.num_decision_qubits,
            instance_id=instance_id,
            run_index=run_index,
            best_cost=result.best_cost,
            best_bitstring=result.best_bitstring,
            time_to_solution=elapsed,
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
            optimal = float(result["cost"])
            return optimal
        except Exception as e:
            tqdm.write(f"  Warning: ILP failed — {e}. Continuing without ground truth.")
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
        Uses filename if available, otherwise size and seed for randomly generated.

        Args:
            instance: problem instance.

        Returns:
            Short string identifier.
        """
        if hasattr(instance, "_source_file"):
            return instance._source_file
        else:
            return instance._source_id

    def _write_live_backup(self, record: dict):
        """Écrit une ligne sur le disque dur instantanément, sans lire le reste."""
        backup_path = self._parquet_path.replace(".parquet", ".jsonl")

        with open(backup_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def _write_csv(self, df: pl.DataFrame):
        """
        Exports the full DataFrame to CSV at the end of the benchmark.
        List columns are serialized as JSON strings for readability.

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

    def _print_instance_summary(self, instance_id: str, optimal_cost: Optional[float]):
        """Prints a quick per-algorithm summary for the just-completed instance."""
        instance_records = [
            r for r in self._all_records if r["instance_id"] == instance_id
        ]

        configs = sorted({(r["config_id"], r["algorithm"]) for r in instance_records})
        has_optimal = optimal_cost is not None

        col_w, num_w = 20, 10
        headers = ["Algorithm", "Best cost", "Mean cost", "Std", "Mean time (s)"]
        if has_optimal:
            headers.append("Gap (%)")

        print(f"\n  ── Instance: {instance_id} ──")
        print(
            f"  {'Algorithm':<{col_w}}"
            + "".join(f"  {h:>{num_w}}" for h in headers[1:])
        )
        print(f"  {'─' * (col_w + len(headers[1:]) * (num_w + 2))}")

        for config_id, algo in configs:
            runs = [
                r["best_cost"] for r in instance_records if r["config_id"] == config_id
            ]
            times = [
                r["time_to_solution"]
                for r in instance_records
                if r["config_id"] == config_id
            ]

            best = min(runs)
            mean = sum(runs) / len(runs)
            std = (sum((x - mean) ** 2 for x in runs) / len(runs)) ** 0.5
            mean_t = sum(times) / len(times)

            row = (
                f"  {algo:<{col_w}}"
                f"  {best:>{num_w}.4f}"
                f"  {mean:>{num_w}.4f}"
                f"  {std:>{num_w}.4f}"
                f"  {mean_t:>{num_w}.2f}"
            )
            if has_optimal and optimal_cost != 0:
                gap = (mean - optimal_cost) / abs(optimal_cost) * 100
                row += f"  {gap:>{num_w}.2f}"

            tqdm.write(row)

        tqdm.write("")

    def _print_summary(self, df: pl.DataFrame):
        """
        Prints a per-algorithm performance summary table.
        """
        configs = (
            df.select(["config_id", "algorithm"]).unique().sort("algorithm").to_dicts()
        )
        has_optimal = (
            "optimal_cost" in df.columns and df["optimal_cost"].drop_nulls().len() > 0
        )

        col_w = 22
        num_w = 11

        headers = ["Algorithm", "Best cost", "Mean cost", "Std", "Mean time (s)"]
        if has_optimal:
            headers.append("Gap (%)")

        divider = "─" * (col_w + len(headers[1:]) * (num_w + 2))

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
            sub = df.filter(pl.col("algorithm") == algo)
            best_cost = sub["best_cost"].min()
            mean_cost = sub["best_cost"].mean()
            std_cost = sub["best_cost"].std()
            mean_time = sub["time_to_solution"].mean()

            row = (
                f"{algo:<{col_w}}"
                f"  {best_cost:>{num_w}.4f}"
                f"  {mean_cost:>{num_w}.4f}"
                f"  {std_cost:>{num_w}.4f}"
                f"  {mean_time:>{num_w}.2f}"
            )

            if has_optimal:
                optimal = sub["optimal_cost"].drop_nulls()[0]
                gap = (
                    (mean_cost - optimal) / abs(optimal) * 100
                    if optimal != 0
                    else float("nan")
                )
                row += f"  {gap:>{num_w}.2f}"

            print(row)

        print(divider)
        print(f"  Runs per algo : {df.height // len(configs)}")
        print(f"  Instances     : {df['instance_id'].n_unique()}")
        if has_optimal:
            print(f"  Optimal cost  : {df['optimal_cost'].drop_nulls()[0]:.4f}")
        print(f"{'=' * len(divider)}\n")
