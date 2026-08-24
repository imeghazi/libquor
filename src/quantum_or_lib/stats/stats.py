"""
quantum_or_lib/stats/stats.py

BenchmarkStats — computes derived metrics and aggregations from raw benchmark data.

Designed to be run after a Benchmark.
Reads from Parquet files produced by Benchmark.run().

All metrics that can be computed from stored raw data live here, not in Benchmark.

Usage:

    from quantum_or_lib.stats import BenchmarkStats

    # Load from file
    stats = BenchmarkStats.from_parquet("./experiments/runs_2024-01-15.parquet")

    # Or from a DataFrame returned by Benchmark.run()
    stats = BenchmarkStats(df)

    # Compute metrics
    stats.compute_all(threshold=0.95)

    # Inspect
    stats.summary()

    # Export
    stats.to_csv("report.csv")
    stats.to_parquet("report.parquet")
"""

import json
from typing import Optional
import polars as pl


class BenchmarkStats:
    """
    Computes derived metrics and aggregations from raw benchmark run data.

    All metrics requiring only stored columns are computed here:
        - approximation ratio (needs optimal_cost)
        - random-adjusted ratio (needs random_cost baseline)
        - reached_optimal (needs optimal_cost)
        - time_to_threshold (needs best_cost_history + time_to_solution)
        - proportion_optimal_in_counts (needs counts + optimal_cost + cost_fn)
        - all aggregations: mean, std, success_rate, threshold_rate, etc.
    """

    def __init__(self, df: pl.DataFrame):
        """
        Args:
            df: raw run DataFrame as produced by Benchmark.run().
        """
        self._raw = df
        self._computed = df.clone()
        self._aggregated: Optional[pl.DataFrame] = None

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------

    @classmethod
    def from_parquet(cls, path: str) -> "BenchmarkStats":
        """
        Loads raw benchmark data from a Parquet file.

        Args:
            path: path to the Parquet file written by Benchmark.

        Returns:
            BenchmarkStats instance ready for computation.
        """
        return cls(pl.read_parquet(path))

    @classmethod
    def from_csv(cls, path: str) -> "BenchmarkStats":
        """
        Loads raw benchmark data from a CSV file.
        List columns (energy_history etc.) are parsed from JSON strings.

        Args:
            path: path to the CSV file written by Benchmark.

        Returns:
            BenchmarkStats instance.
        """
        df = pl.read_csv(
            path,
            schema_overrides={
                "best_bitstring": pl.String,
                "instance_id": pl.String,
                "config_id": pl.String,
            },
        )
        # Parse JSON string list columns back to list columns
        for col in ["energy_history", "best_cost_history", "optimal_params"]:
            if col in df.columns:
                df = df.with_columns(
                    pl.col(col).map_elements(
                        lambda s: json.loads(s) if s and s != "null" else None,
                        return_dtype=pl.List(pl.Float64),
                    )
                )
        return cls(df)

    # ------------------------------------------------------------------
    # Metric computation
    # ------------------------------------------------------------------

    def compute_all(
        self,
        threshold: float = 0.95,
        cost_fn=None,
        random_cost: Optional[float] = None,
        stabilize_patience: int = 5,
        stabilize_rel_tol: float = 1e-4,
    ) -> "BenchmarkStats":
        """
        Computes all available derived metrics in one call.

        Args:
            threshold:   fraction of optimal defining the threshold (0-1).
                         e.g. 0.95 means within 5% of optimal.
            cost_fn:     callable(bitstring) -> float, needed for proportion_optimal.
                         If None, proportion_optimal is skipped.
            random_cost: expected cost of a random solution, for random-adjusted ratio.
                         If None, random_adj_ratio is skipped.

        Returns:
            Self, for chaining.
        """
        self.compute_approx_ratio()
        self.compute_reached_optimal()
        self.compute_time_to_threshold(threshold=threshold)
        self.compute_threshold_reached(threshold=threshold)
        self.compute_time_to_stabilize(
            patience=stabilize_patience, rel_tol=stabilize_rel_tol
        )
        if random_cost is not None:
            self.compute_random_adj_ratio(random_cost=random_cost)
        if cost_fn is not None:
            self.compute_proportion_optimal(cost_fn=cost_fn)
        self.aggregate()
        return self

    def compute_approx_ratio(self) -> "BenchmarkStats":
        """
        Computes approximation ratio = best_cost / optimal_cost.
        Requires optimal_cost column to be non-null.

        Returns:
            Self, for chaining.
        """
        if "optimal_cost" not in self._computed.columns:
            return self
        self._computed = self._computed.with_columns(
            (pl.col("best_cost") / pl.col("optimal_cost")).alias("approx_ratio")
        )
        return self

    def compute_reached_optimal(self, tol: float = 1e-6) -> "BenchmarkStats":
        """
        Computes reached_optimal = (best_cost <= optimal_cost + tol).
        Requires optimal_cost column.

        Args:
            tol: numerical tolerance for equality check.

        Returns:
            Self, for chaining.
        """
        if "optimal_cost" not in self._computed.columns:
            return self
        self._computed = self._computed.with_columns(
            (pl.col("best_cost") <= pl.col("optimal_cost") + tol).alias(
                "reached_optimal"
            )
        )
        return self

    def compute_random_adj_ratio(self, random_cost: float) -> "BenchmarkStats":
        """
        Computes random-adjusted approximation ratio:
            ratio = (random_cost - best_cost) / (random_cost - optimal_cost)
            0 = no better than random, 1 = optimal.
        Requires optimal_cost column.

        Args:
            random_cost: expected cost of a uniformly random solution.

        Returns:
            Self, for chaining.
        """
        if "optimal_cost" not in self._computed.columns:
            return self
        denom = random_cost - pl.col("optimal_cost")
        self._computed = self._computed.with_columns(
            pl.when(denom.abs() > 1e-10)
            .then((random_cost - pl.col("best_cost")) / denom)
            .otherwise(1.0)
            .alias("random_adj_ratio")
        )
        return self

    def compute_time_to_threshold(self, threshold: float = 0.95) -> "BenchmarkStats":
        """
        Computes time_to_threshold: the fraction of time_to_solution elapsed
        when best_cost_history first crosses the threshold.

        threshold=0.95 means best_cost <= 1.05 * optimal_cost (within 5%).

        Requires best_cost_history and optimal_cost columns.

        Args:
            threshold: fraction of optimal (0-1).

        Returns:
            Self, for chaining.
        """
        if "best_cost_history" not in self._computed.columns:
            return self
        if "optimal_cost" not in self._computed.columns:
            return self

        def _find_threshold_step(row) -> Optional[float]:
            history = row["best_cost_history"]
            optimal = row["optimal_cost"]
            total_time = row["time_to_solution"]
            if history is None or optimal is None or len(history) == 0:
                return None
            target = optimal * (2 - threshold)  # e.g. 1.05 * optimal for threshold=0.95
            n = len(history)
            for i, cost in enumerate(history):
                if cost <= target:
                    # Linearly interpolate time
                    return total_time * (i + 1) / n
            return None

        self._computed = self._computed.with_columns(
            pl.struct(["best_cost_history", "optimal_cost", "time_to_solution"])
            .map_elements(_find_threshold_step, return_dtype=pl.Float64)
            .alias("time_to_threshold")
        )
        return self

    def compute_threshold_reached(self, threshold: float = 0.95) -> "BenchmarkStats":
        """
        Computes threshold_reached = best_cost <= optimal_cost * (2 - threshold).
        Requires optimal_cost column.

        Args:
            threshold: fraction of optimal (0-1).

        Returns:
            Self, for chaining.
        """
        if "optimal_cost" not in self._computed.columns:
            return self
        self._computed = self._computed.with_columns(
            (pl.col("best_cost") <= pl.col("optimal_cost") * (2 - threshold)).alias(
                "threshold_reached"
            )
        )
        return self

    def compute_proportion_optimal(self, cost_fn) -> "BenchmarkStats":
        """
        Computes proportion_optimal: fraction of shots in counts that hit the optimal cost.
        Requires counts column (JSON string) and optimal_cost column.

        Args:
            cost_fn: callable(bitstring) -> float.

        Returns:
            Self, for chaining.
        """
        if "counts" not in self._computed.columns:
            return self
        if "optimal_cost" not in self._computed.columns:
            return self

        def _proportion(row) -> Optional[float]:
            counts_str = row["counts"]
            optimal_cost = row["optimal_cost"]
            if counts_str is None or optimal_cost is None:
                return None
            counts = json.loads(counts_str)
            total = sum(counts.values())
            if total == 0:
                return None
            n_optimal = sum(
                v for k, v in counts.items() if abs(cost_fn(k) - optimal_cost) < 1e-6
            )
            return n_optimal / total

        self._computed = self._computed.with_columns(
            pl.struct(["counts", "optimal_cost"])
            .map_elements(_proportion, return_dtype=pl.Float64)
            .alias("proportion_optimal")
        )
        return self

    def compute_time_to_stabilize(
        self,
        patience: int = 5,
        rel_tol: float = 1e-5,
    ) -> "BenchmarkStats":
        """
        Computes when the search plateaus: the last iteration at which
        best_cost_history improved by more than rel_tol (relative), followed
        by at least `patience` iterations with no further meaningful improvement.

        Adds three columns:
            - n_iters_to_stabilize: iteration index (1-based) of the last
            meaningful improvement.
            - time_to_stabilize: same, scaled to time_to_solution (like
            time_to_threshold).
            - stabilized: True if at least `patience` flat iterations were
            observed after the last improvement (i.e. the plateau is
            actually confirmed, not just "run ended early").

        Requires best_cost_history column.

        Args:
            patience: number of consecutive non-improving iterations required
                    to consider the search plateaued.
            rel_tol:  relative improvement threshold below which a step is
                    considered "no improvement" (e.g. 1e-4 = 0.001%).

        Returns:
            Self, for chaining.
        """
        if "best_cost_history" not in self._computed.columns:
            return self

        def _find_stabilize_info(row) -> dict:
            history = row["best_cost_history"]
            total_time = row["time_to_solution"]
            if history is None or len(history) < 2:
                return {
                    "n_iters_to_stabilize": None,
                    "time_to_stabilize": None,
                    "stabilized": None,
                }

            n = len(history)
            last_improvement_idx = 0
            for i in range(1, n):
                prev, curr = history[i - 1], history[i]
                denom = abs(prev) if abs(prev) > 1e-12 else 1.0
                rel_improvement = (prev - curr) / denom
                if rel_improvement > rel_tol:
                    last_improvement_idx = i

            trailing_flat_iters = (n - 1) - last_improvement_idx
            stabilized = trailing_flat_iters >= patience
            n_iters = last_improvement_idx + 1
            time_val = total_time * n_iters / n if total_time is not None else None
            return {
                "n_iters_to_stabilize": float(n_iters),
                "time_to_stabilize": time_val,
                "stabilized": stabilized,
            }

        self._computed = self._computed.with_columns(
            pl.struct(["best_cost_history", "time_to_solution"])
            .map_elements(
                _find_stabilize_info,
                return_dtype=pl.Struct(
                    {
                        "n_iters_to_stabilize": pl.Float64,
                        "time_to_stabilize": pl.Float64,
                        "stabilized": pl.Boolean,
                    }
                ),
            )
            .alias("_stabilize_info")
        ).unnest("_stabilize_info")
        return self

    # ------------------------------------------------------------------
    # Aggregation
    # ------------------------------------------------------------------

    def aggregate(self) -> "BenchmarkStats":
        """
        Computes aggregated statistics grouped by (algorithm, problem_name,
        problem_size, instance_id). Stored in self._aggregated.

        Aggregations computed:
            - mean, std, min of best_cost
            - mean, std of time_to_solution
            - mean, std of approx_ratio (if computed)
            - mean, std of random_adj_ratio (if computed)
            - success_rate = mean(reached_optimal)
            - n_runs_reached_optimal = sum(reached_optimal)
            - threshold_rate = mean(threshold_reached)
            - n_runs_reached_threshold = sum(threshold_reached)
            - mean, std of time_to_threshold
            - mean, std of proportion_optimal
            - n_runs (count)

        Returns:
            Self, for chaining.
        """
        group_keys = [
            "config_id",
            "algorithm",
            "problem_name",
            "problem_size",
            "instance_id",
        ]
        aggs = [
            pl.len().alias("n_runs"),
            pl.col("best_cost").mean().alias("mean_best_cost"),
            pl.col("best_cost").std().alias("std_best_cost"),
            pl.col("best_cost").min().alias("min_best_cost"),
            pl.col("time_to_solution").mean().alias("mean_time"),
            pl.col("time_to_solution").std().alias("std_time"),
        ]

        # Optional metrics — only if column exists
        optional = {
            "approx_ratio": ("mean_approx_ratio", "std_approx_ratio"),
            "random_adj_ratio": ("mean_random_adj_ratio", "std_random_adj_ratio"),
            "time_to_threshold": ("mean_time_to_threshold", "std_time_to_threshold"),
            "time_to_stabilize": ("mean_time_to_stabilize", "std_time_to_stabilize"),
            "proportion_optimal": ("mean_proportion_optimal", "std_proportion_optimal"),
            "n_circuit_executions": (
                "mean_circuit_executions",
                "std_circuit_executions",
            ),
        }
        for col, (mean_name, std_name) in optional.items():
            if col in self._computed.columns:
                aggs += [
                    pl.col(col).mean().alias(mean_name),
                    pl.col(col).std().alias(std_name),
                ]

        # Boolean metrics
        for col, (sum_name, rate_name) in {
            "reached_optimal": ("n_runs_reached_optimal", "success_rate"),
            "threshold_reached": ("n_runs_reached_threshold", "threshold_rate"),
            "stabilized": ("n_runs_stabilized", "stabilize_rate"),
        }.items():
            if col in self._computed.columns:
                aggs += [
                    pl.col(col).sum().alias(sum_name),
                    pl.col(col).mean().alias(rate_name),
                ]

        self._aggregated = self._computed.group_by(group_keys).agg(aggs)
        return self

    def aggregate_by_experiment(self) -> pl.DataFrame:
        """
        Further aggregates over instances, grouped by (algorithm, problem_name).
        Computes instance-level success metrics.

        Returns:
            Polars DataFrame with one row per (algorithm, problem_name).
        """
        if self._aggregated is None:
            self.aggregate()

        aggs = [pl.col("n_runs").sum()]

        for col in [
            "mean_best_cost",
            "mean_time",
            "mean_approx_ratio",
            "mean_random_adj_ratio",
            "success_rate",
            "threshold_rate",
        ]:
            if col in self._aggregated.columns:
                aggs.append(pl.col(col).mean().alias(f"overall_{col}"))

        for col in ["success_rate", "threshold_rate"]:
            if col in self._aggregated.columns:
                aggs += [
                    (pl.col(col) == 1.0)
                    .sum()
                    .alias(f"n_instances_{col.replace('_rate', '')}_100pct"),
                    (pl.col(col) > 0.0)
                    .sum()
                    .alias(f"n_instances_{col.replace('_rate', '')}_any"),
                ]

        return self._aggregated.group_by(
            ["config_id", "algorithm", "problem_name"]
        ).agg(aggs)

    # ------------------------------------------------------------------
    # Output
    # ------------------------------------------------------------------

    def summary(self, by_instance: bool = False):
        """
        Prints a summary table to the terminal.

        Args:
            by_instance: if True, shows per-instance aggregation.
                         if False, shows experiment-level aggregation.
        """
        if self._aggregated is None:
            self.aggregate()

        if by_instance:
            df = self._aggregated.sort(["config_id", "instance_id"])
        else:
            df = self.aggregate_by_experiment().sort("config_id")

        cols = [c for c in df.columns if c not in ("config_id",)]
        print(
            "\n=== "
            + ("Per-Instance" if by_instance else "Experiment")
            + " Summary ==="
        )
        with pl.Config(tbl_rows=100, tbl_cols=20, fmt_str_lengths=30):
            print(df.select(cols))

    def to_csv(self, path: str, aggregated: bool = False):
        """
        Exports data to CSV.

        Args:
            path:       output file path.
            aggregated: if True, exports aggregated stats.
                        if False, exports run-level computed data.
        """
        df = (
            self._aggregated
            if aggregated and self._aggregated is not None
            else self._computed
        )
        # Serialize list columns to JSON strings
        list_cols = [c for c, t in df.schema.items() if isinstance(t, pl.List)]
        if list_cols:
            df = df.with_columns([pl.col(c).cast(pl.Utf8) for c in list_cols])
        df.write_csv(path)
        print(f"Exported to {path}")

    def to_parquet(self, path: str, aggregated: bool = False):
        """
        Exports data to Parquet.

        Args:
            path:       output file path.
            aggregated: if True, exports aggregated stats.
                        if False, exports run-level computed data.
        """
        df = (
            self._aggregated
            if aggregated and self._aggregated is not None
            else self._computed
        )
        df.write_parquet(path)
        print(f"Exported to {path}")

    # ------------------------------------------------------------------
    # Data access
    # ------------------------------------------------------------------

    @property
    def runs(self) -> pl.DataFrame:
        """Returns the run-level DataFrame with all computed metrics."""
        return self._computed

    @property
    def aggregated(self) -> Optional[pl.DataFrame]:
        """Returns the aggregated DataFrame, or None if aggregate() not called."""
        return self._aggregated

    def filter(
        self, algorithm: str = None, problem_name: str = None
    ) -> "BenchmarkStats":
        """
        Returns a filtered BenchmarkStats for a subset of algorithms or problems.

        Args:
            algorithm:    filter to this algorithm name.
            problem_name: filter to this problem name.

        Returns:
            New BenchmarkStats instance with filtered data.
        """
        df = self._computed
        if algorithm:
            df = df.filter(pl.col("algorithm") == algorithm)
        if problem_name:
            df = df.filter(pl.col("problem_name") == problem_name)
        return BenchmarkStats(df)
