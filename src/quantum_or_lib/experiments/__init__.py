"""
quantum_or_lib/experiments/

Experiment orchestration — runs algorithms across instances, runs attached
computations, and stores raw data.

Usage:
    from quantum_or_lib.experiments import Experiment, AlgorithmConfig, MetricsConfig
"""

from quantum_or_lib.experiments import merge, records, sharding
from quantum_or_lib.experiments.computations import ComputationContext
from quantum_or_lib.experiments.config import (
    AlgorithmConfig,
    MetricsConfig,
    OutputFormat,
)
from quantum_or_lib.experiments.experiment import (
    Experiment,
    WorkItem,
    derive_run_seed,
    find_manifest,
    manifest_path,
)
from quantum_or_lib.experiments.merge import merge_experiment, merge_kind, read_merged
from quantum_or_lib.experiments.records import (
    merge_runs,
    read_merged_runs,
    read_runs,
    write_runs,
)
from quantum_or_lib.experiments.sharding import ShardContext, new_run_tag
from quantum_or_lib.experiments.sweep import sweep

__all__ = [
    "find_manifest",
    "manifest_path",
    "Experiment",
    "WorkItem",
    "derive_run_seed",
    "AlgorithmConfig",
    "MetricsConfig",
    "OutputFormat",
    "ComputationContext",
    "ShardContext",
    "new_run_tag",
    "sweep",
    "merge",
    "records",
    "sharding",
    "merge_experiment",
    "merge_kind",
    "merge_runs",
    "read_merged",
    "read_merged_runs",
    "read_runs",
    "write_runs",
]
