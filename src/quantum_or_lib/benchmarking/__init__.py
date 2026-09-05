"""
quantum_or_lib/benchmarking/

Benchmark orchestration — runs algorithms across instances and stores raw data.

Usage:
    from quantum_or_lib.benchmarking import Benchmark, AlgorithmConfig, MetricsConfig
"""

from quantum_or_lib.benchmarking.benchmark import Benchmark
from quantum_or_lib.benchmarking.config import AlgorithmConfig, MetricsConfig
from quantum_or_lib.benchmarking.utils import merge_shards, sweep

__all__ = ["AlgorithmConfig", "Benchmark", "MetricsConfig", "merge_shards", "sweep"]
