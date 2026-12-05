"""
quantum_or_lib/core/output.py

OutputLevel — verbosity levels shared by algorithms, solvers and experiments.
"""

from enum import Enum


class OutputLevel(Enum):
    """
    Console verbosity level.

    SILENT: nothing. COMPACT: progress bars and summaries. VERBOSE: per-iteration
    details. DEBUG: everything, including circuit/solver internals.
    """
    SILENT = "silent"
    COMPACT = "compact"
    VERBOSE = "verbose"
    DEBUG = "debug"
