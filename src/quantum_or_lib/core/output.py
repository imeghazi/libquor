# quantum_or_lib/core/output.py

from enum import Enum


class OutputLevel(Enum):
    SILENT = "silent"
    COMPACT = "compact"
    VERBOSE = "verbose"
    DEBUG = "debug"
