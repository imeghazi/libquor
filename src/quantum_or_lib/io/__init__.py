"""
quantum_or_lib/io/

Schema-agnostic I/O shared by every part of the lib (and the problems repos)
that writes experiment artifacts: one naming convention, one way to
write/read/merge tabular output, and crash-safe JSONL backup.

Concrete record schemas (run records, ...) live with the code that defines
them; they simply call into this package.
"""

from quantum_or_lib.io.format import OutputFormat, infer_format
from quantum_or_lib.io.naming import (
    build_path,
    experiment_dir,
    experiment_label,
    find_shard_groups,
)
from quantum_or_lib.io.frames import (
    CsvFidelityWarning,
    append_jsonl,
    jsonl_to_parquet,
    merge_shards,
    read_frame,
    recover_from_jsonl,
    write_frame,
)

__all__ = [
    "OutputFormat",
    "infer_format",
    "build_path",
    "experiment_dir",
    "experiment_label",
    "find_shard_groups",
    "write_frame",
    "read_frame",
    "append_jsonl",
    "recover_from_jsonl",
    "jsonl_to_parquet",
    "merge_shards",
    "CsvFidelityWarning",
]
