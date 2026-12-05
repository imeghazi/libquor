"""
quantum_or_lib/experiments/merge.py

Folder-level merging of an experiment's shard files: runs and every tabular
computation output, discovered by file name (see io.find_shard_groups).
"""

import os

from quantum_or_lib.experiments.records import NESTED_COLUMNS, RUN_KEY, RUNS, RUNS_SCHEMA
from quantum_or_lib.io import (
    OutputFormat,
    build_path,
    find_shard_groups,
    merge_shards,
    read_frame,
)

__all__ = ["merge_kind", "merge_experiment", "read_merged"]


def merge_kind(exp_dir, kind, n_shards, fmt=OutputFormat.PARQUET, delete_shards=False):
    """
    Merge the shards of one artifact kind inside an experiment folder.

    Run records get their typed schema and RUN_KEY dedup; any other kind
    (e.g. a computation's output) is merged schema-free.

    Args:
        exp_dir:       experiment folder (as returned by experiment_dir).
        kind:          file kind token, e.g. "runs" or a computation name.
        n_shards:      total number of shards expected.
        fmt:           OutputFormat of the shard files.
        delete_shards: remove the shard files after a successful merge.

    Returns:
        The merged DataFrame.
    """
    fmt = OutputFormat(getattr(fmt, "value", fmt))
    is_runs = kind == RUNS
    return merge_shards(
        exp_dir,
        "",
        "",
        n_shards,
        fmt=fmt,
        kind=kind,
        schema=RUNS_SCHEMA if is_runs else None,
        nested_columns=NESTED_COLUMNS if is_runs else (),
        dedup_by=RUN_KEY if is_runs else None,
        delete_shards=delete_shards,
        include_id=False,
    )


def merge_experiment(exp_dir, delete_shards=False):
    """
    Merge every shard group found in an experiment folder.

    Discovers ``{kind}-{i}_of_{n}.{ext}`` files (see find_shard_groups), so
    runs and every tabular computation output are merged without having to
    know their names in advance.

    Args:
        exp_dir:       experiment folder.
        delete_shards: remove shard files after each successful merge.

    Returns:
        {kind: merged DataFrame}.
    """
    merged = {}
    for (kind, ext), n_shards in find_shard_groups(exp_dir).items():
        merged[kind] = merge_kind(exp_dir, kind, n_shards, ext, delete_shards)
    return merged


def read_merged(exp_dir, kind=RUNS, fmt=None):
    """
    Read a merged artifact ``{kind}-merged.{ext}`` from an experiment folder.

    Args:
        exp_dir: experiment folder.
        kind:    artifact kind, "runs" by default.
        fmt:     OutputFormat, or None to pick the first merged file found.
    """
    formats = [OutputFormat(getattr(fmt, "value", fmt))] if fmt else list(OutputFormat)
    for f in formats:
        path = build_path(exp_dir, "", "", f, kind=kind, include_id=False)
        if os.path.exists(path):
            return read_frame(path, f, schema=RUNS_SCHEMA if kind == RUNS else None)
    raise FileNotFoundError(f"No merged '{kind}' file in {exp_dir}.")
