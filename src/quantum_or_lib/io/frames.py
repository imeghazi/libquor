"""
quantum_or_lib/io/frames.py

Schema-agnostic DataFrame I/O: writing/reading Parquet, CSV and JSON,
crash-safe JSONL append-as-you-go, JSONL recovery, and shard merging.

This module knows nothing about any particular record schema. Callers pass
the Polars schema and the nested columns they care about, so the same
primitives serve run records and any other record kind alike.
"""

import json
import os
import uuid
import warnings

import polars as pl

from quantum_or_lib.io.format import OutputFormat, infer_format
from quantum_or_lib.io.naming import build_path


def unique_tmp_path(path: str) -> str:
    """
    Temporary path next to `path`, unique to this process and call: several
    processes (SLURM tasks) writing the same file atomically must not share
    a temporary file, or one's os.replace() removes it under the other.
    """
    return f"{path}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"


class CsvFidelityWarning(UserWarning):
    """Raised when writing to CSV flattens nested/list columns to JSON strings."""


# ---------------------------------------------------------------------------
# Write / read
# ---------------------------------------------------------------------------


def write_frame(df, path, fmt=OutputFormat.PARQUET, *, nested_columns=()):
    """
    Write a Polars DataFrame to disk atomically (tmp file + os.replace).

    Args:
        df: DataFrame to write.
        path: destination path.
        fmt: OutputFormat. CSV stringifies the columns listed in nested_columns.
        nested_columns: columns to JSON-stringify for CSV (Parquet/JSON keep
            them native and ignore this argument).

    Raises:
        ValueError: if fmt is not supported.
    """
    if fmt not in (OutputFormat.PARQUET, OutputFormat.CSV, OutputFormat.JSON):
        raise ValueError(f"Unsupported output format: {fmt}")
    tmp = unique_tmp_path(path)
    try:
        if fmt == OutputFormat.PARQUET:
            df.write_parquet(tmp)
        elif fmt == OutputFormat.CSV:
            _write_csv(df, tmp, nested_columns)
        else:
            df.write_json(tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _to_json(value) -> str:
    """JSON-encode one nested cell (list cells arrive as polars Series)."""
    if isinstance(value, pl.Series):
        value = value.to_list()
    return json.dumps(value)


def _write_csv(df, path, nested_columns):
    """
    Write df to CSV, JSON-stringifying the given nested columns.

    Warns whenever a listed nested column is actually present, since CSV has
    no native list/struct type and the result is lossy for downstream typed
    reads (and large histories bloat the file).
    """
    present = [c for c in nested_columns if c in df.columns]
    if present:
        warnings.warn(
            f"Writing to CSV flattens nested columns to JSON strings: {present}. "
            f"This is lossy for downstream typed reads and can produce very "
            f"large files. Use OutputFormat.PARQUET for full fidelity.",
            CsvFidelityWarning,
            stacklevel=2,
        )
        df = df.with_columns(
            [
                pl.col(c).map_elements(
                    _to_json, return_dtype=pl.Utf8, skip_nulls=True
                )
                for c in present
            ]
        )
    df.write_csv(path)


def read_frame(path, fmt=None, *, schema=None):
    """
    Read a tabular file back into a Polars DataFrame.

    Args:
        path: file to load.
        fmt: OutputFormat, or None to infer from the extension.
        schema: optional Polars schema. Parquet is read as-is (already typed);
            JSON/CSV are constructed with the schema when non-empty.

    Returns:
        A Polars DataFrame.

    Raises:
        ValueError: if the format is unsupported or cannot be inferred.
    """
    fmt = fmt or infer_format(path)
    if fmt == OutputFormat.PARQUET:
        return pl.read_parquet(path)
    if fmt == OutputFormat.JSON:
        with open(path, encoding="utf-8") as f:
            records = json.load(f)
        if not records:
            return pl.DataFrame(schema=schema) if schema else pl.DataFrame()
        return (
            pl.DataFrame(records, schema=schema)
            if schema
            else pl.DataFrame(records)
        )
    if fmt == OutputFormat.CSV:
        return pl.read_csv(path)
    raise ValueError(f"Unsupported output format: {fmt}")


# ---------------------------------------------------------------------------
# Live JSONL backup (append-as-you-go, crash-safe)
# ---------------------------------------------------------------------------


def append_jsonl(record, path):
    """
    Append one record as a JSON line.

    JSONL supports constant-cost appends and stays line-readable even if the
    process crashes mid-run, so no data is lost before the final write.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def recover_from_jsonl(path):
    """
    Read back all complete records from a JSONL backup file.

    Skips a trailing partial line left by a mid-write crash.

    Returns:
        List of record dicts, in written order.
    """
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                break
    return records


def jsonl_to_parquet(input_path, output_path=None):
    """
    Convert a JSONL backup file into a Parquet file.

    Args:
        input_path: source .jsonl file.
        output_path: destination .parquet, defaults to input_path with a
            .parquet suffix.

    Returns:
        The output path as a string.
    """
    from pathlib import Path

    input_path = Path(input_path)
    output_path = (
        Path(output_path) if output_path else input_path.with_suffix(".parquet")
    )
    records = recover_from_jsonl(str(input_path))
    pl.from_dicts(records, infer_schema_length=None).write_parquet(str(output_path))
    return str(output_path)


# ---------------------------------------------------------------------------
# Shard merging
# ---------------------------------------------------------------------------


def merge_shards(
    output_dir,
    uid,
    experiment_name,
    n_shards,
    fmt=OutputFormat.PARQUET,
    *,
    kind=None,
    schema=None,
    nested_columns=(),
    dedup_by=None,
    delete_shards=False,
    include_id=True,
) -> pl.DataFrame:
    """
    Merge all shard files for a uid/experiment into one unified file.

    Uses build_path for both locating shards and naming the merged output, so
    naming can never drift from what the writer produced.

    Args:
        output_dir, uid, experiment_name, fmt, kind, include_id:
            as build_path (shards and merged file share the same layout).
        n_shards:       total shards expected; every shard 0..n_shards-1 is
                        checked, a missing one raises.
        schema:         optional Polars schema applied when reading shards.
        nested_columns: columns to JSON-stringify if the merge is CSV.
        dedup_by:       column (or columns) to deduplicate on (first kept), or None.
        delete_shards:  remove the shard files after a successful merge.

    Returns:
        The merged DataFrame.

    Raises:
        FileNotFoundError: if any expected shard file is missing.
    """
    shard_paths = []
    missing = []
    for shard_id in range(n_shards):
        p = build_path(
            output_dir,
            uid,
            experiment_name,
            fmt,
            kind=kind,
            shard_id=shard_id,
            n_shards=n_shards,
            include_id=include_id,
        )
        (shard_paths if os.path.exists(p) else missing).append(p)
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)}/{n_shards} shard file(s) for uid={uid!r}, "
            f"experiment={experiment_name!r} in {output_dir}: {missing}"
        )

    dfs = [read_frame(p, fmt, schema=schema) for p in shard_paths]
    merged = pl.concat(dfs, how="diagonal_relaxed")

    keys = [dedup_by] if isinstance(dedup_by, str) else list(dedup_by or [])
    if keys and all(k in merged.columns for k in keys):
        n_before = merged.height
        merged = merged.unique(subset=keys, keep="first", maintain_order=True)
        if merged.height != n_before:
            print(
                f"  Warning: dropped {n_before - merged.height} duplicate "
                f"{'/'.join(keys)} row(s) during merge."
            )

    merged_path = build_path(
        output_dir,
        uid,
        experiment_name,
        fmt,
        kind=kind,
        include_id=include_id,
    )
    write_frame(merged, merged_path, fmt, nested_columns=nested_columns)

    print(f"\n{'=' * 60}")
    print("  Merge complete.")
    print(f"  Shards merged : {n_shards}")
    print(f"  Total rows    : {merged.height}")
    print(f"  Output        : {merged_path}")
    print(f"{'=' * 60}\n")

    if delete_shards:
        for p in shard_paths:
            os.remove(p)
    return merged
