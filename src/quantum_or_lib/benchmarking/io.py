"""
quantum_or_lib/benchmarking/io.py

All disk I/O for benchmark records: canonical output path construction,
writing final output (Parquet/CSV/JSON), live JSONL backup during a run,
loading results back, and merging shards.

This is the only module in quantum_or_lib.benchmarking that touches disk.
Benchmark.run() delegates all of the above to functions here, so file
naming can never drift between what Benchmark writes and what merge_shards
expects to find.

Nested columns (histories, optimal_params — see _record.SCHEMA) are native
Python objects in records. Parquet and JSON preserve them as-is. CSV has
no nested type, so those columns are JSON-stringified on write — this
module warns loudly about it, since it's easy to silently lose the ability
to do per-iteration analysis, and large histories/counts columns bloat CSV
badly.
"""

import json
import os
import warnings
from pathlib import Path

import polars as pl

from quantum_or_lib.benchmarking._record import (
    INFLUENCE_SCHEMA,
    NESTED_COLUMNS,
    RUNS_SCHEMA,
)
from quantum_or_lib.benchmarking.config import OutputFormat


class CsvFidelityWarning(UserWarning):
    """Raised when writing to CSV would flatten nested/list columns."""


# ------------------------------------------------------------------
# Canonical output paths
# ------------------------------------------------------------------

_SCHEMAS = {"runs": RUNS_SCHEMA, "influence": INFLUENCE_SCHEMA}


def _get_schema(df_type):
    try:
        return _SCHEMAS[df_type]
    except KeyError:
        raise ValueError(
            f"df_type must be one of {list(_SCHEMAS)}, got {df_type!r}"
        ) from None


def build_path(
    output_dir: str,
    uid: str,
    experiment_name: str,
    ext: str,
    *,
    kind: str = "runs",  # "runs" | "influence"
    shard_id: int | None = None,  # None -> fichier mergé
    n_shards: int | None = None,
) -> str:
    """
    {uid}-{experiment_name}-{kind}-{shard}_of_{n}.{ext}   (shard)
    {uid}-{experiment_name}-{kind}-merged.{ext}           (merge)
    """
    if shard_id is None:
        tail = "merged"
    else:
        width = len(str(n_shards))
        tail = f"{shard_id + 1:0{width}d}_of_{n_shards}"
    parts = [uid, experiment_name, kind, tail]
    return os.path.join(output_dir, "-".join(p for p in parts if p) + f".{ext}")


# ------------------------------------------------------------------
# Writing final output
# ------------------------------------------------------------------


def write_records(records, path, df_type, fmt=OutputFormat.PARQUET):
    schema = _get_schema(df_type)
    df = (
        pl.DataFrame(records, schema=schema) if records else pl.DataFrame(schema=schema)
    )
    write_frame(df, path, fmt)
    return df


def write_frame(df: pl.DataFrame, path: str, fmt: OutputFormat) -> None:
    tmp = path + ".tmp"
    if fmt == OutputFormat.PARQUET:
        df.write_parquet(tmp)
    elif fmt == OutputFormat.CSV:
        _write_csv(df, tmp)
    elif fmt == OutputFormat.JSON:
        df.write_json(tmp)  # ou write_ndjson, à aligner avec load_records
    else:
        raise ValueError(f"Unsupported output format: {fmt}")
    os.replace(tmp, path)


def _write_json(records: list[dict], path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(records, f)


def _write_csv(df: pl.DataFrame, path: str):
    """
    Writes a DataFrame to CSV, JSON-stringifying nested columns first.

    Warns whenever a nested column is present in the schema, since CSV
    loses the ability to reload it as a typed list/struct without an
    extra parsing step, and large histories columns bloat the CSV badly.
    """
    present_nested = [c for c in NESTED_COLUMNS if c in df.columns]

    if present_nested:
        warnings.warn(
            f"Writing to CSV flattens nested columns to JSON strings: "
            f"{present_nested}. This is lossy for downstream tooling "
            f"(no native list/struct type in CSV) and can produce very "
            f"large files if histories are enabled. Use OutputFormat.PARQUET "
            f"for full fidelity and smaller files.",
            CsvFidelityWarning,
            stacklevel=3,
        )
        df = df.with_columns(
            [
                pl.col(c).map_elements(
                    lambda v: json.dumps(v) if v is not None else None,
                    return_dtype=pl.Utf8,
                )
                for c in present_nested
            ]
        )

    df.write_csv(path)


# ------------------------------------------------------------------
# Live JSONL backup (write-as-you-go, crash safety)
# ------------------------------------------------------------------


def append_jsonl(record: dict, path: str):
    """
    Appends a single record to a JSONL backup file.

    Unlike Parquet (a columnar format with no native append — writing
    requires the full dataset and a closing footer), JSONL supports
    constant-cost appends and remains line-readable even if the process
    crashes mid-run and the file is truncated.
    """
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def recover_from_jsonl(path: str) -> list[dict]:
    """
    Reads back all complete records from a JSONL backup file, e.g. after a
    crash prevented the final Parquet/CSV/JSON write. Skips a trailing
    partial line if the file was truncated mid-write.

    Args:
        path: JSONL backup file path.

    Returns:
        List of record dicts, in the order they were written.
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
                break  # truncated trailing line from a mid-write crash
    return records


def jsonl_to_parquet(input_path, output_path=None):
    input_path = Path(input_path)
    output_path = (
        Path(output_path) if output_path else input_path.with_suffix(".parquet")
    )
    records = recover_from_jsonl(input_path)
    pl.from_dicts(records, infer_schema_length=None).write_parquet(output_path)


# ------------------------------------------------------------------
# Loading
# ------------------------------------------------------------------


def read_merged(
    output_dir, uid, experiment_name, kind, fmt=OutputFormat.PARQUET
) -> pl.DataFrame:
    path = build_path(output_dir, uid, experiment_name, fmt.value, kind=kind)
    return load_records(path, kind, fmt=fmt)


def read_shard(
    output_dir, uid, experiment_name, kind, shard_id, n_shards, fmt=OutputFormat.PARQUET
) -> pl.DataFrame:
    path = build_path(
        output_dir,
        uid,
        experiment_name,
        fmt.value,
        kind=kind,
        shard_id=shard_id,
        n_shards=n_shards,
    )
    return load_records(path, kind, fmt=fmt)


def load_records(
    path: str, df_type: str, fmt: OutputFormat | None = None
) -> pl.DataFrame:
    """
    Loads run records from disk into a DataFrame.

    Args:
        path: file to load.
        fmt:  format to assume. If None, inferred from the file extension.

    Returns:
        Polars DataFrame. For Parquet/JSON, nested columns (histories,
        optimal_params) come back typed as list/struct. For CSV, they come
        back as JSON strings (call json.loads per-row if you need them
        structured) — CSV round trips are inherently lossy on nested data
        and this function does not silently re-parse them.
    """
    fmt = fmt or _infer_format(path)
    if df_type == "runs":
        SCHEMA = RUNS_SCHEMA
    elif df_type == "influence":
        SCHEMA = INFLUENCE_SCHEMA
    else:
        raise ValueError("Not Implemented.")

    if fmt == OutputFormat.PARQUET:
        return pl.read_parquet(path)
    if fmt == OutputFormat.JSON:
        with open(path, encoding="utf-8") as f:
            records = json.load(f)
        return (
            pl.DataFrame(records, schema=SCHEMA)
            if records
            else pl.DataFrame(schema=SCHEMA)
        )
    if fmt == OutputFormat.CSV:
        return pl.read_csv(path)
    raise ValueError(f"Unsupported output format: {fmt}")


def _infer_format(path: str) -> OutputFormat:
    ext = os.path.splitext(path)[1].lstrip(".").lower()
    try:
        return OutputFormat(ext)
    except ValueError:
        raise ValueError(
            f"Cannot infer format from extension '{ext}' in {path!r}; "
            f"pass fmt= explicitly."
        )


# ------------------------------------------------------------------
# Merging shards
# ------------------------------------------------------------------


def merge_shards(
    output_dir: str,
    uid: str,
    experiment_name: str,
    n_shards: int,
    df_type: str,
    fmt: OutputFormat = OutputFormat.PARQUET,
    delete_shards: bool = False,
) -> pl.DataFrame:
    """
    Merges all shard output files for a given uid/experiment/n_shards into
    a single unified file. Uses build_output_path for both locating shard
    files and naming the merged output, so naming can never drift from
    what Benchmark.run() actually wrote.

    Args:
        output_dir:      directory containing the shard files.
        uid:              run identifier used when the shards were produced
                          (same value passed to Benchmark's run_tag / used
                          as `uid` in build_output_path calls).
        experiment_name:  experiment name used when the shards were produced.
        n_shards:         total number of shards expected. Every shard file
                          from 0 to n_shards-1 is checked for explicitly, so
                          a missing shard raises rather than silently
                          producing an incomplete merge.
        fmt:              format the shards were written in.
        delete_shards:    if True, deletes individual shard files after a
                          successful merge.

    Returns:
        The merged Polars DataFrame.

    Raises:
        FileNotFoundError: if any expected shard file (0..n_shards-1) is missing.
    """
    shard_paths = []
    missing = []
    for shard_id in range(n_shards):
        p = build_path(
            output_dir,
            uid,
            experiment_name,
            fmt.value,
            kind=df_type,
            shard_id=shard_id,
            n_shards=n_shards,
        )
        if os.path.exists(p):
            shard_paths.append(p)
        else:
            missing.append(p)

    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)}/{n_shards} shard file(s) for uid={uid!r}, "
            f"experiment={experiment_name!r} in {output_dir}: {missing}"
        )

    dfs = [load_records(p, df_type, fmt=fmt) for p in shard_paths]
    merged = pl.concat(dfs, how="diagonal_relaxed")

    # Dedup safety net: in case a shard was re-run and files were not cleaned up.
    if "run_id" in merged.columns:
        n_before = merged.height
        merged = merged.unique(subset=["run_id"], keep="first")
        if merged.height != n_before:
            print(
                f"  Warning: dropped {n_before - merged.height} duplicate "
                f"run_id(s) during merge."
            )

    merged_path = build_path(output_dir, uid, experiment_name, fmt.value, kind=df_type)
    write_frame(merged, merged_path, fmt)

    print(f"\n{'=' * 60}")
    print("  Merge complete.")
    print(f"  Shards merged : {n_shards}")
    print(f"  Total runs    : {merged.height}")
    print(f"  Output        : {merged_path}")
    print(f"{'=' * 60}\n")

    if delete_shards:
        for p in shard_paths:
            os.remove(p)

    return merged
