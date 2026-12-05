"""
quantum_or_lib/io/naming.py

The single, canonical file-naming convention shared by every part of the lib
(and the problems repos) that writes experiment artifacts. Keeping the naming
in one place guarantees that what a writer produces and what a reader (merge /
load) later looks for can never drift apart.
"""

import os
import re

_UNSAFE = re.compile(r"[^A-Za-z0-9._+=-]+")


def _clean(part) -> str:
    """One folder-name part: unsafe characters replaced by '-'."""
    return _UNSAFE.sub("-", str(part)).strip("-")


def experiment_label(prefix: str, algorithms=(), name_params: dict | None = None) -> str:
    """
    Build an experiment folder name from its parts.

        {prefix}_{algorithm classes joined by '+'}_{key}{value}...

    e.g. experiment_label("tsp_ifvqe", configs, {"size": 8})
         -> "tsp_ifvqe_FVQE+IterativeFVQE_size8"

    Args:
        prefix:      a readable label, e.g. the spec name (may be empty).
        algorithms:  AlgorithmConfig list; their distinct class names, in order.
        name_params: parameters that distinguish this experiment from its
                     siblings (e.g. the grid values of a spec point).

    Returns:
        The folder name ("experiment" if every part is empty).
    """
    classes = list(dict.fromkeys(a.cls.__name__ for a in algorithms))
    parts = [prefix, "+".join(classes)]
    parts += [f"{k}{v}" for k, v in (name_params or {}).items()]
    parts = [_clean(p) for p in parts if p not in (None, "")]
    return "_".join(p for p in parts if p) or "experiment"


def experiment_dir(output_dir: str, uid: str, experiment_name: str) -> str:
    """
    Return the per-experiment directory: ``{output_dir}/{uid}/{experiment_name}``.

    All artifacts of one experiment (run shards, merged output, metadata, and
    other sidecars) live together in that folder, so an experiment is a
    self-contained, self-describing folder; every experiment of one run (one
    uid) sits side by side under ``{output_dir}/{uid}``. Writers and readers
    must both go through this helper so they always agree on the location.

    Args:
        output_dir:      base output directory.
        uid:             run identifier (e.g. a submission timestamp).
        experiment_name: experiment folder name (see experiment_label).

    Returns:
        The experiment directory path; empty parts are skipped.
    """
    return os.path.join(output_dir, *(p for p in (uid, experiment_name) if p))


def build_path(
    output_dir,
    uid,
    experiment_name,
    ext,
    *,
    kind=None,
    shard_id=None,
    n_shards=None,
    leaf=None,
    include_id=True,
):
    """
    Build a canonical output file path.

    Two layouts are supported, selected by include_id:
        flat (include_id=True, the default):
            {output_dir}/{uid}-{experiment_name}-{kind}-{tail}.{ext}
        sub-folder (include_id=False):
            {output_dir}/{kind}-{tail}.{ext}   (caller already scoped
                                                output_dir via experiment_dir)

    Args:
        output_dir:      base directory the file is written into.
        uid:             run identifier, used only when include_id is True.
        experiment_name: experiment label, used only when include_id is True.
        ext:             file extension without the dot (e.g. "parquet"); an
                         OutputFormat enum is also accepted.
        kind:            logical kind tag, e.g. "runs". Only used when leaf is
                         None. Defaults to "runs".
        shard_id:        when set, the file is a shard named {i+1:0w}_of_{n}.
        n_shards:        total number of shards (required when shard_id set).
        leaf:            when given, replaces the {kind}-{tail} pair with this
                         single trailing segment (use "" for none), e.g. a
                         non-sharded sidecar such as "metadata".
        include_id:      when False, uid/experiment_name are omitted from the
                         filename.

    Returns:
        The joined path string.
    """
    ext = getattr(ext, "value", ext)
    parts = []
    if include_id:
        parts.append(uid)
        parts.append(experiment_name)
    if leaf is not None:
        if leaf:
            parts.append(leaf)
    else:
        kind = kind or "runs"
        if shard_id is None:
            tail = "merged"
        else:
            width = len(str(n_shards))
            tail = f"{shard_id + 1:0{width}d}_of_{n_shards}"
        parts.append(kind)
        parts.append(tail)
    parts = [p for p in parts if p not in (None, "")]
    return os.path.join(output_dir, "-".join(parts) + f".{ext}")


_SHARD_RE = re.compile(
    r"^(?P<kind>.+)-(?P<idx>\d+)_of_(?P<n>\d+)\.(?P<ext>parquet|csv|json)$"
)


def find_shard_groups(exp_dir: str) -> dict[tuple[str, str], int]:
    """
    Discover the tabular shard files in an experiment folder.

    Matches files named by build_path(..., include_id=False) with a shard id,
    i.e. ``{kind}-{i}_of_{n}.{parquet|csv|json}``. Non-tabular sidecars
    (``*.result.json``, ``*.error.txt``, ``*.jsonl``) are ignored.

    Args:
        exp_dir: experiment folder.

    Returns:
        {(kind, ext): n_shards} for every shard group found.
    """
    groups = {}
    for fname in sorted(os.listdir(exp_dir)):
        m = _SHARD_RE.match(fname)
        if not m or "." in m.group("kind"):
            continue
        groups[(m.group("kind"), m.group("ext"))] = int(m.group("n"))
    return groups
