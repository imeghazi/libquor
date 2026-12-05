"""
quantum_or_lib/io/format.py

Output file formats and format inference from a file extension.
"""

import os
from enum import Enum


class OutputFormat(str, Enum):
    """Supported tabular output formats.

    PARQUET preserves nested list/struct columns and all dtypes.
    CSV is flat only (nested columns must be JSON-stringified, see frames).
    JSON is a single JSON array of records, full fidelity.
    """

    PARQUET = "parquet"
    CSV = "csv"
    JSON = "json"


def infer_format(path: str) -> OutputFormat:
    """
    Infer the OutputFormat from a file extension.

    Args:
        path: file path (or name) carrying a recognised extension.

    Returns:
        The matching OutputFormat.

    Raises:
        ValueError: if the extension is not a supported format.
    """
    ext = os.path.splitext(path)[1].lstrip(".").lower()
    try:
        return OutputFormat(ext)
    except ValueError:
        raise ValueError(
            f"Cannot infer output format from extension '{ext}' in {path!r}."
        ) from None
