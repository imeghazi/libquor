"""
quantum_or_lib/utils/optional.py

Lazy loading of optional dependencies.

Optional packages (qiskit, pennylane, scipy, pyomo, ...) are never imported
at module level: the code that needs one calls `require()` at the point of
use. Importing the library therefore never fails because of a missing extra,
and using a feature without its extra raises a MissingDependencyError that
names the extra to install.

    from quantum_or_lib.utils.optional import require

    def solve(self):
        pyo = require("pyomo.environ", extra="ilp", feature="PyomoSolver")
        ...
"""

from __future__ import annotations

import importlib
from types import ModuleType


class MissingDependencyError(ImportError):
    """
    An optional dependency needed by a feature is not installed.

    Subclass of ImportError, so existing `except ImportError` code keeps
    working. The message names the extra that provides the package.

    Attributes:
        module:   module that could not be imported, e.g. "pyomo.environ".
        extra:    optional-dependency group providing it, e.g. "ilp", or None
                  when no extra declares it.
        feature:  what needed it, e.g. "PyomoSolver" (may be None).
        package:  distribution that declares the extra, e.g. "quantum-or-lib".
        pip_name: distribution to install when extra is None.
    """

    def __init__(
        self,
        module: str,
        extra: str | None,
        feature: str | None = None,
        package: str = "quantum-or-lib",
        pip_name: str | None = None,
    ):
        """
        Args:
            module:   module that could not be imported.
            extra:    optional-dependency group providing it, or None.
            feature:  what needed it, used in the message.
            package:  distribution that declares the extra.
            pip_name: distribution name when it differs from the module
                      (only used when extra is None).
        """
        self.module = module
        self.extra = extra
        self.feature = feature
        self.package = package
        top = module.split(".")[0]
        self.pip_name = pip_name or top
        what = feature or f"'{module}'"
        if extra is not None:
            how = (
                f"Install the '{extra}' extra: add `--extra {extra}` to your "
                f"`uv sync` command, or `pip install '{package}[{extra}]'`."
            )
        else:
            how = f"Install it with `uv pip install {self.pip_name}`."
        super().__init__(
            f"{what} requires the optional package '{top}', which is not "
            f"installed.\n{how}",
            name=top,
        )


def require(
    module: str,
    extra: str | None,
    *,
    feature: str | None = None,
    package: str = "quantum-or-lib",
    pip_name: str | None = None,
) -> ModuleType:
    """
    Import an optional module, or raise MissingDependencyError.

    Only a missing package is translated: if the package is installed but
    fails to import (broken install, incompatible versions), the original
    ImportError propagates unchanged, since "install the extra" would be
    the wrong advice.

    Args:
        module:  dotted module path, e.g. "qiskit_aer" or "scipy.optimize".
        extra:    optional-dependency group that provides it, or None if no
                  extra declares it (the message then names pip_name).
        feature:  what needs it (class or function name), for the message.
        package:  distribution that declares the extra.
        pip_name: distribution to install when extra is None (defaults to
                  the top-level module name).

    Returns:
        The imported module.

    Raises:
        MissingDependencyError: if the package (top-level module) is absent.
        ImportError:            any other import failure, unchanged.
    """
    try:
        return importlib.import_module(module)
    except ModuleNotFoundError as exc:
        missing = (exc.name or "").split(".")[0]
        if missing != module.split(".")[0]:
            raise
        raise MissingDependencyError(
            module, extra, feature, package, pip_name
        ) from exc
