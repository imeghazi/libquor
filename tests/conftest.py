"""
Shared pytest configuration.

Runner selection
----------------
Tests that take the `runner` fixture run once per selected runner:

    pytest                          # every runner whose extra is installed
    pytest --runners=numpy          # numpy only (fast, no optional deps)
    pytest --runners=aer,myqlm      # these runners; fail if one is missing
    pytest -m runner --runners=ibm  # only the runner-dependent tests

Every test using the `runner` fixture is marked `runner` automatically, so a
CI job dedicated to one backend runs `pytest -m runner --runners=<name>`.
"""

import contextlib
import io
import random

import numpy as np
import pytest

from support.runners import RUNNERS


def pytest_addoption(parser):
    parser.addoption(
        "--runners",
        default="auto",
        help=(
            "Comma-separated runners to test: "
            + ", ".join(RUNNERS)
            + ". 'auto' (default) = every runner whose extra is installed; "
            "'all' = every runner, failing if one is missing."
        ),
    )


def _selected_runners(config) -> list[str]:
    opt = config.getoption("--runners")
    if opt == "auto":
        return [n for n, s in RUNNERS.items() if s.available()]
    names = list(RUNNERS) if opt == "all" else [n.strip() for n in opt.split(",") if n.strip()]
    unknown = [n for n in names if n not in RUNNERS]
    if unknown:
        raise pytest.UsageError(f"Unknown runner(s) {unknown}; choose from {list(RUNNERS)}.")
    missing = [n for n in names if not RUNNERS[n].available()]
    if missing:
        raise pytest.UsageError(
            "Runner(s) explicitly requested but not installed: "
            + ", ".join(f"{n} (extra '{RUNNERS[n].extra}')" for n in missing)
        )
    return names


def pytest_configure(config):
    config.addinivalue_line("markers", "runner: test parametrised over the selected runners")
    config.addinivalue_line("markers", "slow: long-running test")
    config._qol_runners = _selected_runners(config)


def pytest_report_header(config):
    return f"runners: {', '.join(config._qol_runners) or '(none)'}"


def pytest_generate_tests(metafunc):
    if "runner_name" in metafunc.fixturenames:
        metafunc.parametrize("runner_name", metafunc.config._qol_runners, scope="session")


def pytest_collection_modifyitems(config, items):
    for item in items:
        if "runner_name" in getattr(item, "fixturenames", ()):
            item.add_marker(pytest.mark.runner)


_RUNNER_CACHE: dict = {}


@pytest.fixture(scope="session")
def runner_spec(runner_name):
    return RUNNERS[runner_name]


@pytest.fixture
def runner(runner_spec):
    """A built runner instance, cached for the session (construction can be slow)."""
    if runner_spec.name not in _RUNNER_CACHE:
        with contextlib.redirect_stdout(io.StringIO()):
            _RUNNER_CACHE[runner_spec.name] = runner_spec.factory()
    return _RUNNER_CACHE[runner_spec.name]


@pytest.fixture
def numpy_runner():
    from quantum_or_lib.runners.numpy_runner import NumpyFastRunner

    with contextlib.redirect_stdout(io.StringIO()):
        return NumpyFastRunner()


@pytest.fixture(autouse=True)
def _seed():
    """Deterministic randomness for every test (numpy runner, QMF, initial params)."""
    np.random.seed(1234)
    random.seed(1234)
