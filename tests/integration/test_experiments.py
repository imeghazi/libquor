"""Experiment orchestration, sharding, merging and file I/O (numpy runner only)."""

import contextlib
import io
import json
import os
import warnings

import polars as pl
import pytest

from quantum_or_lib.algorithms.optimizers.gradient_descent import GradientDescent
from quantum_or_lib.algorithms.optimizers.gradients.finite_difference import FiniteDifference
from quantum_or_lib.algorithms.qaoa import QAOA
from quantum_or_lib.algorithms.qmf import QMF
from quantum_or_lib.core.output import OutputLevel
from quantum_or_lib.experiments import (
    AlgorithmConfig,
    Experiment,
    MetricsConfig,
    merge_experiment,
    read_merged,
    sharding,
    sweep,
)
from quantum_or_lib.io import frames
from quantum_or_lib.io.format import OutputFormat
from support.problems import GroverSearch, MaxCut


@contextlib.contextmanager
def quiet():
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        yield


def _qaoa_config(**tags):
    return AlgorithmConfig(
        cls=QAOA,
        init_kwargs={"optimizer": GradientDescent(FiniteDifference(eps=1e-3), lr=0.1)},
        run_kwargs={"p": 1, "max_eval": 2, "num_shots": 64},
        tags=tags,
    )


def assert_no_failed_runs(df):
    """Experiment records a crashing run as a NaN row with extra.error: surface it."""
    errors = [e for e in df["extra"].to_list() if e and '"error"' in e]
    assert not errors, errors[0]


def _experiment(tmp_path, numpy_runner, **kw):
    defaults = dict(
        algorithms=[_qaoa_config()],
        runner=numpy_runner,
        problem=MaxCut(instance_id="g0"),
        n_runs_per_instance=2,
        optimum="exact",
        metrics=MetricsConfig(final_params=True, final_counts=True),
        output_dir=str(tmp_path),
        output_level=OutputLevel.SILENT,
        experiment_name="unit",
        run_tag="tag1",
    )
    defaults.update(kw)
    return Experiment(**defaults)


def test_experiment_runs_and_records(tmp_path, numpy_runner):
    with quiet():
        df = _experiment(tmp_path, numpy_runner).run()
    assert_no_failed_runs(df)
    assert df.height == 2
    assert df["run_index"].to_list() == [0, 1]
    assert set(df["instance_id"]) == {"g0"}
    assert (df["optimal_cost"] == 2).all()
    assert (df["final_best_cost"] >= 2).all()
    assert df["num_qubits"].to_list() == [4, 4]
    files = [os.path.join(d, f) for d, _, fs in os.walk(tmp_path) for f in fs]
    assert any(f.endswith(".parquet") for f in files), files


def test_experiment_merge_round_trip(tmp_path, numpy_runner):
    exp = _experiment(tmp_path, numpy_runner)
    items = exp.all_work_items()
    shards = [sharding.round_robin(items, i, 2) for i in range(2)]
    with quiet():
        for i, part in enumerate(shards):
            exp.run(work_items=part, shard_id=i, n_shards=2)
    exp_dir = os.path.join(str(tmp_path), "tag1", exp.experiment_name)
    assert os.path.isdir(exp_dir), os.listdir(tmp_path / "tag1")
    merge_experiment(exp_dir)
    merged = read_merged(exp_dir)
    assert_no_failed_runs(merged)
    assert merged.height == len(items) == 2
    assert sorted(merged["run_index"].to_list()) == [0, 1]


@pytest.mark.parametrize("strategy", [sharding.round_robin, sharding.by_instance])
def test_sharding_partitions_work(tmp_path, numpy_runner, strategy):
    exp = _experiment(
        tmp_path, numpy_runner, problem=None,
        problem_factory=lambda seed: MaxCut(instance_id=f"s{seed}"), n_instances=3,
    )
    items = exp.all_work_items()
    assert len(items) == 3 * 2
    parts = [strategy(items, i, 3) for i in range(3)]
    flat = [it for p in parts for it in p]
    assert len(flat) == len(items)
    assert sorted(map(repr, flat)) == sorted(map(repr, items))
    if strategy is sharding.by_instance:  # an instance never spans two shards
        owners = {}
        for k, part in enumerate(parts):
            for it in part:
                assert owners.setdefault(it.instance_id, k) == k


def test_by_instance_refuses_more_shards_than_instances(tmp_path, numpy_runner):
    exp = _experiment(tmp_path, numpy_runner)
    with pytest.raises(ValueError):
        sharding.by_instance(exp.all_work_items(), 0, 2)


def test_experiment_with_grover_and_sweep(tmp_path, numpy_runner):
    configs = sweep(
        QMF,
        {"num_shots": {"few": 60, "many": 120}},
        base_init_kwargs={"feasibility_fn": GroverSearch.feasibility},
        base_run_kwargs={"initial_threshold": 8},
    )
    assert [c.name for c in configs] == ["QMF-few", "QMF-many"]
    assert [c.run_kwargs["num_shots"] for c in configs] == [60, 120]
    with quiet():
        df = _experiment(tmp_path, numpy_runner, algorithms=configs, problem=GroverSearch(instance_id="g"),
                         n_runs_per_instance=1).run()
    assert_no_failed_runs(df)
    assert sorted(df["algorithm"].to_list()) == ["QMF-few", "QMF-many"]
    # QMF reaches the optimum (0) for ~75-80% of seeds, with either sampler:
    # only check that it never ends above its initial threshold.
    assert (df["final_best_cost"] <= 8).all()


def test_experiment_requires_exactly_one_instance_source(tmp_path, numpy_runner):
    with pytest.raises(ValueError):
        _experiment(tmp_path, numpy_runner, problem=None)
    with pytest.raises(ValueError):
        _experiment(tmp_path, numpy_runner, problems=[MaxCut()])
    with pytest.raises(ValueError):
        _experiment(tmp_path, numpy_runner, optimum="magic")


def test_algorithm_config_ids_are_stable():
    a, b = _qaoa_config(enc="x"), _qaoa_config(enc="x")
    c = _qaoa_config(enc="y")
    assert a.config_id == b.config_id != c.config_id
    assert a.name == "QAOA-x"


# --------------------------------------------------------------------------
# io.frames
# --------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", [OutputFormat.PARQUET, OutputFormat.JSON])
def test_frame_round_trip(tmp_path, fmt):
    df = pl.DataFrame({"a": [1, 2], "b": ["x", "y"], "c": [[1.0, 2.0], [3.0]]})
    path = str(tmp_path / f"f.{fmt.value}")
    frames.write_frame(df, path, fmt)
    back = frames.read_frame(path)
    assert back.select("a", "b").equals(df.select("a", "b"))
    assert back["c"].to_list() == df["c"].to_list()


def test_csv_keeps_flat_columns_and_encodes_nested_ones(tmp_path):
    df = pl.DataFrame({"a": [1], "c": [[1.0, 2.0]]})
    path = str(tmp_path / "f.csv")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", frames.CsvFidelityWarning)
        frames.write_frame(df, path, OutputFormat.CSV, nested_columns=("c",))
    back = frames.read_frame(path)
    assert back["a"].to_list() == [1]
    assert json.loads(back["c"][0]) == [1.0, 2.0]


def test_jsonl_backup_and_recovery(tmp_path):
    path = str(tmp_path / "live.jsonl")
    for i in range(3):
        frames.append_jsonl({"i": i, "v": [i, i + 1]}, path)
    with open(path, "a") as fh:
        fh.write('{"i": 99, "v": [')  # torn write from a crash
    rec = frames.recover_from_jsonl(path)
    rows = rec.to_dicts() if hasattr(rec, "to_dicts") else list(rec)
    assert [r["i"] for r in rows] == [0, 1, 2]


# --------------------------------------------------------------------------
# Classical ILP ground truth
# --------------------------------------------------------------------------


def test_ilp_solves_maxcut():
    pytest.importorskip("pyomo")
    pytest.importorskip("highspy")
    prob = MaxCut()
    with quiet():
        res = prob.solve_ilp(output_level=OutputLevel.SILENT)
    assert res["is_opt"]
    assert res["objective"] == 2
    assert prob.cost(res["decoded"]) == prob.solve_exactly()["cost"] == 2


def test_pyomo_solver_reports_an_infeasible_model():
    """appsi_highs raises on an infeasible model unless solutions are loaded by hand."""
    pyo = pytest.importorskip("pyomo.environ")
    pytest.importorskip("highspy")
    from quantum_or_lib.classical_solvers import PyomoSolver

    model = pyo.ConcreteModel()
    model.x = pyo.Var(domain=pyo.Binary)
    model.objective = pyo.Objective(expr=model.x)
    model.infeasible = pyo.Constraint(expr=model.x >= 2)
    with quiet():
        res = PyomoSolver().solve(model, output_level=OutputLevel.SILENT)
    assert res["status"] == "Infeasible"
    assert res["objective"] is None


@pytest.mark.xfail(
    strict=True,
    reason="BUG Experiment._run_ilp reads result['cost'] but PyomoSolver/solve_ilp "
    "return 'objective'; the KeyError is swallowed and optimal_cost stays null",
)
def test_experiment_with_ilp_optimum(tmp_path, numpy_runner):
    pytest.importorskip("pyomo")
    pytest.importorskip("highspy")
    with quiet():
        df = _experiment(tmp_path, numpy_runner, optimum="ilp", n_runs_per_instance=1).run()
    assert df["optimal_cost"].to_list() == [2.0]


def test_concurrent_manifest_and_frame_writes(tmp_path, numpy_runner):
    """Every SLURM task writes the manifest at start-up: simultaneous writers
    must neither fail (a shared .tmp file made os.replace raise
    FileNotFoundError in all but one) nor leave temporary files behind."""
    import glob
    import threading

    experiments = [_experiment(tmp_path, numpy_runner) for _ in range(16)]
    df = pl.DataFrame({"a": list(range(1000))})
    frame_path = str(tmp_path / "frame.parquet")
    barrier = threading.Barrier(len(experiments))
    errors = []

    def write(exp):
        try:
            for _ in range(20):
                barrier.wait()
                exp.write_metadata(extra={"spec": {"x": 1}}, overwrite=True)
                frames.write_frame(df, frame_path)
        except Exception as e:  # noqa: BLE001
            errors.append(e)
            barrier.abort()

    threads = [threading.Thread(target=write, args=(e,)) for e in experiments]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors[0]
    assert not glob.glob(str(tmp_path / "**" / "*.tmp"), recursive=True)
    assert pl.read_parquet(frame_path).equals(df)
