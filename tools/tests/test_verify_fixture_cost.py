# SPDX-License-Identifier: Apache-2.0
"""lane fixtures-fast (2026-12-08): tools/ops/verify_fixture_cost.py scores a verify lane from what it declares
(elements x iterations x folds x grid) and flags a large fixture, a large iteration product, a long literal array and
an iteration parameter left at a large schema default. Pure functions of their inputs; the last case reads the
committed conformance files once.

    python3 -m pytest -q tools/tests/test_verify_fixture_cost.py

The cases are independent: pytest-xdist splits them (`-n auto`) when it is installed.
"""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OPS = ROOT / "tools" / "ops"


def _load():
    spec = importlib.util.spec_from_file_location("verify_fixture_cost", OPS / "verify_fixture_cost.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


FIXTURES = {"shared": {"rows": 12, "cols": 3, "x": [0.0] * 36, "y": [0.0] * 12, "y_codes": [0] * 12, "classes": 2}}


def _ctx(est_defaults=None, fn_defaults=None):
    return {"fixtures": FIXTURES, "est_defaults": est_defaults or {}, "fn_defaults": fn_defaults or {},
            "elements": 4096, "iterations": 64, "literal_bytes": 2048}


def _generic(name, construct=(), fit=()):
    return {"name": name, "fixture": "shared", "construct": list(construct), "fit_keywords": list(fit), "digest": True}


def test_generic_lane_counts_the_fixture_and_its_iterations():
    m = _load()
    e = _generic("Forest", [{"param": "n_estimators", "kind": "int", "value": 4},
                            {"param": "max_depth", "kind": "int", "value": 3}])
    row = m.score_lane(("estimator:Forest", "estimator", {"name": "Forest", "generic": e},
                        _ctx({"Forest": ("forest", {"n_estimators": 100, "max_depth": None})})))
    assert row["elements"] == 12 * 3 + 12
    assert row["iterations"] == {"n_estimators": 4}
    assert row["sizes"] == {"max_depth": 3}
    assert row["score"] == 48 * 4
    assert row["flags"] == []
    assert row["family"] == "forest"


def test_a_large_default_is_counted_and_flagged():
    m = _load()
    e = _generic("Forest")
    row = m.score_lane(("estimator:Forest", "estimator", {"name": "Forest", "generic": e},
                        _ctx({"Forest": ("forest", {"n_estimators": 100})})))
    assert row["iterations"] == {"n_estimators": 100}
    assert "default" in row["flags"] and "iterations" in row["flags"]
    assert row["defaults_large"] == [["n_estimators", 100]]


def test_a_stopped_solvers_ceiling_is_listed_not_flagged():
    m = _load()
    stopped = {"max_iter": 1000, "tol": 1e-4, m.STOPPED: True}
    row = m.score_lane(("estimator:L", "estimator", {"name": "L", "generic": _generic("L")},
                        _ctx({"L": ("linear", stopped)})))
    assert row["iterations"] == {"max_iter": 1000}
    assert row["defaults_tol"] == [["max_iter", 1000]]
    assert row["flags"] == []
    # without a stopping rule the same default is a fixed count: flagged
    row = m.score_lane(("estimator:T", "estimator", {"name": "T", "generic": _generic("T")},
                        _ctx({"T": ("tsne", {"max_iter": 1000})})))
    assert set(row["flags"]) == {"default", "iterations"}


def test_schema_defaults_marks_a_stopping_rule(tmp_path):
    m = _load()
    path = tmp_path / "fam.json"
    path.write_text('{"estimators": [{"name": "A", "params": [{"name": "max_iter", "default": 300}, '
                    '{"name": "tol", "default": 0.001}]}, {"name": "B", "params": [{"name": "n_estimators", '
                    '"default": 100}]}], "module": "fam", "functions": [{"name": "f", "params": []}]}')
    family, estimators, functions, allow = m.schema_defaults(str(path))
    assert family == "fam"
    assert estimators["A"][m.STOPPED] is True and estimators["A"]["max_iter"] == 300
    assert m.STOPPED not in estimators["B"]
    assert functions == {"fam.f": {}}
    assert allow == {}


def test_allowances_are_read_from_every_place(tmp_path):
    m = _load()
    path = tmp_path / "fam.json"
    path.write_text('{"module": "fam", "estimators": [{"name": "A", "cost_allow": "why A", "params": []}, '
                    '{"name": "B", "conformance_verify": {"cost_allow": "why B"}, "params": []}], '
                    '"lanes": [{"lane": "graph.x", "cost_allow": "why x"}], '
                    '"functions": [{"name": "f", "cost_allow": "why f", "params": []}, '
                    '{"name": "g", "conformance": {"verify": {"cost_allow": "why g"}}, "params": []}]}')
    allow = m.schema_defaults(str(path))[3]
    assert allow == {"estimator:A": "why A", "estimator:B": "why B", "estimator:graph.x": "why x",
                     "function:fam.f": "why f", "function:fam.g": "why g"}


def test_an_allowed_lane_is_listed_not_flagged():
    m = _load()
    ctx = _ctx({"T": ("tsne", {"max_iter": 1000})})
    ctx["allow"] = {"estimator:T": "both phases"}
    row = m.score_lane(("estimator:T", "estimator", {"name": "T", "generic": _generic("T")}, ctx))
    assert row["flags"] == []
    assert row["allowed"] == "both phases" and set(row["allowed_flags"]) == {"default", "iterations"}


def test_sampler_draws_add_and_explicit_ceilings_beside_eps_are_stopped():
    m = _load()
    e = _generic("S", [{"param": "num_warmup", "kind": "int", "value": 20},
                       {"param": "num_samples", "kind": "int", "value": 20}])
    row = m.score_lane(("estimator:S", "estimator", {"name": "S", "generic": e}, _ctx()))
    assert row["iteration_product"] == 40 and row["flags"] == []
    case = {"values": [{"key": "max_iter", "kind": "int", "integer": 200000}], "arrays": []}
    row = m.score_lane(("function:p.c", "function", {"name": "p.c", "form": "case", "case": case},
                        _ctx(fn_defaults={"p.c": ("functions/p", {"max_iter": 20000, "eps_abs": 1e-6,
                                                                  m.STOPPED: True})})))
    assert row["defaults_tol"] == [["max_iter", 200000]]
    assert row["flags"] == []


def test_read_times_from_the_smoke_and_the_evidence_document(tmp_path):
    m = _load()
    smoke = tmp_path / "smoke.txt"
    smoke.write_text("capi_smoke: verify lane TSNE kind 0 outcome owed digest " + "a" * 64 + " expected - ms 12.500\n"
                     "capi_smoke: verify lane metrics.r2_score kind 1 outcome matched digest - expected - ms 0.250\n"
                     "capi_smoke: verify lane Old kind 0 outcome owed digest - expected -\n")
    assert m.read_times(str(smoke)) == {"estimator:TSNE": 12.5, "function:metrics.r2_score": 0.25}
    doc = tmp_path / "doc.json"
    doc.write_text('{"cells": [{"lane": "TSNE", "kind": 0, "ns": 3000000}, {"lane": "f.g", "kind": 1, "ns": 1000}]}')
    assert m.read_times(str(doc)) == {"estimator:TSNE": 3.0, "function:f.g": 0.001}
    rows = [{"lane": "estimator:TSNE", "family": "tsne", "elements": 48, "iterations": {}, "folds": 1, "grid": 1,
             "calls": 1, "score": 48, "flags": [], "arrays": []}]
    lines = m.timed_lines(rows, {"estimator:TSNE": 3.0, "estimator:Gone": 9.0}, 5)
    assert lines[0].strip().startswith("9.000 ms") and "not in this table" in lines[0]
    assert "estimator:TSNE" in lines[1]
    assert lines[-1].startswith("verify_fixture_cost --times: 2 timed lanes")


def test_a_small_default_is_counted_not_flagged():
    m = _load()
    row = m.score_lane(("estimator:K", "estimator", {"name": "K", "generic": _generic("K")},
                        _ctx({"K": ("kmeans", {"n_init": 3, "cv": 5})})))
    assert row["iterations"] == {"n_init": 3}
    assert row["folds"] == 5
    assert row["flags"] == []


def test_function_case_arrays_and_long_literal():
    m = _load()
    case = {"values": [{"key": "max_iter", "kind": "int", "integer": 20}],
            "arrays": [{"key": "x", "dtype": "F32", "rows": 1000, "cols": 5, "data": [0.125] * 5000}]}
    row = m.score_lane(("function:f.g", "function", {"name": "f.g", "form": "case", "case": case},
                        _ctx(fn_defaults={"f.g": ("functions/f", {"max_iter": 500})})))
    assert row["elements"] == 5000
    assert row["iterations"] == {"max_iter": 20}
    assert set(row["flags"]) == {"elements", "literal"}


def test_verify_form_calls_ramp_and_grid():
    m = _load()
    v = {"makes": [], "refs": [], "estimator": "S", "fit_method": "fit", "construct": [], "fixture": "shared",
         "grid": [{"key": "alpha", "values": [1, 2, 3], "dict": 0}], "fit_keywords": [
             {"param": "epochs", "kind": "int", "value": 2}],
         "call": None,
         "calls": [{"method": "add", "arrays": [{"key": "w", "fill": "ramp", "shape": [4, 8]}]},
                   {"method": "step", "keywords": {"steps": 3},
                    "arrays": [{"key": "x", "from": "x"}], "digest": True}]}
    row = m.score_lane(("estimator:S", "estimator", {"name": "S", "verify": v}, _ctx()))
    assert row["calls"] == 2
    assert row["grid"] == 3
    assert row["iterations"] == {"epochs": 2, "steps": 3}
    assert row["elements"] == 48 + 32 + 36
    assert row["score"] == 116 * 6 * 3


def test_function_lane_selection_skips_refusals_fast_and_device_cases():
    m = _load()
    doc = {"functions": [
        {"function": "a.b", "cases": [{"refusal": {"text": "x"}}, {"column": "gpu_fast", "values": []},
                                      {"values": [{"key": "device", "kind": "str", "text": "cpu"}]},
                                      {"values": [], "arrays": [], "tag": "chosen"}]},
        {"function": "a.c", "skip": "c_pending", "cases": [{"values": []}]},
        {"function": "a.d", "cases": [], "verify": {"calls": []}}]}
    specs = m.function_lane_specs(doc)
    assert [s[0] for s in specs] == ["function:a.b", "function:a.d"]
    assert specs[0][2]["case"].get("tag") == "chosen"
    assert specs[1][2]["form"] == "verify"


def test_estimator_lane_selection_follows_the_table():
    m = _load()
    doc = {"estimators": [{"name": "A", "digest": True}, {"name": "B", "skip": "spec"},
                          {"name": "C", "skip": "spec", "verify": {"fixture": "shared"}},
                          {"name": "D", "digest": False}],
           "verify_lanes": [{"name": "graph.x", "verify": {"fixture": "shared"}}]}
    assert [s[0] for s in m.estimator_lane_specs(doc)] == ["estimator:A", "estimator:C", "estimator:graph.x"]


def test_summary_and_the_repository_files_parse():
    m = _load()
    conformance = m.read_committed(m.CONFORMANCE)
    functions = m.read_committed(m.FUNCTION_CONFORMANCE)

    class Args:
        elements, iterations, literal_bytes = 4096, 64, 2048

    rows = m.rows_for(conformance, functions, {}, {}, Args, 1)
    assert len(rows) > 500
    assert all(r["score"] >= 1 for r in rows)
    assert m.summary(rows).startswith("verify_fixture_cost: %d lanes" % len(rows))
