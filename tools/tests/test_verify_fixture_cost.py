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
    conformance, functions = m.read_documents()

    class Args:
        elements, iterations, literal_bytes = 4096, 64, 2048

    rows = m.rows_for(conformance, functions, {}, {}, Args, 1)
    assert len(rows) > 500
    assert all(r["score"] >= 1 for r in rows)
    assert m.summary(rows).startswith("verify_fixture_cost: %d lanes" % len(rows))


# ---------------------------------------------------------------- lane w1352: the cost model is in no key; its corrections

def _form(**words):
    """A test file's verify form on the shared fixture, fitted by `fit`, with the words given."""
    v = {"makes": [], "refs": [], "estimator": "S", "fit_method": "fit", "fit_form": "xy", "before_fit": False,
         "gpu_only": False, "construct": [], "fixture": "shared", "grid": [], "fit_keywords": [], "call": None}
    v.update(words)
    return v


def _row(m, name, v, ctx=None):
    return m.score_lane(("estimator:" + name, "estimator", {"name": name, "verify": v, "lane_file": True},
                         ctx or _ctx()))


def test_a_columns_listing_reads_the_report_alone(tmp_path, capsys):
    """What a column's run reads is what its key holds: `--times REPORT [--slow] [--top K]` imports nothing of the cost
    model, and the model is in no runner list and no harness digest."""
    import re
    import sys
    m = _load()
    doc = tmp_path / "doc.json"
    doc.write_text('{"cells": [{"lane": "TSNE", "kind": 0, "ns": 30000000000}, {"lane": "f.g", "kind": 1, "ns": 1000}]}')
    sys.modules.pop("verify_cost_model", None)
    assert m.main(["--times", str(doc), "--slow", "--top", "5"]) == m.RC_SLOW
    assert "verify_cost_model" not in sys.modules
    out = capsys.readouterr().out.splitlines()
    assert out[0].strip() == "30000.000 ms  estimator:TSNE"
    assert [x for x in out if x.startswith("OVER BUDGET ")] == [
        "OVER BUDGET  30000.000 ms > %g ms  estimator:TSNE" % m.SLOW_MS]
    assert "verify_fixture_cost --slow: 1 lanes over" in "\n".join(out)
    base = (ROOT / "tools" / "release_tool" / "base.py").read_text()
    for name in ("COLUMN_RUNNER", "SMOKE_RUNNER", "MAC_SMOKE_RUNNER", "FAST_RUNNER"):
        assert "verify_cost_model" not in base[base.index(name + " = ("):].split(")", 1)[0], name
    changed = (ROOT / "tools" / "release_changed.py").read_text()
    assert "verify_cost_model" not in changed
    reader = (OPS / "verify_fixture_cost.py").read_text()
    assert re.findall(r"^( *)import verify_cost_model\b", reader, re.M) == ["    "]   # once, inside `_model`
    assert not re.search(r"^\s*from\s+verify_cost_model\b", reader, re.M)
    column = (OPS / "core_verify_column.sh").read_text()
    assert "verify_cost_model" not in column and "--declared" not in column


def test_a_rider_fits_nothing_and_a_plain_rider_pays_its_call():
    m = _load()
    owner = _row(m, "owner", _form())
    assert owner["fits"] == 1 and owner["rider_of"] == "" and owner["fit_key"]
    rider = _row(m, "rider", _form(call={"method": "predict", "input": "x", "keywords": []}, fit_of="owner"))
    assert rider["rider_of"] == "estimator:owner" and rider["fits"] == 0 and rider["fit_key"] == ""
    assert rider["launches"] == 1 and rider["work"] == 36        # its one call on the fixture's 12 x 3 rows
    assert rider["score"] == owner["score"]                       # the declared product says what it said
    # the table's word wins over the source's: the index says who rides (a derived rider has no "fit_of" in its source)
    ctx = _ctx()
    ctx["table"] = {"estimator:late": ("linear", "estimator:owner")}
    late = _row(m, "late", _form(call={"method": "predict", "input": "x", "keywords": []}), ctx)
    assert late["rider_of"] == "estimator:owner" and late["unit"] == "linear" and late["fits"] == 0


def test_the_fit_is_kept_apart_from_the_calls():
    m = _load()
    v = _form(construct=[{"param": "max_iter", "kind": "int", "value": 10}],
              calls=[{"method": "fit", "arrays": [{"key": "X", "fill": "ramp", "shape": [8, 2]}]},
                     {"method": "sample", "keywords": {"n_draws": 5},
                      "arrays": [{"key": "x", "fill": "ramp", "shape": [4, 1]}], "digest": True}],
              fit_method="")
    row = _row(m, "t", v)
    assert row["fits"] == 1 and row["fit_elements"] == 16
    # the fit: 16 values x max_iter 10; the other call: its own 4 values x its own 5 draws
    assert row["work"] == 16 * 10 + 4 * 5
    assert row["launches"] == 1 + 1 + 2      # the construction, the fit, the two calls
    assert row["iterations"] == {"max_iter": 10, "n_draws": 5}


def test_a_call_brings_the_defaults_of_what_it_runs():
    m = _load()
    v = _form(fit_method="", calls=[{"function": "opt.minimize", "method": "",
                                     "arrays": [{"key": "x0", "fill": "ramp", "shape": [3]}], "digest": True}])
    quiet = _row(m, "t", v)
    assert quiet["fits"] == 0 and quiet["fit_key"] == "" and quiet["work"] == 3
    loud = _row(m, "t", v, _ctx(fn_defaults={"opt.minimize": ("functions/opt", {"maxiter": 200})}))
    assert loud["work"] == 3 * 200


def test_the_fit_key_holds_the_fit_and_nothing_after_it():
    m = _load()
    fit = {"method": "fit", "arrays": [{"key": "X", "from": "x"}]}
    a = _form(fit_method="", calls=[fit, {"method": "predict", "digest": True}],
              expect=[{"values": [1.0]}], note="one")
    b = _form(fit_method="", calls=[dict(fit, tamper=True), {"method": "score", "digest": True}], note="two")
    c = _form(fit_method="", calls=[fit, {"method": "predict", "digest": True}],
              construct=[{"param": "alpha", "kind": "float", "value": 2.0}])
    keys = [m.fit_key("estimator", {"name": n, "verify": v, "lane_file": True}) for n, v in (("a", a), ("b", b), ("c", c))]
    assert keys[0] and keys[0] == keys[1] and keys[2] != keys[0]
    rows = [_row(m, n, v) for n, v in (("a", a), ("b", b), ("c", c))]
    counts = m.fit_counts(rows)
    assert (counts["tests"], counts["fitting"], counts["distinct"], counts["repeated"]) == (3, 3, 2, 1)
    # a generic test and a test file's test are never one key (they hand y over by two rules)
    generic = m.fit_key("estimator", {"name": "S", "generic": _generic("S")})
    assert generic and generic != m.fit_key("estimator", {"name": "S", "verify": _form(), "lane_file": True})


# ---------------------------------------------------------------- lane w1372: one quantity under several names counts once

def _schema_classes(m):
    """Every class of the committed schema files that has alias names: {class: its `schema_defaults` params}."""
    out = {}
    for path in sorted((ROOT / "src" / "core" / "schema").glob("*.json")):
        out.update((name, d) for name, d in m.schema_defaults(str(path))[1].items() if m.ALIASES in d)
    return out


def test_eight_trees_are_eight_rounds():
    """The case a reviewer found: GradientBoosting(n_estimators=8) scored at 8 x the 1000 of `iterations`' default."""
    m = _load()
    d = _schema_classes(m)["GradientBoosting"]
    assert d["iterations"] == 1000 and d[m.ALIASES]["n_estimators"] == "iterations"
    ctx = _ctx({"GradientBoosting": ("gbdt", d)})
    given = [{"param": "n_estimators", "kind": "int", "value": 8}]
    e = _generic("GradientBoosting", given)
    row = m.score_lane(("estimator:GradientBoosting", "estimator", {"name": "GradientBoosting", "generic": e}, ctx))
    assert row["iterations"] == {"iterations": 8} and row["score"] == 48 * 8 and row["flags"] == []
    # the same in every place a class is given its parameters: the test's own state, a make of each test form, a call
    # that makes a state, set_params
    grown = {"estimator": "GradientBoosting", "construct": {"n_estimators": 8}, "fit": True,
             "fit_arrays": [{"key": "X", "rows": 4, "cols": 1, "data": [0.0] * 4}]}
    rows = [_row(m, "own", _form(estimator="GradientBoosting", construct=given), ctx),
            _row(m, "make", _form(makes=[grown]), ctx),
            _row(m, "called", _form(fit_method="", calls=[{"make": "GradientBoosting", "digest": True, "values": [
                {"key": "n_estimators", "kind": "int", "integer": 8}]}]), ctx),
            _row(m, "set", _form(estimator="GradientBoosting", fit_method="", calls=[
                {"method": "set_params", "keywords": {"n_estimators": 8}}, {"method": "fit", "digest": True}]), ctx),
            m.score_lane(("function:f.g", "function", {"name": "f.g", "form": "verify", "case": {"makes": [grown]}}, ctx))]
    for row in rows:
        assert row["iterations"] == {"iterations": 8} and row["flags"] == [], row["lane"]
    # left at its default the count is still what runs
    row = m.score_lane(("estimator:GradientBoosting", "estimator",
                        {"name": "GradientBoosting", "generic": _generic("GradientBoosting")}, ctx))
    assert row["iterations"] == {"iterations": 1000} and set(row["flags"]) == {"default", "iterations"}


def test_every_alias_of_every_class_is_its_parameter():
    """One case per alias name of the schema: an iteration count given under it counts once, and as what it stands for."""
    m = _load()
    classes = _schema_classes(m)
    counted = 0
    for name, d in classes.items():
        for alias, param in d[m.ALIASES].items():
            assert alias not in d, (name, alias)
            e = _generic(name, [{"param": alias, "kind": "int", "value": 3}])
            row = m.score_lane(("estimator:" + name, "estimator", {"name": name, "generic": e},
                                _ctx({name: ("f", {param: d.get(param), m.ALIASES: d[m.ALIASES]})})))
            if param in m.ITERATION_PARAMS:
                assert row["iterations"] == {param: 3}, (name, alias)
                counted += 1
            else:
                assert row["iterations"] == {}, (name, alias)
    assert counted >= 11


def test_a_grid_gives_the_count_it_searches():
    m = _load()
    ctx = _ctx({"Search": ("s", {}), "B": ("gbdt", {"iterations": 1000, m.ALIASES: {"n_estimators": "iterations"}})})
    v = _form(estimator="Search", makes=[{"estimator": "B", "construct": []}],
              grid=[{"key": "clf__n_estimators", "dict": 0, "values": [
                  {"param": "clf__n_estimators", "kind": "int", "value": n} for n in (2, 4)]}])
    row = _row(m, "t", v, ctx)
    assert row["iterations"] == {"iterations": 4} and row["grid"] == 2 and row["flags"] == []


def test_the_iteration_budget_is_asked_of_each_place():
    m = _load()
    fit = {"method": "fit", "arrays": [{"key": "X", "from": "x"}]}

    def flags(rounds, draws, ctx=None, call=None):
        v = _form(fit_method="", construct=[{"param": "epochs", "kind": "int", "value": rounds}],
                  calls=[fit, dict(call or {"method": "sample"}, keywords={"n_steps": draws}, digest=True)])
        return _row(m, "t", v, ctx)["flags"]
    assert flags(20, 20) == []                       # 20 rounds, then 20 steps: never 400 of anything
    assert flags(65, 1) == ["iterations"] and flags(1, 65) == ["iterations"]
    # a stated ceiling of a called function that has a stopping rule is bounded by it; without the rule it is a count
    solve = {"function": "opt.solve"}
    v = _form(fit_method="", calls=[dict(solve, keywords={"max_iter": 500}, digest=True)])
    assert _row(m, "t", v, _ctx(fn_defaults={"opt.solve": ("functions/opt", {"max_iter": 9, m.STOPPED: True})}))[
        "flags"] == []
    assert _row(m, "t", v, _ctx(fn_defaults={"opt.solve": ("functions/opt", {"max_iter": 9})}))["flags"] == [
        "iterations"]


def test_the_rates_are_medians_and_the_unexplained_are_listed():
    m = _load()
    rows = [{"lane": "estimator:t%d" % k, "family": "f", "elements": 1, "iterations": {}, "folds": 1, "grid": 1,
             "calls": 1, "score": 1, "flags": [], "arrays": [], "rider_of": "", "launches": 2, "work": work}
            for k, work in enumerate((1, 2, 1000, 2000, 3000, 4000))]
    # 1 ms a launch; 0.01 ms a unit of work; the last test takes a hundred times its estimate
    times = {r["lane"]: 2.0 + 0.01 * r["work"] for r in rows}
    times["estimator:t5"] = 100.0 * (2.0 + 40.0)
    found = m.calibrate(rows, times)
    assert found[2] == 6 and abs(found[0] - 1.0) < 0.02 and abs(found[1] - 0.01) < 1e-4
    listed = m.unexplained_lines(rows, times, found[:2], 250.0, 8.0)
    assert len(listed) == 1 and listed[0].startswith("UNEXPLAINED") and "estimator:t5" in listed[0]
    assert m.calibrate(rows[:3], times) is None
    text = "\n".join(m.unit_lines(rows, found[:2], 3))
    assert "the 3 costliest tests by estimated ms:" in text and "ALL" in text
