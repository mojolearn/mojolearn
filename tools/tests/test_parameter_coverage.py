# SPDX-License-Identifier: Apache-2.0
"""tools/ops/parameter_coverage.py on planted tests: what covers a parameter and the neighbour that does not, for each kind and
each form of a test; what the schema refuses; the baseline that only shrinks; the report; and its row in tools/ops/merge_checks.sh.

    python3 -m pytest -q tools/tests/test_parameter_coverage.py
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))
import parameter_coverage as P  # noqa: E402

SCRIPT = (ROOT / "tools" / "ops" / "merge_checks.sh").read_text()


def _param(name, value, default=None, **more):
    return dict({"name": name, "value": value, "default": default}, **more)


MANIFEST = {
    "estimators": [
        {"name": "Ridge", "family": "LINEAR", "params": [
            _param("alpha", "float", 1.0), _param("fit_intercept", "bool", True), _param("tol", "float|None"),
            _param("solver", "str", "auto", choices=["auto", "svd"]), _param("groups", "list|None"),
            _param("device", "str|None", choices=["gpu", "cpu"])],
         "methods": [
            {"name": "fit", "output": {"form": "self"}, "inputs": [{"name": "X"}, {"name": "y"},
                                                                   {"name": "sample_weight", "optional": True}]},
            {"name": "predict", "output": {"form": "rows"}, "inputs": [{"name": "X"}],
             "params": [_param("return_std", "bool", False)], "positional": ["X", "return_std"]}]},
        {"name": "GridSearchCV", "family": "META", "params": [
            _param("estimator", "estimator", required=True, reading="estimator"), _param("cv", "int", 5)],
         "methods": [{"name": "fit", "output": {"form": "self"}, "inputs": [{"name": "X"}, {"name": "y"}]}]},
        {"name": "Session", "family": "NN_SESSION", "params": [], "methods": [
            {"name": "function", "outputs": [{"name": "outputs", "kind": "tensors"}],
             "params": [_param("function", "str", required=True), _param("arguments", "dict|None"), _param("positional", "list|None")]},
            {"name": "configure", "output": {"form": "self"}, "params": [_param("lr", "float", 0.1)]},
            {"name": "step", "output": {"form": "self"}, "params": []}]},
        {"name": "SGD", "family": "NN_OPTIM", "params": [
            _param("params", "array|list|None", reading="held_arrays", delivered_by="bind_params")],
         "methods": [{"name": "bind_params", "output": {"form": "none"}, "inputs": [], "arrays": [{"name": "params"}]},
                     {"name": "step", "output": {"form": "none"}, "inputs": [], "arrays": [{"name": "grads"}]}]}],
    "functions": [
        {"path": "ot.emd", "module": "ot", "signature": [{"name": n} for n in ("a", "M", "numItermax", "log")],
         "params": [_param("numItermax", "int", 100000), _param("log", "bool", False), _param("reg", "float", None, default_number="inf"),
                    _param("shape", "tuple", [2, 3]), _param("numeric_mode", "str|None", choices=["fast", "identical"]),
                    _param("filled", "int", 0, adapter_filled="x")],
         "arrays": [{"name": "a", "optional": True}, {"name": "M"}], "outputs": [{"name": "G", "kind": "data"}]}]}


def _found(*units):
    P.start(MANIFEST)
    return P.read_tests(list(units))


def _status(found, owner, param, member=""):
    at = found.get((owner, member, param))
    return P.STATUSES[at[0]] if at else "never"


def _value(key, kind, **more):
    return dict({"key": key, "kind": kind}, **more)


def _case(*values, arrays=("M",), **more):
    return ("X", {"function": "ot.emd", "cases": [dict({"values": list(values), "arrays": [{"key": a, "data": [1]} for a in arrays]},
                                                       **more)]})


def _lane(construct=(), **more):
    return ("V", {"name": "t", "verify": dict({"estimator": "Ridge", "makes": [], "refs": [], "grid": [], "fit_method": "fit",
                                               "fit_keywords": [], "construct": list(construct)}, **more)})


def test_the_kinds():
    specs = P.specs_of(MANIFEST)
    assert {n: s["kind"] for n, s in specs["Ridge", ""].items()} == {
        "alpha": "number", "fit_intercept": "boolean", "tol": "number", "solver": "word", "groups": "array", "device": "column"}
    assert {n: s["kind"] for n, s in specs["ot.emd", ""].items()} == {
        "numItermax": "number", "log": "boolean", "reg": "number", "shape": "array", "numeric_mode": "column", "a": "array", "M": "array"}
    assert specs["GridSearchCV", ""]["estimator"]["kind"] == "object"
    # a value of any form is what its default says; None alone is a refusal
    any_form = "int|float|bool|str|None|tuple|list"
    assert P.kind_of(_param("p", any_form, 3)) == "number" and P.kind_of(_param("p", any_form)) == "object"
    assert P.kind_of(_param("p", "None")) == "refused"


def test_a_number_at_its_default_is_not_covered_and_another_is():
    assert _status(_found(_case(_value("numItermax", "int", integer=100000))), "ot.emd", "numItermax") == "default"
    assert _status(_found(_case(_value("numItermax", "int", integer=2))), "ot.emd", "numItermax") == "covered"
    # a number written another way is the same number; an infinite default is one
    assert _status(_found(_case(_value("numItermax", "float", number=1e5))), "ot.emd", "numItermax") == "default"
    assert _status(_found(_case(_value("reg", "float", number="inf"))), "ot.emd", "reg") == "default"
    assert _status(_found(_case(_value("reg", "float", number=2.0))), "ot.emd", "reg") == "covered"


def test_a_boolean_an_array_and_a_list():
    assert _status(_found(_case(_value("log", "bool", integer=0))), "ot.emd", "log") == "default"
    assert _status(_found(_case(_value("log", "bool", integer=1))), "ot.emd", "log") == "covered"
    found = _found(_case(_value("shape", "integers", integers=[2, 3])))
    assert _status(found, "ot.emd", "shape") == "default" and _status(found, "ot.emd", "M") == "covered"
    assert _status(found, "ot.emd", "a") == "never"
    assert _status(_found(_case(_value("shape", "integers", integers=[3, 2]), arrays=("M", "a"))), "ot.emd", "a") == "covered"


def test_a_refused_call_covers_nothing_and_is_said():
    refused = _case(_value("numItermax", "int", integer=-1), refusal="ValueError: no")
    found = _found(refused)
    assert _status(found, "ot.emd", "numItermax") == "refused"
    # a call that runs with the value, anywhere, covers it
    assert _status(_found(refused, _case(_value("numItermax", "int", integer=2))), "ot.emd", "numItermax") == "covered"


def test_an_estimators_test():
    found = _found(_lane([{"param": "alpha", "kind": "float", "value": 2.0}, {"param": "fit_intercept", "kind": "bool", "value": True}],
                         call={"method": "predict", "input": "x", "keywords": [{"param": "return_std", "kind": "bool", "value": True}]}))
    assert _status(found, "Ridge", "alpha") == "covered" and _status(found, "Ridge", "fit_intercept") == "default"
    assert _status(found, "Ridge", "return_std", "predict") == "covered" and _status(found, "Ridge", "X", "fit") == "covered"
    assert _status(found, "Ridge", "sample_weight", "fit") == "never"
    assert _status(_found(_lane(sample_weight=[1.0, 2.0])), "Ridge", "sample_weight", "fit") == "covered"
    # set_params before the fit is given; a test that expects the refusal covers nothing
    given = [{"param": "alpha", "kind": "float", "value": 3.0}]
    assert _status(_found(_lane(set_params=given)), "Ridge", "alpha") == "covered"
    assert _status(_found(_lane(given, expect_refusal="no")), "Ridge", "alpha") == "refused"


def test_a_value_set_and_never_run_is_not_given():
    made = [{"param": "alpha", "kind": "float", "value": 2.0}]
    assert _status(_found(_lane(made, fit_method="")), "Ridge", "alpha") == "never"
    calls = [{"on": -1, "method": "predict", "arrays": [{"key": "X", "data": [1]}], "digest": True}]
    assert _status(_found(_lane(made, fit_method="", calls=calls)), "Ridge", "alpha") == "covered"
    read = [{"on": -1, "method": "get_params:alpha", "digest": True}]
    assert _status(_found(_lane(made, fit_method="", calls=read)), "Ridge", "alpha") == "never"


def test_what_a_construction_over_data_fitted_is_read_by_an_attribute():
    kriging = {"name": "Kriging", "family": "GEOSTAT", "methods": [{"name": "execute", "output": {"form": "rows"}, "inputs": []}],
               "params": [_param("x", "array", required=True), _param("nlags", "int", 6)]}
    made = [{"param": "x", "kind": "numbers", "value": [0.0, 1.0]}, {"param": "nlags", "kind": "int", "value": 2}]

    def status(word):
        P.start(dict(MANIFEST, estimators=MANIFEST["estimators"] + [kriging]))
        lane = _lane(made, estimator="Kriging", fit_method="", calls=[{"on": -1, "method": word, "digest": True}])
        return _status(P.read_tests([lane]), "Kriging", "nlags")
    assert status("attribute:lags") == "covered"
    assert status("attribute:nlags") == "never" and status("get_params:nlags") == "never"


def test_the_arrays_an_object_keeps_are_given_by_the_method_that_binds_them():
    def lane(*methods):
        return ("V", {"name": "t", "verify": {"estimator": "SGD", "makes": [], "construct": [], "fit_method": "", "calls": [
            {"on": -1, "method": m, "arrays": [{"key": a, "data": [1]}], "digest": True} for m, a in methods]}})
    assert _status(_found(lane(("bind_params", "params"))), "SGD", "params") == "covered"
    assert _status(_found(lane(("step", "grads"))), "SGD", "params") == "never"


def test_a_grid_and_a_nested_member_are_the_members():
    search = _lane(estimator="GridSearchCV", makes=[{"estimator": "Ridge", "construct": [], "refs": []}],
                   refs=[{"param": "estimator", "list": False, "makes": [0], "names": []}],
                   grid=[{"key": "alpha", "dict": 0, "values": [{"kind": "float", "value": 0.5}, {"kind": "float", "value": 1.0}]}])
    found = _found(search)
    assert _status(found, "Ridge", "alpha") == "covered" and _status(found, "GridSearchCV", "estimator") == "covered"
    assert _status(found, "GridSearchCV", "cv") == "never"


def test_a_function_a_session_runs():
    def lane(**texts):
        values = [_value("function", "str", text="ot.emd")] + [_value(k, "str", text=json.dumps(v)) for k, v in texts.items()]
        return _lane(estimator="Session", fit_method="", calls=[{"on": -1, "method": "function", "values": values, "digest": True}])
    found = _found(lane(arguments={"M": {"@input": 0}, "numItermax": 7}))
    assert _status(found, "ot.emd", "M") == "covered" and _status(found, "ot.emd", "numItermax") == "covered"
    # by position, in the signature's order: a, M, numItermax, log
    found = _found(lane(positional=[None, {"@input": 0}, 100000, True]))
    assert [_status(found, "ot.emd", p) for p in ("a", "M", "numItermax", "log")] == ["default", "covered", "default", "covered"]


def test_what_a_session_is_configured_with_runs_with_its_next_call():
    configure = {"on": -1, "method": "configure", "values": [_value("lr", "float", number=0.5)]}
    step = {"on": -1, "method": "step", "digest": True}
    kept = _found(_lane(estimator="Session", fit_method="", calls=[configure]))
    assert _status(kept, "Session", "lr", "configure") == "never"
    ran = _found(_lane(estimator="Session", fit_method="", calls=[configure, step]))
    assert _status(ran, "Session", "lr", "configure") == "covered"


def _member(*calls, construct=()):
    whole = [dict({"on": "$self", "values": [], "arrays": [], "refusal": [], "as": ""}, **c) for c in calls]
    return ("M", {"lane": "l", "name": "c", "estimator": "Ridge", "construct": list(construct), "refusal": [], "calls": whole})


def test_a_member_case_in_order():
    fit = {"op": "method", "name": "fit", "arrays": [{"key": "X"}, {"key": "y"}, {"key": "sample_weight"}]}
    no = [{"match": "any", "text": "", "column": "any"}]
    two = [{"param": "alpha", "kind": "float", "value": 2.0, "cols": 0}]
    found = _found(_member(fit, construct=two))
    assert _status(found, "Ridge", "alpha") == "covered" and _status(found, "Ridge", "sample_weight", "fit") == "covered"
    assert _status(_found(_member({"op": "get_param", "name": "alpha"}, construct=two)), "Ridge", "alpha") == "never"
    assert _status(_found(_member(dict(fit, refusal=no), construct=two)), "Ridge", "alpha") == "refused"
    # refused on one column only: it runs on the others
    assert _status(_found(_member(dict(fit, refusal=[dict(no[0], column="cpu")]), construct=two)), "Ridge", "alpha") == "covered"
    # a value replaced before the fit was never run
    change = {"op": "set_params", "values": [_value("alpha", "float", number=1.0)]}
    assert _status(_found(_member(change, fit, construct=two)), "Ridge", "alpha") == "default"
    # a clone holds what its original was made with
    clone = {"op": "clone", "as": "$b"}
    assert _status(_found(_member(clone, dict(fit, on="$b"), construct=two)), "Ridge", "alpha") == "covered"


def test_the_first_source_and_name_are_the_ones_said():
    case = _case(_value("numItermax", "int", integer=2))
    lane = ("V", {"name": "zz", "function": "ot.emd", "values": [_value("numItermax", "int", integer=3)], "arrays": []})
    assert _found(case, lane)["ot.emd", "", "numItermax"] == [0, 0, "zz"]
    assert P.merged([_found(case), _found(lane)]) == _found(case, lane)


def test_what_the_schema_refuses(tmp_path):
    enum = {"type": "enum", "value": "str"}
    assert P.refuses_all({"type": "refuse_unless_default"}) and P.refuses_all({"type": "ignored", "value": "None"})
    assert P.refuses_all(dict(enum, spellings={"a": 0, "b": 1}, refused={"b": "no"}))
    assert not P.refuses_all(dict(enum, spellings={"a": 0, "b": 1}))
    assert not P.refuses_all(dict(enum, value="str|None", spellings={"a": 0}))  # (None and 'a' are two values)
    assert P.refuses_all({"type": "truthy", "default": False, "refuse_when": [{"if": {"param": "@self", "truthy": True}}]})
    assert not P.refuses_all({"type": "truthy", "default": False, "refuse_when": [{"if": {"param": "other", "truthy": True}}]})
    alone = {"type": "number", "default": 0, "min": {"value": 0, "inclusive": True}, "max": {"value": 0, "inclusive": True}}
    assert P.refuses_all(alone) and not P.refuses_all(dict(alone, max={"value": 1, "inclusive": True}))
    (tmp_path / "functions").mkdir()
    path = tmp_path / "functions" / "ot.json"
    path.write_text(json.dumps({"module": "ot", "shared": {"params": {"log": {"type": "refuse_unless_default"}}},
                                "functions": [{"name": "emd", "params": ["log", {"name": "reg", "type": "number"}]}]}))
    assert P.schema_file(path) == ({"ot.emd": "functions/ot"}, {("ot.emd", "", "log")}, set(), {})
    path = tmp_path / "linear.json"
    path.write_text(json.dumps({"estimators": [
        {"name": "Ridge", "params": [{"name": "copy", "type": "refuse_unless_default"}], "methods": []},
        {"name": "Lasso", "same_params_as": "Ridge", "params": [], "methods": [
            {"name": "fit", "params": [{"name": "how", "type": "refuse_unless_default"}]}]}]}))
    assert P.schema_file(path)[1] == {("Ridge", "", "copy"), ("Lasso", "", "copy"), ("Lasso", "fit", "how")}


def test_what_changes_no_answer_is_listed_apart(tmp_path, capsys):
    path = tmp_path / "linear.json"
    path.write_text(json.dumps({"estimators": [{"name": "Ridge", "params": [
        {"name": "alpha", "type": "number"}, {"name": "fit_intercept", "type": "ignored", "same_answer": True}], "methods": []}]}))
    alike = P.schema_file(path)[2]
    assert alike == {("Ridge", "", "fit_intercept")}
    rows = P.rows_of(P.specs_of(MANIFEST), {}, set(), {}, (), alike)
    assert [r["kind"] for r in rows if (r["name"], r["param"]) == ("Ridge", "fit_intercept")] == ["same"]
    assert ("Ridge", "fit_intercept") not in {(r["name"], r["param"]) for r in P.uncovered(rows)}
    assert "- `Ridge`: fit_intercept\n" in P.markdown(rows).split("(the schema's \"same_answer\")")[1]


def test_what_no_value_can_serve_is_refused_by_design_where_a_test_shows_it():
    spec = {"c_0": {"name": "c_0", "kind": "array", "required": False, "default": None}}
    specs = {("GRURegressor", "fit"): spec, ("LSTMRegressor", "fit"): spec}
    refused, run = P.STATUSES.index("refused"), P.STATUSES.index("covered")

    def kinds(at):
        found = {(owner, "fit", "c_0"): (at, 0, "a.test") for owner in ("GRURegressor", "LSTMRegressor")}
        return {r["name"]: (r["kind"], r["status"]) for r in P.rows_of(specs, {}, set(), found)}
    assert kinds(refused) == {"GRURegressor.fit": ("refused", ""), "LSTMRegressor.fit": ("array", "refused")}
    assert kinds(run)["GRURegressor.fit"] == ("array", "covered")
    assert P.by_design("GRURegressor", "c_0") and P.by_design("LSTMRegressor", "c_0") is None


def test_a_command_left_to_its_native_check_is_given_its_parameters_there():
    given = P.native_gives()
    command = "verification.install_reference"
    assert {(command, word) for word in ("produced", "confirmed", "out")} <= set(given)
    assert set(P.MC.RELEASE_CHECKS) == {command}
    assert {path for path, _word in given} == {command} | {path for path, _word in P.NATIVE_GIVES}
    spec = {word: {"name": word, "kind": "word", "required": True, "default": None} for word in ("out", "other")}
    rows = P.rows_of({(command, ""): spec}, {}, set(), {}, native=given)
    assert {r["param"]: r["status"] for r in rows} == {"out": "covered", "other": "never"}


def test_an_argument_no_written_test_can_hold_counts_while_its_check_names_it(tmp_path, monkeypatch):
    for (path, word), check in P.NATIVE_GIVES.items():  # (each entry holds on this tree)
        assert P.native_gives()[path, word] == check
    monkeypatch.setattr(P, "NATIVE_GIVES", {("linalg.lu_solve", "lu_and_piv"): "a.c", ("linalg.lu_solve", "other"): "a.c"})
    monkeypatch.setattr(P.MC, "RELEASE_CHECKS", {})
    (tmp_path / "a.c").write_text('find("linalg.lu_solve"); KEYS = {"lu_and_piv"};')
    assert P.native_gives(tmp_path) == {("linalg.lu_solve", "lu_and_piv"): "a.c"}


def test_a_value_another_method_takes_is_covered_by_that_methods_tests(tmp_path):
    level = {"name": "level", "type": "ignored", "c_refuse_unless_default": "is the method predict_interval"}
    std = {"name": "return_std", "type": "ignored", "c_refuse_unless_default": "is the method predict_std"}
    path = tmp_path / "tsa.json"
    path.write_text(json.dumps({"estimators": [{"name": "Theta", "params": [], "methods": [
        {"name": "predict", "params": [level, std], "python_flags": {"flags": [
            {"name": "level", "method": "predict_interval"}, {"name": "return_std", "method": "predict_std"}]}},
        {"name": "predict_interval", "params": [{"name": "level", "type": "number_list"}]}, {"name": "predict_std"}]}]}))
    _, refused, _, served = P.schema_file(path)
    assert served == {("Theta", "predict", "level"): "predict_interval"}  # (predict_std takes no return_std)

    def spec(name):
        return {name: {"name": name, "kind": "number", "required": False, "default": None}}
    specs = {("Theta", "predict"): dict(spec("level"), **spec("return_std")), ("Theta", "predict_interval"): spec("level")}

    def said(found):
        return {(r["name"], r["param"]): (r["kind"], r["status"]) for r in P.rows_of(specs, {}, refused, found, (), (), served)}
    assert said({}) == {("Theta.predict", "level"): ("number", "never"), ("Theta.predict", "return_std"): ("refused", ""),
                        ("Theta.predict_interval", "level"): ("number", "never")}
    assert said({("Theta", "predict_interval", "level"): [0, 0, "t"]})["Theta.predict", "level"] == ("number", "covered")


def test_a_method_that_always_refuses_has_no_argument_to_cover():
    x = {"X": {"name": "X", "kind": "array", "required": True, "default": None}}
    rows = P.rows_of({("CompoundKernel", "hessian"): x, ("RBF", "hessian"): x}, {}, set(), {})
    assert [(r["name"], r["kind"]) for r in rows] == [("CompoundKernel.hessian", "refused"), ("RBF.hessian", "array")]


def _rows(found):
    return P.rows_of(P.specs_of(MANIFEST), {"ot.emd": "functions/ot"}, {("ot.emd", "", "log")}, found)


def _run(rows, repo, capsys, *args):
    status = P.main(list(args), rows, repo)
    return status, [line for line in capsys.readouterr().out.splitlines() if line.startswith("PCOVER ")]


def test_the_baseline_only_shrinks(tmp_path, capsys):
    before = _rows(_found(_case()))
    assert _run(before, tmp_path, capsys, "--check") == (0, [])  # (no baseline yet: nothing is held)
    _run(before, tmp_path, capsys, "--write-baseline")
    held = P.read_baseline(tmp_path / P.BASELINE)
    assert ("ot.emd", "numItermax") in held and ("ot.emd", "log") not in held and ("ot.emd", "numeric_mode") not in held
    assert _run(before, tmp_path, capsys, "--check") == (0, [])
    after = _rows(_found(_case(_value("numItermax", "int", integer=2))))
    status, said = _run(after, tmp_path, capsys, "--check")
    assert status == 1 and [line.split(":")[0] for line in said] == ["PCOVER STALE ot.emd numItermax"]
    _run(after, tmp_path, capsys, "--write-baseline")
    assert _run(after, tmp_path, capsys, "--check") == (0, [])
    # what was covered and is not any more fails, and the baseline does not take it back
    _run(before, tmp_path, capsys, "--write-baseline")
    status, said = _run(before, tmp_path, capsys, "--check")
    assert status == 1 and [line.split(":")[0] for line in said] == ["PCOVER UNCOVERED ot.emd numItermax"]


def test_the_report_is_written_whole(tmp_path, capsys):
    rows = _rows(_found(_case(_value("numItermax", "int", integer=2))))
    (tmp_path / P.REPORT).parent.mkdir(parents=True)
    (tmp_path / (P.REPORT + ".md")).write_text("old")
    assert _run(rows, tmp_path, capsys) == (0, [])
    text = (tmp_path / (P.REPORT + ".md")).read_text()
    # of ot.emd's seven rows two are not counted (log refused, numeric_mode); M and numItermax are covered; a, reg and shape are not
    assert "| functions/ot | 5 | 2 | 3 | 0 | 1 | 0 | 2 | 0 | 0 | 0 | 3 | 2 |\n" in text
    assert "- `ot.emd`: reg, shape, a\n" in text and "old" not in text
    lines = (tmp_path / (P.REPORT + ".tsv")).read_text().splitlines()
    assert "functions/ot\tot.emd\tnumItermax\tnumber\t100000\tcovered\tcase:ot.emd#0" in lines
    assert len(lines) == 1 + len(rows)


def test_its_row_in_the_merge_checks():
    names = re.search(r"^names=\((.*)\)$", SCRIPT, re.M).group(1).split()
    assert names.count("pcover") == 1
    assert "        pcover) echo tools/ops/parameter_coverage.py ;;\n" in SCRIPT
    assert ("        pcover) python3 tools/ops/gen_parameter_tests.py --check && python3 tools/ops/parameter_coverage.py --check "
            "--jobs 2 ;;\n") in SCRIPT
    assert "        pcover) count=$(grep -c '^PCOVER ' \"$log\") ;;\n" in SCRIPT
