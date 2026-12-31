# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A FUNCTION THAT A SESSION RUNS AS A NODE IS EXECUTED, AND JUDGED BY WHAT IS READ OF ITS TENSORS: sde.sdeint's tests call it
through Session.function alone, and the two coverage readings (gen_verify_table.py `lane_executes`, the name level;
verify_method_coverage.py, the method level) said that no test runs it. Each rule both ways; small manifests, no build.

    python3 -m pytest -q tools/tests/test_session_node_coverage.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))
import gen_verify_table as g  # noqa: E402
import verify_method_coverage as m  # noqa: E402

FUNCTIONS = [{"path": "sde.sdeint", "module": "sde", "outputs": [{"name": "ys", "kind": "data"}]},
             {"path": "import_model", "module": "", "outputs": [
                 {"name": "model", "kind": "state", "kind_name": "ImportedProgram"}]}]
SESSION = {"name": "Session", "family": "SESSION", "methods": [
    {"name": "function", "outputs": [{"name": "outputs", "kind": "tensors"}]},
    {"name": "sum", "outputs": [{"name": "h", "kind": "tensor"}]},
    {"name": "numpy", "outputs": [{"name": "array", "kind": "data"}]},
    {"name": "tensor", "outputs": [{"name": "h", "kind": "tensor"}]}, {"name": "backward", "outputs": []},
    {"name": "grad", "outputs": [{"name": "g", "kind": "data"}]}]}
MANIFEST = {"functions": FUNCTIONS, "estimators": [
    SESSION, {"name": "Ridge", "family": "LINEAR", "methods": [{"name": "fit", "output": {"form": "self"}}]},
    {"name": "ImportedProgram", "family": "PROGRAM", "methods": []}]}


def node(path, **more):
    return dict({"method": "function", "values": [{"key": "function", "kind": "str", "text": path},
                                                  {"key": "arguments", "kind": "str", "text": "{}"}],
                 "also": {"$ys": "field:outputs#0"}}, **more)


SUM = {"method": "sum", "values": [{"key": "input", "ref": "$ys"}], "as": "$all"}
READ = {"method": "numpy", "values": [{"key": "h", "ref": "$all"}], "digest": True}


def form(*calls, **more):
    return dict({"estimator": "Session", "fit_method": "", "note": "by hand", "calls": list(calls),
                 "expect": [{"values": [1.0], "atol": 0.0}]}, **more)


def executed(*calls):
    lane = {"kind": 0, "own": "", "src": form(*calls), "lines": [], "gpu_only": False}
    return g.lane_executes(lane, {e["name"]: e for e in MANIFEST["estimators"]}, {f["path"]: f for f in FUNCTIONS})


def status(src):
    lines = [line for x in src.get("expect") or [] for line in g.stated_oracle_lines(x)]
    lines += g.own_call_lines(src.get("calls"), lines)
    lane = {"name": "t", "kind": 0, "src": src, "lines": lines, "estimator": "Session"}
    rows = m.table_rows(MANIFEST, [m.lane_words(m.Classes(MANIFEST), lane)], {})
    return {row["name"]: row["status"] for row in rows}


def test_the_path_of_a_node():
    assert g.session_node(node("sde.sdeint")) == "sde.sdeint"
    assert g.session_node(node("sde.sdeint", refusal="ValueError: no")) == ""
    assert g.session_node({"method": "function", "values": [{"key": "positional", "kind": "str", "text": "[]"}]}) == ""
    assert g.session_node({"method": "sum", "values": [{"key": "function", "kind": "str", "text": "sde.sdeint"}]}) == ""


def test_a_test_executes_the_function_of_a_node():
    assert executed(node("sde.sdeint"), SUM, READ)[1] == {"sde.sdeint"}
    # a refused node ran its admission alone; an estimator's node is no function; a name of no function is none
    assert executed(node("sde.sdeint", refusal="ValueError: no"), READ)[1] == set()
    assert executed(node("Ridge.fit"), node("sde.unknown"), READ)[1] == set()
    # the state that the function answers is held, as a plain call's is
    assert "ImportedProgram" in executed(node("import_model"), SUM, READ)[0]


def test_a_node_is_judged_by_the_stated_read_of_its_tensors():
    said = status(form(node("sde.sdeint"), SUM, READ))
    assert (said["sde.sdeint"], said["Session.function"], said["Session.numpy"]) == ("through", "through", "judged")
    # a value that nothing derives, or that is not stated, judges nothing; nor does a read before the node
    assert status(form(node("sde.sdeint"), SUM, READ, note="a number"))["sde.sdeint"] == "executed"
    assert status(form(node("sde.sdeint"), SUM, READ, expect=[]))["sde.sdeint"] == "executed"
    assert status(form(READ, node("sde.sdeint")))["sde.sdeint"] == "executed"
    assert status(form(node("sde.sdeint", refusal="ValueError: no"), READ))["sde.sdeint"] == "none"


OTHER = {"method": "tensor", "values": [{"key": "x", "kind": "float", "number": 1.0}], "as": "$x"}
LOST = {"method": "sum", "values": [{"key": "input", "ref": "$ys"}], "as": "$lost"}
SUM_X = {"method": "sum", "values": [{"key": "input", "ref": "$x"}], "as": "$all"}


def given(*names):
    """A node of sde.sdeint that is given the tensors named."""
    call = node("sde.sdeint")
    call["values"] += [{"key": "inputs", "ref": n} for n in names]
    return call


def test_planted_a_node_whose_answer_nothing_compares_is_no_test_of_it():
    # thrown away; thrown away beside a judged call that reads the same input; handed on to a call whose answer is thrown away
    for calls in ((OTHER, node("sde.sdeint"), SUM_X, READ), (OTHER, given("$x"), SUM_X, READ),
                  (OTHER, given("$x"), LOST, SUM_X, READ)):
        assert executed(*calls)[1] == set()
        assert status(form(*calls))["sde.sdeint"] == "executed"


def test_a_node_is_judged_through_the_gradients_its_answer_left():
    back = {"method": "backward", "values": [{"key": "loss", "ref": "$all"}]}
    grad = {"method": "grad", "values": [{"key": "h", "ref": "$x"}], "digest": True}
    assert executed(OTHER, given("$x"), SUM, back, grad)[1] == {"sde.sdeint"}
    assert status(form(OTHER, given("$x"), SUM, back, grad))["sde.sdeint"] == "through"
    # PLANTED: the backward is of another tensor, or there is none
    assert executed(OTHER, given("$x"), LOST, SUM_X, back, grad)[1] == set()
    assert executed(OTHER, given("$x"), SUM, grad)[1] == set()


def test_the_real_tests_of_the_functions_that_nodes_alone_call():
    """sde's three functions and dde.solve_dde_vjp, in the tests' own files."""
    import json
    folder = ROOT / "src" / "core" / "schema" / "verify_lanes.d"
    found = set()
    for name in ("sde_w1189.json", "dde_w1203.json"):
        for lane in json.loads((folder / name).read_text(encoding="utf-8"))["lanes"]:
            if not lane.get("expect_refusal"):
                found |= {g.session_node(call) for call in lane.get("calls") or []}
    assert {"sde.sdeint", "sde.sdeint_vjp", "sde.brownian_interval", "dde.solve_dde_vjp"} <= found
