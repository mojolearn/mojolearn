# SPDX-License-Identifier: Apache-2.0
"""tools/ops/gen_gradient_checks.py: the calls of a check from a call planted here (the program's inputs in the order variables, then the
other arrays; x and args as the case's numbers; one expectation a check, on the call that answers it), the calls it says no to, the arm's
row and the listed file's refusals. Nothing of the library is read: the calls are planted.

    python3 -m pytest -q tools/tests/test_gen_gradient_checks.py

The cases are independent: pytest-xdist splits them (`-n auto`) when installed.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))
import gen_gradient_checks as G  # noqa: E402
import gen_residency_tests as R  # noqa: E402
from residency_calls import Call, Tensor, Untested  # noqa: E402


def planted(path, tensors, leaves, settings=None):
    """A Call of `path` on `tensors` {argument: Tensor}, its rule giving a gradient in the tensors `leaves`."""
    call = Call(path)
    call.arguments.update(settings or {})
    for key, tensor in tensors.items():
        call.lend(key, [tensor], False)
    call.leaves, call.reader = list(leaves), "scale"
    return call


def made_of(call):
    variables = sorted(set(call.leaves))
    return call, variables, [k for k in range(len(call.tensors)) if k not in variables]


def test_a_check_puts_the_variables_first_and_the_other_arrays_in_args():
    # jv(v, z): the rule gives a gradient in z alone, the second array
    call = planted("special.jv", {"v": Tensor("F32", [2], [0.0, 1.0]), "z": Tensor("F32", [2], [0.5, 1.5])}, [1])
    lane = G.gradient_lane("special.jv", [made_of(call)])
    assert lane["lane"] == "identity.gradient.special.jv" and lane["construct"] == {"record": False}
    calls = lane["calls"]
    node = next(c for c in calls if c.get("method") == "function")
    tensors = [c["as"] for c in calls if c.get("method") == "tensor"]
    assert [v["ref"] for v in node["values"] if v["key"] == "inputs"] == tensors
    assert json.loads(node["values"][1]["text"]) == {"v": {"@input": 0}, "z": {"@input": 1}}
    capture = next(c for c in calls if c.get("method") == "capture")
    assert [v["ref"] for v in capture["values"] if v["key"] == "inputs"] == [tensors[1], tensors[0]]
    check = calls[-1]
    assert check["function"] == "differentiate.check_gradient" and check["digest"] is True and check["tamper"] is True
    arrays = {a["key"]: a for a in check["arrays"]}
    assert arrays["x"]["data"] == [0.5, 1.5] and arrays["x"]["shape"] == [2] and arrays["x"]["dtype"] == "F64"
    assert arrays["args"]["data"] == [0.0, 1.0] and arrays["initial_step"]["data"] == [G.STEP]
    assert lane["expect"] == [{"name": "agrees", "values": [1, 1], "atol": 0}] and "expect" not in check
    saved = next(c for c in calls if c.get("method") == "save")["values"][0]["text"]
    assert saved == next(c for c in calls if c.get("make") == "UserObjective")["values"][0]["text"]
    assert saved.startswith("{verify_dir}/gradient-")


def test_a_call_without_other_arrays_has_no_args_and_a_group_states_each_check_on_its_call():
    first = planted("stats.norm.cdf", {"x": Tensor("F32", [3], [0.0, 0.5, 1.0])}, [0])
    second = planted("stats.norm.pdf", {"x": Tensor("F32", [1], [0.25])}, [0])
    lane = G.gradient_lane("stats.norm-1", [made_of(first), made_of(second)])
    checks = [c for c in lane["calls"] if c.get("function") == G.CHECK]
    assert len(checks) == 2 and all("args" not in {a["key"] for a in c["arrays"]} for c in checks)
    assert lane["expect"][0]["values"] == [1, 1, 1] and "expect" not in checks[0] and checks[0]["tamper"] is True
    assert checks[1]["expect"] == [{"name": "agrees", "values": [1], "atol": 0}] and "tamper" not in checks[1]
    programs = [c["values"][0]["text"] for c in lane["calls"] if c.get("method") == "save"]
    assert len(set(programs)) == 2
    names = [c["as"] for c in lane["calls"] if "as" in c]
    assert len(names) == len(set(names))


def test_a_class_is_made_and_fitted_inside_the_program_and_a_rule_through_the_fit_moves_what_it_was_fitted_on():
    fit = planted("Ridge.fit", {"X": Tensor("F32", [2, 1], [1.0, 2.0]), "y": Tensor("F32", [2], [1.0, 3.0])}, [])
    answer = planted("Ridge.predict", {"X": Tensor("F32", [1, 1], [0.5])}, [0])
    x = R.Fitted("Ridge", {"alpha": 1.0}, fit, answer)
    method = G.Member("Ridge.predict", x, answer, None, False, [0])
    attribute = G.Member("Ridge.coef_", x, None, "coef_", True, [])
    lane = G.gradient_lane("linear_model.Ridge", [method, attribute])
    assert lane["lane"] == "identity.gradient.linear_model.Ridge"
    nodes = [c for c in lane["calls"] if c.get("method") == "function"]
    assert [n["values"][0]["text"] for n in nodes] == ["Ridge", "Ridge.fit", "Ridge.predict", "Ridge", "Ridge.fit", "Ridge.coef_"]
    assert json.loads(nodes[0]["values"][1]["text"]) == {"@new": {"alpha": 1.0}}
    assert json.loads(nodes[1]["values"][1]["text"]) == {"@state": {"@input": 0}, "X": {"@input": 1}, "y": {"@input": 2}}
    assert json.loads(nodes[2]["values"][1]["text"]) == {"@state": {"@input": 0}, "X": {"@input": 1}}
    assert json.loads(nodes[5]["values"][1]["text"]) == {"@state": {"@input": 0}}
    checks = [c for c in lane["calls"] if c.get("function") == G.CHECK]
    first = {a["key"]: a for a in checks[0]["arrays"]}
    # the method's X is the variable; what the class was fitted on is args
    assert first["x"]["data"] == [0.5] and first["args"]["data"] == [1.0, 2.0, 1.0, 3.0]
    second = {a["key"]: a for a in checks[1]["arrays"]}
    # a fitted attribute moves with the fit's own arrays, all of them
    assert second["x"]["data"] == [1.0, 2.0, 1.0, 3.0] and "args" not in second
    assert lane["expect"][0]["values"] == [1] and checks[1]["expect"][0]["values"] == [1, 1, 1, 1]
    assert "what Ridge was fitted on" in lane["note"] and "X of Ridge.predict" in lane["note"]


@pytest.mark.parametrize("row, settings, refused", [
    ({"params": [{"name": "alpha"}]}, {}, False),
    ({"params": [{"name": "random_state", "default": None}]}, {}, True),
    ({"params": [{"name": "random_state", "default": None}]}, {"random_state": 3}, False),
    ({"params": [{"name": "random_state", "default": None, "none": 0}]}, {}, False),
    ({"unseeded": "fixed", "params": [{"name": "rng", "default": None}]}, {}, False),
    ({"params": [{"name": "bin_seeding", "default": None}]}, {}, False),
    ({"params": [{"name": "rng", "default": None}, {"name": "random_state", "default": None}]}, {"rng": 1}, False),
    ({"process_state": True, "params": []}, {}, True),
])
def test_w1455_a_call_varies_where_program_grad_refuses_it(row, settings, refused):
    call = planted("m.f", {"x": Tensor("F32", [1], [1.0])}, [0], settings)
    assert G.varies(SimpleNamespace(schema={"m.f": dict(row, name="f")}), call) is refused


def library(call):
    """A library whose one function answers `call` (gen_residency_tests.function_call is planted)."""
    return SimpleNamespace(functions={call.path: {}}, ruled={call.path}, excluded=set())


@pytest.mark.parametrize("tensors, leaves, what", [
    ({"x": Tensor("F32", [2], [1.0, 2.0])}, [], "no rule"),
    ({"x": Tensor("F32", [2], [1.0, 2.0]), "k": Tensor("I32", [2], [1, 2])}, [0], "whole"),
    ({"x": Tensor("F32", [2, 2], [1.0, 2.0, 3.0, 4.0], True)}, [0], "whole"),
    ({"x": Tensor("F32", [G.MOST + 1], [float(k) for k in range(G.MOST + 1)])}, [0], "size"),
    ({"x": Tensor("F32", [2], [1.0, "nan"])}, [0], "form"),
])
def test_what_has_no_check(monkeypatch, tensors, leaves, what):
    call = planted("special.f", tensors, leaves)
    monkeypatch.setattr(R, "function_call", lambda lib, path: call)
    with pytest.raises(Untested) as why:
        G.checked(library(call), "special.f")
    assert why.value.what == what


def test_the_leaves_are_found_where_the_residency_generator_reads_no_answer(monkeypatch):
    # a ufunc's call: the residency generator found it no leaves (no operation reads its answer there); its rule's words list z
    call = planted("special.erf", {"z": Tensor("F32", [2], [0.5, 1.0])}, [])
    lib = SimpleNamespace(
        functions={"special.erf": {"path": "special.erf", "signature": [{"name": "z"}, {"name": "out"}], "doc": ""}},
        ruled={"special.erf"}, excluded=set(), served=lambda path, names: {"z"} & set(names))
    monkeypatch.setattr(R, "function_call", lambda lib, path: call)
    monkeypatch.setattr(G.gen_catalog, "answers", lambda f: [{"kind": "data", "dtype": "F32"}])
    monkeypatch.setattr(G.capability_facts, "answer_sort", lambda o: "real")
    made = G.checked(lib, "special.erf")
    assert made[1] == [0] and made[2] == []
    monkeypatch.setattr(G.capability_facts, "answer_sort", lambda o: "integer")
    call.leaves = []
    with pytest.raises(Untested) as why:
        G.checked(lib, "special.erf")
    assert why.value.what == "no rule"


def test_a_second_order_check_moves_the_arguments_the_rule_is_differentiated_twice_in_and_asks_the_forward_mode():
    # gammainc(a, x): the first-order check moves both arrays; the rule can be differentiated a second time in x alone
    call = planted("special.gammainc", {"a": Tensor("F32", [2], [1.0, 2.0]), "x": Tensor("F32", [2], [0.5, 1.5])}, [0, 1])
    first = made_of(call)
    again = G.second_of(first, {"x"})
    assert again[1] == [1] and again[2] == [0]
    assert G.second_of(first, set()) is None and G.second_of(first, {"out"}) is None
    lane = G.gradient_lane("special.gammainc", [again], G.MODE)
    assert lane["lane"] == "identity.gradient.second.special.gammainc"
    check = lane["calls"][-1]
    assert {"key": "mode", "kind": "str", "text": "forward"} in check["values"] and check["tamper"] is True
    arrays = {a["key"]: a for a in check["arrays"]}
    assert arrays["x"]["data"] == [0.5, 1.5] and arrays["args"]["data"] == [1.0, 2.0]
    assert lane["expect"] == [{"name": "agrees", "values": [1, 1], "atol": 0}] and "mode='forward'" in lane["note"]
    # the first-order test of the same call is what it was: no mode, another program's file
    plain = G.gradient_lane("special.gammainc", [first])
    assert all(v.get("key") != "mode" for v in plain["calls"][-1]["values"]) and plain["lane"] == "identity.gradient.special.gammainc"
    saved = [next(c for c in x["calls"] if c.get("method") == "save")["values"][0]["text"] for x in (lane, plain)]
    assert saved[0] != saved[1]


def test_a_second_order_check_through_program_grad_checks_the_gradients_program_a_variable_tensor():
    # two variable tensors (2 and 1 numbers) and one other array: the program is captured once, then Program.grad of it in each
    call = planted("special.f", {"a": Tensor("F32", [2], [1.0, 2.0]), "k": Tensor("F32", [1], [3.0]),
                                 "x": Tensor("F32", [1, 1], [0.5])}, [0, 2])
    again = G.second_of(made_of(call), {"a", "x"})
    assert again[1] == [0, 2] and G.grad_size(again) == 3
    lane = G.gradient_lane("special.f", [again], G.GRAD)
    assert lane["lane"] == "identity.gradient.second.grad.special.f" and "Program.grad" in lane["note"]
    calls = lane["calls"]
    captures = [c for c in calls if c.get("method") == "capture"]
    assert len(captures) == 1
    tensors = [c["as"] for c in calls if c.get("method") == "tensor"]
    assert [v["ref"] for v in captures[0]["values"] if v["key"] == "inputs"] == [tensors[0], tensors[2], tensors[1]]
    grads = [c for c in calls if c.get("method") == "grad"]
    assert [c["on"] for c in grads] == [captures[0]["as"]] * 2
    assert [c["values"] for c in grads] == [[{"key": "argnums", "kind": "int", "integer": place}] for place in (0, 1)]
    # what is saved and handed to the check is the gradient's program, a file each; the first program itself is not saved
    saves = [c for c in calls if c.get("method") == "save"]
    assert [c["on"] for c in saves] == [c["as"] for c in grads]
    objectives = [c for c in calls if c.get("make") == "UserObjective"]
    assert [c["values"][0]["text"] for c in objectives] == [c["values"][0]["text"] for c in saves]
    assert len({c["values"][0]["text"] for c in saves}) == 2
    checks = [c for c in calls if c.get("function") == G.CHECK]
    assert [c["values"] for c in checks] == [[{"key": "f", "ref": o["as"]}] for o in objectives]
    for check in checks:
        arrays = {a["key"]: a for a in check["arrays"]}
        assert arrays["x"]["data"] == [1.0, 2.0, 0.5] and arrays["args"]["data"] == [3.0]
    # a block of the Hessian each: the tensor's numbers times the variables'
    assert lane["expect"] == [{"name": "agrees", "values": [1] * 6, "atol": 0}] and checks[0]["tamper"] is True
    assert "expect" not in checks[0] and checks[1]["expect"] == [{"name": "agrees", "values": [1] * 3, "atol": 0}]
    names = [c["as"] for c in calls if "as" in c]
    assert len(names) == len(set(names))
    # the forward-mode test of the same call is what it was
    forward = G.gradient_lane("special.f", [again], G.MODE)
    assert forward["lane"] == "identity.gradient.second.special.f" and not [c for c in forward["calls"] if c.get("method") == "grad"]


def test_the_arm_names_the_test_of_its_function_and_six_columns():
    call = planted(G.ARM[2], {"z": Tensor("F32", [1], [0.5])}, [0])
    tests = {"special": [G.gradient_lane(G.ARM[2], [made_of(call)])]}
    (row,) = G.arm_rows(tests)
    columns = row.split("\t")
    assert len(columns) == 6 and columns[:5] == [G.ARM[0], G.ARM[1], "capi", "cpu+gpu", "core:identity.gradient." + G.ARM[2]]
    assert (ROOT / "src" / G.ARM[1]).is_file()
    other = planted("special.erfc", {"x": Tensor("F32", [1], [0.5])}, [0])
    with pytest.raises(SystemExit):
        G.arm_rows({"special": [G.gradient_lane("special.erfc", [made_of(other)])]})
    text = G.with_rows("a\tb\n", [row])
    assert text == "a\tb\n%s\n%s\n%s\n" % (G.MARKS[0], row, G.MARKS[1]) and G.with_rows(text, [row]) == text


def test_the_file_is_json_and_a_listed_row_is_a_path_and_why(tmp_path):
    call = planted("special.erf", {"z": Tensor("F32", [1], [0.5])}, [0])
    doc = json.loads(G.file_text("special", [G.gradient_lane("special.erf", [made_of(call)])]))
    assert [x["lane"] for x in doc["lanes"]] == ["identity.gradient.special.erf"] and "gen_gradient_checks.py" in doc["source"]
    listed = tmp_path / "listed.tsv"
    listed.write_text("# a note\nspecial.erf\ta kink at its case\n")
    assert G.read_listed(listed) == {"special.erf": "a kink at its case"}
    listed.write_text("special.erf\n")
    with pytest.raises(SystemExit):
        G.read_listed(listed)
    assert G.read_listed(ROOT / G.LISTED) == {} or all(G.read_listed(ROOT / G.LISTED).values())
