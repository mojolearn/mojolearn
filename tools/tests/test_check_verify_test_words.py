# SPDX-License-Identifier: Apache-2.0
"""Lane w939: tools/ops/check_verify_test_words.py, the checks tools/ops/gen_verify_table.py stops its generation on. Each
check has a test it lets by and one it refuses, on a small manifest written here (no product code, no file of the tree
but where a test says so). Independent tests: pytest-xdist splits them.

    python3 -m pytest -q tools/tests/test_check_verify_test_words.py
"""
import json
import sys
from pathlib import Path

import pytest

OPS = Path(__file__).resolve().parents[2] / "tools" / "ops"
sys.path.insert(0, str(OPS))
import check_verify_test_words as CW  # noqa: E402
import gen_verify_table as T  # noqa: E402


def _array(name, dtypes=("F32",), cast_from=("F64",), **more):
    return dict({"name": name, "dtypes": list(dtypes), "cast": dtypes[0], "cast_from": list(cast_from), "optional": False},
                **more)


def _function(path, arrays, outputs, params=(), **more):
    names = [a["name"] for a in arrays] + [p["name"] for p in params]
    return dict({"path": path, "arrays": list(arrays), "params": list(params), "doc": "left out",
                 "signature": [{"name": n, "keyword_only": n == "device"} for n in names],
                 "outputs": [o if isinstance(o, dict) else {"name": o, "dtype": "F32", "kind": "data"} for o in outputs]}, **more)


def _method(name, outputs=(), params=(), **more):
    return dict({"name": name, "op": "PREDICT", "inputs": [], "params": [{"name": p} for p in params], "positional": [],
                 "outputs": list(outputs)}, **more)


STATE = {"name": "program", "kind": "state", "kind_name": "Program"}
MANIFEST = {
    "functions": [
        _function("m.solve", [_array("A"), _array("b")], ["x"], [{"name": "device"}]),
        _function("m.mask", [_array("a")], [{"name": "out", "dtype": "BOOL", "kind": "data"}]),
        _function("m.tree", [_array("X")], ["children", {"name": "distances", "dtype": "F32", "kind": "data"}],
                  [{"name": "return_distance"}]),
        _function("m.graph", [_array("a")], [{"name": "g", "dtype": "F32", "kind": "data", "sparse": True}]),
        _function("m.word", [_array("a")], [{"name": "method", "dtype": "TEXT", "kind": "data"}]),
        _function("m.worded", [_array("a")], ["x", {"name": "method", "dtype": "TEXT", "kind": "data"}]),
        _function("m.joined", [_array("arrs", list=True)], ["out"]),
        _function("m.shards", [_array("parts", list=True, optional=True, python_shards={"counts": "n"})], ["out"],
                  [{"name": "n"}]),
        _function("cv.validate", [_array("X")], ["test_score", "fit_time"]),
        _function("interpolate.splrep", [_array("x", ("F64",), ("F32",)), _array("y", ("F64",), ("F32",))], ["t", "c", "k"],
                  [{"name": "k", "default": 3}]),
        _function("interpolate.bivariate_spline_derivative", [_array("c")], ["c"],
                  [{"name": n, "required": True} for n in ("kx", "ky", "dx", "dy")])],
    "estimators": [
        {"name": "Session", "params": [{"name": "record"}], "methods": [
            _method("tensor", [{"name": "result", "kind": "tensor"}], ["requires_grad"], arrays=[_array("x")]),
            _method("ids", [{"name": "result", "kind": "tensor"}], arrays=[_array("x")]),
            _method("numpy", [{"name": "array", "kind": "data"}], ["h"]),
            _method("cat", [{"name": "result", "kind": "tensor"}], ["tensors", "dim"]),
            _method("backward", [], ["loss"]), _method("grad", [{"name": "array", "kind": "data"}], ["h"]),
            _method("capture", [STATE], ["inputs", "outputs"]),
            _method("function", [{"name": "outputs", "kind": "tensors"}, {"name": "names", "kind": "data"}],
                    ["function", "positional", "arguments", "inputs"])]},
        {"name": "Program", "params": [], "methods": [_method("run", [], arrays=[_array("arrays", variadic=True)])]},
        {"name": "Net", "params": [], "methods": [
            _method("fit", arrays=[_array("lengths", optional=True), _array("validation_data", variadic=True)])]},
        {"name": "FoldsCV", "role": "classifier", "params": [{"name": "cv"}], "attributes": [{"name": "coef_"}], "methods": [
            _method("fit", [{"name": "self", "kind": "self"}], op="FIT", positional=["X", "y"],
                    inputs=[{"name": "X"}, {"name": "y"}]),
            _method("predict", inputs=[{"name": "X"}], positional=["X"])]}]}
#: m.tree leaves its distances out unless return_distance is set (the schema's own words of it)
SCHEMA = {"m.tree": {"params": [{"name": "return_distance", "type": "truthy", "default": False, "pack": {"int": 4}}],
                     "outputs": [{"name": "children"}, {"name": "distances", "when": {"int": 4, "equals": 1}}]}}


def _checks(test):
    """The checks that refuse `test`, as a sorted list."""
    return sorted({check for check, _why in CW.test_problems(test, CW.Reader(CW.tables(MANIFEST, SCHEMA)))})


def _x(name="$x", data=(1.0, 2.0), **more):
    return dict({"method": "tensor", "arrays": [{"key": "x", "dtype": "F32", "shape": [len(data)], "data": list(data)}],
                 "as": name}, **more)


def _node(path, arguments, inputs=(), also=None, positional=None):
    values = [{"key": "function", "kind": "str", "text": path},
              {"key": "arguments", "kind": "str", "text": arguments if isinstance(arguments, str) else json.dumps(arguments)}]
    if positional is not None:
        values.append({"key": "positional", "kind": "str", "text": json.dumps(positional)})
    return {"method": "function", "values": values + [{"key": "inputs", "ref": r} for r in inputs], "also": also or {}}


def _session(*calls, record=False, **more):
    return dict({"lane": "t", "estimator": "Session", "construct": {"record": record}, "calls": list(calls)}, **more)


SOLVE = {"A": {"@input": 0}, "b": {"@input": 1}}
READ = {"method": "numpy", "values": [{"key": "h", "ref": "$y"}], "digest": True}


# ---- output

def test_a_functions_output_is_named_by_its_schema():
    assert _checks({"function": "m.solve", "expect": [{"name": "x", "values": [1.0]}]}) == []
    assert _checks({"function": "m.solve", "expect": [{"name": "result", "values": [1.0]}]}) == ["output"]
    # a scorer's own column (conformance_cases.py `_has_output`), a part of an output, the notices
    for name in ("test_accuracy", "fit_time.data", "notices", "notice_categories"):
        assert _checks({"function": "cv.validate", "expect": [{"name": name, "values": [1.0]}]}) == []
    assert _checks({"function": "cv.validate", "expect": [{"name": "score_accuracy", "values": [1.0]}]}) == ["output"]
    # an absence is of an output too: a name nobody answers is always absent
    assert _checks({"function": "m.solve", "expect": [{"name": "xs", "absent": True}]}) == ["output"]


def test_an_output_the_settings_leave_out_is_refused():
    on = {"function": "m.tree", "values": [{"key": "return_distance", "kind": "bool", "integer": 1}],
          "expect": [{"name": "distances", "values": [1.0]}]}
    assert _checks(on) == []
    assert _checks(dict(on, values=[])) == ["output"]
    assert _checks(dict(on, values=[], expect=[{"name": "distances", "absent": True}])) == []


def test_an_estimator_tests_list_is_of_the_first_digested_call():
    good = _session(_x("$y"), READ, expect=[{"name": "array", "values": [1.0]}])
    assert _checks(good) == []
    assert _checks(dict(good, expect=[{"name": "result", "values": [1.0]}])) == ["output"]
    assert _checks({"estimator": "FoldsCV", "expect": [{"name": "nothing", "values": [1.0]}],
                    "call": {"method": "predict", "input": "x"}}) == []  # (its schema names no output)


def test_a_grids_setting_is_answered_under_the_callers_keys_and_only_there():
    # lane w1035: ParameterGrid's __getitem__ (the schema's "grid_candidates": "one") answers a field a parameter, named by
    # the grid's own keys; a method without the mark is read by its schema whatever grid the test gives
    positions = [{"name": "dict", "kind": "data"}, {"name": "choices", "kind": "data"}]
    marked = {"name": "Grid", "params": [{"name": "param_grid"}], "methods": [
        _method("__getitem__", positions, ["ind"], grid_candidates="one"), _method("window", positions)]}
    reader = CW.Reader(CW.tables({"functions": [], "estimators": [marked]}))

    def checks(method, name, **more):
        test = dict({"estimator": "Grid", "grid": [{"key": "alpha", "values": [1.0]}, {"key": "max_iter", "values": [10]}],
                     "call": {"method": method}, "expect": [{"name": name, "values": [1.0]}]}, **more)
        return sorted({check for check, _why in CW.test_problems(test, reader)})
    assert checks("__getitem__", "alpha") == [] and checks("__getitem__", "max_iter") == []
    assert checks("__getitem__", "alpha.0") == []  # (a value that is a list: its parts under the key)
    # a parameter the grid does not hold, and the positions the call does not answer
    assert checks("__getitem__", "alhpa") == ["output"] and checks("__getitem__", "choices") == ["output"]
    assert checks("window", "alpha") == ["output"] and checks("window", "choices") == []
    # the same of a call among calls
    calls = {"call": None, "calls": [{"method": "__getitem__", "digest": True}]}
    assert checks("", "alpha", **calls) == [] and checks("", "alhpa", **calls) == ["output"]


def test_a_nested_results_outputs_are_answered_under_dotted_names_and_only_there():
    # audit w1035a: MCMC.summary declares x__mean and answers x.mean (core/member_host_door.mojo), Python's ["x"]["mean"]
    columns = [{"name": "x__mean", "kind": "data"}, {"name": "x__mcse_sd", "kind": "data"}]
    chain = {"name": "Chain", "params": [], "methods": [
        _method("summary", columns, nested_result="__"), _method("plain", columns)]}
    reader = CW.Reader(CW.tables({"functions": [], "estimators": [chain]}))

    def checks(method, name):
        return sorted({check for check, _why in CW.test_problems(
            {"estimator": "Chain", "call": {"method": method}, "expect": [{"name": name, "values": [1]}]}, reader)})
    assert checks("summary", "x.mean") == [] and checks("summary", "x.mcse_sd") == []
    assert checks("summary", "x__mean") == ["output"] and checks("summary", "x.sd") == ["output"]
    # a method without the mark answers the names as declared
    assert checks("plain", "x__mean") == [] and checks("plain", "x.mean") == ["output"]


def test_an_estimators_node_takes_a_parameters_other_names():
    # lane w1221: the core takes a parameter's documented other names at every construction (core/member_param_aliases.mojo)
    boosted = {"name": "Boosted", "methods": [], "params": [{"name": "depth", "aliases": ["max_depth"]}, {"name": "rate"}]}
    session = next(e for e in MANIFEST["estimators"] if e["name"] == "Session")
    reader = CW.Reader(CW.tables({"functions": [], "estimators": [session, boosted]}))

    def checks(name):
        test = _session(_node("Boosted", {"@new": {name: 1}}, also={"$b": "field:outputs#0"}))
        return sorted({check for check, _why in CW.test_problems(test, reader)})
    assert checks("depth") == [] and checks("max_depth") == [] and checks("rate") == []
    assert checks("max_deep") == ["argument"]


def test_a_relation_without_a_name_is_of_a_call_of_one_output():
    # audit w1035a: core/verify_run.mojo reads it on the call's one public field, and a call of two has none
    pair = [{"name": "ids", "kind": "data"}, {"name": "far", "kind": "data"}]
    finder = {"name": "Finder", "params": [], "attributes": [], "methods": [
        _method("two", pair), _method("one", pair[:1]), _method("itself", pair[:1] + [{"name": "self", "kind": "self"}]),
        _method("rows")]}
    reader = CW.Reader(CW.tables({"functions": [], "estimators": [finder]}))
    groups = {"relation": "partition", "values": [0, 0, 1]}

    def checks(method, *expect, **more):
        calls = [{"method": method, "digest": True}]
        return sorted({check for check, _why in CW.test_problems(
            dict({"estimator": "Finder", "calls": calls, "expect": list(expect)}, **more), reader)})
    assert checks("two", groups) == ["output"] and checks("two", dict(groups, name="ids")) == []
    assert checks("one", groups) == [] and checks("itself", groups) == [] and checks("rows", groups) == []
    # the same of a rider's
    rider = {"digests": [{"lane": "r", "digest_call": 0, "expect": [groups]}]}
    assert checks("two", **rider) == ["output"] and checks("one", **rider) == []


def test_a_later_array_reads_a_field_the_earlier_answer_has():
    calls = [{"function": "m.solve", "as": "$s"},
             {"function": "m.mask", "arrays": [{"key": "a", "ref": "$s", "field": "x"}], "digest": True}]
    assert _checks(_session(*calls)) == []
    calls[1]["arrays"][0]["field"] = "result"
    assert _checks(_session(*calls)) == ["output"]


@pytest.mark.parametrize("path,arguments,last", [("m.solve", {"A": {"@input": 0}, "b": {"@input": 0}}, 0),
                                                 ("m.graph", {"a": {"@input": 0}}, 3),
                                                 ("m.tree", {"X": {"@input": 0}, "return_distance": True}, 1),
                                                 ("m.tree", {"X": {"@input": 0}}, 0)])
def test_a_nodes_outputs_are_counted(path, arguments, last):
    # one tensor an output, four a sparse one, none one the settings leave out
    assert _checks(_session(_x(), _node(path, arguments, ["$x"], {"$y": "field:outputs#%d" % last}), READ)) == []
    assert _checks(_session(_x(), _node(path, arguments, ["$x"], {"$y": "field:outputs#%d" % (last + 1)}), READ)) == ["output"]


def test_a_node_that_answers_texts_alone_answers_the_tensor_that_stands_for_them():
    # lane w998: a function with no array of numbers answers one tensor per text (its "<name>.@texts"), so outputs#0
    # is there and outputs#1 is not; a text beside an array of numbers has no tensor of its own
    for path, last in (("m.word", 0), ("m.worded", 0)):
        node = _node(path, {"a": {"@input": 0}}, ["$x"], {"$y": "field:outputs#%d" % last})
        assert _checks(_session(_x(), node, READ)) == [], path
        node = _node(path, {"a": {"@input": 0}}, ["$x"], {"$y": "field:outputs#%d" % (last + 1)})
        assert _checks(_session(_x(), node, READ)) == ["output"], path
    assert CW.node_tensors(MANIFEST["functions"][4]) == 1 and MANIFEST["functions"][4]["path"] == "m.word"


# ---- argument

def test_an_argument_the_callee_does_not_take():
    good = {"function": "m.solve", "values": [{"key": "device", "kind": "str", "text": "cpu"}],
            "arrays": [{"key": "A", "data": []}, {"key": "b", "data": []}]}
    assert _checks(good) == []
    assert _checks(dict(good, values=[{"key": "driver", "kind": "int", "integer": 1}])) == ["argument"]
    assert _checks(dict(good, arrays=[{"key": "B", "data": []}])) == ["argument"]
    assert _checks(_session({"method": "numpy", "values": [{"key": "x", "ref": "$x"}], "digest": True})) == ["argument"]
    # a test that expects its refusal may be of that very form
    assert _checks(dict(good, values=[{"key": "driver"}], expect_refusal="TypeError")) == []


def _fits(name, hands=None, arrays=(), named=False, **more):
    param = {"steps": {"name": "steps", "named": named}, "estimator": {"name": "estimator"}}.get(hands, {"name": "alpha"})
    fit = _method("fit", [{"name": "self", "kind": "self"}], op="FIT", inputs=[{"name": "X"}, {"name": "y"}],
                  arrays=[_array(a, optional=True) for a in arrays], **more)
    return {"name": name, "params": [param], "methods": [dict(fit, **({"fit_keywords_of": hands} if hands else {}))]}


HANDING = {"functions": [], "estimators": [
    next(e for e in MANIFEST["estimators"] if e["name"] == "Session"), _fits("Search", "estimator", params=["groups"]),
    _fits("Chain", "steps", named=True), _fits("Line", arrays=["sample_weight", "coef_init"], params=["order"]),
    _fits("Tree", arrays=["sample_weight"])]}


def _handed(test):
    return sorted({check for check, _why in CW.test_problems(test, CW.Reader(CW.tables(HANDING)))})


def _fit(estimator, refs, make, key, value=False, **more):
    """A test whose own state `estimator`, given the states `make`, is fitted with the keyword `key`."""
    call = {"method": "fit", "arrays": [{"key": "X"}, {"key": "y"}]}
    call = dict(call, values=[{"key": key, "kind": "int", "integer": 1}]) if value else \
        dict(call, arrays=call["arrays"] + [{"key": key}])
    return dict({"estimator": estimator, "refs": refs, "make": make, "calls": [dict(call, **more)]})


LINE, TREE = {"estimator": "Line"}, {"estimator": "Tree"}
CHAIN = {"estimator": "Chain", "refs": {"steps": {"names": ["skip", "line"], "makes": ["passthrough", 0]}}}


@pytest.mark.parametrize("key,value,taken", [("coef_init", False, True), ("order", True, True), ("groups", True, True),
                                             ("coef_inits", False, False), ("line__coef_init", False, False)])
def test_a_search_takes_the_fit_keywords_of_the_estimator_it_was_given(key, value, taken):
    # lane w1079: one declaration (the manifest's "fit_keywords_of") for every search and every keyword
    assert _handed(_fit("Search", {"estimator": 0}, [LINE], key, value)) == ([] if taken else ["argument"])


def test_a_keyword_of_another_class_is_none_of_the_estimators():
    assert _handed(_fit("Search", {"estimator": 0}, [TREE], "sample_weight")) == []
    assert _handed(_fit("Search", {"estimator": 0}, [TREE], "coef_init")) == ["argument"]
    # a state made by the test, fitted by `on`; and one whose estimator a set_params may have changed: any class's keyword
    made = _fit("Tree", {}, [TREE, {"estimator": "Search", "refs": {"estimator": 0}}], "coef_init", on=1)
    assert _handed(made) == ["argument"]
    made["calls"].insert(0, {"method": "set_params", "on": 1})
    assert _handed(made) == []


def test_a_steps_keyword_stands_behind_its_name_at_any_depth():
    steps = CHAIN["refs"]
    assert _handed(_fit("Chain", steps, [LINE], "line__coef_init")) == []
    for wrong in ("coef_init", "lines__coef_init", "line__coef_inits", "skip__coef_init", "__coef_init"):
        assert _handed(_fit("Chain", steps, [LINE], wrong)) == ["argument"], wrong
    assert _handed(_fit("Search", {"estimator": 1}, [LINE, CHAIN], "line__coef_init")) == []
    assert _handed(_fit("Search", {"estimator": 1}, [LINE, CHAIN], "coef_init")) == ["argument"]
    # a search of a search, whose keywords are its estimator's
    search = {"estimator": "Search", "refs": {"estimator": 0}}
    assert _handed(_fit("Search", {"estimator": 1}, [LINE, search], "coef_init")) == []
    # a fit that hands nothing on
    assert _handed(_fit("Tree", {}, [], "tree__sample_weight")) == ["argument"]


def _tupled(name, keyword, items):
    """A class whose fit takes `keyword`, a tuple of up to `items` arrays (the manifest's "array_block")."""
    made = _fits(name, params=["order"])
    made["methods"][0]["params"].append({"name": keyword, "array_block": True, "tuple_items": items})
    return made


TUPLED = {"functions": [], "estimators": HANDING["estimators"] + [
    _tupled("Boost", "eval_set", 2), _tupled("Ranker", "eval_set", 4),
    next(e for e in MANIFEST["estimators"] if e["name"] == "Net")]}


@pytest.mark.parametrize("estimator,key,items", [("Boost", "eval_set", 2), ("Ranker", "eval_set", 4),
                                                 ("Net", "validation_data", None), ("Line", "sample_weight", 1)])
def test_a_tuples_arrays_share_its_key_direct_or_handed_on(estimator, key, items):
    # lane w1094: eval_set=(X, y) is one array an item under one key, of a fit's own, of a search's estimator and of a
    # step's at any depth; one item more than the tuple has is refused, and any other array given twice
    reader = CW.Reader(CW.tables(TUPLED))
    inner = {"estimator": estimator}
    steps = {"estimator": "Chain", "refs": {"steps": {"names": ["first"], "makes": [0]}}}
    chain = {"steps": {"names": ["last"], "makes": [1]}}

    def of(owner, refs, makes, name, count, **more):
        first = [{"key": "lengths", "absent": True}] if owner == "Net" else []
        call = dict({"method": "fit", "arrays": first + [{"key": name}] * count}, **more)
        return [check for check, _why in CW.test_problems(
            {"estimator": owner, "refs": refs, "make": makes, "calls": [call]}, reader)]
    for form in ((estimator, {}, [], key), ("Search", {"estimator": 0}, [inner], key),
                 ("Chain", steps["refs"], [inner], "first__" + key),
                 ("Chain", chain, [inner, {"estimator": "Search", "refs": {"estimator": 0}}], "last__" + key),
                 ("Search", {"estimator": 1}, [inner, steps], "first__" + key)):
        assert of(*form, count=items or 5) == [], form
        if items:
            assert of(*form, count=items + 1) == ["argument"], form
            # (a call that is refused on purpose may be of that very form)
            assert of(*form, count=items + 1, refusal="no") == [], form


def test_a_tuple_handed_to_an_estimator_the_test_does_not_say_is_the_widest_some_fit_takes():
    reader = CW.Reader(CW.tables(TUPLED))

    def of(count):
        calls = [{"method": "set_params"}, {"method": "fit", "arrays": [{"key": "eval_set"}] * count}]
        return [check for check, _why in CW.test_problems(
            {"estimator": "Search", "refs": {"estimator": 0}, "make": [{"estimator": "Boost"}], "calls": calls}, reader)]
    assert of(4) == [] and of(5) == ["argument"]


def test_a_nodes_fit_takes_a_keyword_some_fit_has():
    def of(path, key):
        node = _node(path, {"@state": {"@input": 0}, "X": {"@input": 1}, key: 1}, ["$s", "$x"])
        return _handed(_session(_x("$s"), _x("$x"), node))
    # (the node does not say what the state holds; a "$s" that is a tensor is refused under `state` alone)
    assert "argument" not in of("Search.fit", "coef_init") and "argument" not in of("Search.fit", "line__coef_init")
    assert "argument" in of("Search.fit", "coef_inits") and "argument" in of("Chain.fit", "coef_init")
    assert "argument" not in of("Chain.fit", "line__coef_init") and "argument" in of("Chain.fit", "line__coef_inits")


def test_only_earlier_answers_join_under_one_key():
    ref, whole = {"key": "tensors", "ref": "$x"}, {"key": "tensors", "kind": "int", "integer": 1}
    assert _checks(_session(_x(), {"method": "cat", "values": [ref, ref], "digest": True})) == []
    assert _checks(_session(_x(), {"method": "cat", "values": [ref, whole], "digest": True})) == ["argument"]
    a = {"key": "arrs", "data": [1.0]}
    assert _checks({"function": "m.joined", "arrays": [a, a]}) == []
    assert _checks({"function": "m.mask", "arrays": [{"key": "a"}, {"key": "a"}]}) == ["argument"]


def test_a_dicts_entries_are_the_values_of_a_method_that_takes_them_as_keywords():
    # lane w1031: "dict_keywords" (LSTMRegressor.load_state_dict: one value per named weight). Net.load takes any value
    # name; the same method without the word takes none
    def of(call, **row):
        manifest = json.loads(json.dumps(MANIFEST))
        next(e for e in manifest["estimators"] if e["name"] == "Net")["methods"].append(
            _method("load", [{"name": "self", "kind": "self"}], python_dict_keyword="state", **row))
        test = {"estimator": "Net", "calls": [dict({"method": "load"}, **call)]}
        return sorted({c for c, _why in CW.test_problems(test, CW.Reader(CW.tables(manifest, SCHEMA)))})
    weight = {"key": "weight_ih_l0", "kind": "array", "tuple": [1.0], "cols": 1}
    bias = {"key": "head.bias", "kind": "array", "tuple": [0.5], "cols": 0}
    assert of({"values": [weight, bias]}, dict_keywords=True) == []
    assert of({"keywords": {"weight_ih_l0": 1.0}}, dict_keywords=True) == []
    assert of({"values": [weight]}) == ["argument"] and of({"keywords": {"weight_ih_l0": 1.0}}) == ["argument"]
    # what was refused for another reason is refused still: a name given twice, an array the method does not declare
    assert of({"values": [weight, weight]}, dict_keywords=True) == ["argument"]
    assert of({"arrays": [{"key": "weight_ih_l0", "data": [1.0]}]}, dict_keywords=True) == ["argument"]


def test_a_dicts_entries_are_the_values_of_a_methods_node_too():
    # lane w1106l: the same method as a node of a session: its values written out have any name, a tensor of the session none
    def of(arguments, inputs, **row):
        manifest = json.loads(json.dumps(MANIFEST))
        next(e for e in manifest["estimators"] if e["name"] == "Net")["methods"].append(
            _method("load", [{"name": "self", "kind": "self"}], python_dict_keyword="state", **row))
        test = _session(_node("Net.load", dict({"@state": {"@input": 0}}, **arguments), inputs))
        return [why for c, why in CW.test_problems(test, CW.Reader(CW.tables(manifest, SCHEMA))) if "takes no argument" in why]
    assert of({"weight_ih_l0": [[2.0]], "head.bias": [1.0]}, ["$net"], dict_keywords=True) == []
    assert len(of({"weight_ih_l0": [[2.0]]}, ["$net"])) == 1
    assert len(of({"weight_ih_l0": {"@input": 1}}, ["$net", "$w"], dict_keywords=True)) == 1


def test_a_mapping_of_numbers_is_no_mapping_of_text_keys():
    # audit w1031a: class_weight={0: 1.0} may be given where the schema's mapping is of labels, not where its keys are texts
    # (the core would read a mapping without a key)
    manifest = json.loads(json.dumps(MANIFEST))
    manifest["functions"].append(_function("m.weigh", [_array("a")], ["x"], [{"name": "class_weight"}, {"name": "options"}]))
    schema = dict(SCHEMA, **{"m.weigh": {"params": [{"name": "class_weight", "type": "union", "dict_keys": "labels"},
                                                    {"name": "options", "type": "dict", "dict_keys": "text"}]}})
    reader = CW.Reader(CW.tables(manifest, schema))

    def of(key, kind="numeric_dict"):
        value = {"key": key, "kind": kind, kind: [[0, 1.0]] if kind == "numeric_dict" else {"tol": 1.0}}
        return [check for check, _why in CW.test_problems({"function": "m.weigh", "values": [value], "arrays": [{"key": "a"}]},
                                                          reader)]
    assert of("class_weight") == [] and of("options", "dict") == []
    assert of("options") == ["argument"] and of("weights") == ["argument"]


def test_a_nodes_arguments_are_the_functions():
    def of(arguments, inputs=("$x", "$z"), positional=None):
        return _checks(_session(_x(), _x("$z"), _node("m.solve", arguments, inputs, {"$y": "field:outputs"}, positional), READ))
    assert of(SOLVE) == [] and of({"b": {"@input": 1}}, positional=[{"@input": 0}]) == []
    assert of(dict(SOLVE, c=1)) == ["argument"]                                   # no such name
    assert of({"A": {"@input": [0, 1]}}) == ["argument"]                           # b is left out
    assert of(SOLVE, positional=[{"@input": 0}]) == ["argument"]                   # A by position and by name
    assert of('{"A": {"@input": 0}, "A": {"@input": 0}, "b": {"@input": 1}}') == ["argument"]
    assert of('{"A": {"@input": 0}, "b": {"@input": 1}') == ["argument"]           # no JSON text


def test_a_list_of_shards_is_a_list_of_lists():
    good = _node("m.shards", {"parts": [[{"@input": 0}], [{"@input": 1}]]}, ["$x", "$z"], {"$y": "field:outputs#0"})
    flat = _node("m.shards", {"parts": [{"@input": 0}, {"@input": 1}]}, ["$x", "$z"], {"$y": "field:outputs#0"})
    assert _checks(_session(_x(), _x("$z"), good, READ)) == []
    assert _checks(_session(_x(), _x("$z"), flat, READ)) == ["argument"]


# ---- input, state

def test_every_input_is_given_and_named():
    also = {"$y": "field:outputs#0"}
    assert _checks(_session(_x(), _node("m.solve", SOLVE, ["$x", "$x"], also), READ)) == []
    assert _checks(_session(_x(), _node("m.solve", SOLVE, ["$x"], also), READ)) == ["input"]
    assert _checks(_session(_x(), _node("m.solve", SOLVE, ["$x", "$x", "$x"], also), READ)) == ["input"]


def test_a_state_is_an_estimators_answer():
    new = _node("FoldsCV", {"@new": {"cv": 2}}, (), {"$e": "field:outputs#0"})

    def fit(ref):
        return _node("FoldsCV.fit", {"@state": {"@input": 0}, "X": {"@input": 1}, "y": {"@array": [0, 0, 1, 1]}},
                     [ref, "$x"], {"$y": "field:outputs#0"})
    assert _checks(_session(_x(), new, fit("$e"), READ)) == []
    assert _checks(_session(_x(), new, fit("$x"), READ)) == ["state"]
    # by position, as a user writes it
    assert _checks(_session(_x(), _node("FoldsCV.predict", {}, ["$x", "$x"], {"$y": "field:outputs#0"},
                                        [{"@input": 0}, {"@input": 1}]), READ)) == ["state"]


# ---- derivation

def test_a_stated_number_says_where_it_comes_from():
    stated = {"lane": "t", "expect": {"values": [2.0]}}
    assert not CW.derived(stated) and CW.states_numbers(stated)
    for more in ({"expect_source": "the median of 1, 2, 3"}, {"note": "worked by hand"}, {"note": "(6 - 2) / 2 = 2"},
                 {"note": "a third is 1/3"}, {"expect": [{"values": [2.0], "note": "SciPy's docstring"}]}):
        assert CW.derived(dict(stated, **more))
    for note in ("ppf, then logcdf", "alpha=0.5 on 3 rows", "lane w817, 2026-12-23"):
        assert not CW.derived(dict(stated, note=note))
    assert not CW.states_numbers({"expect": [{"name": "report", "text": "a"}]})
    # a rider is a test of its own: its owner's words are not its derivation
    reader = CW.Reader(CW.tables(MANIFEST))
    owner = dict(stated, note="by hand", digests=[{"lane": "r", "digest_call": 0, "expect": {"values": [1.0]}}])
    assert CW.file_problems([owner], reader)[1] == ["r"]


def test_the_derivation_list_only_shrinks(tmp_path):
    assert CW.derivation_problems(["a"], ["a"]) == []
    assert [p[0] for p in CW.derivation_problems(["a", "new"], ["a"])] == ["new"]
    assert [p[0] for p in CW.derivation_problems([], ["done"])] == ["done"]
    listed = tmp_path / "allow.txt"
    listed.write_text("# why\ncount 2\na\nb\n")
    assert CW.read_allow(listed) == (["a", "b"], [])
    listed.write_text("count 1\na\nb\n")
    assert len(CW.read_allow(listed)[1]) == 1
    listed.write_text("count %d\n" % (CW.ALLOW_MOST + 1) + "".join("t%d\n" % k for k in range(CW.ALLOW_MOST + 1)))
    assert len(CW.read_allow(listed)[1]) == 1


def test_the_trees_own_list_is_well_formed():
    names, wrong = CW.read_allow()
    assert wrong == [] and len(names) <= CW.ALLOW_MOST


# ---- session

@pytest.mark.parametrize("call,needs", [({"method": "backward", "values": [{"key": "loss", "ref": "$x"}]}, True),
                                        ({"method": "grad", "values": [{"key": "h", "ref": "$x"}], "digest": True}, True),
                                        (_x("$w", values=[{"key": "requires_grad", "kind": "bool", "integer": 1}]), True),
                                        ({"method": "capture", "values": [{"key": "inputs", "ref": "$x"},
                                                                          {"key": "outputs", "ref": "$x"}]}, False)])
def test_a_session_is_made_for_what_its_calls_do(call, needs):
    assert _checks(_session(_x(), call, record=needs)) == []
    assert _checks(_session(_x(), call, record=not needs)) == ["session"]
    # a call that is refused on purpose, and a make of the other kind that the call runs on
    refused = {k: v for k, v in call.items() if k not in ("as", "digest")}
    assert _checks(_session(_x(), dict(refused, refusal="needs"), record=not needs)) == []
    other = _session(_x(), dict(call, on=0), record=not needs, make=[{"estimator": "Session", "construct": {"record": needs}}])
    assert _checks(other) == []


# ---- judged, order, dtype, precondition

def test_two_leading_lists_are_of_one_call():
    calls = (_x("$y"), READ, READ)
    same = [{"values": [1.0], "atol": 1e-6}, {"values": [1.0, 2.0], "atol": 1e-3}]
    assert _checks(_session(*calls, expect=same)) == []
    two = [{"values": [1.0, 2.0], "atol": 0}, {"values": [5.0, 6.0], "atol": 0}]
    assert _checks(_session(*calls, expect=two)) == ["judged"]


def _leads(test):
    """What LEADJUDGED says of `test`, which no check refuses."""
    leads = []
    problems, _underived = CW.file_problems([test], CW.Reader(CW.tables(MANIFEST, SCHEMA)), leads)
    assert problems == []
    return [what for _name, what in leads]


def test_an_expect_that_a_later_call_could_answer_is_reported_and_not_refused():
    # lane w1349: the test's own expect judges the first digested call; the second answers "x" too and states nothing
    def solve(**more):
        return dict({"function": "m.solve", "digest": True, "arrays": [
            {"key": k, "dtype": "F32", "shape": [1], "data": [1.0]} for k in ("A", "b")]}, **more)
    stated = [{"name": "x", "values": [2.0], "atol": 0}]
    (what,) = _leads(_session(solve(), solve(), expect=stated))
    assert "judges call 0 (m.solve);" in what and "call 1 (m.solve) answers" in what
    # planted, the fault itself: the first call has its own, so the test's was of the last. Such lines come first
    (own,) = _leads(_session(solve(expect=[{"name": "x", "values": [1.0], "atol": 0}]), solve(), expect=stated))
    assert "an expect of its own too" in own
    assert [line.split(":")[0] for line in CW.lead_lines([("weak", what), ("strong", own)])] == [
        "LEADJUDGED strong", "LEADJUDGED weak"]
    # an expect without a name is of any call that answers numbers, and of none that answers a text alone
    assert len(_leads(_session(_x("$y"), READ, READ, expect={"values": [1.0], "atol": 0}))) == 1
    word = {"function": "m.word", "digest": True, "arrays": [{"key": "a", "dtype": "F32", "shape": [1], "data": [1.0]}]}
    assert _leads(_session(solve(), word, expect={"values": [1.0], "atol": 0})) == []
    # nothing to read: each call states its own; the later one answers other names, or is not digested, or there is none
    assert _leads(_session(solve(expect=stated), solve(expect=stated))) == []
    assert _leads(_session(solve(), solve(expect=stated), expect=stated)) == []
    assert _leads(_session(_x("$y"), solve(), READ, expect=stated)) == []
    assert _leads(_session(solve(), {k: v for k, v in solve().items() if k != "digest"}, expect=stated)) == []
    assert _leads(_session(solve(), expect=stated)) == []


def test_an_optional_array_before_a_list_is_marked_absent():
    held = {"key": "validation_data", "dtype": "F32", "shape": [1], "data": [0.0]}

    def of(*arrays):
        return _checks({"estimator": "Net", "calls": [{"method": "fit", "arrays": list(arrays), "digest": True}]})
    assert of({"key": "lengths", "absent": True}, held, held) == []
    assert of(held, held) == ["order"]


def test_an_answers_type_is_one_the_reader_takes():
    chain = [_x(), _node("m.mask", {"a": {"@input": 0}}, ["$x"], {"$m": "field:outputs#0"}),
             _node("m.solve", SOLVE, ["$m", "$x"], {"$y": "field:outputs#0"}), READ]
    assert _checks(_session(*chain)) == ["dtype"]  # (BOOL into F32, F64)
    wider = json.loads(json.dumps(MANIFEST))
    wider["functions"][0]["arrays"][0]["cast_from"].append("BOOL")
    assert CW.test_problems(_session(*chain), CW.Reader(CW.tables(wider, SCHEMA))) == []


def test_the_references_own_refusals():
    def spline(n, **values):
        return _checks({"function": "interpolate.splrep", "arrays": [{"key": "x", "rows": n, "cols": 0}, {"key": "y"}],
                        "values": [{"key": k, "kind": "int", "integer": v} for k, v in values.items()]})
    assert spline(4) == [] and spline(3, k=2) == []
    assert spline(3) == ["precondition"]  # (the default degree is 3)

    def derivative(dx):
        return _checks({"function": "interpolate.bivariate_spline_derivative", "values": [
            {"key": k, "kind": "int", "integer": v} for k, v in (("kx", 1), ("ky", 1), ("dx", dx), ("dy", 0))]})
    assert derivative(0) == [] and derivative(1) == ["precondition"]

    def folds(cv):
        return _checks({"estimator": "FoldsCV", "construct": {"cv": cv}, "calls": [{"method": "fit", "arrays": [
            {"key": "X"}, {"key": "y", "dtype": "I64", "shape": [4], "data": [0, 0, 1, 1]}]}]})
    assert folds(2) == [] and folds(3) == ["precondition"]
    node = _node("FoldsCV", {"@new": {"cv": 3}}, (), {"$e": "field:outputs#0"})
    fit = _node("FoldsCV.fit", {}, ["$e", "$x"], {"$y": "field:outputs#0"}, [{"@input": 0}, {"@input": 1}, [0, 0, 1, 1]])
    assert _checks(_session(_x(), node, fit, READ)) == ["precondition"]


# ---- the files, on every core, and the table's own reading

def test_the_files_are_read_by_a_pool_in_their_order(tmp_path):
    for k in range(3):
        (tmp_path / ("f%d.json" % k)).write_text(json.dumps({"lanes": [
            {"lane": "bad%d" % k, "function": "m.solve", "expect": [{"name": "y%d" % k, "values": [1.0]}]}]}))
    problems, underived = CW.tree_read(MANIFEST, SCHEMA, sorted(tmp_path.glob("*.json")))
    assert [(name, check) for name, check, _why in problems] == [("bad%d" % k, "output") for k in range(3)]
    assert underived == ["bad0", "bad1", "bad2"]
    # the tests for a human reading come back from the pool too, and only when they are asked for
    (tmp_path / "g.json").write_text(json.dumps({"lanes": [_session(_x("$y"), READ, READ, expect={"values": [1.0]})]}))
    leads = []
    CW.tree_read(MANIFEST, SCHEMA, [tmp_path / "g.json"], leads)
    assert [name for name, _what in leads] == ["t"]


def test_no_finite_check_stands_beside_a_stated_infinity():
    # w935's C2: the schema's "finite" on the output an estimator test states an infinity of
    held = [{"of": "array", "dtype": "F32", "finite": True}, {"of": "other", "finite": True}]
    assert T._less_stated_nonfinite(held, {"expect": [{"values": [1.0], "atol": 0.0}]}) == held
    assert T._less_stated_nonfinite(held, {"expect": [{"values": ["inf"], "atol": 0.0}]}) == [
        {"of": "array", "dtype": "F32"}, {"of": "other", "finite": True}]
    assert T._less_stated_nonfinite(held, {"expect": [{"name": "other", "values": ["nan"], "atol": 0.0}]}) == [
        held[0], {"of": "other", "answered": True}]
