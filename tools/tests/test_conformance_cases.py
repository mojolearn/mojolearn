# SPDX-License-Identifier: Apache-2.0
"""Self-tests of tools/ops/conformance_cases.py (lane cases-m, 2026-12-09): the token form, and the M records (member
cases): a tiny manifest per rule, the normalized record and each generator error checked. One test reads the
repository's own capi/tests/member_cases_proof.json against its manifest capi/mojolearn_api.json. No build, no core:
pure functions of their inputs.

    python3 -m pytest -q tools/tests/test_conformance_cases.py

The cases are independent: pytest-xdist splits them (`-n auto`) when it is installed.
"""
import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))

import conformance_cases as cc  # noqa: E402

MANIFEST = {"estimators": [
    {"name": "Layer", "params": [{"name": "width"}, {"name": "weight"}],
     "methods": [{"name": "forward", "op": "PREDICT", "params": [{"name": "device"}],
                  "arrays": [{"name": "ids"}], "outputs": [{"name": "y"}, {"name": "tensor"}]}],
     "attributes": [{"name": "weight_"}]},
    {"name": "Reg", "params": [{"name": "alpha"}],
     "methods": [{"name": "fit", "op": "FIT", "inputs": [{"name": "X"}, {"name": "y", "class_codes": False}]},
                 {"name": "predict", "op": "PREDICT", "inputs": [{"name": "X"}]}],
     "attributes": [{"name": "coef_"}]},
    {"name": "Clf", "params": [],
     "methods": [{"name": "fit", "op": "FIT", "inputs": [{"name": "X"}, {"name": "y", "class_codes": True}]}],
     "attributes": []}]}

X = {"key": "X", "dtype": "F32", "rows": 2, "cols": 2, "data": [1, 0, 0, 1]}


def _case(**over):
    case = {"name": "c", "fixture": "here", "estimator": "Reg",
            "construct": [{"param": "alpha", "kind": "float", "value": 1.0}],
            "calls": [{"method": "fit", "arrays": [X, {"key": "y", "dtype": "F32", "rows": 2, "cols": 0, "data": [1, 2]}]},
                      {"method": "predict", "arrays": [X], "as": "$p", "expect": [{"values": [1, 2], "rtol": 1e-5}]}]}
    case.update(over)
    return case


def _records(*cases, manifest=MANIFEST):
    return cc.member_records([("lane", {"source": "a test", "cases": list(cases)})], manifest)


def test_tokens_round_values():
    assert cc.tokens({"a": [1, 2.5, "x\ty", None, True]}, []) == ["o1", "ka", "a5", "i1", "d2.5", "sx\\ty", "n", "t"]


def test_member_record_is_normalized():
    (rec,) = _records(_case())
    assert rec["lane"] == "lane" and rec["name"] == "c" and rec["column"] == "any" and rec["files"] == []
    fit, predict = rec["calls"]
    assert fit["op"] == "method" and fit["on"] == "$self" and fit["name"] == "fit" and fit["classes"] == 0
    assert [a["to"] for a in fit["arrays"]] == ["x", "y"]
    assert fit["arrays"][0]["shape"] == [2, 2] and fit["arrays"][1]["shape"] == [2]
    (x,) = predict["expect"]
    assert x == {"of": "", "column": "any", "tolerance": 0.0, "rtol": 1e-5, "abs": False, "values": [1, 2]}
    assert predict["as"] == "$p" and predict["refusal"] == []


def test_fit_of_class_codes_takes_the_labels_word():
    case = {"name": "c", "fixture": "f", "estimator": "Clf",
            "calls": [{"method": "fit", "arrays": [X, {"key": "y", "dtype": "F64", "rows": 2, "cols": 0, "data": [3, 7]}]}]}
    assert _records(case)[0]["calls"][0]["classes"] == cc.CLASSES_LABELS


def test_a_text_y_is_a_vector_or_a_matrix_of_labels():
    def fit(array):
        return _records({"name": "c", "fixture": "f", "estimator": "Clf",
                         "calls": [{"method": "fit", "arrays": [X, array]}]})[0]["calls"][0]["arrays"][1]
    y = {"key": "y", "dtype": "TEXT", "shape": [2, 2], "data": ["a", "b", "c", "d"]}
    assert fit(y)["shape"] == [2, 2] and fit(y)["to"] == "y"
    for bad in (dict(y, data=["a", "b"]), dict(y, shape=[2, 1, 2])):
        with pytest.raises(cc.MemberCaseError) as err:
            fit(bad)
        assert "n * k texts" in str(err.value)
    with pytest.raises(cc.MemberCaseError):  # (only a y: a block's texts are one vector)
        _records({"name": "c", "fixture": "f", "estimator": "Layer",
                  "calls": [{"method": "forward", "arrays": [dict(y, key="ids")]}]})


def test_block_arrays_and_outputs_of_an_admit_method():
    case = {"name": "c", "fixture": "f", "estimator": "Layer",
            "calls": [{"method": "forward", "values": [{"key": "device", "kind": "bool", "integer": 0}],
                       "arrays": [{"key": "ids", "dtype": "I64", "rows": 3, "cols": 0, "data": [0, 1, 1]}],
                       "as": "$y", "expect": [{"of": "y", "finite": True}]},
                      {"method": "forward", "arrays": [{"key": "ids", "ref": "$y.y"}],
                       "expect": [{"of": "y", "same_as": "$y.y"}]}]}
    rec = _records(case)[0]
    assert rec["calls"][0]["arrays"][0]["to"] == "block"
    assert rec["calls"][0]["values"][0]["number"] == 0.0 and rec["calls"][0]["values"][0]["kind"] == "bool"
    assert rec["calls"][1]["arrays"][0]["ref"] == "$y.y"


def test_position_outputs_are_marked_from_the_manifest():
    # lane core8 (mrun-g2): an output / attribute the manifest marks "positions" gets `"positions": true`
    manifest = copy.deepcopy(MANIFEST)
    nn = {"name": "NN", "params": [],
          "methods": [{"name": "fit", "op": "FIT", "inputs": [{"name": "X"}]},
                      {"name": "kneighbors", "op": "PREDICT", "inputs": [{"name": "X"}],
                       "outputs": [{"name": "distances"}, {"name": "indices", "positions": True}]}],
          "attributes": [{"name": "rows_", "positions": True}, {"name": "scale_"}]}
    manifest["estimators"].append(nn)
    case = {"name": "c", "fixture": "f", "estimator": "NN",
            "calls": [{"method": "fit", "arrays": [X]},
                      {"method": "kneighbors", "arrays": [X],
                       "expect": [{"of": "indices", "values": [0, 1]}, {"of": "distances", "values": [0, 0]}]},
                      {"attribute": "rows_", "expect": [{"values": [0, 1]}]},
                      {"attribute": "scale_", "expect": [{"values": [1]}]}]}
    calls = _records(case, manifest=manifest)[0]["calls"]
    assert calls[1]["expect"][0].get("positions") is True and "positions" not in calls[1]["expect"][1]
    assert calls[2]["expect"][0].get("positions") is True
    assert "positions" not in calls[3]["expect"][0]
    with pytest.raises(cc.MemberCaseError):
        bad = copy.deepcopy(case)
        bad["calls"][2]["expect"][0]["positions"] = True  # never written by a case author
        _records(bad, manifest=manifest)


def test_save_load_refusal_column_and_files():
    case = _case(files=[{"name": "c_file.txt", "text": "x"}],
                 calls=[{"save": True, "as": "$f", "expect": [{"of": "format", "text": "fmt"}]},
                        {"load": "$f", "as": "$g"},
                        {"attribute": "coef_", "on": "$g", "expect": [{"values": [1], "column": "gpu"}]},
                        {"method": "predict", "on": "$g", "arrays": [X],
                         "refusal": [{"contains": "a", "column": "cpu"}, {"prefix": "b", "column": "gpu"}]}])
    rec = _records(case)[0]
    assert rec["files"] == [{"name": "c_file.txt", "text": "x"}]
    assert [c["op"] for c in rec["calls"]] == ["save", "load", "attribute", "method"]
    assert rec["calls"][1]["on"] == "$f"
    # an exact text or a prefix without a class word is compared with the C library's default-classed record (core9)
    assert rec["calls"][3]["refusal"] == [{"match": "contains", "text": "a", "column": "cpu"},
                                          {"match": "prefix", "text": "ValueError: b", "column": "gpu"}]


def test_refusal_texts_take_the_default_class_word():
    case = _case(calls=[{"method": "predict", "arrays": [X], "refusal": [{"text": "alpha must be in [1,2]", "column": "cpu"},
                                                                         {"text": "TypeError: no", "column": "gpu"},
                                                                         {"contains": "must be", "column": "fast"},
                                                                         {"prefix": "ValueError", "column": "identical"},
                                                                         {"prefix": "n_rows", "column": "gpu_fast"}]}])
    got = [r["text"] for r in _records(case)[0]["calls"][0]["refusal"]]
    assert got == ["ValueError: alpha must be in [1,2]", "TypeError: no", "must be", "ValueError", "ValueError: n_rows"]


def test_a_label_set_method_takes_its_samples_as_block_entries_y():
    # MultiLabelBinarizer's form (adapter_templates/plan.py method_plan: no inputs, one variadic block array y), though
    # the raw manifest still lists X / y as inputs (lane cases-fix, mlb-fix FOR cases2)
    manifest = copy.deepcopy(MANIFEST)
    manifest["estimators"].append(
        {"name": "MLB", "params": [], "attributes": [],
         "methods": [{"name": "fit_transform", "op": "FIT", "inputs": [{"name": "X"}, {"name": "y"}],
                      "python_ragged": cc.LABEL_SETS_RAGGED}]})
    case = {"name": "c", "fixture": "f", "estimator": "MLB",
            "calls": [{"method": "fit_transform",
                       "arrays": [{"key": "y", "dtype": "I64", "rows": 2, "cols": 0, "data": [1, 2]},
                                  {"key": "y", "dtype": "TEXT", "shape": [1], "data": ["c"]},
                                  {"key": "y", "dtype": "F32", "rows": 0, "cols": 0, "data": []}]}]}
    call = _records(case, manifest=manifest)[0]["calls"][0]
    assert [a["to"] for a in call["arrays"]] == ["block"] * 3 and call["arrays"][2]["shape"] == [0]
    assert call["classes"] == 0
    with pytest.raises(cc.MemberCaseError, match="array X"):
        bad = copy.deepcopy(case)
        bad["calls"][0]["arrays"].append(X)
        _records(bad, manifest=manifest)


def test_a_dict_construct_value_takes_its_items_under_dict():
    # section 8.1: {"param", "kind": "dict", "dict": {...}, "numeric_keys"?}, as a call value's (lane cases-fix)
    case = _case(construct=[{"param": "alpha", "kind": "dict", "dict": {"0": 1.0, "1": 2.0}, "numeric_keys": True}])
    (n,) = _records(case)[0]["construct"]
    assert n["kind"] == "dict" and n["dict_keys"] == ["0", "1"] and n["dict_numbers"] == [1.0, 2.0]
    assert n["numeric_keys"] is True and n["value"] is None
    with pytest.raises(cc.MemberCaseError, match="kind: dict, dict"):
        _records(_case(construct=[{"param": "alpha", "kind": "dict", "value": {"a": 1.0}}]))


@pytest.mark.parametrize("change, words", [
    (dict(estimator="Nope"), "not in the manifest"),
    (dict(construct=[{"param": "beta", "kind": "float", "value": 1.0}]), "beta is no parameter"),
    (dict(calls=[{"method": "transform", "arrays": [X]}]), "has no method transform"),
    (dict(calls=[{"method": "predict", "arrays": [dict(X, key="Z")]}]), "array Z"),
    (dict(calls=[{"method": "predict", "values": [{"key": "bogus", "kind": "int", "integer": 1}], "arrays": [X]}]),
     "bogus is not a keyword"),
    (dict(calls=[{"attribute": "nope_"}]), "has no attribute nope_"),
    (dict(calls=[{"method": "predict", "arrays": [dict(X, data=[1, 2, 3])]}]), "needs 4"),
    (dict(calls=[{"method": "predict", "arrays": [X], "expect": [{"same_as": "$zz"}]}]), "earlier call's as"),
    (dict(calls=[{"method": "predict", "arrays": [X], "expect": [{"values": [1]}], "refusal": {"text": "t"}}]),
     "expects no outputs"),
    (dict(calls=[{"method": "predict", "arrays": [X], "refusal": {"text": "t", "prefix": "p"}}]), "one of text"),
    (dict(calls=[{"method": "predict", "arrays": [X], "expect": [{"tolerance": 1e-3}]}]), "at least one of"),
    (dict(column="tpu"), "column is"),
    (dict(calls=[{"load": "$nothing", "as": "$g"}]), "earlier save"),
    (dict(calls=[{"method": "predict", "on": "$other", "arrays": [X]}]), "no such state"),
])
def test_generator_errors_name_the_case(change, words):
    with pytest.raises(cc.MemberCaseError) as err:
        _records(_case(**change))
    assert "member_cases_lane.json case 0 (c)" in str(err.value) and words in str(err.value)


def test_a_refused_call_may_name_unknown_things():
    case = _case(calls=[{"method": "predict", "values": [{"key": "bogus", "kind": "int", "integer": 1}], "arrays": [X],
                         "refusal": {"text": "TypeError: predict() got an unexpected keyword argument 'bogus'"}},
                        {"method": "transform", "refusal": {"any": True}}])
    rec = _records(case)[0]
    assert rec["calls"][1]["refusal"] == [{"match": "any", "text": "", "column": "any"}]


def test_names_and_files_are_unique():
    with pytest.raises(cc.MemberCaseError, match="used twice"):
        _records(_case(), _case())
    one = _case(name="a", files=[{"name": "f", "text": ""}])
    two = _case(name="b", files=[{"name": "f", "text": ""}])
    with pytest.raises(cc.MemberCaseError, match="unique"):
        _records(one, two)


def test_cases_text_counts_the_m_records():
    member = {"fixtures": {}, "estimators": [], "schema_hash": 1}
    text = cc.cases_text(member, {"functions": [], "schema_hash": 1}, _records(_case()))
    lines = text.splitlines()
    assert "# count M 1" in lines
    (m,) = [line for line in lines if line.startswith("M\t")]
    assert m.split("\t")[1].startswith("o") and "slane" in m.split("\t")


def test_cases_from_texts_takes_given_documents():
    member = json.dumps({"fixtures": {}, "schema_hash": 1})
    function = json.dumps({"functions": [], "schema_hash": 1})
    text = cc.cases_from_texts(member, function, [("lane", {"source": "s", "cases": [_case()]})], MANIFEST)
    assert "# count M 1" in text
    assert "# count M 0" in cc.cases_from_texts(member, function, [], None)


def test_the_repository_proof_cases_pass_the_manifest():
    docs = [(lane, doc) for lane, doc in cc.member_case_files(cc.TESTS_DIR) if lane == "proof"]
    assert docs, "src/capi/tests/member_cases_proof.json is missing"
    manifest = json.loads(cc.MANIFEST.read_text(encoding="utf-8"))
    records = cc.member_records(docs, manifest)
    assert len(records) >= 12
    kinds = {r["match"] for rec in records for c in rec["calls"] for r in c["refusal"]}
    assert {"text", "prefix", "contains"} <= kinds
    assert any(rec["files"] for rec in records)
    # a refusal expected on one column only: the proof cases hold none since the CPU library serves every session
    # tensor (2026-12-16); the cases ported from the old package's tests do
    old = cc.member_records([(lane, doc) for lane, doc in cc.member_case_files(cc.TESTS_DIR) if lane == "old_python"],
                            manifest)
    assert any(x["column"] != "any" for rec in old for c in rec["calls"] for x in c["refusal"])


def test_records_survive_a_deep_copy_of_their_input():
    raw = _case()
    before = copy.deepcopy(raw)
    _records(raw)
    assert raw == before


# ---- version 2 (lane cases2; docs/plans/CONFORMANCE_MEMBER_CASES.md section 8) ------------------------------------

V2_MANIFEST = copy.deepcopy(MANIFEST)
V2_MANIFEST["estimators"] += [
    {"name": "Meta", "params": [{"name": "estimator"}, {"name": "estimators"}, {"name": "weights"},
                                {"name": "options"}, {"name": "cats"}],
     "methods": [{"name": "fit", "op": "FIT", "inputs": [{"name": "X"}, {"name": "y"}]},
                 {"name": "partial_fit", "op": "PARTIAL_FIT", "inputs": [{"name": "X"}, {"name": "classes"}]},
                 {"name": "split", "op": "TRANSFORM", "inputs": [{"name": "X"}],
                  "outputs": [{"name": "train"}, {"name": "test"}]},
                 {"name": "spawn", "op": "PREDICT", "outputs": [{"name": "child"}]}],
     "attributes": [{"name": "kernel_"}]},
    {"name": "Meta.load", "constructs": "Meta", "params": [{"name": "path"}], "methods": [], "attributes": []}]
V2_MANIFEST["functions"] = [{"path": "metrics.r2_score", "params": [{"name": "multioutput"}, {"name": "device"}],
                             "signature": [{"name": "y_true"}, {"name": "y_pred"}, {"name": "device"}],
                             "arrays": [{"name": "y_true"}, {"name": "y_pred"}],
                             "outputs": [{"name": "score"}, {"name": "nothing", "conditional": True}]}]


def _v2(case):
    return cc.member_records([("lane", {"source": "a test", "cases": [case]})], V2_MANIFEST)[0]


def test_a_version_one_case_names_no_words():
    assert _records(_case())[0]["words"] == []


def test_construct_refs_dict_vector_and_lists():
    case = {"name": "c", "fixture": "f", "estimator": "Meta",
            "construct": [{"param": "weights", "kind": "array", "value": [1, 2, 3]},
                          {"param": "cats", "kind": "integers", "value": [0, 2]},
                          {"param": "options", "kind": "dict", "dict": {"tol": 1e-3, "method": "lbfgs", "disp": True}}],
            "calls": [{"make": {"estimator": "Reg"}, "as": "$r"},
                      {"make": {"estimator": "Meta", "construct": [{"param": "estimator", "ref": "$r"},
                                                                   {"param": "estimators", "refs": ["$r", "drop"],
                                                                    "names": ["a", "b"]}]}, "as": "$m"}]}
    rec = _v2(case)
    weights, cats, options = rec["construct"]
    assert weights == {"param": "weights", "kind": "array", "value": [1, 2, 3], "cols": 0}
    assert cats["kind"] == "integers" and cats["value"] == [0, 2]
    assert options["dict_keys"] == ["tol", "method", "disp"] and options["dict_texts"] == ["", "lbfgs", ""]
    assert options["dict_numbers"] == [1e-3, "nan", 1.0] and options["numeric_keys"] is False
    one, many = rec["calls"][1]["construct"]
    assert one["kind"] == "estimator" and one["ref"] == "$r"
    assert many["kind"] == "estimators" and many["refs"] == ["$r", "drop"] and many["names"] == ["a", "b"]
    assert {"ref", "refs", "dict", "vector", "construct_lists"} <= set(rec["words"])


def test_bits_fill_reshape_and_input_keywords():
    case = {"name": "c", "fixture": "f", "estimator": "Meta",
            "calls": [{"method": "partial_fit",
                       "values": [{"key": "classes", "kind": "array", "tuple": [0, 1, 2]}],
                       "arrays": [{"key": "X", "dtype": "F32", "shape": [3, 2], "bits": ["3f800000"] * 6}]},
                      {"method": "split", "arrays": [{"key": "X", "dtype": "F64", "shape": [5000, 2],
                                                      "fill": {"rule": "lcg", "seed": 7, "lo": -1.0, "hi": 1.0}}],
                       "as": "$s", "expect": [{"of": "0.0", "count": 3}, {"of": "1.1", "distinct": True}]}]}
    rec = _v2(case)
    fit, split = rec["calls"]
    assert fit["values"][0]["kind"] == "array" and fit["values"][0]["integer"] == 3 and fit["values"][0]["cols"] == 0
    assert fit["arrays"][0]["bits"] == ["3f800000"] * 6 and fit["arrays"][0]["data"] == []
    fill = split["arrays"][0]["fill"]
    assert fill["rule"] == "lcg" and fill["seed"] == 7 and set(fill) == set(cc.FILL_KEYS)
    assert {"array_value", "bits", "fill", "count", "distinct"} <= set(rec["words"])


def test_function_call_states_result_and_relations():
    case = {"name": "c", "fixture": "f", "estimator": "Meta",
            "calls": [{"method": "spawn", "as": "$p", "states": [{"of": "child", "as": "$child"}]},
                      {"attribute": "kernel_", "on": "$child", "as": "$k"},
                      {"result": "kernel_", "states": [{"of": "kernel_", "as": "$kk"}]},
                      {"function": "metrics.r2_score",
                       "values": [{"key": "device", "kind": "str", "text": "tpu"}],
                       "arrays": [{"key": "y_true", "ref": "$k.kernel_"}, {"key": "y_pred", "ref": "$k.kernel_",
                                                                           "shape": [4]}],
                       "as": "$r", "expect": [{"of": "score", "values": [1.0]},
                                              {"of": "nothing", "absent": True},
                                              {"of": "score", "same_as": "$k.kernel_", "ref_apply": "sum",
                                               "ref_scale": 2.0, "tolerance": 1e-6},
                                              {"of": "score", "at": [0], "less_than": "$k.kernel_", "ref_at": [-1]}]},
                      {"training_digest": True, "as": "$t"},
                      {"get_param": "estimator", "expect": [{"of": "kind", "values": [8]}]}]}
    rec = _v2(case)
    spawn, attr, result, fn, digest, param = rec["calls"]
    assert spawn["states"] == [{"of": "child", "at": 0, "as": "$child"}]
    assert attr["on"] == "$child" and result["op"] == "result" and fn["op"] == "function"
    assert [a["to"] for a in fn["arrays"]] == ["block", "block"] and fn["arrays"][1]["shape"] == [4]
    assert fn["expect"][1] == {"of": "nothing", "column": "any", "tolerance": 0.0, "rtol": 0.0, "abs": False,
                               "absent": True}
    assert fn["expect"][2]["ref_apply"] == "sum" and fn["expect"][3]["ref_at"] == [-1]
    assert {"function", "states", "result", "training_digest", "get_param", "absent", "ref_apply", "ref_scale",
            "less_than", "at", "ref_at", "reshape"} <= set(rec["words"])


def test_a_taken_state_s_arrays_go_to_the_block():
    # a state taken by `states` has the core's class: its calls are not checked by name, and every array but X / y /
    # sample_weight is a block array (lane cases-fix: Program.run's arrays, DistributedProgram.fit's targets)
    case = {"name": "c", "fixture": "f", "estimator": "Meta",
            "calls": [{"method": "spawn", "states": [{"of": "child", "as": "$child"}]},
                      {"method": "run", "on": "$child",
                       "arrays": [{"key": "arrays", "dtype": "F32", "rows": 1, "cols": 2, "data": [1, 2]},
                                  {"key": "X", "dtype": "F32", "rows": 1, "cols": 2, "data": [1, 2]}]}]}
    run = _v2(case)["calls"][1]
    assert [a["to"] for a in run["arrays"]] == ["block", "x"]


def test_make_of_a_named_constructor_takes_its_class_and_make_only():
    case = {"name": "c", "fixture": "f", "estimator": "Reg",
            "calls": [{"make": {"estimator": "Meta.load", "construct": [{"param": "path", "kind": "str",
                                                                         "value": "{case_dir}/m"}]}, "as": "$m"},
                      {"attribute": "kernel_", "on": "$m"}]}
    assert "ctor" in _v2(case)["words"]
    only = _v2({"name": "c", "fixture": "f", "estimator": "Reg"})
    assert only["calls"] == [] and only["words"] == ["make_only"]


def test_refusal_or_served_and_contains_all_and_hex_files():
    case = _case(files=[{"name": "b.bin", "hex": "00FF"}],
                 calls=[{"method": "predict", "arrays": [X], "as": "$p",
                         "refusal": {"contains": ["a", "b"], "or_served": True},
                         "expect": [{"finite": True}]},
                        {"method": "predict", "arrays": [dict(X, key="Z")], "refusal": {"any": True}}])
    rec = _v2(case)
    assert rec["files"] == [{"name": "b.bin", "text": "", "hex": "00ff"}]
    assert rec["calls"][0]["refusal"] == [{"match": "contains", "text": "a", "column": "any", "also": ["b"],
                                           "or_served": True}]
    assert rec["calls"][1]["arrays"][0]["to"] == "block"  # undeclared, admitted in a refused call
    assert {"or_served", "contains_all", "hex"} <= set(rec["words"])


@pytest.mark.parametrize("call, words", [
    ({"method": "predict", "arrays": [{"key": "X", "dtype": "F32", "shape": [2, 2], "bits": ["3f80"] * 4}]},
     "8 digits"),
    ({"method": "predict", "arrays": [{"key": "X", "dtype": "F32", "shape": [2, 2], "fill": {"rule": "sin"}}]},
     "fill is"),
    ({"method": "predict", "arrays": [X], "expect": [{"at": [0], "row": 1, "values": [1]}]}, "not given with"),
    ({"method": "predict", "arrays": [X], "expect": [{"apply": "cube", "values": [1]}]}, "apply is one of"),
    ({"method": "predict", "arrays": [X], "as": "$q", "expect": [{"ref_at": [0], "values": [1]}]}, "ONE relation"),
    ({"method": "predict", "arrays": [X], "expect": [{"of": "y", "absent": True, "finite": True}]}, "alone"),
    ({"method": "predict", "arrays": [X], "expect": [{"bits": ["3f800000"], "apply": "sum"}]}, "no apply"),
    ({"function": "nope.nothing"}, "not in the manifest's functions"),
    ({"function": "metrics.r2_score", "values": [{"key": "bogus", "kind": "int", "integer": 1}]}, "not a keyword"),
    ({"method": "predict", "arrays": [X], "states": [{"of": "y"}]}, "as"),
])
def test_version_two_generator_errors(call, words):
    with pytest.raises(cc.MemberCaseError) as err:
        _v2(_case(calls=[call]))
    assert words in str(err.value)


def test_a_call_s_warnings_are_named_beside_its_declared_outputs():
    # lane w878: the reserved RESULT field "notices" of a method's or a function's answer (Session.function's "ran on
    # the CPU for this GPU request"), which no manifest row declares; an attribute read answers none
    warned = [{"of": "notices", "contains": "ran on the CPU", "column": "gpu"},
              {"of": "notices", "absent": True, "column": "cpu"}]
    ids = {"key": "ids", "dtype": "F32", "rows": 2, "cols": 0, "data": [1, 2]}
    rec = _v2(_case(estimator="Layer", construct=[], calls=[
        {"method": "forward", "arrays": [ids], "expect": warned},
        {"function": "metrics.r2_score", "expect": [{"of": "notices", "contains": "undefined"}]}]))
    assert [(x["of"], x["column"]) for x in rec["calls"][0]["expect"]] == [("notices", "gpu"), ("notices", "cpu")]
    assert rec["calls"][0]["expect"][0]["contains"] == ["ran on the CPU"]
    with pytest.raises(cc.MemberCaseError) as err:
        _v2(_case(calls=[{"attribute": "coef_", "expect": [{"of": "notices", "contains": "undefined"}]}]))
    assert "expectation of 'notices'" in str(err.value)


def test_damaged_bytes_are_a_new_blob_a_later_load_reads():
    rec = _v2(_case(calls=[
        {"save": True, "as": "$f"},
        {"damage": "$f", "truncate": -1, "as": "$short", "expect": [{"of": "length", "finite": True}]},
        {"damage": "$short", "flip": 16, "mask": 1, "after": "coef", "as": "$bad"},
        {"load": "$bad", "as": "$l", "refusal": {"contains": "truncated"}},
        {"damage": "$f", "flip": -40, "mask": [238, 175], "after": "format.npy", "last": True, "as": "$sum"},
        {"state_save": True, "as": "$s"},
        {"damage": "$s", "flip": 0, "as": "$t"},
        {"state_load": "$t", "as": "$m", "refusal": {"any": True}}]))
    assert [c["on"] for c in rec["calls"][1:4]] == ["$f", "$short", "$bad"]
    assert rec["calls"][1]["damage"] == {"kind": "truncate", "at": -1, "after": "", "last": False, "mask": [255]}
    assert rec["calls"][2]["damage"] == {"kind": "flip", "at": 16, "after": "coef", "last": False, "mask": [1]}
    assert rec["calls"][4]["damage"] == {"kind": "flip", "at": -40, "after": "format.npy", "last": True,
                                         "mask": [238, 175]}
    assert "damage" not in rec["calls"][3] and "damage" in rec["words"]


def test_a_states_saved_parts_are_given_in_order():
    rec = _v2(_case(calls=[
        {"import_parts": True, "arrays": [{"key": "words", "dtype": "I64", "shape": [2], "data": [1, 2]},
                                          {"key": "text", "dtype": "U8", "shape": [2], "data": [97, 0]}]},
        {"import_parts": True, "arrays": [{"key": "words", "dtype": "I64", "shape": [1], "data": [1]}],
         "refusal": {"contains": "not"}}]))
    assert rec["calls"][0]["op"] == "import_parts" and rec["calls"][0]["on"] == "$self"
    assert [(a["key"], a["to"], a["dtype"]) for a in rec["calls"][0]["arrays"]] == [
        ("words", "block", "I64"), ("text", "block", "U8")]
    assert "import_parts" in rec["words"]


@pytest.mark.parametrize("call, words", [
    ({"import_parts": True}, "beside the parts"),
    ({"import_parts": 1, "arrays": [X]}, "import_parts is true"),
    ({"import_parts": True, "arrays": [X]}, "a key of its own"),
    ({"import_parts": True, "arrays": [{"key": "w", "dtype": "I64", "shape": [1], "data": [1]}],
      "expect": [{"of": "y", "finite": True}]}, "answers a state"),
])
def test_import_parts_call_errors(call, words):
    with pytest.raises(cc.MemberCaseError) as err:
        _v2(_case(calls=[call]))
    assert words in str(err.value)


@pytest.mark.parametrize("call, words", [
    ({"damage": "$g", "flip": 0, "as": "$b"}, "names an earlier save's"),
    ({"damage": "$f", "as": "$b"}, "one of truncate / flip"),
    ({"damage": "$f", "truncate": 1, "flip": 1, "as": "$b"}, "one of truncate / flip"),
    ({"damage": "$f", "truncate": 1, "mask": 1, "as": "$b"}, "mask is flip's"),
    ({"damage": "$f", "flip": 1, "mask": 256, "as": "$b"}, "mask is flip's"),
    ({"damage": "$f", "flip": 1, "mask": [], "as": "$b"}, "mask is flip's"),
    ({"damage": "$f", "flip": 1, "mask": [1, 0], "as": "$b"}, "mask is flip's"),
    ({"damage": "$f", "flip": 1, "last": True, "as": "$b"}, "last is true, beside after"),
    ({"damage": "$f", "flip": 1, "after": "", "as": "$b"}, "after is a text"),
    ({"damage": "$f", "flip": 1}, "names its result with as"),
    ({"damage": "$f", "flip": 1, "as": "$b", "refusal": {"any": True}}, "the later load's"),
    ({"load": "$f", "flip": 1, "as": "$b"}, "are a damage call's"),
])
def test_damage_call_errors(call, words):
    with pytest.raises(cc.MemberCaseError) as err:
        _v2(_case(calls=[{"save": True, "as": "$f"}, call]))
    assert words in str(err.value)


def test_saved_bytes_are_a_construct_value():
    """Lane w777: a named constructor takes the bytes an earlier save answered; any other name is an error."""
    make = {"make": {"estimator": "Layer", "construct": [{"param": "weight", "saved": "$f"}]}, "as": "$n"}
    rec = _v2(_case(calls=[{"save": True, "as": "$f"}, make]))
    assert rec["calls"][1]["construct"] == [{"param": "weight", "kind": "saved", "value": None, "cols": 0, "saved": "$f"}]
    assert "saved_bytes" in rec["words"]
    with pytest.raises(cc.MemberCaseError) as err:
        _v2(_case(calls=[make]))
    assert "naming an earlier save's" in str(err.value)


EVERY_MANIFEST = copy.deepcopy(MANIFEST)
EVERY_MANIFEST["estimators"].append(
    {"name": "Net", "params": [],
     "methods": [{"name": "state_dict", "op": "PREDICT", "outputs": [{"name": "state", "named": True}]},
                 {"name": "load_state_dict", "op": "PREDICT", "arrays": [], "arrays_named": True,
                  "outputs": [{"name": "self", "kind": "self"}]},
                 {"name": "forward", "op": "PREDICT", "arrays": [{"name": "ids"}], "outputs": [{"name": "y"}]}],
     "attributes": []})


def test_every_field_round_trip_names_its_word():
    case = {"name": "c", "fixture": "f", "estimator": "Net",
            "calls": [{"method": "state_dict", "as": "$a"},
                      {"method": "load_state_dict", "arrays": [{"key": "", "ref": "$a.*"}]},
                      {"method": "state_dict", "as": "$b", "expect": [{"of": "*", "same_as": "$a.*"}]}]}
    rec = cc.member_records([("lane", {"source": "a test", "cases": [case]})], EVERY_MANIFEST)[0]
    assert "every_field" in rec["words"]
    (whole,) = rec["calls"][1]["arrays"]
    assert whole["ref"] == "$a.*" and whole["to"] == "block"
    (x,) = rec["calls"][2]["expect"]
    assert x["of"] == "*" and x["same_as"] == "$a.*"


def test_a_literal_array_of_a_mapping_method_keeps_the_callers_key():
    # Sequential.load_state_dict declares ONE variadic array (state_dict) and the caller names each tensor; a method
    # whose arrays have their own names still refuses another key
    manifest = copy.deepcopy(EVERY_MANIFEST)
    (net,) = [e for e in manifest["estimators"] if e["name"] == "Net"]
    (load,) = [m for m in net["methods"] if m["name"] == "load_state_dict"]
    load["arrays"] = [{"name": "state_dict", "variadic": True, "optional": True}]
    weight = {"key": "0.weight", "dtype": "F32", "shape": [1, 2], "data": [0.5, -1.0]}

    def read_case(method):
        case = {"name": "c", "fixture": "f", "estimator": "Net", "calls": [{"method": method, "arrays": [weight]}]}
        return cc.member_records([("lane", {"source": "a test", "cases": [case]})], manifest)[0]

    (given,) = read_case("load_state_dict")["calls"][0]["arrays"]
    assert given["key"] == "0.weight" and given["to"] == "block" and given["shape"] == [1, 2]
    with pytest.raises(cc.MemberCaseError) as err:
        read_case("forward")
    assert "array 0.weight is neither an array the method declares (ids)" in str(err.value)


FORWARD_MANIFEST = {"estimators": [
    {"name": "Ranker", "params": [],
     "methods": [{"name": "fit", "op": "FIT", "inputs": [{"name": "X"}, {"name": "y"}, {"name": "sample_weight"}],
                  "params": [{"name": "group_id", "array_block": True}, {"name": "eval_set", "array_block": True},
                             {"name": "eval_at"}]}]},
    {"name": "Select", "params": [{"name": "estimator"}],
     "methods": [{"name": "fit", "op": "FIT", "inputs": [{"name": "X"}, {"name": "y"}],
                  "fit_keywords_of": "estimator"}]},
    {"name": "Steps", "params": [{"name": "steps"}],
     "methods": [{"name": "fit", "op": "FIT", "inputs": [{"name": "X"}, {"name": "y"}], "fit_keywords_of": "steps"}]}]}


def _forward_case(make, keys, values=()):
    given = [{"key": k, "dtype": "I64", "shape": [2], "data": [0, 1]} for k in keys]
    calls = [{"make": {"estimator": "Ranker"}, "as": "$r"}, {"make": make, "as": "$s"},
             {"clone": True, "on": "$s", "as": "$c"},
             {"method": "fit", "on": "$c", "arrays": [X] + given, "values": list(values)}]
    return _records({"name": "c", "fixture": "f", "calls": calls}, manifest=FORWARD_MANIFEST)[0]["calls"][-1]


def test_a_fit_takes_the_array_keywords_it_forwards():
    # RFE.fit(X, y, group_id=, eval_set=(X, y)) over a ranking booster: each item of eval_set is an entry under its key
    select = {"estimator": "Select", "construct": [{"param": "estimator", "ref": "$r"}]}
    call = _forward_case(select, ["group_id", "eval_set", "eval_set"], [{"key": "eval_at", "kind": "int", "integer": 3}])
    assert [(a["key"], a["to"]) for a in call["arrays"]] == [
        ("X", "x"), ("group_id", "block"), ("eval_set", "block"), ("eval_set", "block")]
    steps = {"estimator": "Steps", "construct": [{"param": "steps", "refs": ["$r"], "names": ["rank"]}]}
    call = _forward_case(steps, ["rank__group_id", "rank__sample_weight"])
    assert [a["to"] for a in call["arrays"]] == ["x", "block", "block"]


@pytest.mark.parametrize("key", ["qid", "rank__group_id"])
def test_a_fit_refuses_an_array_its_estimator_does_not_take(key):
    select = {"estimator": "Select", "construct": [{"param": "estimator", "ref": "$r"}]}
    with pytest.raises(cc.MemberCaseError) as err:
        _forward_case(select, [key])
    assert "array %s is neither an array the method declares" % key in str(err.value)


def test_every_field_differs_from_is_read():
    # (a round trip's guard: the getter on the changed state answers something else than what is set)
    case = {"name": "c", "fixture": "f", "estimator": "Net",
            "calls": [{"method": "state_dict", "as": "$a"},
                      {"method": "state_dict", "as": "$b", "expect": [{"of": "*", "differs_from": "$a.*"}]}]}
    rec = cc.member_records([("lane", {"source": "a test", "cases": [case]})], EVERY_MANIFEST)[0]
    (x,) = rec["calls"][1]["expect"]
    assert x["of"] == "*" and x["differs_from"] == "$a.*" and "same_as" not in x


def test_own_member_refs_give_the_bag_its_own_trees():
    # (a bag's estimators_ = value takes the bag's own trees read back (one per member), then the bag is fitted again
    # with another seed; its prediction after the set is the first fit's. The verify lane's trees, of another
    # construction than the default bag's members, are no longer made)
    e = {"name": "Bag", "params": [{"name": "n_estimators", "default": 3}, {"name": "random_state", "default": None}],
         "methods": [{"name": "fit", "op": "FIT"}, {"name": "predict", "op": "PREDICT"},
                     {"name": "set_estimators", "op": "PREDICT", "python_property_setter": "estimators_"}],
         "attributes": [{"name": "estimators_"}]}
    world = cc._World(cc._Manifest({"estimators": [e]}), {}, {}, {})
    state = cc._State("$s", "Bag", e)
    m = cc._Manifest.method(e, "set_estimators")
    calls = [{"make": {"estimator": "Tree", "construct": []}, "as": "$k1"},
             {"method": "fit", "on": "$k1", "arrays": []},
             {"make": {"estimator": "Bag", "construct": []}, "as": "$s"},
             {"method": "fit", "on": "$s", "arrays": []}]
    call = {"method": "set_estimators", "on": "$s", "values": [{"key": "value", "refs": ["$k1"]}]}
    after = cc._own_member_refs(world, e, {}, state, m, call, calls)
    trees = call["values"][0]["refs"]
    assert len(trees) == 3 and "$k1" not in json.dumps(calls)
    read, first, seed, refit, guard = calls[2:]
    assert read["result"] == "estimators_" and [s["as"] for s in read["states"]] == trees
    assert read["expect"] == [{"of": "estimators_", "count": 3}]
    assert first["method"] == "predict" and seed["set_params"] == [{"key": "random_state", "kind": "int", "integer": 1}]
    assert refit["method"] == "fit" and guard["expect"] == [{"differs_from": first["as"]}]
    (again,) = after
    assert again["method"] == "predict" and again["expect"] == [{"same_as": first["as"]}]
    # (a classifier: its probabilities on separated groups are the same for any draw, so the second fit is also given
    # its labels rotated, and the guard holds on it too)
    e["methods"].append({"name": "predict_proba", "op": "PREDICT_PROBA"})
    y = {"key": "y", "dtype": "F32", "rows": 4, "cols": 0, "data": [0.0, 0.0, 1.0, 1.0]}
    calls = [{"make": {"estimator": "Bag", "construct": []}, "as": "$s"},
             {"method": "fit", "on": "$s", "arrays": [y]}]
    call = {"method": "set_estimators", "on": "$s", "values": [{"key": "value", "refs": ["$k1"]}]}
    (again,) = cc._own_member_refs(world, e, {}, state, m, call, calls)
    assert [c.get("method") for c in calls[2:]] == [None, "predict_proba", None, "fit", "predict_proba"]
    first, refit, guard = calls[3], calls[5], calls[6]
    assert refit["arrays"][0]["data"] == [1.0, 1.0, 0.0, 0.0] and y["data"] == [0.0, 0.0, 1.0, 1.0]
    assert guard["expect"] == [{"differs_from": first["as"]}]
    assert again["method"] == "predict_proba" and again["expect"] == [{"same_as": first["as"]}]
    # (three classes: each row gets the next; a fit with no labels to move makes no case)
    change = [{"method": "fit", "arrays": [{"key": "y", "data": [2, 0, 1, 1]}]}]
    assert cc._rotate_labels(change) and change[0]["arrays"][0]["data"] == [0, 1, 2, 2]
    assert not cc._rotate_labels([{"method": "fit", "arrays": [{"key": "y", "data": [1, 1]}]}])
    calls = [{"make": {"estimator": "Bag", "construct": []}, "as": "$s"}, {"method": "fit", "on": "$s", "arrays": []}]
    with pytest.raises(cc._NoCase):
        cc._own_member_refs(world, e, {}, state, m, dict(call), calls)
    # (any other method: nothing is touched)
    assert cc._own_member_refs(world, e, {}, state, {"name": "predict"}, call, calls) == []


def test_round_trip_change_moves_the_fits_own_seed():
    # (a class whose seed is the fit's own keyword (Sequential.fit(seed=0)): the change is the fit made again with
    # another seed, never the same fit, which lands on the same state)
    e = {"name": "Seq", "params": [],
         "methods": [{"name": "fit", "op": "FIT", "params": [{"name": "seed", "default": 0}, {"name": "epochs"}]},
                     {"name": "load_state_dict", "op": "PREDICT"}]}
    world = cc._World(cc._Manifest({"estimators": [e]}), {}, {}, {})
    state = cc._State("$s", "Seq", e)
    calls = [{"method": "fit", "on": "$s", "arrays": [], "values": [{"key": "epochs", "kind": "int", "integer": 2}]}]
    (refit,) = cc._round_trip_change(world, state, cc._Manifest.method(e, "load_state_dict"), calls)
    assert refit["values"] == [{"key": "epochs", "kind": "int", "integer": 2},
                               {"key": "seed", "kind": "int", "integer": 1}]
    calls[0]["values"].append({"key": "seed", "kind": "int", "integer": 5})
    (refit,) = cc._round_trip_change(world, state, cc._Manifest.method(e, "load_state_dict"), calls)
    assert refit["values"][-1] == {"key": "seed", "kind": "int", "integer": 6} and len(refit["values"]) == 2


def test_drops_settings_reads_the_default_call():
    # (a lane's call that passes a setting the default call drops (Program.run's dynamic_shapes) comes after a lane
    # whose call is at its defaults: its operands may be shaped for that setting)
    m = {"name": "run", "params": [{"name": "dynamic_shapes", "default": False}], "arrays": [{"name": "arrays"}]}
    assert cc._drops_settings({"method": "run", "values": [{"key": "dynamic_shapes", "kind": "bool", "integer": 1}]}, m)
    assert cc._drops_settings({"method": "run", "keywords": {"optimize": True}}, m)
    assert not cc._drops_settings({"method": "run", "arrays": [{"key": "arrays", "shape": [2, 3]}]}, m)
    assert not cc._drops_settings({"method": "run", "values": [{"key": "optimizer", "ref": "$opt"}]}, m)


def test_inout_verify_call_is_stated_and_refusal_lanes_are_no_state():
    # (a verify call marked inout (the verify digests its INOUT arrays as left) is the same call: stated when no later
    # call reads it back; with an "as" it is not)
    world = cc._World(cc._Manifest({"estimators": []}), {}, {}, {})
    out, _ = cc._verify_calls_m(world, [{"method": "step_accumulated", "inout": True, "arrays": []}], [], [], "$s",
                                "SGD", {})
    assert out == [{"values": [], "arrays": [], "method": "step_accumulated", "on": "$s"}]
    with pytest.raises(cc._NoCase):
        cc._verify_calls_m(world, [{"method": "step", "inout": True, "as": "$x", "arrays": []}], [], [], "$s", "SGD", {})
    # (a refusal lane is no state for the method its run is refused at, its last call; its other calls still are)
    lane = {"expect_refusal": "takes step(grads, max_norm) only",
            "calls": [{"method": "bind_params"}, {"method": "step_accumulated"}]}
    assert cc._refused_lane_call(lane, "step_accumulated")
    assert not cc._refused_lane_call(lane, "bind_params")
    assert not cc._refused_lane_call(dict(lane, expect_refusal=""), "step_accumulated")


def test_a_table_x_names_its_word_and_keeps_its_cells():
    # (a table X: its columns as given, each cell's kind kept for the runner's CELLS pieces; member_cases_run.h
    # mc_table_of)
    columns = [[0, 0.5, True, None], ["rouge", "blå", "緑", "new"]]
    case = {"name": "c", "fixture": "f", "estimator": "Net",
            "calls": [{"method": "forward", "arrays": [{"key": "ids", "table": columns}]}]}
    rec = cc.member_records([("lane", {"source": "a test", "cases": [case]})], EVERY_MANIFEST)[0]
    assert "table" in rec["words"]
    (whole,) = rec["calls"][0]["arrays"]
    assert whole["table"] == columns and whole["dtype"] == "" and whole["to"] == "block"


@pytest.mark.parametrize("table", [[], [[]], [[1, 2], [3]], [[1, [2]]], "X"])
def test_a_table_x_is_refused_unless_its_columns_hold_cells(table):
    case = {"name": "c", "fixture": "f", "estimator": "Net",
            "calls": [{"method": "forward", "arrays": [{"key": "ids", "table": table}]}]}
    with pytest.raises(cc.MemberCaseError) as err:
        cc.member_records([("lane", {"source": "a test", "cases": [case]})], EVERY_MANIFEST)
    assert "table array ids" in str(err.value)


def test_a_strided_array_names_its_word_and_keeps_its_strides():
    # (a strided, column-major or zero-stride array: its C-order data and one element stride per axis, laid out by
    # member_cases_run.h mc_strided_word)
    given = {"key": "ids", "dtype": "I32", "shape": [2, 1, 5], "data": list(range(10)), "strides": [10, 10, 2]}
    filled = {"key": "ids", "dtype": "F32", "shape": [2, 3], "fill": {"rule": "lcg", "seed": 1, "lo": 0, "hi": 1},
              "strides": [0, 1]}
    case = {"name": "c", "fixture": "f", "estimator": "Net",
            "calls": [{"method": "forward", "arrays": [given]}, {"method": "forward", "arrays": [filled]}]}
    rec = cc.member_records([("lane", {"source": "a test", "cases": [case]})], EVERY_MANIFEST)[0]
    assert "strides" in rec["words"]
    assert rec["calls"][0]["arrays"][0]["strides"] == [10, 10, 2]
    assert rec["calls"][1]["arrays"][0]["strides"] == [0, 1]


def test_a_none_array_is_its_word_alone():
    # (a None item of an array list: NULL data, member_cases_run.h mc_arrays)
    case = {"name": "c", "fixture": "f", "estimator": "Net",
            "calls": [{"method": "forward", "arrays": [{"key": "ids", "none": True}]}]}
    rec = cc.member_records([("lane", {"source": "a test", "cases": [case]})], EVERY_MANIFEST)[0]
    assert "none" in rec["words"] and rec["calls"][0]["arrays"][0]["none"] is True
    for bad in ({"key": "ids", "none": False}, {"key": "ids", "none": True, "dtype": "F32"}):
        case = {"name": "c", "fixture": "f", "estimator": "Net", "calls": [{"method": "forward", "arrays": [bad]}]}
        with pytest.raises(cc.MemberCaseError) as err:
            cc.member_records([("lane", {"source": "a test", "cases": [case]})], EVERY_MANIFEST)
        assert "none array ids" in str(err.value)


def test_text_given_as_bytes_and_an_integer_array_with_missing_values_name_their_words():
    # (text_hex: a TEXT vector whose values are bytes, the only way a case holds bytes that are not UTF-8,
    # member_cases_run.h mc_text_hex; int_na: an I32 / I64 array lent with MOJOLEARN_STRIDED_INT_NA, mc_strided_word)
    texts = {"key": "ids", "dtype": "TEXT", "shape": [2], "text_hex": ["6162", "FF61"]}
    whole = {"key": "ids", "dtype": "I32", "shape": [3], "data": [1, -2147483648, 3], "int_na": True}
    case = {"name": "c", "fixture": "f", "estimator": "Net",
            "calls": [{"method": "forward", "arrays": [texts]}, {"method": "forward", "arrays": [whole]}]}
    rec = cc.member_records([("lane", {"source": "a test", "cases": [case]})], EVERY_MANIFEST)[0]
    assert {"text_hex", "int_na"} <= set(rec["words"])
    assert rec["calls"][0]["arrays"][0]["text_hex"] == ["6162", "ff61"]
    assert rec["calls"][0]["arrays"][0]["data"] == []
    assert rec["calls"][1]["arrays"][0]["int_na"] is True
    for bad, words in (({"key": "ids", "dtype": "TEXT", "shape": [1], "text_hex": ["6"]}, "given by text_hex"),
                       ({"key": "ids", "dtype": "TEXT", "shape": [1], "text_hex": ["6100"]}, "given by text_hex"),
                       ({"key": "ids", "dtype": "TEXT", "shape": [2], "text_hex": ["61"]}, "given by text_hex"),
                       ({"key": "ids", "dtype": "F32", "shape": [1], "text_hex": ["61"]}, "given by text_hex"),
                       ({"key": "ids", "dtype": "F32", "shape": [1], "data": [1.0], "int_na": True}, "int_na is true"),
                       ({"key": "ids", "dtype": "I32", "shape": [1], "data": [1], "int_na": False}, "int_na is true")):
        case = {"name": "c", "fixture": "f", "estimator": "Net", "calls": [{"method": "forward", "arrays": [bad]}]}
        with pytest.raises(cc.MemberCaseError) as err:
            cc.member_records([("lane", {"source": "a test", "cases": [case]})], EVERY_MANIFEST)
        assert words in str(err.value)


@pytest.mark.parametrize("strides", [[1], [1, -1], [1, 1.5], "1"])
def test_a_strided_array_is_refused_unless_one_whole_stride_per_axis(strides):
    case = {"name": "c", "fixture": "f", "estimator": "Net",
            "calls": [{"method": "forward", "arrays": [{"key": "ids", "dtype": "F32", "shape": [2, 2],
                                                         "data": [1, 2, 3, 4], "strides": strides}]}]}
    with pytest.raises(cc.MemberCaseError) as err:
        cc.member_records([("lane", {"source": "a test", "cases": [case]})], EVERY_MANIFEST)
    assert "array ids's strides" in str(err.value)


@pytest.mark.parametrize("call, words", [
    ({"method": "forward", "arrays": [{"key": "ids", "ref": "$a.*"}]}, "whose arrays the caller names"),
    ({"method": "load_state_dict", "arrays": [{"key": "", "ref": "$zz.*"}]}, "whose arrays the caller names"),
    ({"method": "state_dict", "expect": [{"of": "*", "same_as": "$a.state"}]}, "differs_from: \"$k.*\""),
    ({"method": "state_dict", "expect": [{"of": "*", "same_as": "$a.*", "finite": True}]}, "differs_from: \"$k.*\""),
    ({"method": "state_dict", "expect": [{"of": "*", "same_as": "$a.*", "differs_from": "$a.*"}]},
     "differs_from: \"$k.*\""),
])
def test_every_field_errors(call, words):
    case = {"name": "c", "fixture": "f", "estimator": "Net", "calls": [{"method": "state_dict", "as": "$a"}, call]}
    with pytest.raises(cc.MemberCaseError) as err:
        cc.member_records([("lane", {"source": "a test", "cases": [case]})], EVERY_MANIFEST)
    assert words in str(err.value)


def test_the_repository_case_files_pass_the_manifest():
    docs = cc.member_case_files(cc.TESTS_DIR)
    manifest = json.loads(cc.MANIFEST.read_text(encoding="utf-8"))
    records = cc.member_records(docs, manifest)
    assert all(set(r["words"]) <= set(cc.V2_WORDS) for r in records)


# ---- A STATE A CALL RETURNS (lane w632, module note): taken with `states`, never by the call's own `as` -------------

STATE_MANIFEST = copy.deepcopy(V2_MANIFEST)
STATE_MANIFEST["functions"] += [
    {"path": "io.read", "params": [{"name": "path"}], "signature": [{"name": "path"}], "arrays": [],
     "outputs": [{"name": "data", "kind": "state", "dtype": "I64", "kind_name": "Reg"}]},
    {"path": "io.split", "params": [{"name": "path"}], "signature": [{"name": "path"}], "arrays": [],
     "outputs": [{"name": "left", "kind": "state", "dtype": "I64"}, {"name": "count", "kind": "scalar", "dtype": "I64"}]}]
PATH = {"key": "path", "kind": "str", "text": "{case_dir}/f.bin"}


def _state_case(calls):
    case = {"name": "c", "fixture": "f", "calls": calls}
    return cc.member_records([("lane", {"source": "a test", "cases": [case]})], STATE_MANIFEST)[0]


def test_a_function_s_state_is_taken_by_states_and_called_on():
    rec = _state_case([{"function": "io.read", "values": [PATH], "states": [{"of": "data", "as": "$d"}]},
                       {"method": "predict", "on": "$d", "arrays": [X], "as": "$p"},
                       {"function": "io.split", "values": [PATH], "as": "$s",
                        "states": [{"of": "left", "as": "$l"}], "expect": [{"of": "count", "values": [1]}]},
                       {"method": "predict", "on": "$l", "arrays": [X], "expect": [{"same_as": "$p"}]}])
    read, predict, split, again = rec["calls"]
    assert read["states"] == [{"of": "data", "at": 0, "as": "$d"}] and read["as"] == ""
    assert predict["on"] == "$d" and again["on"] == "$l"
    # (a function with a state beside other outputs: its answer named by as, its state by states)
    assert split["as"] == "$s" and split["states"] == [{"of": "left", "at": 0, "as": "$l"}]
    assert "states" in rec["words"] and "function" in rec["words"]


@pytest.mark.parametrize("calls, words", [
    # as on a function that answers only states: nothing else to name
    ([{"function": "io.read", "values": [PATH], "as": "$back"}], "answers only states (data)"),
    # on naming a call's answer (lane w631's held calls): the words say to take the state with states
    ([{"function": "io.split", "values": [PATH], "as": "$s", "states": [{"of": "left", "as": "$l"}]},
      {"method": "predict", "on": "$s", "arrays": [X]}],
     "$s is a call's answer"),
    # states naming an output the function marks as no state
    ([{"function": "io.split", "values": [PATH], "states": [{"of": "count", "as": "$c"}]}],
     "io.split has no state output count (its state outputs: left)"),
    # (audit w632a) a served function's new state left untaken: the C replay would never free it
    ([{"function": "io.read", "values": [PATH]}], "io.read answers the new state data: take it with \"states\""),
    ([{"function": "io.split", "values": [PATH], "as": "$s", "expect": [{"of": "count", "values": [1]}]}],
     "io.split answers the new state left: take it with \"states\""),
])
def test_a_returned_state_is_refused_in_words(calls, words):
    with pytest.raises(cc.MemberCaseError) as err:
        _state_case(calls)
    assert words in str(err.value)


def test_a_refused_function_call_takes_no_state():
    # (audit w632a) a call that expects a refusal answers no state: nothing to take, so no `states` is asked of it
    rec = _state_case([{"function": "io.read", "values": [{"key": "path", "kind": "str", "text": "no_such.bin"}],
                        "refusal": {"contains": "FileNotFoundError"}}])
    assert rec["calls"][0]["op"] == "function" and not rec["calls"][0].get("states")


def test_the_restored_read_back_and_the_catalog_import_cases_take_their_states():
    # the repository's two cases of this lane, against the repository's manifest
    docs = [(lane, doc) for lane, doc in cc.member_case_files(cc.TESTS_DIR) if lane in ("h5ad_write", "catalog_import")]
    assert sorted(lane for lane, _ in docs) == ["catalog_import", "h5ad_write"]
    manifest = json.loads(cc.MANIFEST.read_text(encoding="utf-8"))
    records = {r["name"]: r for r in cc.member_records(docs, manifest)}
    trip = records["write_h5ad_round_trip"]["calls"]
    read = next(c for c in trip if c["op"] == "function" and c["name"] == "adapters.h5ad.read_h5ad")
    assert read["states"] == [{"of": "adata", "at": 0, "as": "$back"}]
    back = [c for c in trip if c["op"] == "method" and c["on"] == "$back"]
    assert len(back) == 5  # (audit w632a) X, obsm, the CSR layer, a text column and a categorical
    # (audit w632a) each read-back get compared field by field with the get before the write (every_field)
    assert all(x["of"] == "*" and x["same_as"].endswith(".*") for c in back for x in c["expect"])
    assert "every_field" in records["write_h5ad_round_trip"]["words"]
    run = records["mnist_12_import_run"]["calls"]
    assert [s["as"] for c in run for s in c.get("states", [])] == ["$net", "$g", "$net2"]


# ---- THE READER (lane cases-one, 2026-12-10): `read_cases` is the exact inverse of `cases_text` -----------------------

EDGE = {"n": None, "t": True, "f": False, "zero": 0, "neg": -7, "big": 2 ** 70, "nbig": -(2 ** 64) - 1,
        "fl": [0.0, -0.0, 1.0, 0.1, 1e300, 5e-324, -2.5e-8, 1e16, 123456789.123456789],
        "words": [float("nan"), float("inf"), float("-inf")],
        "texts": ["", "a\tb", "a\nb", "a\rb", "back\\slash", "\\t literal", "\x01\x1f\x7f", "é中\U0001f600",
                  "\u0085     \x1c\x1d\x1e", "ends\\", "k\tey"],
        "nest": {"": [], "o": {}, "a": [[], [{}], [[1]]], "k\ney": {"x\\": "y"}}}


def _tokens_of(value):
    return cc.tokens(value, [])


def test_read_cases_inverts_every_token_form():
    member = {"schema_hash": 12345678901234567890, "fixtures": {"shared": {"rows": 1}, "edge": EDGE},
              "estimators": [EDGE, {"name": "A"}], "split_outputs": [{"y": [-0.0]}], "verify_lanes": [EDGE]}
    function = {"schema_hash": 12345678901234567890, "functions": [EDGE, {"function": "f", "cases": []}]}
    text = cc.cases_text(member, function, [EDGE])
    got = cc.read_cases(text)
    assert got["schema_hash"] == got["function_schema_hash"] == 12345678901234567890
    # token equality: the same types, -0.0 kept, nan / inf words, key order (dict equality ignores order and nan)
    assert _tokens_of(got["F"]) == _tokens_of(member["fixtures"])
    for kind, values in (("E", member["estimators"]), ("S", member["split_outputs"]), ("V", member["verify_lanes"]),
                         ("X", function["functions"]), ("M", [EDGE])):
        assert [_tokens_of(v) for v in got[kind]] == [_tokens_of(v) for v in values]
        assert [list(_keys(v)) for v in got[kind]] == [list(_keys(v)) for v in values]
    assert type(got["E"][0]["big"]) is int and type(got["E"][0]["fl"][2]) is float
    assert str(got["E"][0]["fl"][1]) == "-0.0"
    assert got["E"][0]["texts"] == EDGE["texts"]
    back_member, back_function = cc.documents(got)
    assert back_member["fixture"] == {"rows": 1}
    assert cc.cases_text(back_member, back_function, got["M"]) == text


def _keys(value):
    """Every object key of a value in pre-order (the order an output keyed on them would follow)."""
    if isinstance(value, dict):
        for k, v in value.items():
            yield k
            yield from _keys(v)
    elif isinstance(value, list):
        for v in value:
            yield from _keys(v)


def test_read_cases_refuses_a_count_or_token_mismatch():
    text = cc.cases_text({"fixtures": {}, "estimators": [{"a": 1}], "schema_hash": 1},
                         {"functions": [], "schema_hash": None})
    assert cc.read_cases(text)["function_schema_hash"] is None
    with pytest.raises(ValueError, match="counts"):
        cc.read_cases(text.replace("# count E 1", "# count E 2"))
    with pytest.raises(ValueError, match="over"):
        cc.read_cases(text.replace("E\to1\tka\ti1", "E\to1\tka\ti1\ti2"))


# ---- THE PARTS (lane w1285): one file a unit and an index; the reader gives back the one text they were cut from -------

OWNERS = {"estimators": {"Ridge": "linear", "Session": "nnsession", "Program": "nnsession", "SCVI": "nnscvi"},
          "functions": {"special.gamma": "special", "special.erf": "special", "stats.norm.pdf": "dists",
                        "library_version": "front"}}


def _parts_case():
    """(the whole text, the parts by record): one record of each kind, the units interleaved."""
    session = {"estimator": "Session", "calls": [
        {"method": "tensor"}, {"method": "function", "values": [{"key": "function", "kind": "str", "text": "special.gamma"}]}]}
    member = {"schema_hash": 7, "fixtures": {"shared": {"rows": 1}}, "estimators": [{"name": "Ridge"}, {"name": "Session"}],
              "split_outputs": [{"estimator": "Ridge", "method": "predict"}],
              "verify_lanes": [{"name": "a", "verify": {"estimator": "Ridge"}}, {"name": "b", "verify": session},
                               {"name": "c", "function": "stats.norm.pdf"}, {"name": "d", "verify": {"estimator": "Ridge"}}]}
    function = {"schema_hash": 7, "functions": [{"function": "special.gamma"}, {"function": "library_version"}]}
    cases = [{"estimator": "Ridge", "calls": []}]
    parts = ["shared_fixtures", "linear", "nnsession", "linear", "linear", "special", "dists", "linear", "special", "front",
             "linear"]
    records = cc.case_records(member, function, cases)
    assert [cc.record_part(kind, value, OWNERS) for kind, value in records] == parts
    return cc.cases_text(member, function, cases), parts


def _joined(files, **changed):
    held = {name: text.encode("utf-8") for name, text in dict(files, **changed).items()}
    return cc.join_text(held[cc.INDEX_NAME].decode("utf-8"), held.get)


def test_a_record_lies_in_the_part_of_its_unit():
    def part(kind, value):
        return cc.record_part(kind, value, OWNERS)

    def session(*names):
        return part("V", {"name": "l", "verify": {"estimator": "Session", "calls": [
            {"method": "function", "values": [{"key": "function", "text": n}]} for n in names]}})
    # a session's test: with the one unit whose operations it names, a class's method included; else with the session's
    assert session("special.gamma", "special.erf") == "special" and session("Ridge", "Ridge.fit") == "linear"
    assert session("special.gamma", "stats.norm.pdf") == session() == "nnsession"
    assert part("V", {"name": "l", "verify": {"estimator": "Session", "calls": [{"function": "special.erf"}]}}) == "special"
    # another estimator's test stays with its class whatever it calls; a named constructor is its class's
    assert part("V", {"name": "l", "verify": {"estimator": "Ridge", "calls": [{"function": "special.erf"}]}}) == "linear"
    assert part("E", {"name": "SCVI.load"}) == "nnscvi" and part("E", {"name": "Nobody"}) == "front"

    def member(*calls, estimator=None):
        return part("M", {"estimator": estimator, "calls": list(calls)})
    # a member case with no estimator: the last operation; a method's is the unit of what answered its state
    make = {"op": "make", "name": "Ridge", "as": "$r"}
    assert member(make, {"op": "function", "name": "special.erf", "as": ""}) == "special"
    assert member(make, {"op": "method", "name": "predict", "on": "$r", "as": "$p"}) == "linear"
    taken = {"op": "function", "name": "stats.norm.pdf", "as": "$a", "states": [{"of": "s", "at": 0, "as": "$s"}]}
    assert member(make, taken, {"op": "method", "name": "x", "on": "$s", "as": ""}) == "dists"
    assert member({"op": "function", "name": "special.erf"}, estimator="Ridge") == "linear" and member() == "front"


def test_the_parts_join_to_the_one_text_in_the_one_order():
    text, parts = _parts_case()
    files = cc.split_text(text, parts)
    assert list(files) == ["dists.cases", "front.cases", "linear.cases", "nnsession.cases", "shared_fixtures.cases",
                           "special.cases", cc.INDEX_NAME]
    assert _joined(files) == text and cc.join_text(text, None) == text   # a whole file is read as it is
    head, listed, runs = cc.index_of(files[cc.INDEX_NAME])
    assert head == [line for line in text.split("\n") if line.startswith("#")]
    assert {p: n for p, (n, _size, _sha) in listed.items()} == {p: parts.count(p) for p in set(parts)}
    assert runs[:5] == [("shared_fixtures", 1), ("linear", 1), ("nnsession", 1), ("linear", 2), ("special", 1)]
    # an edit of one unit's record rewrites that part and the index, and no other file
    edited = cc.split_text(text.replace("spredict", "stransform"), parts)
    assert sorted(n for n in files if files[n] != edited[n]) == [cc.INDEX_NAME, "linear.cases"]
    # another schema hash alone moves the index alone
    edited = cc.split_text(text.replace("# schema_hash 7", "# schema_hash 8"), parts)
    assert [n for n in files if files[n] != edited[n]] == [cc.INDEX_NAME]


def test_the_reader_names_the_part_that_is_not_the_indexs():
    text, parts = _parts_case()
    files = cc.split_text(text, parts)
    with pytest.raises(ValueError, match="special.cases is not the one"):
        _joined(files, **{"special.cases": files["special.cases"].replace("sspecial.gamma", "sspecial.gamme")})
    with pytest.raises(ValueError, match="dists.cases is missing"):
        cc.join_text(files[cc.INDEX_NAME], lambda name: None if name == "dists.cases" else files[name].encode("utf-8"))
    with pytest.raises(ValueError, match="leave records over in linear"):
        _joined(files, **{cc.INDEX_NAME: files[cc.INDEX_NAME].replace("# run linear 2\n", "# run linear 1\n")})
    with pytest.raises(ValueError, match="a run of 9 records of front"):
        _joined(files, **{cc.INDEX_NAME: files[cc.INDEX_NAME].replace("# run front 1\n", "# run front 9\n")})


def test_a_part_over_the_budget_fails_by_name_and_no_part_takes_the_indexs():
    text, parts = _parts_case()
    sizes = {name: len(body.encode("utf-8")) for name, body in cc.split_text(text, parts).items() if name != cc.INDEX_NAME}
    largest = max(sorted(sizes), key=sizes.get)
    size = sizes[largest]
    assert cc.split_text(text, parts, budget=size)
    with pytest.raises(ValueError, match="conformance.d/%s is %d bytes, over the budget" % (largest, size)):
        cc.split_text(text, parts, budget=size - 1)
    # (a unit of the library is named `index`: its part is not the index)
    assert "index.cases" in cc.split_text(text, ["index"] * len(parts)) and cc.INDEX_NAME != "index.cases"
    with pytest.raises(ValueError, match="cannot name a part"):
        cc.split_text(text, ["case_index"] * len(parts))
    with pytest.raises(ValueError, match="11 records and the parts of 10"):
        cc.split_text(text, parts[1:])
    assert cc.PART_BYTES_MAX < 50 * 1024 * 1024    # tools/hooks/pre-commit's limit


def test_the_check_of_the_files_and_another_commits_cases(tmp_path, capsys):
    text, parts = _parts_case()
    files = cc.split_text(text, parts)
    for name, body in files.items():
        (tmp_path / name).write_text(body, encoding="utf-8")
    index = tmp_path / cc.INDEX_NAME
    assert cc.read_cases_text(index) == text and cc.main(["--cases", str(index)]) == 0
    assert "6 parts, 10 runs, F 1, E 2, S 1, V 4, X 2, M 1" in capsys.readouterr().out
    (tmp_path / "gone.cases").write_text("# a unit the map no longer has\n")
    assert cc.main(["--cases", str(index)]) == 1 and "gone.cases is in no line" in capsys.readouterr().out
    (tmp_path / "front.cases").unlink()
    assert cc.main(["--cases", str(index)]) == 1 and "front.cases is missing" in capsys.readouterr().out
    # another commit's: its parts, else the one file it held before the split, else none
    tree = {cc.PARTS_REL + name: body.encode("utf-8") for name, body in files.items()}
    assert cc.cases_text_at(tree.get) == cc.cases_text_at({cc.OLD_REL: text.encode("utf-8")}.get) == text
    assert cc.cases_text_at({}.get) is None


def test_case_files_writes_the_same_records_as_the_one_text():
    member = json.dumps({"schema_hash": 1, "fixtures": {}, "estimators": [{"name": "Reg"}]})
    function = json.dumps({"schema_hash": 1, "functions": []})
    docs = [("lane", {"source": "s", "cases": [_case()]})]
    files = cc.case_files(member, function, {"estimators": {"Reg": "linear"}, "functions": {}}, member_case_docs=docs,
                          manifest=MANIFEST)
    assert sorted(files) == [cc.INDEX_NAME, "linear.cases", "shared_fixtures.cases"]
    assert _joined(files) == cc.cases_from_texts(member, function, docs, MANIFEST)


def test_the_repository_cases_read_back_byte_for_byte():
    """parse(cases_text(doc)) == doc over the committed capi/tests/conformance.d: every record of its parts, read
    and written again, gives the same text (the header's hashes and counts included)."""
    text = cc.read_cases_text()
    got = cc.read_cases(text)
    assert got["E"] and got["V"] and got["X"] and got["F"]
    member, function = cc.documents(got)
    assert cc.cases_text(member, function, got["M"]) == text


# ---- the default-settings cases (`default_records`, 2026-12-15)

_X = {"name": "X", "dtype": "F32", "shape": "[n,d]", "optional": False}
DEFAULT_MANIFEST = {
    "functions": [
        {"path": "m.f", "name": "f", "devices": ["cpu"],
         "signature": [{"name": "x"}, {"name": "k"}, {"name": "flag"}],
         "params": [{"name": "k", "value": "int", "default": None, "required": True},
                    {"name": "flag", "value": "bool", "default": False}],
         "arrays": [{"name": "x", "role": "x", "dtypes": ["F32"], "shape": "[n,d]", "rank": 2, "optional": False},
                    {"name": "w", "role": "weights", "dtypes": ["F32"], "shape": "[n]", "rank": 1, "optional": True}],
         "outputs": [{"name": "y", "kind": "array", "dtype": "F32", "shape": "[n]", "rank": 1, "conditional": False},
                     {"name": "extra", "kind": "data", "dtype": "F64", "shape": "[...]", "rank": "any",
                      "conditional": True},
                     {"name": "count", "kind": "scalar", "dtype": "I64", "shape": "[]", "rank": 0,
                      "conditional": False}]},
        {"path": "m.g", "name": "g", "devices": ["cpu"], "signature": [{"name": "a"}],
         "params": [], "arrays": [{"name": "a", "role": "x", "dtypes": ["F64"], "shape": "[n,n]", "rank": 2,
                                   "optional": False}],
         "outputs": [{"name": "z", "kind": "array", "dtype": "F64", "shape": "[n]", "rank": 1, "conditional": False}]},
        {"path": "m.reads", "name": "reads", "devices": ["cpu"], "signature": [{"name": "word"}],
         "params": [{"name": "word", "value": "str", "default": None, "required": True}], "arrays": [],
         "outputs": []}],
    "estimators": [
        {"name": "Reg", "params": [{"name": "alpha"}],
         "methods": [{"name": "fit", "op": "FIT", "output": {"form": "self"},
                      "inputs": [_X, {"name": "y", "dtype": "F32", "shape": "[n]", "optional": False,
                                      "class_codes": False}]},
                     {"name": "predict", "op": "PREDICT", "inputs": [_X],
                      "output": {"form": "rows", "dtype": "F32", "shape": "[n]"}}],
         "attributes": []},
        {"name": "Clf", "params": [],
         "methods": [{"name": "fit", "op": "FIT", "output": {"form": "self"},
                      "inputs": [_X, {"name": "y", "dtype": "I32", "shape": "[n]", "optional": False,
                                      "class_codes": True}]},
                     {"name": "predict_proba", "op": "PREDICT_PROBA", "answer_kind": "probabilities", "inputs": [_X],
                      "output": {"form": "rows", "dtype": "F32", "shape": "[n,c]"}},
                     {"name": "predict", "op": "PREDICT", "inputs": [_X],
                      "output": {"form": "rows", "dtype": "I32", "shape": "[n]", "role": "class_codes"}}],
         "attributes": []},
        {"name": "Layer", "params": [],
         "methods": [{"name": "forward", "op": "PREDICT", "inputs": [], "arrays": [{"name": "ids", "optional": False}],
                      "output": {"form": "result"}, "outputs": [{"name": "y", "kind": "data", "dtype": "F32"}]}],
         "attributes": []}]}
DEFAULT_MEMBER = {
    "fixtures": {"shared": {"rows": 2, "cols": 2, "x": [0.0, 1.0, 1.0, 0.0], "y": [0.0, 1.0], "y_codes": [0, 1],
                            "classes": 2}},
    "estimators": [{"name": "Reg", "fixture": "shared", "construct": [{"param": "alpha", "kind": "float", "value": 1.0}],
                    "fit_form": "xy"},
                   {"name": "Clf", "fixture": "shared", "construct": [], "fit_form": "xy"},
                   {"name": "Layer", "fixture": "shared", "skip": "own_smoke",
                    "verify_none": "its forward reads a session's tensors, a state made by other calls"}]}
DEFAULT_FUNCTIONS = {"functions": [
    {"function": "m.f", "twice": True, "cases": [
        {"source": "an oracle", "refusal": None,
         "values": [{"key": "k", "kind": "int", "integer": 3}, {"key": "flag", "kind": "bool", "integer": 0}],
         "arrays": [{"key": "x", "dtype": "F32", "rows": 2, "cols": 2, "data": [1, 2, 3, 4]}],
         "expect": [{"name": "y", "values": [1, 2]}]}]},
    {"function": "m.g", "twice": True, "cases": []},
    {"function": "m.reads", "twice": True, "cases": []}]}
DEFAULT_PRESENCE = {"m.f": {"y": {"present": True, "param": None}, "extra": {"present": False, "param": "flag"},
                            "count": {"present": True, "param": None}},
                    "m.g": {"z": {"present": True, "param": None}}}


def _defaults(listed=None, member=None):
    listed = listed or {"functions": {"m.reads": "reads a file"}, "methods": {}}
    records = cc.default_records(DEFAULT_MANIFEST, copy.deepcopy(member or DEFAULT_MEMBER),
                                 copy.deepcopy(DEFAULT_FUNCTIONS), [], DEFAULT_PRESENCE, listed)
    return {r["name"]: r for r in records}, cc.DEFAULT_REPORT


def _checks(x):
    return {k: v for k, v in x.items() if k not in ("column", "tolerance", "rtol", "abs")}


def test_default_function_case_from_a_case_omits_settings_and_states_the_outputs():
    records, report = _defaults()
    assert report["problems"] == [], report["problems"]
    rec = records["fn__m__f"]
    assert rec["lane"] == "defaults" and rec["estimator"] is None
    (call,) = rec["calls"]
    assert call["op"] == "function" and call["name"] == "m.f"
    assert [v["key"] for v in call["values"]] == ["k"]  # flag (False, its default) omitted
    expect = [_checks(x) for x in call["expect"]]
    assert {"of": "y", "dtype": "F32", "shape": [2], "finite": True} in expect  # n bound by x's rows; F32: finite
    assert {"of": "extra", "absent": True} in expect
    assert {"of": "count", "shape": []} in expect
    assert {"of": "y", "values": [1, 2]} in expect  # every dropped setting was its default: the oracle's values carry


def test_default_function_case_synthesized_from_the_schema():
    records, _ = _defaults()
    (call,) = records["fn__m__g"]["calls"]
    (a,) = call["arrays"]
    assert a["key"] == "a" and a["dtype"] == "F64" and a["shape"] == [6, 6] and len(a["data"]) == 36  # "[n,n]" square
    assert {"of": "z", "dtype": "F64", "shape": [6], "finite": True} in [_checks(x) for x in call["expect"]]


def _record_defaults(calls, verify_none=None, **verify):
    """The default-settings cases of m.make, which answers a record, and m.use, which takes one, beside one verify test."""
    manifest = {"estimators": [], "functions": [
        {"path": "m.make", "devices": ["cpu"], "params": [{"name": "n", "value": "int", "default": None, "required": True},
                                                          {"name": "seed", "value": "int", "default": 0}],
         "arrays": [], "outputs": [{"name": "record", "kind": "data", "dtype": "F64", "shape": "[...]", "rank": "any"}]},
        {"path": "m.use", "devices": ["cpu"], "params": [{"name": "best", "value": "float|None", "default": None},
                                                         {"name": "flag", "value": "bool", "default": False}],
         "arrays": [{"name": "record", "dtypes": ["F64"], "shape": "[...]", "optional": False},
                    {"name": "x", "role": "x", "dtypes": ["F32"], "shape": "[n]", "rank": 1, "optional": False}],
         "outputs": [{"name": "y", "kind": "data", "dtype": "F32", "shape": "[n]", "rank": 1}]}]}
    functions = {"functions": [{"function": "m.make", "cases": []},
                               dict({"function": "m.use", "cases": []}, **({"verify_none": verify_none} if verify_none else {}))]}
    member = {"estimators": [], "fixtures": {}, "verify_lanes": [{"name": "identity.t", "verify": dict({"calls": calls}, **verify)}]}
    listed = {"functions": {}, "methods": {}}
    records = {r["name"]: r for r in cc.default_records(manifest, member, functions, [], {}, listed)}
    return records, copy.deepcopy(cc.DEFAULT_REPORT)


MAKE_RECORD = {"function": "m.make", "values": [{"key": "n", "kind": "int", "integer": 3}, {"key": "seed", "kind": "int", "integer": 5}],
               "as": "$r"}


def _use_record(*values, **more):
    return dict({"function": "m.use", "digest": True, "values": list(values), "arrays": [
        {"key": "record", "ref": "$r", "field": "record"}, {"key": "x", "dtype": "F32", "shape": [2], "data": [1.0, 2.0]}]}, **more)


BEST = {"key": "best", "kind": "float", "number": 0.25}


def test_a_function_of_a_record_takes_it_from_the_function_that_makes_it_in_a_verify_test():
    # lane w1417: bayesopt's model, a bandit's record: numbers made up in its place were refused, and tested nothing
    between = {"function": "m.make", "values": [{"key": "n", "kind": "int", "integer": 9}], "as": "$other"}
    records, report = _record_defaults([MAKE_RECORD, between, _use_record(BEST, {"key": "flag", "kind": "bool", "integer": 0},
                                                                         **{"as": "$y", "also": {"$z": "field:y"}})])
    assert report["problems"] == []
    make, use = records["fn__m__use"]["calls"]  # (the call between makes nothing that it reads)
    assert [(v["key"], v["integer"]) for v in make["values"]] == [("n", 3), ("seed", 5)]  # (the record as the test makes it)
    assert use["arrays"][0]["ref"] == make["as"] + ".record" and use["arrays"][1]["data"] == [1.0, 2.0]
    # every test gives best, whose default is None: no test says that a call without it is served; flag is at its default
    assert [v["key"] for v in use["values"]] == ["best"]
    assert {"of": "y", "dtype": "F32", "shape": [2], "finite": True} in [_checks(x) for x in use["expect"]]
    assert report["ops"]["functions"]["m.use"] == ("case", cc.TEST_CALLS_SOURCE)
    # (a function that takes no array is still made from the schema's own kinds)
    assert [v["key"] for v in records["fn__m__make"]["calls"][0]["values"]] == ["n"]


def test_a_record_that_no_test_hands_over_at_the_defaults_is_listed_and_never_made_up():
    setting = {"key": "flag", "kind": "bool", "integer": 1}
    refused = _use_record(BEST, refusal="no such record")
    for calls in ([MAKE_RECORD, _use_record(BEST, setting)], [MAKE_RECORD, _use_record(BEST, setting), refused]):
        records, report = _record_defaults(calls)
        assert "fn__m__use" not in records and report["problems"] == []
        kind, why, word = report["ops"]["functions"]["m.use"]
        assert (kind, word) == ("listed", "state") and "m.use's record is what another function answers" in why
    # no test calls it at all: the schema's own sentence says that a record is made first
    records, report = _record_defaults([MAKE_RECORD], "Its tests stand in t.json, where a record is made first.")
    assert "fn__m__use" not in records and report["ops"]["functions"]["m.use"][0] == "listed"
    # a test that ends in the refusal of the call, and one whose record a file holds
    for more in ({"expect_refusal": "no such record"}, {"peer": {"listens": True}}):
        records, _ = _record_defaults([MAKE_RECORD, _use_record(BEST)], "A record is made first.", **more)
        assert "fn__m__use" not in records


def test_arrays_whose_tests_all_change_a_setting_are_not_made_up():
    given = {"key": "record", "dtype": "F64", "shape": [2], "data": [0.5, 0.5]}
    call = _use_record({"key": "flag", "kind": "bool", "integer": 1})
    call["arrays"] = [given] + call["arrays"][1:]
    records, report = _record_defaults([call])
    assert "fn__m__use" not in records and report["problems"] == []
    assert report["ops"]["functions"]["m.use"][2] == "verify run"
    # the same call at the defaults is the function's case, its None spelled as a case spells it
    call["values"] = [{"key": "best", "kind": "none"}]
    records, _ = _record_defaults([call])
    (use,) = records["fn__m__use"]["calls"]
    assert use["values"] == [] and use["arrays"][0]["data"] == [0.5, 0.5]


def test_a_listed_example_states_a_function_s_call_and_an_optional_value_of_it():
    # (fem.tabulate's cell_type: its schema calls it optional, and points alone name no cell)
    listed = {"functions": {"m.reads": "reads a file"}, "methods": {}, "examples": {"m.f": {"values": {
        "k": {"kind": "int", "integer": 1}, "flag": {"kind": "bool", "integer": 1},
        "x": {"dtype": "F32", "shape": [1, 2], "data": [0.25, 0.25]}}}}}
    records, report = _defaults(listed)
    assert report["problems"] == [], report["problems"]
    (call,) = records["fn__m__f"]["calls"]
    assert [(v["key"], v["integer"]) for v in call["values"]] == [("flag", 1), ("k", 1)]
    assert call["arrays"][0]["data"] == [0.25, 0.25]


def test_default_method_cases_from_the_estimator_record():
    records, report = _defaults()
    fit = records["m__reg__fit"]
    assert fit["estimator"] == "Reg" and [c["name"] for c in fit["calls"]] == ["fit"]
    predict = records["m__reg__predict"]
    assert [c["name"] for c in predict["calls"]] == ["fit", "predict"]
    assert _checks(predict["calls"][-1]["expect"][0]) == {"of": "", "dtype": "F32", "shape": [2], "finite": True}
    proba = records["m__clf__predict_proba"]["calls"]
    assert proba[0]["classes"] == cc.CLASSES_LABELS  # the class codes given as labels
    # (its schema's answer_kind "probabilities": rows summing to one, every element in [0, 1])
    assert _checks(proba[-1]["expect"][0]) == {"of": "", "dtype": "F32", "finite": True, "rows_sum": 1.0}
    assert {"of": "", "range": [0.0, 1.0]} in [_checks(x) for x in proba[-1]["expect"]]
    predict = [_checks(x) for x in records["m__clf__predict"]["calls"][-1]["expect"]]
    assert {"of": "", "shape": [2]} in predict and {"of": "", "in_set": [0.0, 1.0]} in predict
    assert report["ops"]["methods"]["Layer.forward"][0] == "listed"
    assert "m__layer__forward" not in records
    # the state made by the default construction: the record's alpha=1.0 (no declared default) is dropped
    assert fit["construct"] == [] and predict_reg_construct(records) == []
    assert report["ops"]["methods"]["Reg.predict"] == ("case", "estimator record")
    # a class a method case makes by its default construction has no construction case of its own; one with no
    # method case keeps it (made with its required values only, nothing called)
    assert "e__reg" not in records and "e__clf" not in records
    assert records["e__layer"]["construct"] == [] and records["e__layer"]["calls"] == []
    assert "make_only" in records["e__layer"]["words"]


def predict_reg_construct(records):
    return records["m__reg__predict"]["construct"]


def test_default_method_case_on_a_listed_recipe_keeps_the_recipe_and_says_so():
    listed = {"functions": {"m.reads": "reads a file"}, "methods": {},
              "recipe": {"Reg": "its default does not fit the fixture"}}
    records, report = _defaults(listed)
    assert report["problems"] == [], report["problems"]
    assert "m__reg__predict" not in records
    rec = records["m__reg__predict" + cc.RECIPE_SUFFIX]
    assert rec["construct"] != []  # (alpha=1.0, the recipe's)
    assert "a default call on a recipe-made model" in rec["fixture"]
    assert report["ops"]["methods"]["Reg.predict"] == ("case", "estimator record" + cc.RECIPE_SOURCE)
    assert "e__reg" in records  # (no method case makes Reg by its default construction: its own case does)
    assert any("default call on a recipe-made model 2 (classes: Reg" in line for line in report["lines"])


def test_a_listed_example_of_an_optional_param_reaches_the_call():
    # lane w720: a param required under one of two names (torch's dim or NumPy's axis) is marked required under neither;
    # its listed example is the call's value, and the other name is omitted
    manifest = copy.deepcopy(DEFAULT_MANIFEST)
    manifest["estimators"][0]["methods"][1]["params"] = [{"name": "dim", "value": "int|None", "default": None},
                                                         {"name": "axis", "value": "int|None", "default": None}]
    listed = {"functions": {"m.reads": "reads a file"}, "methods": {},
              "examples": {"Reg.predict": {"values": {"dim": {"kind": "int", "integer": 1}}}}}
    records = {r["name"]: r for r in cc.default_records(manifest, copy.deepcopy(DEFAULT_MEMBER),
                                                        copy.deepcopy(DEFAULT_FUNCTIONS), [], DEFAULT_PRESENCE, listed)}
    assert cc.DEFAULT_REPORT["problems"] == [], cc.DEFAULT_REPORT["problems"]
    call = records["m__reg__predict"]["calls"][-1]
    assert [(v["key"], v["integer"]) for v in call["values"]] == [("dim", 1)]


def test_a_listed_entry_that_now_has_a_case_or_keeps_no_recipe_is_a_problem():
    listed = {"functions": {"m.reads": "reads a file", "m.f": "said to need a file"}, "methods": {},
              "recipe": {"Clf": "said not to fit"}}
    _, report = _defaults(listed)
    problems = "\n".join(report["problems"])
    assert "DEFAULT-CASE listed function m.f now has a default-settings case (the function case" in problems
    assert "DEFAULT-CASE listed function m.reads" not in problems  # (no source but the schema: stays listed)
    assert "DEFAULT-CASE listed recipe Clf: no method case keeps a recipe setting" in problems


def test_default_cases_report_an_operation_with_neither_a_case_nor_a_reason():
    member = copy.deepcopy(DEFAULT_MEMBER)
    del member["estimators"][2]["verify_none"]
    _, report = _defaults({"functions": {"m.gone": "x"}, "methods": {}}, member)
    problems = "\n".join(report["problems"])
    assert "DEFAULT-CASE function m.reads: no default-settings case" in problems
    assert "DEFAULT-CASE method Layer.forward: no default-settings case" in problems
    assert "DEFAULT-CASE listed function m.gone is no public function" in problems


# ---- the answer forms the core lays out (the fifth replay's rules), each read from the schema's own marks


CALL0 = {"values": [], "arrays": []}


def test_an_answer_pair_is_read_as_0_and_1_name():
    m = {"name": "dropout", "answer_pair": {"first": "values", "dict": ["seed"]},
         "outputs": [{"name": "values", "kind": "data", "dtype": "F32"},
                     {"name": "seed", "kind": "data", "dtype": "I64", "rank": 0}]}
    out, undecided, _ = cc._method_expects(m, CALL0, {})
    assert [x["of"] for x in out] == ["0", "1.seed"]
    assert undecided == []


def test_a_nested_result_and_a_ragged_answer_are_named_by_the_data():
    nested = {"name": "summary", "nested_result": "__",
              "outputs": [{"name": "x__mean", "kind": "data", "dtype": "F64"}]}
    out, undecided, _ = cc._method_expects(nested, CALL0, {})
    assert out == [] and undecided == ["entry"]
    ragged = {"name": "inverse_transform", "python_ragged_output": {"values": "labels", "counts": "counts"},
              "outputs": [{"name": "labels", "kind": "data", "dtype": "I32"},
                          {"name": "counts", "kind": "data", "dtype": "I64"}]}
    out, undecided, _ = cc._method_expects(ragged, CALL0, {})
    assert out == [] and undecided == ["form", "form"]


def test_of_two_forms_of_one_output_only_the_one_whose_when_holds_is_read():
    m = {"name": "get_elbo", "params": [{"name": "return_mean", "default": True}],
         "outputs": [{"name": "elbo", "kind": "scalar", "dtype": "F64", "when": {"param": "return_mean", "truthy": True}},
                     {"name": "elbo", "kind": "data", "dtype": "F32",
                      "when": {"param": "return_mean", "truthy": False}}]}
    out, _, _ = cc._method_expects(m, CALL0, {})
    assert out == [{"of": "elbo", "finite": True}]  # (never stated absent: the scalar form answers it)


def test_an_output_that_may_be_none_states_no_dtype_and_a_nonfinite_one_no_finiteness():
    x = cc._output_expect({"name": "total_steps", "kind": "data", "dtype": "I64", "rank": 0, "may_be_none": True},
                          {}, function=False)
    assert x == {"of": "total_steps", "answered": True}
    x = cc._output_expect({"name": "distances", "kind": "array", "dtype": "F32", "nonfinite": True}, {},
                          function=False)
    assert "finite" not in x


def test_nan_for_a_constant_feature_is_judged_by_the_call_s_own_x():
    # (spatial_autocorr's docs: NaN only for a constant feature; a corrected p-value NaN where its source is)
    docs = {"I": "Moran's I; NaN for a constant feature (zero variance), as squidpy's.",
            "pval_norm": "p-values; NaN for a constant feature (its statistic is NaN), as squidpy's.",
            "pval_norm_fdr_bh": "Corrected pval_norm; NaN where pval_norm is (statsmodels keeps it).",
            "x": "The primal solution; NaN for an infeasible problem.", "y": "The dual solution; NaN where x is.",
            "genes": "The columns, sorted by the statistic, NaN last.", "var_norm": "Normality variances."}
    marks = {name: cc.nonfinite_mark(doc, docs) for name, doc in docs.items()}
    assert marks == {"I": "constant_feature", "pval_norm": "constant_feature", "pval_norm_fdr_bh": "constant_feature",
                     "x": True, "y": True, "genes": True, "var_norm": None}
    specs = [{"name": "X", "role": "x"}, {"name": "genes", "role": "columns"}]
    x = {"key": "X", "dtype": "F32", "rows": 3, "cols": 3, "data": [0.5, 0.3, 2.5, 1.0, 0.9, 2.5, 2.1, 0.1, 2.5]}
    assert cc.constant_feature(specs, [x]) is True  # (the third column holds 2.5 in every row)
    assert cc.constant_feature(specs, [x, {"key": "genes", "dtype": "I32", "rows": 2, "cols": 0, "data": [1, 0]}]) \
        is False  # (only columns 1 and 0 are tested)
    assert cc.constant_feature(specs, [dict(x, data=None, fill={"rule": "arange"})]) is None
    # (the function reads X as float32: two values equal there are one value, so the column is constant)
    near = {"key": "X", "dtype": "F64", "rows": 2, "cols": 1, "data": [1.0, 1.0 + 2.0 ** -40]}
    assert cc.constant_feature(specs, [near]) is True
    assert cc.constant_feature(specs, [dict(near, data=[1.0, 1.5])]) is False
    assert cc.constant_feature(specs, [dict(near, data=[1.0, float("nan")])]) is None
    assert cc.constant_feature(specs, [dict(near, data=[1.0, 1e300])]) is None
    # (f_regression: NaN for a constant feature or target, the target its y)
    assert cc.nonfinite_mark("p-value; with force_finite=False NaN for a constant feature or target, as scikit-learn's.") \
        == "constant_feature"
    assert cc.nonfinite_mark("F; with force_finite=False a constant feature or target gives NaN, a perfect one inf.") \
        is True
    xy = [{"name": "X", "role": "x"}, {"name": "y", "role": "y"}]
    two = {"key": "X", "dtype": "F64", "rows": 3, "cols": 1, "data": [1.0, 2.0, 4.0]}
    assert cc.constant_feature(xy, [two, {"key": "y", "rows": 3, "cols": 0, "data": [1.0, 0.5, 3.0]}]) is False
    assert cc.constant_feature(xy, [two, {"key": "y", "rows": 3, "cols": 0, "data": [2.0, 2.0, 2.0]}]) is True
    assert cc.constant_feature(xy, [two, {"key": "y", "rows": 3, "cols": 0, "fill": {"rule": "arange"}}]) is None
    o = {"name": "I", "kind": "data", "dtype": "F32", "nonfinite": "constant_feature"}
    assert cc._output_expect(o, {}, constant=False)["finite"] is True
    assert "finite" not in cc._output_expect(o, {}, constant=True)
    assert "finite" not in cc._output_expect(o, {}, constant=None)


def test_an_admit_method_s_one_int_output_is_the_value_word():
    m = {"name": "contains", "call": "admit", "outputs": [{"name": "found", "kind": "int", "dtype": "I64"}]}
    out, _ = cc._case_reading(m, [{"of": "found", "answered": True}], [])
    assert out == [{"of": "value", "answered": True}]


def test_a_function_s_verify_form_is_a_source_unless_it_holds_a_verify_placeholder():
    f = {"path": "m.f", "params": [], "arrays": [{"name": "x", "role": "x"}]}
    form = {"function": "m.f", "verify": {"arrays": [{"key": "x", "dtype": "F32", "rows": 1, "cols": 0,
                                                       "data": [1.0]}]}}
    made = cc._from_verify_form(form, f)
    assert made is not None and made[0][-1]["arrays"][0]["key"] == "x"
    held = copy.deepcopy(form)
    held["verify"]["values"] = [{"key": "path", "kind": "str", "text": "{verify_dir}/a.json"}]
    assert cc._from_verify_form(held, f) is None


def test_a_set_method_takes_its_state_s_own_attribute_of_the_array_s_name():
    state = cc._State("$s", "Layer", {"attributes": [{"name": "weight_"}]})
    m = {"name": "set_weights", "arrays": [{"name": "weight"}, {"name": "bias", "optional": True}]}
    assert cc._setter_getters(state, m) == {"weight": "weight_"}
    assert cc._setter_getters(state, dict(m, name="load")) == {}


TENSOR_SESSION = {"name": "Session", "params": [], "methods": [
    {"name": "tensor", "op": "PREDICT", "arrays": [{"name": "x"}], "outputs": [{"name": "result", "kind": "tensor"}]},
    {"name": "numpy", "op": "PREDICT", "params": [{"name": "h", "required": True, "reading": "tensor", "value": "int"}],
     "outputs": [{"name": "array", "kind": "data"}]}]}


def _tensor_layer():
    session = {"reading": "estimator", "value": "estimator|None", "kinds": ["Session"], "fitted": "borrow"}
    return {"name": "Layer", "params": [], "methods": [
        {"name": "forward", "op": "PREDICT", "arrays": [{"name": "x", "rank": [4, 4]}],
         "outputs": [{"name": "y", "kind": "data"}]},
        {"name": "backward", "op": "PREDICT", "arrays": [{"name": "grad_out", "rank": [4, 4]},
                                                         {"name": "x", "optional": True}],
         "outputs": [{"name": "dx", "kind": "data"}]},
        {"name": "forward_tensor", "op": "PREDICT", "python_name": "forward",
         "params": [{"name": "x", "required": True, "reading": "tensor", "value": "int"},
                    dict(session, name="session", c_added="x")], "outputs": [{"name": "y", "kind": "tensor"}]},
        {"name": "backward_tensor", "op": "PREDICT", "python_name": "backward",
         "params": [{"name": "grad_out", "required": True, "reading": "tensor", "value": "int"},
                    {"name": "x", "reading": "tensor", "value": "int|None", "none": True},
                    dict(session, name="session", c_added="grad_out")], "outputs": [{"name": "dx", "kind": "tensor"}]},
        {"name": "backward_alone", "op": "PREDICT",
         "params": [{"name": "dy_tensor", "reading": "tensor", "value": "int|None", "form_of": "dy"},
                    dict(session, name="session", c_added="dy_tensor")], "outputs": [{"name": "dx", "kind": "tensor"}]}]}


def test_a_layer_s_tensor_methods_make_their_session_and_check_the_host_form():
    # (a tensor method of a class that is no session: an ops.Session made first, the layer's own input made on it, its
    # id passed with the session; the answered tensor read back equals the host form's answer on a twin of the layer)
    layer = _tensor_layer()
    world = cc._World(cc._Manifest({"estimators": [layer, TENSOR_SESSION]}), {}, {}, {})
    state = cc._State("$s", "Layer", layer)
    state.sample_x = {"key": "x", "dtype": "F32", "shape": [1, 1, 2, 2], "data": [0.0, 0.25, 0.5, 0.75]}
    setup = [{"make": {"estimator": "Layer", "construct": []}, "as": "$s"},
             {"method": "forward", "on": "$s", "arrays": [copy.deepcopy(state.sample_x)]}]
    calls = copy.deepcopy(setup)
    call = cc._method_call(world, state, cc._Manifest.method(layer, "forward_tensor"), calls)
    pair = call.pop(cc.TENSOR_PAIR)
    make_session, tensor = calls[2:]
    assert make_session["make"]["estimator"] == "Session" and tensor["method"] == "tensor"
    assert tensor["on"] == make_session["as"] and tensor["arrays"][0]["data"] == state.sample_x["data"]
    values = {v["key"]: v for v in call["values"]}
    assert values["x"] == {"key": "x", "from": tensor["as"] + ".result", "kind": "int"}
    assert values["session"] == {"key": "session", "ref": make_session["as"]}
    call["as"] = "$y"
    twin_make, twin_forward, plain, read = cc._tensor_pair_calls(
        world, state, cc._Manifest.method(layer, "forward_tensor"), call, calls, pair)
    assert twin_make["make"]["estimator"] == "Layer" and twin_forward["on"] == twin_make["as"] != "$s"
    assert plain["method"] == "forward" and plain["on"] == twin_make["as"]
    assert read["method"] == "numpy" and read["on"] == make_session["as"]
    assert read["values"] == [{"key": "h", "from": "$y.y", "kind": "int"}]
    assert read["expect"] == [{"of": "array", "same_as": plain["as"] + ".y"}]
    # (a backward: its forward first on a session of its own, the forward's output tensor its gradient; the pair is the
    # host forward then the host backward of that forward's answer)
    calls = copy.deepcopy(setup)
    m = cc._Manifest.method(layer, "backward_tensor")
    call = cc._method_call(world, state, m, calls)
    pair = call.pop(cc.TENSOR_PAIR)
    forward = calls[-1]
    assert forward["method"] == "forward_tensor" and cc.TENSOR_PAIR not in forward
    values = {v["key"]: v for v in call["values"]}
    assert values["grad_out"] == {"key": "grad_out", "from": forward["as"] + ".y", "kind": "int"}
    assert values["session"]["ref"] == calls[2]["as"] and "x" not in values
    call["as"] = "$b"
    after = cc._tensor_pair_calls(world, state, m, call, calls, pair)
    assert [c.get("method") for c in after] == [None, "forward", "forward", "backward", "numpy"]
    plain, back, read = after[2:]
    assert back["arrays"] == [{"key": "grad_out", "ref": plain["as"] + ".y"}]
    assert read["expect"] == [{"of": "array", "same_as": back["as"] + ".dx"}]
    # (an optional tensor operand is no tensor method's: its default call is its host form)
    assert cc._tensor_session_param(state, cc._Manifest.method(layer, "backward_alone")) is None
    # (a session's own methods keep their own form)
    assert cc._tensor_session_param(cc._State("$k", "Session", TENSOR_SESSION),
                                    cc._Manifest.method(layer, "forward_tensor")) is None


def test_a_state_and_its_twin_are_made_with_one_stated_seed():
    # (lane w721, run r23: two layers made with random_state None take two draws of the default sequence, so the twin
    # of an unseeded layer held other weights: both makes state one seed; a seed the case gives stays)
    layer = dict(_tensor_layer(), params=[{"name": "random_state", "default": None}])
    world = cc._World(cc._Manifest({"estimators": [layer, TENSOR_SESSION]}), {}, {}, {})
    state = cc._State("$s", "Layer", layer)
    seed = {"param": "random_state", "kind": "int", "value": cc.TWIN_SEED}
    calls = [{"make": {"estimator": "Layer", "construct": []}, "as": "$s"}]
    twin, out = cc._twin_calls(world, state, calls)
    assert twin == out[0]["as"] and out[0]["make"]["construct"] == calls[0]["make"]["construct"] == [seed]
    own = cc._State(cc.CASE_STATE, "Layer", layer)
    base = {"estimator": "Layer", "construct": []}
    out = cc._twin_calls(world, own, [], base)[1]
    assert out[0]["make"]["construct"] == base["construct"] == [seed]
    given = [{"param": "random_state", "kind": "int", "value": 7}]
    assert cc._seed_stated(layer, given) == given
    assert cc._seed_stated(layer, [{"param": "random_state", "kind": "None", "value": None}]) == [seed]
    assert cc._seed_stated(_tensor_layer(), []) == []


def test_an_output_whose_own_values_state_an_infinity_is_not_judged_finite():
    # lane w825, run r35: stats.arcsine.pdf's case expects inf at 0 and 1 and was judged finite beside it
    expects = [{"of": "a", "finite": True}, {"of": "b", "finite": True, "shape": [2]}, {"of": "c", "finite": True}]
    stated = [{"of": "a", "values": [0.5, "inf"]}, {"name": "b", "values": [float("nan"), 1.0]}, {"of": "c", "values": [1.0]}]
    assert cc.without_stated_nonfinite(expects, stated) == [
        {"of": "a", "answered": True}, {"of": "b", "shape": [2]}, {"of": "c", "finite": True}]
    assert expects[0] == {"of": "a", "finite": True}
    assert cc.without_stated_nonfinite(expects, []) == expects


def test_a_call_given_out_answers_no_output_by_name():
    # lane w701b: the values are in the caller's array, so the schema's expectation is each output's absence
    f = {"arrays": [{"name": "x", "shape": "[n]"}, {"name": "out", "shape": "[n]", "optional": True, "inplace": True}],
         "outputs": [{"name": "result", "kind": "data", "dtype": "F32", "shape": "[n]"}]}
    x = {"key": "x", "dtype": "F32", "shape": [2], "data": [1.0, 2.0]}
    assert cc.function_call_expects(f, {}, [x, dict(x, key="out")]) == ([{"of": "result", "absent": True}], [])
    expects, _undecided = cc.function_call_expects(f, {}, [x])
    assert expects and "absent" not in expects[0]


# ---- lane w933a: what the first run of the composition wave (round r47) met on a rented machine, refused here ---------

NAMED_MANIFEST = copy.deepcopy(V2_MANIFEST)
NAMED_MANIFEST["functions"] += [
    {"path": "linalg.inv", "params": [], "signature": [{"name": "a"}], "arrays": [{"name": "a"}],
     "outputs": [{"name": "ainv", "kind": "data", "dtype": "F64"}]},
    {"path": "graph.make", "params": [], "signature": [{"name": "a"}], "arrays": [{"name": "a", "inplace": True}],
     "outputs": [{"name": "graph", "kind": "data", "dtype": "F64", "sparse": True}]},
    {"path": "net.params", "params": [], "signature": [], "arrays": [],
     "outputs": [{"name": "parameters", "kind": "data", "dtype": "F32", "per_output": True}]}]
NAMED_MANIFEST["estimators"] += [
    {"name": "Sess", "params": [{"name": "record", "value": "bool", "default": False}],
     "methods": [{"name": "function", "op": "PREDICT", "params": [{"name": "function"}, {"name": "inputs"}],
                  "outputs": [{"name": "outputs"}]}], "attributes": []},
    {"name": "Lab", "role": "classifier", "params": [],
     "methods": [{"name": "fit", "op": "FIT", "inputs": [{"name": "X"}, {"name": "y", "class_codes": True}]}],
     "attributes": []},
    {"name": "Line", "role": "regressor", "params": [],
     "methods": [{"name": "fit", "op": "FIT", "inputs": [{"name": "X"}, {"name": "y"}]}], "attributes": []},
    {"name": "Chain", "role": "transformer", "params": [{"name": "steps", "value": "estimator_list", "required": True}],
     "methods": [{"name": "fit", "op": "FIT", "inputs": [{"name": "X"}, {"name": "y", "class_codes": True}]}],
     "attributes": []}]


def _named(calls):
    case = {"name": "c", "fixture": "f", "calls": calls}
    return cc.member_records([("lane", {"source": "a test", "cases": [case]})], NAMED_MANIFEST)[0]


@pytest.mark.parametrize("calls, words", [
    # (the form of 13 case files: linalg.inv's answer read as "result", its name in the schema ainv)
    ([{"function": "linalg.inv", "as": "$one", "expect": [{"of": "ainv", "finite": True}]},
      {"function": "linalg.inv", "expect": [{"of": "ainv", "same_as": "$one.result"}]}], "holds no output result"),
    ([{"function": "linalg.inv", "expect": [{"of": "result", "finite": True}]}], "the call answers ainv"),
    # (an absent name the function does not have: a check that could not fail)
    ([{"function": "linalg.inv", "expect": [{"of": "ainw", "absent": True}]}], "has no such output"),
])
def test_a_function_s_outputs_are_the_schema_s(calls, words):
    with pytest.raises(cc.MemberCaseError) as err:
        _named(calls)
    assert words in str(err.value)


def test_a_function_s_outputs_have_parts_and_open_names():
    rec = _named([{"function": "graph.make", "as": "$g", "expect": [{"of": "graph.indptr", "count": 3},
                                                                    {"of": "graph_0", "count": 1},
                                                                    {"of": "a", "count": 3}, {"of": "0.1", "count": 1},
                                                                    {"of": "@result_class", "answered": True}]},
                  {"function": "net.params", "expect": [{"of": "lin.weight", "count": 4}]}])
    assert len(rec["calls"][0]["expect"]) == 5


def test_a_key_given_twice_joins_tensors_alone():
    def call(one, two):
        return [{"function": "linalg.inv", "as": "$one"}, {"make": {"estimator": "Sess"}, "as": "$s"},
                {"method": "function", "on": "$s", "values": [one, two]}]
    first = {"key": "inputs", "from": "$one.ainv", "kind": "tensors"}
    rec = _named(call(first, dict(first)))
    assert [v["kind"] for v in rec["calls"][2]["values"]] == ["tensors", "tensors"]
    for second in (dict(first, kind="int"), {"key": "inputs", "kind": "int", "integer": 1}):
        with pytest.raises(cc.MemberCaseError) as err:
            _named(call(first, second))
        assert "value inputs is given twice" in str(err.value)
    # (a call that expects its refusal may ask for it)
    asked = call(first, dict(first, kind="int"))
    asked[2]["refusal"] = {"contains": "multiple values"}
    assert len(_named(asked)["calls"][2]["values"]) == 2
    # a method's value key is one of its parameters
    with pytest.raises(cc.MemberCaseError) as err:
        _named(call(first, {"key": "input", "kind": "int", "integer": 1}))
    assert "input is not a keyword of this call" in str(err.value)


def test_a_chain_s_y_is_what_its_last_step_reads():
    def classes(last):
        fit = {"method": "fit", "on": "$p", "arrays": [X, {"key": "y", "dtype": "F32", "rows": 2, "cols": 0,
                                                          "data": [1, 2]}]}
        rec = _named([{"make": {"estimator": last}, "as": "$m"},
                      {"make": {"estimator": "Chain", "construct": [{"param": "steps", "refs": ["$m"], "names": ["m"]}]},
                       "as": "$p"}, fit, {"clone": True, "on": "$p", "as": "$q"}, dict(fit, on="$q")])
        return [rec["calls"][2]["classes"], rec["calls"][4]["classes"]]
    assert classes("Line") == [cc.CLASSES_GIVEN] * 2
    assert classes("Lab") == [cc.CLASSES_LABELS] * 2


CUT_SESSION = {"name": "Session", "params": [{"name": "record", "value": "bool", "default": False}], "attributes": [],
               "methods": [{"name": "tensor", "op": "PREDICT", "arrays": [{"name": "x", "optional": False}],
                            "params": [{"name": "requires_grad", "value": "bool", "default": False}],
                            "outputs": [{"name": "result", "kind": "tensor"}]},
                           {"name": "backward", "op": "PREDICT", "outputs": [],
                            "params": [{"name": "loss", "value": "int", "required": True}]},
                           {"name": "concat", "op": "PREDICT", "outputs": [{"name": "result", "kind": "tensor"}],
                            "params": [{"name": "xs", "value": "list", "required": True}]},
                           {"name": "state", "op": "PREDICT", "outputs": [{"name": "state", "kind": "data"}],
                            "params": [{"name": "param", "value": "int", "required": True}]}]}


def _cut(calls, method, recipe):
    world = cc._World(cc._Manifest({"estimators": [CUT_SESSION]}), {}, {}, {}, {"Session": [
        {"estimator": "Session", "construct": [{"param": "record", "kind": "bool", "value": True}], "calls": calls}]})
    return cc._verify_lane_state(world, CUT_SESSION, cc._Manifest.method(CUT_SESSION, method), None, recipe)


def test_a_test_that_needs_its_recording_session_is_not_cut_at_the_defaults():
    x = {"key": "x", "dtype": "F32", "shape": [1, 1], "data": [1.0]}
    made = {"method": "tensor", "arrays": [x], "values": [{"key": "requires_grad", "kind": "bool", "integer": 1}],
            "as": "$u"}
    asked = {"method": "state", "values": [{"key": "param", "ref": "$u"}]}
    recorded = [made, {"method": "backward", "values": [{"key": "loss", "ref": "$u"}]}, asked]
    with pytest.raises(cc._NoCase) as err:
        _cut(recorded, "state", False)
    assert "calls backward before the method, which needs its recording session" in err.value.words
    # (on the recipe's model the construction is kept whole)
    _base, calls, _state, kept = _cut(recorded, "state", True)
    assert kept == ["record"] and calls[0]["make"]["construct"][0]["value"] is True
    assert [c.get("method") for c in calls[1:]] == ["tensor", "backward"]
    # (a test with no such call is cut as before, its session the default one)
    _base, calls, state, kept = _cut([made, asked], "state", False)
    assert calls[0]["make"]["construct"] == [] and calls[1]["values"] == [] and kept == []
    assert state.verify_call["method"] == "state"


def test_several_earlier_answers_under_one_key_are_one_list():
    x = {"key": "x", "dtype": "F32", "shape": [1, 1], "data": [1.0]}
    _base, _calls, state, _kept = _cut([
        {"method": "tensor", "arrays": [x], "as": "$a"}, {"method": "tensor", "arrays": [x], "as": "$b"},
        {"method": "concat", "values": [{"key": "xs", "ref": "$a"}, {"key": "xs", "ref": "$b"}]}], "concat", False)
    assert [(v["key"], v["kind"]) for v in state.verify_call["values"]] == [("xs", "tensors")] * 2


def test_operands_made_for_a_setting_are_no_default_call():
    stack = {"name": "Stack", "params": [{"name": "cv", "value": "int|str|None", "default": None}], "methods": []}
    world = cc._World(cc._Manifest({"estimators": [stack]}), {}, {}, {})
    v = {"estimator": "Stack", "construct": [{"param": "cv", "kind": "str", "value": "prefit"}],
         "calls": [{"method": "fit", "arrays": [dict(X)]}, {"method": "transform", "arrays": [dict(X)]}]}
    assert cc._fitted_on_its_folds(world, v, 1)
    assert not cc._fitted_on_its_folds(world, v, 0)  # (the fit itself: lane w720's order of the sources)
    assert not cc._fitted_on_its_folds(world, dict(v, construct=[]), 1)
    # (a weight of (2, 1, 1, 1) is a two-group convolution's: the layer at its default groups=1 refuses it. The set is
    # the case's own call at 0, and an earlier call at 1; a form that gives no weights, or whose groups is the default,
    # is cut as before)
    conv = {"name": "Conv", "params": [{"name": "groups", "value": "int", "default": 1}], "methods": []}
    world = cc._World(cc._Manifest({"estimators": [conv]}), {}, {}, {})
    v = {"estimator": "Conv", "construct": [{"param": "groups", "kind": "int", "value": 2}],
         "calls": [{"method": "set_weights", "arrays": [dict(X)]}, {"method": "forward", "arrays": [dict(X)]}]}
    assert cc._weights_given_for_groups(world, v, 0) and cc._weights_given_for_groups(world, v, 1)
    assert not cc._weights_given_for_groups(world, dict(v, calls=v["calls"][1:]), 0)
    assert not cc._weights_given_for_groups(
        world, dict(v, construct=[{"param": "groups", "kind": "int", "value": 1}]), 1)
    op = {"name": "custom_op", "params": [{"name": "backward", "value": "estimator", "required": True},
                                          {"name": "saved", "value": "list", "default": []}]}
    program = {"key": "backward", "ref": "$bwd"}
    assert cc._state_made_for_a_setting({"values": [program, {"key": "saved", "kind": "numbers", "tuple": [0]}]}, op)
    assert not cc._state_made_for_a_setting({"values": [program, {"key": "saved", "kind": "numbers", "tuple": []}]}, op)
    assert not cc._state_made_for_a_setting({"values": [{"key": "saved", "kind": "numbers", "tuple": [0]}]}, op)


def test_an_encoder_s_asked_dtype_is_its_transform_s():
    # lane w876: OrdinalEncoder(dtype='int64') answers int64 words; the planted fault is the declared F32 stated for it
    transform = {"name": "transform", "op": "TRANSFORM", "inputs": [],
                 "output": {"form": "rows", "dtype": "F32", "shape": "[n,d]", "role": "values"}}
    e = {"name": "OrdinalEncoder", "methods": [transform],
         "params": [{"name": "dtype", "type_as_name": True, "stage": "fit"}]}
    call = {"values": [], "arrays": []}

    def dtype(construct, m=transform, est=e):
        return cc.method_call_expects(est, m, call, None, construct=construct)[0][0].get("dtype")

    assert dtype({"dtype": "int64"}) == "I64"
    assert dtype([{"param": "dtype", "kind": "str", "value": "float64"}]) == "F64"
    assert dtype({"dtype": "<i4"}) is None  # an alias: left unstated
    assert dtype({}) == dtype(None) == dtype({"dtype": None}) == "F32"
    assert dtype({"dtype": "int64"}, dict(transform, name="inverse_transform", op="INVERSE_TRANSFORM")) == "F32"
    assert dtype({"dtype": "int64"}, est=dict(e, params=[{"name": "dtype"}])) == "F32"


def test_a_call_given_out_still_answers_what_the_entry_never_omits():
    # lane w876: ndimage.label(x, output=a) writes the labels and answers num_features, as SciPy's; the planted fault is
    # the rule above applied to it, which stated num_features absent
    f = {"arrays": [{"name": "input", "shape": "[n]"},
                    {"name": "output", "shape": "[n]", "optional": True, "inplace": True}],
         "outputs": [{"name": "labeled", "kind": "data", "dtype": "I32", "shape": "[n]", "entry_omits": True,
                      "conditional": True},
                     {"name": "num_features", "kind": "data", "dtype": "I64", "shape": "[]"}]}
    x = {"key": "input", "dtype": "F32", "shape": [2], "data": [1.0, 0.0]}
    presence = {"labeled": "entry", "num_features": True}
    expects, _undecided = cc.function_call_expects(f, presence, [x, dict(x, key="output")])
    by_name = {e["of"]: e for e in expects}
    assert by_name["labeled"] == {"of": "labeled", "absent": True}
    assert "num_features" in by_name and "absent" not in by_name["num_features"]


def test_the_case_s_own_state_has_its_twin_and_a_refused_forward_has_no_backward_case():
    # (the case's own state, made by the case's estimator and construct, its calls stating no "on": its twin is a make
    # of the same class and construction and the same calls; before, the pair check was dropped without a word)
    layer = _tensor_layer()
    world = cc._World(cc._Manifest({"estimators": [layer, TENSOR_SESSION]}), {}, {}, {})
    state = cc._State(cc.CASE_STATE, "Layer", layer)
    state.sample_x = {"key": "x", "dtype": "F32", "shape": [1, 1, 2, 2], "data": [0.0, 0.25, 0.5, 0.75]}
    calls = [{"method": "forward", "arrays": [copy.deepcopy(state.sample_x)], "values": []}]
    m = cc._Manifest.method(layer, "forward_tensor")
    call = cc._method_call(world, state, m, calls)
    pair = call.pop(cc.TENSOR_PAIR)
    call["as"] = "$y"
    base = {"estimator": "Layer", "construct": [{"param": "p", "kind": "int", "value": 1}]}
    twin_make, twin_forward, plain, read = cc._tensor_pair_calls(world, state, m, call, calls, pair, base)
    assert twin_make == {"make": {"estimator": "Layer", "construct": base["construct"]}, "as": twin_make["as"]}
    assert twin_make["as"] != cc.CASE_STATE and twin_forward["on"] == plain["on"] == twin_make["as"]
    assert twin_forward["method"] == "forward" and plain["method"] == "forward"
    assert read["expect"] == [{"of": "array", "same_as": plain["as"] + ".y"}]
    assert cc._tensor_pair_calls(world, state, m, call, calls, pair) == []  # (no base: no twin, no pair)
    # (a forward listed refused on a column answers no tensor there: its backward has no case, a reason of kind gpu)
    refused = cc._World(world.man, {}, {}, {"refused": {"Layer.forward_tensor": {"contains": "no device", "column":
                                                                                "cpu"}}})
    with pytest.raises(cc._NoCase) as err:
        cc._method_call(refused, cc._State("$s", "Layer", layer), cc._Manifest.method(layer, "backward_tensor"), [])
    assert err.value.kind == "gpu" and "refused by design on the cpu column" in err.value.words
