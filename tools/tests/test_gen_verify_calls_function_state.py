# SPDX-License-Identifier: Apache-2.0
"""lane onnx-ext (2026-12-11): tools/ops/gen_member_schema.py `_verify_calls` takes two forms a lane needs to write a
file and read it back in one lane (core/schema/verify_lanes.d/onnx_port.json):

- an "on": "$name" call on the state a FUNCTION call made (importers.onnx.read's GraphIR handed to import_model, whose
  ImportedProgram the next call runs): the maker is the function's schema (`fschemas`), its state output's kind_name
  the class the call runs on; a function with no state output is still refused;
- a LOAD call {"load": "{verify_dir}/<file>", "class", "as"} (core VerifyCall.load_path / load_as): later calls on
  "$name" run the class's served methods; a class the schema does not make, or a load call with a method, refused.

Pure functions, no build:

    python3 -m pytest -q tools/tests/test_gen_verify_calls_function_state.py
"""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _gen():
    spec = importlib.util.spec_from_file_location("gen_member_schema", ROOT / "tools" / "ops" / "gen_member_schema.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PROGRAM = {"name": "ImportedProgram", "params": [], "methods": [{"name": "run", "op": "PREDICT", "inputs": []}]}
FOREST = {"name": "RandomForestClassifier", "params": [{"name": "n_estimators"}],
          "methods": [{"name": "predict", "op": "PREDICT", "inputs": ["X:F32[n,d]"]}]}
LANE = {"name": "Sequential", "params": [], "methods": [{"name": "relu", "op": "TRANSFORM", "inputs": []}]}
BY_CLASS = {"ImportedProgram": PROGRAM, "RandomForestClassifier": FOREST, "Sequential": LANE}
FSCHEMAS = {
    "importers.onnx.read": {"outputs": [{"name": "graph", "kind": "state", "kind_name": "GraphIR"}]},
    "import_model": {"outputs": [{"name": "program", "kind": "state", "kind_name": "ImportedProgram"}]},
    "exporters.onnx.write": {"outputs": [{"name": "length", "kind": "scalar", "dtype": "I64"}]},
    # lane w818's base.clone: one state of a class the call decides, a data output with the output of its family
    "base.clone": {"outputs": [{"name": "estimator", "kind": "data", "dtype": "I64", "state_family": "estimator_family"},
                               {"name": "estimator_family", "kind": "data", "dtype": "I64"}]},
}


def _problems(calls):
    gen = _gen()
    gen._PROBLEMS.clear()
    gen._verify_calls(LANE, calls, 0, "lane", by_class=BY_CLASS, fpaths=set(FSCHEMAS), fschemas=FSCHEMAS)
    return list(gen._PROBLEMS)


def test_a_state_a_function_call_made_is_an_on_target():
    assert _problems([{"function": "import_model", "values": [{"key": "source", "kind": "str", "text": "x"}],
                       "as": "$program"},
                      {"on": "$program", "method": "run", "digest": True}]) == []


def test_the_function_state_class_is_checked():
    got = _problems([{"function": "import_model", "as": "$program"},
                     {"on": "$program", "method": "predict", "digest": True}])
    assert any("no served method of ImportedProgram" in p for p in got)


def test_a_function_without_a_state_output_is_still_refused():
    got = _problems([{"function": "exporters.onnx.write", "as": "$n"},
                     {"on": "$n", "method": "run", "digest": True}])
    assert any("makes a state" in p for p in got)


def test_a_state_of_a_class_the_function_call_decides_is_an_on_target():
    # lane w823 (verify_lanes.d/utils_w818.json identity.fn-base-clone): the clone of the lane's own state is of the
    # lane's class, whose served methods the later calls are checked against
    clone = {"function": "base.clone", "values": [{"key": "estimator", "ref": "lane"}], "as": "$c"}
    assert _problems([{"method": "relu"}, clone, {"on": "$c", "method": "relu", "digest": True}]) == []
    got = _problems([clone, {"on": "$c", "method": "predict", "digest": True}])
    assert any("no served method of Sequential (the state '$c' made)" in p for p in got), got
    # (given another state, the class is known only when the call runs: the method is the core's to refuse)
    other = dict(clone, values=[{"key": "estimator", "kind": "int", "integer": 1}])
    assert _problems([other, {"on": "$c", "method": "predict", "digest": True}]) == []


def test_a_load_call_names_the_class_later_calls_run_on():
    assert _problems([{"load": "{verify_dir}/f.onnx", "class": "RandomForestClassifier", "as": "$m"},
                      {"on": "$m", "method": "predict", "digest": True}]) == []
    got = _problems([{"load": "{verify_dir}/f.onnx", "class": "RandomForestClassifier", "as": "$m"},
                     {"on": "$m", "method": "run", "digest": True}])
    assert any("no served method of RandomForestClassifier" in p for p in got)


def test_a_load_call_is_refused_out_of_form():
    got = _problems([{"load": "/abs/f.onnx", "class": "RandomForestClassifier", "as": "$m"},
                     {"on": "$m", "method": "predict", "digest": True}])
    assert any("a load call is" in p for p in got)
    got = _problems([{"load": "{verify_dir}/f.onnx", "class": "NoSuchClass", "as": "$m"},
                     {"method": "relu", "digest": True}])
    assert any("no schema class" in p for p in got)
    got = _problems([{"load": "{verify_dir}/f.onnx", "class": "RandomForestClassifier", "method": "predict",
                      "as": "$m"}, {"method": "relu", "digest": True}])
    assert any("a load call is" in p for p in got)


def test_a_refused_call_states_its_words_and_answers_nothing():
    # lane w703e: {"refusal": "<words>"} on a call the lane goes on after (core VerifyCall.refusal)
    assert _problems([{"method": "relu", "refusal": "ValueError: no"}, {"method": "relu", "digest": True}]) == []
    for more in ({"digest": True}, {"tamper": True}, {"as": "$a"}, {"refusal": ""}, {"refusal": True}):
        got = _problems([dict({"method": "relu", "refusal": "ValueError: no"}, **more),
                         {"method": "relu", "digest": True}])
        assert any("refusal is the words" in p for p in got), more


def test_a_refused_call_is_written_as_its_words():
    spec = importlib.util.spec_from_file_location("gen_verify_table", ROOT / "tools" / "ops" / "gen_verify_table.py")
    table = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(table)
    lines, digest, _named = table.calls_lines([{"method": "relu", "refusal": "ValueError: no"},
                                               {"method": "relu", "digest": True}], None, "lane", 0)
    assert '    call_0.refusal = String("ValueError: no")' in lines and digest == 1
    assert not any(line.startswith("    call_1.refusal") for line in lines)
