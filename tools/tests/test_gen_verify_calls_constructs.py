# SPDX-License-Identifier: Apache-2.0
"""smoke-rest audit: tools/ops/gen_member_schema.py `_verify_calls` reads the maker of an "on": "$name" call on a
NAMED CONSTRUCTOR lane (CausalLM.load "constructs" CausalLM) among the constructed class's methods too, as the lane's
served methods already are: stream_text (a CausalLM method with a state output) makes "$s", read runs on the
GenerationStream it names. A "$name" whose maker has no state output is still refused. Pure function, no build.

    python3 -m pytest -q tools/tests/test_gen_verify_calls_constructs.py
"""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _gen():
    spec = importlib.util.spec_from_file_location("gen_member_schema", ROOT / "tools" / "ops" / "gen_member_schema.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


STREAM = {"name": "GenerationStream", "methods": [{"name": "read", "op": "PREDICT", "inputs": []}]}
MODEL = {"name": "CausalLM", "methods": [
    {"name": "stream_text", "op": "PREDICT", "inputs": [],
     "outputs": [{"name": "stream", "kind": "state", "kind_name": "GenerationStream"}]},
    {"name": "generate_text", "op": "PREDICT", "inputs": [], "outputs": [{"name": "value", "kind": "data"}]}]}
LOAD = {"name": "CausalLM.load", "constructs": "CausalLM", "methods": []}
BY_CLASS = {"CausalLM": MODEL, "GenerationStream": STREAM}


def _problems(calls):
    gen = _gen()
    gen._PROBLEMS.clear()
    gen._verify_calls(LOAD, calls, 0, "lane", by_class=BY_CLASS)
    return list(gen._PROBLEMS)


def test_a_state_made_through_the_constructed_class_is_an_on_target():
    assert _problems([{"method": "stream_text", "as": "$s"},
                      {"on": "$s", "method": "read", "digest": True}]) == []


def test_a_maker_without_a_state_output_is_still_refused():
    got = _problems([{"method": "generate_text", "as": "$s"},
                     {"on": "$s", "method": "read", "digest": True}])
    assert any("makes a state" in p for p in got)
