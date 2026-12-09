# SPDX-License-Identifier: Apache-2.0
"""wave3 audit: the verify pick "json:<field>:<key>" (core/verify_run.mojo `_keep_picks`, `_json_ids_blanked`):
tools/ops/gen_verify_table.py `calls_lines` writes it as a keep pick and refuses a malformed one in words, and
tools/ops/gen_member_schema.py `_verify_calls` admits it (its "also" check refused it before); the six
optimizer lanes of core/schema/verify_lanes.d/G8.json that read optimizer_state's tensor ids through it digest that
call (its ids blanked by the core) and the buffers by value, and the same_as partners keep identical calls. Pure
functions of their inputs; no build, no core.

    python3 -m pytest -q tools/tests/test_gen_verify_json_pick.py

The cases are independent: pytest-xdist splits them (`-n auto`) when it is installed.
"""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
OPS = ROOT / "tools" / "ops"
G8 = ROOT / "src" / "core" / "schema" / "verify_lanes.d" / "G8.json"


def _table():
    spec = importlib.util.spec_from_file_location("gen_verify_table", OPS / "gen_verify_table.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _calls(pick):
    return [{"method": "optimizer_state", "values": [], "also": {"$m": pick}, "digest": True},
            {"method": "numpy", "values": [{"key": "h", "ref": "$m"}], "digest": True}]


def test_a_json_pick_is_written_as_a_keep_pick():
    table = _table()
    lines, digest, named = table.calls_lines(_calls("json:state:exp_avg"), None, "lane", 0)
    assert '    call_0.keep_picks.append(String("json:state:exp_avg"))' in lines
    assert digest == 0
    assert named["m"] == 1  # the pick is the product after call 0's own


@pytest.mark.parametrize("pick", ["json:", "json:state", "json::exp_avg", "json:state:", "json:a:b:c"])
def test_a_malformed_json_pick_is_refused(pick):
    table = _table()
    with pytest.raises(table.TableError, match="json:<field>:<key>"):
        table.calls_lines(_calls(pick), None, "lane", 0)


def _schema_gen():
    spec = importlib.util.spec_from_file_location("gen_member_schema", OPS / "gen_member_schema.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SESSION = {"name": "Session", "methods": [
    {"name": "optimizer_state", "op": "PREDICT", "inputs": [], "outputs": [{"name": "state", "kind": "data"}]},
    {"name": "numpy", "op": "PREDICT", "inputs": [], "outputs": [{"name": "value", "kind": "data"}]}]}


def _also_problems(pick):
    gen = _schema_gen()
    gen._PROBLEMS.clear()
    gen._verify_calls(SESSION, _calls(pick), 0, "lane", by_class={"Session": SESSION})
    return [p for p in gen._PROBLEMS if "also is" in p]


def test_the_schema_check_admits_a_json_pick():
    assert _also_problems("json:state:exp_avg") == []


@pytest.mark.parametrize("pick", ["json:state", "json::exp_avg", "json:state:", "json:a:b:c"])
def test_the_schema_check_refuses_a_malformed_json_pick(pick):
    assert _also_problems(pick)


def _g8_lanes():
    return {lane["lane"]: lane for lane in json.loads(G8.read_text())["lanes"]}


SIX = ["identity.light.tape_optimizer.sgd", "identity.light.tape_optimizer.adam", "identity.light.tape_optimizer.adamw",
       "identity.graph.broadcast_relu_training", "identity.graph.broadcast_relu_training_optimized_first",
       "identity.graph.broadcast_relu_training_run_first"]


@pytest.mark.parametrize("name", SIX)
def test_every_json_picked_buffer_and_the_state_call_are_digested(name):
    lane = _g8_lanes()[name]
    state = [c for c in lane["calls"] if c.get("method") == "optimizer_state"]
    assert len(state) == 1 and state[0].get("digest") is True
    picked = set(state[0]["also"])
    digested_refs = {v["ref"] for c in lane["calls"] if c.get("method") == "numpy" and c.get("digest")
                     for v in c["values"] if v["key"] == "h"}
    assert picked <= digested_refs
    assert any(r in digested_refs for r in ("$x", "$w"))  # the trained tensor by value


def test_the_same_as_partners_keep_the_plain_lanes_digested_calls():
    lanes = _g8_lanes()
    base = lanes["identity.graph.broadcast_relu_training"]
    digested = [c for c in base["calls"] if c.get("digest")]
    for name in SIX[4:]:
        other = lanes[name]
        assert other["same_as"] == base["lane"]
        assert [c for c in other["calls"] if c.get("digest")] == digested
