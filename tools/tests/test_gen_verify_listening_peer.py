# SPDX-License-Identifier: Apache-2.0
"""Lane w1031 (2026-12-29): THE PEER THAT LISTENS ("peer": {.., "listens": true}), a loopback verify test whose own list of
calls (bind, join, step, leave) joins a Coordinator running beside it: tools/ops/gen_member_schema.py takes it in the one
form that ends (one worker, one logical shard, a port the system chooses), tools/ops/gen_verify_table.py writes it, and
the connecting peer (a Worker beside a Coordinator's run) is read and written as before. Small schemas written here; no
build, no core.

    python3 -m pytest -q tools/tests/test_gen_verify_listening_peer.py
"""
import importlib.util
from pathlib import Path

import pytest

OPS = Path(__file__).resolve().parents[2] / "tools" / "ops"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, OPS / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gen = _load("gen_member_schema")
T = _load("gen_verify_table")


def _param(name, value):
    return {"name": name, "value": value}


COORDINATOR = {"name": "Coordinator", "params": [
    _param("port", "int"), _param("workers", "int"), _param("logical_shards", "int"), _param("steps", "int"),
    _param("host", "str"), _param("timeout", "float"), _param("accept_timeout", "float")], "methods": [
        {"name": "run", "op": "TRANSFORM", "inputs": []}, {"name": "drain_events", "op": "TRANSFORM", "inputs": []}]}
WORKER = {"name": "Worker", "params": [_param("address", "str")], "methods": [{"name": "run", "op": "TRANSFORM", "inputs": []}]}
OPTIMIZER = {"name": "SGD", "params": [_param("lr", "float")], "methods": [
    {"name": n, "op": "PREDICT", "inputs": []} for n in ("bind_params", "join", "step_all_reduce", "leave")]}
TRAINER = {"name": "LanguageModelTrainer", "params": [], "methods": [
    {"name": n, "op": "PREDICT", "inputs": []} for n in ("shard_gradient", "apply_gradient")]}
CLASSES = [COORDINATOR, WORKER, OPTIMIZER, TRAINER]

GROUP = {"port": 0, "workers": 1, "logical_shards": 1, "steps": 1, "host": "127.0.0.1", "timeout": 60.0,
         "accept_timeout": 60.0}
JOIN = {"method": "join", "values": [{"key": "address", "kind": "str", "text": "127.0.0.1:{verify_port}"}]}
LISTENS = {"estimator": "Coordinator", "method": "run", "listens": True, "construct": GROUP}


def _read(**more):
    """(the problems, the resolved verify form) of one test of SGD's calls."""
    form = dict({"estimator": "SGD", "construct": {"lr": 0.5}, "fit": False,
                 "calls": [{"method": "bind_params"}, JOIN, {"method": "leave", "digest": True}]}, **more)
    test = {"name": "t", "_file": "t.json", "conformance_verify": form}
    del gen._PROBLEMS[:]
    gen.check_conformance_verify([test], classes=CLASSES)
    found = list(gen._PROBLEMS)
    del gen._PROBLEMS[:]
    return found, test.get("_verify")


def test_a_listening_coordinator_beside_a_list_of_calls():
    found, form = _read(peer=LISTENS)
    assert found == []
    assert form["peer"]["listens"] is True and form["peer"]["estimator"] == "Coordinator" and form["peer"]["method"] == "run"
    assert [c["method"] for c in form["calls"]] == ["bind_params", "join", "leave"]


@pytest.mark.parametrize("change", [
    {"construct": dict(GROUP, logical_shards=2)},   # its fold would wait for the device lock the joined call holds
    {"construct": dict(GROUP, workers=2)},          # nobody else joins
    {"construct": dict(GROUP, port=7777)},          # two runs at once would meet on it
    {"construct": {k: v for k, v in GROUP.items() if k != "host"}},
    {"construct": dict(GROUP, timeout=61.0)},       # a verify run would wait longer than that for a defect
    {"construct": {k: v for k, v in GROUP.items() if k != "accept_timeout"}},  # (its default is an hour)
    {"method": "drain_events"}, {"listens": False}, {"listens": 1}])
def test_a_listening_peer_of_another_form_is_refused(change):
    found, form = _read(peer=dict(LISTENS, **change))
    assert len(found) == 1 and "\"listens\": true is the Coordinator" in found[0]
    assert "peer" not in form


def test_a_listening_peer_nobody_joins_is_refused():
    found, _form = _read(peer=LISTENS, calls=[{"method": "bind_params"}, {"method": "leave", "digest": True}])
    assert len(found) == 1 and "{verify_port}" in found[0]


@pytest.mark.parametrize("calls", [
    [JOIN, {"method": "step_all_reduce", "digest": True}],                               # it never leaves
    [{"method": "leave"}, JOIN, {"method": "step_all_reduce", "digest": True}],          # it left before it joined
    [JOIN, {"method": "leave", "refusal": "no"}, {"method": "bind_params", "digest": True}]])  # its leave is refused
def test_a_test_that_stays_in_the_group_is_refused(calls):
    # audit w1031a: only a served leave has read the peer's last word, so without one the peer would wait for its timeout
    found, _form = _read(peer=LISTENS, calls=calls)
    assert len(found) == 1 and "\"leave\" that is served" in found[0]


MADE = {"make": "Worker", "as": "$w", "values": [{"key": "address", "kind": "str", "text": "127.0.0.1:{verify_port}"}]}
RUN = {"method": "run", "on": "$w", "digest": True}
TRAINERS = [{"estimator": "LanguageModelTrainer"}, {"estimator": "LanguageModelTrainer"}]
SHARD, APPLY = {"on": 0, "method": "shard_gradient"}, {"on": 0, "method": "apply_gradient"}


def test_a_worker_made_for_the_port_and_run_ends_with_the_group():
    # lane w1035: a Worker's run returns at the Coordinator's "done", as a served leave does
    found, form = _read(peer=LISTENS, make=TRAINERS, calls=[SHARD, APPLY, MADE, RUN])
    assert found == [] and form["peer"]["listens"] is True


@pytest.mark.parametrize("calls", [
    [MADE, RUN], [SHARD, MADE, RUN], [APPLY, MADE, RUN],       # a GPU would compile its kernels while the peer waits
    [MADE, SHARD, APPLY, RUN],                                 # so it would here: the peer listens before the first make
    [SHARD, dict(APPLY, on=1), MADE, RUN],                     # two trainers, neither with a whole step
    [SHARD, dict(APPLY, refusal="no"), MADE, RUN],
    # the Worker's own trainer: the runner makes these calls twice, and its state would be another
    [SHARD, APPLY, dict(MADE, values=MADE["values"] + [{"key": "trainer", "ref": "make:0"}]), RUN]])
def test_a_worker_whose_kernels_no_call_compiled_first_is_refused(calls):
    # audit w1035a: the peer's timeouts bound the group's waits, never a first compile
    found, _form = _read(peer=LISTENS, make=TRAINERS, calls=calls)
    assert any("compile its kernels before the peer waits" in p for p in found), found


def test_the_runner_makes_those_calls_before_the_peer():
    # (the rule's other side: core/verify_run.mojo runs them before it makes the peer, and only for a Worker's make)
    runner = (OPS.parents[1] / "src" / "core" / "verify_run.mojo").read_text()
    body = runner.split("\ndef _calls_beside_listener(", 1)[1].split("\ndef ", 1)[0]
    assert 0 < body.index("_run_calls(first, handle, held)") < body.index("_peer_made(lane,")
    assert 'make == "Worker" else 0' in runner.split("\ndef _calls_before_worker(", 1)[1].split("\ndef ", 1)[0]


@pytest.mark.parametrize("calls", [
    [MADE, {"method": "bind_params", "digest": True}],                                # it is never run
    [MADE, dict({"method": "run", "on": "$w"}, refusal="no"), {"method": "bind_params", "digest": True}],
    [MADE, {"method": "leave", "digest": True}],                                      # another state's leave
    [dict(MADE, **{"as": "$v"}), dict(MADE), dict(RUN, on="$v")],                     # the one that joined last is not run
    [{"make": "Worker", "as": "$w"}, RUN]])                                           # it names no port
def test_a_worker_that_is_not_run_is_refused(calls):
    found, _form = _read(peer=LISTENS, make=TRAINERS, calls=[SHARD, APPLY] + calls)
    assert any("the Worker's \"run\"" in p for p in found), found


def test_the_connecting_peer_is_read_and_written_as_before():
    worker = {"estimator": "Worker", "method": "run", "construct": {"address": "127.0.0.1:{verify_port}"}}
    found, form = _read(estimator="Coordinator", construct=GROUP, calls=[{"method": "run", "digest": True}], peer=worker)
    assert found == [] and "listens" not in form["peer"]
    lines = T.lane_extra_lines({"peer": form["peer"]}, "t")
    assert lines == ['    var peer_0 = VerifyMake(String("Worker"))',
                     '    _kt(peer_0.keys, peer_0.values, String("address"), String("127.0.0.1:{verify_port}"))',
                     '    lane.peer.append(peer_0^)', '    lane.peer_method = String("run")']


def test_the_listening_peer_is_one_more_line_and_packs():
    _found, form = _read(peer=LISTENS)
    lines = T.lane_extra_lines({"peer": form["peer"]}, "t")
    assert lines[-2:] == ['    lane.peer_method = String("run")', "    lane.peer_listens = True"]
    # the packed row holds it: the layout reads the field from core/verify_types.mojo
    packing = T.LanePacking()
    lane = {"name": "t", "kind": 0, "gpu_only": False, "fixture": 0, "fit_form": 0, "before_fit": False,
            "lines": T.verify_lane_lines(form, "t")}
    [(pool, [row])] = packing.groups([lane], "t")
    fields = dict(packing.unpacked(row, pool)[2])
    assert fields.get("peer_listens") is True


def test_the_calls_beside_a_listening_peer_are_the_tests_own():
    # (beside a connecting peer the digested call's outputs are the peer's work: nothing is derived for them)
    src = {"estimator": "SGD", "fixture": "shared", "makes": [], "calls": [{"function": "m.f", "digest": True}],
           "peer": {"estimator": "Coordinator", "method": "run", "listens": True}}
    lane = {"name": "t", "kind": 0, "src": src, "fixture": 0, "lines": []}
    _expects, _undecided, why = T._lane_schema_expects(lane, {}, {"SGD": OPTIMIZER}, {}, {})
    assert "a loopback peer" not in why
    src["peer"] = {"estimator": "Worker", "method": "run"}
    assert "a loopback peer" in T._lane_schema_expects(lane, {}, {"SGD": OPTIMIZER}, {}, {})[2]
