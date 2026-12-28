# SPDX-License-Identifier: Apache-2.0
"""Lane w1031 (2026-12-29): A CALL'S OWN STATED OUTPUTS. A call of a multi-call verify test may carry an "expect" of its own,
each output by name, judged on that call whether or not it is digested and beside a state it makes (Session.load_control's
kind and seed beside its programs): tools/ops/gen_member_schema.py reads it, tools/ops/gen_verify_table.py writes its entries
under the call's index (VerifyLane.expect_calls), tools/ops/check_verify_test_words.py reads its names. The test's own
"expect" stays the first digested call's that makes no state. Small schemas written here; no build, no core.

    python3 -m pytest -q tools/tests/test_gen_verify_call_expect.py
"""
import importlib.util
import sys
from pathlib import Path

import pytest

OPS = Path(__file__).resolve().parents[2] / "tools" / "ops"
sys.path.insert(0, str(OPS))
import check_verify_test_words as CW  # noqa: E402


def _load(name):
    spec = importlib.util.spec_from_file_location(name + "_call_expect", OPS / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gen = _load("gen_member_schema")
T = _load("gen_verify_table")

PROGRAM = {"name": "Program", "params": [], "methods": [
    {"name": "run", "op": "PREDICT", "inputs": [], "outputs": [{"name": "outputs", "kind": "data"}]}]}
SESSION = {"name": "Session", "params": [], "methods": [
    {"name": "load_control", "op": "PREDICT", "inputs": [], "outputs": [
        {"name": "body", "kind": "state", "kind_name": "Program"}, {"name": "kind", "kind": "data", "dtype": "TEXT"},
        {"name": "seed", "kind": "int"}]}]}
BY_CLASS = {"Session": SESSION, "Program": PROGRAM}
STATED = [{"name": "kind", "text": "while"}, {"name": "seed", "values": [7]}]
LOAD = {"method": "load_control", "as": "$b", "expect": STATED}
RUN = {"on": "$b", "method": "run", "digest": True}


def _read(calls, first=False):
    del gen._PROBLEMS[:]
    form = gen._verify_calls(SESSION, calls, 0, "t", first=first, by_class=BY_CLASS)
    found = list(gen._PROBLEMS)
    del gen._PROBLEMS[:]
    return found, form


def test_a_state_making_calls_expect_is_read_as_oracles():
    found, form = _read([LOAD, RUN])
    assert found == []
    assert form[0]["expect"] == [{"name": "kind", "text": "while"}, {"name": "seed", "values": [7.0], "atol": 0.0}]
    assert "expect" not in form[1] and LOAD["expect"] is STATED  # (the source is not written on)


@pytest.mark.parametrize("call", [
    dict(LOAD, expect=[{"values": [7]}]),                       # an output is named: the leading form is the test's
    dict(LOAD, expect=[]), dict(LOAD, expect=[{"name": "seed"}]),
    {"method": "load_control", "refusal": "no", "expect": STATED},
    {"make": "Session", "as": "$b", "expect": STATED}])
def test_a_malformed_or_misplaced_call_expect_is_refused(call):
    found, _form = _read([call, dict(RUN, on=-1, method="load_control")])
    assert any("a call's expect states outputs of this" in p for p in found), found


def test_calls_before_the_fit_state_nothing():
    assert any("nor with calls_first" in p for p in _read([LOAD], first=True)[0])


def _tags(lines):
    return [int(line.rsplit("(", 1)[1].rstrip(")")) for line in lines if line.startswith("    lane.expect_calls.append(")]


def test_the_entries_stand_under_the_calls_index():
    form = _read([LOAD, RUN])[1]
    own = T.stated_oracle_lines({"values": [6.0], "atol": 0.0})
    lines = T.own_call_lines(form, own)
    # one word an entry: the test's own one -1, then the two of call 0
    assert _tags(lines) == [-1, 0, 0]
    assert [line for line in lines if "expect_names" in line] == [
        '    lane.expect_names.append(String("kind"))', '    lane.expect_names.append(String("seed"))']
    assert T.own_call_lines([RUN], own) == [] and T.own_call_lines(None, own) == []
    assert T.own_expect({"calls": form}) and not T.own_expect({"calls": [RUN]}) and T.own_expect({"expect": [{}]})


def test_the_schemas_entries_follow_the_stated_ones(monkeypatch):
    # (each entry keeps its own word: the schema's pass wrote a -1 for every entry before its own)
    form = _read([LOAD, RUN])[1]
    lines = T.stated_oracle_lines({"values": [6.0], "atol": 0.0})
    lines += T.own_call_lines(form, lines)
    lane = {"name": "t", "kind": 0, "src": {"calls": form}, "lines": lines}
    monkeypatch.setattr(T, "schema_functions", lambda: {})
    monkeypatch.setattr(T, "_lane_schema_expects",
                        lambda *_a: ([{"of": "outputs", "dtype": "F32", "_call": 1}], [], ""))
    T.schema_expectations([lane], {}, {})
    assert _tags(lane["lines"]) == [-1, 0, 0, 1] and T._entry_count(lane["lines"]) == 4


def test_a_rider_leaves_the_calls_expect_to_its_owner():
    class File:
        name = "t.json"
    owner = {"lane": "o", "estimator": "Session", "calls": [LOAD, dict(RUN), dict(RUN, digest=False)],
             "digests": [{"lane": "r", "digest_call": 2}]}
    out, owner_of = gen._rider_lanes([(File, 0, owner)])
    rider = next(x for _p, _k, x in out if x["lane"] == "r")
    assert owner_of == {"r": "o"} and not any("expect" in c for c in rider["calls"])
    assert "expect" in next(x for _p, _k, x in out if x["lane"] == "o")["calls"][0]
    T.check_riders([{"name": "o", "kind": 0, "src": {"estimator": "Session", "calls": owner["calls"]}},
                    {"name": "r", "kind": 0, "fit_of": "o", "src": {"estimator": "Session", "calls": rider["calls"]}}])


def test_the_words_check_reads_the_names_and_the_derivation():
    manifest = {"functions": [], "estimators": [SESSION, PROGRAM]}
    reader = CW.Reader(CW.tables(manifest))

    def checks(expect):
        test = {"lane": "t", "estimator": "Session", "calls": [dict(LOAD, expect=expect), RUN]}
        return sorted({check for check, _why in CW.test_problems(test, reader)})
    assert checks(STATED) == [] and checks([{"name": "sead", "values": [7]}]) == ["output"]
    # audit w1031a: an answer the statement cannot read: a state's handle, a text as numbers, numbers as a text
    for unread in ({"name": "body", "values": [7]}, {"name": "body", "shape": [2]}, {"name": "kind", "values": [7]},
                   {"name": "seed", "text": "7"}, {"name": "seed", "contains": "7"}):
        assert checks([unread]) == ["output"], unread
    assert checks([{"name": "kind", "contains": "whi"}]) == [] and checks([{"name": "seed", "absent": True}]) == []
    stated = {"lane": "t", "calls": [LOAD, RUN]}
    assert CW.states_numbers(stated) and not CW.derived(stated)
    assert CW.derived(dict(stated, note="By hand: the seed given to the save"))
    assert not CW.states_numbers({"lane": "t", "calls": [dict(LOAD, expect=STATED[:1]), RUN]})  # (a text is no number)
