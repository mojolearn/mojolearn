# SPDX-License-Identifier: Apache-2.0
"""Lane w1031 (2026-12-29): A TEXT ANSWER GIVEN ON. A call's value {"key", "text_of": "$name", "field"} is the text an earlier
call answered in that field (BatchSource.state_dict's JSON text to load_state_dict: it holds the shards' content digest,
which no table can state): tools/ops/gen_member_schema.py reads it, tools/ops/gen_verify_table.py writes it
(core/verify_types.mojo VerifyCall.text_keys) and keeps the earlier answer, tools/ops/check_verify_test_words.py checks the
field's name, and tools/ops/verify_method_coverage.py joins the two calls by it. Small schemas; no build, no core.

    python3 -m pytest -q tools/tests/test_gen_verify_text_value.py
"""
import importlib.util
import sys
from pathlib import Path

import pytest

OPS = Path(__file__).resolve().parents[2] / "tools" / "ops"
sys.path.insert(0, str(OPS))
import check_verify_test_words as CW  # noqa: E402
import verify_method_coverage as MC  # noqa: E402


def _load(name):
    spec = importlib.util.spec_from_file_location(name + "_text_value", OPS / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gen = _load("gen_member_schema")
T = _load("gen_verify_table")

SOURCE = {"name": "BatchSource", "params": [], "methods": [
    {"name": "state_dict", "op": "PREDICT", "inputs": [], "params": [],
     "outputs": [{"name": "state", "kind": "data", "dtype": "TEXT"}]},
    {"name": "load_state_dict", "op": "PREDICT", "inputs": [], "params": [{"name": "state"}], "outputs": []},
    {"name": "next_records", "op": "PREDICT", "inputs": [], "params": [],
     "outputs": [{"name": "records", "kind": "tensors"}]}]}
STATE = {"method": "state_dict", "as": "$s"}
LOAD = {"method": "load_state_dict", "values": [{"key": "state", "text_of": "$s", "field": "state"}]}
NEXT = {"method": "next_records", "digest": True}


def _problems(calls):
    del gen._PROBLEMS[:]
    gen._verify_calls(SOURCE, calls, 0, "t", by_class={"BatchSource": SOURCE})
    found = list(gen._PROBLEMS)
    del gen._PROBLEMS[:]
    return found


def test_an_earlier_calls_text_is_a_value():
    assert _problems([STATE, LOAD, NEXT]) == []


@pytest.mark.parametrize("value", [
    {"key": "state", "text_of": "$t", "field": "state"}, {"key": "state", "text_of": "$s"},
    {"key": "state", "text_of": "$s", "field": ""}, {"key": "state", "text_of": "$s", "field": "state", "kind": "str"},
    {"key": "state", "text_of": "$e", "field": "state"}])  # ("$e" is an "also" pick: an integer, no answer)
def test_a_malformed_text_value_is_refused(value):
    state = dict(STATE, also={"$e": "field:epoch"})
    found = _problems([state, dict(LOAD, values=[value]), NEXT])
    assert len(found) == 1 and "a text_of value is" in found[0], found


def test_a_later_answer_is_no_earlier_one():
    assert len(_problems([LOAD, STATE, NEXT])) == 1


def test_the_table_keeps_the_answer_and_names_it():
    lines, digest, _named = T.calls_lines([STATE, LOAD, NEXT], "shared", "t", 0)
    assert digest == 2 and "    call_0.keep_result = True" in lines and "    call_1.keep_result = True" not in lines
    assert [line for line in lines if ".text_" in line] == [
        '    call_1.text_keys.append(String("state"))', "    call_1.text_calls.append(0)",
        '    call_1.text_fields.append(String("state"))']
    # the products are counted apart from the calls: an "also" pick before it moves the index
    lines, _digest, _named = T.calls_lines([dict(STATE, **{"as": "$a"}, also={"$e": "field:epoch"}), STATE, LOAD, NEXT],
                                           "shared", "t", 0)
    assert "    call_2.text_calls.append(2)" in lines
    with pytest.raises(T.TableError, match="text_of"):
        T.calls_lines([LOAD, NEXT], "shared", "t", 0)


def test_the_packed_row_holds_it():
    packing = T.LanePacking()
    lines, digest, _named = T.calls_lines([STATE, LOAD, NEXT], "shared", "t", 0)
    lane = {"name": "t", "kind": 0, "gpu_only": False, "fixture": 0, "fit_form": 0, "before_fit": False,
            "lines": lines + ["    lane.digest_call = %d" % digest]}
    [(pool, [row])] = packing.groups([lane], "t")
    calls = [value for field, value in packing.unpacked(row, pool)[2] if field == "calls"]
    load = dict(calls[1][2])
    assert (load["text_keys"], load["text_calls"], load["text_fields"]) == ("state", 0, "state")


def test_the_words_check_reads_the_fields_name():
    reader = CW.Reader(CW.tables({"functions": [], "estimators": [SOURCE]}))

    def checks(field):
        load = dict(LOAD, values=[{"key": "state", "text_of": "$s", "field": field}])
        return [check for check, _why in CW.test_problems({"estimator": "BatchSource", "calls": [STATE, load, NEXT]}, reader)]
    assert checks("state") == [] and checks("stat") == ["output"]


def test_an_answer_that_is_no_text_is_refused():
    # audit w1031a: next_records answers tensors, so no later call can be handed its text
    reader = CW.Reader(CW.tables({"functions": [], "estimators": [SOURCE]}))
    load = dict(LOAD, values=[{"key": "state", "text_of": "$r", "field": "records"}])
    calls = [{"method": "next_records", "as": "$r"}, load, NEXT]
    found = CW.test_problems({"estimator": "BatchSource", "calls": calls}, reader)
    assert [check for check, _why in found] == ["output"] and "answers no text as 'records'" in found[0][1]
    # a call that is refused leaves its form alone, as every other check does
    refused = [calls[0], dict(load, refusal="no"), NEXT]
    assert CW.test_problems({"estimator": "BatchSource", "calls": refused}, reader) == []


def test_the_two_calls_are_joined_by_the_text():
    run = MC.Run(MC.Classes({"estimators": [SOURCE]}))
    run.cls_of[("lane",)] = "BatchSource"
    run.cls_of[("make", 0)] = "BatchSource"
    at = run.calls([dict(STATE, on=0), LOAD, NEXT])
    # the state read from another source reaches the judged call through the text the load was given
    assert run.joined(at[2]) == {at[0], at[1]}
