# SPDX-License-Identifier: Apache-2.0
"""A fit whose keywords the caller names after a step (Pipeline.fit's stepname__sample_weight; schema "fit_keywords_of" of a
named estimator list): what tools/ops/gen_member_schema.py accepts of the schema and of a verify case. Pure functions of their
inputs; no build.

    python3 -m pytest -q tools/tests/test_gen_member_schema_step_keywords.py
"""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
OPS = ROOT / "tools" / "ops"

_spec = importlib.util.spec_from_file_location("gen_member_schema", OPS / "gen_member_schema.py")
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)

WEIGHTS = {"dtype": "F32", "shape": [3], "data": [1.0, 0.0, 2.0]}


@pytest.fixture
def seen(monkeypatch):
    out = []
    monkeypatch.setattr(gen, "problem", lambda where, text: out.append(text))
    return out


@pytest.mark.parametrize("param, ok", [
    ({"name": "steps", "type": "estimator_list", "named": True}, True),
    ({"name": "steps", "type": "estimator"}, True),
    ({"name": "steps", "type": "estimator_list"}, False),
    ({"name": "steps", "type": "int"}, False),
    ({"name": "other", "type": "estimator"}, False),
])
def test_what_fit_keywords_of_may_name(param, ok, seen):
    e = {"name": "Chain", "params": [param]}
    gen.check_wave1_method(e, {"name": "fit", "op": "FIT", "inputs": ["X:F32[n,d]"], "fit_keywords_of": "steps"}, "Chain.fit")
    assert (not [t for t in seen if t.startswith("fit_keywords_of")]) == ok


def test_only_a_fit_forwards_its_keywords(seen):
    e = {"name": "Chain", "params": [{"name": "steps", "type": "estimator_list", "named": True}]}
    gen.check_wave1_method(e, {"name": "predict", "op": "PREDICT", "inputs": ["X:F32[n,d]"], "fit_keywords_of": "steps"},
                           "Chain.predict")
    assert [t for t in seen if t.startswith("fit_keywords_of")]


def test_a_case_names_a_steps_weights(seen):
    fm = {"name": "fit", "op": "FIT", "fit_keywords_of": "steps"}
    plain, arrays = gen._fit_array_keywords(fm, {"clf__sample_weight": WEIGHTS}, "here")
    assert not seen and plain == {} and arrays == [dict(WEIGHTS, key="clf__sample_weight")]


def test_a_steps_pair_is_two_arrays_under_its_one_name(seen):
    # lane w1094: eval_set=(X, y), a step's as a fit's own; the same order as the caller's tuple
    fm = {"name": "fit", "op": "FIT", "fit_keywords_of": "steps"}
    y = dict(WEIGHTS, data=[0.0, 1.0, 1.0])
    plain, arrays = gen._fit_array_keywords(fm, {"clf__eval_set": [WEIGHTS, y]}, "here")
    assert not seen and plain == {}
    assert arrays == [dict(WEIGHTS, key="clf__eval_set"), dict(y, key="clf__eval_set")]


@pytest.mark.parametrize("keys, ok", [(["X", "y", "eval_set", "eval_set"], True), (["X", "eval_set"], True),
                                      (["X", "eval_set", "eval_set", "eval_set"], False),
                                      (["X", "group_id", "group_id"], False), (["X", "X"], False)])
def test_a_fits_own_arrays_stand_once_but_a_tuples_items(keys, ok):
    fm = {"name": "fit", "params": [{"name": "eval_set", "array_block": True, "tuple_items": 2},
                                    {"name": "group_id", "array_block": True}, {"name": "sizes", "tuple_items": ["int"]}]}
    assert gen._fit_output_keys_ok(fm, [{"key": k} for k in keys]) == ok


@pytest.mark.parametrize("fm, name", [
    ({"name": "fit", "op": "FIT", "fit_keywords_of": "steps"}, "sample_weights"),
    ({"name": "fit", "op": "FIT"}, "clf__sample_weight"),
])
def test_any_other_name_is_still_refused(fm, name, seen):
    plain, arrays = gen._fit_array_keywords(fm, {name: WEIGHTS}, "here")
    assert seen and plain == {} and arrays == []


def test_every_fit_of_a_pipeline_takes_them():
    schema = json.loads((ROOT / "src" / "core" / "schema" / "pipeline.json").read_text())
    pipeline = next(e for e in schema["estimators"] if e["name"] == "Pipeline")
    fits = [m for m in pipeline["methods"] if m["op"] == "FIT"]
    assert {m["name"] for m in fits} >= {"fit", "fit_transform", "fit_predict"}
    assert all(m.get("fit_keywords_of") == "steps" for m in fits)
