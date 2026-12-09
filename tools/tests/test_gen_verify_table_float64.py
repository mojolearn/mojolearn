# SPDX-License-Identifier: Apache-2.0
"""genfix5 (seq-dtypes W6): a verify lane that computes in float64 ("needs_float64": true in a conformance_verify form
or a core/schema/verify_lanes.json lane) is written as `lane.needs_float64 = True` (core/verify_types.mojo
VerifyLane.needs_float64; core/core_verify.mojo reports it NOT_ON_COLUMN on the Apple GPU column, which has no
float64). Pure functions of their inputs; no build, no core.

    python3 -m pytest -q tools/tests/test_gen_verify_table_float64.py

The cases are independent: pytest-xdist splits them (`-n auto`) when it is installed.
"""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OPS = ROOT / "tools" / "ops"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, OPS / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _lane(**extra):
    v = {"makes": [], "refs": [], "estimator": "Sequential", "fit_method": "fit", "construct": [], "grid": [],
         "fit_keywords": [], "call": None, "fixture": "shared"}
    v.update(extra)
    return v


def test_needs_float64_is_written():
    table = _load("gen_verify_table")
    assert "    lane.needs_float64 = True" in table.verify_lane_lines(_lane(needs_float64=True), "Sequential.float64")
    assert not any("needs_float64" in line for line in table.verify_lane_lines(_lane(), "Sequential.float16"))


def test_needs_float64_is_a_verify_key():
    gen = _load("gen_member_schema")
    assert "needs_float64" in gen.VERIFY_KEYS
    assert "needs_float64" in gen.VERIFY_LANE_KEYS


def test_float64_lanes_of_the_schema():
    # the repository's own lanes: the float64 ones say so, the float16 ones run on every column
    lanes = {x["lane"]: x for x in json.loads((ROOT / "src" / "core" / "schema" / "verify_lanes.json").read_text())["lanes"]}
    for name in ("Sequential.float64", "Sequential.float64.conv1d"):
        assert lanes[name].get("needs_float64") is True, name
    for name in ("Sequential.float16", "Sequential.float16.gru"):
        assert "needs_float64" not in lanes[name], name
