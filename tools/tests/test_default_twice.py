# SPDX-License-Identifier: Apache-2.0
"""Lane w710 (2026-12-22): THE DEFAULT TWICE, tools/ops/gen_member_schema.py `_default_twice_lanes`: one lane that calls
an unseeded default becomes three (itself, "<lane>.again" right after it, "<lane>.later" after every listed lane), the
twins held to the first by same_as and carrying neither its description nor its answer; a malformed one is a problem and
gets no twin. And core/schema/verify_lanes.d/default_twice.json: every lane of it is marked, unseeded and named once.

Pure functions of their inputs; no build, no core.

    python3 -m pytest -q tools/tests/test_default_twice.py

The cases are independent: pytest-xdist splits them (`-n auto`) when it is installed.
"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
OPS = ROOT / "tools" / "ops"
LANES = ROOT / "src" / "core" / "schema" / "verify_lanes.d" / "default_twice.json"
sys.path.insert(0, str(OPS))

_spec = importlib.util.spec_from_file_location("gen_member_schema_default_twice", OPS / "gen_member_schema.py")
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)

_SEEDS = ("random_state", "seed", "rng", "generator")


class _File:
    """A verify_lanes.d fragment's path, as `_default_twice_lanes` reads it (its name only)."""
    name = "default_twice.json"


def _lane(**more):
    return dict({"lane": "default.a", "estimator": "KMeans", "construct": {"random_state": None}, "note": "the first",
                 "default_twice": True}, **more)


def test_one_lane_becomes_three_and_the_last_runs_after_the_others():
    del M._PROBLEMS[:]
    other = {"lane": "identity.b", "estimator": "Ridge"}
    out = [x for _p, _k, x in M._default_twice_lanes([(_File, 0, _lane()), (_File, 1, other)])]
    assert list(M._PROBLEMS) == []
    assert [x["lane"] for x in out] == ["default.a", "default.a.again", "identity.b", "default.a.later"]
    first, again, later = out[0], out[1], out[3]
    assert "default_twice" not in first and "same_as" not in first and first["note"] == "the first"
    for twin in (again, later):
        assert twin["same_as"] == "default.a" and "default_twice" not in twin and twin["note"] != "the first"
        assert twin["estimator"] == "KMeans" and twin["construct"] == {"random_state": None}
    assert out[2] is other


def test_the_twins_state_no_answer_of_their_own():
    del M._PROBLEMS[:]
    x = _lane(expect=[{"name": "result", "values": [1.0]}], expect_source="by hand")
    out = [y for _p, _k, y in M._default_twice_lanes([(_File, 0, x)])]
    assert "expect" in out[0] and all("expect" not in y and "expect_source" not in y for y in out[1:])


@pytest.mark.parametrize("more", [{"default_twice": 1}, {"default_twice": False}, {"lane": None}, {"same_as": "x"},
                                  {"digests": []}, {"expect_refusal": "ValueError"}, {"cpu_rerun": True}])
def test_a_malformed_one_is_a_problem_and_gets_no_twin(more):
    del M._PROBLEMS[:]
    out = M._default_twice_lanes([(_File, 0, _lane(**more))])
    assert len(out) == 1 and len(M._PROBLEMS) == 1
    del M._PROBLEMS[:]


def _seeds_given(node):
    """The seed names given a value (not None) anywhere in a lane."""
    if isinstance(node, dict):
        named = [k for k, v in node.items() if k in _SEEDS and v is not None]
        if node.get("key") in _SEEDS:
            named.append(node["key"])
        return named + [n for v in node.values() for n in _seeds_given(v)]
    if isinstance(node, list):
        return [n for v in node for n in _seeds_given(v)]
    return []


def test_every_listed_default_is_marked_unseeded_and_named_once():
    lanes = json.loads(LANES.read_text())["lanes"]
    names = [x["lane"] for x in lanes]
    assert names and len(set(names)) == len(names)
    for x in lanes:
        assert x["default_twice"] is True, x["lane"]
        assert _seeds_given(x) == [], x["lane"]
