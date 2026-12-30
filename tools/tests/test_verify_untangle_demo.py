# SPDX-License-Identifier: Apache-2.0
"""audit w591a (2026-12-21): tools/ops/verify_untangle_demo.py, the measured demonstration of AGENTS.md part 5
"Compilation and verification are untangled": its edit is one test's statement, its comparison names every library
and unit whose key moved (one side only counts as moved), and the expected rows are the units whose own verify data
moved. Pure; the demonstration itself (two staged trees, the generators) is the orchestrator's run.

    python3 -m pytest -q tools/tests/test_verify_untangle_demo.py
"""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
OPS = ROOT / "tools" / "ops"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, OPS / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


DEMO = _load("verify_untangle_demo")
VD = _load("verify_data")


def test_the_default_edit_is_one_tests_statement():
    text = (ROOT / DEMO.DEFAULT_FILE).read_text()
    assert text.count(DEMO.DEFAULT_OLD) == 1 and DEMO.DEFAULT_OLD != DEMO.DEFAULT_NEW


def test_the_edit_is_refused_unless_it_matches_once(tmp_path):
    (tmp_path / "x.json").write_text('{"a": 1}{"a": 1}')
    with pytest.raises(SystemExit):
        DEMO.edit(tmp_path, "x.json", '"a": 1', '"a": 2')
    (tmp_path / "y.json").write_text('{"a": 1}')
    DEMO.edit(tmp_path, "y.json", '"a": 1', '"a": 2')
    assert (tmp_path / "y.json").read_text() == '{"a": 2}'


def test_moved_names_every_changed_and_one_sided_key():
    before = {"build": {"front": "f", "linear": "l", "trees": "t"}, "verify": {"linear": "1", "trees": "2"}}
    after = {"build": {"front": "f", "linear": "l", "trees": "t"}, "verify": {"linear": "9", "trees": "2", "new": "3"}}
    assert DEMO.moved(before, after) == {"build": [], "verify": ["linear", "new"]}
    after["build"]["linear"] = "l2"
    assert DEMO.moved(before, after)["build"] == ["linear"]


def test_the_expected_rows_are_the_units_whose_own_data_moved():
    def index(names_by_unit, shas):
        names, places = [], []
        units = list(names_by_unit)
        for t, u in enumerate(units):
            for k, n in enumerate(names_by_unit[u]):
                names.append(n)
                places.append((t, k))
        n = len(names)
        return {"names": names, "tables": units, "places": places, "estimators": n, "families": [-1] * n,
                "owners": [-1] * n, "twins": [-1] * n, "quick": [False] * n, "references": [""] * n, "table_sha": shas,
                "fixtures": [b"shared"]}
    old = index({"linear": ["Ridge", "LassoLarsCV"], "trees": ["Forest"]}, {"linear": "a", "trees": "b"})
    new = index({"linear": ["Ridge", "LassoLarsCV"], "trees": ["Forest"]}, {"linear": "c", "trees": "b"})
    assert DEMO.unit_of_edit(ROOT, old, new) == ["linear"]
    # a fixture whose readers are not known (no table read here) is every unit's
    assert DEMO.unit_of_edit(ROOT, old, dict(old, fixtures=[b"changed"])) == ["linear", "trees"]
    # and one a unit's tests name is that unit's only
    reads = {"reads": {"linear": frozenset({0}), "trees": frozenset()}, "named": frozenset({0})}
    assert DEMO.unit_of_edit(ROOT, dict(old, **reads), dict(old, fixtures=[b"changed"], **reads)) == ["linear"]
