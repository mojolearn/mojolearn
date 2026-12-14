# SPDX-License-Identifier: Apache-2.0
"""audit w60a-verify-units (2026-12-13): THE LIBRARY'S UNITS IN THE VERIFY INDEX (tools/ops/gen_verify_table.py
`library_units`, core/verify_table.mojo VERIFY_LIBRARY_UNITS, read by core/core_verify.mojo `_unit_tables`): a verify
`units` selection may name any unit of tools/ops/capi_units.json; one with no verify table (a stack unit) selects no
lane, a name that is no unit is refused. Pure reads of the committed files; no build, no core.

    python3 -m pytest -q tools/tests/test_gen_verify_table_library_units.py

The cases are independent: pytest-xdist splits them (`-n auto`) when it is installed.
"""
import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
OPS = ROOT / "tools" / "ops"
INDEX = ROOT / "src" / "core" / "verify_table.mojo"
UNITS = OPS / "capi_units.json"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, OPS / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _index_list(name):
    text = INDEX.read_text()
    found = re.search(r'^comptime %s: StaticString = "(.*)"$' % name, text, re.M)
    assert found, "core/verify_table.mojo has no %s line" % name
    return found.group(1).split("\\n")


def test_library_units_are_the_map_in_its_order():
    table = _load("gen_verify_table")
    doc = json.loads(UNITS.read_text())
    assert table.library_units() == [u["unit"] for u in doc["units"]]


def test_the_committed_index_holds_the_library_units():
    table = _load("gen_verify_table")
    assert _index_list("VERIFY_LIBRARY_UNITS") == table.library_units()


def test_every_verify_table_is_a_library_unit_and_stack_units_have_none():
    doc = json.loads(UNITS.read_text())
    tables = _index_list("VERIFY_TABLE_UNITS")
    library = _index_list("VERIFY_LIBRARY_UNITS")
    assert set(tables) <= set(library)
    stack = [u["unit"] for u in doc["units"] if not u.get("families") and not u.get("function_rows")]
    assert stack, "the map holds no stack unit"
    for u in stack:
        assert u in library and u not in tables, u


def test_a_table_of_no_library_unit_is_refused():
    table = _load("gen_verify_table")
    with pytest.raises(table.TableError, match="of no unit of tools/ops/capi_units.json"):
        table.index_text(None, [], None, None, ["nosuchunit"], None)


def test_an_own_verify_lane_of_a_case_the_c_path_replays_is_refused():
    """lane w101-verify-c-path: the C runner replays every estimator case without a whole skip through the C functions
    and requires the verify lane of that name to give the same digest (src/capi/tests/smoke_verify.h THE C PATH), so an
    estimator's own verify lane must sit on a case with a whole skip (spec, nested, own_smoke, c_pending, unrouted)."""
    table = _load("gen_verify_table")
    doc = {"estimators": [{"name": "A", "digest": True, "verify": {"fixture": "shared", "estimator": "A"}}]}
    with pytest.raises(table.TableError, match="estimator A: its own verify lane needs one of the skip kinds"):
        table.estimator_lanes(doc, {"shared": 0}, {"xy": 0}, {})
    doc["estimators"][0]["skip"] = "no_refusal"
    with pytest.raises(table.TableError, match="it has 'no_refusal'"):
        table.estimator_lanes(doc, {"shared": 0}, {"xy": 0}, {})
