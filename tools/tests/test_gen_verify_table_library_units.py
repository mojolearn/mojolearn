# SPDX-License-Identifier: Apache-2.0
"""audit w60a-verify-units (2026-12-13): THE LIBRARY'S UNITS IN THE VERIFY INDEX (tools/ops/gen_verify_table.py
`library_units`, the index's "library" entry, read by core/core_verify.mojo `_unit_tables`): a verify `units`
selection may name any unit of tools/ops/capi_units.json; one with no verify table (a stack unit) selects no lane, a
name that is no unit is refused. Lane w591 (2026-12-21): the index is a data file beside the packaged models
(python_capi/mojolearn_capi/models/verify_index.rows, tools/ops/verify_data.py). Pure reads of the committed files;
no build, no core.

    python3 -m pytest -q tools/tests/test_gen_verify_table_library_units.py

The cases are independent: pytest-xdist splits them (`-n auto`) when it is installed.
"""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
OPS = ROOT / "tools" / "ops"
UNITS = OPS / "capi_units.json"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, OPS / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


VD = _load("verify_data")


def test_library_units_are_the_map_in_its_order():
    table = _load("gen_verify_table")
    doc = json.loads(UNITS.read_text())
    assert table.library_units() == [u["unit"] for u in doc["units"]]


def test_the_committed_index_holds_the_library_units():
    table = _load("gen_verify_table")
    assert VD.index()["library"] == table.library_units()


def test_every_verify_table_is_a_library_unit_and_stack_units_have_none():
    doc = json.loads(UNITS.read_text())
    ix = VD.index()
    tables, library = ix["tables"], ix["library"]
    assert set(tables) <= set(library)
    stack = [u["unit"] for u in doc["units"] if not u.get("families") and not u.get("function_rows")]
    assert stack, "the map holds no stack unit"
    for u in stack:
        assert u in library and u not in tables, u


def test_a_table_of_no_library_unit_is_refused():
    table = _load("gen_verify_table")
    with pytest.raises(table.TableError, match="of no unit of tools/ops/capi_units.json"):
        table.index_data(None, [], None, None, ["nosuchunit"], None, {}, 0, [])
