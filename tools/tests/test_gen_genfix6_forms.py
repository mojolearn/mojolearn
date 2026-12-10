# SPDX-License-Identifier: Apache-2.0
"""genfix6 (lane driver-gaps W-DG4 / W-DG7): the generator forms the driver-gaps wiring needs. Pure functions of
their inputs; no build, no core.

  - tools/ops/gen_verify_table.py `fixture_array`: {"from", "shape"} lays the fixture column out in a shape, repeated
    whole along the leading axis (Sequential.train_steps' stacked batches); a count that is not a whole multiple is
    refused.
  - tools/ops/gen_verify_table.py `calls_lines`: {"key", "absent": true} is an optional array the call does not give
    (dtype -1, as core/core_verify.mojo `_run_method` reads it); any other key with it is refused.
  - tools/ops/gen_member_schema.py `check_constant`: a CORE-FIRST constant's "python" is exactly its public path.

    python3 -m pytest -q tools/tests/test_gen_genfix6_forms.py

The cases are independent: pytest-xdist splits them (`-n auto`) when it is installed.
"""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
OPS = ROOT / "tools" / "ops"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, OPS / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _table_with_fixture():
    table = _load("gen_verify_table")
    table._FIXTURES["unit"] = {"rows": 2, "cols": 3, "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "y": [0.5, 1.5],
                               "y_codes": [0, 1]}
    return table


def test_fixture_in_a_shape_repeats_the_column():
    table = _table_with_fixture()
    a = table.fixture_array({"key": "X", "from": "x", "shape": [2, 2, 3]}, "unit", "t")
    assert a["shape"] == [2, 2, 3]
    assert a["data"] == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0] * 2
    raw, shape = table.array_bytes(a, "t")
    assert shape == [2, 2, 3] and len(raw) == 12 * 4
    y = table.fixture_array({"key": "y", "from": "y", "shape": [2, 1]}, "unit", "t")
    assert y["shape"] == [2, 1] and y["data"] == [0.5, 1.5]


def test_fixture_shape_not_a_multiple_is_refused():
    table = _table_with_fixture()
    with pytest.raises(table.TableError):
        table.fixture_array({"key": "X", "from": "x", "shape": [4, 2]}, "unit", "t")


def test_absent_array_line():
    table = _table_with_fixture()
    lines, _digest, _named = table.calls_lines(
        [{"method": "fit", "arrays": [{"key": "targets", "absent": True}], "digest": True}], "unit", "t", 0)
    assert any("VerifyArray(String(\"targets\"), -1, List[Int64]()" in line for line in lines)
    with pytest.raises(table.TableError):
        table.calls_lines([{"method": "fit", "arrays": [{"key": "targets", "absent": True, "shape": [1]}],
                            "digest": True}], "unit", "t", 0)


def test_core_first_constant_path():
    # lane legacy-py (2026-12-10): a constant's public path is its module + name; the provenance "python" key (the
    # CORE-FIRST form's public path, genfix6 W-DG4) is retired and refused as an unknown key
    gen = _load("gen_member_schema")
    found = []
    gen.problem = lambda where, text: found.append(text)
    ok = gen.check_constant({"module": "cross_vendor", "name": "PROTOCOL_V2", "doc": "d", "value": "v",
                             "note": "core"}, "t")
    assert ok and not found
    gen.check_constant({"module": "cross_vendor", "name": "PROTOCOL_V2", "python": "mojolearn.cross_vendor.PROTOCOL_V2",
                        "doc": "d", "value": "v", "note": "core"}, "t")
    assert any("unknown key 'python'" in x for x in found), found


def test_the_schema_holds_the_driver_gaps_lanes():
    lanes = {x["lane"]: x for x in json.loads((ROOT / "src" / "core" / "schema" / "verify_lanes.json").read_text())["lanes"]}
    for name in ("Sequential.grad_scaler", "distributed.sequential_steps", "distributed.sequential_step_pair",
                 "distributed.program_array", "distributed.program_array_period", "distributed.session_two_output"):
        assert name in lanes, name
    assert lanes["distributed.sequential_steps"]["same_as"] == "distributed.sequential_step_pair"
    assert lanes["distributed.program_array_period"]["same_as"] == "distributed.program_array"
