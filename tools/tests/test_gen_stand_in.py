# SPDX-License-Identifier: Apache-2.0
"""tools/ops/gen_stand_in.py: the stand-in library's generated part (words, tables, refusing exports)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))

import gen_stand_in  # noqa: E402


def test_the_inputs_are_valid():
    assert gen_stand_in.main(["--check"]) == 0


def test_every_header_function_is_exported_once(tmp_path):
    out = tmp_path / "stand_in_lib.mojo"
    assert gen_stand_in.main(["--out", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    headers = gen_stand_in.functions(gen_stand_in.header_text(gen_stand_in.HEADER))
    for name, _n in headers:
        assert text.count("def %s(" % name) == 1, name
    assert "# @stand-in-generated" not in text
    assert "comptime H_DTYPE_F64 = 1" in text and "def _stand_in_table_fill(mut t: _Table):" in text


def test_a_canned_field_must_fill_its_shape():
    rows = gen_stand_in.Rows(gen_stand_in.defines(gen_stand_in.HEADER))
    assert rows.field_bytes({"name": "x", "dtype": "F32", "shape": [2], "values": [1.5, -2.0]}).hex() == \
        "0000c03f000000c0"
    with pytest.raises(gen_stand_in.Problem):
        rows.field_bytes({"name": "x", "dtype": "F64", "shape": [3], "values": [1, 2]})
    with pytest.raises(gen_stand_in.Problem):
        rows.word("NO_SUCH_WORD")


def test_the_fixture_is_data_only():
    canned = json.loads(gen_stand_in.CANNED and Path(gen_stand_in.CANNED).read_text(encoding="utf-8"))
    assert {"words", "methods", "functions", "groups"} <= set(canned)
    assert all(f["path"].startswith("stub.") for f in canned["functions"])
