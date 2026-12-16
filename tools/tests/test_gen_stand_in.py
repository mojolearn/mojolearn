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


def test_the_export_shells_are_generated(tmp_path):
    """A _raising_ body gets its try shell, a shells.json name its forward or constant; one answered twice refused."""
    headers = [("mojolearn_a", 2), ("mojolearn_b", 1), ("mojolearn_c", 0)]
    shells = {"forward": {"mojolearn_b": "core_b"}, "constant": {"mojolearn_c": "7"}}
    lines = "\n".join(gen_stand_in.shell_lines(headers, {"mojolearn_a"}, shells))
    assert "def mojolearn_a(a0: Int, a1: Int) abi(\"C\") -> Int:\n    try:\n        return _raising_mojolearn_a(a0, a1)" \
        in lines
    assert "def mojolearn_b(a0: Int) abi(\"C\") -> Int:\n    return core_b(a0)" in lines
    assert "def mojolearn_c() abi(\"C\") -> Int:\n    return 7" in lines
    engine = Path(gen_stand_in.ENGINE).read_text(encoding="utf-8")
    twice = tmp_path / "shells.json"
    twice.write_text(json.dumps({"forward": {"mojolearn_core_column": "x"}}), encoding="utf-8")
    assert "def mojolearn_core_column(" in engine
    with pytest.raises(gen_stand_in.Problem):
        gen_stand_in.build(gen_stand_in.HEADER, gen_stand_in.ENGINE, gen_stand_in.CANNED, gen_stand_in.EXPECTED,
                           str(twice))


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
    # a canned function is the stub's own or a schema function the schema answer does not cover (ops.gradcheck,
    # optimize.linprog), never one it does
    expected = json.loads(Path(gen_stand_in.EXPECTED).read_text(encoding="utf-8"))
    answered = {a["path"] for a in expected["answers"]}
    schema = {f["path"] for f in json.loads((ROOT / "src" / "capi" / "mojolearn_api.json").read_text(
        encoding="utf-8"))["functions"]}
    for f in canned["functions"]:
        assert f["path"].startswith("stub.") or (f["path"] in schema and f["path"] not in answered), f["path"]


def test_a_canned_function_the_schema_answers_is_refused(tmp_path):
    canned = json.loads(Path(gen_stand_in.CANNED).read_text(encoding="utf-8"))
    expected = json.loads(Path(gen_stand_in.EXPECTED).read_text(encoding="utf-8"))
    canned["functions"].append({"path": expected["answers"][0]["path"], "answer": "canned", "outputs": []})
    twice = tmp_path / "canned.json"
    twice.write_text(json.dumps(canned), encoding="utf-8")
    with pytest.raises(gen_stand_in.Problem, match="schema answer covers"):
        gen_stand_in.build(gen_stand_in.HEADER, gen_stand_in.ENGINE, str(twice), gen_stand_in.EXPECTED)


def test_a_class_method_answer_word_is_one_the_engine_has():
    rows = gen_stand_in.Rows(gen_stand_in.defines(gen_stand_in.HEADER))
    base = {"words": {}, "functions": [], "groups": {}}
    ok = dict(base, methods=[{"name": "tensor", "class": "Session", "op": "MOJOLEARN_OP_PREDICT", "query": 3002,
                              "output": "MOJOLEARN_OUTPUT_RESULT", "answer": "tensor"}])
    lines = gen_stand_in.table_rows(rows, ok, {"answers": []})
    assert any(line.startswith("    t.method(\"tensor\",") and "\"Session\", \"tensor\", 0.0)" in line for line in lines)
    for bad in ({"answer": "compute", "class": "Session"}, {"answer": "mint"}):
        wrong = dict(base, methods=[dict(ok["methods"][0], **bad)])
        if "class" not in bad:
            del wrong["methods"][0]["class"]
        with pytest.raises(gen_stand_in.Problem):
            gen_stand_in.table_rows(rows, wrong, {"answers": []})
