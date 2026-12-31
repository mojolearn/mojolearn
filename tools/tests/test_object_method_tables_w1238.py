# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE METHODS SEVERAL CLASSES OF A SCHEMA FILE HAVE ALIKE (lane w1238; tools/ops/function_schema_file.py `_object_methods`):
what a table and an object's words become, and what is refused. The sparse matrix types are the file that uses it."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))
import function_schema_file as schema_file  # noqa: E402

TABLE = {"built": [
    {"name": "add", "function": "array_add", "answers": "@own"},
    {"name": "tocsr", "function": "@to", "answers": "csr_array", "sets": [{"param": "format", "value": "@format"}]}]}


def _doc(methods):
    return {"objects": [{"name": "a", "methods": methods}, {"name": "b", "methods": [{"name": "own"}]}]}


def test_a_table_is_written_out_in_an_objects_words():
    found = []
    made = schema_file._object_methods(
        _doc({"table": "built", "as": {"@own": "a", "@to": "array_tocsr", "@format": "csr"}, "more": [{"name": "last"}]}), TABLE, found)
    assert found == []
    assert made[0]["methods"] == [
        {"name": "add", "function": "array_add", "answers": "a"},
        {"name": "tocsr", "function": "array_tocsr", "answers": "csr_array", "sets": [{"param": "format", "value": "csr"}]},
        {"name": "last"}]
    assert made[1]["methods"] == [{"name": "own"}]
    assert TABLE["built"][0]["answers"] == "@own"  # the table is not written in


@pytest.mark.parametrize("methods, said", [
    ({"table": "built", "as": {"@own": "a", "@to": "f"}}, 'says @format, which "as" does not'),
    ({"table": "built", "as": {"@own": "a"}, "without": ["tocsr", "none"]}, "without names no methods of the table: ['none']"),
    ({"table": "other"}, "methods is a list, or"),
    ([], "shared.methods built is used by no object")])
def test_what_is_refused(methods, said):
    found = []
    schema_file._object_methods(_doc(methods), TABLE, found)
    assert any(said in line for line in found), found


def test_the_sparse_matrix_types_expand():
    doc = json.loads((ROOT / "src/core/schema/functions/sparse_arrays.json").read_text(encoding="utf-8"))
    found = []
    made = schema_file.expand(doc, found)
    assert found == []
    assert len(made["objects"]) == 14
    functions = {f["name"] for f in made["functions"]}
    classes = {o["name"] for o in made["objects"]}
    for o in made["objects"]:
        for m in o["methods"]:
            assert m["function"] in functions, (o["name"], m)
            assert m.get("answers") is None or m["answers"] in classes, (o["name"], m)
