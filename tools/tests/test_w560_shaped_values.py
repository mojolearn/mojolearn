# SPDX-License-Identifier: Apache-2.0
"""lane w560-array-params (2026-12-22): A SHAPED VALUE, an array keyword of its own shape (any rank) and element type,
in the three tools that write one: the verify table (tools/ops/gen_verify_table.py `keyword_values`, `shaped_value`,
`construct_value`, the packed form "shaped" and its Python read-back), the member / function case files
(tools/ops/conformance_cases.py `_shaped`) and the function case check (tools/ops/gen_function_schema.py
`_shaped_case_value`). Each test is one value worked by hand.

    python3 -m pytest -q tools/tests/test_w560_shaped_values.py

The cases are independent: pytest-xdist splits them (`-n auto`) when it is installed.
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


table = _load("gen_verify_table")


def test_a_three_dimensional_keyword_is_shaped():
    # ONE form (audit w560a): a float64 array of rank 3 is its plain nested list, as a vector and a matrix are
    out = table.keyword_values({"lam": [[[1.0]], [[47.5]]]}, "lane")
    assert out == [{"param": "lam", "kind": "shaped", "value": {"array": [[[1.0]], [[47.5]]]}}]
    flat, shape, dtype = table.shaped_value(out[0]["value"], "lane")
    assert (flat, shape, dtype) == ([1.0, 47.5], [2, 1, 1], table.DTYPE_CODES["F64"])


@pytest.mark.parametrize("value", [{"array": [[[1.0]], [[47.5]]]}, {"array": [1.0, 2.0], "dtype": "F64"}])
def test_a_wrapped_float64_array_is_refused(value):
    # the plain nested list is the float64 form: {"array": ...} only carries another element type, and the old matrix
    # wrapper {"array": rows} never reads a rank-3 list as rows of lists
    with pytest.raises(table.TableError):
        table.keyword_values({"lam": value}, "lane")


def test_the_member_generator_takes_the_same_form():
    gen = _load("gen_member_schema")
    lam = {"name": "lam", "type": "union", "value": "float|array"}
    del gen._PROBLEMS[:]
    out = gen._verify_values("RandomStream.poisson", {"lam": [[[1.0]], [[47.5]]]}, "lane", [lam])
    assert out == [{"param": "lam", "kind": "shaped", "value": {"array": [[[1.0]], [[47.5]]]}}]
    out = gen._verify_values("RandomStream.choice", {"lam": {"array": [10, 20], "dtype": "I32"}}, "lane", [lam])
    assert out == [{"param": "lam", "kind": "shaped", "value": {"array": [10, 20], "dtype": "I32"}}]
    assert gen._PROBLEMS == []
    assert gen._verify_values("RandomStream.poisson", {"lam": {"array": [1.0], "dtype": "F64"}}, "lane", [lam]) == []
    assert any("plain nested list" in x for x in gen._PROBLEMS)


def test_an_int32_vector_is_shaped_with_its_dtype():
    out = table.keyword_values({"a": {"array": [10, 20, 30], "dtype": "I32"}}, "lane")
    assert out[0]["kind"] == "shaped"
    form, value = table.construct_value(out[0], "lane")
    assert form == "v"
    assert value.startswith("_shaped_value(_f64([")
    assert "_i64([Int64(10), Int64(20), Int64(30)])" in value
    assert value.endswith("_shape([3]), %d)" % table.DTYPE_CODES["I32"])


def test_a_plain_matrix_keyword_keeps_its_array_form():
    out = table.keyword_values({"cov": {"array": [[4.0]]}}, "lane")
    assert out == [{"param": "cov", "kind": "array", "value": [[4.0]], "cols": 1}]
    # the plain list of equal rows is the same value, as an estimator lane's construct gives it (a make's construct_of
    # copies TrainedBpeVocabulary's merges)
    merges = [[116, 104, 256], [104, 101, 257]]
    out = table.keyword_values({"merges": merges}, "lane")
    assert out == [{"param": "merges", "kind": "array", "value": merges, "cols": 3}]
    gen = _load("gen_member_schema")
    param = {"name": "merges", "type": "ignored", "value": "list|array"}
    assert gen._verify_values("TrainedBpeVocabulary", {"merges": merges}, "lane", [param]) == out
    with pytest.raises(table.TableError):
        table.keyword_values({"merges": [[116, 104, 256], [104, 101]]}, "lane")


@pytest.mark.parametrize("value", [{"array": [[1.0], [2.0, 3.0]]}, {"array": [1.5], "dtype": "I32"},
                                   {"array": [1.0], "dtype": "F16"}])
def test_a_shaped_value_the_c_entry_cannot_take_is_refused(value):
    with pytest.raises(table.TableError):
        table.keyword_values({"x": dict(value, dtype=value.get("dtype", "F64"))}, "lane")


def test_the_case_check_reads_shape_and_dtype():
    fs = _load("gen_function_schema")

    class Gen:
        @staticmethod
        def _is_int(x):
            return isinstance(x, int) and not isinstance(x, bool)

    assert fs._shaped_case_value(Gen, {"kind": "numbers", "tuple": [1.0, 2.0], "shape": [2, 1, 1]})
    assert fs._shaped_case_value(Gen, {"kind": "integers", "integers": [1, 2, 3], "shape": [3], "dtype": "I32"})
    assert not fs._shaped_case_value(Gen, {"kind": "numbers", "tuple": [1.0, 2.0], "shape": [3]})
    assert not fs._shaped_case_value(Gen, {"kind": "numbers", "tuple": [1.0], "shape": [1], "dtype": "C64"})
