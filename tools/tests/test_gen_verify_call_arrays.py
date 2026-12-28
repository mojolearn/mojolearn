# SPDX-License-Identifier: Apache-2.0
"""THE ARRAYS OF A VERIFY TEST'S CALLS (lane w1081, 2026-12-28): the two generators hold one rule of their forms
(tools/ops/gen_member_schema.py `call_array_refusal`), a bfloat16 array is its raw 16-bit words, and an array of no form
is refused in words that name the test, never by a KeyError. Every expectation is worked by hand.

    python3 -m pytest -q tools/tests/test_gen_verify_call_arrays.py

The cases are independent: pytest-xdist splits them (`-n auto`) when it is installed.
"""
import importlib.util
from pathlib import Path

import pytest

OPS = Path(__file__).resolve().parents[2] / "tools" / "ops"


def _load(name):
    spec = importlib.util.spec_from_file_location(name + "_call_arrays", OPS / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gen = _load("gen_member_schema")
T = _load("gen_verify_table")

OPTIMIZER = {"name": "Opt", "params": [], "methods": [
    {"name": "step", "op": "PREDICT", "inputs": [], "params": [], "arrays": [{"name": "params"}], "outputs": []}]}
KEYED = {"key": "params", "dtype": "BF16", "shape": [1, 2], "data": [16256, 14976]}
LIGHT = {"name": "params", "dtype": "BF16", "shape": [1, 2], "values": [16256, 14976]}


def _calls(array):
    return [{"method": "step", "digest": True, "arrays": [array]}]


def _problems(array):
    del gen._PROBLEMS[:]
    gen._verify_calls(OPTIMIZER, _calls(array), 0, "test t", by_class={"Opt": OPTIMIZER})
    found = list(gen._PROBLEMS)
    del gen._PROBLEMS[:]
    return found


@pytest.mark.parametrize("array", [KEYED, LIGHT])
def test_a_bfloat16_array_is_its_words(array):
    # 1.0 is 0x3F80 = 16256 and 2^-10 is 0x3A80 = 14976, little-endian; MOJOLEARN_DTYPE_BF16 is 7
    assert _problems(array) == []
    lines, digest, _named = T.calls_lines(_calls(array), "shared", "test t", 0)
    stated = [x for x in lines if ".arrays.append(" in x]
    assert digest == 0 and len(stated) == 1
    assert 'VerifyArray(String("params"), 7, _shape([Int64(1), Int64(2)]), verify_hex_bytes(String("803f803a")))' \
        in stated[0]


@pytest.mark.parametrize("array, words", [
    ({"name": "params", "dtype": "BF16", "shape": [1, 1], "data": [16256]}, 'one with "data" says "key"'),
    ({"name": "params", "dtype": "F32", "shape": [1, 1]}, 'given by "name"'),
    (dict(LIGHT, device=True), 'given by "name"'),  # (a word the light form would have dropped)
    ({"name": "params", "absent": True}, 'given by "name"'),
    ({"dtype": "F32", "shape": [1], "data": [1.0]}, 'given by "name"'),
    ({"key": "params", "dtype": "F32", "shape": [1], "values": [1.0]}, 'given by "key"'),
    ({"key": "params", "dtype": "F32", "data": [1.0]}, 'given by "key"'),
    ({"key": "params", "shape": [1], "data": [1.0]}, 'given by "key"'),
    ([1.0], "is an object")])
def test_an_array_of_no_form_is_refused_by_both_generators(array, words):
    found = _problems(array)
    assert len(found) == 1 and found[0].startswith("test t calls[0]: ") and words in found[0], found
    with pytest.raises(T.TableError) as refused:
        T.calls_lines(_calls(array), "shared", "test t", 0)
    assert str(refused.value).startswith("test t call 0: ") and words in str(refused.value)


@pytest.mark.parametrize("array", [
    {"key": "params", "dtype": "F32", "rows": 2, "cols": 0, "data": [1.0, 2.0]},
    {"key": "params", "dtype": "F32", "shape": [2, 2], "gen": "ramp"},
    {"key": "params", "dtype": "F32", "shape": [1], "bits": [2143289344]},
    {"name": "params", "shape": [2, 2], "fill": "ramp"}, {"key": "params", "absent": True}])
def test_the_other_forms_are_served_as_before(array):
    assert _problems(array) == []
    lines, _digest, _named = T.calls_lines(_calls(array), "shared", "test t", 0)
    assert sum(".arrays.append(" in x for x in lines) == 1


@pytest.mark.parametrize("dtype, number, words", [
    ("BF16", 1.0, "raw 16-bit words"), ("BF16", 65536, "no BF16"), ("U8", -1, "no U8"), ("F32", None, "no F32")])
def test_a_number_its_dtype_does_not_hold_is_refused(dtype, number, words):
    with pytest.raises(T.TableError, match=words):
        T.array_bytes({"key": "params", "dtype": dtype, "shape": [1], "data": [number]}, "test t")


@pytest.mark.parametrize("value", [{"key": "lr"}, {"kind": "int", "integer": 1}, {"key": "lr", "kind": "tree"}])
def test_a_value_without_its_key_kind_or_tree_is_refused(value):
    with pytest.raises(T.TableError, match="a case value is"):
        T.function_value_lines(value, "test t")
