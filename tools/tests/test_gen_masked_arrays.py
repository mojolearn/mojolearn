# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""An array argument that is the MASK of another one (the schema's "mask_of", scipy.stats.mstats: tools/ops/adapter_templates/
plan.py `array_masks`) and an answer whose mask is another output ("python_masked"): every language takes and answers both by
name; a language whose own arrays can say which values are missing also takes such an array alone (Python a
numpy.ma.MaskedArray, R an NA, Julia a missing), and Python answers one. Two small functions by hand; no build, no core.

    python3 -m pytest -q tools/tests/test_gen_masked_arrays.py
"""
import ast
import sys
from pathlib import Path

import numpy
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from adapter_templates import julia_template, plan, python_template, r_template  # noqa: E402
import manifest_facts  # noqa: E402


def masked(several=False):
    """stats.trim(a, *, a_mask), or stats.trim(*args, masks): the values that are not masked, and which are none."""
    a, mask = ("args", "masks") if several else ("a", "a_mask")
    more = {"list": True} if several else {}
    f = {"path": "stats.trim", "module": "stats", "name": "trim", "doc": "A trim.", "c_pending": None,
         "signature": [{"name": a, "array": True, "keyword_only": False}, {"name": mask, "array": True, "keyword_only": True}],
         "arrays": [dict({"name": a, "dtypes": ["F32"], "shape": "[...]", "optional": False}, **more),
                    dict({"name": mask, "dtypes": ["F32"], "shape": "[...]", "optional": True, "mask_of": a}, **more)],
         "params": [], "python_masked": {"result": "mask"},
         "outputs": [{"name": "result", "kind": "data", "dtype": "F32", "shape": "[...]"},
                     {"name": "mask", "kind": "data", "dtype": "U8", "shape": "[...]"}]}
    return manifest_facts.with_facts({"schema_hash": 7, "abi_version": 17, "package_version": "0", "estimators": [],
                                      "functions": [f], "constants": []})


def function_of(language, several=False):
    return plan.language_plans(language, masked(several))["functions"][0]


def test_the_plan_names_the_array_a_mask_is_of():
    assert plan.array_masks(function_of("python")) == {"a": "a_mask"}
    assert plan.array_masks({"arrays": [{"name": "a"}]}) == {}


@pytest.mark.parametrize("several, want", [
    (False, {"a": "_unmasked(a)", "a_mask": "_mask_given(a, a_mask, 'a_mask')"}),
    (True, {"args": "_unmasked(args)", "masks": "_mask_given(args, masks, 'masks')"}),
])
def test_python_splits_a_masked_array_and_joins_the_answer(several, want):
    f = function_of("python", several)
    _args, arrays, _values = python_template.function_signature(f)
    assert dict(arrays) == want
    assert "python_masked" in python_template.FUNCTION_FORMS  # (the slot's words: _runtime.py `_function_call` joins by them)


def test_r_takes_na_as_the_mask():
    text = "\n".join(r_template.function_text(function_of("r")))
    assert 'list(a = a, a_mask = .ml_mask_given(a, a_mask, "a_mask"))' in text
    runtime = (ROOT / "r/mojolearn/R/model.R").read_text(encoding="utf-8")
    assert ".ml_mask_given <- function(x, mask, name) {" in runtime


def test_julia_takes_missing_as_the_mask():
    assert julia_template.given_arrays(function_of("julia")) == (
        '(a = Mojolearn._unmasked(a), a_mask = Mojolearn._mask_given(a, a_mask, "a_mask"))')
    assert julia_template.given_arrays(function_of("julia", True)) == (
        '(args = Mojolearn._unmasked_each(args), masks = Mojolearn._masks_given(args, masks, "masks"))')
    runtime = (ROOT / "julia/Mojolearn.jl/src/runtime.jl").read_text(encoding="utf-8")
    for name in ("_unmasked(x)", "_mask_given(x, mask, name::String)", "_unmasked_each(xs)", "_masks_given(xs, masks, name::String)"):
        assert name in runtime, name


def test_a_function_without_a_mask_is_called_as_it_was():
    f = function_of("julia")
    f = dict(f, arrays=f["arrays"][:1], signature_arrays=f["signature_arrays"][:1])
    assert julia_template.given_arrays(f) == "(a = a,)"


def test_the_python_runtime_s_split_and_join():
    # (the runtime's own functions, taken out of the file: the module needs the library)
    text = (ROOT / "python_capi/mojolearn_capi/_runtime.py").read_text(encoding="utf-8")
    wanted = {"_is_masked", "_unmasked", "_mask_given", "_as_masked"}
    nodes = [n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    names = {"_np": numpy, "_type_error": TypeError}
    exec(compile(ast.Module(nodes, []), "_runtime.py", "exec"), names)  # noqa: S102
    x = numpy.ma.MaskedArray([1.0, 2.0, 3.0], mask=[False, True, False])
    assert names["_unmasked"](x).tolist() == [1.0, 2.0, 3.0] and type(names["_unmasked"](x)) is numpy.ndarray
    assert names["_mask_given"](x, None, "a_mask").tolist() == [False, True, False]
    assert names["_mask_given"]([1.0], None, "a_mask") is None and names["_mask_given"]([1.0], [1], "a_mask") == [1]
    with pytest.raises(TypeError, match="a_mask is given twice"):
        names["_mask_given"](x, [0, 0, 0], "a_mask")
    assert [m.tolist() for m in names["_mask_given"]((x, [4.0]), None, "masks")] == [[False, True, False], [False]]
    made = names["_as_masked"](numpy.array([5.0, 6.0]), numpy.array([0, 1], numpy.uint8))
    assert made.mask.tolist() == [False, True] and made.tolist() == [5.0, None]
    assert names["_as_masked"](numpy.array([5.0]), numpy.array([0], numpy.uint8)).mask is numpy.ma.nomask


def test_one_number_is_both_limits_and_none_is_neither():
    # (audit w1241a: "alone": "each" on two values, mstats' limits)
    text = (ROOT / "python_capi/mojolearn_capi/_runtime.py").read_text(encoding="utf-8")
    node = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == "_end_of")
    names = {}
    exec(compile(ast.Module([node], []), "_runtime.py", "exec"), names)  # noqa: S102
    given = object()
    assert [names["_end_of"](0.1, k, given) for k in (0, 1)] == [0.1, 0.1]
    assert [names["_end_of"](None, k, given) for k in (0, 1)] == [None, None]
    assert [names["_end_of"]((), k, given) for k in (0, 1)] == [given, given]
    assert [names["_end_of"]((None, 3), k, given) for k in (0, 1)] == [None, 3]


def test_a_value_that_may_be_an_array_has_a_mask_too():
    # (audit w1241a: mstats.kstest's data2, a distribution's name or a second sample)
    f = function_of("python")
    f["arrays"] = [dict(a, mask_of="b") if a.get("mask_of") else a for a in f["arrays"]]
    f["params"] = [{"name": "b", "required": True, "value": "str|array"}]
    f["signature"].insert(1, {"name": "b", "array": False, "keyword_only": False})
    _args, arrays, values = python_template.function_signature(f)
    assert dict(arrays)["a_mask"] == "_mask_given(b, a_mask, 'a_mask')" and values == [("b", "_unmasked(b)", "_REQUIRED")]
