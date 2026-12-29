# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A DERIVATIVE RULE ASKS OF A STATE ONCE, BESIDE ITS PARAMETERS: a condition on a fitted attribute
(`member_all_over`), and A KERNEL OBJECT AS TEXT (lane w899, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md part (f), T-f2): the construction of
the kernel a state holds, as the JSON an estimator node takes ({"@make": "Sum", "k1": {"@make": "RBF", "length_scale": 1.0},
...}), read from the library as any caller reads it (get_params, core/verify_c.mojo). A derivative rule is built from it
(autograd/member_rules_kernels.mojo): the rule of a sum or a product is made of the rules inside.

CARE: once per state and parameter (autograd/member_node.mojo `member_rule_values` keeps it), a few reads an object. State:
none. Unsafe memory operations: none of its own (the callee's words are lent for one call, as every reader of
core/verify_c.mojo lends them)."""
from core.fn_entry_kit import fn_lent
from core.member_dtypes import MEMBER_F32, MEMBER_I64
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE
from core.result_store import result_at
from core.verify_c import (
    verify_c_free, verify_c_param_value, verify_c_present, verify_c_result_free, verify_c_state_class, _entry, _check,
    _c_text, VERIFY_C_GET_PARAM,
)
from core.column_forward import column_call9


def kernel_numbers(name: String) -> List[String]:
    """The numbers that make a kernel object, by its class."""
    if name == "RBF":
        return [String("length_scale")]
    if name == "Matern":
        return [String("length_scale"), String("nu")]
    if name == "RationalQuadratic":
        return [String("length_scale"), String("alpha")]
    if name == "ExpSineSquared":
        return [String("length_scale"), String("periodicity")]
    if name == "DotProduct":
        return [String("sigma_0")]
    if name == "TanimotoKernel" or name == "MinMaxKernel":
        return [String("variance")]
    if name == "ConstantKernel":
        return [String("constant_value")]
    if name == "WhiteKernel":
        return [String("noise_level")]
    if name == "PairwiseKernel":
        return [String("gamma")]
    if name == "Exponentiation":
        return [String("exponent")]
    return List[String]()


def kernel_children(name: String) -> List[String]:
    """The kernels a kernel object holds, by its class."""
    if name == "Sum" or name == "Product":
        return [String("k1"), String("k2")]
    if name == "Exponentiation":
        return [String("kernel")]
    return List[String]()


def _number_token(v: Float64) -> String:
    """A number as the JSON reader takes it (core/json_schema_value.mojo `json_number_value`)."""
    if v - v != 0.0:
        return String("Infinity") if v > 0.0 else String("NaN")
    return String(v)


def _held(state: Int, key: String) raises -> Int:
    """The object parameter `key` of the state holds (its owner's: not freed here), 0 for none."""
    var name = _c_text(key)
    var word = List[Int64](length=1, fill=Int64(0))
    _check(column_call9(_entry(VERIFY_C_GET_PARAM), state, Int(name.unsafe_ptr()), 0, 0, 0, 0, 0, 0,
                        Int(word.unsafe_ptr())))
    _ = len(name)  # read through its address during the call
    var held = Int(word[0])
    _ = len(word)  # written through its address above
    return held


def _object_text(state: Int) raises -> String:
    """The construction of the kernel object `state`; nothing for an object without a rule."""
    var name = verify_c_state_class(state)
    var parts = kernel_children(name)
    var keys = kernel_numbers(name)
    if len(parts) == 0 and len(keys) == 0:
        return String("")
    var text = String("{\"@make\": \"") + name + "\""
    for k in range(len(keys)):  # small-loop(a kernel's numbers: one or two)
        var value = verify_c_param_value(state, keys[k])
        if value.kind == SCHEMA_VALUE_TEXT or value.kind == SCHEMA_VALUE_NONE:
            return String("")
        text += ", \"" + keys[k] + "\": "
        if len(value.numbers) == 0:
            text += _number_token(value.number)
            continue
        text += "["
        for i in range(len(value.numbers)):  # small-loop(the length scales: one a column)
            text += (", " if i > 0 else "") + _number_token(value.numbers[i])
        text += "]"
    if name == "PairwiseKernel":
        if verify_c_param_value(state, String("pairwise_kernels_kwargs")).kind != SCHEMA_VALUE_NONE:
            return String("")
        text += ", \"metric\": \"" + verify_c_param_value(state, String("metric")).text + "\""
    for k in range(len(parts)):  # small-loop(the kernels inside: one or two)
        var held = _held(state, parts[k])
        var one = _object_text(held) if held != 0 else String("")
        if one.byte_length() == 0:
            return String("")
        text += ", \"" + parts[k] + "\": " + one
    return text + "}"


def member_all_over(state: Int, words: String) -> SchemaValue:
    """Whether every value of a fitted attribute is above a limit, 1 or 0: `words` is "limit name" (a rule's "#over limit
    name", autograd/member_rules.mojo). 0 where the state has no such numbers. It answers one of two numbers, not the
    values, so states that differ in them share a rule's binding. Once per state, over the attribute's own values (one a
    column or a component)."""
    var over = False
    try:
        var cut = words.find(" ")
        var limit = atof(String(words[byte=:cut]))
        var shown = verify_c_present(state, String(words[byte=cut + 1:]))
        try:
            var kept = result_at(shown)
            for i in range(len(kept[].arrays)):  # small-loop(the attribute's fields: one)
                ref field = kept[].arrays[i]
                if field.name.startswith("@") or field.dtype != MEMBER_F32 or field.count() < 1:
                    continue
                over = True
                for v in fn_lent[DType.float32](Int(field.data.unsafe_ptr()), field.count()):  # admission: once a state
                    if not (Float64(v) > limit):
                        over = False
        finally:
            verify_c_result_free(shown)
    except:
        over = False
    return SchemaValue(SCHEMA_VALUE_INT, 1.0 if over else 0.0, Int64(1 if over else 0), String(""))


def member_kernel_list_text(state: Int, key: String) raises -> String:
    """The constructions of the kernels a CompoundKernel holds (lane w1097), a JSON list in their order; nothing where one of
    them has no rule. The attribute of the name answers each as a new state of the library, all freed here. Once per state."""
    var shown = verify_c_present(state, key)
    var handles = List[Int]()
    var families = List[Int]()
    try:
        var kept = result_at(shown)
        for i in range(len(kept[].arrays)):  # small-loop(the attribute's fields: the states, their families and the marks)
            ref field = kept[].arrays[i]
            if field.dtype != MEMBER_I64 or field.count() < 1 or field.name.startswith("@"):
                continue
            var words = fn_lent[DType.int64](Int(field.data.unsafe_ptr()), field.count())
            for k in range(field.count()):  # small-loop(the compound's kernels)
                if field.name == "family":
                    families.append(Int(words[k]))
                else:
                    handles.append(Int(words[k]))
    finally:
        verify_c_result_free(shown)
    var text = String("[")
    var whole = len(handles) > 0 and len(handles) == len(families)
    try:
        for k in range(len(handles)):  # small-loop(as above)
            var one = _object_text(handles[k]) if whole else String("")
            if one.byte_length() == 0:
                whole = False
            text += (", " if k > 0 else "") + one
    finally:
        for k in range(min(len(handles), len(families))):  # small-loop(as above)
            verify_c_free(families[k], handles[k])
    return text + "]" if whole else String("")


def member_kernel_text(state: Int, key: String) raises -> String:
    """The construction of the kernel object that parameter `key` of a state holds; of a fitted Gaussian process, whose fit
    moves its kernel, the fitted one (kernel_, a new state of the library, freed here)."""
    if not verify_c_state_class(state).startswith("GaussianProcess"):
        var held = _held(state, key)
        return _object_text(held) if held != 0 else String("")
    var shown = verify_c_present(state, String("kernel_"))
    var kept = result_at(shown)
    var handle = 0
    var family = 0
    for i in range(len(kept[].arrays)):  # small-loop(the attribute's fields: the state, its family and the marks)
        ref field = kept[].arrays[i]
        if field.dtype != MEMBER_I64 or field.count() < 1 or field.name.startswith("@"):
            continue
        var word = Int(fn_lent[DType.int64](Int(field.data.unsafe_ptr()), 1)[0])
        if field.name == "family":
            family = word
        else:
            handle = word
    verify_c_result_free(shown)
    if handle == 0:
        return String("")
    var text = String("")
    try:
        text = _object_text(handle)
    finally:
        verify_c_free(family, handle)
    return text^
