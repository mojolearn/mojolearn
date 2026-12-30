# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHICH NUMBERS OF A FITTED KERNEL THE FIT MOVED (lane w1106h, 2026-12-30): the rule parameter "#held kernel_" of a
Gaussian process' predict through its fit (autograd/rules_implicit_fit.mojo IMPLICIT_FITS, autograd/member_node.mojo
`member_rule_values`, read by autograd/member_rules_process.mojo).

The process' fit searches the logarithms of the kernel's FREE numbers inside their bounds (gaussian_process/
gp_optim_items.mojo: theta is clipped to the logarithms of the bounds, and the number that runs is exp(theta)). A number
whose bounds are "fixed" is no part of the search; one the search left ON a bound holds exactly exp(log(bound)) in
float32, the optimizer's own clip. Neither moves with the training data as the implicit function theorem says of a
number at a stationary point, and the text of the fitted kernel (autograd/member_kernel_text.mojo) tells neither apart
from a fitted one. This module writes, in that text's own shape, a CODE for every number instead of its value:

    0  free, strictly inside its bounds        1  on its lower bound        2  on its upper bound        3  fixed

so that the reader parses it with the same parser (autograd/member_rules_kernels.mojo `kernel_tree_of`) and has a tree
of the same shape whose numbers are the codes. The record is exact: a bound is told by the float32 number the
optimizer's clip writes, compared bit for bit, never by a tolerance; a number whose bounds the state does not tell as a
pair (one pair a dimension) is coded free, and the rule's guard then judges it as before.

Once per state (a rule's parameter), a few questions of the library an object. State: none. Unsafe memory operations:
none of its own (the callee's words are lent for one call, as autograd/member_kernel_text.mojo lends them)."""
from checks.numerics import ftz, identical_exp, identical_log
from core.fn_entry_kit import fn_lent
from core.member_dtypes import MEMBER_I64
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE
from core.result_store import result_at
from core.verify_c import verify_c_free, verify_c_param_value, verify_c_present, verify_c_result_free, verify_c_state_class
from autograd.member_kernel_text import kernel_children, kernel_numbers, _held

comptime KERNEL_FREE = 0
comptime KERNEL_ON_LOWER = 1
comptime KERNEL_ON_UPPER = 2
comptime KERNEL_FIXED = 3


def _clipped(bound: Float64) -> Float64:
    """The float32 number a kernel holds where the search left it on `bound`: exp(log(bound)), the optimizer's two
    steps (gaussian_process/gp_optim_items.mojo `theta`, `start`)."""
    return Float64(ftz(identical_exp(ftz(identical_log(Float32(bound))))))


def _codes(state: Int) raises -> String:
    """The kernel object `state` in the shape autograd/member_kernel_text.mojo `_object_text` writes, every number
    replaced by its code (module note); nothing for an object without a rule."""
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
        var fixed = keys[k] == "nu" or keys[k] == "exponent"  # (settings: never searched)
        var known = False
        var low = 0.0
        var high = 0.0
        if not fixed:
            var bounds = verify_c_param_value(state, keys[k] + "_bounds")
            if bounds.kind == SCHEMA_VALUE_TEXT:  # ("fixed")
                fixed = True
            elif len(bounds.numbers) == 2 and bounds.numbers[0] > 0.0 and bounds.numbers[1] > 0.0:
                known = True
                low = _clipped(bounds.numbers[0])
                high = _clipped(bounds.numbers[1])
        var count = max(len(value.numbers), 1)
        text += ", \"" + keys[k] + "\": " + ("[" if count > 1 else "")
        for i in range(count):  # small-loop(the length scales: one a column)
            var v = value.numbers[i] if len(value.numbers) > 0 else value.number
            var code = KERNEL_FREE
            if fixed:
                code = KERNEL_FIXED
            elif known and v == low:
                code = KERNEL_ON_LOWER
            elif known and v == high:
                code = KERNEL_ON_UPPER
            text += (", " if i > 0 else "") + String(code)
        if count > 1:
            text += "]"
    if name == "PairwiseKernel":
        text += ", \"metric\": \"" + verify_c_param_value(state, String("metric")).text + "\""
    for k in range(len(parts)):  # small-loop(the kernels inside: one or two)
        var inner = _held(state, parts[k])
        var one = _codes(inner) if inner != 0 else String("")
        if one.byte_length() == 0:
            return String("")
        text += ", \"" + parts[k] + "\": " + one
    return text + "}"


def member_kernel_held(state: Int) -> SchemaValue:
    """The codes of the fitted kernel (kernel_) of the Gaussian process `state`, as one text; an empty text where the
    state has none or it holds an object without a rule (the reader then takes every number as fitted)."""
    var text = String("")
    try:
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
        if handle != 0:
            try:
                text = _codes(handle)
            finally:
                verify_c_free(family, handle)
    except:
        text = String("")
    return SchemaValue(SCHEMA_VALUE_TEXT, 0.0, text^)
