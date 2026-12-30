# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHICH NUMBERS OF A FITTED KERNEL THE FIT MOVED (lane w1106h, 2026-12-30; audit w1106l): the rule parameter "#held
kernel_" of a Gaussian process' predict through its fit (kernel_methods/rule_rows_kernels.mojo KERNEL_FITS,
autograd/member_node.mojo `member_rule_values`, read by kernel_methods/rules_process.mojo).

The process' fit searches the logarithms of the kernel's FREE numbers inside their bounds (gaussian_process/
gp_optim_items.mojo). A number whose bounds are "fixed" is no part of the search, and one the search left ON a bound
does not move with the training data as the implicit function theorem says of a number at a stationary point; the text of
the fitted kernel (kernel_methods/kernel_text.mojo) tells neither apart from a fitted one. This module writes, in that
text's own shape, a CODE for every number instead of its value:

    0  free, strictly inside its bounds        1  on its lower bound        2  on its upper bound        3  fixed

so that the reader parses it with the same parser (kernel_methods/rules_kernels.mojo `kernel_tree_of`) and has a tree
of the same shape whose numbers are the codes. The record is THE SEARCH'S OWN: the fitted attribute theta_at_bounds_ (one
code an entry of theta: gaussian_process/gp_optim_items.mojo `gp_opt_side`), dealt out to the kernel's free numbers in
theta's order (kernel_text.mojo `_object_text`: a pair's first kernel, then its second; a RationalQuadratic's alpha before
its length_scale). A state that tells no such record, or one of another length, has every searched number coded free, and
the rule's guard then judges them.

Once per state (a rule's parameter), a few questions of the library an object. State: none. Unsafe memory operations:
none of its own (the callee's words are lent for one call, as kernel_methods/kernel_text.mojo lends them)."""
from core.fn_entry_kit import fn_lent
from core.member_dtypes import MEMBER_I32, MEMBER_I64
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE
from core.result_store import result_at
from core.verify_c import verify_c_free, verify_c_param_value, verify_c_present, verify_c_result_free, verify_c_state_class
from kernel_methods.kernel_text import kernel_children, kernel_numbers, _held

comptime KERNEL_FREE = 0
comptime KERNEL_ON_LOWER = 1
comptime KERNEL_ON_UPPER = 2
comptime KERNEL_FIXED = 3


def _sides(state: Int) -> List[Int]:
    """The search's record of the Gaussian process `state` (theta_at_bounds_), one code an entry of theta; none where the
    state tells none (no search ran)."""
    var found = List[Int]()
    try:
        var shown = verify_c_present(state, String("theta_at_bounds_"))
        try:
            var kept = result_at(shown)
            for i in range(len(kept[].arrays)):  # small-loop(the attribute's fields: one)
                ref field = kept[].arrays[i]
                if field.name.startswith("@") or field.dtype != MEMBER_I32 or field.count() < 1:
                    continue
                for v in fn_lent[DType.int32](Int(field.data.unsafe_ptr()), field.count()):  # admission: once a state
                    found.append(Int(v))
        finally:
            verify_c_result_free(shown)
    except:
        found.clear()
    return found^


def _codes(state: Int, sides: List[Int], mut dealt: Int) raises -> String:
    """The kernel object `state` in the shape kernel_methods/kernel_text.mojo `_object_text` writes, every number
    replaced by its code (module note); nothing for an object without a rule. `dealt`: how many entries of `sides` the
    kernels before this one took."""
    var name = verify_c_state_class(state)
    var parts = kernel_children(name)
    var keys = kernel_numbers(name)
    if len(parts) == 0 and len(keys) == 0:
        return String("")
    var counts = List[Int]()
    var first = List[Int]()  # the first entry of each number in the search's theta, -1 for one it did not search
    for k in range(len(keys)):  # small-loop(a kernel's numbers: one or two)
        var value = verify_c_param_value(state, keys[k])
        if value.kind == SCHEMA_VALUE_TEXT or value.kind == SCHEMA_VALUE_NONE:
            return String("")
        counts.append(max(len(value.numbers), 1))
        first.append(-1)
    for j in range(len(keys)):  # small-loop(as above, in theta's order)
        var k = len(keys) - 1 - j if name == "RationalQuadratic" else j
        if keys[k] == "nu" or keys[k] == "exponent":  # (settings: never searched)
            continue
        if verify_c_param_value(state, keys[k] + "_bounds").kind != SCHEMA_VALUE_TEXT:  # (a text: "fixed")
            first[k] = dealt
            dealt += counts[k]
    var text = String("{\"@make\": \"") + name + "\""
    for k in range(len(keys)):  # small-loop(as above)
        text += ", \"" + keys[k] + "\": " + ("[" if counts[k] > 1 else "")
        for i in range(counts[k]):  # small-loop(the length scales: one a column)
            var code = KERNEL_FIXED
            if first[k] >= 0:
                code = sides[first[k] + i] if first[k] + i < len(sides) else KERNEL_FREE
            text += (", " if i > 0 else "") + String(code)
        if counts[k] > 1:
            text += "]"
    if name == "PairwiseKernel":
        text += ", \"metric\": \"" + verify_c_param_value(state, String("metric")).text + "\""
    for k in range(len(parts)):  # small-loop(the kernels inside: one or two)
        var inner = _held(state, parts[k])
        var one = _codes(inner, sides, dealt) if inner != 0 else String("")
        if one.byte_length() == 0:
            return String("")
        text += ", \"" + parts[k] + "\": " + one
    return text + "}"


def member_kernel_held(state: Int) -> SchemaValue:
    """The codes of the fitted kernel (kernel_) of the Gaussian process `state`, as one text; an empty text where the
    state has none or it holds an object without a rule (the reader then takes every number as fitted)."""
    var text = String("")
    try:
        var sides = _sides(state)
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
                var dealt = 0
                text = _codes(handle, sides, dealt)
                if len(sides) > 0 and dealt != len(sides):
                    # (a record of another kernel: every searched number free)
                    var none = List[Int]()
                    dealt = 0
                    text = _codes(handle, none, dealt)
            finally:
                verify_c_free(family, handle)
    except:
        text = String("")
    return SchemaValue(SCHEMA_VALUE_TEXT, 0.0, text^)
