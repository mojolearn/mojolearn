# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The causal family's entry (lane nf-causal, 2026-12-01): `x_causal_call(op, args, context)`, registered by
bindings/_mojolearn_x_causal_host.mojo. Every public operation of python/mojolearn/causal.py is one call here; the
operation word picks the door (propensity, trimming, overlap, IPW and the interval helper:
bindings/causal_ipw_door.mojo; the doubly robust learner: bindings/causal_dr_door.mojo; matching:
bindings/causal_match_door.mojo; the meta-learners and the uplift curves: bindings/causal_uplift_door.mojo).
No module state.
"""
from std.python import PythonObject
from std.python._cpython import PyObjectPtr
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.causal_ipw_door import (
    causal_propensity_fit, causal_propensity_predict, causal_trim, causal_overlap, causal_ipw_fit, causal_interval,
)
from bindings.causal_dr_door import causal_dr_fit, causal_dr_effect
from bindings.causal_match_door import causal_match
from bindings.causal_uplift_door import causal_meta_fit, causal_meta_effect, causal_uplift_curve, causal_uplift_score
from bindings.causal_unpack import causal_device, causal_image
from bindings.py_attr import py_attr
from bindings.family_common_unpack import family_type_name
from bindings.family_image_vendor_pack import family_image_vendor
from bindings.native_loaded_module_door import NativeModules
from bindings.py_error_raise import (
    native_error_raise_ctx, ERR_PENDING, ERR_TYPE, ERR_NOT_IMPLEMENTED, ERR_ATTRIBUTE, ERR_IMPORT, ERR_RUNTIME,
    ERR_NOT_FITTED_CTX,
)

#: The operation words of `x_causal_call(op, args, context)`; bindings/mojolearn/_causal_door.py spells the same
#: numbers.
comptime CAUSAL_OP_PROPENSITY_FIT = 0
comptime CAUSAL_OP_PROPENSITY_PREDICT = 1
comptime CAUSAL_OP_TRIM = 2
comptime CAUSAL_OP_OVERLAP = 3
comptime CAUSAL_OP_IPW_FIT = 4
comptime CAUSAL_OP_INTERVAL = 5
comptime CAUSAL_OP_DR_FIT = 6
comptime CAUSAL_OP_DR_EFFECT = 7
comptime CAUSAL_OP_MATCH = 8
comptime CAUSAL_OP_META_FIT = 9
comptime CAUSAL_OP_META_EFFECT = 10
comptime CAUSAL_OP_UPLIFT_CURVE = 11
comptime CAUSAL_OP_UPLIFT_SCORE = 12
comptime CAUSAL_OP_VENDOR_USED = 13


def causal_vendor_used(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`vendor_used()` of every causal estimator: args = (model,). The image the estimator's fit and effect calls run
    on, selected as each operation selects it (`causal_device` then `causal_image`): "cpu" for the host column, else
    the GPU image's own vendor word (lane PYFIX-E, 2026-12-05). Metadata, no input."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var model = args[0]
    var who = "mojolearn." + family_type_name(model)
    var device = causal_device(py_attr(model, "device"), who, context, b)
    var image = causal_image(device, context, who, b)
    return family_image_vendor(image, "x_causal")


def causal_call(op: Int, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """The family's dispatch by operation word (one compare per word before it)."""
    if op == CAUSAL_OP_PROPENSITY_FIT:
        return causal_propensity_fit(args, context)
    if op == CAUSAL_OP_PROPENSITY_PREDICT:
        return causal_propensity_predict(args, context)
    if op == CAUSAL_OP_TRIM:
        return causal_trim(args, context)
    if op == CAUSAL_OP_OVERLAP:
        return causal_overlap(args, context)
    if op == CAUSAL_OP_IPW_FIT:
        return causal_ipw_fit(args, context)
    if op == CAUSAL_OP_INTERVAL:
        return causal_interval(args, context)
    if op == CAUSAL_OP_DR_FIT:
        return causal_dr_fit(args, context)
    if op == CAUSAL_OP_DR_EFFECT:
        return causal_dr_effect(args, context)
    if op == CAUSAL_OP_MATCH:
        return causal_match(args, context)
    if op == CAUSAL_OP_META_FIT:
        return causal_meta_fit(args, context)
    if op == CAUSAL_OP_META_EFFECT:
        return causal_meta_effect(args, context)
    if op == CAUSAL_OP_UPLIFT_CURVE:
        return causal_uplift_curve(args, context)
    if op == CAUSAL_OP_UPLIFT_SCORE:
        return causal_uplift_score(args, context)
    if op == CAUSAL_OP_VENDOR_USED:
        return causal_vendor_used(args, context)
    raise Error("RuntimeError: unknown native causal operation " + String(op))


def x_causal_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    """`x_causal_call(op, args, context)`: one public causal operation (UNPACK, RUN, PACK in the callee)."""
    try:
        var call = PythonObject(from_borrowed=args_ptr)
        var op = Int(py=call[0])
        var args = call[1]
        var context = call[2]
        classical_connect_numpy(context)
        var result = causal_call(op, args, context)
        return result.steal_data()
    except error:
        # family_python_error's classes (bindings/family_python_error_pack.mojo), plus a `NotFittedError:` refusal
        # raised as the context's (item 2 of the call) `active_not_fitted_class` (lane tfix-c, 2026-12-05).
        return native_error_raise_ctx(error, ERR_PENDING | ERR_TYPE | ERR_NOT_IMPLEMENTED | ERR_ATTRIBUTE | ERR_IMPORT
                                      | ERR_RUNTIME | ERR_NOT_FITTED_CTX, args_ptr, 2)
