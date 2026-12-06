# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# TWO COLUMNS (GPU-gap round, lane cov-nf-b, 2026-12-01; replaces the coverage round's CPU-only note). Every survx
# body that writes a published word runs on the host cores and on the device from ONE source: the reads
# (survx/reads.mojo, one row per thread) and the AFT fit's row terms (survx/aft_body.mojo) over binary64 words
# (core/d64_words.mojo: the native double on the host, core/soft_f64.mojo in a kernel, so Metal needs no float64
# unit), run by the family's GPU image `_mojolearn_x_survx` (survx/survx_device.mojo); the Cox steps of the
# Fine-Gray and cause-specific fits are the survival family's Cox model on its GPU image; the Aalen-Johansen fit,
# the Fine-Gray rows and the AFT preparation and Newton schedule are survx word bodies on both columns too. After the
# last iteration the AFT P x P variance is the host finish of both columns. The verify lanes record both sides.
"""The survx family's entry (lane nf-survx, 2026-12-01): `x_survx_call(op, args, context)`, registered by
bindings/_mojolearn_x_survx_host.mojo. Every public survx operation of python/mojolearn/survx.py is one call here;
the operation word picks the door (Aalen-Johansen: bindings/survx_aj_door.mojo; Fine-Gray and cause-specific Cox:
bindings/survx_cr_door.mojo; the accelerated failure time models: bindings/survx_aft_door.mojo). No module state.
"""
from std.python import PythonObject
from std.python._cpython import PyObjectPtr
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.survx_aj_door import survx_aj_fit, survx_aj_at
from bindings.survx_cr_door import survx_fg_fit, survx_fg_predict, survx_cs_fit, survx_cs_predict
from bindings.survx_aft_door import survx_aft_fit, survx_aft_predict
from bindings.survx_run_door import survx_device, survx_image
from bindings.family_raw_attr_pack import family_raw_get
from bindings.family_common_unpack import family_type_name
from bindings.family_image_vendor_pack import family_image_vendor
from bindings.native_loaded_module_door import NativeModules
from bindings.py_error_raise import native_error_raise, ERR_ATTRIBUTE, ERR_IMPORT, ERR_NOT_IMPLEMENTED, ERR_PENDING, ERR_RUNTIME, ERR_TYPE

#: The operation words of `x_survx_call(op, args, context)`; bindings/mojolearn/_survx_door.py spells the same numbers.
comptime SURVX_OP_AJ_FIT = 0
comptime SURVX_OP_AJ_AT = 1
comptime SURVX_OP_FG_FIT = 2
comptime SURVX_OP_FG_PREDICT = 3
comptime SURVX_OP_CS_FIT = 4
comptime SURVX_OP_CS_PREDICT = 5
comptime SURVX_OP_AFT_FIT = 6
comptime SURVX_OP_AFT_PREDICT = 7
comptime SURVX_OP_VENDOR_USED = 8


def survx_python_error(var error: Error) -> PyObjectPtr:
    """The Python exception of a survx error: the class its text names, once without the prefix (ValueError for a
    text that names none); the mapping of the survival family's entry (bindings/survival_family_door.mojo)."""
    return native_error_raise(error, ERR_PENDING | ERR_TYPE | ERR_NOT_IMPLEMENTED | ERR_ATTRIBUTE | ERR_IMPORT | ERR_RUNTIME)


def survx_vendor_used(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`vendor_used()` of every survx estimator: args = (model,). The image the estimator's reads and fits run on,
    selected as each operation selects it (`survx_device` then `survx_image`; the Cox steps of the competing-risks
    fits take the survival family's image of the same device): "cpu" for the host column, else the GPU image's own
    vendor word (lane PYFIX-E, 2026-12-05). Metadata, no input."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var model = args[0]
    var who = "mojolearn." + family_type_name(model)
    var device = survx_device(family_raw_get(model, "device"), who, context, b)
    var image = survx_image(device, context, who, b)
    return family_image_vendor(image, "x_survx")


def survx_call(op: Int, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """The family's dispatch by operation word (a range of small integers: one compare per word before it)."""
    if op == SURVX_OP_AJ_FIT:
        return survx_aj_fit(args, context)
    if op == SURVX_OP_AJ_AT:
        return survx_aj_at(args, context)
    if op == SURVX_OP_FG_FIT:
        return survx_fg_fit(args, context)
    if op == SURVX_OP_FG_PREDICT:
        return survx_fg_predict(args, context)
    if op == SURVX_OP_CS_FIT:
        return survx_cs_fit(args, context)
    if op == SURVX_OP_CS_PREDICT:
        return survx_cs_predict(args, context)
    if op == SURVX_OP_AFT_FIT:
        return survx_aft_fit(args, context)
    if op == SURVX_OP_AFT_PREDICT:
        return survx_aft_predict(args, context)
    if op == SURVX_OP_VENDOR_USED:
        return survx_vendor_used(args, context)
    raise Error("RuntimeError: unknown native survx operation " + String(op))


def x_survx_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    """`x_survx_call(op, args, context)`: one public survx operation (UNPACK, RUN, PACK in the callee)."""
    try:
        var call = PythonObject(from_borrowed=args_ptr)
        var op = Int(py=call[0])
        var args = call[1]
        var context = call[2]
        classical_connect_numpy(context)
        var result = survx_call(op, args, context)
        return result.steal_data()
    except error:
        return survx_python_error(error^)
