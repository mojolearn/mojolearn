# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The sequential-models family's entry (lane nf-particle-hmm, 2026-12-01): `x_seqmc_call(op, args, context)`,
registered by bindings/_mojolearn_x_seqmc_host.mojo. Every public operation of python/mojolearn/_seqmc_*.py is one
call here; the operation word picks the door (the hidden Markov models: bindings/seqmc_hmm_door.mojo; the particle
filters: bindings/seqmc_pf_door.mojo). No module state.
"""
from std.python import PythonObject
from std.python._cpython import PyObjectPtr
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.py_balanced import py_call, py_contains, py_setattr, py_setitem
from bindings.native_loaded_module_door import NativeModules
from bindings.family_raw_attr_pack import family_raw_get
from bindings.seqmc_hmm_door import seqmc_hmm_fit, seqmc_hmm_infer
from bindings.seqmc_pf_door import seqmc_pf_filter
from bindings.seqmc_unpack import seq_device, seq_image
from bindings.family_common_unpack import family_type_name
from bindings.family_image_vendor_pack import family_image_vendor
from bindings.py_error_raise import (
    native_error_raise_ctx, ERR_PENDING, ERR_TYPE, ERR_NOT_IMPLEMENTED, ERR_ATTRIBUTE, ERR_IMPORT, ERR_RUNTIME,
    ERR_NOT_FITTED_CTX,
)

#: The operation words of `x_seqmc_call(op, args, context)`; bindings/mojolearn/_seqmc_door.py spells the same numbers.
comptime SEQ_OP_HMM_FIT = 0
comptime SEQ_OP_HMM_INFER = 1
comptime SEQ_OP_PF_FILTER = 2
comptime SEQ_OP_GET_PARAMS = 3
comptime SEQ_OP_SET_PARAMS = 4
comptime SEQ_OP_VENDOR_USED = 5


def seqmc_get_params(args: PythonObject) raises -> PythonObject:
    """`get_params()`: args = (model, names); {name: value} for the class's constructor names, in their order."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var model = args[0]
    var names = args[1]
    var out = py_call(b.dict)
    for i in range(Int(py=py_call(b.len, names))):  # small-loop(the constructor's parameter names)
        var name = names[i]
        py_setitem(out, name, family_raw_get(model, String(name)))
    return out


def seqmc_set_params(args: PythonObject) raises -> PythonObject:
    """`set_params(**params)`: args = (model, names, params); scikit-learn's refusal of an unknown name, before any
    attribute changes."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var model = args[0]
    var names = args[1]
    var params = args[2]
    var keys = py_call(b.list, params)
    var count = Int(py=py_call(b.len, keys))
    for i in range(count):  # small-loop(the given parameters: checked first)
        if not py_contains(names, keys[i]):
            raise Error("ValueError: Invalid parameter " + String(py_call(b.repr, keys[i])) + " for estimator "
                        + String(py_call(b.type, model).__name__) + ". Valid parameters are: "
                        + String(py_call(b.repr, py_call(b.list, names))) + ".")
    for i in range(count):  # small-loop(the given parameters)
        py_setattr(model, String(keys[i]), params[keys[i]])
    return model


def seqmc_vendor_used(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`vendor_used()` of the hidden Markov models and the particle filter: args = (model,). The image every operation
    of the model runs on, selected as fit, the answer calls and `filter` select it (`seq_device` then `seq_image`):
    "cpu" for the host column, else the GPU image's own vendor word (lane PYFIX-E, 2026-12-05). Metadata, no input."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var model = args[0]
    var who = "mojolearn." + family_type_name(model)
    var device = seq_device(family_raw_get(model, "device"), who, context, b)
    var image = seq_image(device, context, who, b)
    return family_image_vendor(image, "x_seqmc")


def seqmc_call(op: Int, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """The family's dispatch by operation word."""
    if op == SEQ_OP_HMM_FIT:
        return seqmc_hmm_fit(args, context)
    if op == SEQ_OP_HMM_INFER:
        return seqmc_hmm_infer(args, context)
    if op == SEQ_OP_PF_FILTER:
        return seqmc_pf_filter(args, context)
    if op == SEQ_OP_GET_PARAMS:
        return seqmc_get_params(args)
    if op == SEQ_OP_SET_PARAMS:
        return seqmc_set_params(args)
    if op == SEQ_OP_VENDOR_USED:
        return seqmc_vendor_used(args, context)
    raise Error("RuntimeError: unknown native sequential-models operation " + String(op))


def x_seqmc_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    """`x_seqmc_call(op, args, context)`: one public operation (UNPACK, RUN, PACK in the callee)."""
    try:
        var call = PythonObject(from_borrowed=args_ptr)
        var op = Int(py=call[0])
        var args = call[1]
        var context = call[2]
        classical_connect_numpy(context)
        var result = seqmc_call(op, args, context)
        return result.steal_data()
    except error:
        # family_python_error's classes (bindings/family_python_error_pack.mojo), plus a `NotFittedError:` refusal
        # raised as the context's (item 2 of the call) `active_not_fitted_class` (lane tfix-c, 2026-12-05).
        return native_error_raise_ctx(error, ERR_PENDING | ERR_TYPE | ERR_NOT_IMPLEMENTED | ERR_ATTRIBUTE | ERR_IMPORT
                                      | ERR_RUNTIME | ERR_NOT_FITTED_CTX, args_ptr, 2)
