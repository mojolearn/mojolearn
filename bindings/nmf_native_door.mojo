# SPDX-License-Identifier: Apache-2.0
# NMF UNPACK readers: the typed words of the public options (the loss's beta and the solver, refused in the old
# door's words), the integer / float / truth / seed readers and the output address. The public NMF door is
# providers/python/member_xdecomp_boundary_door.mojo `nmf_public_*` (wave 4c, lane typed-core-L5: UNPACK ->
# member_call -> PACK over the XDecomp member with the view hold); the old fit / transform / inverse door that
# stood here was deleted then (recoverable at its parent commit). Every decision is RUN,
# x_decomp/nmf_native_run.mojo, which the member (core/xdecomp_member.mojo) calls.
from std.python import PythonObject
from bindings.py_scalars import builtin_types
from bindings.py_balanced import py_call, py_get, py_type, py_item
from bindings.native_buffer_address_unpack import native_buffer_address
from bindings.native_array_storage_admission_door import array_storage_address
from bindings.decomp_scalar_admission_unpack import decomp_scalar_admit, decomp_scalar_repr
from bindings.decomp_scalar_compare_unpack import decomp_equal_admitted as _equal, decomp_name_admitted as _name
from bindings.host_inference_scalars_door import host_inference_scalar
from core.nmf_native_api import NMFOptions
from x_decomp.nmf_native_run import (
    nmf_beta, nmf_solver_refuse, nmf_solver,
    NMF_LOSS_OTHER, NMF_LOSS_FROBENIUS, NMF_LOSS_KULLBACK_LEIBLER, NMF_LOSS_ITAKURA_SAITO, NMF_LOSS_NUMBER,
    NMF_SOLVER_UNKNOWN,
)
from bindings.nmf_keys_unpack import nmf_keys


def _int(value: PythonObject, context: PythonObject) raises -> Int:
    decomp_scalar_admit(value, context)
    return Int(py=py_call(builtin_types()[].t_int, value))


def _float(value: PythonObject, context: PythonObject) raises -> Float64:
    decomp_scalar_admit(value, context)
    return Float64(py=py_call(builtin_types()[].t_float, value))


def _truth(value: PythonObject, context: PythonObject) raises -> Bool:
    try:
        host_inference_scalar(value, context, True)
    except:
        decomp_scalar_admit(value, context)
    return Bool(py=value)


def _seed(value: PythonObject) raises -> Int:
    var nk = nmf_keys()
    if value is None:
        return 0
    var bt = builtin_types()
    if py_type(value) is not bt[].t_int:
        raise Error("TypeError: random_state must be None or an int (the counter-based RNG takes an integer seed)")
    return Int(py=py_call(py_item(bt[].t_int.__dict__, nk[].k___and__), value, PythonObject(0xFFFFFFFF)))


def _address(value: PythonObject, context: PythonObject) raises -> Int:
    var nk = nmf_keys()
    if py_type(value) is py_item(context, nk[].k_array_class):
        return Int(py=array_storage_address(value, py_item(context, nk[].k_array_class), py_item(context, nk[].k_array_storage_slots)))
    return native_buffer_address(value)


def _beta(fields: PythonObject, context: PythonObject) raises -> Float64:
    var nk = nmf_keys()
    var loss = py_item(fields, nk[].k_beta_loss)
    decomp_scalar_admit(loss, context)
    var cls = py_type(loss)
    var b = builtin_types()
    # The previous dictionary lookup refused these before value comparison.
    if cls is py_get(context, nk[].k_ndarray):
        raise Error("TypeError: unhashable type: 'numpy.ndarray'")
    if cls is b[].t_bytearray:
        raise Error("TypeError: unhashable type: 'bytearray'")
    # UNPACK reads the loss word (and a number's Float64); RUN `nmf_beta` maps it or refuses.
    var word = NMF_LOSS_OTHER
    var number = 0.0
    if _name(loss, "frobenius"):
        word = NMF_LOSS_FROBENIUS
    elif _name(loss, "kullback-leibler"):
        word = NMF_LOSS_KULLBACK_LEIBLER
    elif _name(loss, "itakura-saito"):
        word = NMF_LOSS_ITAKURA_SAITO
    # Compare before Float64 conversion, as the original membership test did:
    # an extended-precision scalar adjacent to 2 must not round into admission.
    elif _equal(loss, PythonObject(0.0)) or _equal(loss, PythonObject(1.0)) or _equal(loss, PythonObject(2.0)):
        word = NMF_LOSS_NUMBER
        number = _float(loss, context)
    return nmf_beta(word, number)


def _validate(fields: PythonObject, context: PythonObject) raises -> NMFOptions:
    var nk = nmf_keys()
    var beta = _beta(fields, context)
    var solver = py_item(fields, nk[].k_solver)
    decomp_scalar_admit(solver, context)
    var mu = _name(solver, "mu")
    # RUN: the beta refusal first, then the solver code (NMF_SOLVER_UNKNOWN: refused here in the solver's repr).
    nmf_solver_refuse(beta, mu)
    var code = nmf_solver(mu, _name(solver, "cd"))
    if code == NMF_SOLVER_UNKNOWN:
        raise Error("Invalid solver parameter: got " + decomp_scalar_repr(solver, context) + " instead of one of {'cd', 'mu'}")
    return NMFOptions(beta, code)
