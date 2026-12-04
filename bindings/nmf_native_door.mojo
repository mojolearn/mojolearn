# SPDX-License-Identifier: Apache-2.0
# NMF UNPACK/PACK: admit public options/storage, read them as typed words, call the native descriptor, and publish
# public fitted state. Every decision (the loss's beta, the solver, the component count, the initialization route and
# its refusal, the custom shape check, the transform width check, the fit request) is RUN,
# x_decomp/nmf_native_run.mojo, which the member (core/xdecomp_member.mojo) calls too (lane typed-core-L4,
# docs/plans/TYPED_CORE.md). Initialization and training stay in the x_decomp/nmf_owner kernels.
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from bindings.py_balanced import py_call, py_get, py_type, py_fields, py_setitem
from bindings.native_buffer_address_unpack import native_buffer_address
from bindings.native_array_storage_admission_door import array_storage_address
from bindings.admitted_input_run import AdmittedXView
from bindings.admitted_input_unpack import admit_f32, AdmittedX, admitted_finite_refuse
from bindings.decomp_inputs_unpack import decomp_admit
from bindings.decomp_owner_common_unpack import decomp_attr, decomp_check, decomp_set_mode
from x_decomp.decomp_owner_common_run import decomp_gemm_check
from bindings.decomp_scalar_admission_unpack import decomp_scalar_admit, decomp_scalar_repr
from bindings.decomp_scalar_compare_unpack import decomp_equal_admitted as _equal, decomp_name_admitted as _name
from bindings.host_inference_scalars_door import host_inference_scalar
from bindings.public_lifecycle_owner_door import lifecycle_admit_fields
from bindings.nmf_descriptor_boundary_door import nmf_connection, nmf_run_fit, nmf_run_inverse
from core.nmf_native_state import NMFScratch, nmf_output_shape
from bindings.classical_arrays_door import classical_typed_native
from core.nmf_native_api import (
    NMFFitResult, NMFInverseRequest, NMFRegularization, NMFOptions, nmf_regularization,
    NMF_CAP_FIT, NMF_CAP_INVERSE,
)
from x_decomp.nmf import NmfArgs
from x_decomp.nmf_owner import (
    NMF_INIT_RANDOM, NMF_INIT_NNDSVD, NMF_INIT_NNDSVDA, NMF_INIT_NNDSVDAR,
    NMF_INIT_GIVEN, NMF_TRANSFORM,
)
from x_decomp.nmf_native_run import (
    nmf_beta, nmf_solver_refuse, nmf_solver, nmf_components, nmf_fit_init, nmf_check_custom, nmf_check_features, nmf_fit_request,
    NMF_LOSS_OTHER, NMF_LOSS_FROBENIUS, NMF_LOSS_KULLBACK_LEIBLER, NMF_LOSS_ITAKURA_SAITO, NMF_LOSS_NUMBER,
    NMF_INIT_WORD_DEFAULT, NMF_INIT_WORD_UNKNOWN, NMF_SOLVER_UNKNOWN,
)
from bindings.nmf_keys_unpack import nmf_keys
from core.fit_loop_clock import FitLoop
from bindings.py_balanced import py_item


@fieldwise_init
struct NMFPackedFit(Movable):
    # Only public output storage pins remain Python objects. The execution
    # result, options and dimensions are native values.
    var w: PythonObject
    var h: PythonObject
    var count: Int
    var result: NMFFitResult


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


def _regs(fields: PythonObject, n: Int, d: Int, context: PythonObject) raises -> NMFRegularization:
    var nk = nmf_keys()
    var alpha_h = py_item(fields, nk[].k_alpha_H)
    var a_w = _float(py_item(fields, nk[].k_alpha_W), context)
    decomp_scalar_admit(alpha_h, context)
    var a_h = a_w if _name(alpha_h, "same") else _float(alpha_h, context)
    var l1 = _float(py_item(fields, nk[].k_l1_ratio), context)
    return nmf_regularization(n, d, a_w, a_h, l1)


def _run(model: PythonObject, fields: PythonObject, admitted: AdmittedXView, nc: Int, init: Int,
         w_address: Int, h_address: Int, seed: Int, update_h: Bool, options: NMFOptions,
         context: PythonObject, publish_w: Bool = True) raises -> NMFPackedFit:
    var nk = nmf_keys()
    var connection = nmf_connection(model, fields, context, NMF_CAP_FIT, "x_decomp_nmf_fit")
    var n = admitted.rows
    var d = admitted.cols
    var regs = _regs(fields, n, d, context)
    var w = PythonObject(None)
    var h = PythonObject(None)
    var w_scratch = Optional[NMFScratch]()
    var h_scratch = Optional[NMFScratch]()
    var w_output: Int
    var h_output: Int
    if publish_w:
        w = classical_typed_native(nmf_output_shape(n, nc), "<f4", py_item(context, nk[].k_output_context))
        w_output = _address(w, context)
    else:
        w_scratch = NMFScratch(n, nc)
        w_output = w_scratch.value().address()
    if update_h:
        h = classical_typed_native(nmf_output_shape(nc, d), "<f4", py_item(context, nk[].k_output_context))
        h_output = _address(h, context)
    else:
        h_scratch = NMFScratch(nc, d)
        h_output = h_scratch.value().address()
    var max_iter = _int(py_item(fields, nk[].k_max_iter), context)
    var shuffle = _truth(py_item(fields, nk[].k_shuffle), context)
    var tol = _float(py_item(fields, nk[].k_tol), context)
    var args = NmfArgs(options.beta, update_h, max_iter, tol, regs.l1w, regs.l1h, regs.l2w, regs.l2h, shuffle, seed)
    var request = nmf_fit_request(admitted.address, w_address, h_address, w_output, h_output,
        n, d, nc, init, options.solver, args^, not admitted.finite)
    var result = nmf_run_fit(connection, request)
    # Re-admit model namespace keys after the GIL release, before publishing
    # fit attributes. Exact-key mutation stamps make unchanged queries cheap.
    lifecycle_admit_fields(fields)
    if not admitted.finite:
        admitted_finite_refuse(result.finite, "NMF")
    _ = w_scratch^
    _ = h_scratch^
    return NMFPackedFit(w, h, nc, result^)


def nmf_fit_transform(model: PythonObject, source: PythonObject, w_given: PythonObject, h_given: PythonObject,
                      context: PythonObject, publish_w: Bool = True) raises -> PythonObject:
    var nk = nmf_keys()
    var fields = py_fields(model)
    decomp_set_mode(fields, context)
    # TOMBSTONE: NMF admission host scan of a borrowed X deleted 2026-11-09 by lane a8d-device-x-decomp-manifold; code recoverable at 0ce88411d3.
    # Restore: experiments/removed/A8D_DECOMP_MANIFOLD_HOST_FINITE.patch.
    var admitted = decomp_admit(source, "NMF", context, defer_finite=True)
    var n = admitted.rows
    var d = admitted.cols
    var options = _validate(fields, context)
    var init_value = py_item(fields, nk[].k_init)
    decomp_scalar_admit(init_value, context)
    var result: NMFPackedFit
    if _name(init_value, "custom"):
        var wm = decomp_admit(w_given, "NMF", context)
        var hm = decomp_admit(h_given, "NMF", context)
        var nc = nmf_check_custom(n, d, wm.rows, wm.cols, hm.rows, hm.cols)  # RUN
        result = _run(model, fields, admitted.view(), nc, NMF_INIT_GIVEN, wm.address, hm.address,
                      _seed(py_item(fields, nk[].k_random_state)), True, options, context, publish_w)
        _ = wm^
        _ = hm^
    else:
        var requested = py_item(fields, nk[].k_n_components)
        decomp_scalar_admit(requested, context)
        var given_auto = requested is None or _name(requested, "auto")
        # The requested int is read (and admitted) only when it is not None/'auto', as the old conditional did.
        var requested_count = 0
        if not given_auto:
            requested_count = _int(requested, context)
        var nc = nmf_components(given_auto, requested_count, d)  # RUN
        # UNPACK reads the initialization word; an unknown name is refused in its repr, the rest is RUN.
        var word = NMF_INIT_WORD_UNKNOWN
        if not _truth(init_value, context):
            word = NMF_INIT_WORD_DEFAULT
        elif _name(init_value, "random"):
            word = NMF_INIT_RANDOM
        elif _name(init_value, "nndsvd"):
            word = NMF_INIT_NNDSVD
        elif _name(init_value, "nndsvda"):
            word = NMF_INIT_NNDSVDA
        elif _name(init_value, "nndsvdar"):
            word = NMF_INIT_NNDSVDAR
        if word == NMF_INIT_WORD_UNKNOWN:
            raise Error("init=" + decomp_scalar_repr(init_value, context) + " is not supported here (random, nndsvd, nndsvda, nndsvdar)")
        var code = nmf_fit_init(word, nc, n, d)  # RUN: the default route and the nndsvd bound
        result = _run(model, fields, admitted.view(), nc, code, -1, -1,
                      _seed(py_item(fields, nk[].k_random_state)), True, options, context, publish_w)
    py_setitem(fields, nk[].k_components_, result.h)
    py_setitem(fields, nk[].k_n_components_, PythonObject(result.count))
    py_setitem(fields, nk[].k_n_iter_, PythonObject(result.result.iterations))
    # `fit_loop_`: (n_iter_, the solver loop's milliseconds), Mojo values packed once per fit
    var loop = FitLoop(result.result.iterations, result.result.loop_ns, True)
    py_setitem(fields, nk[].k_fit_loop_, Python.tuple(PythonObject(loop.iterations), PythonObject(loop.milliseconds())))
    py_setitem(fields, nk[].k_n_features_in_, PythonObject(d))
    py_setitem(fields, nk[].k_reconstruction_err_, PythonObject(result.result.error))
    _ = admitted^
    return result.w


def nmf_fit(model: PythonObject, source: PythonObject, params: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = nmf_keys()
    var b = builtin_types()
    if py_type(params) is not b[].t_dict:
        raise Error("TypeError: NMF fit keywords require a native dictionary")
    var keys = py_call(b[].t_list, params)
    for k in range(len(keys)):  # driver-loop: the caller's keyword names
        if py_type(keys[k]) is not b[].t_str:
            raise Error("TypeError: NMF fit keywords require native string names")
        var key = String(keys[k])
        if key != "W" and key != "H" and key != "y":
            raise Error("TypeError: fit_transform() got an unexpected keyword argument " + decomp_scalar_repr(keys[k], context))
    _ = nmf_fit_transform(model, source, py_get(params, nk[].k_W), py_get(params, nk[].k_H), context, False)
    return model


def nmf_transform(model: PythonObject, source: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = nmf_keys()
    var fields = py_fields(model)
    decomp_check(model, fields, "components_")
    var admitted = decomp_admit(source, "NMF", context, defer_finite=True)
    nmf_check_features(admitted.cols, _int(decomp_attr(model, fields, "n_features_in_"), context))  # RUN
    var options = _validate(fields, context)
    var h = admit_f32(py_item(fields, nk[].k_components_), 2, "components_", context)
    var result = _run(model, fields, admitted.view(), h.rows, NMF_TRANSFORM, -1, h.address,
                      _seed(py_item(fields, nk[].k_random_state)), False, options, context)
    _ = admitted^
    _ = h^
    return result.w


def nmf_inverse_transform(model: PythonObject, source: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = nmf_keys()
    var fields = py_fields(model)
    decomp_check(model, fields, "components_")
    var connection = nmf_connection(model, fields, context, NMF_CAP_INVERSE, "x_decomp_nmf_inverse")
    var w = decomp_admit(source, "NMF", context)
    var h = admit_f32(py_item(fields, nk[].k_components_), 2, "components_", context)
    decomp_gemm_check(w.cols, h.rows)
    var dst = classical_typed_native(nmf_output_shape(w.rows, h.cols), "<f4", py_item(context, nk[].k_output_context))
    var request = NMFInverseRequest(w.address, h.address, _address(dst, context), w.rows, h.cols, w.cols)
    nmf_run_inverse(connection, request)
    _ = h^
    _ = w^
    return dst
