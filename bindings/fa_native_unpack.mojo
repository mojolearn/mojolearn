# SPDX-License-Identifier: Apache-2.0
"""FactorAnalysis's public operations as UNPACK -> RUN -> PACK (dispatched by bindings/decomp_native_door.mojo;
lane typed-core-L7, 2026-12-04, the contract docs/plans/TYPED_CORE.md).

    UNPACK  the parameter checks `fit` made, X converted once, the fitted arrays admitted, the given
            noise_variance_init values read as float64 words (Python's `float()` of each, as before)
    RUN     x_decomp/fa_native_run.mojo: n_components_ and the buffer sizes, the initial noise variances (ones or
            the given values as float32), the refusals, the query's output; then one compiled driver
            (x_decomp/fa_owner.mojo: fa_fit_run / fa_query_run) through the operations table of the estimator's
            image (`decomp_entries_routed`: the device image, or the CPU image for `device="cpu"`), the GIL
            released. The native member (core/xdecomp_member.mojo `_fit_fa_rows` / `_query_fa_rows`) builds the
            same plans.
    PACK    the fitted fields as the shell stored them

Names are held keys (bindings/fa_keys_unpack.mojo, generated from tools/keys_tables/fa.keys); the builtin types
one slot fetch (bindings/py_scalars.mojo).
"""
from std.python import Python, PythonObject
from core.fit_loop_clock import FitLoop
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_call, py_fields, py_item, py_setitem
from bindings.py_scalars import builtin_types
from std.python._cpython import GILReleased
from bindings.classical_arrays_door import classical_address
from bindings.admitted_input_unpack import admit_x
from bindings.decomp_inputs_unpack import decomp_input
from bindings.py_optional import py_or_none
from bindings.decomp_owner_common_unpack import (
    F32P, decomp_attr, decomp_check, decomp_eq, decomp_f32, decomp_float, decomp_int, decomp_set_mode,
)
from bindings.decomp_kit_native_door import decomp_entries_routed, decomp_entries_ref
from bindings.fa_keys_unpack import fa_keys, FaKeys
from core.decomp_factor_api import FAFitRequest, FAQueryRequest, fa_fit_call, fa_query_call
from x_decomp.fa_native_run import (
    fa_fit_plan, fa_check_count, fa_psi_ones, fa_psi_word, fa_check_noise_init, fa_fit_refuse, fa_check_width,
    fa_reads_x, fa_query_plan, FA_SCORE, FA_OUT_NONE, FA_OUT_MATRIX,
)
# The PACK half `bindings/fa_native_pack.mojo` (its one function, `_psi_init`, read the fields: UNPACK) was folded
# in here and deleted by lane typed-core-L7 (2026-12-04).

comptime _KEYS = UnsafePointer[FaKeys, MutUntrackedOrigin]


def _address(array: PythonObject) raises -> Int:
    return Int(py=classical_address(array))


def _contains(options: PythonObject, value: PythonObject) raises -> Bool:
    return Bool(py=py_call(native_loaded_module("operator").contains, options, value))


# ---------------------------------------------------------------- UNPACK

def _psi_init(fields: PythonObject, d: Int, context: PythonObject, nk: _KEYS) raises -> PythonObject:
    """`_psi_init`: ones, or the noise_variance_init values as float32 (RUN `fa_psi_ones` / `fa_psi_word`), the
    length refused after the values are read (`fa_check_noise_init`), as before."""
    var given = py_item(fields, nk[].k_noise_variance_init)
    if given is None:
        var ones = decomp_f32(Python.tuple(d), context)
        fa_psi_ones(F32P(unsafe_from_address=Int(py=classical_address(ones))), d)
        _ = ones  # keep the Python object alive through the native call above
        return ones
    var values = py_call(builtin_types()[].t_list, given)
    var count = len(values)
    var psi = decomp_f32(Python.tuple(count), context)
    var p = F32P(unsafe_from_address=Int(py=classical_address(psi)))
    _ = psi  # keep the Python object alive through the native call above
    for j in range(count):  # driver-loop: over the caller's noise_variance_init entries (model structure)
        p[j] = fa_psi_word(decomp_float(values[j]))
        _ = psi  # keep the Python object alive through the native call above
    fa_check_noise_init(count, d)
    return psi


# ---------------------------------------------------------------- PACK

def _fit_pack(fields: PythonObject, components: PythonObject, psi: PythonObject, mean: PythonObject,
              ll: List[Float64], it: Int, loop_ns: Int, d: Int, nk: _KEYS) raises:
    """The fitted fields as the shell stored them; `fit_loop_` is (n_iter_, the EM loop's milliseconds)."""
    var loglike = Python.list()
    for k in range(it):  # driver-loop: over the EM iterations' log-likelihoods
        _ = py_call(loglike.append, PythonObject(ll[k]))
    py_setitem(fields, nk[].k_components_, components)
    py_setitem(fields, nk[].k_noise_variance_, psi)
    py_setitem(fields, nk[].k_mean_, mean)
    py_setitem(fields, nk[].k_loglike_, loglike)
    py_setitem(fields, nk[].k_n_iter_, PythonObject(it))
    var loop = FitLoop(it, loop_ns, True)
    py_setitem(fields, nk[].k_fit_loop_, Python.tuple(PythonObject(loop.iterations), PythonObject(loop.milliseconds())))
    py_setitem(fields, nk[].k_n_features_in_, PythonObject(d))


# ---------------------------------------------------------------- the operations

def fa_fit(model: PythonObject, source: PythonObject, context: PythonObject) raises -> PythonObject:
    """`FactorAnalysis.fit`."""
    var nk = fa_keys()
    var fields = py_fields(model)
    # UNPACK: the parameter checks, the image, X, the typed words.
    decomp_set_mode(fields, context)
    if not _contains(Python.tuple("lapack", "randomized"), py_item(fields, nk[].k_svd_method)):
        raise Error("svd_method must be 'lapack' or 'randomized'")
    var rotation = py_item(fields, nk[].k_rotation)
    if not _contains(Python.tuple(None, "varimax", "quartimax"), rotation):
        raise Error("rotation must be None, 'varimax' or 'quartimax'")
    var entry = decomp_entries_ref(
        decomp_entries_routed(model, fields, decomp_attr(model, fields, "numeric_mode_"), context))
    var x = decomp_input(source, "FactorAnalysis", context)
    var n = Int(py=x.shape[0])
    var d = Int(py=x.shape[1])
    var requested = py_item(fields, nk[].k_n_components)
    var has_count = Bool(py=requested)
    # RUN: n_components_ and the log-likelihood buffer (one plan with the member's).
    var count = decomp_int(requested) if has_count else 0
    var max_iter = decomp_int(py_item(fields, nk[].k_max_iter))
    var plan = fa_fit_plan(d, has_count, count, max_iter)
    var psi0 = _psi_init(fields, d, context, nk)
    fa_check_count(plan.nc)  # where the components' allocation refused it before
    var components = decomp_f32(Python.tuple(plan.nc, d), context)
    var psi = decomp_f32(Python.tuple(d), context)
    var mean = decomp_f32(Python.tuple(d), context)
    var ll = List[Float64](length=plan.loglike, fill=Float64(0))
    var code = 0
    if rotation is not None:
        code = 1 if decomp_eq(rotation, PythonObject("varimax")) else 2
    # the EM loop's nanoseconds (`fit_loop_`)
    var loop_ns = List[Int](length=1, fill=0)
    var request = FAFitRequest(_address(x), _address(psi0), _address(components), _address(psi), _address(mean),
                               Int(ll.unsafe_ptr()), n, d, plan.nc, max_iter, code,
                               decomp_float(py_item(fields, nk[].k_tol)), Int(loop_ns.unsafe_ptr()), -1)
    var it = 0
    with GILReleased(Python()):
        it = fa_fit_call(entry, request)
    _ = components  # keep the Python object alive through the native call above
    _ = psi0  # keep the Python object alive through the native call above
    _ = x  # keep the Python object alive through the native call above
    _ = mean  # keep the Python object alive through the native call above
    _ = psi  # keep the Python object alive through the native call above
    fa_fit_refuse(it, code)  # RUN: no fitted W
    # PACK
    _fit_pack(fields, components, psi, mean, ll, it, loop_ns[0], d, nk)
    _ = ll^
    _ = x^
    _ = psi0^
    return model


def fa_query(model: PythonObject, source: PythonObject, op: Int, context: PythonObject) raises -> PythonObject:
    """transform / get_covariance / get_precision / score_samples / score."""
    var nk = fa_keys()
    var fields = py_fields(model)
    # UNPACK: the fitted arrays, X.
    decomp_check(model, fields, "components_")
    var entry = decomp_entries_ref(
        decomp_entries_routed(model, fields, decomp_attr(model, fields, "numeric_mode_"), context))
    var w = admit_x(py_item(fields, nk[].k_components_), 2, "components_", context)
    var nc = Int(py=w.shape[0])
    var d = Int(py=w.shape[1])
    var psi = admit_x(decomp_attr(model, fields, "noise_variance_"), 1, "noise_variance_", context)
    var mean = admit_x(decomp_attr(model, fields, "mean_"), 1, "mean_", context)
    # Optional, not a PythonObject(None) sentinel (modular/modular#7546).
    var x = Optional[PythonObject]()
    var n = 0
    if fa_reads_x(op):
        x = decomp_input(source, "FactorAnalysis", context)
        n = Int(py=x.value().shape[0])
        fa_check_width(d, n, Int(py=x.value().shape[1]))  # RUN: the broadcast refusal
    # RUN: the output.
    var plan = fa_query_plan(op, n, d, nc)
    # Optional, not a PythonObject(None) sentinel (modular/modular#7546).
    var out = Optional[PythonObject]()
    if plan.out == FA_OUT_MATRIX:
        out = decomp_f32(Python.tuple(plan.rows, plan.cols), context)
    elif plan.out != FA_OUT_NONE:
        out = decomp_f32(Python.tuple(plan.rows), context)
    var spare = _address(w)
    var request = FAQueryRequest(op, _address(x.value()) if Bool(x) else spare, spare, _address(psi),
                                 _address(mean), _address(out.value()) if Bool(out) else spare, n, d, nc, -1)
    var value = Float64(0.0)
    with GILReleased(Python()):
        value = fa_query_call(entry, request)
    _ = x  # keep the Python object alive through the native call above
    _ = psi  # keep the Python object alive through the native call above
    _ = out  # keep the Python object alive through the native call above
    _ = mean  # keep the Python object alive through the native call above
    _ = w  # keep the Python object alive through the native call above
    _ = w^
    _ = psi^
    _ = mean^
    _ = x^
    # PACK
    if op == FA_SCORE:
        var _keep_ret_out = PythonObject(value)
        _ = out  # keep the Python object alive through the native call above
        return _keep_ret_out^
    return py_or_none(out)
