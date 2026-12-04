# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""UNPACK and PACK of `NonlinearMixedEffects(method='saem')` (lane saem-1,
2026-11-29), called by the family's door (bindings/nlme_native_door.mojo)
only when the method is 'saem': the SAEM constructor values become a typed
`SaemSettings` once per fit, and SAEM's own fitted attributes are set after
the family's. Python objects here only; this module imports nothing of the
door (the door imports it)."""
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from std.python._cpython import GILReleased
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work
from bindings.py_balanced import py_call, py_setattr, py_item, py_type
from bindings.py_attr import py_attr
from bindings.native_loaded_module_door import native_loaded_module
from bindings.classical_arrays_door import classical_address
from bindings.admitted_input_unpack import admitted_storage
from nlme.layout import MQ
from nlme.driver import NlmeShape
from nlme.saem_types import SaemSettings, SaemFitResult

comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]

#: SAEM's constructor parameters, after the family's 15 (python/mojolearn/_pmx_estimator.py, in this order; lane nlme-2's
#: covariance_matrix and device come before them, merge-wave-5).
comptime SAEM_PARAMETERS = 19


def saem_parameter_names(mut names: List[String]):
    for nm in ["n_burn", "n_exploratory", "n_smoothing", "exploratory_alpha", "smoothing_alpha",
               "simulated_annealing", "n_annealing", "annealing_factor", "n_chains", "n_kernel_iter",
               "target_acceptance", "rw_step", "rw_init", "optimization_iter", "optimization_tol", "n_fim_iter",
               "n_is_samples", "is_df", "seed"]:  # driver-loop: over SAEM's parameter names
        names.append(String(nm))


def _int(value: PythonObject, what: String) raises -> Int:
    """An exact Python int (a bool is refused)."""
    if py_type(value) is not builtin_types()[].t_int:
        raise Error("TypeError: " + what + " must be an int")
    return Int(py=value)


def _float(value: PythonObject, what: String) raises -> Float64:
    """A real number (as the family's `tol`: any object Python converts to float)."""
    if value is None:
        raise Error("TypeError: " + what + " must be a number")
    return Float64(py=value)


def saem_settings(model_obj: PythonObject) raises -> SaemSettings:
    """The SAEM constructor values (validated at the fit by nlme/saem_types.mojo saem_check)."""
    var st = SaemSettings()
    st.n_burn = _int(py_attr(model_obj, "n_burn"), "n_burn")
    st.n_exploratory = _int(py_attr(model_obj, "n_exploratory"), "n_exploratory")
    st.n_smoothing = _int(py_attr(model_obj, "n_smoothing"), "n_smoothing")
    st.exploratory_alpha = _float(py_attr(model_obj, "exploratory_alpha"), "exploratory_alpha")
    st.smoothing_alpha = _float(py_attr(model_obj, "smoothing_alpha"), "smoothing_alpha")
    var sa_on = Int(py=py_attr(model_obj, "simulated_annealing")) != 0
    var n_sa = py_attr(model_obj, "n_annealing")
    if not sa_on:
        st.n_annealing = 0
    elif n_sa is None:
        st.n_annealing = st.n_exploratory // 2   # saemix nbiter.sa: half the exploratory iterations
    else:
        st.n_annealing = _int(n_sa, "n_annealing")
    st.annealing_factor = _float(py_attr(model_obj, "annealing_factor"), "annealing_factor")
    st.n_chains = _int(py_attr(model_obj, "n_chains"), "n_chains")
    var kern = py_attr(model_obj, "n_kernel_iter")
    var n_k = Int(py=py_call(native_loaded_module("builtins").len, kern))
    if n_k != 3:
        raise Error("ValueError: n_kernel_iter must hold three counts (prior, component, block kernels)")
    st.n1 = _int(py_item(kern, PythonObject(0)), "each n_kernel_iter count")
    st.n2 = _int(py_item(kern, PythonObject(1)), "each n_kernel_iter count")
    st.n3 = _int(py_item(kern, PythonObject(2)), "each n_kernel_iter count")
    st.target_acceptance = _float(py_attr(model_obj, "target_acceptance"), "target_acceptance")
    st.rw_step = _float(py_attr(model_obj, "rw_step"), "rw_step")
    st.rw_init = _float(py_attr(model_obj, "rw_init"), "rw_init")
    st.optimization_iter = _int(py_attr(model_obj, "optimization_iter"), "optimization_iter")
    st.optimization_tol = _float(py_attr(model_obj, "optimization_tol"), "optimization_tol")
    st.n_fim_iter = _int(py_attr(model_obj, "n_fim_iter"), "n_fim_iter")
    st.n_is_samples = _int(py_attr(model_obj, "n_is_samples"), "n_is_samples")
    st.is_df = _int(py_attr(model_obj, "is_df"), "is_df")
    var seed = _int(py_attr(model_obj, "seed"), "seed")
    if seed < 0:
        raise Error("ValueError: seed must be a non-negative integer")
    st.seed = UInt64(seed)
    return st^


def _v64(values: List[Float64], n: Int, context: PythonObject) raises -> PythonObject:
    # the door's `_vec64` (this module does not import the door)
    var arr = admitted_storage(Python.tuple(n), "<f8", context)
    var p = _F64P(unsafe_from_address=Int(py=classical_address(arr)))
    for i in range(n):  # driver-loop: over an estimate vector (model size)
        p[i] = values[i]
    return arr


def _m64(values: List[Float64], rows: Int, cols: Int, context: PythonObject) raises -> PythonObject:
    var arr = admitted_storage(Python.tuple(rows, cols), "<f8", context)
    var p = _F64P(unsafe_from_address=Int(py=classical_address(arr)))
    var src = _F64P(unsafe_from_address=Int(values.unsafe_ptr()))
    var n = rows * cols
    var tasks = max(1, host_predict_task_count_work(n, n))  # the host's task count (perf-audit-12: was capped at 64)
    var chunk = (n + tasks - 1) // tasks

    def task(t: Int) {imm p, imm src, imm chunk, imm n}:
        for i in range(t * chunk, min(n, t * chunk + chunk)):  # driver-loop: over one chunk's words (parallel chunks)
            p[i] = src[i]

    with GILReleased(Python()):
        host_parallelize(task, tasks)
    return arr


def _r32(src: List[Float32], rows: Int, width: Int, context: PythonObject) raises -> PythonObject:
    """(rows, width) float32 of the first `width` words of each MQ-word row (parallel chunks of rows)."""
    var arr = admitted_storage(Python.tuple(rows, width), "<f4", context)
    var dst = _F32P(unsafe_from_address=Int(py=classical_address(arr)))
    var sp = _F32P(unsafe_from_address=Int(src.unsafe_ptr()))
    var tasks = max(1, host_predict_task_count_work(rows, rows * max(width, 1)))  # the host's task count (was capped at 64)
    var chunk = (rows + tasks - 1) // tasks

    def task(t: Int) {imm dst, imm sp, imm chunk, imm rows, imm width}:
        for s in range(t * chunk, min(rows, t * chunk + chunk)):  # driver-loop: over one chunk's rows (parallel chunks)
            for a in range(width):  # driver-loop: over a row's etas (model size)
                dst[s * width + a] = sp[s * MQ + a]

    with GILReleased(Python()):
        host_parallelize(task, tasks)
    return arr


def saem_pack(model: PythonObject, res: SaemFitResult, sh: NlmeShape, n_sub: Int, context: PythonObject) raises:
    """SAEM's own fitted attributes (python/mojolearn/_pmx_estimator.py documents them)."""
    py_setattr(model, "loglik_is_", PythonObject(res.loglik_is))
    py_setattr(model, "loglik_lin_", PythonObject(res.loglik_lin))
    py_setattr(model, "ofv_lin_", PythonObject(res.ofv_lin))
    py_setattr(model, "covariance_lin_", _m64(res.cov_lin, sh.p, sh.p, context))
    py_setattr(model, "se_lin_", _v64(res.se_lin, sh.p, context))
    py_setattr(model, "covariance_lin_ok_", PythonObject(res.cov_lin_ok))
    py_setattr(model, "cond_mean_eta_", _r32(res.cond_mean, n_sub, sh.q, context))
    py_setattr(model, "cond_var_eta_", _r32(res.cond_var, n_sub, sh.q, context))
    py_setattr(model, "history_", _m64(res.history, res.base.n_iter, sh.p, context))
