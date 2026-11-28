# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CPython boundary for the C-SVC and epsilon-SVR lanes.

A THIRD extension module, and a separate one on purpose. The header of
`bindings/_mojolearn_estimators.mojo` states the reason and it is the same
reason here: an independently changing binding must not become a merge
point. Isolation Forest shared this module until lane binding-split-1
(2026-11-28) because the two lanes landed in one slot, not because they
share code -- `svm/` is cuML's SMO solver and cuVS's kernel matrices,
`isolation_forest/` is cuML's Isolation Forest and cuRAND's XORWOW, and
nothing crosses between them; it is now `bindings/_mojolearn_iforest.mojo`
(release family trees; this one is kernel).

THE SVR PAIR RIDES THIS SAME MODULE AND NEEDED NO NEW EXTENSION (added
2026-09-01). `svr_fit` and `svr_predict` call the same `SmoSolver` the
classifier does, differing in the gradient initialization, the domain size
and how the coefficients are combined, so `_backend.py`'s `_MODULES`,
`pyproject.toml` and `build_release_wheel.sh`'s `EXT_NAMES` are unchanged.
The whole cost of the regression surface is the two functions below.

Arrays cross as borrowed NumPy addresses; all device buffers and contexts
live for one call and no pointer is retained. The Python wrapper owns the
arrays and keeps them alive for the duration of the call
(`python/mojolearn/_arrays.py` is where that contract is written down).

SCALARS ARRIVE AS ONE LIST, NOT AS SEPARATE ARGUMENTS.
`PythonModuleBuilder.def_function` infers its signature from arity and
stops working above roughly nine arguments, so buffer addresses go
positionally and every scalar goes in one `params` list. THE ORDER OF THAT
LIST IS WRITTEN OUT IN A COMMENT ON BOTH SIDES IN THE SAME WORDS. A silent
reordering is a wrong answer, not a failure, and the length check below is
the only thing standing between a swapped pair and a plausible number.

DEVIATIONS 870-879 are this surface's. 870-875 are used and each is named
where it bites; 876-879 are unassigned.

`SVC`, `SVR` and `IsolationForest` ARE wired into
`python/mojolearn/__init__.py`; this header said "NOT WIRED" for a week
after they were. `_mojolearn_svm` is also registered in
`python/mojolearn/_backend.py`'s `_MODULES` (added with DEVIATION 869, when
five bindings were found missing from that tuple and were therefore
resolving to the FAST binary under the identical label). `_svm_impl.py`
still loads this module itself, mode-aware, and cross-checks
`svm_numeric_mode()` against the mode the package asked for; see the comment
there.
"""

# DEVIATION 2486: shared byte-preserving host copies.
from bindings.native_owner_registry_unpack import register_native_owner_type
from bindings.native_owner_registry_run import native_owner_no_pins
from core.experiment_guards_kernel import KERNEL_GUARDS_OK
from bindings.device_plan_binding_pack import device_plan_enter_binding, device_plan_exit_binding, device_plan_log_binding
from core.hostptr import f32_ptr, f64_ptr, i32_ptr, read_f32, copy_f32
from std.os import abort
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from std.python.bindings import PythonModuleBuilder

from checks.vendor import COMPILED_VENDOR
from svm.native_descriptor_dispatch import SVC_NATIVE_API
from svm.kernel_svm_member import kernel_svm_member_publish
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_capsule
from svm.svr_native_device import SVR_DEVICE_API
from svm.svc_native_device import SVC_DEVICE_API
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
# cgfin-c-svm: the epilogues, Platt, the shuffle and the row glue run on
# the device (the CPU binding runs svm/host/svc_proba.mojo's host twin)
from providers.python.svm_impl_svc_epilogue_pyapi_door import (
    svc_pair_epilogue_device_binding,
    svc_platt_train_device_binding,
    svc_splitmix_perm_device_binding,
)
from svm.estimator import (
    SvcFitOutputs,
    SvrFitOutputs,
    svc_fit_host,
    svc_fit_host_borrowed,
    svc_predict_host,
    svr_fit_host_borrowed,
    svr_predict_host,
)


from providers.python.svm_impl_scale_gamma_device_pyapi_pack import scale_gamma_limbs_device_binding, py2mojo_linear_flags_binding
from svm.estimator import _family_ctx as _sg_family_ctx
from core.device_query_x import QueryFold
from svm.svm_resident_state import (
    SvmResidentLease,
    svm_resident_lease_open,
    svm_resident_stats_words,
    svc_predict_resident_host,
    svr_predict_resident_host,
)
from svm.svm_binding_run import (
    svm_c_rows_run,
    svm_predict_inputs_run,
    svc_fit_store_run,
    svr_fit_store_run,
)
from providers.python.svm_impl_svc_ovo_layout_pyapi_pack import svc_ovo_layout_device_binding, svc_dual_gemv_device_binding

def svr_native_api_binding() raises -> PythonObject:
    var table = SVR_DEVICE_API.get_or_create_ptr()
    return neural_descriptor_capsule(table[].name, table[].entries)


def svm_native_api_binding() raises -> PythonObject:
    var table = SVC_NATIVE_API.get_or_create_ptr()
    return neural_descriptor_capsule(table[].name, table[].entries)


def svc_device_api_binding() raises -> PythonObject:
    """The SVC device table (svm/svc_native_device.mojo): the device-X solve
    and the resident query the kernel SVM door runs without a Python call."""
    var table = SVC_DEVICE_API.get_or_create_ptr()
    return neural_descriptor_capsule(table[].name, table[].entries)


def svm_numeric_mode_binding() raises -> PythonObject:
    """THE BUILD'S TIER, as the `NUMERIC_*` code itself: 0 FAST, 1
    IDENTICAL. The same shape as `gbdt_numeric_mode`, and for
    the same reason: the wrapper reads it once and refuses to run if the
    binary it loaded disagrees with the mode the package asked for. A
    wrong-arm measurement that is correctly labelled by accident is the
    failure this prevents."""
    return PythonObject(GLOBAL_NUMERIC_MODE)


def _c_rows(params: PythonObject, slot: Int, n_rows: Int, who: String) raises -> List[Float32]:
    """The OPTIONAL per-row bounds `C * sample_weight` (float32, formed and
    rounded once by the caller; `InitPenalty`'s weighted arm) at the address
    in `params[slot]`; absent or 0 is the unweighted arm. The solver checks
    them (`check_c_rows`)."""
    var a = 0
    if len(params) > slot:
        a = Int(py=params[slot])
    return svm_c_rows_run(a, n_rows)

def svc_fit_binding(
    x_addr: PythonObject,
    y_addr: PythonObject,
    dual_addr: PythonObject,
    support_idx_addr: PythonObject,
    support_matrix_addr: PythonObject,
    info_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`SVC.fit` (svm/, DEVIATIONS 630-637): binary C-SVC, dense FP32,
    LINEAR or RBF. Returns `n_support`.

    `params` is, in this exact order (mirrored in
    `python/mojolearn/_svm_impl.py`):

        0  n_rows
        1  n_features
        2  kernel          (0 = LINEAR, 2 = RBF; cuML's KernelType values)
        3  gamma           (float; read only by RBF)
        4  C               (float)
        5  tol             (float)
        6  max_iter        (-1 = no limit, cuML's default)
        7  nochange_steps
        8  degree          (POLYNOMIAL only; 3 otherwise)
        9  coef0           (float; POLYNOMIAL only; 0 otherwise)

    The OUTPUT buffers are worst-case sized by the caller, because
    `n_support` is not known until the solve finishes (DEVIATION 873):
    `dual_addr` and `support_idx_addr` hold `n_rows` entries,
    `support_matrix_addr` holds `n_rows * n_features` float32. Only the
    first `n_support` (and `n_support * n_features`) are written.

    `info_addr` is FIVE float64, written in this order:

        0  b            (the intercept; a float32 value widened exactly)
        1  n_support
        2  n_iter
        3  classes[0]   (the SMALLER of the two sorted distinct labels)
        4  classes[1]   (the LARGER; the one mapped to +1, so it fixes the
                         sign of the decision function)

    `cache_size`, `epsilon`, `svmType`, `sample_weight`, POLYNOMIAL, TANH
    and PRECOMPUTED are not on this surface at all: `svm/estimator.mojo`
    pins the first three at the only values rung 1 accepts and refuses the
    rest by name. `max_outer_iter` is pinned at -1, which is what cuML's
    own Python layer does (`svm_base.pyx:371`).

    THE DEVICE-X FORM (lane a8a): 15 values, the ten above, then

        10 the per-row bounds' address (0: unweighted)
        11 a cross-validation fold's base id   (-1: no fold)
        12 the fold's base rows
        13 the fold's index id                 (-1: no fold)
        14 scale_gamma     (1: gamma='scale' is resolved from the fit's own
                            device copy of X; slot 3 is then ignored)

    With a fold, `x_addr` is 0 and the rows are gathered on the device.
    `info_addr` then holds EIGHT float64: the five above, then X's finite
    word (5), its range word (6) and the gamma solved with (7). A flagged X
    (5 or 6 nonzero) is not solved: the door refuses it in admit_x's
    wording 'Input X contains NaN or infinity (SVC).'
    """
    if len(params) != 10 and len(params) != 11 and len(params) != 15:
        raise Error(
            "svc_fit: params must contain 10 values (11 with the per-row bounds, 15 with a fold and"
            " scale_gamma), got " + String(len(params))
        )
    var device_form = len(params) == 15
    var fold = QueryFold.none()
    var scale_gamma = False
    if device_form:
        fold = QueryFold(Int(py=params[11]), Int(py=params[12]), Int(py=params[13]))
        scale_gamma = Int(py=params[14]) != 0
    var x_word = 0 if fold.active() else Int(py=x_addr)
    var yp = f32_ptr(Int(py=y_addr))
    var dp = f32_ptr(Int(py=dual_addr))
    var sip = i32_ptr(Int(py=support_idx_addr))
    var smp = f32_ptr(Int(py=support_matrix_addr))
    var ip = f64_ptr(Int(py=info_addr))
    var n_rows = Int(py=params[0])
    var n_cols = Int(py=params[1])
    var kernel = Int(py=params[2])
    var gamma = Float64(py=params[3])
    var c = Float64(py=params[4])
    var tol = Float64(py=params[5])
    var max_iter = Int(py=params[6])
    var nochange_steps = Int(py=params[7])
    var degree = Int(py=params[8])
    var coef0 = Float64(py=params[9])
    if n_rows <= 0 or n_cols <= 0:
        raise Error("svc_fit: n_rows and n_features must both be positive")
    var y = List[Float32]()
    y = read_f32(Int(yp), max(0, n_rows))
    var c_rows = _c_rows(params, 10, n_rows, "svc_fit")
    var res = SvcFitOutputs()
    with GILReleased(Python()):
        # DEVIATION 2665: X is not copied into a host List; the fit stages
        # the caller's buffer (or gathers the fold) on the device once.
        res = svc_fit_host_borrowed(
            x_word, fold, y, n_rows, n_cols, kernel, gamma, c, tol, max_iter,
            nochange_steps, degree, coef0, c_rows, scale_gamma,
        )
    var n_support = svc_fit_store_run(res, dp, sip, smp, ip, n_cols, device_form)
    return PythonObject(n_support)


def svc_predict_binding(
    x_addr: PythonObject,
    dual_addr: PythonObject,
    support_matrix_addr: PythonObject,
    out_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`SVC.decision_function` / `SVC.predict` on a model handed back in.
    Writes `n_rows` float32 to `out_addr` and returns `n_rows`.

    `params` is, in this exact order (mirrored in
    `python/mojolearn/_svm_impl.py`):

        0  n_rows
        1  n_features
        2  n_support
        3  b               (float; the intercept from fit's info[0])
        4  classes[0]      (float)
        5  classes[1]      (float)
        6  kernel          (0 = LINEAR, 2 = RBF)
        7  gamma           (float; MUST be the gamma the fit resolved)
        8  predict_class   (0 = the raw decision value, 1 = the class label)
        9  cache_size_mib  (float; their `param.cache_size` at the
                            `SVC::predict` call site -- the prediction
                            BATCH knob, launch-invariant by gate)
        10 degree          (POLYNOMIAL only; 3 otherwise)
        11 coef0           (float; POLYNOMIAL only; 0 otherwise)

    Slot 7 is the trap in this list. `gamma` here must be the value the
    FIT resolved, not the constructor's, or the kernel matrix at predict
    is not the one the dual coefficients were solved against and the
    answer is quietly wrong. `_svm_impl.py` stores it as `_gamma` at fit
    and passes that, which is what cuML does (`svm_base.pyx:464, 532`).
    """
    if len(params) != 12:
        raise Error(
            "svc_predict: params must contain 12 values, got " + String(len(params))
        )
    var xp = f32_ptr(Int(py=x_addr))
    var op = f32_ptr(Int(py=out_addr))
    var n_rows = Int(py=params[0])
    var n_cols = Int(py=params[1])
    var n_support = Int(py=params[2])
    var b = Float32(Float64(py=params[3]))
    var label0 = Float32(Float64(py=params[4]))
    var label1 = Float32(Float64(py=params[5]))
    var kernel = Int(py=params[6])
    var gamma = Float64(py=params[7])
    var predict_class = Int(py=params[8]) != 0
    var buffer_mib = Float64(py=params[9])
    var degree = Int(py=params[10])
    var coef0 = Float64(py=params[11])
    if n_rows <= 0 or n_cols <= 0:
        raise Error("svc_predict: n_rows and n_features must both be positive")
    if n_support < 0:
        raise Error("svc_predict: n_support cannot be negative")
    var dual_word = 0
    var support_word = 0
    if n_support > 0:
        dual_word = Int(py=dual_addr)
        support_word = Int(py=support_matrix_addr)
    var x = List[Float32]()
    var dual = List[Float32]()
    var support = List[Float32]()
    svm_predict_inputs_run(
        Int(xp), n_rows, n_cols, n_support, kernel, dual_word, support_word, x, dual, support
    )
    var out = List[Float32]()
    with GILReleased(Python()):
        out = svc_predict_host(
            x, n_rows, n_cols, support, dual, n_support, b, label0, label1,
            kernel, gamma, predict_class, buffer_mib, degree, coef0,
        )
    copy_f32(out.unsafe_ptr(), op, n_rows)
    return PythonObject(n_rows)


def svr_fit_binding(
    x_addr: PythonObject,
    y_addr: PythonObject,
    dual_addr: PythonObject,
    support_idx_addr: PythonObject,
    support_matrix_addr: PythonObject,
    info_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`SVR.fit` (svm/, DEVIATIONS 630-637 plus the SVR pieces gated at
    `fea6becc`): epsilon-SVR, dense FP32, LINEAR or RBF. Returns
    `n_support`.

    `params` is, in this exact order (mirrored in
    `python/mojolearn/_svm_impl.py`):

        0  n_rows
        1  n_features
        2  kernel          (0 = LINEAR, 2 = RBF; cuML's KernelType values)
        3  gamma           (float; read only by RBF)
        4  C               (float)
        5  epsilon         (float; the width of the insensitive tube)
        6  tol             (float)
        7  max_iter        (-1 = no limit, cuML's default)
        8  nochange_steps

    SLOT 5 IS THE ONE THIS LIST HAS THAT `svc_fit`'s DOES NOT, and it sits
    between `C` and `tol` rather than at the end, so a reader comparing the
    two lists sees one insertion instead of a reordering. `epsilon` crosses
    UNCLAMPED: `check_rung1_scope` refuses a non-finite or negative value by
    name and that refusal has to stay reachable from Python.

    The OUTPUT buffers are worst-case sized by the caller, because
    `n_support` is not known until the solve finishes (DEVIATION 873), and
    they are the SAME SIZES the classifier uses: `dual_addr` and
    `support_idx_addr` hold `n_rows` entries, `support_matrix_addr` holds
    `n_rows * n_features` float32. NOT `2 * n_rows`. The solver's domain is
    doubled but `Results` folds the two alpha halves before it selects, so
    at most `n_rows` coefficients can ever be written
    (`svm/estimator.mojo::svr_fit_host` spells the argument out).

    `info_addr` is THREE float64, written in this order:

        0  b            (the intercept; a float32 value widened exactly)
        1  n_support
        2  n_iter

    THREE, NOT FIVE. `svc_fit`'s slots 3 and 4 are the class labels and a
    regressor has none.

    THE DEVICE-X FORM (lane a8a): 16 values, the nine above, then the per-row
    bounds' address (9; 0: unweighted), degree (10), coef0 (11), a
    cross-validation fold's base id (12; -1: no fold), base rows (13), index
    id (14; -1: no fold) and scale_gamma (15; 1: gamma='scale' resolved from
    the fit's own device copy of X, slot 3 ignored). With a fold `x_addr` is
    0 and the rows are gathered on the device. `info_addr` then holds SIX
    float64: the three below, then X's finite word, its range word and the
    gamma solved with; a flagged X is not solved and the door refuses it.
    X is never copied into a host List: one copy to the device from
    `x_addr` (the former form read it element by element into a List,
    scanned it serially and staged it again).

    `cache_size`, `svmType`, `sample_weight`, POLYNOMIAL, TANH and
    PRECOMPUTED are not on this surface at all: `svm/estimator.mojo` pins
    the first two at the only values this rung accepts and refuses the rest
    by name. `max_outer_iter` is pinned at -1, which is what cuML's own
    Python layer does (`svm_base.pyx:371`), and -1 resolves over the DOUBLED
    `n_train`.
    """
    if len(params) != 9 and len(params) != 10 and len(params) != 12 and len(params) != 16:
        raise Error(
            "svr_fit: params must contain 9 values (10 with the per-row bounds, 12 with"
            " degree and coef0, 16 with a fold and scale_gamma), got " + String(len(params))
        )
    var device_form = len(params) == 16
    var fold = QueryFold.none()
    var scale_gamma = False
    if device_form:
        fold = QueryFold(Int(py=params[12]), Int(py=params[13]), Int(py=params[14]))
        scale_gamma = Int(py=params[15]) != 0
    var x_word = 0 if fold.active() else Int(py=x_addr)
    var yp = f32_ptr(Int(py=y_addr))
    var dp = f32_ptr(Int(py=dual_addr))
    var sip = i32_ptr(Int(py=support_idx_addr))
    var smp = f32_ptr(Int(py=support_matrix_addr))
    var ip = f64_ptr(Int(py=info_addr))
    var n_rows = Int(py=params[0])
    var n_cols = Int(py=params[1])
    var kernel = Int(py=params[2])
    var gamma = Float64(py=params[3])
    var c = Float64(py=params[4])
    var epsilon = Float64(py=params[5])
    var tol = Float64(py=params[6])
    var max_iter = Int(py=params[7])
    var nochange_steps = Int(py=params[8])
    if n_rows <= 0 or n_cols <= 0:
        raise Error("svr_fit: n_rows and n_features must both be positive")
    # TOMBSTONE: the element-by-element host List copy of X (read_f32) before svr_fit_host removed 2026-11-09 by lane a8a-device-x-fit-svm-gp-krr: one device copy from x_addr; recoverable at 0ce88411d3 (docs/TOMBSTONES.md).
    var y = List[Float32]()
    y = read_f32(Int(yp), max(0, n_rows))
    var c_rows = _c_rows(params, 9, n_rows, "svr_fit")
    var degree = 3
    var coef0 = 0.0
    if len(params) >= 12:
        degree = Int(py=params[10])
        coef0 = Float64(py=params[11])
    var res = SvrFitOutputs()
    with GILReleased(Python()):
        res = svr_fit_host_borrowed(
            x_word, fold, y, n_rows, n_cols, kernel, gamma, c, epsilon, tol, max_iter,
            nochange_steps, c_rows, degree, coef0, scale_gamma,
        )
    var n_support = svr_fit_store_run(res, dp, sip, smp, ip, n_cols, device_form)
    return PythonObject(n_support)


def svr_predict_binding(
    x_addr: PythonObject,
    dual_addr: PythonObject,
    support_matrix_addr: PythonObject,
    out_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`SVR.predict` on a model handed back in. Writes `n_rows` float32 to
    `out_addr` and returns `n_rows`.

    `params` is, in this exact order (mirrored in
    `python/mojolearn/_svm_impl.py`):

        0  n_rows
        1  n_features
        2  n_support
        3  b               (float; the intercept from fit's info[0])
        4  kernel          (0 = LINEAR, 2 = RBF)
        5  gamma           (float; MUST be the gamma the fit resolved)
        6  cache_size_mib  (float; their `param.cache_size` at the
                            `SVM::predict` call site -- the prediction
                            BATCH knob, launch-invariant by gate)

    SEVEN SLOTS, NOT TEN. `svc_predict`'s `classes[0]`, `classes[1]` and
    `predict_class` are all absent: there are no classes and there is no
    epilogue to select, so the regression estimate is the only thing this
    call can return.

    Slot 5 is the trap in this list, exactly as slot 7 is in `svc_predict`'s.
    `gamma` here must be the value the FIT resolved, not the constructor's,
    or the kernel matrix at predict is not the one the dual coefficients
    were solved against and the answer is quietly wrong. `_svm_impl.py`
    stores it as `_gamma` at fit and passes that, which is what cuML does
    (`svm_base.pyx:464, 532`).
    """
    if len(params) != 7 and len(params) != 9:
        raise Error(
            "svr_predict: params must contain 7 values (9 with degree and coef0), got "
            + String(len(params))
        )
    var xp = f32_ptr(Int(py=x_addr))
    var op = f32_ptr(Int(py=out_addr))
    var n_rows = Int(py=params[0])
    var n_cols = Int(py=params[1])
    var n_support = Int(py=params[2])
    var b = Float32(Float64(py=params[3]))
    var kernel = Int(py=params[4])
    var gamma = Float64(py=params[5])
    var buffer_mib = Float64(py=params[6])
    var degree = 3
    var coef0 = 0.0
    if len(params) == 9:
        degree = Int(py=params[7])
        coef0 = Float64(py=params[8])
    if n_rows <= 0 or n_cols <= 0:
        raise Error("svr_predict: n_rows and n_features must both be positive")
    if n_support < 0:
        raise Error("svr_predict: n_support cannot be negative")
    var dual_word = 0
    var support_word = 0
    if n_support > 0:
        dual_word = Int(py=dual_addr)
        support_word = Int(py=support_matrix_addr)
    var x = List[Float32]()
    var dual = List[Float32]()
    var support = List[Float32]()
    svm_predict_inputs_run(
        Int(xp), n_rows, n_cols, n_support, kernel, dual_word, support_word, x, dual, support
    )
    var out = List[Float32]()
    with GILReleased(Python()):
        out = svr_predict_host(
            x, n_rows, n_cols, support, dual, n_support, b, kernel, gamma,
            buffer_mib, degree, coef0,
        )
    copy_f32(out.unsafe_ptr(), op, n_rows)
    return PythonObject(n_rows)


# ---------------------------------------------------------------- resident
# Device-resident fitted state (lane ne1-a-gp-svm, 2026-11-06;
# svm/svm_resident_state.mojo, core/fitted_resident_store.mojo). The public
# door takes a lease once per fitted state and names it, with the machine's
# slot, on every predict: the support rows and duals cross once, the query
# and the decisions cross between the caller's memory and the device with no
# host list.


def svm_resident_lease_binding() raises -> PythonObject:
    """A new lease: `(owner, lease)`. `owner` is the native object whose
    destruction frees every device copy the lease holds."""
    var lease = svm_resident_lease_open()
    var owner = PythonObject(alloc=SvmResidentLease(lease))
    return Python.tuple(owner, PythonObject(lease))


def svm_resident_stats_binding() raises -> PythonObject:
    """`(live leases, kept entries, kept bytes, uploads, cap bytes, held
    queries)` of this binding's store: a test-only readout."""
    var words = svm_resident_stats_words()
    return Python.tuple(PythonObject(words[0]), PythonObject(words[1]), PythonObject(words[2]),
                        PythonObject(words[3]), PythonObject(words[4]), PythonObject(words[5]))


def _svm_query_fold(params: PythonObject, at: Int) raises -> QueryFold:
    """The fold's store ids at `params[at:at + 3]` (lane a7a), or none."""
    if len(params) < at + 3:
        return QueryFold.none()
    return QueryFold(Int(py=params[at]), Int(py=params[at + 1]), Int(py=params[at + 2]))


def svc_predict_resident_binding(
    x_addr: PythonObject,
    dual_addr: PythonObject,
    support_matrix_addr: PythonObject,
    out_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`svc_predict` with the same arguments and `params` = its 12 values
    followed by two words: the lease (`svm_resident_lease`; 0 = this call
    only) and the machine's slot, then optionally three more: a
    cross-validation fold's store ids [base id, base rows, index id]
    (bindings/device_rows_door.mojo door_rows_store; `x_addr` is then 0 and
    the rows are gathered on the device). Writes `n_rows` float32 to
    `out_addr` and returns [finite word, range word] of the query (0, 0:
    finite and in range; the door refuses otherwise, lane a7a)."""
    if len(params) != 14 and len(params) != 17:
        raise Error(
            "svc_predict_resident: params must contain 14 values (svc_predict's 12, lease, slot) or 17"
            " (and the fold's base id, base rows, index id), got " + String(len(params))
        )
    var x = Int(py=x_addr)
    var out_word = Int(py=out_addr)
    var n_rows = Int(py=params[0])
    var n_cols = Int(py=params[1])
    var n_support = Int(py=params[2])
    var b = Float32(Float64(py=params[3]))
    var label0 = Float32(Float64(py=params[4]))
    var label1 = Float32(Float64(py=params[5]))
    var kernel = Int(py=params[6])
    var gamma = Float64(py=params[7])
    var predict_class = Int(py=params[8]) != 0
    var buffer_mib = Float64(py=params[9])
    var degree = Int(py=params[10])
    var coef0 = Float64(py=params[11])
    var lease = Int(py=params[12])
    var slot = Int(py=params[13])
    if n_rows <= 0 or n_cols <= 0:
        raise Error("svc_predict: n_rows and n_features must both be positive")
    if n_support < 0:
        raise Error("svc_predict: n_support cannot be negative")
    var dual = Int(py=dual_addr) if n_support > 0 else 0
    var support = Int(py=support_matrix_addr) if n_support > 0 and kernel != 4 else 0
    var fold = _svm_query_fold(params, 14)
    var words: Tuple[Int32, Int32]
    with GILReleased(Python()):
        words = svc_predict_resident_host(
            lease, slot, x, n_rows, n_cols, support, dual, n_support, b, label0, label1,
            kernel, gamma, predict_class, buffer_mib, degree, coef0, out_word, fold,
        )
    return Python.list(Int(words[0]), Int(words[1]))


def svr_predict_resident_binding(
    x_addr: PythonObject,
    dual_addr: PythonObject,
    support_matrix_addr: PythonObject,
    out_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`svr_predict` with the same arguments and `params` = its 9 values
    (degree and coef0 included) followed by two words: the lease and the
    slot, then optionally a fold's three store ids (as
    `svc_predict_resident`). Writes `n_rows` float32 to `out_addr` and
    returns [finite word, range word] of the query (lane a7a)."""
    if len(params) != 11 and len(params) != 14:
        raise Error(
            "svr_predict_resident: params must contain 11 values (svr_predict's 9, lease, slot) or 14"
            " (and the fold's base id, base rows, index id), got " + String(len(params))
        )
    var x = Int(py=x_addr)
    var out_word = Int(py=out_addr)
    var n_rows = Int(py=params[0])
    var n_cols = Int(py=params[1])
    var n_support = Int(py=params[2])
    var b = Float32(Float64(py=params[3]))
    var kernel = Int(py=params[4])
    var gamma = Float64(py=params[5])
    var buffer_mib = Float64(py=params[6])
    var degree = Int(py=params[7])
    var coef0 = Float64(py=params[8])
    var lease = Int(py=params[9])
    var slot = Int(py=params[10])
    if n_rows <= 0 or n_cols <= 0:
        raise Error("svr_predict: n_rows and n_features must both be positive")
    if n_support < 0:
        raise Error("svr_predict: n_support cannot be negative")
    var dual = Int(py=dual_addr) if n_support > 0 else 0
    var support = Int(py=support_matrix_addr) if n_support > 0 and kernel != 4 else 0
    var fold = _svm_query_fold(params, 11)
    var words: Tuple[Int32, Int32]
    with GILReleased(Python()):
        words = svr_predict_resident_host(
            lease, slot, x, n_rows, n_cols, support, dual, n_support, b, kernel, gamma,
            buffer_mib, degree, coef0, out_word, fold,
        )
    return Python.list(Int(words[0]), Int(words[1]))



def svm_vendor_binding() raises -> PythonObject:
    """THE ACCELERATOR API THIS BINARY WAS COMPILED FOR: 'metal', 'cuda',
    'hip' or 'none'. A compile-time constant folded in from
    `checks/vendor.mojo`, the same shape as the tier read-back
    (`gbdt_numeric_mode`): the answer comes from the binary that actually
    loaded, never from the directory it sat in or from the environment.
    `python/mojolearn/_backend.py` refuses at import when this disagrees
    with the vendor directory the set was loaded from."""
    return PythonObject(String(COMPILED_VENDOR))


# TOMBSTONE: the *_parallel_available multi-GPU capability probes (dead native entries: constant 1, no driver or package code looks them up) deleted 2026-10-26 by b3cad1ef6; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_parallel_probes.patch



def svm_scale_gamma_limbs_binding(
    x_addr: PythonObject, count: PythonObject, out_addr: PythonObject
) raises -> PythonObject:
    """lane/apple-fast-py2mojo-linear: gamma='scale' exact sums on the device
    (`svm/impl/scale_gamma_device.mojo`)."""
    return scale_gamma_limbs_device_binding(_sg_family_ctx(), x_addr, count, out_addr)


def svc_ovo_layout_binding(
    sup_addrs: PythonObject, dual_addrs: PythonObject, meta: PythonObject, out_addrs: PythonObject
) raises -> PythonObject:
    """lane/apple-fast-py2mojo-linear: SVC's one-vs-one attribute layout on
    the device (`svm/impl/svc_ovo_layout.mojo`)."""
    return svc_ovo_layout_device_binding(_sg_family_ctx(), sup_addrs, dual_addrs, meta, out_addrs)


def svc_dual_gemv_binding(
    dual_addr: PythonObject, sv_addr: PythonObject, dims: PythonObject, out_addr: PythonObject
) raises -> PythonObject:
    """lane/apple-fast-py2mojo-linear: SVC coef_ (dual @ sv) on the device."""
    return svc_dual_gemv_device_binding(_sg_family_ctx(), dual_addr, sv_addr, dims, out_addr)


# The module body. Its @export PyInit lives in bindings/entry/entry__mojolearn_svm.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).
def build__mojolearn_svm() -> PythonObject:
    comptime assert KERNEL_GUARDS_OK, "invalid integrated experiment configuration (kernel guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_svm")
        # TOMBSTONE: the *_parallel_available multi-GPU capability probes (dead native entries: constant 1, no driver or package code looks them up) deleted 2026-10-26 by b3cad1ef6; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_parallel_probes.patch
        m.def_function[device_plan_enter_binding]("device_plan_enter")
        m.def_function[device_plan_exit_binding]("device_plan_exit")
        m.def_function[device_plan_log_binding]("device_plan_log")
        # TOMBSTONE: the *_parallel_available multi-GPU capability probes (dead native entries: constant 1, no driver or package code looks them up) deleted 2026-10-26 by b3cad1ef6; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_parallel_probes.patch
        m.def_function[svm_vendor_binding]("svm_vendor")
        m.def_function[svm_numeric_mode_binding]("svm_numeric_mode")
        m.def_function[svc_fit_binding]("svc_fit")
        m.def_function[svm_native_api_binding]("svm_binary_api_v1")
        m.def_function[svr_native_api_binding]("svr_native_api_v1")
        m.def_function[svc_device_api_binding]("svc_device_api_v1")
        m.def_function[svc_predict_binding]("svc_predict")
        m.def_function[svc_pair_epilogue_device_binding]("svc_pair_epilogue")
        m.def_function[svc_platt_train_device_binding]("svc_platt_train")
        m.def_function[svc_splitmix_perm_device_binding]("svc_splitmix_perm")
        # TOMBSTONE: svc_portable_math (dead native entry: only the one-off py-consolidation check tools/py_consolidated/svc_equal.py called it) deleted 2026-10-26 by f6700e77c; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_svm.patch
        m.def_function[svr_fit_binding]("svr_fit")
        m.def_function[svr_predict_binding]("svr_predict")
        # TOMBSTONE: iforest_resident (dead native entries: their last callers were deleted tools) deleted 2026-11-25 by 83e95962da; code recoverable at 83e95962da^.
        # iforest_resident_release, iforest_device_scan, iforest_device_finite_scan and
        # the iforest and IsolationForest member entries moved with their bodies to
        # bindings/_mojolearn_iforest.mojo (lane binding-split-1, 2026-11-28).
        m.def_function[svm_scale_gamma_limbs_binding]("scale_gamma_limbs")
        m.def_function[py2mojo_linear_flags_binding]("py2mojo_linear_flags")
        m.def_function[svc_ovo_layout_binding]("svc_ovo_layout")
        m.def_function[svc_dual_gemv_binding]("svc_dual_gemv")
        # Device-resident fitted state (lane ne1-a-gp-svm).
        _ = m.add_type[SvmResidentLease]("_SvmResidentLease")
        m.def_function[svm_resident_lease_binding]("svm_resident_lease")
        m.def_function[svm_resident_stats_binding]("svm_resident_stats")
        m.def_function[svc_predict_resident_binding]("svc_predict_resident")
        m.def_function[svr_predict_resident_binding]("svr_predict_resident")
        # The family's member entry (core/member_abi.mojo): SVC and SVR run
        # as members of a meta-estimator through it. A build with no GPU
        # vendor ("none") publishes nothing.
        var member_vendor = (1 if COMPILED_VENDOR == "metal" else 2 if COMPILED_VENDOR == "cuda" else 3 if COMPILED_VENDOR == "hip" else -1)
        if member_vendor > 0:
            kernel_svm_member_publish(GLOBAL_NUMERIC_MODE, member_vendor, Int(SVC_NATIVE_API.get_or_create_ptr()))
        # The owner identity needs the finalized type object (Mojo 1.2 creates
        # it in finalize(); see bindings/native_owner_registry.mojo).
        var published = m.finalize()
        register_native_owner_type[SvmResidentLease](published, native_owner_no_pins)
        return published
    except e:
        abort(String("failed to create _mojolearn_svm: ", e))
