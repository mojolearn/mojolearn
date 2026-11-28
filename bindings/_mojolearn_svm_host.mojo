# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CPU binding for the `_mojolearn_svm` family, SVC today (the CPU training
lane, phase 1, 2026-09-13).

HOST ONLY. No DeviceContext, no kernel launch, no GPU. The fit is
`svm/host/smo_oracle.mojo::smo_oracle_fit[DType.float32]`, "the SAME SMO,
serial ... one thread, one loop, ascending", the arm
`svc_check::check_device_matches_oracle` holds the device to bit for bit
under IDENTICAL (working-set sequence, alpha and f per outer iteration, b,
dual coefficients, support indices, decision function); prediction uses
`smo_oracle_decision_into`, the borrowed-pointer, row-parallel door over the
same per-row arithmetic as `smo_oracle_decision`. The guards are the GPU
entry's, in the GPU entry's order and words
(`svm/estimator.mojo::svc_fit_host_borrowed`, then
`svm/impl/svc_impl.mojo::svc_fit_borrowed` and `_svc_label_model`), through
the same host-only functions of `svm/impl/svm_parameter.mojo` and
`unique_labels_sorted` of `svc_impl.mojo`; the one-vs-rest targets are
`ovr_labels_kernel`'s rule (+1 where the label equals the LARGER of the two
sorted distinct labels), restated as `svc_check::ovr_y` restates it. The
support matrix is `CollectSupportVectorMatrix`'s gather, the rows
`support_idx` of X in support order.

THE EXPORTED NAMES ARE THE GPU BINDING'S NAMES for the fits this covers, so
`python/mojolearn/_svm_impl.py::SVC` runs unchanged on a CPU-only install
through `_backend._HOST_MODULES` (`"_mojolearn_svm": "_mojolearn_svm_host"`):
`svc_fit` and `svc_predict` with the SAME address contract and worst-case
sized outputs (the eight-value and ten-value params lists and the five
float64 info slots, mirrored word for word in `_svm_impl.py`), `svm_vendor`
answering "cpu" and `svm_numeric_mode`. The iforest lane's entries (here
from 2026-09-14) moved to `bindings/_mojolearn_iforest_host.mojo` with lane
binding-split-1 (2026-11-28). `svr_fit` and `svr_predict` joined on
2026-09-14 (lane/cpu-training-batch3, the svr and svr-linear lanes): they were
absent only because no lane had landed them, not for a reason in the
arithmetic. `smo_oracle_fit` has solved EPSILON_SVR through the same loop
since 2026-08-31 (its header, "THE REGRESSION ARM"), the SVR device gates hold
the device to that oracle, and the regression estimate is `svcPredict` with
the class epilogue off, which is `smo_oracle_decision`. The two entries keep
the GPU binding's nine-value and seven-value params lists and its three
float64 info slots.

What the CPU column certifies is what the lane hashes, the decision
function and the predicted labels on the training rows and on held-out
rows. `n_iter_` is written from the oracle's inner iteration count
(`OracleResult.n_iter`), which `svc_check` compares per outer iteration
with the device's trace, but no identity_break cell hashes it.
"""
from core.experiment_guards_kernel import KERNEL_GUARDS_OK
from std.math import isnan
from std.os import abort
from std.python import Python, PythonObject
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_call as _balanced_call, py_type as _svm_host_type
from std.python._cpython import GILReleased
from std.python.bindings import PythonModuleBuilder
from svm.host.native_descriptor_dispatch import SVC_HOST_NATIVE_API
from svm.kernel_svm_member import kernel_svm_member_publish
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_capsule
from svm.host.svr_native_host import SVR_HOST_API

from core.hostptr import f32_ptr, f64_ptr, i32_ptr, read_f32
from core.host_predict_threads import host_predict_task_count
from checks.kernel_matrix import (
    COLUMN_CPU,
    TARGET_COLUMN,
    column_name,
)
from checks.numerics import GLOBAL_NUMERIC_MODE, ftz
from providers.python.svm_host_svc_proba_pyapi_door import (
    svc_pair_epilogue_binding,
    svc_platt_train_binding,
    svc_splitmix_perm_binding,
)
from svm.host.smo_oracle import (
    SMO_ORACLE_HOST_SABOTAGE,
    OracleResult,
    smo_oracle_decision_into,
    smo_oracle_fit,
)
from svm.impl.svc_impl import unique_labels_sorted
from svm.impl.svm_parameter import (
    C_SVC,
    EPSILON_SVR,
    KERNEL_LINEAR,
    KERNEL_POLYNOMIAL,
    KERNEL_PRECOMPUTED,
    KERNEL_RBF,
    KERNEL_TANH,
    KernelParams,
    SvmParameter,
    check_finite_list,
    check_rung1_scope,
)
from svm.host.finite_scan import check_finite_ptr
from svm.host.svm_host_impl import (
    svc_fit_host,
    svc_predict_host,
    svr_fit_host,
    svr_predict_host,
)
from providers.python.svm_host_scale_gamma_host_pyapi_pack import scale_gamma_limbs_host_binding, py2mojo_linear_flags_binding
from providers.python.svm_host_svc_ovo_host_pyapi_pack import svc_ovo_layout_host_binding, svc_dual_gemv_host_binding

def _index(value: PythonObject) raises -> Int:
    # An exact int (every address and count the owners pass) is read
    # directly (lane p3-svm-gp-kernel, row 469): no class-name build, module
    # lookup or operator.index call. Anything else keeps the full path.
    if _svm_host_type(value) is native_loaded_module("builtins").int:
        return Int(py=value)
    var type_name = String(py=value.__class__.__name__)
    if type_name == "bool" or type_name == "bool_":
        raise Error("svm host: integers expected, not booleans")
    var operator_module = native_loaded_module("operator")
    # operator.index through the balanced call: PythonObject.__call__ keeps one
    # reference on each argument (bindings/py_balanced.mojo), which leaked every
    # buffer address passed to a host entry.
    return Int(py=_balanced_call(operator_module.index, value))


def svm_host_numeric_mode_binding() raises -> PythonObject:
    return PythonObject(GLOBAL_NUMERIC_MODE)


def svm_host_vendor_binding() raises -> PythonObject:
    return PythonObject(String("cpu"))


def svm_host_column_binding() raises -> PythonObject:
    """`column_name(TARGET_COLUMN)`, the comptime assert's witness: "cpu".
    THE COLUMN IS THE CPU COLUMN, OR THIS DOES NOT BUILD; the assert lives
    in a function body PyInit registers, so it is compiled in every build.
    `bindings/build_svm_host.sh` passes -D MOJOLEARN_COLUMN_CPU."""
    comptime assert TARGET_COLUMN == COLUMN_CPU, (
        "svm host: this binding compiles the CPU column only; pass"
        " -D MOJOLEARN_COLUMN_CPU (bindings/build_svm_host.sh does)"
    )
    return PythonObject(column_name(TARGET_COLUMN))


# There is no `svm_host_detected_column` read-back, for the reason 8d16ce2f
# removed it from the forest and byte LM host bindings: the detected column
# folds to the GPU of the machine that ran the build, so its name would land
# in the vendor-neutral binary. The comptime assert above is the check.


def svm_host_sabotage_binding() raises -> PythonObject:
    """Whether this binary walks every GEMM leaf of the SMO oracle
    descending on purpose (-D MOJOLEARN_HOST_SABOTAGE=1, the gate's
    negative control). The isolation forest's XORWOW arm of the same define
    is answered by `iforest_host_sabotage` (bindings/_mojolearn_iforest_host.mojo,
    lane binding-split-1)."""
    return PythonObject(SMO_ORACLE_HOST_SABOTAGE)


# The GPU binding's names, same contract.


def svm_vendor_binding() raises -> PythonObject:
    """"cpu". On a CPU-only install `_backend.vendor()` is "cpu" and the
    read-back cross-check expects that string from every host binding."""
    return PythonObject(String("cpu"))


def svm_numeric_mode_binding() raises -> PythonObject:
    """THE BUILD'S TIER as the `NUMERIC_*` code: always 1 here, a host
    binding is IDENTICAL only (the build script refuses any other)."""
    return PythonObject(GLOBAL_NUMERIC_MODE)


def _c_rows(params: PythonObject, slot: Int, n_rows: Int) raises -> List[Float32]:
    """The OPTIONAL per-row bounds `C * sample_weight` at the address in
    `params[slot]` (absent or 0: the unweighted arm), as the device binding
    reads them; `smo_oracle_fit` checks them."""
    var out = List[Float32]()
    if len(params) <= slot:
        return out^
    var a = _index(params[slot])
    if a == 0:
        return out^
    out = read_f32(a, n_rows)
    return out^

def svc_fit_binding(
    x_addr: PythonObject,
    y_addr: PythonObject,
    dual_addr: PythonObject,
    support_idx_addr: PythonObject,
    support_matrix_addr: PythonObject,
    info_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`SVC.fit` on the host by `smo_oracle_fit`: binary C-SVC, dense FP32,
    LINEAR or RBF. Returns `n_support`.

    `params` is, in this exact order (mirrored in
    `python/mojolearn/_svm_impl.py` and in the GPU binding):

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

    The OUTPUT buffers are worst-case sized by the caller (`dual_addr` and
    `support_idx_addr` hold `n_rows` entries, `support_matrix_addr`
    `n_rows * n_features` float32); only the first `n_support` (and
    `n_support * n_features`) are written. `info_addr` is FIVE float64:
    b, n_support, n_iter, classes[0] (the SMALLER sorted distinct label),
    classes[1] (the LARGER, mapped to +1)."""
    if len(params) != 10 and len(params) != 11:
        raise Error(
            "svc_fit: params must contain 10 values (11 with the per-row bounds), got " + String(len(params))
        )
    var xp = f32_ptr(_index(x_addr))
    var y_address = _index(y_addr)
    var dp = f32_ptr(_index(dual_addr))
    var sip = i32_ptr(_index(support_idx_addr))
    var smp = f32_ptr(_index(support_matrix_addr))
    var ip = f64_ptr(_index(info_addr))
    var n_rows = _index(params[0])
    var n_cols = _index(params[1])
    var kernel = _index(params[2])
    var gamma = Float64(py=params[3])
    var c = Float64(py=params[4])
    var tol = Float64(py=params[5])
    var max_iter = _index(params[6])
    var nochange_steps = _index(params[7])
    var degree = _index(params[8])
    var coef0 = Float64(py=params[9])
    if n_rows <= 0 or n_cols <= 0:
        raise Error("svc_fit: n_rows and n_features must both be positive")
    var labels = read_f32(y_address, max(0, n_rows))
    var c_rows = _c_rows(params, 10, n_rows)
    var n_support = 0
    with GILReleased(Python()):
        n_support = svc_fit_host(
            xp, labels, c_rows, dp, sip, smp, ip, n_rows, n_cols, kernel, gamma, c,
            tol, max_iter, nochange_steps, degree, coef0,
        )
    return PythonObject(n_support)


def svc_predict_binding(
    x_addr: PythonObject,
    dual_addr: PythonObject,
    support_matrix_addr: PythonObject,
    out_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`SVC.decision_function` / `SVC.predict` on the host by
    `smo_oracle_decision_into` over the support matrix handed back in. Writes
    `n_rows` float32 to `out_addr` and returns `n_rows`.

    `params` is, in this exact order (mirrored in
    `python/mojolearn/_svm_impl.py` and in the GPU binding):

        0  n_rows
        1  n_features
        2  n_support
        3  b               (float)
        4  classes[0]      (float)
        5  classes[1]      (float)
        6  kernel          (0 = LINEAR, 2 = RBF)
        7  gamma           (float; the gamma the FIT resolved)
        8  predict_class   (0 = the raw decision value, 1 = the class label)
        9  cache_size_mib  (float; the device's prediction BATCH knob,
                            launch-invariant by gate; only its positivity
                            is checked here, as on the device)
        10 degree          (POLYNOMIAL only; 3 otherwise)
        11 coef0           (float; POLYNOMIAL only; 0 otherwise)

    `predict_class` is `applyPrediction`'s epilogue, `label0 if val < 0
    else label1`, the spelling of `decision_kernel`."""
    if len(params) != 12:
        raise Error(
            "svc_predict: params must contain 12 values, got " + String(len(params))
        )
    var x_address = _index(x_addr)
    var op = f32_ptr(_index(out_addr))
    var n_rows = _index(params[0])
    var n_cols = _index(params[1])
    var n_support = _index(params[2])
    var b = Float32(Float64(py=params[3]))
    var label0 = Float32(Float64(py=params[4]))
    var label1 = Float32(Float64(py=params[5]))
    var kernel = _index(params[6])
    var gamma = Float64(py=params[7])
    var predict_class = _index(params[8]) != 0
    var buffer_mib = Float64(py=params[9])
    var degree = _index(params[10])
    var coef0 = Float64(py=params[11])
    if n_rows <= 0 or n_cols <= 0:
        raise Error("svc_predict: n_rows and n_features must both be positive")
    if n_support < 0:
        raise Error("svc_predict: n_support cannot be negative")
    var dual_address = 0
    var support_address = 0
    if n_support > 0:
        dual_address = _index(dual_addr)
        support_address = _index(support_matrix_addr)
    with GILReleased(Python()):
        svc_predict_host(
            x_address, op, n_rows, n_cols, n_support, b, label0, label1, kernel, gamma,
            predict_class, buffer_mib, degree, coef0, dual_address, support_address,
        )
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
    """`SVR.fit` on the host by `smo_oracle_fit` under EPSILON_SVR:
    epsilon-SVR, dense FP32, LINEAR or RBF. Returns `n_support`.

    `params` is, in this exact order (the GPU binding's
    `bindings/_mojolearn_svm.mojo::svr_fit_binding`, mirrored in
    `python/mojolearn/_svm_impl.py`):

        0  n_rows
        1  n_features
        2  kernel          (0 = LINEAR, 2 = RBF)
        3  gamma           (float; read only by RBF)
        4  C               (float)
        5  epsilon         (float; the width of the insensitive tube)
        6  tol             (float)
        7  max_iter        (-1 = no limit)
        8  nochange_steps

    The output buffers are the classifier's worst-case sizes (`n_rows`,
    `n_rows`, `n_rows * n_features`); the doubled alpha domain is internal
    and `CombineCoefs` folds it back to `n_rows` before the selection, in
    the oracle as on the device. `info_addr` is THREE float64: b, n_support,
    n_iter. The guards are `svr_fit_host`'s, then `svr_fit`'s
    (`svm/estimator.mojo`, `svm/impl/svr_impl.mojo`), in their order."""
    if len(params) != 9 and len(params) != 10 and len(params) != 12:
        raise Error(
            "svr_fit: params must contain 9 values (10 with the per-row bounds, 12 with"
            " degree and coef0), got " + String(len(params))
        )
    var xp = f32_ptr(_index(x_addr))
    var y_address = _index(y_addr)
    var dp = f32_ptr(_index(dual_addr))
    var sip = i32_ptr(_index(support_idx_addr))
    var smp = f32_ptr(_index(support_matrix_addr))
    var ip = f64_ptr(_index(info_addr))
    var n_rows = _index(params[0])
    var n_cols = _index(params[1])
    var kernel = _index(params[2])
    var gamma = Float64(py=params[3])
    var c = Float64(py=params[4])
    var epsilon = Float64(py=params[5])
    var tol = Float64(py=params[6])
    var max_iter = _index(params[7])
    var nochange_steps = _index(params[8])
    if n_rows <= 0 or n_cols <= 0:
        raise Error("svr_fit: n_rows and n_features must both be positive")
    var targets = read_f32(y_address, max(0, n_rows))
    var c_rows = _c_rows(params, 9, n_rows)
    var degree = 3
    var coef0 = 0.0
    if len(params) == 12:
        degree = _index(params[10])
        coef0 = Float64(py=params[11])
    var n_support = 0
    with GILReleased(Python()):
        n_support = svr_fit_host(
            xp, targets, c_rows, dp, sip, smp, ip, n_rows, n_cols, kernel, gamma, c,
            epsilon, tol, max_iter, nochange_steps, degree, coef0,
        )
    return PythonObject(n_support)


def svr_predict_binding(
    x_addr: PythonObject,
    dual_addr: PythonObject,
    support_matrix_addr: PythonObject,
    out_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`SVR.predict` on the host: `smo_oracle_decision_into` over the support
    matrix handed back in, `sum_j K(x, sv_j) dual_j + b`, the class
    epilogue off (the reference's `svcPredict(..., predict_class = false)`).
    Writes `n_rows` float32 to `out_addr` and returns `n_rows`.

    `params` is, in this exact order (the GPU binding's):

        0  n_rows
        1  n_features
        2  n_support
        3  b               (float)
        4  kernel          (0 = LINEAR, 2 = RBF)
        5  gamma           (float; the gamma the FIT resolved)
        6  cache_size_mib  (float; launch-invariant on the device, only its
                            positivity is checked here, as there)"""
    if len(params) != 7 and len(params) != 9:
        raise Error(
            "svr_predict: params must contain 7 values (9 with degree and coef0), got "
            + String(len(params))
        )
    var x_address = _index(x_addr)
    var op = f32_ptr(_index(out_addr))
    var n_rows = _index(params[0])
    var n_cols = _index(params[1])
    var n_support = _index(params[2])
    var b = Float32(Float64(py=params[3]))
    var kernel = _index(params[4])
    var gamma = Float64(py=params[5])
    var buffer_mib = Float64(py=params[6])
    var degree = 3
    var coef0 = 0.0
    if len(params) == 9:
        degree = _index(params[7])
        coef0 = Float64(py=params[8])
    if n_rows <= 0 or n_cols <= 0:
        raise Error("svr_predict: n_rows and n_features must both be positive")
    if n_support < 0:
        raise Error("svr_predict: n_support cannot be negative")
    var dual_address = 0
    var support_address = 0
    if n_support > 0:
        dual_address = _index(dual_addr)
        support_address = _index(support_matrix_addr)
    with GILReleased(Python()):
        svr_predict_host(
            x_address, op, n_rows, n_cols, n_support, b, kernel, gamma, buffer_mib,
            degree, coef0, dual_address, support_address,
        )
    return PythonObject(n_rows)



# The module body. Its @export PyInit lives in bindings/entry/entry__mojolearn_svm_host.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).
def svr_native_api_binding() raises -> PythonObject:
    var table = SVR_HOST_API.get_or_create_ptr()
    return neural_descriptor_capsule(table[].name, table[].entries)


def svm_native_api_binding() raises -> PythonObject:
    var table = SVC_HOST_NATIVE_API.get_or_create_ptr()
    return neural_descriptor_capsule(table[].name, table[].entries)


def build__mojolearn_svm_host() -> PythonObject:
    comptime assert KERNEL_GUARDS_OK, "invalid integrated experiment configuration (kernel guards)"
    try:
        var module = PythonModuleBuilder("_mojolearn_svm_host")
        module.def_function[svm_host_numeric_mode_binding]("svm_host_numeric_mode")
        module.def_function[svm_host_vendor_binding]("svm_host_vendor")
        module.def_function[svm_host_column_binding]("svm_host_column")
        module.def_function[svm_host_sabotage_binding]("svm_host_sabotage")
        module.def_function[svm_vendor_binding]("svm_vendor")
        module.def_function[svm_numeric_mode_binding]("svm_numeric_mode")
        module.def_function[svc_fit_binding]("svc_fit")
        module.def_function[svm_native_api_binding]("svm_binary_api_v1")
        module.def_function[svr_native_api_binding]("svr_native_api_v1")
        module.def_function[svc_predict_binding]("svc_predict")
        module.def_function[svc_pair_epilogue_binding]("svc_pair_epilogue")
        module.def_function[svc_platt_train_binding]("svc_platt_train")
        module.def_function[svc_splitmix_perm_binding]("svc_splitmix_perm")
        # TOMBSTONE: svc_portable_math (dead native entry: only the one-off py-consolidation check tools/py_consolidated/svc_equal.py called it) deleted 2026-10-26 by f6700e77c; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_svm.patch
        module.def_function[svr_fit_binding]("svr_fit")
        module.def_function[svr_predict_binding]("svr_predict")
        # TOMBSTONE: iforest_resident (dead native entries: their last callers were deleted tools) deleted 2026-11-25 by 83e95962da; code recoverable at 83e95962da^.
        # iforest_resident_release and the iforest and IsolationForest member entries
        # moved with their bodies to bindings/_mojolearn_iforest_host.mojo (lane
        # binding-split-1, 2026-11-28).
        module.def_function[scale_gamma_limbs_host_binding]("scale_gamma_limbs")
        module.def_function[py2mojo_linear_flags_binding]("py2mojo_linear_flags")
        module.def_function[svc_ovo_layout_host_binding]("svc_ovo_layout")
        module.def_function[svc_dual_gemv_host_binding]("svc_dual_gemv")
        # The family's member entry (core/member_abi.mojo): SVC and SVR run
        # as members of a meta-estimator through it (CPU, vendor 0).
        kernel_svm_member_publish(GLOBAL_NUMERIC_MODE, 0, Int(SVC_HOST_NATIVE_API.get_or_create_ptr()))
        return module.finalize()
    except error:
        abort(String("failed to create _mojolearn_svm_host: ", error))
