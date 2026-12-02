"""(Lane binding-split-2, 2026-11-28: the PCA and TruncatedSVD entries named
below left for `bindings/_mojolearn_decomp_host.mojo`, release family decomp,
and the KernelDensity, DBSCAN and labeled-reference entries for
`bindings/_mojolearn_density_host.mojo`, release family cluster; the rest of
this description is as it stood.)

CPU binding for the `_mojolearn_estimators` family: KernelDensity (the
CPU training lane, phase 1, 2026-09-13) and, since the classical host
inference lane the same day, the INFERENCE entries of LinearRegression,
Ridge, TruncatedSVD, LogisticRegression and PCA.

HOST ONLY. No DeviceContext, no kernel launch, no GPU. The KDE arithmetic is
`kde/host/kde_oracle.mojo::oracle_score_samples`, the float32 serial
replay the device arm is gated against bit for bit under IDENTICAL ("every
formula spelled here a SECOND time rather than imported from `kde/impl/`").
The validation is the GPU entry's, in the GPU entry's order
(`kde/estimator.mojo::kde_score_samples_host_ptr`: kernel and metric names,
`kde_fit_validate`, `n_query`, train data, query data), through the same
host-only functions of `kde/impl/neighbors/kernel_density.mojo`, so a bad
call raises the same error and nothing is written on a refusal. The
classical inference arithmetic is `core/classical_host_predict.mojo`, the
statement-for-statement restatement of the pinned gemm/gemv kernel, the
intercept and bias epilogues, the centering kernel and the host sigmoid;
that file's header names every original by file and line.

THE EXPORTED NAMES ARE THE GPU BINDING'S NAMES for what this covers, so
`python/mojolearn/density.py::KernelDensity`, `linear_model.py` and
`decomposition.py` run unchanged on a CPU-only install through
`_backend._HOST_MODULES` (`"_mojolearn_estimators":
"_mojolearn_estimators_host"`): `kde_score_samples` with the SAME address
contract (train, query, weights, out, the five-value params list, kernel,
metric; mirrored word for word in `density.py`), `ols_predict`,
`tsvd_transform`, `qn_decision_function`, `qn_sigmoid`, `pca_transform`,
since lane/logistic-multiclass (2026-09-14) `qn_softmax` and the 4-field
`qn_decision_function` (the softmax shape of LogisticRegression with more
than two classes), and, since the kde svc host lane (2026-09-14), the whitened pair
`pca_whiten_transform` and `pca_whiten_inverse_transform`, with the SAME
address contracts as `bindings/_mojolearn_estimators.mojo` (each docstring
below repeats its params list), `estimators_numeric_mode` and
`estimators_vendor` (answering "cpu"). Since workstream E
(lane/cpu-training-e, 2026-09-14) the TRAINING entries `pca_fit`,
`tsvd_fit`, `ols_fit` and `ridge_fit` as well (and since lane/algos-decomp,
2026-09-27, `tsvd_explained`, TruncatedSVD's explained variance), over
`decomposition/host/pca_oracle.mojo` (the column mean, the split-K Gram,
the Float32 Jacobi at the device's settings, the sign flip and the Float64
tail, each restated from its kernel) and `glm/host/glm_oracle.mojo` (the
equilibrated pseudo-inverse of `lstsq_eig` and the `svd_eig` plus
`ridge_solve` pair), and `dbscan_fit` over `dbscan/host/dbscan_oracle.mojo`
(the ball cover index and query replayed, the brute arm, the label
propagation and the relabel; `sample_weight` and an explicit
`max_mbytes_per_batch` refused by name), and (batch 2, lane/cpu-training-e2)
`qn_fit` over `glm/host/qn_oracle.mojo` (the L-BFGS arm of cuML's
quasi-Newton solver with the binary logistic loss; the softmax loss, an l1
or elasticnet penalty and `sample_weight` refused by name). Every other
function of the GPU binding (inverse_transform, ...) is
deliberately absent, so those surfaces refuse BY NAME through
`_HostBinding` and never hash something else.
"""
from glm.host.linear_fit_native import LINEAR_FIT_HOST_API
from core.experiment_guards_linear import LINEAR_GUARDS_OK
from glm.host.linear_predict_native import LINEAR_PREDICT_HOST_API, linear_predict_host
from core.linear_boundary_types import LinearPredictRequest
from core.logistic_native_api import (
    QnQueryRequest, QnLinkRequest, QN_NATIVE_DECISION,
    QN_NATIVE_BINARY, QN_NATIVE_MULTICLASS, QN_NATIVE_PROBA,
    QN_NATIVE_SIGMOID, QN_NATIVE_SOFTMAX,
)
from glm.host.logistic_native_host import QnHostKernels, LOGISTIC_HOST_API
from glm.mojolearn_estimators_host_run import (
    _publish_linear_entry_table, _publish_estimators_qn_table,
)
from glm.host.linear_svc_native_host import LINEAR_SVC_HOST_API
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_capsule
from core.label_weights_native import LABEL_WEIGHTS_API
# Lane binding-split-2: the DBSCAN, KernelDensity and labeled-reference imports (their host
# APIs and kernels, request types, oracles and sabotage arms, the member publications,
# dbscan_core_arrays_host_binding) went with their entries to bindings/_mojolearn_density_host.mojo.
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632

from glm.host.center_host import col_sums_on_cpu, center_on_cpu, scale_rows_on_cpu
from glm.impl.lm_finish import lm_means_finish
from std.math import isfinite
from std.os import abort
from std.python import Python, PythonObject
# `_index` (an int argument of a host entry): moved whole to the leaf below by
# lane binding-split-2, which the decomp and density host bindings import too.
from bindings.host_estimators_index_unpack import _index
from std.python._cpython import GILReleased
from std.python.bindings import PythonModuleBuilder
from providers.python.core_py2mojo_rows_pyapi_pack import py2mojo_rows_host_binding
from providers.python.svm_host_scale_gamma_host_pyapi_pack import py2mojo_linear_flags_binding

from core.hostptr import f32_ptr, f64_ptr, i32_ptr, read_f32
from core.host_finite_scan import host_finite_status
from checks.kernel_matrix import (
    COLUMN_CPU,
    TARGET_COLUMN,
    column_name,
)
from checks.numerics import GLOBAL_NUMERIC_MODE, ftz
from core.classical_host_predict import CLASSICAL_HOST_SABOTAGE
from gemm.host.identical_gemm import GEMM_ORACLE_HOST_SABOTAGE, OP_TN, gemm_oracle
from glm.host.glm_oracle import host_ols_fit, host_ridge_fit
from glm.host.qn_oracle import QN_ORACLE_HOST_SABOTAGE, host_qn_fit
from core.host_predict_threads import HostF32Ptr, host_list_ptr, host_predict_task_count
# Lane binding-split-2: the kernel-methods and scaler oracle imports and the saved-model host
# bodies went with the deleted saved-model copies (see below).
from glm.estimators_host_impl import (
    ols_fit_host_run,
    ridge_fit_host_run,
)
# Lane binding-split-2: the PCA and TruncatedSVD imports (decomposition host oracles and
# APIs, the PCA ops table, the classical transforms, the host bodies) went with their
# entries to bindings/_mojolearn_decomp_host.mojo.




def estimators_host_numeric_mode_binding() raises -> PythonObject:
    return PythonObject(GLOBAL_NUMERIC_MODE)


def estimators_host_vendor_binding() raises -> PythonObject:
    return PythonObject(String("cpu"))


def estimators_host_column_binding() raises -> PythonObject:
    """`column_name(TARGET_COLUMN)`, the comptime assert's witness: "cpu".
    THE COLUMN IS THE CPU COLUMN, OR THIS DOES NOT BUILD; the assert lives
    in a function body PyInit registers, so it is compiled in every build.
    `bindings/build_estimators_host.sh` passes -D MOJOLEARN_COLUMN_CPU."""
    comptime assert TARGET_COLUMN == COLUMN_CPU, (
        "estimators host: this binding compiles the CPU column only; pass"
        " -D MOJOLEARN_COLUMN_CPU (bindings/build_estimators_host.sh does)"
    )
    return PythonObject(column_name(TARGET_COLUMN))


# There is no `estimators_host_detected_column` read-back, for the reason 8d16ce2f
# removed it from the forest and byte LM host bindings: the detected column
# folds to the GPU of the machine that ran the build, so its name would land
# in the vendor-neutral binary. The comptime assert above is the check.


def estimators_host_sabotage_binding() raises -> PythonObject:
    """Whether this binary sums every logsumexp row, walks every dot
    product descending, folds the split-K Gram's chunks descending and
    increments the first final DBSCAN label on purpose
    (-D MOJOLEARN_HOST_SABOTAGE=1, the gate's negative control; one define,
    every arithmetic this binding carries)."""
    # Lane binding-split-2: PCA_ORACLE_HOST_SABOTAGE left with the PCA entries
    # (bindings/_mojolearn_decomp_host.mojo answers for it), KDE_ORACLE_,
    # DBSCAN_ORACLE_ and LABELED_PREDICT_HOST_SABOTAGE with the density entries
    # (bindings/_mojolearn_density_host.mojo); every arm reads the one define,
    # so the answer is unchanged. SCALER_ORACLE_HOST_SABOTAGE left with the saved
    # scaler copies (the preprocessing host binding answers for it).
    return PythonObject(
        CLASSICAL_HOST_SABOTAGE
        or QN_ORACLE_HOST_SABOTAGE
        or GEMM_ORACLE_HOST_SABOTAGE
    )


# The GPU binding's names, same contract.


def estimators_numeric_mode_binding() raises -> PythonObject:
    """THE BUILD'S TIER as the `NUMERIC_*` code: always 1 here, a host
    binding is IDENTICAL only (the build script refuses any other)."""
    return PythonObject(GLOBAL_NUMERIC_MODE)


def estimators_vendor_binding() raises -> PythonObject:
    """"cpu". On a CPU-only install `_backend.vendor()` is "cpu" and the
    read-back cross-check expects that string from every host binding."""
    return PythonObject(String("cpu"))


# ===========================================================================
# THE TRAINING ENTRIES (workstream E, lane/cpu-training-e, 2026-09-14): the
# GPU binding's `pca_fit`, `tsvd_fit`, `ols_fit` and `ridge_fit`, same
# names, same arity, same params lists, over decomposition/host/pca_oracle.mojo
# and glm/host/glm_oracle.mojo; batch 2 adds `qn_fit` over
# glm/host/qn_oracle.mojo; the pca-full-whiten lane adds `pca_fit_full`
# (the R-SVD arm, tall matrices) over decomposition/host/pca_full_oracle.mojo.
# `inverse_transform` stays absent and refuses BY NAME.
# ===========================================================================


# TOMBSTONE: MOJOLEARN_CLASSICAL_C02_LINEAR_PAIR (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-01-base; code recoverable at d61f68e1ea.
# Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C02_LINEAR_PAIR.expdel2-01-base.patch


def lm_col_sums_binding(x_addr: PythonObject, out_addr: PythonObject, params: PythonObject) raises -> PythonObject:
    """Lane hr-small-passes: the exact, correctly rounded float64 sum of
    every column of a float32 [rows, cols] matrix, on the CPU column
    (glm/host/center_host.mojo). params: rows, cols. Returns 0."""
    if len(params) != 2:
        raise Error("lm_col_sums: params must contain rows, cols")
    var xa = Int(py=x_addr)
    var oa = Int(py=out_addr)
    var nr = Int(py=params[0])
    var nc = Int(py=params[1])
    with GILReleased(Python()):
        col_sums_on_cpu(xa, oa, nr, nc)
    return PythonObject(0)


def lm_means_finish_binding(
    sums_addr: PythonObject, mean64_addr: PythonObject, mean32_addr: PythonObject,
    params: PythonObject, total: PythonObject,
) raises -> PythonObject:
    """Lane py-runtime: the column means from `lm_col_sums`' exact float64
    sums (glm/impl/lm_finish.mojo; it was Python's `_column_means_f64`,
    `_column_means` and `_vector_mean`). params: cols, rows, weighted (1:
    mean * rows / total, cuML's weighted mean). Writes the binary64 means
    and their float32 roundings. Returns 0."""
    if len(params) != 3:
        raise Error("lm_means_finish: params must contain cols, rows, weighted")
    var nc = Int(py=params[0])
    var nr = Int(py=params[1])
    var weighted = Int(py=params[2]) != 0
    var t = Float64(py=total)
    if nc <= 0:
        return PythonObject(0)
    lm_means_finish(f64_ptr(Int(py=sums_addr)), f64_ptr(Int(py=mean64_addr)), f32_ptr(Int(py=mean32_addr)),
                    nc, nr, weighted, t)
    return PythonObject(0)


# TOMBSTONE: estimators_py2mojo_cluster, pca_rank_finish, pca_fast_pool_on (dead native entries: constant probes nothing reads; pca_rank_finish runs inside the PCA owners) deleted 2026-10-26 by 65f812332; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_estimators.patch


def lm_center_binding(x_addr: PythonObject, mu_addr: PythonObject, out_addr: PythonObject, params: PythonObject) raises -> PythonObject:
    """Lane hr-small-passes: out = x - mu per column in float32 on the
    CPU column, subnormals flushed. params: rows, cols. Returns 0."""
    if len(params) != 2:
        raise Error("lm_center: params must contain rows, cols")
    var xa = Int(py=x_addr)
    var ma = Int(py=mu_addr)
    var oa = Int(py=out_addr)
    var nr = Int(py=params[0])
    var nc = Int(py=params[1])
    with GILReleased(Python()):
        center_on_cpu(xa, ma, oa, nr, nc)
    return PythonObject(0)


def lm_scale_rows_binding(x_addr: PythonObject, w_addr: PythonObject, out_addr: PythonObject, params: PythonObject) raises -> PythonObject:
    """Lane hr-small-passes: out = x * w per row in float32 on the device,
    subnormals flushed. params: rows, cols. Returns 0."""
    if len(params) != 2:
        raise Error("lm_scale_rows: params must contain rows, cols")
    var xa = Int(py=x_addr)
    var wa = Int(py=w_addr)
    var oa = Int(py=out_addr)
    var nr = Int(py=params[0])
    var nc = Int(py=params[1])
    with GILReleased(Python()):
        scale_rows_on_cpu(xa, wa, oa, nr, nc)
    return PythonObject(0)


def ols_fit_binding(
    x_addr: PythonObject,
    y_addr: PythonObject,
    coef_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`LinearRegression.fit` on the host by `host_ols_fit` (the centered
    and, when weighted, root-scaled design the Python layer hands over, as
    on the GPU): params `n_rows, n_features`; `n_features` coefficients
    written. Returns 0."""
    if len(params) != 2:
        raise Error("ols_fit: params must contain n_rows, n_features")
    var x_address = _index(x_addr)
    var y_address = _index(y_addr)
    var wp = f32_ptr(_index(coef_addr))
    var nr = _index(params[0])
    var nf = _index(params[1])
    with GILReleased(Python()):
        ols_fit_host_run(x_address, y_address, wp, nr, nf)
    return PythonObject(0)


def ridge_fit_binding(
    x_addr: PythonObject,
    y_addr: PythonObject,
    coef_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`Ridge.fit` (the eig arm, DEVIATION 545) on the host by
    `host_ridge_fit`: params `n_rows, n_features, alpha` (`alpha` a float,
    `Float32(Float64(...))` as in the GPU binding). Returns 0."""
    if len(params) != 3:
        raise Error("ridge_fit: params must contain n_rows, n_features, alpha")
    var x_address = _index(x_addr)
    var y_address = _index(y_addr)
    var wp = f32_ptr(_index(coef_addr))
    var nr = _index(params[0])
    var nf = _index(params[1])
    var alpha = Float32(Float64(py=params[2]))
    with GILReleased(Python()):
        ridge_fit_host_run(x_address, y_address, wp, nr, nf, alpha)
    return PythonObject(0)


# TOMBSTONE: MOJOLEARN_CLASSICAL_LINEAR_GRAM_SOLVE_OFF (old path; the Gram solve is the recorded winner, EXP:2015) deleted 2026-11-15 by lane/expdel2-01-base; code recoverable at 501c279651.
# Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_LINEAR_GRAM_SOLVE_OFF.expdel2-01-base.patch


# The classical inference entries (the classical host inference lane,
# 2026-09-13). Each keeps the GPU binding's name, arity and params list.



def linear_fit_native_api_v1_binding() raises -> PythonObject:
    var api = LINEAR_FIT_HOST_API.get_or_create_ptr()
    return neural_descriptor_capsule(api[].name, api[].entries)


def linear_svc_native_api_v1_binding() raises -> PythonObject:
    var api = LINEAR_SVC_HOST_API.get_or_create_ptr()
    return neural_descriptor_capsule(api[].name, api[].entries)


# The class-weight programs of the linear machines (lane untangle-loads-2, 2026-12-02): LogisticRegression and
# LinearSVC read `label_weights_native_api_v1` from THIS binding (python/mojolearn/_native_logistic_bridge.py,
# bindings/svc_linear_boundary_unpack.mojo), not from `_mojolearn_x_trees`, so their lanes load no tree binding.
# The descriptor and its kernels are family-neutral (core/label_weights_native.mojo, core/label_weights_kernels.mojo);
# `_mojolearn_x_trees` registers the same one for the tree family.
def label_weights_native_api_v1_binding() raises -> PythonObject:
    var api = LABEL_WEIGHTS_API.get_or_create_ptr()
    return neural_descriptor_capsule(api[].name, api[].entries)


def logistic_native_api_v1_binding() raises -> PythonObject:
    var api = LOGISTIC_HOST_API.get_or_create_ptr()
    return neural_descriptor_capsule(api[].name, api[].entries)


def linear_predict_native_api_v1_binding() raises -> PythonObject:
    var api = LINEAR_PREDICT_HOST_API.get_or_create_ptr()
    return neural_descriptor_capsule(api[].name, api[].entries)


def ols_predict_binding(
    x_addr: PythonObject, coef_addr: PythonObject, out_addr: PythonObject, params: PythonObject,
) raises -> PythonObject:
    """Legacy address door; shares the typed prediction implementation."""
    if len(params) != 3:
        raise Error("ols_predict: params must contain n_rows, n_features, intercept")
    var xp = f32_ptr(_index(x_addr))
    var cp = f32_ptr(_index(coef_addr))
    var dst = f32_ptr(_index(out_addr))
    var request = LinearPredictRequest(Int(xp), Int(cp), Int(dst),
        _index(params[0]), _index(params[1]), Float64(py=params[2]))
    with GILReleased(Python()):
        _ = linear_predict_host(request)
    return PythonObject(0)


def qn_decision_function_binding(
    x_addr: PythonObject,
    coef_addr: PythonObject,
    out_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`LogisticRegression.decision_function` on the host: `scores = X w + b`
    by `host_qn_decision`, `w` the fitted `_w` of `n_features +
    fit_intercept` entries, the bias its LAST entry. params: n_rows,
    n_features, fit_intercept (0/1) and, since lane/logistic-multiclass
    (2026-09-14), an OPTIONAL 4th, n_classes, the GPU binding's contract:
    absent or below 3 is the binary shape; `n_classes > 2` the softmax
    shape by `host_qn_decision_multi`, `w` the column-major `C x dims`
    block and out `n_rows * n_classes` floats row-major. Returns 0."""
    # lane a8c: an optional 5th, the host address of the deferred finite
    # status word of X (the GPU binding's contract): the host column tests
    # the words it reads (core/host_finite_scan.mojo, parallel SIMD tasks)
    if len(params) < 3 or len(params) > 5:
        raise Error("qn_decision_function: params must contain n_rows, n_features, fit_intercept, an optional n_classes and an optional status address")
    var x_address = _index(x_addr)
    var w_address = _index(coef_addr)
    var op = f32_ptr(_index(out_addr))
    var nr = _index(params[0])
    var nf = _index(params[1])
    var fi = _index(params[2]) != 0
    var nc = _index(params[3]) if len(params) >= 4 else 1
    var status = _index(params[4]) if len(params) == 5 else 0
    var request = QnQueryRequest(x_address, w_address, Int(op), status, nr, nf, nc, fi, False)
    with GILReleased(Python()):
        QnHostKernels.query(QN_NATIVE_DECISION, request)
    return PythonObject(0)


def qn_proba_binding(
    x_addr: PythonObject,
    coef_addr: PythonObject,
    out_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`predict_proba` in one call on the host: `qn_decision_function` then
    the sigmoid (n_classes < 3: out float64 (n_rows, 2)) or softmax link,
    the same restatements as the two entries called in turn, the scores in
    native scratch. params: n_rows, n_features, fit_intercept, n_classes and
    an optional 5th, log (0/1): 1 writes `log(p)` (`py2mojo_rows` ROWS_LOG's
    words, `predict_log_proba`) instead of `p`. Returns 0."""
    # ne2-g-linear (N361): the GPU binding's contract; log_proba in the same
    # call (was qn_proba then a py2mojo_rows crossing over the output).
    # lane a8c: an optional 6th, the deferred finite status word's address
    if len(params) < 4 or len(params) > 6:
        raise Error("qn_proba: params must contain n_rows, n_features, fit_intercept, n_classes, an optional log flag and an optional status address")
    var log_out = len(params) >= 5 and _index(params[4]) != 0
    var status = _index(params[5]) if len(params) == 6 else 0
    var x_address = _index(x_addr)
    var w_address = _index(coef_addr)
    var op = f64_ptr(_index(out_addr))
    var nr = _index(params[0])
    var nf = _index(params[1])
    var fi = _index(params[2]) != 0
    var nc = _index(params[3])
    var request = QnQueryRequest(x_address, w_address, Int(op), status, nr, nf, nc, fi, log_out)
    with GILReleased(Python()):
        QnHostKernels.query(QN_NATIVE_PROBA, request)
    return PythonObject(0)


def qn_predict_binary_binding(
    x_addr: PythonObject,
    coef_addr: PythonObject,
    out_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """Host binary `qn_predict`, the GPU binding's address contract."""
    # lane a8c: an optional 4th, the deferred finite status word's address
    if len(params) != 3 and len(params) != 4:
        raise Error("qn_predict_binary: params must contain n_rows, n_features, fit_intercept and an optional status address")
    var nr = _index(params[0])
    var nf = _index(params[1])
    var fi = _index(params[2]) != 0
    var status = _index(params[3]) if len(params) == 4 else 0
    var op = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=_index(out_addr))
    # Every PythonObject is read BEFORE the GIL is released. `_index` calls
    # into the interpreter, and calling it inside GILReleased (as this entry
    # did for X and coef_) crashed the classical host gate with SIGSEGV in
    # PyObject_GetAttrString on the first binary logistic fixture.
    var xp = f32_ptr(_index(x_addr))
    var wp = f32_ptr(_index(coef_addr))
    var request = QnQueryRequest(Int(xp), Int(wp), Int(op), status, nr, nf, 1, fi, False)
    with GILReleased(Python()):
        QnHostKernels.query(QN_NATIVE_BINARY, request)
    return PythonObject(0)


def qn_softmax_binding(
    scores_addr: PythonObject,
    out_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """The multinomial `predict_proba` link (lane/logistic-multiclass,
    2026-09-14) by `host_qn_softmax`, the GPU binding's contract: scores
    float32 `(n_rows, n_classes)` row-major, out float64 `(n_rows,
    n_classes)`. params: n_rows, n_classes. Returns 0."""
    if len(params) != 2:
        raise Error("qn_softmax: params must contain n_rows, n_classes")
    var s_address = _index(scores_addr)
    var op = f64_ptr(_index(out_addr))
    var nr = _index(params[0])
    var nc = _index(params[1])
    var request = QnLinkRequest(s_address, Int(op), nr, nc)
    with GILReleased(Python()):
        QnHostKernels.link(QN_NATIVE_SOFTMAX, request)
    return PythonObject(0)


def qn_sigmoid_binding(
    scores_addr: PythonObject,
    out_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """The binary `predict_proba` link (DEVIATION 549) by `host_qn_sigmoid`:
    out is float64 `(n_rows, 2)`, `[1 - p, p]`. params: n_rows. Returns 0."""
    if len(params) != 1:
        raise Error("qn_sigmoid: params must contain n_rows")
    var s_address = _index(scores_addr)
    var op = f64_ptr(_index(out_addr))
    var nr = _index(params[0])
    var request = QnLinkRequest(s_address, Int(op), nr, 2)
    with GILReleased(Python()):
        QnHostKernels.link(QN_NATIVE_SIGMOID, request)
    return PythonObject(0)


# Lane binding-split-2 (2026-11-28): the SAVED-MODEL INFERENCE copies for the scalers,
# coordinate descent and the kernel methods (standard_transform, minmax_transform, cd_predict,
# kernel_ridge_predict, nystroem_transform, rbf_sampler_transform; lane/inference-linear-svm,
# 2026-09-15) are deleted: their families' own host bindings ship now and serve the same names,
# contracts, refusal texts and arithmetic (bindings/_mojolearn_preprocessing_host.mojo, whose two
# transforms now also copy with the GIL released as these did; _mojolearn_solver_host.mojo;
# _mojolearn_kernel_methods_host.mojo), and _host_prep.py, _host_solver.py and _host_kernel.py
# connect those. Code recoverable at 73409886c4.


# The module body. Its @export PyInit lives in bindings/entry/entry__mojolearn_estimators_host.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).


def build__mojolearn_estimators_host() -> PythonObject:
    comptime assert LINEAR_GUARDS_OK, "invalid integrated experiment configuration (linear guards)"
    try:
        var module = PythonModuleBuilder("_mojolearn_estimators_host")
        module.def_function[estimators_host_numeric_mode_binding]("estimators_host_numeric_mode")
        module.def_function[py2mojo_rows_host_binding]("py2mojo_rows")
        module.def_function[py2mojo_linear_flags_binding]("py2mojo_linear_flags")
        module.def_function[estimators_host_vendor_binding]("estimators_host_vendor")
        module.def_function[estimators_host_column_binding]("estimators_host_column")
        module.def_function[estimators_host_sabotage_binding]("estimators_host_sabotage")
        module.def_function[estimators_vendor_binding]("estimators_vendor")
        module.def_function[estimators_numeric_mode_binding]("estimators_numeric_mode")
        # Lane binding-split-2 (2026-11-28): kde_score_samples, dbscan_fit, dbscan_fit_core,
        # dbscan_core_arrays, labeled_reference_predict, kde_native_api_v1, dbscan_native_api_v1 and the
        # DBSCAN and AgglomerativeClustering member publications moved with their bodies to
        # bindings/_mojolearn_density_host.mojo.
        # Lane binding-split-2 (2026-11-28): pca_fit, pca_fit_full, tsvd_fit, tsvd_explained,
        # tsvd_fit_explained, pca_fit_owned, pca_fit_randomized, pca_native_api_v1, tsvd_native_api_v1,
        # tsvd_transform, pca_transform, pca_whiten_transform, pca_whiten_inverse_transform,
        # inverse_transform, the decomp_pca_native_key publication and the decomposition member moved
        # with their bodies to bindings/_mojolearn_decomp_host.mojo.
        module.def_function[ols_fit_binding]("ols_fit")
        module.def_function[lm_col_sums_binding]("lm_col_sums")
        # TOMBSTONE: dead Python exports linear_gram_fit, linear_gram_solve_default, lm_classical_stats, lm_col_sums_pair, lm_intercept, lm_ols_prep, ols_predict_wide (no caller: the linear owner reaches these routes through the published native entry table, core/linear_entry_table.mojo; their last retention, the classical connection cells, went with lane pilot-ridge-device) deleted 2026-11-20 by lane pilot-ridge-device; code recoverable at 7051aa1897.
        # Restore: git apply experiments/removed/dead_entries_estimators_linear_cells.patch
        module.def_function[lm_means_finish_binding]("lm_means_finish")
        # TOMBSTONE: estimators_py2mojo_cluster, pca_rank_finish, pca_fast_pool_on (dead native entries: constant probes nothing reads; pca_rank_finish runs inside the PCA owners) deleted 2026-10-26 by 65f812332; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_estimators.patch
        module.def_function[lm_center_binding]("lm_center")
        module.def_function[lm_scale_rows_binding]("lm_scale_rows")
        module.def_function[ridge_fit_binding]("ridge_fit")
        # TOMBSTONE: estimators_py2mojo_cluster, pca_rank_finish, pca_fast_pool_on (dead native entries: constant probes nothing reads; pca_rank_finish runs inside the PCA owners) deleted 2026-10-26 by 65f812332; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_estimators.patch
        module.def_function[linear_predict_native_api_v1_binding]("linear_predict_native_api_v1")
        module.def_function[logistic_native_api_v1_binding]("logistic_native_api_v1")
        module.def_function[label_weights_native_api_v1_binding]("label_weights_native_api_v1")
        module.def_function[linear_svc_native_api_v1_binding]("linear_svc_native_api_v1")
        module.def_function[linear_fit_native_api_v1_binding]("linear_fit_native_api_v1")
        module.def_function[ols_predict_binding]("ols_predict")
        module.def_function[qn_proba_binding]("qn_proba")
        module.def_function[qn_decision_function_binding]("qn_decision_function")
        module.def_function[qn_predict_binary_binding]("qn_predict_binary")
        module.def_function[qn_sigmoid_binding]("qn_sigmoid")
        module.def_function[qn_softmax_binding]("qn_softmax")
        # Lane binding-split-2: the six saved-model copies (standard_transform ... rbf_sampler_transform)
        # are deleted; their families' host bindings serve them (see above).
        var published_module = module.finalize()
        _publish_linear_entry_table()
        _publish_estimators_qn_table()
        return published_module
    except error:
        abort(String("failed to create _mojolearn_estimators_host: ", error))
