# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RUN of QNRegressor's fit and predict: typed Mojo values only (its caller is
glm/qn_regressor_member.mojo).

The fit runs the QN fit through the QN entry the estimator's route holds
(core/device_route.mojo), then copies the fitted coefficients and writes the
iteration count into the buffers its caller allocated. A model-selection fold
is the same request: its X is the fold slot's view (`_fold_op`)."""
from core.entry_table import EntryRef
from glm.logistic_native_api import QnNativeDriver, QnFitRequest, QnQueryRequest, QN_NATIVE_DECISION
from core.admitted_refusals import admitted_finite_refuse
from std.memory import unsafe_memcpy

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]


@fieldwise_init
struct QnDoorFitRequest(Movable):
    """One QNRegressor fit. `request` is the typed fit request; `coef` (cols
    float32 words) and `iterations` (one int64 word) are the caller's outputs;
    `status_word` is the deferred finite word of X. `entry` is the route's
    resolved entry; RUN reads no table."""
    var entry: EntryRef
    var request: QnFitRequest
    var status_word: Int
    var coef: Int
    var iterations: Int


@fieldwise_init
struct QnDoorFitResult(Copyable, Movable):
    """What PACK publishes beside the buffers: the intercept (0.0 without
    one), the solver's objective and its return code."""
    var intercept: Float64
    var objective: Float64
    var retcode: Int


@fieldwise_init
struct QnDoorPredictRequest(Movable):
    """One QNRegressor decision: qn_decision_function's typed request (one
    target, no status word: X was tested by admission) and the route's
    resolved entry."""
    var entry: EntryRef
    var request: QnQueryRequest


def qn_check_lengths(rows: Int, target_rows: Int) raises:
    """X and y must have the same number of rows."""
    if target_rows != rows:
        raise Error("mojolearn QNRegressor X and y lengths differ")


def qn_check_features(cols: Int, fitted: Int) raises:
    """A predict's X has the fitted width."""
    if cols != fitted:
        raise Error("mojolearn QNRegressor feature count differs from fit")


def qn_check_coefficients(float32_c_order: Bool, size: Int, cols: Int, intercept: Bool) raises:
    """The fitted coefficients are contiguous float32 words of the fitted
    width (plus one for the intercept)."""
    if not float32_c_order or size != cols + (1 if intercept else 0):
        raise Error("TypeError: QN fitted coefficients require contiguous float32 storage matching the fitted width")


def qn_change_tolerance(delta: Optional[Float64], tol: Float64) -> Float64:
    """The function-change tolerance: `delta`, or tol / 100 when unset."""
    if delta:
        return delta.value()
    return tol * 0.01


def qn_door_fit_run(req: QnDoorFitRequest) raises -> QnDoorFitResult:
    """Fit, refuse a non-finite X with admission's wording, copy the
    coefficients out of the solver's [coef | intercept] words and write the
    iteration count."""
    ref r = req.request
    var n_iter = QnNativeDriver(req.entry.call).fit(r)
    admitted_finite_refuse(Int(_I32P(unsafe_from_address=req.status_word)[unsafe_offset=0]), "QNRegressor")
    return qn_door_fit_publish(r, n_iter, req.coef, req.iterations)


def qn_door_fit_publish(r: QnFitRequest, n_iter: Int, coef: Int, iterations: Int) -> QnDoorFitResult:
    """Copy the first `features` words of the solver's [coef | intercept]
    vector into `coef`, write `n_iter` into the int64 word at `iterations`,
    and read the intercept, objective and return code."""
    var source = _F32P(unsafe_from_address=r.coefficients)
    var dest = _F32P(unsafe_from_address=coef)
    # One byte copy of the `features` coefficient words (a loop over the
    # features is data-sized, not model structure).
    if r.features > 0:
        unsafe_memcpy(dest=dest, src=source, count=r.features)
    _I64P(unsafe_from_address=iterations)[unsafe_offset=0] = Int64(n_iter)
    var info = _F32P(unsafe_from_address=r.info)
    var intercept = Float64(source[unsafe_offset=r.features]) if r.intercept else 0.0
    return QnDoorFitResult(intercept, Float64(info[unsafe_offset=0]), Int(info[unsafe_offset=1]))


def qn_door_predict_run(req: QnDoorPredictRequest) raises:
    """X @ coef (+ intercept) into the request's output buffer."""
    QnNativeDriver(req.entry.call).query(QN_NATIVE_DECISION, req.request)
