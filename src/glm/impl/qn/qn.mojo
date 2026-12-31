# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`qn_fit`, `qn_fit_x`, `qnFit`, `qn_decision_function`, `qn_predict`.

Reference: `cuml/cpp/src/glm/qn/qn.cuh` (cuML `00094f7`). Partial: the loss
switch (`qn_fit_x`, `qn.cuh:121-173`) implements all eight ids -- `QN_LOSS_
LOGISTIC`, `QN_LOSS_SOFTMAX` (`glm_softmax.mojo`, the multinomial arm),
`QN_LOSS_SQUARED` / `QN_LOSS_ABS` (`glm_linear.mojo`), the four SVM losses
(`glm_svm.mojo`) -- each with their `ASSERT` on `C` and their `n_targets =
is_classification && C == 2 ? 1 : C`, and RAISES by name on `sample_weight`
(`add_sample_weights`, the weighted arm of `getLossAndDZ`). `svr_eps` is
their trailing parameter (default 0). The sparse entries: `qnFitSparse` is
`qn_fit_x[SP=True]`, `qnDecisionFunctionSparse` is
`qn_decision_function_sparse`. `qn_predict`'s argmax arm is glm/qn_infer.mojo's.

WHAT `qn_fit` DOES WITH THE PENALTY, `qn.cuh:53-86`:

    l1 = penalty_l1; l2 = penalty_l2          (double -> T)
    if penalty_normalized: l1 /= N; l2 /= N   (T divided by int-as-T)
    if l2 == 0:  GLMWithData<Loss>                   -> qn_minimize
    else:        GLMWithData<RegularizedGLM<Loss, Tikhonov(l2)>> -> qn_minimize

so `penalty='l2', C` from the Python door arrives as `l2 = (1/C) / N` and
the objective is `mean_i logloss_i + (l2 / 2) ||w||^2` -- sklearn's
objective divided by N, with the SAME minimizer. `glm_base.mojo`'s
`GLMWithData` carries both shapes keyed on `l2 == 0`.

`qn_predict` (`:262-283`) for a binary classification: `z > 0 ? 1 : 0` on
the decision function, which is `linearFwd` with the fitted `W`
(`qn_decision_function`, `:216-228`). `predict_proba` is NOT in this file
in the reference -- cuML's Python layer computes `1 / (1 + exp(-z))` in cupy
(`logistic_regression.py:612-616`); ours is in `glm/estimator.mojo`.
"""

from max.gpu.host import DeviceBuffer, DeviceContext

from core.identity_trace import IdentityTrace
from core.lbfgs_words import LBFGSParam, OPT_MAX_ITERS_REACHED
from glm.impl.qn.glm_base import GLMDims, GLMWithData, linear_fwd, linear_fwd_sparse
from glm.impl.qn.multi_gpu import GradientColumnShard
from glm.impl.qn.newton import min_newton
from glm.impl.qn.qn_solvers import qn_minimize
from glm.impl.qn.sag import min_sag
from glm.impl.qn.sparse_x import QnSparseX
from glm.impl.linear_model.qn import (
    QN_SMOOTH_STAGES,
    QN_SOLVER_NEWTON_CHOLESKY,
    QN_SOLVER_QUASI,
    qn_loss_kinked,
    qn_loss_words,
    qn_solver_steps,
    QN_LOSS_ABS,
    QN_LOSS_CRAMMER_SINGER,
    QN_LOSS_LOGISTIC,
    QN_LOSS_SOFTMAX,
    QN_LOSS_SQUARED,
    QN_LOSS_SVC_L1,
    QN_LOSS_SVC_L2,
    QN_LOSS_SVR_L1,
    QN_LOSS_SVR_L2,
    QNParams,
)


def qn_is_classification(loss: Int) -> Bool:
    """`qn_is_classification(qn_loss_type)`, `qn_util.cuh:119-128`: the
    four classification ids. Belongs in `qn_util.mojo`; placed here under
    the QN-losses lane's file scope (HAND-OFF in `glm/README.md`)."""
    return (
        loss == QN_LOSS_LOGISTIC
        or loss == QN_LOSS_SOFTMAX
        or loss == QN_LOSS_SVC_L1
        or loss == QN_LOSS_SVC_L2
    )


def qn_fit[SP: Bool, //](
    ctx: DeviceContext,
    pams: QNParams,
    mut loss: GLMWithData[SP],
    mut w0: DeviceBuffer[DType.float32],
    mut fx: Float32,
    mut num_iters: Int,
    mut trace: IdentityTrace,
) raises -> Int:
    """`qn_fit`, `qn.cuh:38-87`. `loss.l2` must already be the normalized
    `l2` (this function is where it is computed in the reference; `qn_fit_x` below
    builds the objective with it, which is the one reordering here, because
    `GLMWithData` owns the scalar)."""
    var opt_param = LBFGSParam.from_params(
        pams.grad_tol, pams.change_tol, pams.max_iter, pams.linesearch_max_iter, pams.lbfgs_memory
    )
    var l1 = Float32(pams.penalty_l1)
    if pams.penalty_normalized:
        l1 = l1 / Float32(loss.n_rows)
    if qn_solver_steps(pams.solver):  # 'sag' and 'saga' (two compares a fit)
        return min_sag(ctx, loss, pams.solver, opt_param.epsilon, pams.max_iter, l1, w0, fx, num_iters, pams.history)
    if pams.solver != QN_SOLVER_QUASI:  # (lane w1289; one compare a fit)
        return min_newton(
            ctx, opt_param, loss, w0, fx, num_iters, pams.solver == QN_SOLVER_NEWTON_CHOLESKY, pams.history
        )
    if qn_loss_kinked(loss.loss):
        return _qn_fit_kinked(ctx, opt_param, loss, l1, w0, fx, num_iters, trace, pams.history)
    return qn_minimize(
        ctx, w0, fx, num_iters, loss, l1, opt_param, loss.dims.n_param, trace, pams.history
    )


def _qn_fit_kinked[SP: Bool, //](
    ctx: DeviceContext,
    param: LBFGSParam,
    mut loss: GLMWithData[SP],
    l1: Float32,
    mut w0: DeviceBuffer[DType.float32],
    mut fx: Float32,
    mut num_iters: Int,
    mut trace: IdentityTrace,
    history: Int,
) raises -> Int:
    """The hinge and the epsilon-insensitive loss (glm/impl/linear_model/qn.mojo QN_SMOOTH_STAGES, which says why): one
    solve a smoothing width, each from the last one's `w0`, the caller's iteration limit over all of them; then `fx` is
    the objective of the loss itself (one evaluation; with an l1 penalty the last solve's, which holds that term)."""
    var eps = loss.loss_words[0]
    var stage_param = param
    var ret = OPT_MAX_ITERS_REACHED
    num_iters = 0
    for stage in range(QN_SMOOTH_STAGES):  # driver-loop: over the smoothing widths
        loss.loss_words = qn_loss_words(eps, stage)
        stage_param.max_iterations = param.max_iterations - num_iters
        var iters = 0
        ret = qn_minimize(
            ctx, w0, fx, iters, loss, l1, stage_param, loss.dims.n_param, trace, history
        )
        num_iters += iters
        if num_iters >= param.max_iterations:
            if stage + 1 < QN_SMOOTH_STAGES:
                ret = OPT_MAX_ITERS_REACHED
            break
    loss.loss_words = qn_loss_words(eps)
    if l1 == Float32(0.0):
        var grad = ctx.enqueue_create_buffer[DType.float32](loss.dims.n_param)
        fx = loss.evaluate(ctx, w0, grad)
        _ = len(grad)  # (alive past the evaluation's wait)
    return ret


def qn_fit_x[SP: Bool = False](
    ctx: DeviceContext,
    pams: QNParams,
    var x: DeviceBuffer[DType.float32],
    var y: DeviceBuffer[DType.float32],
    n_rows: Int,
    n_cols: Int,
    n_classes: Int,
    mut w0: DeviceBuffer[DType.float32],
    mut fx: Float32,
    mut num_iters: Int,
    has_sample_weight: Bool,
    mut trace: IdentityTrace,
    svr_eps: Float32 = Float32(0.0),
    var sample_weight: Optional[DeviceBuffer[DType.float32]] = None,
    var sparse: Optional[QnSparseX] = None,
) raises -> Int:
    """`qn_fit_x_shared` of a fit that shares its X with no other."""
    var shards = List[GradientColumnShard]()
    return qn_fit_x_shared[SP](
        ctx, pams, x^, y^, n_rows, n_cols, n_classes, w0, fx, num_iters, has_sample_weight, trace, svr_eps,
        sample_weight^, sparse^, shards,
    )


def qn_fit_x_shared[SP: Bool](
    ctx: DeviceContext,
    pams: QNParams,
    var x: DeviceBuffer[DType.float32],
    var y: DeviceBuffer[DType.float32],
    n_rows: Int,
    n_cols: Int,
    n_classes: Int,
    mut w0: DeviceBuffer[DType.float32],
    mut fx: Float32,
    mut num_iters: Int,
    has_sample_weight: Bool,
    mut trace: IdentityTrace,
    svr_eps: Float32,
    var sample_weight: Optional[DeviceBuffer[DType.float32]],
    var sparse: Optional[QnSparseX],
    mut shards: List[GradientColumnShard],
) raises -> Int:
    """`shards`: X's columns on a plan's devices (`gradient_columns`), the
    objective's while it is solved and the caller's again after: the next fit
    of the same X, rows and target count sends no column. Empty: made here.

    `qn_fit_x`, `qn.cuh:89-174`: the loss switch. Every arm is their
    `ASSERT` on `C`, the objective with `n_targets` (`:106`), `qn_fit`, and
    the three closing card stages (`qn.coef`, `qn.n_iter`, `qn.retcode`).

    `SP` (cuML's `qnFitSparse`): X is `sparse`, transposed for the gradient
    (`QnSparseX.transpose`), and `x` one unread float.

    `has_sample_weight` (lane sk-kernels): `sample_weight` holds `n_rows`
    per-row weights on the device, installed into the objective
    (`GLMWithData.set_sample_weight`, the weighted arm of `getLossAndDZ`)."""
    if has_sample_weight and not sample_weight:
        raise Error("qn: has_sample_weight is set but no sample_weight buffer was given")
    if not has_sample_weight and sample_weight:
        raise Error("qn: a sample_weight buffer was given with has_sample_weight unset")
    comptime if SP:
        if not sparse:
            raise Error("mojolearn: internal error (please report it): a sparse quasi-Newton fit was given no sparse X")
    # `qn.cuh:54-59` -- here rather than in `qn_fit` because the objective
    # struct carries it.
    var l2 = Float32(pams.penalty_l2)
    if pams.penalty_normalized:
        l2 = l2 / Float32(n_rows)
    # `qn.cuh:106`: `n_targets = qn_is_classification(loss) && C == 2 ? 1 : C`.
    var n_targets = 1 if (qn_is_classification(pams.loss) and n_classes == 2) else n_classes

    if pams.loss == QN_LOSS_LOGISTIC:
        if n_classes != 2:
            raise Error("QN solver: logistic loss invalid C: the class count C must be 2")
        var dims = GLMDims.make(1, n_cols, pams.fit_intercept, Float32(pams.intercept_scaling))
        var obj = GLMWithData[SP](ctx, x^, y^, n_rows, dims, QN_LOSS_LOGISTIC, l2, Float32(0.0), sparse^)
        if sample_weight:
            obj.set_sample_weight(sample_weight.take())
        swap(obj.column_shards, shards)
        var ret = qn_fit(ctx, pams, obj, w0, fx, num_iters, trace)
        swap(obj.column_shards, shards)
        trace.record_device[DType.float32](ctx, "qn.coef", w0, dims.n_param)
        var ints = List[Int32]()
        ints.append(Int32(num_iters))
        trace.record_list_i32("qn.n_iter", ints)
        var rc = List[Int32]()
        rc.append(Int32(ret))
        trace.record_list_i32("qn.retcode", rc)
        return ret
    elif pams.loss == QN_LOSS_SQUARED:
        if n_classes != 1:
            raise Error("QN solver: squared loss invalid C: the class count C must be 1")
        return _qn_fit_loss[SP](
            ctx, pams, x^, y^, n_rows, n_cols, n_targets, w0, fx, num_iters,
            trace, QN_LOSS_SQUARED, "QN_LOSS_SQUARED", l2, svr_eps, sample_weight^, sparse^, shards,
        )
    elif pams.loss == QN_LOSS_SOFTMAX:
        if not (n_classes > 2):
            raise Error("QN solver: softmax invalid C: the class count C must be above 2")
        return _qn_fit_loss[SP](
            ctx, pams, x^, y^, n_rows, n_cols, n_targets, w0, fx, num_iters,
            trace, QN_LOSS_SOFTMAX, "QN_LOSS_SOFTMAX", l2, svr_eps, sample_weight^, sparse^, shards,
        )
    elif pams.loss == QN_LOSS_CRAMMER_SINGER:
        if not (n_classes > 2):
            raise Error("QN solver: Crammer-Singer invalid C: the class count C must be above 2")
        return _qn_fit_loss[SP](
            ctx, pams, x^, y^, n_rows, n_cols, n_targets, w0, fx, num_iters,
            trace, QN_LOSS_CRAMMER_SINGER, "QN_LOSS_CRAMMER_SINGER", l2, svr_eps, sample_weight^, sparse^, shards,
        )
    elif pams.loss == QN_LOSS_SVC_L1:
        if n_classes != 2:
            raise Error("QN solver: SVC-L1 loss invalid C: the class count C must be 2")
        return _qn_fit_loss[SP](
            ctx, pams, x^, y^, n_rows, n_cols, n_targets, w0, fx, num_iters,
            trace, QN_LOSS_SVC_L1, "QN_LOSS_SVC_L1", l2, svr_eps, sample_weight^, sparse^, shards,
        )
    elif pams.loss == QN_LOSS_SVC_L2:
        if n_classes != 2:
            raise Error("QN solver: SVC-L2 loss invalid C: the class count C must be 2")
        return _qn_fit_loss[SP](
            ctx, pams, x^, y^, n_rows, n_cols, n_targets, w0, fx, num_iters,
            trace, QN_LOSS_SVC_L2, "QN_LOSS_SVC_L2", l2, svr_eps, sample_weight^, sparse^, shards,
        )
    elif pams.loss == QN_LOSS_SVR_L1:
        if n_classes != 1:
            raise Error("QN solver: SVR-L1 loss invalid C: the class count C must be 1")
        return _qn_fit_loss[SP](
            ctx, pams, x^, y^, n_rows, n_cols, n_targets, w0, fx, num_iters,
            trace, QN_LOSS_SVR_L1, "QN_LOSS_SVR_L1", l2, svr_eps, sample_weight^, sparse^, shards,
        )
    elif pams.loss == QN_LOSS_SVR_L2:
        if n_classes != 1:
            raise Error("QN solver: SVR-L2 loss invalid C: the class count C must be 1")
        return _qn_fit_loss[SP](
            ctx, pams, x^, y^, n_rows, n_cols, n_targets, w0, fx, num_iters,
            trace, QN_LOSS_SVR_L2, "QN_LOSS_SVR_L2", l2, svr_eps, sample_weight^, sparse^, shards,
        )
    elif pams.loss == QN_LOSS_ABS:
        if n_classes != 1:
            raise Error("QN solver: abs loss (L1) invalid C: the class count C must be 1")
        return _qn_fit_loss[SP](
            ctx, pams, x^, y^, n_rows, n_cols, n_targets, w0, fx, num_iters,
            trace, QN_LOSS_ABS, "QN_LOSS_ABS", l2, svr_eps, sample_weight^, sparse^, shards,
        )
    else:
        raise Error(
            "QN solver: unknown loss function type (id = " + String(pams.loss) + "); the ids are 0 to 8"
        )


def _qn_fit_loss[SP: Bool](
    ctx: DeviceContext,
    pams: QNParams,
    var x: DeviceBuffer[DType.float32],
    var y: DeviceBuffer[DType.float32],
    n_rows: Int,
    n_cols: Int,
    n_targets: Int,
    mut w0: DeviceBuffer[DType.float32],
    mut fx: Float32,
    mut num_iters: Int,
    mut trace: IdentityTrace,
    loss_id: Int,
    loss_name: StaticString,
    l2: Float32,
    svr_eps: Float32,
    var sample_weight: Optional[DeviceBuffer[DType.float32]],
    var sparse: Optional[QnSparseX],
    mut shards: List[GradientColumnShard],
) raises -> Int:
    """One `case` of the switch for the seven non-logistic losses: the
    objective at `n_targets`, `qn_fit`, the closing card stages -- the
    logistic arm above character for character, parameterized. The `w0`
    length guard is ours: theirs takes a raw pointer and cannot check it;
    a `w0` sized for one target handed to the softmax arm would be read
    past its end."""
    var dims = GLMDims.make(n_targets, n_cols, pams.fit_intercept, Float32(pams.intercept_scaling))
    if len(w0) < dims.n_param:
        raise Error(
            "qn: " + String(loss_name) + " needs w0 of n_param = C * dims = "
            + String(dims.n_param) + " floats (C = " + String(n_targets)
            + ", dims = " + String(dims.dims) + "), got " + String(len(w0))
        )
    var obj = GLMWithData[SP](ctx, x^, y^, n_rows, dims, loss_id, l2, svr_eps, sparse^)
    if sample_weight:
        obj.set_sample_weight(sample_weight.take())
    swap(obj.column_shards, shards)
    var ret = qn_fit(ctx, pams, obj, w0, fx, num_iters, trace)
    swap(obj.column_shards, shards)
    trace.record_device[DType.float32](ctx, "qn.coef", w0, dims.n_param)
    var ints = List[Int32]()
    ints.append(Int32(num_iters))
    trace.record_list_i32("qn.n_iter", ints)
    var rc = List[Int32]()
    rc.append(Int32(ret))
    trace.record_list_i32("qn.retcode", rc)
    return ret


def qn_decision_function(
    ctx: DeviceContext,
    pams: QNParams,
    mut x: DeviceBuffer[DType.float32],
    n_rows: Int,
    n_cols: Int,
    mut params: DeviceBuffer[DType.float32],
    mut scores: DeviceBuffer[DType.float32],
    n_classes: Int = 1,
) raises:
    """`qn_decision_function`, `qn.cuh:216-228`: `scores = W X^T + b`, with
    `n_targets = qn_is_classification(loss) && C == 2 ? 1 : C` (`:213`),
    so `scores` is `n_targets x N` column-major (`scores[c + C*i]`). The
    default `n_classes = 1` is the one-target shape every existing caller
    (binary logistic, the regressions) wants; the softmax caller passes
    its `C`."""
    var n_targets = 1 if (qn_is_classification(pams.loss) and n_classes == 2) else n_classes
    var dims = GLMDims.make(n_targets, n_cols, pams.fit_intercept)
    var w_weights = ctx.enqueue_create_buffer[DType.float32](n_targets * n_cols)
    ctx.synchronize()
    linear_fwd(ctx, scores, x, params, w_weights, n_rows, dims)
    ctx.synchronize()
    _ = w_weights^


def qn_decision_function_sparse(
    ctx: DeviceContext,
    mut x: QnSparseX,
    mut params: DeviceBuffer[DType.float32],
    mut scores: DeviceBuffer[DType.float32],
    fit_intercept: Bool,
    n_targets: Int,
) raises:
    """`qn_decision_function` of a sparse X (`n_targets` 1 or the classes of
    a joint fit): the same scores layout. Enqueued."""
    linear_fwd_sparse(ctx, scores, x, params, GLMDims.make(n_targets, x.cols, fit_intercept))
