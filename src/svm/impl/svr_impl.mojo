# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`svrFit` / `svrPredict`, the epsilon-SVR entry points, dense FP32.

Reference: `cuml/cpp/src/svm/svr_impl.cuh` + `svr.cu` (cuML v26.08.00):
`svrFitX` (dense) and the `SVR` class's `fit`. NOT implemented: `svrFitSparse`
and the CSR arms, which this surface has no shape for at all, and the
PRECOMPUTED kernel and the weighted `InitPenalty` arm behind
`sample_weight`, which `check_rung1_scope` refuses by name.

WHAT `svrFit` IS, AND WHAT IT IS NOT
------------------------------------
It is SHORTER than `svcFit`, and that is the reference shape rather than a
gap here. `svr_impl.cuh:68` hands `y` straight to `SmoSolver::Solve`, so
there is no `getUniquelabels`, no `getOvrlabels` and no `ovr_labels_kernel`
on this path. The targets ARE the solver's `y`, continuous, and every
difference between the two problems then lives inside the solver where the
gates can see it:

    SvrInit             `f = +-epsilon - y`, and the `+-1` label vector the
                        rest of the solver reads (`smosolver.mojo:129`)
    n_train = 2 * n_rows the alpha+ / alpha- domain (`smosolver.mojo:443`,
                        `workingset.mojo:138`, `results.mojo:133`)
    UpdateF twice        the second gemv at `f + n_rows`
    CombineCoefs         the add arm folding the two alpha halves down to
                        `n_rows` coefficients (`results.mojo:71`)
    GetVecIndices        `ws_idx % n_rows` in `ws_idx_mod_svr`

THE MODEL IS n_rows WIDE, NOT 2 * n_rows WIDE, AND THAT IS THE ONE FACT A
CALLER HAS TO KNOW. The doubled domain is INTERNAL. `Results` folds the two
halves in `combine_coefs` and then selects over `self.n_rows`
(`results.mojo:124-130` writes that out), so `dual_coefs`, `support_idx` and
`support_matrix` come back exactly the shapes `svcFit` produces and the
worst case is `n_rows`, `n_rows` and `n_rows * n_cols`. A caller sizing
output buffers at `2 * n_rows` would be allocating a second copy of nothing.

PREDICTION IS `svcPredict` WITH THE CLASS EPILOGUE OFF, and that is
the reference's arrangement too: `SVR` inherits `SVMBase::predict`, which calls
`svcPredict(..., predict_class = false)`. There is no second decision
kernel to implement. `svr_predict` below is a named wrapper so a reader of the
regression path does not have to know that, and so the `predict_class =
true` arm cannot be reached from a regressor by passing a flag.

`model.unique_labels` CARRIES TWO DUMMY VALUES ON THIS PATH. A regressor
has no classes; `n_classes` is set to 0 to say so. But `decision_kernel`
takes `unique_labels[0]` and `[1]` as launch arguments whatever
`predict_class` is, so the list must have two entries or the launch cannot
be spelled. They are `-1` and `+1`, they are never read at
`predict_class = false`, and `svr_predict` is the only caller.
"""

from max.gpu.host import DeviceContext

from core.device_plan import DevicePlan, plan_for_single
from core.identity_trace import IdentityTrace
from svm.impl.nu_rule import nu_svr_start
from svm.impl.nu_start_device import nu_svr_start_there
from svm.impl.smosolver import SmoSolver, SmoThere, SmoTrace
from svm.impl.svc_impl import svc_predict, svm_fit_bounds, svm_fit_device_x, svm_fit_rows
from model_selection.device_query_x import QueryFold
from svm.impl.svm_parameter import (
    EPSILON_SVR,
    NU_SVR,
    KernelParams,
    SvmModel,
    SvmParameter,
    check_finite_list,
    check_kernel_shape,
    check_rung1_scope,
    svm_is_svr,
)


def svr_fit_borrowed[SLOTS: Bool = False](
    ctx: DeviceContext,
    x_addr: Int,
    fold: QueryFold,
    targets_host: List[Float32],
    n_rows: Int,
    n_cols: Int,
    param: SvmParameter,
    mut kp: KernelParams,
    mut card: IdentityTrace,
    mut trace: SmoTrace,
    mut status: List[Int32],
    scale_gamma: Bool,
    has_sample_weight: Bool = False,
    kernel_tile_byte_limit: Int = 1 << 30,
    block_solve_threads: Int = 0,
    record_iterations: Bool = False,
    scratch_pad: Int = 0,
    scratch_poison: Float32 = 0.0,
    c_rows: List[Float32] = List[Float32](),
    plan: DevicePlan = plan_for_single(),
    targets_word: Int = 0,
    c_word: Int = 0,
) raises -> SvmModel:
    """`svrFit(handle, X, n_rows, n_cols, y, param, kernel_params, model,
    sample_weight)`. Returns the model (host values); `trace` receives the
    iteration record, empty unless `record_iterations`.

    X (lane a8a) is the caller's row-major `n_rows x n_cols` float32 words
    at `x_addr`, copied to the device ONCE, or the cross-validation fold
    `fold` gathered there (`svm_fit_device_x`; `ctx` is then the fold
    store's context). The former list form copied X into a host List
    element by element, walked it serially for finiteness and copied it
    into a pinned stage before the device copy. X's finite and range words
    come back on the stream with the targets' upload drain: `status`
    receives them (0, 0: finite and in range) and a flagged X returns the
    unsolved model, which the door refuses in admit_x's wording.
    gamma='scale' (`scale_gamma`) is resolved from the device copy into
    `kp.gamma`.

    `targets_host` holds CONTINUOUS TARGETS, one per row. Nothing validates
    them as a label pair and nothing sorts them, because the reference does
    neither. What IS checked is every cell finite (the door refuses a
    non-finite y first, in scikit-learn's wording), for the same reason the
    classifier checks its labels: a NaN target lands in `svm.init.f` on the
    first recorded stage with a vendor-specific payload. `SLOTS` (lane
    w1090f): the targets are in the device slot `targets_word` names and the
    per-row bounds in `c_word`'s (0: C each), tested there by the caller;
    the lists are empty, and without `SLOTS` the two words are not read.

    The body is `svc_fit` minus the two label kernels and plus nothing.
    `svm/checks/svc_check.mojo::_run_svr_device` is the fit this was lifted
    from, and it is the fit the TWO SVR DEVICE GATES ran against
    (`check_svr_device_matches_oracle` over six regression fixtures and
    `check_svr_device_is_launch_invariant` over five arms). The 24 host
    gates beside them check the same solve through `smo_oracle.mojo` and
    never touch a `DeviceContext`.
    """
    if n_cols <= 0:
        raise Error("Parameter n_cols: number of columns cannot be less than one")
    if n_rows <= 0:
        raise Error("Parameter n_rows: number of rows cannot be less than one")
    comptime if not SLOTS:
        if len(targets_host) != n_rows:
            raise Error("svr_fit: x / y sizes do not match n_rows x n_cols")
    if x_addr == 0 and not fold.active():
        raise Error("svr_fit: X has a null address")
    if not svm_is_svr(param.svmType):
        raise Error(
            "svr_fit: svmType must be EPSILON_SVR (" + String(EPSILON_SVR) + ") or NU_SVR ("
            + String(NU_SVR) + "), got " + String(param.svmType)
        )
    check_rung1_scope(param, kp, has_sample_weight)
    check_kernel_shape(kp, n_rows, n_cols)
    # TOMBSTONE: the host List copy of X and its serial check_finite_list walk (DEVIATION 636 text) removed 2026-11-09 by lane a8a-device-x-fit-svm-gp-krr: one copy to the device, the finite word on the stream; recoverable at 0ce88411d3 (docs/TOMBSTONES.md).
    comptime if not SLOTS:
        check_finite_list(targets_host, "labels")

    var model = SvmModel()
    # A REGRESSOR HAS NO CLASSES. The two entries below exist so that
    # `decision_kernel`'s launch can be spelled at all; see the module
    # docstring. `n_classes = 0` is what says the pair means nothing.
    model.n_classes = 0
    var dummy_labels: List[Float32] = [Float32(-1.0), Float32(1.0)]
    model.unique_labels = dummy_labels^
    card.header(
        "svm.svr_fit n_rows=" + String(n_rows) + " n_cols=" + String(n_cols)
        + " kernel=" + String(kp.kernel) + " C=" + String(param.C)
        + " epsilon=" + String(param.epsilon) + " nu=" + String(param.nu)
        + " tol=" + String(param.tol)
    )

    var qx = svm_fit_device_x(ctx, x_addr, fold, n_rows, n_cols, kp, scale_gamma)
    var yv = svm_fit_rows[SLOTS](ctx, targets_host, targets_word, n_rows)
    ctx.synchronize()
    status = [qx.finite_word(), qx.range_word()]
    if status[0] != 0 or status[1] != 0:
        _ = yv^
        _ = qx^
        return model^
    card.record_device[DType.float32](ctx, "svm.input.x", qx.x, n_rows * n_cols)
    card.record_device[DType.float32](ctx, "svm.input.y", yv, n_rows)

    var smo = SmoSolver(
        ctx, plan, param, kp, n_rows, n_cols, kernel_tile_byte_limit,
        block_solve_threads, record_iterations, scratch_pad, scratch_poison,
        c_rows,
    )
    comptime if SLOTS:
        # (lane w1090f) the bounds, and a nu problem's start, in device buffers
        var bounds = svm_fit_bounds(ctx, c_word, Float32(param.C), n_rows)
        smo.there.append(SmoThere(bounds.copy()))
        if param.svmType == NU_SVR:
            smo.there[0].start.append(nu_svr_start_there(ctx, yv, bounds, n_rows, param.nu))
            smo.solve[True, True](ctx, qx.x, yv, model, card, param.max_iter, param.max_outer_iter)
        else:
            smo.solve[False, True](ctx, qx.x, yv, model, card, param.max_iter, param.max_outer_iter)
        _ = bounds^
    else:
        if param.svmType == NU_SVR:
            smo.start = nu_svr_start(n_rows, Float32(param.C), c_rows, param.nu)
            smo.solve[True](ctx, qx.x, yv, model, card, param.max_iter, param.max_outer_iter)
        else:
            smo.solve[False](ctx, qx.x, yv, model, card, param.max_iter, param.max_outer_iter)
    model.n_cols = n_cols
    ctx.synchronize()
    trace = smo.trace^
    smo.trace = SmoTrace()
    _ = qx^
    _ = yv^
    return model^


def svr_predict(
    ctx: DeviceContext,
    model: SvmModel,
    x_host: List[Float32],
    n_rows: Int,
    n_cols: Int,
    kp: KernelParams,
    buffer_size_mib: Float64,
    mut card: IdentityTrace,
    plan: DevicePlan = plan_for_single(),
    out_word: Int = 0,
) raises -> List[Float32]:
    """`SVR::predict`, which the reference reaches through `SVMBase::predict` and
    therefore through `svcPredict(..., predict_class = false)`. One value
    per row, `sum_j K(x, sv_j) dual_j + b`, the regression estimate.

    There is no `predict_class` argument HERE on purpose. The class
    epilogue is meaningless on a regressor and a flag would let a caller
    ask for it.
    """
    return svc_predict(
        ctx, model, x_host, n_rows, n_cols, kp, buffer_size_mib, False, card,
        plan, out_word,
    )
