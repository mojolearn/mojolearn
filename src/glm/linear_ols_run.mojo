# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""LinearRegression fit orchestration over native buffers and solver entries."""
from core.hostptr import f32_ptr
from glm.linear_fit_types import (
    LinearFitRequest, LinearFitResult, LinearOlsPlan, LF_FLAGS, LF_MODE,
    LF_PREP, LF_OLS, LF_OLS_RESIDENT, LF_HAS_OLS_RESIDENT, LF_PAIRED_MEANS,
    LinearFactor,
)
from glm.linear_model_state import LINEAR_FACTOR_R
from glm.linear_tsqr_run import linear_tsqr_solve
from glm.linear_fit_run import linear_prep_x_out, linear_prep_x_in, linear_prep_y_out, linear_prep_y_in
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_call import native_descriptor_call
from core.lm_finish import lm_intercept
from x_decomp.descriptor_schema import XD_MODE, XD_VENDOR, XD_FLAGS, XD_TSQR_R, XD_OLS_TSQR_R


def linear_ols_rows_refuse(rows: Int, cols: Int, estimator: String) raises:
    """LinearRegression's sample-count refusal, in the estimator's words.
    The public adapter calls it where the old door's plan raised it (before
    the sample weights are admitted); `linear_ols_plan` calls it too."""
    if rows < 2:
        raise Error(estimator + " cannot be fit on n_samples=" + String(rows) + ": Found array with " + String(rows)
            + " sample(s) (shape=(" + String(rows) + ", " + String(cols) + ")) while a minimum of 2 is required.")


def linear_ols_plan(entry: NativeDescriptorCall, rows: Int, cols: Int, estimator: String) raises -> LinearOlsPlan:
    linear_ols_rows_refuse(rows, cols, estimator)
    var flags = native_descriptor_call(entry, LF_FLAGS, [], [], [])
    # This is TSQR's factorization width limit, not a benchmark shape.
    var tsqr = cols >= 1 and cols + 1 <= 512 and rows >= cols + 1 and not (flags & LF_HAS_OLS_RESIDENT)
    var mode = native_descriptor_call(entry, LF_MODE, [], [], []) if tsqr else 0
    return LinearOlsPlan(flags, tsqr, mode)


def linear_ols_one_entry(plan: LinearOlsPlan, decomp: NativeDescriptorCall, center: Bool, weighted: Bool) raises -> Bool:
    """True when the fit takes the decomposition entry's one-entry centered
    TSQR (XD_FLAGS bit 1), which also tests X's words on upload. Probed once
    per fit; the caller stores it on `plan.one_entry` for `linear_ols_run`."""
    if not (plan.tsqr and center and not weighted):
        return False
    return (native_descriptor_call(decomp, XD_FLAGS, [], [], []) & 1) != 0


def _r_kept(mut result: LinearFitResult, side: Int, mut r: List[Float32]):
    """The TSQR's R moved into the result after its last read (audit w1107a; `LinearFactor`)."""
    result.factor.form = LINEAR_FACTOR_R
    result.factor.side = side
    swap(result.factor.words, r)


@no_inline
def _gram_solve(entry: NativeDescriptorCall, operation: Int, var addresses: List[Int], ints: List[Int],
                floats: List[Float64], mut factor: LinearFactor) raises:
    """LF_OLS or LF_OLS_RESIDENT, whose last address (the caller's 0) becomes `factor`'s. Out of line, so that `factor` is
    real memory across the entry's call (core/native_descriptor_call.mojo `native_descriptor_call_spans`)."""
    addresses[len(addresses) - 1] = Int(MutPointer(to=factor))
    _ = native_descriptor_call(entry, operation, addresses, ints, floats)


def linear_ols_run(entry: NativeDescriptorCall, decomp: NativeDescriptorCall,
    request: LinearFitRequest, plan: LinearOlsPlan, vendor: Int) raises -> LinearFitResult:
    """The least squares of one target. The result takes what the coefficients were solved by where the solve let it go
    (`LinearFitResult.factor`): the TSQR's R, or the Gram matrix's eigendecomposition where it lies. Nothing is copied."""
    var rows = request.rows
    var cols = request.cols
    var center = request.intercept
    var weighted = request.weights != 0
    var ymean = List[Float64](length=1, fill=0.0)
    var ignored_mean = List[Float32](length=cols if not center else 0, fill=0.0)
    var mean_address = request.mean if center else Int(ignored_mean.unsafe_ptr())
    var result = LinearFitResult()
    var done = False
    try:
        # THE FOLD X WORD (core/fold_x_device.mojo; `request.x < 0`): every
        # route below reads it on the device (lane vdf-scope-linear3): the
        # resident OLS and LF_OLS uploads and the one-entry TSQR through
        # `fold_x_fill`, LF_PREP's centering and row scaling
        # (glm/impl/center_device.mojo), the uncentered XD_TSQR_R
        # (x_decomp/device.mojo `tsqr_factor`). LF_PREP of a fold X keeps the prepared X
        # ON THE DEVICE (lane vdf-scope-linear4, glm/impl/ols_prep_device.mojo):
        # a fold store slot whose word lands at `request.prep_slot`; the TSQR or
        # LF_OLS reads it (fold_x_fill) and the member frees it after the fit.
        if plan.flags & LF_HAS_OLS_RESIDENT and not weighted:
            _gram_solve(entry, LF_OLS_RESIDENT,
                [request.x, request.y, request.coef, mean_address, Int(ymean.unsafe_ptr()), 0],
                [rows, cols, Int(center)], [0.0], result.factor)
            done = True
        if plan.tsqr:
            if native_descriptor_call(decomp, XD_VENDOR, [], [], []) != vendor:
                raise Error("RuntimeError: TSQR vendor differs from selected execution")
            if native_descriptor_call(decomp, XD_MODE, [], [], []) != plan.numeric_mode:
                raise Error("RuntimeError: TSQR numeric mode differs from selected execution")
        if not done and plan.tsqr and center and not weighted:
            if plan.one_entry:
                var ra = List[Float32](length=(cols + 1) * (cols + 1), fill=0.0)
                _ = native_descriptor_call(decomp, XD_OLS_TSQR_R,
                    [request.x, request.y, Int(ra.unsafe_ptr()), request.mean, Int(ymean.unsafe_ptr())],
                    [rows, cols], [])
                linear_tsqr_solve(Int(ra.unsafe_ptr()), cols, request.coef, decomp)
                _r_kept(result, cols + 1, ra)  # (read through its address until here)
                done = True
        if not done:
            var prepare = center or weighted
            var work_x = List[Float32](unsafe_uninit_length=rows * cols if prepare and request.x >= 0 else 0)
            # (audit w1090b: no host scratch for a y in a slot, whose prepared words stay in one: `linear_prep_y_out`; the
            # TSQR and LF_OLS read its word as they read the prepared X's)
            var work_y = List[Float32](unsafe_uninit_length=rows if prepare and request.y >= 0 else 0)
            var xm64 = List[Float64](length=cols if prepare else 0, fill=0.0)
            var ym32 = List[Float32](length=1 if prepare else 0, fill=0.0)
            var x_address = request.x
            var y_address = request.y
            try:
                if prepare:
                    x_address = linear_prep_x_out(request, Int(work_x.unsafe_ptr()))
                    y_address = linear_prep_y_out(request, Int(work_y.unsafe_ptr()))
                    var mode = 2 if weighted else (1 if plan.flags & LF_PAIRED_MEANS else 0)
                    _ = native_descriptor_call(entry, LF_PREP,
                        [request.x, request.y, request.weights, x_address, y_address,
                         Int(xm64.unsafe_ptr()), mean_address, Int(ymean.unsafe_ptr()), Int(ym32.unsafe_ptr())],
                        [rows, cols, Int(center), mode], [])
                    x_address = linear_prep_x_in(request, x_address)
                    y_address = linear_prep_y_in(request, y_address)
                if plan.tsqr:
                    var ra = List[Float32](length=(cols + 1) * (cols + 1), fill=0.0)
                    _ = native_descriptor_call(decomp, XD_TSQR_R,
                        [x_address, y_address, Int(ra.unsafe_ptr())], [rows, cols, 1, 0], [])
                    linear_tsqr_solve(Int(ra.unsafe_ptr()), cols, request.coef, decomp)
                    _r_kept(result, cols + 1, ra)  # (read through its address until here)
                else:
                    _gram_solve(entry, LF_OLS, [x_address, y_address, request.coef, 0], [rows, cols], [], result.factor)
            finally:
                _ = work_x
                _ = work_y
                _ = xm64
                _ = ym32
        if center:
            result.ymean = ymean[0]
            result.intercept = lm_intercept(f32_ptr(request.mean), f32_ptr(request.coef), cols, result.ymean)
    finally:
        _ = ymean
        _ = ignored_mean
    return result^
