# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""LinearRegression / Ridge general-route preparation in one native call
(the device column; `glm/host/ols_prep_host.mojo` is the host column).

ne2-g-linear (N403): `bindings/classical_ols.mojo` and
`bindings/classical_ridge.mojo` made one binding crossing per step (weight
sum, weighted row scale, column sums, means finish, the y twins, two
centerings, the weight roots and two row scalings). This function runs the
same typed steps (`glm/impl/center_device.mojo`, `glm/impl/lm_finish.mojo`,
`core/py2mojo_rows.mojo` ROWS_SQRT_F32) in the same order on the same words,
so the prepared X and y, the means and the y mean keep their bits.

means_mode: OLS_PREP_SEPARATE (column sums of X, then of y),
OLS_PREP_PAIRED (`col_sums_pair_device`, the lm_classical_stats route),
OLS_PREP_WEIGHTED (sample-weighted means; w required).
"""
from max.gpu.host import DeviceContext

from glm.py2mojo_rows import ROWS_SQRT_F32, rows_call, rows_device
from x_decomp.center_device import center_device, col_sums_device, col_sums_pair_device, scale_rows_device
from core.lm_finish import lm_means_finish
from core.fold_x_device import fold_x_new, fold_x_release

comptime OLS_PREP_SEPARATE = 0
comptime OLS_PREP_PAIRED = 1
comptime OLS_PREP_WEIGHTED = 2


def _f64p(address: Int) -> MutPointer[Float64, MutUntrackedOrigin]:
    return MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=address)


def _f32p(address: Int) -> MutPointer[Float32, MutUntrackedOrigin]:
    return MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address)


def ols_prep_device(
    ctx: DeviceContext, x: Int, y: Int, w: Int, work_x: Int, work_y: Int,
    xm64: Int, xm32: Int, ym64: Int, ym32: Int,
    rows: Int, cols: Int, intercept: Bool, means_mode: Int,
) raises:
    """work_x (rows x cols) and work_y (rows) float32: X and y centered by
    their (weighted) means when `intercept`, then each row scaled by
    sqrt(w) when w != 0. xm64/xm32 (cols) and ym64/ym32 (1) receive the
    binary64 means and their float32 roundings when `intercept`. For a fold
    X (x < 0) work_x names one host Int64 that receives the prepared X's
    fold word (see the body); for a y in a slot (y < 0) work_y names one
    that receives the prepared y's."""
    if rows <= 0 or cols <= 0:
        raise Error("ols_prep: rows and cols must be positive")
    var weighted = w != 0
    if not intercept and not weighted:
        raise Error("ols_prep: nothing to prepare (no intercept, no sample weights)")
    if means_mode == OLS_PREP_WEIGHTED and not weighted:
        raise Error("ols_prep: weighted means need sample weights")
    # Host scratch: the binary64 sums (as words), one row-scaled copy for the
    # weighted means and the centered copies before the root scaling.
    # A FOLD X (x < 0, THE FOLD X WORD, core/fold_x_device.mojo; lane
    # vdf-scope-linear4): the X-shaped scratch and the prepared X are slots
    # of the fold store, so X never visits the host: work_x then names ONE
    # host Int64 that receives the prepared X's fold word (the caller hands
    # it to the solve entry, which reads it through fold_x_fill, and frees
    # the slot). Same kernels on the same words: the same prepared bits.
    var slot_x = x < 0
    # A y IN A SLOT (y < 0; audit w1090b, core/member_abi.mojo MEMBER_DEVICE_Y_FIT: a session's targets lent beside its X):
    # the prepared y stays on the device as the prepared X does. work_y then names ONE host Int64 that receives its fold
    # word; the solve entry reads it through fold_x_fill and the member frees the slot. Before, the centered y was written
    # to host words and uploaded again by the solve, a round trip nothing counted. One compare for a host y
    var slot_y = y < 0
    # THE WEIGHTED PREPARATION OF A y OR OF WEIGHTS IN A SLOT (lane w1090c; MEMBER_DEVICE_W_FIT): its scratch stays on the
    # device too. y times the weights and the centered y (`ty`) are a slot for a y in a slot, and the weights' roots are a
    # slot for weights in a slot (w < 0), so neither y's nor the weights' words come home between two launches (the audit's
    # slot kept the prepared y there; the weighted route still wrote y to host scratch on the way). The same kernels on
    # the same words. Two compares for a host y and host weights
    var slot_w = w < 0
    var out_y = work_y
    var sx = List[Float64](length=cols, fill=0.0)
    var sy = List[Float64](length=1, fill=0.0)
    var tx = List[Float32](length=rows * cols if weighted and not slot_x else 1, fill=0.0)
    var ty = List[Float32](length=rows if weighted and not slot_y else 1, fill=0.0)
    var root = List[Float32](length=rows if weighted and not slot_w else 0, fill=0.0)  # (host weights' roots)
    var sxa = Int(sx.unsafe_ptr())
    var sya = Int(sy.unsafe_ptr())
    var tx_at = Int(tx.unsafe_ptr())
    var ty_at = Int(ty.unsafe_ptr())
    var out_x = work_x
    # every slot made here, released on a refusal (no element, so no heap, for a host X, y and weights)
    var made = List[Int]()
    try:
        if slot_x:
            out_x = fold_x_new(ctx, rows * cols)
            made.append(out_x)
            if weighted:
                tx_at = fold_x_new(ctx, rows * cols)
                made.append(tx_at)
        if slot_y:
            out_y = fold_x_new(ctx, rows)
            made.append(out_y)
            if weighted:
                ty_at = fold_x_new(ctx, rows)
                made.append(ty_at)
        var cx = x
        var cy = y
        if intercept:
            if means_mode == OLS_PREP_WEIGHTED:
                # classical_weighted_means(x, w) then (y, w): sum(w), refusal,
                # x * w, its column sums, the weighted finish.
                var wsum = List[Float64](length=1, fill=0.0)
                col_sums_device(ctx, w, Int(wsum.unsafe_ptr()), rows, 1)
                var total = wsum[0]
                if total <= 0:
                    raise Error("sample_weight sums to zero")
                scale_rows_device(ctx, x, w, tx_at, rows, cols)
                col_sums_device(ctx, tx_at, sxa, rows, cols)
                lm_means_finish(_f64p(sxa), _f64p(xm64), _f32p(xm32), cols, rows, True, total)
                col_sums_device(ctx, w, Int(wsum.unsafe_ptr()), rows, 1)
                total = wsum[0]
                if total <= 0:
                    raise Error("sample_weight sums to zero")
                scale_rows_device(ctx, y, w, ty_at, rows, 1)
                col_sums_device(ctx, ty_at, sya, rows, 1)
                lm_means_finish(_f64p(sya), _f64p(ym64), _f32p(ym32), 1, rows, True, total)
                _ = wsum^
            elif means_mode == OLS_PREP_PAIRED:
                col_sums_pair_device(ctx, x, y, sxa, sya, rows, cols)
                lm_means_finish(_f64p(sxa), _f64p(xm64), _f32p(xm32), cols, rows, False, 0.0)
                lm_means_finish(_f64p(sya), _f64p(ym64), _f32p(ym32), 1, rows, False, 0.0)
            else:
                col_sums_device(ctx, x, sxa, rows, cols)
                lm_means_finish(_f64p(sxa), _f64p(xm64), _f32p(xm32), cols, rows, False, 0.0)
                col_sums_device(ctx, y, sya, rows, 1)
                lm_means_finish(_f64p(sya), _f64p(ym64), _f32p(ym32), 1, rows, False, 0.0)
            # classical_center: into the scratch when the root scaling follows,
            # else straight into the outputs.
            var dx = tx_at if weighted else out_x
            var dy = ty_at if weighted else out_y
            center_device(ctx, x, xm32, dx, rows, cols)
            center_device(ctx, y, ym32, dy, rows, 1)
            cx = dx
            cy = dy
        if weighted:
            # py2mojo_rows ROWS_SQRT_F32 over the weights, then the row scaling.
            var root_at = Int(root.unsafe_ptr())
            if slot_w:
                root_at = fold_x_new(ctx, rows)
                made.append(root_at)
            var call = rows_call(ROWS_SQRT_F32, rows, 1, w, root_at, 0, 0.0)
            rows_device(ctx, call)
            scale_rows_device(ctx, cx, root_at, out_x, rows, cols)
            scale_rows_device(ctx, cy, root_at, out_y, rows, 1)
            if slot_w:
                fold_x_release(ctx, root_at)
                _ = made.pop()  # (the roots' slot, the last one made: released above)
    except problem:
        for i in range(len(made)):  # small-loop(the slots made here: at most five, refusal path only)
            fold_x_release(ctx, made[i])
        raise problem^
    if slot_x:
        if weighted:
            fold_x_release(ctx, tx_at)
        MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=work_x)[] = Int64(out_x)
    if slot_y:
        if weighted:
            fold_x_release(ctx, ty_at)
        MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=work_y)[] = Int64(out_y)
    _ = sx^
    _ = sy^
    _ = tx^
    _ = ty^
    _ = root^
