# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ComBat on the GPU column (lane NEW-BIOMED, 2026-12-06): combat/combat.mojo's steps, each a kernel over the same
body of combat/combat_body.mojo (one cell per thread), so the words equal the host column's.

ONE UPLOAD, THE RESULTS DOWN ONCE. The table's words (Y, the design, the batch codes and grouping) go up once; every
n- or d-sized step runs on the device:
  Gram and cross products   one (column, column) or (column, feature) cell per thread, rows ascending
  solves                    one feature per thread (the factor uploaded once)
  grand mean, variances     one feature per thread
  covariates' mean, S       one (row, feature) cell per thread
  gamma_hat, delta_hat      one (batch, feature) cell per thread
  priors                    one batch per thread
  empirical Bayes           one (batch, feature) cell per thread per iteration, then one batch per thread for its
                            change; non-parametric one (batch, feature) cell per thread
  adjust                    one (row, feature) cell per thread, float32 out
THE HOST, per fit: the two Cholesky factors (q x q and b x b, from the downloaded Gram words: the same factor the
host column computes, combat/combat_work.mojo `combat_factor`), the d-sized zero-variance check (the pooled
variances come down once: they are a fitted block), the batches' b convergence flags once per iteration (the
driver loop), and the fitted blocks' download. No host loop over rows or features.

Module state: this file's DeviceContext slot (one per tier), nothing else.
"""
from std.math import pi
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.neural_context import process_ctx
from core.transfer import transfer_upload_ptr
from core.d64_words import dw, D64_ZERO, D64_ONE
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from combat.combat_body import (
    DP, IP, FP, gram_body, cross_body, solve_body, grand_body, varpool_body, modmean_body, standardize_body,
    delta_body, prior_body, eb_step_body, eb_change_body, eb_mean_only_body, nonparam_body, adjust_body,
)
from combat.combat_work import (
    CombatSpec, CombatDesign, CombatWork, combat_factor, combat_rank_check, combat_fix_zero_variance,
    combat_batch_counts, COMBAT_MAX_ITERATIONS,
)
from core.fold_x_device import fold_x_emit, fold_x_fill, fold_x_fill_i32
from core.soft_f64 import sf64_from_f32
from core.stable_radix_sort import (
    key_bits_for, stable_radix_bsum_len, stable_radix_counts_len, stable_radix_sort_pairs_u32,
)

comptime CB_TPB = 256

comptime _CB_DEVCTX_SLOT = (
    "MojolearnBiomedCombatContextIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
    else "MojolearnBiomedCombatContextFastV1"
)


from core.launch_words import launch_tid as _tid


def _grid(total: Int) -> Int:
    return (max(total, 1) + CB_TPB - 1) // CB_TPB


# ================================================================ kernels (one body each)


def k_cb_gram(design: DP, n: Int32, q: Int32, cols: Int32, gram: DP):
    var cell = _tid()
    if cell >= Int(cols) * Int(cols):
        return
    gram_body(cell, design, Int(n), Int(q), Int(cols), gram)


def k_cb_cross(design: DP, y: DP, n: Int32, q: Int32, cols: Int32, d: Int32, dst: DP):
    var cell = _tid()
    if cell >= Int(cols) * Int(d):
        return
    cross_body(cell, design, y, Int(n), Int(q), Int(cols), Int(d), dst)


def k_cb_solve(lower: DP, rhs: DP, m: Int32, d: Int32, dst: DP):
    var f = _tid()
    if f >= Int(d):
        return
    solve_body(f, lower, rhs, Int(m), Int(d), dst)


def k_cb_grand(b_hat: DP, d: Int32, b: Int32, counts: DP, n: Int32, has_ref: Int32, ref_i: Int32, grand: DP):
    var f = _tid()
    if f >= Int(d):
        return
    grand_body(f, b_hat, Int(d), Int(b), counts, Int(n), has_ref != 0, Int(ref_i), grand)


def k_cb_varpool(design: DP, y: DP, b_hat: DP, q: Int32, d: Int32, rows: IP, count: Int32, var_out: DP):
    var f = _tid()
    if f >= Int(d):
        return
    varpool_body(f, design, y, b_hat, Int(q), Int(d), rows, Int(count), var_out)


def k_cb_standardize(design: DP, b_hat: DP, y: DP, grand: DP, var_in: DP, n: Int32, q: Int32, d: Int32, b: Int32,
                     mod_out: DP, s_out: DP):
    var cell = _tid()
    if cell >= Int(n) * Int(d):
        return
    modmean_body(cell, design, b_hat, Int(q), Int(d), Int(b), mod_out)
    standardize_body(cell, y, grand, mod_out, var_in, Int(d), s_out)


def k_cb_delta(s: DP, order: IP, bounds: IP, b: Int32, d: Int32, mean_only: Int32, delta: DP):
    var cell = _tid()
    if cell >= Int(b) * Int(d):
        return
    if mean_only != 0:
        delta[unsafe_offset=cell] = D64_ONE
    else:
        delta_body(cell, s, order, bounds, Int(d), delta)


def k_cb_prior(gamma_hat: DP, delta_hat: DP, b: Int32, d: Int32, mean_only: Int32, gamma_bar: DP, t2: DP,
               a_prior: DP, b_prior: DP):
    var j = _tid()
    if j >= Int(b):
        return
    prior_body(j, gamma_hat, delta_hat, Int(d), mean_only != 0, gamma_bar, t2, a_prior, b_prior)


def k_cb_copy(src: DP, dst: DP, count: Int32):
    var i = _tid()
    if i >= Int(count):
        return
    dst[unsafe_offset=i] = src[unsafe_offset=i]


def k_cb_eb_step(s: DP, order: IP, bounds: IP, b: Int32, d: Int32, gamma_hat: DP, gamma_bar: DP, t2: DP,
                 a_prior: DP, b_prior: DP, d_old: DP, g_new: DP, d_new: DP, active: IP):
    var cell = _tid()
    if cell >= Int(b) * Int(d):
        return
    eb_step_body(cell, s, order, bounds, Int(d), gamma_hat, gamma_bar, t2, a_prior, b_prior, d_old, g_new, d_new,
                 active)


def k_cb_eb_change(g_old: DP, g_new: DP, d_old: DP, d_new: DP, b: Int32, d: Int32, active: IP, count: IP):
    var j = _tid()
    if j >= Int(b):
        return
    eb_change_body(j, g_old, g_new, d_old, d_new, Int(d), active, count)


def k_cb_mean_only(b: Int32, d: Int32, gamma_hat: DP, gamma_bar: DP, t2: DP, g_out: DP, d_out: DP):
    var cell = _tid()
    if cell >= Int(b) * Int(d):
        return
    eb_mean_only_body(cell, Int(d), gamma_hat, gamma_bar, t2, g_out, d_out)


def k_cb_nonparam(s: DP, order: IP, bounds: IP, b: Int32, d: Int32, gamma_hat: DP, delta_hat: DP, two_pi: UInt64,
                  g_out: DP, d_out: DP):
    var cell = _tid()
    if cell >= Int(b) * Int(d):
        return
    nonparam_body(cell, s, order, bounds, Int(d), gamma_hat, delta_hat, two_pi, g_out, d_out)


def k_cb_ref(gamma_star: DP, delta_star: DP, ref_i: Int32, d: Int32):
    var f = _tid()
    if f >= Int(d):
        return
    gamma_star[unsafe_offset=Int(ref_i) * Int(d) + f] = D64_ZERO
    delta_star[unsafe_offset=Int(ref_i) * Int(d) + f] = D64_ONE


def k_cb_adjust(s: DP, design: DP, q: Int32, b: Int32, n: Int32, d: Int32, gamma_star: DP, delta_star: DP,
                var_in: DP, grand: DP, mod_in: DP, code: IP, has_ref: Int32, ref_i: Int32, y: DP, dst: FP):
    var cell = _tid()
    if cell >= Int(n) * Int(d):
        return
    adjust_body(cell, s, design, Int(q), Int(b), Int(d), gamma_star, delta_star, var_in, grand, mod_in, code,
                has_ref != 0, Int(ref_i), y, dst)


# ================================================================ buffers


def _up(ctx: DeviceContext, values: List[UInt64], count: Int) raises -> DeviceBuffer[DType.uint64]:
    return transfer_upload_ptr[DType.uint64](
        ctx, MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=Int(values.unsafe_ptr())), count,
        max(count, 1),
    )


def _up_i(ctx: DeviceContext, values: List[Int32], count: Int) raises -> DeviceBuffer[DType.int32]:
    return transfer_upload_ptr[DType.int32](
        ctx, MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(values.unsafe_ptr())), count,
        max(count, 1),
    )


def _new(ctx: DeviceContext, count: Int) raises -> DeviceBuffer[DType.uint64]:
    return ctx.enqueue_create_buffer[DType.uint64](max(count, 1))


def _down(ctx: DeviceContext, buf: DeviceBuffer[DType.uint64], count: Int, mut dst: List[UInt64]) raises:
    """The first `count` words of `buf` into the host list (sized already); waits."""
    if count <= 0:
        return
    var view = buf.create_sub_buffer[DType.uint64](0, count)
    ctx.enqueue_copy(dst_ptr=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=Int(dst.unsafe_ptr())),
                     src_buf=view)
    ctx.synchronize()
    _ = view^


def _down_queued(ctx: DeviceContext, buf: DeviceBuffer[DType.uint64], count: Int, mut dst: List[UInt64]) raises:
    """`_down` without the wait: the caller waits once after its last download (`buf` and `dst` alive past it)."""
    if count <= 0:
        return
    var view = buf.create_sub_buffer[DType.uint64](0, count)
    ctx.enqueue_copy(dst_ptr=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=Int(dst.unsafe_ptr())),
                     src_buf=view)
    _ = view^


def _down_i(ctx: DeviceContext, buf: DeviceBuffer[DType.int32], count: Int, mut dst: List[Int32]) raises:
    if count <= 0:
        return
    var view = buf.create_sub_buffer[DType.int32](0, count)
    ctx.enqueue_copy(dst_ptr=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(dst.unsafe_ptr())),
                     src_buf=view)
    ctx.synchronize()
    _ = view^


# ================================================================ a run's inputs


def k_cb_table_y(table: FP, n: Int32, c: Int32, features: IP, d: Int32, y: DP):
    """One thread a (row, feature) cell: the table's float32, widened exactly."""
    var cell = _tid()
    if cell >= Int(n) * Int(d):
        return
    var i = cell // Int(d)
    var f = cell - i * Int(d)
    y[unsafe_offset=cell] = sf64_from_f32(table[unsafe_offset=i * Int(c) + Int(features[unsafe_offset=f])])


def k_cb_table_batch(own: IP, places: IP, n: Int32, q: Int32, has_ref: Int32, ref_i: Int32, code: IP, design: DP):
    """One thread a row: its batch's number, and the batch columns' ones of its design row (made zero before)."""
    var i = _tid()
    if i >= Int(n):
        return
    var j = places[unsafe_offset=Int(own[unsafe_offset=i])]
    code[unsafe_offset=i] = j
    design[unsafe_offset=i * Int(q) + Int(j)] = D64_ONE
    if has_ref != 0:
        design[unsafe_offset=i * Int(q) + Int(ref_i)] = D64_ONE


def k_cb_table_level(own: IP, places: IP, n: Int32, q: Int32, at: Int32, design: DP):
    """One thread a row: the indicator of its level of one categorical column (the first level: none), `at` the design
    column of the second."""
    var i = _tid()
    if i >= Int(n):
        return
    var level = Int(places[unsafe_offset=Int(own[unsafe_offset=i])])
    if level > 0:
        design[unsafe_offset=i * Int(q) + Int(at) + level - 1] = D64_ONE


def k_cb_table_continuous(table: FP, n: Int32, c: Int32, columns: IP, count: Int32, q: Int32, at: Int32, design: DP):
    """One thread a (row, continuous column) cell of the design."""
    var cell = _tid()
    if cell >= Int(n) * Int(count):
        return
    var i = cell // Int(count)
    var t = cell - i * Int(count)
    design[unsafe_offset=i * Int(q) + Int(at) + t] = sf64_from_f32(
        table[unsafe_offset=i * Int(c) + Int(columns[unsafe_offset=t])])


def k_cb_rows(code: IP, n: Int32, keys: MutPointer[UInt32, MutAnyOrigin], rows: MutPointer[UInt32, MutAnyOrigin]):
    """One thread a row: its number, and its batch as the key it is grouped by."""
    var i = _tid()
    if i >= Int(n):
        return
    keys[unsafe_offset=i] = UInt32(code[unsafe_offset=i])
    rows[unsafe_offset=i] = UInt32(i)


struct _Inputs(Movable):
    """Y, the design and the batch codes of a run (`CombatDesign`) in device words, whichever way its table came."""
    var design: DeviceBuffer[DType.uint64]
    var y: DeviceBuffer[DType.uint64]
    var code: DeviceBuffer[DType.int32]

    def __init__(out self, ctx: DeviceContext, des: CombatDesign, has_ref: Bool, ref_i: Int, codes: Bool) raises:
        """`codes`: the run reads the batch codes (a transform); a host table's fit reads the grouping alone."""
        var n = des.n
        var d = des.d
        var q = des.q
        ref there = des.there
        if there.word == 0:
            self.design = _up(ctx, des.design, n * q)
            self.y = _up(ctx, des.y, n * d)
            self.code = _up_i(ctx, des.code, n) if codes else ctx.enqueue_create_buffer[DType.int32](1)
            return
        var table = ctx.enqueue_create_buffer[DType.float32](max(n * there.c, 1))
        fold_x_fill(ctx, table, there.word, n * there.c)
        self.y = _new(ctx, n * d)
        self.design = _new(ctx, n * q)
        self.code = ctx.enqueue_create_buffer[DType.int32](max(n, 1))
        ctx.enqueue_memset(self.design, D64_ZERO)
        var features = _up_i(ctx, there.features, d)
        ctx.enqueue_function[k_cb_table_y](table.unsafe_ptr(), Int32(n), Int32(there.c), features.unsafe_ptr(), Int32(d),
                                           self.y.unsafe_ptr(), grid_dim=(_grid(n * d), 1, 1), block_dim=(CB_TPB, 1, 1))
        var held = List[DeviceBuffer[DType.int32]]()  # each column's codes and their meanings, read by the launches below
        for t in range(len(there.codes)):  # driver-loop: over the batch column and the categorical ones
            var own = ctx.enqueue_create_buffer[DType.int32](max(n, 1))
            fold_x_fill_i32(ctx, own, there.codes[t], n)
            var places = _up_i(ctx, there.places[t], len(there.places[t]))
            if t == 0:
                ctx.enqueue_function[k_cb_table_batch](
                    own.unsafe_ptr(), places.unsafe_ptr(), Int32(n), Int32(q), Int32(1) if has_ref else Int32(0),
                    Int32(ref_i), self.code.unsafe_ptr(), self.design.unsafe_ptr(), grid_dim=(_grid(n), 1, 1),
                    block_dim=(CB_TPB, 1, 1))
            else:
                ctx.enqueue_function[k_cb_table_level](
                    own.unsafe_ptr(), places.unsafe_ptr(), Int32(n), Int32(q), Int32(there.level_at[t - 1]),
                    self.design.unsafe_ptr(), grid_dim=(_grid(n), 1, 1), block_dim=(CB_TPB, 1, 1))
            held.append(own^)
            held.append(places^)
        var count = len(there.continuous)
        var columns = _up_i(ctx, there.continuous, count)
        if count > 0:
            ctx.enqueue_function[k_cb_table_continuous](
                table.unsafe_ptr(), Int32(n), Int32(there.c), columns.unsafe_ptr(), Int32(count), Int32(q),
                Int32(there.continuous_at), self.design.unsafe_ptr(), grid_dim=(_grid(n * count), 1, 1),
                block_dim=(CB_TPB, 1, 1))
        ctx.synchronize()  # the launches above read buffers of this frame
        _ = table^
        _ = features^
        _ = len(held)
        _ = columns^


def _grouped(ctx: DeviceContext, des: CombatDesign, mut code: DeviceBuffer[DType.int32]) raises -> DeviceBuffer[DType.int32]:
    """The rows grouped by batch, in row order within each (`CombatDesign.order`): a host table's as the host grouped
    them; of a table in a slot by one stable sort of the codes on the device."""
    var n = des.n
    if des.there.word == 0:
        return _up_i(ctx, des.order, n)
    var keys = ctx.enqueue_create_buffer[DType.uint32](max(n, 1))
    var rows = ctx.enqueue_create_buffer[DType.uint32](max(n, 1))
    var spare_keys = ctx.enqueue_create_buffer[DType.uint32](max(n, 1))
    var spare_rows = ctx.enqueue_create_buffer[DType.uint32](max(n, 1))
    var counts = ctx.enqueue_create_buffer[DType.int32](max(stable_radix_counts_len(n), 1))
    var sums = ctx.enqueue_create_buffer[DType.int32](max(stable_radix_bsum_len(n), 1))
    ctx.enqueue_function[k_cb_rows](code.unsafe_ptr(), Int32(n), keys.unsafe_ptr(), rows.unsafe_ptr(),
                                    grid_dim=(_grid(n), 1, 1), block_dim=(CB_TPB, 1, 1))
    stable_radix_sort_pairs_u32(ctx, n, max(key_bits_for(des.b - 1), 1), keys, rows, spare_keys, spare_rows, counts, sums)
    var order = ctx.enqueue_create_buffer[DType.int32](max(n, 1))
    ctx.enqueue_copy(dst_buf=order, src_buf=rows.create_sub_buffer[DType.int32](0, max(n, 1)))
    ctx.synchronize()
    _ = keys^
    _ = rows^
    _ = spare_keys^
    _ = spare_rows^
    _ = counts^
    _ = sums^
    return order^


def k_cb_count_up(rows: IP, n: Int32):
    var i = _tid()
    if i < Int(n):
        rows[unsafe_offset=i] = Int32(i)


def _varpool_rows(ctx: DeviceContext, mut order: DeviceBuffer[DType.int32], n: Int, first: Int, count: Int,
                  has_ref: Bool) raises -> DeviceBuffer[DType.int32]:
    """The rows the pooled variance folds over (combat/combat_work.mojo `combat_varpool_rows`), made on the device: every
    row, or the reference batch's `count` from place `first` of the grouping."""
    var rows = ctx.enqueue_create_buffer[DType.int32](max(count, 1))
    if has_ref:
        if count > 0:
            ctx.enqueue_copy(dst_buf=rows, src_buf=order.create_sub_buffer[DType.int32](first, count))
    else:
        ctx.enqueue_function[k_cb_count_up](rows.unsafe_ptr(), Int32(n), grid_dim=(_grid(n), 1, 1),
                                            block_dim=(CB_TPB, 1, 1))
    return rows^


# ================================================================ the drivers


def combat_fit_device_steps(des: CombatDesign, spec: CombatSpec, mean_only: Bool, ref_i: Int,
                            mut work: CombatWork) raises:
    """combat/combat.mojo `_host_fit` on the device, step for step; the fitted words come down into `work`."""
    var ctx = process_ctx[_CB_DEVCTX_SLOT]()
    var n = des.n
    var d = des.d
    var q = des.q
    var b = des.b
    var inputs = _Inputs(ctx, des, spec.has_ref, ref_i, False)
    var design = inputs.design.create_sub_buffer[DType.uint64](0, max(n * q, 1))  # (views: `inputs` outlives the run)
    var y = inputs.y.create_sub_buffer[DType.uint64](0, max(n * d, 1))
    var order = _grouped(ctx, des, inputs.code)
    var bounds = _up_i(ctx, des.bounds, b + 1)
    # B = (D'D)^-1 D'Y
    var gram = _new(ctx, q * q)
    var cross = _new(ctx, q * d)
    ctx.enqueue_function[k_cb_gram](design.unsafe_ptr(), Int32(n), Int32(q), Int32(q), gram.unsafe_ptr(),
                                    grid_dim=(_grid(q * q), 1, 1), block_dim=(CB_TPB, 1, 1))
    ctx.enqueue_function[k_cb_cross](design.unsafe_ptr(), y.unsafe_ptr(), Int32(n), Int32(q), Int32(q), Int32(d),
                                     cross.unsafe_ptr(), grid_dim=(_grid(q * d), 1, 1), block_dim=(CB_TPB, 1, 1))
    var gram_h = List[UInt64](length=max(q * q, 1), fill=0)
    _down(ctx, gram, q * q, gram_h)
    var lower_h = combat_factor(gram_h, q)
    var overlap = combat_rank_check(gram_h, lower_h, q, b, spec.has_ref, ref_i, n)
    work.overlap = overlap[0]
    work.overlap_col = overlap[1]
    var lower = _up(ctx, lower_h, q * q)
    var b_hat = _new(ctx, q * d)
    ctx.enqueue_function[k_cb_solve](lower.unsafe_ptr(), cross.unsafe_ptr(), Int32(q), Int32(d), b_hat.unsafe_ptr(),
                                     grid_dim=(_grid(d), 1, 1), block_dim=(CB_TPB, 1, 1))
    # the grand mean and the pooled variance
    var counts_h = combat_batch_counts(des)
    var counts = _up(ctx, counts_h, b)
    var grand = _new(ctx, d)
    var has_ref = Int32(1) if spec.has_ref else Int32(0)
    ctx.enqueue_function[k_cb_grand](b_hat.unsafe_ptr(), Int32(d), Int32(b), counts.unsafe_ptr(), Int32(n), has_ref,
                                     Int32(ref_i), grand.unsafe_ptr(), grid_dim=(_grid(d), 1, 1), block_dim=(CB_TPB, 1, 1))
    var vfirst = Int(des.bounds[ref_i]) if spec.has_ref else 0
    var vcount = (Int(des.bounds[ref_i + 1]) - vfirst) if spec.has_ref else n
    var vrows = _varpool_rows(ctx, order, n, vfirst, vcount, spec.has_ref)
    var var_pooled = _new(ctx, d)
    ctx.enqueue_function[k_cb_varpool](design.unsafe_ptr(), y.unsafe_ptr(), b_hat.unsafe_ptr(), Int32(q), Int32(d),
                                       vrows.unsafe_ptr(), Int32(vcount), var_pooled.unsafe_ptr(),
                                       grid_dim=(_grid(d), 1, 1), block_dim=(CB_TPB, 1, 1))
    _down(ctx, var_pooled, d, work.var_pooled)
    combat_fix_zero_variance(work.var_pooled, d)
    var_pooled = _up(ctx, work.var_pooled, d)
    # the covariates' mean and the standardized data
    var mod_mean = _new(ctx, n * d)
    var s = _new(ctx, n * d)
    ctx.enqueue_function[k_cb_standardize](design.unsafe_ptr(), b_hat.unsafe_ptr(), y.unsafe_ptr(),
                                           grand.unsafe_ptr(), var_pooled.unsafe_ptr(), Int32(n), Int32(q), Int32(d),
                                           Int32(b), mod_mean.unsafe_ptr(), s.unsafe_ptr(),
                                           grid_dim=(_grid(n * d), 1, 1), block_dim=(CB_TPB, 1, 1))
    # gamma_hat over the batch columns
    var bgram = _new(ctx, b * b)
    var bcross = _new(ctx, b * d)
    ctx.enqueue_function[k_cb_gram](design.unsafe_ptr(), Int32(n), Int32(q), Int32(b), bgram.unsafe_ptr(),
                                    grid_dim=(_grid(b * b), 1, 1), block_dim=(CB_TPB, 1, 1))
    ctx.enqueue_function[k_cb_cross](design.unsafe_ptr(), s.unsafe_ptr(), Int32(n), Int32(q), Int32(b), Int32(d),
                                     bcross.unsafe_ptr(), grid_dim=(_grid(b * d), 1, 1), block_dim=(CB_TPB, 1, 1))
    var bgram_h = List[UInt64](length=max(b * b, 1), fill=0)
    _down(ctx, bgram, b * b, bgram_h)
    var blower_h = combat_factor(bgram_h, b)
    var blower = _up(ctx, blower_h, b * b)
    var gamma_hat = _new(ctx, b * d)
    ctx.enqueue_function[k_cb_solve](blower.unsafe_ptr(), bcross.unsafe_ptr(), Int32(b), Int32(d),
                                     gamma_hat.unsafe_ptr(), grid_dim=(_grid(d), 1, 1), block_dim=(CB_TPB, 1, 1))
    var delta_hat = _new(ctx, b * d)
    var mo = Int32(1) if mean_only else Int32(0)
    ctx.enqueue_function[k_cb_delta](s.unsafe_ptr(), order.unsafe_ptr(), bounds.unsafe_ptr(), Int32(b), Int32(d), mo,
                                     delta_hat.unsafe_ptr(), grid_dim=(_grid(b * d), 1, 1), block_dim=(CB_TPB, 1, 1))
    var gamma_bar = _new(ctx, b)
    var t2 = _new(ctx, b)
    var a_prior = _new(ctx, b)
    var b_prior = _new(ctx, b)
    ctx.enqueue_function[k_cb_prior](gamma_hat.unsafe_ptr(), delta_hat.unsafe_ptr(), Int32(b), Int32(d), mo,
                                     gamma_bar.unsafe_ptr(), t2.unsafe_ptr(), a_prior.unsafe_ptr(),
                                     b_prior.unsafe_ptr(), grid_dim=(_grid(b), 1, 1), block_dim=(CB_TPB, 1, 1))
    # the empirical Bayes estimates
    var gamma_star = _new(ctx, b * d)
    var delta_star = _new(ctx, b * d)
    if not spec.eb:
        ctx.enqueue_function[k_cb_copy](gamma_hat.unsafe_ptr(), gamma_star.unsafe_ptr(), Int32(b * d),
                                        grid_dim=(_grid(b * d), 1, 1), block_dim=(CB_TPB, 1, 1))
        ctx.enqueue_function[k_cb_copy](delta_hat.unsafe_ptr(), delta_star.unsafe_ptr(), Int32(b * d),
                                        grid_dim=(_grid(b * d), 1, 1), block_dim=(CB_TPB, 1, 1))
    elif spec.parametric and mean_only:
        ctx.enqueue_function[k_cb_mean_only](Int32(b), Int32(d), gamma_hat.unsafe_ptr(), gamma_bar.unsafe_ptr(),
                                             t2.unsafe_ptr(), gamma_star.unsafe_ptr(), delta_star.unsafe_ptr(),
                                             grid_dim=(_grid(b * d), 1, 1), block_dim=(CB_TPB, 1, 1))
    elif spec.parametric:
        var g_old = _new(ctx, b * d)
        var d_old = _new(ctx, b * d)
        ctx.enqueue_copy(dst_buf=g_old, src_buf=gamma_hat)
        ctx.enqueue_copy(dst_buf=d_old, src_buf=delta_hat)
        var active_h = List[Int32](length=max(b, 1), fill=Int32(1))
        var iters_h = List[Int32](length=max(b, 1), fill=Int32(0))
        var active = _up_i(ctx, active_h, b)
        var iters = _up_i(ctx, iters_h, b)
        var rounds = 0
        while True:  # driver-loop: over it_sol's iterations (every batch at once; a converged batch rests)
            var any_active = False
            for j in range(b):  # small-loop(batches: the downloaded flags)
                if active_h[j] != 0:
                    any_active = True
            if not any_active or rounds >= COMBAT_MAX_ITERATIONS:
                break
            ctx.enqueue_function[k_cb_eb_step](s.unsafe_ptr(), order.unsafe_ptr(), bounds.unsafe_ptr(), Int32(b),
                                               Int32(d), gamma_hat.unsafe_ptr(), gamma_bar.unsafe_ptr(),
                                               t2.unsafe_ptr(), a_prior.unsafe_ptr(), b_prior.unsafe_ptr(),
                                               d_old.unsafe_ptr(), gamma_star.unsafe_ptr(), delta_star.unsafe_ptr(),
                                               active.unsafe_ptr(), grid_dim=(_grid(b * d), 1, 1), block_dim=(CB_TPB, 1, 1))
            ctx.enqueue_function[k_cb_eb_change](g_old.unsafe_ptr(), gamma_star.unsafe_ptr(), d_old.unsafe_ptr(),
                                                 delta_star.unsafe_ptr(), Int32(b), Int32(d), active.unsafe_ptr(),
                                                 iters.unsafe_ptr(), grid_dim=(_grid(b), 1, 1), block_dim=(CB_TPB, 1, 1))
            _down_i(ctx, active, b, active_h)
            rounds += 1
        work.iterations = rounds
        _ = g_old^
        _ = d_old^
        _ = active^
        _ = iters^
    else:
        ctx.enqueue_function[k_cb_nonparam](s.unsafe_ptr(), order.unsafe_ptr(), bounds.unsafe_ptr(), Int32(b),
                                            Int32(d), gamma_hat.unsafe_ptr(), delta_hat.unsafe_ptr(), dw(2.0 * pi),
                                            gamma_star.unsafe_ptr(), delta_star.unsafe_ptr(),
                                            grid_dim=(_grid(b * d), 1, 1), block_dim=(CB_TPB, 1, 1))
    if spec.has_ref:  # every form (combat/combat.mojo `_host_fit`)
        ctx.enqueue_function[k_cb_ref](gamma_star.unsafe_ptr(), delta_star.unsafe_ptr(), Int32(ref_i), Int32(d),
                                       grid_dim=(_grid(d), 1, 1), block_dim=(CB_TPB, 1, 1))
    # the fitted words down once, ONE wait after the last (care-signal: was a wait per block, twelve a fit). The
    # standardized data `s` (n x d) stays on the device: combat/combat.mojo `combat_fit` keeps no `s` in the model
    # (a transform standardizes its own table), so its n d words came down for nothing
    _down_queued(ctx, b_hat, q * d, work.b_hat)
    _down_queued(ctx, grand, d, work.grand)
    _down_queued(ctx, mod_mean, n * d, work.mod_mean)
    _down_queued(ctx, gamma_hat, b * d, work.gamma_hat)
    _down_queued(ctx, delta_hat, b * d, work.delta_hat)
    _down_queued(ctx, gamma_bar, b, work.gamma_bar)
    _down_queued(ctx, t2, b, work.t2)
    _down_queued(ctx, a_prior, b, work.a_prior)
    _down_queued(ctx, b_prior, b, work.b_prior)
    _down_queued(ctx, gamma_star, b * d, work.gamma_star)
    _down_queued(ctx, delta_star, b * d, work.delta_star)
    ctx.synchronize()
    _ = b_hat^
    _ = grand^
    _ = mod_mean^
    _ = s^
    _ = gamma_hat^
    _ = delta_hat^
    _ = gamma_bar^
    _ = t2^
    _ = a_prior^
    _ = b_prior^
    _ = gamma_star^
    _ = delta_star^
    _ = design^
    _ = y^
    _ = order^
    _ = bounds^
    _ = gram^
    _ = cross^
    _ = lower^
    _ = counts^
    _ = vrows^
    _ = var_pooled^
    _ = bgram^
    _ = bcross^
    _ = blower^
    _ = len(gram_h)
    _ = len(lower_h)
    _ = len(counts_h)
    _ = inputs^
    _ = len(bgram_h)
    _ = len(blower_h)


def _up_at(ctx: DeviceContext, address: Int, count: Int) raises -> DeviceBuffer[DType.uint64]:
    """`count` words at a host address (a fitted float64 block read in place as its words) uploaded."""
    return transfer_upload_ptr[DType.uint64](
        ctx, MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=address), count, max(count, 1),
    )


def combat_transform_device_steps(des: CombatDesign, b_hat_at: Int, grand_at: Int, var_pooled_at: Int,
                                  gamma_star_at: Int, delta_star_at: Int, has_ref: Bool, ref_i: Int, dst: Int) raises:
    """combat/combat.mojo's host transform on the device: the covariates' mean, the standardized data and the
    adjustment, one (row, feature) cell per thread, with the fitted words uploaded once from the state's fitted blocks
    in place (lane design-choices, decision 5: was a converted copy of each per call); float32 down into `dst`, or into
    the slot it names."""
    var ctx = process_ctx[_CB_DEVCTX_SLOT]()
    var n = des.n
    var d = des.d
    var q = des.q
    var b = des.b
    var inputs = _Inputs(ctx, des, has_ref, ref_i, True)
    var design = inputs.design.create_sub_buffer[DType.uint64](0, max(n * q, 1))  # (views: `inputs` outlives the run)
    var y = inputs.y.create_sub_buffer[DType.uint64](0, max(n * d, 1))
    var code = inputs.code.create_sub_buffer[DType.int32](0, max(n, 1))
    var b_hat = _up_at(ctx, b_hat_at, q * d)
    var grand = _up_at(ctx, grand_at, d)
    var var_pooled = _up_at(ctx, var_pooled_at, d)
    var gamma_star = _up_at(ctx, gamma_star_at, b * d)
    var delta_star = _up_at(ctx, delta_star_at, b * d)
    var mod_mean = _new(ctx, n * d)
    var s = _new(ctx, n * d)
    ctx.enqueue_function[k_cb_standardize](design.unsafe_ptr(), b_hat.unsafe_ptr(), y.unsafe_ptr(),
                                           grand.unsafe_ptr(), var_pooled.unsafe_ptr(), Int32(n), Int32(q), Int32(d),
                                           Int32(b), mod_mean.unsafe_ptr(), s.unsafe_ptr(),
                                           grid_dim=(_grid(n * d), 1, 1), block_dim=(CB_TPB, 1, 1))
    var out = ctx.enqueue_create_buffer[DType.float32](max(n * d, 1))
    ctx.enqueue_function[k_cb_adjust](s.unsafe_ptr(), design.unsafe_ptr(), Int32(q), Int32(b), Int32(n), Int32(d),
                                      gamma_star.unsafe_ptr(), delta_star.unsafe_ptr(), var_pooled.unsafe_ptr(),
                                      grand.unsafe_ptr(), mod_mean.unsafe_ptr(), code.unsafe_ptr(),
                                      Int32(1) if has_ref else Int32(0), Int32(ref_i), y.unsafe_ptr(), out.unsafe_ptr(),
                                      grid_dim=(_grid(n * d), 1, 1), block_dim=(CB_TPB, 1, 1))
    if n * d > 0:
        fold_x_emit(ctx, out, dst, n * d)  # (a host address, or a slot's word; waits)
    _ = design^
    _ = y^
    _ = code^
    _ = inputs^
    _ = b_hat^
    _ = grand^
    _ = var_pooled^
    _ = gamma_star^
    _ = delta_star^
    _ = mod_mean^
    _ = s^
    _ = out^
