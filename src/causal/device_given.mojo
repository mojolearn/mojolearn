# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DEVICE COLUMN OF THE LEARNERS OVER MODELS OF ANY CLASS (follow-up w1073b; causal/given_models.mojo): the requests that
read the models' own float32 answers where causal/device_dr.mojo reads linear decisions. Every row's arithmetic is a body of
causal/bodies.mojo that the host column runs, and what follows the answers is that file's own (`dr_answers`, `k_impute`,
`k_effect`). An answer's word is a host address or a hand-off slot's (core/fold_x_device.mojo `fold_x_fill`), so a model that
predicts on the device leaves its answer there. No module state."""
from max.gpu.host import DeviceBuffer, DeviceContext
from causal.bodies import (
    WP64, WPF, WPI, dr_given_row, dr_vectors, given_propensity_word, w64, x_given_effect,
)
from causal.device_dr import (
    _BOOT_WORDS, _dp, _lens, _up, _up32, _upi, EF_T, dr_answers, k_boot, k_dr_arms, k_effect, k_impute, k_mean,
)
from causal.device_fold import cf_grid, CF_TPB, dev_sums
from causal.request import GIVEN_TWO, GIVEN_X_TURNED, GIVEN_X_TWO, WordReader
from causal.device_there import answer_down as array_down  # (an answer may be a slot's)
from core.d64_words import dfrom_f32
from core.fold_x_device import fold_x_fill
from core.launch_words import launch_tid as _tid
from core.step_words import StepUInt64s, StepWords


def k_given_treated(given: WPF, n: Int32, par: WP64, dst: WP64):
    """Row i's propensity: the second column of a classifier's n x 2 probabilities, clipped to [par[0], par[1]]."""
    var i = _tid()
    if i < Int(n):
        var bounds = StepUInt64s(par)
        StepUInt64s(dst).store(i, given_propensity_word(StepWords[DType.float32](given), 2 * i + 1, bounds.load(0),
                                                        bounds.load(1)))


def dev_given_treated(ctx: DeviceContext, word: Int, n: Int, mut par: DeviceBuffer[DType.uint64],
                      mut dst: DeviceBuffer[DType.uint64]) raises:
    """dst = the clipped propensities of the n rows whose n x 2 probabilities `word` names; waits."""
    var given = _up32(ctx, word, 2 * n)
    ctx.enqueue_function[k_given_treated](_dp(given), Int32(n), _dp(par), _dp(dst), grid_dim=cf_grid(n), block_dim=CF_TPB)
    ctx.synchronize()
    _ = given^


# ================================================================ DRLearner


def k_dr_given(given: WPF, order: WPI, q: Int32, n: Int32, arms: Int32, par: WP64, table: WP64):
    """Row r of a fold's q x K probabilities into THE TABLE, at the row `order` names."""
    var r = _tid()
    if r < Int(q):
        var bounds = StepUInt64s(par)
        dr_given_row(r, Int(StepWords[DType.int64](order).load(r)), Int(n), Int(arms), StepWords[DType.float32](given),
                     bounds.load(0), bounds.load(1), StepUInt64s(table))


def k_dr_given_outcome(given: WPF, order: WPI, q: Int32, first: Int32, table: WP64):
    """Row r of a fold's q predictions, widened, into the vector of THE TABLE that begins at word `first`."""
    var r = _tid()
    if r < Int(q):
        StepUInt64s(table).store(Int(first) + Int(StepWords[DType.int64](order).load(r)),
                                 dfrom_f32(StepWords[DType.float32](given).load(r)))


def op_dr_given(ctx: DeviceContext, mut r: WordReader) raises:
    """[y, t, n, order (int64: each iteration's n rows, fold after fold), k, clip lo, clip hi, `op_dr`'s outputs and settings
    from out e on, then for each fold of each iteration its rows, the word of its probabilities (rows x arms) and the word of
    each arm's predictions]."""
    var y_addr = r.int()
    var t_addr = r.int()
    var n = r.int()
    var order_addr = r.int()
    var k = r.int()
    var lo = r.word()
    var hi = r.word()
    var out_e = r.int()
    var out_m0 = r.int()
    var out_m1 = r.int()
    var out_phi = r.int()
    var out_st = r.int()
    var w_addr = r.int()
    var iterations = r.int()
    var median = r.int()
    var arms = r.int()
    var out_cross = r.int()
    var vectors = dr_vectors(arms)
    var lens = _lens(ctx, n)
    var y = _up(ctx, y_addr, n, 0)
    var t = _up(ctx, t_addr, n, 0)
    var order = _upi(ctx, order_addr, n * iterations)
    var bounds: List[UInt64] = [lo, hi]
    var par = _up(ctx, Int(bounds.unsafe_ptr()), 2, 0)
    _ = len(bounds)
    var table = ctx.enqueue_create_buffer[DType.uint64](iterations * vectors * n)
    var held = List[DeviceBuffer[DType.float32]](capacity=iterations * k * (arms + 1))
    for m in range(iterations):  # driver-loop: over the iterations
        var at = _dp(table).unsafe_offset(m * vectors * n)
        var first = m * n
        for _ in range(k):  # driver-loop: over the folds
            var q = r.int()
            var rows = _dp(order).unsafe_offset(first)
            for which in range(arms + 1):  # driver-loop: over the fold's models (one answer each)
                var word = r.int()
                if q == 0:
                    continue
                var size = q * (arms if which == 0 else 1)
                var given = ctx.enqueue_create_buffer[DType.float32](size)
                _fill(ctx, given, 0, word, size)  # queued, not waited for a model: the answers outlive this request
                if which == 0:
                    ctx.enqueue_function[k_dr_given](_dp(given), rows, Int32(q), Int32(n), Int32(arms), _dp(par), at,
                                                     grid_dim=cf_grid(q), block_dim=CF_TPB)
                else:
                    ctx.enqueue_function[k_dr_given_outcome](_dp(given), rows, Int32(q), Int32((arms + which - 1) * n), at,
                                                             grid_dim=cf_grid(q), block_dim=CF_TPB)
                held.append(given^)
            first += q
        ctx.enqueue_function[k_dr_arms](_dp(y), _dp(t), Int32(n), Int32(arms), at, grid_dim=cf_grid(n), block_dim=CF_TPB)
    dr_answers(ctx, table, t, lens, n, arms, iterations, median, w_addr, out_e, out_m0, out_m1, out_phi, out_st, out_cross)
    _ = held^
    _ = lens^
    _ = y^
    _ = t^
    _ = order^
    _ = par^
    _ = table^


# ================================================================ the X-learner's imputed effects


def op_x_impute_given(ctx: DeviceContext, mut r: WordReader) raises:
    """[n, the control rows c (the first ones), y, t, the word of mu0's predictions of the n - c treated rows, the word of
    mu1's of the c control rows, out imputed (n float64)]."""
    var n = r.int()
    var c = r.int()
    var y_addr = r.int()
    var t_addr = r.int()
    var of_treated = r.int()
    var of_control = r.int()
    var dst_addr = r.int()
    var y = _up(ctx, y_addr, n, 0)
    var t = _up(ctx, t_addr, n, 0)
    # `k_impute`'s two vectors; a row's word that its kernel does not read is not written
    var scores = ctx.enqueue_create_buffer[DType.float32](2 * n)
    _fill(ctx, scores, c, of_treated, n - c)
    _fill(ctx, scores, n, of_control, c)
    var dst = ctx.enqueue_create_buffer[DType.uint64](n)
    ctx.enqueue_function[k_impute](_dp(y), _dp(t), _dp(scores), Int32(n), _dp(dst), grid_dim=cf_grid(n), block_dim=CF_TPB)
    ctx.synchronize()
    array_down(ctx, dst, 0, n, dst_addr)
    _ = y^
    _ = t^
    _ = scores^
    _ = dst^


def _fill(ctx: DeviceContext, mut scores: DeviceBuffer[DType.float32], offset: Int, word: Int, count: Int) raises:
    """The `count` words `word` names into scores[offset .. offset + count), queued: they outlive the caller's wait."""
    var view = scores.create_sub_buffer[DType.float32](offset, count)
    fold_x_fill(ctx, view, word, count)
    _ = view^


# ================================================================ effect(X)


def k_given_x[two: Bool](given: WPF, n: Int32, turned: Int32, dst: WP64):
    var i = _tid()
    if i < Int(n):
        StepUInt64s(dst).store(i, x_given_effect[two](StepWords[DType.float32](given), Int(n), i, Int(turned) != 0))


def op_given_effect(ctx: DeviceContext, mut r: WordReader) raises:
    """[GIVEN_*, n, want mean, out effect (n float64), out mean (float64 word), the count of answers, then each one's word and
    its float32 words]: the answers one after another as causal/given_models.mojo `given_asks` lists them."""
    var form = r.int()
    var n = r.int()
    var want_mean = r.int() != 0
    var out_effect = r.int()
    var out_mean = r.int()
    var count = r.int()
    var lens = _lens(ctx, n)
    var words = 2 * n if form == GIVEN_TWO else (8 * n if form == GIVEN_X_TWO else 4 * n)
    var given = ctx.enqueue_create_buffer[DType.float32](max(words, 1))
    var at = 0
    for _ in range(count):  # driver-loop: over the models' answers
        var word = r.int()
        var size = r.int()
        _fill(ctx, given, at, word, size)
        at += size
    var dst = ctx.enqueue_create_buffer[DType.uint64](n)
    var msum = ctx.enqueue_create_buffer[DType.uint64](1)
    if form == GIVEN_TWO:
        # (`k_effect` reads its one-word input, here the mean's sum not yet made, for an S-learner's coefficient alone)
        ctx.enqueue_function[k_effect[EF_T]](_dp(given), Int32(n), _dp(msum), _dp(dst), grid_dim=cf_grid(n),
                                             block_dim=CF_TPB)
    elif form == GIVEN_X_TWO:
        ctx.enqueue_function[k_given_x[True]](_dp(given), Int32(n), Int32(0), _dp(dst), grid_dim=cf_grid(n),
                                              block_dim=CF_TPB)
    else:
        ctx.enqueue_function[k_given_x[False]](_dp(given), Int32(n), Int32(1 if form == GIVEN_X_TURNED else 0), _dp(dst),
                                               grid_dim=cf_grid(n), block_dim=CF_TPB)
    var mean = ctx.enqueue_create_buffer[DType.uint64](1)
    if want_mean:
        dev_sums(ctx, dst, n, 1, lens, 0, n, msum, 0)
        ctx.enqueue_function[k_mean](_dp(msum), Int32(n), Int32(1), _dp(mean), grid_dim=1, block_dim=1)
    ctx.synchronize()
    array_down(ctx, dst, 0, n, out_effect)
    if want_mean:
        array_down(ctx, mean, 0, 1, out_mean)
    _ = lens^
    _ = given^
    _ = dst^
    _ = msum^
    _ = mean^


# ================================================================ the bootstrap interval of effect(X)


def op_given_boot(ctx: DeviceContext, mut r: WordReader) raises:
    """[n, the replicates B, the fit's effects and then each replicate's ((1 + B) x n float64), bootstrap type (BOOT_*), low
    rank, high rank, [low part, high part, z] (3 float64), out lower, out upper (n float64 each)]: causal/bootstrap.mojo THE
    INTERVALS, one thread a row, in `op_boot`'s blocks of rows."""
    var n = r.int()
    var count = r.int()
    var effects = r.int()
    var boot = r.int()
    var low = r.int()
    var high = r.int()
    var given = _up(ctx, r.int(), 3, 0)
    var out_lower = r.int()
    var out_upper = r.int()
    var most = max(min(n, _BOOT_WORDS // max(count, 1)), 1)
    var at = 0
    while at < n:  # driver-loop: over the blocks of rows
        var m = min(most, n - at)
        var estimate = _up(ctx, effects + 8 * at, m, 0)
        var reps = ctx.enqueue_create_buffer[DType.uint64](count * m)
        for b in range(count):  # driver-loop: over the replicates
            var view = reps.create_sub_buffer[DType.uint64](b * m, m)
            ctx.enqueue_copy(dst_buf=view, src_ptr=w64(effects + 8 * ((b + 1) * n + at)))
            _ = view^
        var lower = ctx.enqueue_create_buffer[DType.uint64](m)
        var upper = ctx.enqueue_create_buffer[DType.uint64](m)
        ctx.enqueue_function[k_boot](_dp(reps), Int32(m), Int32(count), _dp(estimate), Int32(boot), Int32(low), Int32(high),
                                     _dp(given), _dp(lower), _dp(upper), grid_dim=cf_grid(m), block_dim=CF_TPB)
        ctx.synchronize()
        array_down(ctx, lower, 0, m, out_lower, at)
        array_down(ctx, upper, 0, m, out_upper, at)
        _ = estimate^
        _ = reps^
        _ = lower^
        _ = upper^
        at += m
    _ = given^
