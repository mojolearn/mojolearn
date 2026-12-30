# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The learners' device column (lane cov-nf-c-gpu-causal, 2026-12-01, the GPU-gap round): DRLearner's cross-fitted
estimate after its member fits, the X-learner's imputed effects, and every learner's effect(X), from the bodies of
causal/bodies.mojo that causal/dr.mojo and causal/meta.mojo run on the host.

The fits themselves are the linear family's MEMBERS on the call's column (causal/nuisance.mojo: the GPU image's
solvers on a device call); each returns its d + 1 words to the door, which writes them into the request. Every
prediction here is the linear family's own device decision (glm/qn_infer.mojo `qn_scores_resident`, one launch per
fitted model: `# driver-loop` over the models) over X uploaded once; the rows' arithmetic, the folds and the errors
are launches. One download per output.

No module state (the binding's DeviceContext slot is causal/device.mojo's).
"""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
# lane untangle3 (O9): the linear family's decision through its seam (once per nuisance model; the single library
# inlines the same call), so a split build launches it in the linear unit
from glm.seam_qn_scores import seam_qn_scores_resident as qn_scores_resident
from core.fold_x_device import fold_x_fill
from core.d64_words import dneg, dsub, ddiv, dfrom_int, dfrom_f32
from causal.bodies import (
    WP64, WPF, WPI, proba_word, dr_vectors, dr_propensity_row, dr_arms_row, dr_cross_row, dr_estimates, dr_spread_row,
    dr_spread_weighted_row, dr_weigh_row, dr_errors, DRS_PHI, DRS_N1,
    DRS_A, DRS_SQ, DRS_SQ2, DRS_ATE, DRS_COUNT, x_impute_row, x_blend_word,
)
from causal.bootstrap import boot_interval_row, dr_combine_row
from causal.device_fold import cf_grid, CF_TPB, dev_sums
from core.device_lent import handed_words
from causal.device_there import answer_down as _down
from causal.request import WordReader

#: The effect kinds of DOP_EFFECT (causal/meta.mojo META_* and the DR final model).
comptime EF_S = 0
comptime EF_T = 1
comptime EF_X = 2
comptime EF_LINEAR = 3
#: a nested final model's own float32 predictions (causal/final_model.mojo), given in the place of the coefficients, one a row
#: of X (X itself is not sent: d is 0); EF_GIVEN_LESS answers them negated
comptime EF_GIVEN = 4
comptime EF_GIVEN_LESS = 5
#: one treatment over another by an X-learner of several (causal/meta.mojo META_X_LESS): two X tables, the first's effect less
#: the second's
comptime EF_X_LESS = 6
#: one treatment over another by a DRLearner's nested final models: the predictions of the treatment the effect is measured from,
#: then the other's, n float32 words each; the second less the first
comptime EF_GIVEN_TWO = 7


from core.launch_words import launch_tid as _tid
from core.step_words import StepUInt64s, StepWords


@always_inline
def _dp[dt: DType](buf: DeviceBuffer[dt]) -> MutPointer[Scalar[dt], MutAnyOrigin]:
    """A device buffer as a kernel's argument: the one place a launch written since lane w1047a takes a pointer. The caller
    holds the buffer past its own wait (tools/pointer_lifetime_lint.py follows the name)."""
    return buf.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()


def _up(ctx: DeviceContext, addr: Int, n: Int, dt: Int) raises -> DeviceBuffer[DType.uint64]:
    """`n` host 8-byte words at `addr` in a new device buffer (dt unused: float64 and int64 words alike), or a slot's float64
    words where they lie: no request that is given one writes it."""
    if addr < 0:
        return handed_words[DType.uint64](ctx, addr, n)
    var buf = ctx.enqueue_create_buffer[DType.uint64](max(n, 1))
    if n > 0:
        var view = buf.create_sub_buffer[DType.uint64](0, n)
        ctx.enqueue_copy(dst_buf=view, src_ptr=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=addr))
        ctx.synchronize()
        _ = view^
    return buf^


def _up32(ctx: DeviceContext, addr: Int, n: Int) raises -> DeviceBuffer[DType.float32]:
    var buf = ctx.enqueue_create_buffer[DType.float32](max(n, 1))
    if n > 0:
        var view = buf.create_sub_buffer[DType.float32](0, n)
        fold_x_fill(ctx, view, addr, n)  # host words, or (lane w833) a hand-off slot named by a negative word
        ctx.synchronize()
        _ = view^
    return buf^


def _upi(ctx: DeviceContext, addr: Int, n: Int) raises -> DeviceBuffer[DType.int64]:
    var buf = ctx.enqueue_create_buffer[DType.int64](max(n, 1))
    if n > 0:
        var view = buf.create_sub_buffer[DType.int64](0, n)
        ctx.enqueue_copy(dst_buf=view, src_ptr=MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=addr))
        ctx.synchronize()
        _ = view^
    return buf^


def _lens(ctx: DeviceContext, n: Int) raises -> DeviceBuffer[DType.int64]:
    var host = List[Int64](length=8, fill=Int64(0))
    host[0] = Int64(n)
    var buf = ctx.enqueue_create_buffer[DType.int64](8)
    ctx.enqueue_copy(dst_buf=buf, src_ptr=MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(
        host.unsafe_ptr())))
    ctx.synchronize()
    _ = len(host)
    return buf^


def _scores(ctx: DeviceContext, mut x: DeviceBuffer[DType.float32], coef_addr: Int, n: Int, d: Int,
            intercept: Bool, mut scores: DeviceBuffer[DType.float32], offset: Int, targets: Int = 1) raises:
    """scores[offset .. offset + n targets) = the float32 decisions, `targets` a row, of the model at coef_addr (the linear
    family's)."""
    var view = scores.create_sub_buffer[DType.float32](offset, n * targets)
    var w = qn_scores_resident(
        ctx, x, MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=coef_addr), view, n, d, intercept, targets,
    )
    ctx.synchronize()
    _ = view^
    _ = w^


# ================================================================ DRLearner


def k_dr_nuisance[two: Bool](scores: WPF, folds: WPI, n: Int32, arms: Int32, par: WP64, table: WP64):
    """Row i's out-of-fold nuisances into THE TABLE (causal/bodies.mojo `dr_vectors`), from the decisions of its own fold's
    models: the propensity's, one a row for `two` arms and else `arms` a row, then n words an outcome model. The propensities
    are clipped to [par[0], par[1]]."""
    var i = _tid()
    var nn = Int(n)
    if i >= nn:
        return
    var k = Int(arms)
    var each = 1 if two else k
    var given = StepWords[DType.float32](scores)
    var into = StepUInt64s(table)
    var bounds = StepUInt64s(par)
    var first = Int(StepWords[DType.int64](folds).load(i)) * (each + k) * nn  # its fold's decisions
    dr_propensity_row[two](i, nn, k, given, first + i * each, bounds.load(0), bounds.load(1), into)
    for a in range(k):  # the arms
        into.store((k + a) * nn + i, dfrom_f32(given.load(first + (each + a) * nn + i)))


def k_dr_arms(y: WP64, t: WP64, n: Int32, arms: Int32, table: WP64):
    var i = _tid()
    if i < Int(n):
        dr_arms_row(i, Int(n), Int(arms), StepUInt64s(y), StepUInt64s(t), StepUInt64s(table))


def k_dr_combine(t: WP64, table: WP64, n: Int32, arms: Int32, count: Int32, median: Int32, cols: WP64):
    """Row i's mean or median of each iteration's words, and its contrasts (causal/dr.mojo THE ITERATIONS, THE CONTRASTS)."""
    var i = _tid()
    if i < Int(n):
        dr_combine_row(i, Int(n), Int(arms), StepUInt64s(t), StepUInt64s(table), Int(count), Int(median) != 0,
                       StepUInt64s(cols))


def k_dr_cross(cols: WP64, st: WP64, one: Int32, two: Int32, w: WP64, weighted: Int32, n: Int32, dst: WP64):
    """Row i's term of the covariance of treatments `one` and `two`, whose three vectors each lie one after another at `cols`
    and whose DRS_COUNT statistics at `st`."""
    var i = _tid()
    if i < Int(n):
        var stats = StepUInt64s(st)
        var j = Int(one)
        var l = Int(two)
        dr_cross_row(i, StepUInt64s(cols.unsafe_offset(3 * Int(n) * j)), StepUInt64s(cols.unsafe_offset(3 * Int(n) * l)),
                     stats.load(j * DRS_COUNT + DRS_ATE), stats.load(l * DRS_COUNT + DRS_ATE), StepUInt64s(w),
                     Int(weighted) != 0, StepUInt64s(dst))


def k_dr_estimates(st: WP64, n: Int32):
    if _tid() == 0:
        dr_estimates(st, Int(n))


def k_dr_spread(cols: WP64, n: Int32, st: WP64, sq: WP64):
    var i = _tid()
    if i < Int(n):
        dr_spread_row(i, cols, Int(n), st, sq)


def k_dr_weigh(cols: WP64, w: WP64, n: Int32, wc: WP64):
    var i = _tid()
    if i < Int(n):
        dr_weigh_row(i, cols, w, Int(n), wc)


def k_dr_spread_weighted(wc: WP64, w: WP64, n: Int32, st: WP64, sq: WP64):
    var i = _tid()
    if i < Int(n):
        dr_spread_weighted_row(i, wc, w, Int(n), st, sq)


def k_dr_errors(st: WP64, n: Int32):
    if _tid() == 0:
        dr_errors(st, Int(n))


def _dr_statistics(ctx: DeviceContext, mut summed: DeviceBuffer[DType.uint64], mut wt: DeviceBuffer[DType.uint64],
                   weighted: Bool, n: Int, mut lens: DeviceBuffer[DType.int64], j: Int, mut st: DeviceBuffer[DType.uint64],
                   mut sq: DeviceBuffer[DType.uint64]) raises:
    """Treatment j's DRS_COUNT statistics (causal/dr.mojo `_dr_statistics`): `summed` holds each treatment's three vectors,
    times the weights in a weighted fit. The last launch is left queued: it reads `st` alone, which the caller holds past its
    own wait (each view's readers are waited for by `dev_sums`)."""
    var first = j * DRS_COUNT
    var own = _dp(summed).unsafe_offset(3 * n * j)
    var phi_v = summed.create_sub_buffer[DType.uint64](3 * n * j, n)
    var a_v = summed.create_sub_buffer[DType.uint64](3 * n * j + n, n)
    var t_v = summed.create_sub_buffer[DType.uint64](3 * n * j + 2 * n, n)
    dev_sums(ctx, phi_v, n, 1, lens, 0, n, st, first + DRS_PHI)
    dev_sums(ctx, t_v, n, 1, lens, 0, n, st, first + DRS_N1)
    dev_sums(ctx, a_v, n, 1, lens, 0, n, st, first + DRS_A)
    var stats = _dp(st).unsafe_offset(first)
    ctx.enqueue_function[k_dr_estimates](stats, Int32(n), grid_dim=1, block_dim=1)
    if weighted:
        ctx.enqueue_function[k_dr_spread_weighted](own, _dp(wt), Int32(n), stats, _dp(sq), grid_dim=cf_grid(n),
                                                   block_dim=CF_TPB)
    else:
        ctx.enqueue_function[k_dr_spread](own, Int32(n), stats, _dp(sq), grid_dim=cf_grid(n), block_dim=CF_TPB)
    var sq_v = sq.create_sub_buffer[DType.uint64](0, n)
    var sq2_v = sq.create_sub_buffer[DType.uint64](n, n)
    dev_sums(ctx, sq_v, n, 1, lens, 0, n, st, first + DRS_SQ)
    dev_sums(ctx, sq2_v, n, 1, lens, 0, n, st, first + DRS_SQ2)
    ctx.enqueue_function[k_dr_errors](stats, Int32(n), grid_dim=1, block_dim=1)
    _ = phi_v^
    _ = a_v^
    _ = t_v^
    _ = sq_v^
    _ = sq2_v^


def op_dr(ctx: DeviceContext, mut r: WordReader) raises:
    """[x (n x d float32), d, y, t (each row's arm), n, folds (int64 n), k, coefs (k times causal/dr.mojo `dr_fold_words`
    float32), logit intercept, clip lo, clip hi, out e (float64, the treatments' propensities, n each), out mu0 (n), out mu1,
    out phi (n a treatment each), out stats (DRS_COUNT float64 a treatment), the sample weights
    summing to n (n float64; 0: none), the iterations M, 1 for their median (0: their mean), the arms, out cross (a float64 a
    pair of treatments)]. With M iterations (causal/dr.mojo
    THE ITERATIONS) the folds are M n words and the coefficients M times the k folds' rows."""
    var x_addr = r.int()
    var d = r.int()
    var y_addr = r.int()
    var t_addr = r.int()
    var n = r.int()
    var f_addr = r.int()
    var k = r.int()
    var c_addr = r.int()
    var logit_intercept = r.int() != 0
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
    var each = 1 if arms == 2 else arms  # the propensity model's decisions a row (causal/nuisance.mojo `propensity_rows`)
    var vectors = dr_vectors(arms)
    var lens = _lens(ctx, n)
    var x = _up32(ctx, x_addr, n * d)
    var y = _up(ctx, y_addr, n, 0)
    var t = _up(ctx, t_addr, n, 0)
    var folds_u = _upi(ctx, f_addr, n * iterations)
    var par_host = List[UInt64](length=2, fill=lo)
    par_host[1] = hi
    var par = _up(ctx, Int(par_host.unsafe_ptr()), 2, 0)
    var fold_rows = (each + arms) * n  # one fold's decisions: the propensity's, then n an arm
    var scores = ctx.enqueue_create_buffer[DType.float32](k * fold_rows)
    var table = ctx.enqueue_create_buffer[DType.uint64](iterations * vectors * n)  # each iteration's THE TABLE
    for m in range(iterations):  # driver-loop: over the iterations
        for f in range(k):  # driver-loop: over the folds
            var words = c_addr + 4 * (m * k + f) * (each + arms) * (d + 1)
            _scores(ctx, x, words, n, d, logit_intercept, scores, f * fold_rows, each)
            for a in range(arms):  # driver-loop: over the fold's outcome models (one device decision each)
                _scores(ctx, x, words + 4 * (each + a) * (d + 1), n, d, True, scores, f * fold_rows + (each + a) * n)
        var at = _dp(table).unsafe_offset(m * vectors * n)
        if arms == 2:
            ctx.enqueue_function[k_dr_nuisance[True]](_dp(scores), _dp(folds_u).unsafe_offset(m * n), Int32(n), Int32(arms),
                                                      _dp(par), at, grid_dim=cf_grid(n), block_dim=CF_TPB)
        else:
            ctx.enqueue_function[k_dr_nuisance[False]](_dp(scores), _dp(folds_u).unsafe_offset(m * n), Int32(n), Int32(arms),
                                                       _dp(par), at, grid_dim=cf_grid(n), block_dim=CF_TPB)
        ctx.enqueue_function[k_dr_arms](_dp(y), _dp(t), Int32(n), Int32(arms), at, grid_dim=cf_grid(n), block_dim=CF_TPB)
        # (the next iteration's decisions go into `scores` after both: one stream, in order)
    dr_answers(ctx, table, t, lens, n, arms, iterations, median, w_addr, out_e, out_m0, out_m1, out_phi, out_st, out_cross)
    _ = len(par_host)
    _ = lens^
    _ = x^
    _ = y^
    _ = t^
    _ = folds_u^
    _ = par^
    _ = scores^
    _ = table^


def dr_answers(ctx: DeviceContext, mut table: DeviceBuffer[DType.uint64], mut t: DeviceBuffer[DType.uint64],
               mut lens: DeviceBuffer[DType.int64], n: Int, arms: Int, iterations: Int, median: Int, w_addr: Int, out_e: Int,
               out_m0: Int, out_m1: Int, out_phi: Int, out_st: Int, out_cross: Int) raises:
    """THE ESTIMATE from each iteration's whole TABLE (causal/dr.mojo `dr_from_table`), into the host words `op_dr` names. The
    table and `t` may still be being written: one stream, in order; waits."""
    var weighted = w_addr != 0
    var treatments = arms - 1
    var cols = ctx.enqueue_create_buffer[DType.uint64](3 * treatments * n)  # each treatment's phi, ATT terms and 1(T = j)
    ctx.enqueue_function[k_dr_combine](_dp(t), _dp(table), Int32(n), Int32(arms), Int32(iterations), Int32(median), _dp(cols),
                                       grid_dim=cf_grid(n), block_dim=CF_TPB)
    var st = ctx.enqueue_create_buffer[DType.uint64](treatments * DRS_COUNT)
    # SAMPLE WEIGHTS: each treatment's three columns times the weights, in a table of their own (phi itself is an answer); an
    # unweighted fit's sums read `cols`
    var wt = _up(ctx, w_addr, n if weighted else 0, 0)
    var weighed = ctx.enqueue_create_buffer[DType.uint64](3 * treatments * n if weighted else 1)
    var sq = ctx.enqueue_create_buffer[DType.uint64](2 * n)
    for j in range(treatments):  # driver-loop: over the treatments
        if weighted:
            ctx.enqueue_function[k_dr_weigh](_dp(cols).unsafe_offset(3 * n * j), _dp(wt), Int32(n),
                                             _dp(weighed).unsafe_offset(3 * n * j), grid_dim=cf_grid(n), block_dim=CF_TPB)
            _dr_statistics(ctx, weighed, wt, True, n, lens, j, st, sq)
        else:
            _dr_statistics(ctx, cols, wt, False, n, lens, j, st, sq)
    if treatments > 1:
        var pairs = ctx.enqueue_create_buffer[DType.uint64](treatments * (treatments - 1) // 2)
        var summed = _dp(cols)
        if weighted:
            summed = _dp(weighed)
        var term = sq.create_sub_buffer[DType.uint64](0, n)
        var pair = 0
        for j in range(treatments):  # driver-loop: over the pairs of treatments
            for l in range(j + 1, treatments):  # driver-loop: the later treatment
                ctx.enqueue_function[k_dr_cross](summed, _dp(st), Int32(j), Int32(l), _dp(wt), Int32(1 if weighted else 0),
                                                 Int32(n), _dp(sq), grid_dim=cf_grid(n), block_dim=CF_TPB)
                dev_sums(ctx, term, n, 1, lens, 0, n, pairs, pair)
                pair += 1
        _down(ctx, pairs, 0, pair, out_cross)
        _ = term^
        _ = pairs^
    ctx.synchronize()
    _down(ctx, table, n, treatments * n, out_e)
    _down(ctx, table, arms * n, n, out_m0)
    _down(ctx, table, (arms + 1) * n, treatments * n, out_m1)
    for j in range(treatments):  # driver-loop: over the treatments' answers
        _down(ctx, cols, 3 * n * j, n, out_phi, n * j)
    _down(ctx, st, 0, treatments * DRS_COUNT, out_st)
    _ = cols^
    _ = weighed^
    _ = wt^
    _ = st^
    _ = sq^


# ================================================================ the X-learner's imputed effects


def k_impute(y: WP64, t: WP64, scores: WPF, n: Int32, dst: WP64):
    var i = _tid()
    var nn = Int(n)
    if i < nn:
        x_impute_row(i, y, t, scores, scores.unsafe_offset(nn), dst)


def op_x_impute(ctx: DeviceContext, mut r: WordReader) raises:
    """[x, d, n, coef mu0 (d + 1), coef mu1 (d + 1), y, t, out imputed (n float64)]."""
    var x_addr = r.int()
    var d = r.int()
    var n = r.int()
    var c0 = r.int()
    var c1 = r.int()
    var y_addr = r.int()
    var t_addr = r.int()
    var out = r.int()
    var x = _up32(ctx, x_addr, n * d)
    var y = _up(ctx, y_addr, n, 0)
    var t = _up(ctx, t_addr, n, 0)
    var scores = ctx.enqueue_create_buffer[DType.float32](2 * n)
    _scores(ctx, x, c0, n, d, True, scores, 0)
    _scores(ctx, x, c1, n, d, True, scores, n)
    var dst = ctx.enqueue_create_buffer[DType.uint64](n)
    ctx.enqueue_function[k_impute](y.unsafe_ptr(), t.unsafe_ptr(), scores.unsafe_ptr(), Int32(n), dst.unsafe_ptr(),
                                   grid_dim=cf_grid(n), block_dim=CF_TPB)
    ctx.synchronize()
    _down(ctx, dst, 0, n, out)
    _ = x^
    _ = y^
    _ = t^
    _ = scores^
    _ = dst^


# ================================================================ effect(X)


def k_effect[kd: Int](scores: WPF, n: Int32, s_word: WP64, dst: WP64):
    """Row i's effect of the kind `kd` (EF_*, chosen once a launch): S the coefficient of T (s_word[0]); T mu1 - mu0; X
    g tau0 + (1 - g) tau1; a linear model its decision. scores: the models' decisions, n words each (T: mu1, mu0; X: tau0,
    tau1, g; linear: one)."""
    var i = _tid()
    var nn = Int(n)
    if i >= nn:
        return
    comptime if kd == EF_S:
        dst[unsafe_offset=i] = s_word[unsafe_offset=0]
    elif kd == EF_T:
        dst[unsafe_offset=i] = dsub(dfrom_f32(scores[unsafe_offset=i]), dfrom_f32(scores[unsafe_offset=nn + i]))
    elif kd == EF_X:
        dst[unsafe_offset=i] = x_blend_word(proba_word(scores[unsafe_offset=2 * nn + i]), dfrom_f32(scores[unsafe_offset=i]), dfrom_f32(scores[unsafe_offset=nn + i]))
    elif kd == EF_GIVEN_LESS:
        dst[unsafe_offset=i] = dneg(dfrom_f32(scores[unsafe_offset=i]))
    elif kd == EF_X_LESS:
        var s = StepWords[DType.float32](scores)
        var one = x_blend_word(proba_word(s.load(2 * nn + i)), dfrom_f32(s.load(i)), dfrom_f32(s.load(nn + i)))
        var other = x_blend_word(proba_word(s.load(5 * nn + i)), dfrom_f32(s.load(3 * nn + i)), dfrom_f32(s.load(4 * nn + i)))
        StepWords[DType.uint64](dst).store(i, dsub(one, other))
    else:
        dst[unsafe_offset=i] = dfrom_f32(scores[unsafe_offset=i])


def k_mean(sum: WP64, n: Int32, count: Int32, dst: WP64):
    """The means of `count` vectors of n words from their sums, one thread each."""
    var i = _tid()
    if i < Int(count):
        dst[unsafe_offset=i] = ddiv(sum[unsafe_offset=i], dfrom_int(Int(n)))


@always_inline
def _models(kind: Int) -> Int:
    """The linear models an effect kind's decision reads."""
    if kind == EF_X_LESS:
        return 6
    return 2 if kind == EF_T or kind == EF_GIVEN_TWO else (3 if kind == EF_X else 1)


@always_inline
def _given(kind: Int) -> Bool:
    """Whether an effect kind's words are predictions, one a row, in the place of coefficients."""
    return kind == EF_GIVEN or kind == EF_GIVEN_LESS or kind == EF_GIVEN_TWO


def _predictions(ctx: DeviceContext, addr: Int, n: Int, mut scores: DeviceBuffer[DType.float32], offset: Int) raises:
    """The n float32 words at `addr` into scores[offset .. offset + n), queued: the words outlive the caller's wait."""
    var view = scores.create_sub_buffer[DType.float32](offset, n)
    ctx.enqueue_copy(dst_buf=view, src_ptr=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=addr))
    _ = view^


def _effect_launch[kd: Int](ctx: DeviceContext, mut scores: DeviceBuffer[DType.float32], n: Int,
                            mut s_word: DeviceBuffer[DType.uint64], dst: WP64) raises:
    ctx.enqueue_function[k_effect[kd]](_dp(scores), Int32(n), _dp(s_word), dst, grid_dim=cf_grid(n), block_dim=CF_TPB)


def _effect_into(ctx: DeviceContext, kind: Int, mut x: DeviceBuffer[DType.float32], d: Int, n: Int, c_addr: Int,
                 mut scores: DeviceBuffer[DType.float32], dst: WP64, apart: Int) raises -> DeviceBuffer[DType.uint64]:
    """One fitted learner's effects of the n rows of x into dst (n words), queued. The answer is the kernel's one-word
    input: the caller holds it past its own wait. `apart`: the words from the first predictions of an EF_GIVEN_TWO to the
    second's."""
    var formula = kind
    var s_host = List[UInt64](length=1, fill=UInt64(0))
    var w = d + 1
    if kind == EF_S:
        # word d, the difference of the two arms' coefficients (causal/meta.mojo `contrast_words`), widened exactly
        s_host[0] = dfrom_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=c_addr)[unsafe_offset=d])
    elif kind == EF_T:
        _scores(ctx, x, c_addr + 4 * 1 * w, n, d, True, scores, 0)  # mu1 (row 1)
        _scores(ctx, x, c_addr, n, d, True, scores, n)  # mu0 (row 0)
    elif kind == EF_X or kind == EF_X_LESS:
        for side in range(1 if kind == EF_X else 2):  # driver-loop: over the one or two fitted tables
            var table = c_addr + 4 * 5 * w * side
            _scores(ctx, x, table + 4 * 2 * w, n, d, True, scores, 3 * n * side)  # tau0 (row 2)
            _scores(ctx, x, table + 4 * 3 * w, n, d, True, scores, (3 * side + 1) * n)  # tau1 (row 3)
            _scores(ctx, x, table + 4 * 4 * w, n, d, True, scores, (3 * side + 2) * n)  # g (row 4)
    elif kind == EF_GIVEN_TWO:
        _predictions(ctx, c_addr + 4 * apart, n, scores, 0)
        _predictions(ctx, c_addr, n, scores, n)
        formula = EF_T  # the first less the second
    elif _given(kind):
        _predictions(ctx, c_addr, n, scores, 0)
    else:
        _scores(ctx, x, c_addr, n, d, True, scores, 0)
    # read by the S kernel alone: any other kind's word is not written (an upload waits, and a bootstrap comes here once a replicate)
    var s_word = _up(ctx, Int(s_host.unsafe_ptr()), 1 if kind == EF_S else 0, 0)
    _ = len(s_host)
    if formula == EF_S:
        _effect_launch[EF_S](ctx, scores, n, s_word, dst)
    elif formula == EF_T:
        _effect_launch[EF_T](ctx, scores, n, s_word, dst)
    elif formula == EF_X:
        _effect_launch[EF_X](ctx, scores, n, s_word, dst)
    elif formula == EF_GIVEN_LESS:
        _effect_launch[EF_GIVEN_LESS](ctx, scores, n, s_word, dst)
    elif formula == EF_X_LESS:
        _effect_launch[EF_X_LESS](ctx, scores, n, s_word, dst)
    else:
        _effect_launch[EF_LINEAR](ctx, scores, n, s_word, dst)
    return s_word^


def op_effect(ctx: DeviceContext, mut r: WordReader) raises:
    """[kind (EF_*), x, d, n, coefs (rows of d + 1 float32; S: one row of d + 2), want mean, out effect (n float64),
    out mean (float64 word)]."""
    var kind = r.int()
    var x_addr = r.int()
    var d = r.int()
    var n = r.int()
    var c_addr = r.int()
    var want_mean = r.int() != 0
    var out = r.int()
    var out_mean = r.int()
    var lens = _lens(ctx, n)
    var x = _up32(ctx, x_addr, n * d)
    var scores = ctx.enqueue_create_buffer[DType.float32](max(_models(kind) * n, 1))
    var dst = ctx.enqueue_create_buffer[DType.uint64](n)
    var s_word = _effect_into(ctx, kind, x, d, n, c_addr, scores, _dp(dst), n)
    var msum = ctx.enqueue_create_buffer[DType.uint64](1)
    var mean = ctx.enqueue_create_buffer[DType.uint64](1)
    if want_mean:
        dev_sums(ctx, dst, n, 1, lens, 0, n, msum, 0)
        ctx.enqueue_function[k_mean](msum.unsafe_ptr(), Int32(n), Int32(1), mean.unsafe_ptr(), grid_dim=1, block_dim=1)
    ctx.synchronize()
    _down(ctx, dst, 0, n, out)
    if want_mean:
        _down(ctx, mean, 0, 1, out_mean)
    _ = lens^
    _ = x^
    _ = scores^
    _ = s_word^
    _ = dst^
    _ = msum^
    _ = mean^


# ================================================================ the bootstrap interval of effect(X)

#: The replicates' effects one block of rows may hold (256 MiB of float64 words): a block's rows are this over the
#: replicates, so a large X needs no more device memory than a small one. A row's interval does not depend on its block.
comptime _BOOT_WORDS = 1 << 25


def k_boot(reps: WP64, m: Int32, count: Int32, estimate: WP64, kind: Int32, low: Int32, high: Int32, given: WP64,
           lower: WP64, upper: WP64):
    var i = _tid()
    if i < Int(m):
        boot_interval_row(i, StepUInt64s(reps), Int(m), Int(count), StepUInt64s(estimate), Int(kind), Int(low), Int(high),
                          StepUInt64s(given), StepUInt64s(lower), StepUInt64s(upper))


def op_effect_means(ctx: DeviceContext, mut r: WordReader) raises:
    """[effect kind (EF_*), x, d, n, coefs of the learners (count x words float32), words, count, out means (count float64)].
    The mean effect over the rows of a fitted learner and of each of its replicates: `op_effect`'s launches and folds over
    one upload of x, as many learners at once as `_BOOT_WORDS` holds and one read of their means at the end."""
    var kind = r.int()
    var x_addr = r.int()
    var d = r.int()
    var n = r.int()
    var c_addr = r.int()
    var words = r.int()
    var count = r.int()
    var out_means = r.int()
    var lens = _lens(ctx, n)
    var x = _up32(ctx, x_addr, n * d)
    var most = max(min(count, _BOOT_WORDS // max(n, 1)), 1)
    var scores = ctx.enqueue_create_buffer[DType.float32](max(_models(kind) * n, 1))
    var effects = ctx.enqueue_create_buffer[DType.uint64](most * n)
    var sums = ctx.enqueue_create_buffer[DType.uint64](count)
    var means = ctx.enqueue_create_buffer[DType.uint64](count)
    for first in range(0, count, most):  # driver-loop: over the blocks of learners
        var m = min(most, count - first)
        var held = List[DeviceBuffer[DType.uint64]](capacity=m)
        for b in range(m):  # driver-loop: over the block's fitted models
            held.append(_effect_into(ctx, kind, x, d, n, c_addr + 4 * (first + b) * words, scores,
                                     _dp(effects).unsafe_offset(b * n), n))
        dev_sums(ctx, effects, n, m, lens, 0, n, sums, first)
        _ = held^
    ctx.enqueue_function[k_mean](_dp(sums), Int32(n), Int32(count), _dp(means), grid_dim=cf_grid(count), block_dim=CF_TPB)
    ctx.synchronize()
    _down(ctx, means, 0, count, out_means)
    _ = lens^
    _ = x^
    _ = scores^
    _ = effects^
    _ = sums^
    _ = means^


def op_boot(ctx: DeviceContext, mut r: WordReader) raises:
    """[effect kind (EF_*), x, d, n, coefs of the fit and of its B replicates ((1 + B) x words float32), words, B, bootstrap
    type (BOOT_*), low rank, high rank, [low part, high part, z] (3 float64), out lower, out upper (n float64 each)].
    causal/bootstrap.mojo THE INTERVALS: every replicate's effects by `op_effect`'s launches, then one thread a row."""
    var kind = r.int()
    var x_addr = r.int()
    var d = r.int()
    var n = r.int()
    var c_addr = r.int()
    var words = r.int()
    var count = r.int()
    var boot = r.int()
    var low = r.int()
    var high = r.int()
    var given = _up(ctx, r.int(), 3, 0)
    var out_lower = r.int()
    var out_upper = r.int()
    var x = _up32(ctx, x_addr, n * d)
    var most = max(min(n, _BOOT_WORDS // max(count, 1)), 1)
    var scores = ctx.enqueue_create_buffer[DType.float32](_models(kind) * most)
    var reps = ctx.enqueue_create_buffer[DType.uint64](count * most)
    var estimate = ctx.enqueue_create_buffer[DType.uint64](most)
    var lower = ctx.enqueue_create_buffer[DType.uint64](most)
    var upper = ctx.enqueue_create_buffer[DType.uint64](most)
    var at = 0
    while at < n:  # driver-loop: over the blocks of rows
        var m = min(most, n - at)
        var rows = x.create_sub_buffer[DType.float32](at * d, max(m * d, 1))
        var from_row = c_addr + (4 * at if _given(kind) else 0)  # (given predictions: `words` is n, of two treatments 2 n)
        var held = List[DeviceBuffer[DType.uint64]](capacity=count + 1)
        held.append(_effect_into(ctx, kind, rows, d, m, from_row, scores, _dp(estimate), n))
        for b in range(count):  # driver-loop: over the replicates' fitted models
            held.append(_effect_into(ctx, kind, rows, d, m, from_row + 4 * (b + 1) * words, scores,
                                     _dp(reps).unsafe_offset(b * m), n))
        ctx.enqueue_function[k_boot](_dp(reps), Int32(m), Int32(count), _dp(estimate), Int32(boot), Int32(low), Int32(high),
                                     _dp(given), _dp(lower), _dp(upper), grid_dim=cf_grid(m), block_dim=CF_TPB)
        ctx.synchronize()
        _down(ctx, lower, 0, m, out_lower, at)
        _down(ctx, upper, 0, m, out_upper, at)
        _ = held^
        _ = rows^
        at += m
    _ = given^
    _ = x^
    _ = scores^
    _ = reps^
    _ = estimate^
    _ = lower^
    _ = upper^
