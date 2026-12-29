# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RUN of the statistics functions (lane stats-kit-1, 2026-11-29): the typed operands and the stage builders of
their x_prep programs (units in x_prep/stats_tests.mojo and rank_genes_groups' x_prep/markers.mojo).

The door (bindings/stats_tests_native_door.mojo) is UNPACK (the operands as float32 words with their strides,
the method words), then ONE program built here and run, then the float64 tails (core/tails64.mojo), then PACK. No builder reads a field, a mode or an entry
table; no Python import (tools/python_free_dirs.sh). Every stage's units are the features (or the p-values), one
thread each; staging is a handful of words per stage, and the operands go to the device once.
"""
from std.memory import bitcast
from x_prep.preprocessing_program import prep_program_stage
from core.host_column import host_items
from core.host_parallel import host_parallelize
from core.msel_split_words import StResample  # audit layer-ens: moved there unchanged
from core.tails64 import normal_p, student_p, ratio_p, student_ppf, inf64
from x_prep.prep_encode_prog_run import EncProgram, enc_input
from x_prep.stats_tests import (
    ST_GATHER2, ST_GATHER1, ST_SEG_SORT, ST_STATS, ST_RANKSUM, ST_ANY, ST_RS_SCORE, ST_SIGNED_RANK, ST_SR_SCORE,
    ST_TRIM_STATS, ST_T_SCORE, ST_RANK_BLOCKS, ST_T_BLOCKS,
    ST_ANY_BLOCK, ST_SR_WORDS, ST_T_ONE, ST_TAIL_EXACT,
    ST_P_COPY, ST_P_DIFF, ST_P_RANK, ST_P_FOLD, ST_P_RS_FIN, ST_P_SRANK, ST_P_SR_FIN, ST_P_TSUM, ST_P_TSS,
    ST_P_T_FIN, ST_P_TRIM1, ST_P_TRIM2, ST_P_TRIM_FIN, ST_PREC,
    ST_F_OMIT, ST_R_W2, ST_R_SW, ST_R_IND, ST_R_FLIP, ST_R_T, ST_R_FIN, ST_R_CHUNK, ST_R_REC, ST_R_PERM, ST_R_MC,
    ST_M_EXACT, ST_M_AUTO, ST_F_FITS, ST_SR_EXACT_MAX,
    ST_ALT_LESS, ST_ALT_GREATER, ST_Z_WILCOX,
)
from x_prep.arrangements import st_binom_fits, st_binom_upto
from core.padjust_words import (
    ADJ_BONFERRONI, ADJ_SIDAK, ADJ_HOLM, ADJ_HOLM_SIDAK, ADJ_BH, ADJ_BY, MT_SIMES_HOCHBERG, MT_HOMMEL, MT_FDR_TSBH,
    MT_FDR_TSBKY, MT_FDR_GBS, MT_LFDR,
)
from checks.numerics import identical_pow64, identical_mul64
from std.math import nan
# lane stats-resample-1: the resample family's stream keys (FNV of the seed and the kind byte, host only)
from core.resample_index_map import (
    resample_key, key_lo, key_hi, RESAMPLE_KIND_PERMUTATION, RESAMPLE_KIND_PERM_SAMPLES, RESAMPLE_KIND_MONTE_CARLO,
)

#: x_prep/units.mojo op 0, `sort_cols` (the device's parallel column sort, x_prep/dsort.mojo / dradix.mojo; the
#: host's split column sort, x_prep/host/sort.mojo)
comptime OP_SORT_COLS = 0

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _U32P = MutPointer[UInt32, MutUntrackedOrigin]


@fieldwise_init
struct StOperand(Copyable, Movable):
    """One admitted operand: `owner`, the door's owner index of its float32 words (`words` of them); sample i of
    feature c at word i*si + c*sc; `n` samples along the axis."""
    var owner: Int
    var words: Int
    var n: Int
    var si: Int
    var sc: Int


@fieldwise_init
struct StPlan(Copyable, Movable):
    """Arena offsets the door reads after the run (host words): `out`, the result blocks (d words each, in the
    unit's order); `flag`, the int word that is 1 when an input held a NaN (the corrections run no program; a p-value
    outside [0, 1]); `mask`, unused (-1).
    The program offsets a resampling method's stages read (lane stats-resample-1, `resample_stage`; recorded by
    every builder, read only when a call asked for a resampling method): `xin`, `yin` the operands' input words;
    `start`, `nans`, `aux` the START, NANS and (signed ranks) NZ words; `xrun` with `xstride` and `yrun` with
    `ystride` the sorted runs (rank sums, Yuen) or the differences and sorted |d| (signed ranks), `yrel` 1 when y's run
    follows x's m0 words in one gathered column; `sample` 1 on the sample route."""
    var out: Int
    var flag: Int
    var mask: Int
    var xin: Int
    var yin: Int
    var start: Int
    var nans: Int
    var aux: Int
    var xrun: Int
    var xstride: Int
    var yrun: Int
    var ystride: Int
    var yrel: Int
    var sample: Int


# ---------------------------------------------------------------- the route rule (lane devices-gaps-a)

#: THE ROUTE RULE (lane devices-gaps-a, 2026-11-29), from the shape alone (so every column takes the same route and
#: holds the same words). The per-feature route runs one unit per feature, each walking its n samples: it fills
#: the device only with many features. With fewer than ST_PAR_FEATURES features (a few SMs' worth of threads,
#: under one wave of any of our GPUs) and at least ST_PAR_MIN_SAMPLES samples (16 chunks: below that a feature's
#: serial walk costs less than the sample route's extra launches) a test takes the sample route
#: (x_prep/stats_tests.mojo "the sample route"): units of ST_PAR_CHUNK samples, folds of ST_PAR_FOLD records. The
#: constants are thread-occupancy and launch-cost sizes, never a dataset's shape; the rule covers every neighbour.
comptime ST_PAR_FEATURES = 1024
comptime ST_PAR_MIN_SAMPLES = 4096
comptime ST_PAR_CHUNK = 256
comptime ST_PAR_FOLD = 64


def st_par_chunk(n: Int, d: Int, forced: Int) -> Int:
    """The sample route's chunk for a test of d features of n (pooled) samples, 0 for the per-feature route.
    `forced` > 0 (the native checks only) takes the sample route with that chunk and fold width at any shape."""
    if forced > 0:
        return forced
    # the last test keeps the route inside the device sort's scratch (x_prep/dradix.mojo `radix_scratch_words`,
    # about 2.5 words per sorted word, Int32 offsets): a size bound, never a shape
    if d < ST_PAR_FEATURES and n >= ST_PAR_MIN_SAMPLES and 3 * n * d < (1 << 31):
        return ST_PAR_CHUNK
    return 0


def _par_fold(mut prog: EncProgram, rec: Int, cnt: Int, d: Int, w: Int) -> Int:
    """Fold d features' `cnt` partial records (x_prep/stats_tests.mojo ST_PREC words each, feature-major) to one
    per feature: levels of `st_p_fold_unit` over groups of w, a fixed tree set by (cnt, w). The final records."""
    var src = rec
    var c = cnt
    while c > 1:  # driver-loop: over the fold levels (log_w of the chunk count: sizes only)
        var ng = (c + w - 1) // w
        var dst = prog.work(ST_PREC * d * ng)
        prep_program_stage(prog.program, ST_P_FOLD, d * ng, src, c, dst, w, ng)
        src = dst
        c = ng
    return src


def _par_sorted(mut prog: EncProgram, x: StOperand, xo: Int, d: Int) -> Int:
    """Sample x of d features sorted column by column (`sort_cols`, canonical words, NaN last) into its own block,
    S[c*n ..]: read in place when its samples are already the rows of a d-wide matrix, else through one
    `st_p_copy_unit` pass. The block's offset."""
    var src = xo
    if not ((x.si == d and x.sc == 1) or (d == 1 and x.si == 1)):
        src = prog.work(x.n * d)
        prep_program_stage(prog.program, ST_P_COPY, x.n * d, xo, x.n, x.si, x.sc, src, d)
    var s = prog.work(x.n * d)
    prep_program_stage(prog.program, OP_SORT_COLS, d, src, x.n, d, s, 1)
    return s


def _any_flag(mut prog: EncProgram, src: Int, count: Int, stride: Int, off: Int, isfloat: Bool, dst: Int):
    """dst (an int word) = 1 when an item of `count` (word src + i*stride + off) is > 0: one ST_ANY stage over
    blocks of ST_ANY_BLOCK items, one over the blocks' flags."""
    var nb = max(1, (count + ST_ANY_BLOCK - 1) // ST_ANY_BLOCK)
    var part = prog.work(nb)
    prep_program_stage(prog.program, ST_ANY, nb, src, count, stride, off, part, ST_ANY_BLOCK, 1 if isfloat else 0)
    prep_program_stage(prog.program, ST_ANY, 1, part, nb, 1, 0, dst, nb, 0)


def _fold_w(par: Int) -> Int:
    """The fold width of the sample route: ST_PAR_FOLD, or the native checks' forced width (at least 2)."""
    if par > 0:
        return max(2, par)
    return ST_PAR_FOLD


def rank_sum_stage(mut prog: EncProgram, x: StOperand, y: StOperand, d: Int, flags: Int, mwu: Bool,
                   kmax: Int, par: Int = 0) -> StPlan:
    """mannwhitneyu / ranksums: the gather (NaNs left out per feature), rank_genes_groups' segment sort and exact
    rank sums with x a group against y as the reference group, then the score. `kmax` >= 0: the exact counts'
    bound (2 (kmax + 1) words per feature); -1: no exact p-value can be asked. OUT: THE TAIL WORDS (x_prep/stats_tests.mojo).
    The sample route (`st_par_chunk`; `par` > 0 forces it, native checks only): both samples sorted by
    `sort_cols`, the doubled ranks and tie terms per chunk, the fold, then the same START / NANS / R2T words."""
    var n = x.n + y.n
    var out = prog.alloc(ST_RANK_BLOCKS * d)
    # [any tie, any NaN]: host words (the door reads the NaN flag for nan_policy='raise')
    var anyw = prog.alloc(2)
    var xo = enc_input(prog, x.words, x.owner)
    var yo = enc_input(prog, y.words, y.owner)
    var ch = st_par_chunk(n, d, par)
    var start: Int
    var nans: Int
    var r2t: Int
    var scr = -1
    # the sorted runs, for a resampling method's operand (`resample_stage`)
    var xrun: Int
    var xst: Int
    var yrun: Int
    var yst: Int
    var yrel: Int
    if ch > 0:
        start = prog.work(3 * d)
        nans = prog.work(d)
        r2t = prog.work(4 * d)
        if kmax >= 0:
            scr = prog.work(2 * (kmax + 1) * d)
        var sx = _par_sorted(prog, x, xo, d)
        var sy = _par_sorted(prog, y, yo, d)
        xrun = sx
        xst = x.n
        yrun = sy
        yst = y.n
        yrel = 0
        var tie = 1 if mwu else 0
        # the tie terms need y's run starts too; the rank sums only x's positions
        var pooled = x.n + (y.n if mwu else 0)
        var nch = max(1, (pooled + ch - 1) // ch)
        var rec = prog.work(ST_PREC * d * nch)
        prep_program_stage(prog.program, ST_P_RANK, d * nch, sx, x.n, sy, y.n, rec, ch, nch, tie)
        var one = _par_fold(prog, rec, nch, d, _fold_w(par))
        prep_program_stage(prog.program, ST_P_RS_FIN, d, one, sx, x.n, sy, y.n, start, nans, r2t, tie)
    else:
        var g = prog.work(n * d)
        start = prog.work(3 * d)
        nans = prog.work(d)
        r2t = prog.work(4 * d)
        var cur = prog.work(4 * d)
        if kmax >= 0:
            scr = prog.work(2 * (kmax + 1) * d)
        prep_program_stage(prog.program, ST_GATHER2, d, xo, x.n, x.si, x.sc, yo, y.n, y.si, y.sc, g, start, nans)
        prep_program_stage(prog.program, ST_SEG_SORT, 2 * d, g, n, d, start, 2)
        prep_program_stage(prog.program, ST_RANKSUM, d, g, n, 2, d, start, 1, cur, r2t, 1 if mwu else 0)
        xrun = g
        xst = n
        yrun = g
        yst = n
        yrel = 1
    if mwu:
        _any_flag(prog, r2t, d, 4, 2, True, anyw)
    _any_flag(prog, nans, d, 1, 0, False, anyw + 1)
    prep_program_stage(prog.program, ST_RS_SCORE, d, start, r2t, nans, out, d, flags, anyw, scr, max(kmax, 0),
                       x.n, y.n)
    return StPlan(out, anyw + 1, -1, xo, yo, start, nans, -1, xrun, xst, yrun, yst, yrel, 1 if ch > 0 else 0)


def signed_rank_stage(mut prog: EncProgram, x: StOperand, y: StOperand, paired: Bool, d: Int, flags: Int,
                      zmode: Int, zdrop: Bool, hw: Int, par: Int = 0) -> StPlan:
    """wilcoxon: the one-sample or paired differences (NaNs, and zeros under 'wilcox', left out per feature), their
    |d| sorted (rank_genes_groups' segment sort), the signed-rank sums, then the score. `hw` > 0: the exact
    counts' (or the sign-flip ranks') words per feature. OUT: THE TAIL WORDS (x_prep/stats_tests.mojo).
    The sample route (`st_par_chunk`; `par` > 0 forces it): the differences in place (`st_p_diff_unit`), the kept
    |d| sorted by `sort_cols` (left-out samples as NaN, last), the signed ranks and tie terms per chunk, the fold,
    then the same SR / START / NANS / NZ words; the score reads the sorted |d| (its first m words are the
    per-feature route's sorted kept |d|)."""
    var n = x.n
    var out = prog.alloc(ST_RANK_BLOCKS * d)
    # [any tie, any zero, any NaN]: host words
    var anyw = prog.alloc(3)
    var xo = enc_input(prog, x.words, x.owner)
    var yo = -1
    if paired:
        yo = enc_input(prog, y.words, y.owner)
    var ch = st_par_chunk(n, d, par)
    var dd: Int
    var aa: Int
    var start: Int
    var nans: Int
    var nz: Int
    var sr: Int
    var scr = -1
    if ch > 0:
        dd = prog.work(n * d)
        var a_rows = prog.work(n * d)
        start = prog.work(2 * d)
        nans = prog.work(d)
        nz = prog.work(d)
        sr = prog.work(ST_SR_WORDS * d)
        if hw > 0:
            scr = prog.work(hw * d)
        prep_program_stage(prog.program, ST_P_DIFF, n * d, xo, n, x.si, x.sc, yo, y.si, y.sc, a_rows, dd, d,
                           1 if zdrop else 0)
        aa = prog.work(n * d)
        prep_program_stage(prog.program, OP_SORT_COLS, d, a_rows, n, d, aa, 1)
        var nch = max(1, (n + ch - 1) // ch)
        var rec = prog.work(ST_PREC * d * nch)
        prep_program_stage(prog.program, ST_P_SRANK, d * nch, dd, aa, n, rec, ch, nch, 1 if zdrop else 0, zmode)
        var one = _par_fold(prog, rec, nch, d, _fold_w(par))
        prep_program_stage(prog.program, ST_P_SR_FIN, d, one, n, sr, start, nans, nz, 1 if zdrop else 0)
    else:
        dd = prog.work(n * d)
        aa = prog.work(n * d)
        start = prog.work(2 * d)
        nans = prog.work(d)
        nz = prog.work(d)
        sr = prog.work(ST_SR_WORDS * d)
        if hw > 0:
            scr = prog.work(hw * d)
        prep_program_stage(prog.program, ST_GATHER1, d, xo, n, x.si, x.sc, yo, y.si, y.sc, dd, aa, start, nans,
                           1 if zdrop else 0, 2, nz)
        prep_program_stage(prog.program, ST_SEG_SORT, d, aa, n, d, start, 1)
        prep_program_stage(prog.program, ST_SIGNED_RANK, d, dd, aa, n, start, sr, zmode)
    _any_flag(prog, sr, d, ST_SR_WORDS, 7, False, anyw)
    _any_flag(prog, nz, d, 1, 0, False, anyw + 1)
    _any_flag(prog, nans, d, 1, 0, False, anyw + 2)
    prep_program_stage(prog.program, ST_SR_SCORE, d, start, sr, nans, out, d, flags, anyw, scr, max(hw, 0), n, aa,
                       n, nz, dd)
    # the differences (D) and their sorted |d| (A), for a resampling method's operand (`resample_stage`)
    return StPlan(out, anyw + 2, -1, xo, yo, start, nans, nz, dd, n, aa, n, 0, 1 if ch > 0 else 0)


def ttest_ind_stage(mut prog: EncProgram, x: StOperand, y: StOperand, d: Int, flags: Int, kind: Int,
                    trim_g: List[Int], par: Int = 0) -> StPlan:
    """ttest_ind: the gather, then rank_genes_groups' group means and variances (x a group, y the reference), or
    with `trim_g` (the door's int(m * trim) for m = 0 .. max size) the segment sort and Yuen's statistics; then the
    score. OUT: statistic, p-value, df, standard error, estimate.
    The sample route (`st_par_chunk`; `par` > 0 forces it): the two moment passes per chunk read the operands in
    place (Yuen's: both samples sorted by `sort_cols` first), each folded, then the same STATS / START / NANS (/ H)
    words."""
    var n = x.n + y.n
    var out = prog.alloc(ST_T_BLOCKS * d)
    var anyw = prog.alloc(1)
    var xo = enc_input(prog, x.words, x.owner)
    var yo = enc_input(prog, y.words, y.owner)
    var ch = st_par_chunk(n, d, par)
    if ch > 0:
        var start = prog.work(3 * d)
        var nans = prog.work(d)
        var stats = prog.work(4 * d)
        var nch = max(1, (n + ch - 1) // ch)
        var w = _fold_w(par)
        var hw = -1
        # Yuen's sorted runs, for a resampling method's null (`resample_stage`)
        var xrun = -1
        var yrun = -1
        if len(trim_g) > 0:
            var gt = prog.put_ints(trim_g)
            hw = prog.work(2 * d)
            var sx = _par_sorted(prog, x, xo, d)
            var sy = _par_sorted(prog, y, yo, d)
            xrun = sx
            yrun = sy
            var rec1 = prog.work(ST_PREC * d * nch)
            prep_program_stage(prog.program, ST_P_TRIM1, d * nch, sx, x.n, sy, y.n, gt, rec1, ch, nch)
            var one1 = _par_fold(prog, rec1, nch, d, w)
            var rec2 = prog.work(ST_PREC * d * nch)
            prep_program_stage(prog.program, ST_P_TRIM2, d * nch, sx, x.n, sy, y.n, gt, rec2, ch, nch, one1)
            var one2 = _par_fold(prog, rec2, nch, d, w)
            prep_program_stage(prog.program, ST_P_TRIM_FIN, d, sx, x.n, sy, y.n, gt, one1, one2, start, nans,
                               stats, d, hw)
        else:
            var rec1 = prog.work(ST_PREC * d * nch)
            prep_program_stage(prog.program, ST_P_TSUM, d * nch, xo, x.n, x.si, x.sc, yo, y.n, y.si, y.sc, rec1,
                               ch, nch, 0)
            var one1 = _par_fold(prog, rec1, nch, d, w)
            var rec2 = prog.work(ST_PREC * d * nch)
            prep_program_stage(prog.program, ST_P_TSS, d * nch, xo, x.n, x.si, x.sc, yo, y.n, y.si, y.sc, rec2,
                               ch, nch, 0, one1)
            var one2 = _par_fold(prog, rec2, nch, d, w)
            prep_program_stage(prog.program, ST_P_T_FIN, d, one1, one2, start, nans, stats, d)
        _any_flag(prog, nans, d, 1, 0, False, anyw)
        prep_program_stage(prog.program, ST_T_SCORE, d, start, stats, nans, out, d, flags, -1, kind, hw, 0)
        return StPlan(out, anyw, -1, xo, yo, start, nans, -1, xrun, x.n, yrun, y.n, 0, 1)
    var g = prog.work(n * d)
    var start = prog.work(3 * d)
    var nans = prog.work(d)
    var stats = prog.work(4 * d)
    prep_program_stage(prog.program, ST_GATHER2, d, xo, x.n, x.si, x.sc, yo, y.n, y.si, y.sc, g, start, nans)
    var hw = -1
    if len(trim_g) > 0:
        var gt = prog.put_ints(trim_g)
        hw = prog.work(2 * d)
        prep_program_stage(prog.program, ST_SEG_SORT, 2 * d, g, n, d, start, 2)
        prep_program_stage(prog.program, ST_TRIM_STATS, d, g, n, start, gt, stats, d, hw)
    else:
        prep_program_stage(prog.program, ST_STATS, d, g, n, 2, d, start, 1, stats)
    _any_flag(prog, nans, d, 1, 0, False, anyw)
    prep_program_stage(prog.program, ST_T_SCORE, d, start, stats, nans, out, d, flags, -1, kind, hw, 0)
    # with trim, G's two segments are each sorted (Yuen's runs, y's after x's m0 words); else the raw operands
    var grun = g if len(trim_g) > 0 else -1
    return StPlan(out, anyw, -1, xo, yo, start, nans, -1, grun, n, grun, n, 1, 0)


def ttest_one_stage(mut prog: EncProgram, x: StOperand, y: StOperand, paired: Bool, d: Int, flags: Int,
                    pop: StOperand, pop_given: Bool, pop_value: Float64, par: Int = 0) -> StPlan:
    """ttest_1samp (x against popmean) / ttest_rel (the differences x - y against 0): the one-sample gather, the
    group statistics of the differences against an empty reference group, then the one-sample score. `pop`: a
    per-feature popmean array (pop_given, n == d words), else the one value `pop_value` (or 0 for ttest_rel)."""
    var n = x.n
    var out = prog.alloc(ST_T_BLOCKS * d)
    var anyw = prog.alloc(1)
    var xo = enc_input(prog, x.words, x.owner)
    var yo = -1
    if paired:
        yo = enc_input(prog, y.words, y.owner)
    var pop_at = -1
    var pop_stride = 0
    if pop_given:
        pop_at = enc_input(prog, pop.words, pop.owner)
        pop_stride = 1
    elif not paired:
        var one: List[Float64] = [pop_value]
        pop_at = prog.put_floats(one)
    var ch = st_par_chunk(n, d, par)
    var start: Int
    var nans: Int
    var stats: Int
    if ch > 0:
        # the sample route: the two moment passes of the differences per chunk, folded (no gather)
        start = prog.work(3 * d)
        nans = prog.work(d)
        stats = prog.work(4 * d)
        var nch = max(1, (n + ch - 1) // ch)
        var w = _fold_w(par)
        var rec1 = prog.work(ST_PREC * d * nch)
        prep_program_stage(prog.program, ST_P_TSUM, d * nch, xo, n, x.si, x.sc, yo, 0, y.si, y.sc, rec1, ch, nch, 1)
        var one1 = _par_fold(prog, rec1, nch, d, w)
        var rec2 = prog.work(ST_PREC * d * nch)
        prep_program_stage(prog.program, ST_P_TSS, d * nch, xo, n, x.si, x.sc, yo, 0, y.si, y.sc, rec2, ch, nch, 1,
                           one1)
        var one2 = _par_fold(prog, rec2, nch, d, w)
        prep_program_stage(prog.program, ST_P_T_FIN, d, one1, one2, start, nans, stats, d)
    else:
        var dd = prog.work(n * d)
        start = prog.work(3 * d)
        nans = prog.work(d)
        var nz = prog.work(d)
        stats = prog.work(4 * d)
        prep_program_stage(prog.program, ST_GATHER1, d, xo, n, x.si, x.sc, yo, y.si, y.sc, dd, -1, start, nans, 0, 3,
                           nz)
        prep_program_stage(prog.program, ST_STATS, d, dd, n, 2, d, start, 1, stats)
    _any_flag(prog, nans, d, 1, 0, False, anyw)
    prep_program_stage(prog.program, ST_T_SCORE, d, start, stats, nans, out, d, flags, pop_at, ST_T_ONE, -1,
                       pop_stride)
    return StPlan(out, anyw, -1, xo, yo, start, nans, -1, -1, 0, -1, 0, 0, 1 if ch > 0 else 0)


# ---------------------------------------------------------------- the resampling methods (lane stats-resample-1)


# `StResample` (a resampling method's words) lives in core/msel_split_words.mojo (audit layer-ens, 2026-12-10: moved
# unchanged, so the SPLIT member, which reads PermutationMethod / MonteCarloMethod into it, does not import this run);
# imported at the top of this file


#: `resample_stage`'s tests
comptime ST_RS_MWU = 0
comptime ST_RS_WILCOXON = 1
comptime ST_RS_TTEST = 2
#: the largest device scratch (words) the Monte Carlo trimmed null keeps, one sample pair per null unit: a memory
#: size (256 MB), never a shape; a larger call takes more replicates per unit instead
comptime ST_R_SCRATCH_WORDS = 1 << 26


def resample_stage(mut prog: EncProgram, plan: StPlan, rs: StResample, test: Int, x: StOperand, y: StOperand,
                   d: Int, flags: Int, kind: Int, trim_g: List[Int], zdrop: Bool) raises -> Int:
    """A resampling method's stages, appended after a test's own stages (`plan` its builder's offsets, so the test's
    statistic, its other outputs and its stages are the asymptotic call's): the operand (Mann-Whitney's doubled
    midranks ST_R_W2, Wilcoxon's signed doubled ranks ST_R_SW, once per (feature, position)); ONE null stage of d x
    nch units holding every resample of every feature (ST_R_IND, ST_R_FLIP, ST_R_T; x_prep/stats_tests.mojo "the
    resampling methods"); the finish ST_R_FIN, per feature, writing the rank tests' TAIL WORDS at plan.out, or for
    ttest_ind 4d host words whose offset is returned (else -1). `trim_g`: ttest_ind's int(m * trim) table (empty:
    no trim); `zdrop`: wilcoxon's 'wilcox' zero method. The bounds are refused by name before any stage."""
    var who = String("mannwhitneyu") if test == ST_RS_MWU else (String("wilcoxon") if test == ST_RS_WILCOXON
                                                                 else String("ttest_ind"))
    var alt = flags & 3
    var omit = 1 if (flags & ST_F_OMIT) != 0 else 0
    var l = x.n if test == ST_RS_WILCOXON else x.n + y.n
    if d * l >= (1 << 31):
        raise Error("ValueError: " + who + ": a resampling method addresses every (feature, sample) position of one"
                    " call in 31 bits; " + String(d) + " features of " + String(l) + " samples exceed it: test fewer"
                    " features per call")
    var launch = rs.n_resamples
    if launch < 0:
        # n_resamples=inf: every arrangement (SciPy enumerates when n_resamples >= n_max); the largest feature's
        # count bounds the launch (omitted NaNs only shrink a feature)
        if test == ST_RS_WILCOXON:
            if x.n > 30:
                raise Error("ValueError: wilcoxon: n_resamples=inf enumerates every one of the 2**" + String(x.n)
                            + " sign assignments; at most 2**30 are enumerated: pass a finite n_resamples")
            launch = 1 << x.n
        else:
            launch = st_binom_upto(max(x.n, y.n), min(x.n, y.n), (1 << 31) - 1)
            if launch < 0:
                raise Error("ValueError: " + who + ": n_resamples=inf enumerates every one of the C(" + String(x.n + y.n)
                            + ", " + String(x.n) + ") arrangements of the two samples, more than 2**31: pass a"
                            " finite n_resamples")
    var trim = len(trim_g) > 0 and test == ST_RS_TTEST
    var rch = ST_R_CHUNK
    if rs.monte_carlo and trim:
        # one scratch pair of samples per unit: enough replicates per unit to keep the scratch within its size
        rch = max(rch, (d * launch * l + ST_R_SCRATCH_WORDS - 1) // ST_R_SCRATCH_WORDS)
    var nch = (launch + rch - 1) // rch
    var mode = ST_R_MC if rs.monte_carlo else ST_R_PERM
    var kind_byte = RESAMPLE_KIND_PERMUTATION
    if rs.monte_carlo:
        kind_byte = RESAMPLE_KIND_MONTE_CARLO
    elif test == ST_RS_WILCOXON:
        kind_byte = RESAMPLE_KIND_PERM_SAMPLES
    var key = resample_key(UInt64(rs.seed), kind_byte)
    # THE PARAMETER BLOCK, in ST_RP_* order (x_prep/stats_tests.mojo)
    var words: List[Int] = [launch, rs.n_resamples, Int(key_lo(key)), Int(key_hi(key)), rch, nch, l, d, mode, kind,
                            omit, x.n, x.si, x.sc, y.n, y.si, y.sc, 1 if trim else 0, plan.xstride, plan.ystride,
                            plan.yrel]
    var prm = prog.put_ints(words)
    var units = d * nch
    var rec = prog.work(ST_R_REC * units)
    if test == ST_RS_MWU:
        var w = prog.work(d * l)
        prep_program_stage(prog.program, ST_R_W2, d * l, plan.xrun, plan.xstride, plan.yrun, plan.ystride, plan.yrel,
                           plan.start, l, w)
        prep_program_stage(prog.program, ST_R_IND, units, prm, w, plan.start, plan.nans, rec)
        prep_program_stage(prog.program, ST_R_FIN, d, rec, nch, plan.out, d, alt, 0)
        return -1
    if test == ST_RS_WILCOXON:
        var w = prog.work(d * l)
        prep_program_stage(prog.program, ST_R_SW, d * l, plan.xrun, plan.yrun, l, plan.start, plan.sample,
                           1 if zdrop else 0, w)
        prep_program_stage(prog.program, ST_R_FLIP, units, prm, w, plan.nans, rec, l)
        prep_program_stage(prog.program, ST_R_FIN, d, rec, nch, plan.out, d, alt, 0)
        return -1
    var gt = 0
    var xsrc = plan.xin
    var ysrc = plan.yin
    if trim:
        gt = prog.put_ints(trim_g)
        xsrc = plan.xrun
        ysrc = plan.yrun
    var scr = 0
    if rs.monte_carlo and trim:
        scr = prog.work(units * l)
    prep_program_stage(prog.program, ST_R_T, units, prm, xsrc, ysrc, plan.start, plan.nans, gt, rec, scr)
    var pw = prog.alloc(4 * d)
    prep_program_stage(prog.program, ST_R_FIN, d, rec, nch, pw, d, alt, 1)
    return pw


# ---------------------------------------------------------------- the float64 tails (lane stats-kit-2)


#: features per host task of the float64 tails (a few microseconds of series each: enough per task to cover the
#: pool's hand-off, small enough that a wide batch fills every core)
comptime ST_TAIL_CHUNK = 256
#: THE TAILS' WORK, in scalar operations of about 1 ns (core/host_predict_threads.mojo HOST_MIN_TASK_WORK), counted from the cells
#: (lane w962). Binary64 on 64-bit words: a sum or a product 20 to 45 integer steps, a division 200 to 300, a logarithm or an
#: exponential 300 to 400. The normal tail (core/special_d64.mojo `sd_ndtr`): a rational form of some twenty products and sums, a
#: division and an exponential
comptime ST_NORMAL_TAIL_WORK = 2048
#: Student's (core/tails_d64.mojo `d_student_p`): the incomplete beta's continued fraction, some ten to twenty terms of six
#: divisions and twenty-seven products and sums each (about 2,400), after a front of three logarithms
comptime ST_STUDENT_TAIL_WORK = 32768


@always_inline
def _i64(arena: Int, at: Int) -> Int:
    """The 64-bit integer at arena words at, at + 1 (low, high: `_sti64`, x_prep/stats_tests.mojo)."""
    var w = _U32P(unsafe_from_address=arena)
    var u = (UInt64(w[unsafe_offset=at + 1]) << UInt64(32)) | UInt64(w[unsafe_offset=at])
    return Int(bitcast[DType.int64](u))


def st_tail_tasks(d: Int) -> Int:
    return (d + ST_TAIL_CHUNK - 1) // ST_TAIL_CHUNK


def st_rank_tails(arena: Int, base: Int, d: Int, alt: Int, stat: _F64P, pv: _F64P, z: _F64P):
    """A rank test's float64 outputs from THE TAIL WORDS, feature c of d: stat[c] and z[c] the float32 statistic and
    z widened, pv[c] the exact count ratio (kind ST_TAIL_EXACT) or the normal tail of z by the alternative (NaN for
    a NaN z). Chunks of ST_TAIL_CHUNK features across the host cores; each feature's words are read once."""
    def task(i: Int) {imm arena, imm base, imm d, imm alt, imm stat, imm pv, imm z}:
        var words = _F32P(unsafe_from_address=arena)
        var lo = i * ST_TAIL_CHUNK
        var hi = min(d, lo + ST_TAIL_CHUNK)
        for c in range(lo, hi):  # driver-loop: over one chunk of features (the tested units, not samples)
            stat[unsafe_offset=c] = Float64(words[unsafe_offset=base + c])
            var zc = Float64(words[unsafe_offset=base + 2 * d + c])
            z[unsafe_offset=c] = zc
            if Int(_U32P(unsafe_from_address=arena)[unsafe_offset=base + d + c]) == ST_TAIL_EXACT:
                pv[unsafe_offset=c] = ratio_p(_i64(arena, base + 3 * d + 4 * c), _i64(arena, base + 3 * d + 4 * c + 2))
            else:
                pv[unsafe_offset=c] = normal_p(zc, alt)

    host_parallelize(task, st_tail_tasks(d), ST_NORMAL_TAIL_WORK * d)


def st_t_tails[PERM: Bool = False](arena: Int, base: Int, d: Int, alt: Int, vals: _F64P, pw: Int = -1):
    """A t-test's float64 outputs, five blocks of d (statistic, p-value, df, standard error, estimate): the float32
    words widened, the p-value Student's tail of (t, df) by the alternative. Chunks across the host cores.
    PERM (lane stats-resample-1, a compile-time variant, so the asymptotic callers' loop is the one it was): the
    p-value is a resampling null's count over its total, the 64-bit integers at arena words pw + 4c (ST_R_FIN), one
    float64 quotient clipped to 1 (NaN for a total of 0)."""
    def task(i: Int) {imm arena, imm base, imm d, imm alt, imm vals, imm pw}:
        var words = _F32P(unsafe_from_address=arena)
        var lo = i * ST_TAIL_CHUNK
        var hi = min(d, lo + ST_TAIL_CHUNK)
        for c in range(lo, hi):  # driver-loop: over one chunk of features (the tested units, not samples)
            var t = Float64(words[unsafe_offset=base + c])
            var df = Float64(words[unsafe_offset=base + 2 * d + c])
            vals[unsafe_offset=c] = t
            comptime if PERM:
                vals[unsafe_offset=d + c] = ratio_p(_i64(arena, pw + 4 * c), _i64(arena, pw + 4 * c + 2))
            else:
                vals[unsafe_offset=d + c] = student_p(t, df, alt)
            vals[unsafe_offset=2 * d + c] = df
            vals[unsafe_offset=3 * d + c] = Float64(words[unsafe_offset=base + 3 * d + c])
            vals[unsafe_offset=4 * d + c] = Float64(words[unsafe_offset=base + 4 * d + c])

    # (PERM: ten words moved and one quotient)
    host_parallelize(task, st_tail_tasks(d), (64 if PERM else ST_STUDENT_TAIL_WORK) * d)


def st_t_ci(dfp: _F64P, sep: _F64P, estp: _F64P, n: Int, alt: Int, level: Float64, outp: _F64P):
    """TtestResult.confidence_interval's bounds (moved unchanged from the door's `stats_t_ci`, lane FW-FN1, wave 6):
    SciPy's `_t_confidence_interval`, 'two-sided' the t quantiles at (1 - level) / 2 and (1 + level) / 2, 'less'
    (-inf, the quantile at level), 'greater' (the quantile at 1 - level, inf); each times the standard error plus
    the estimate; outp[k] the low bound, outp[n + k] the high one. One element per task chunk across the host
    cores (the same chunks and tasks as before)."""
    def task(i: Int) {imm outp, imm dfp, imm sep, imm estp, imm n, imm alt, imm level}:
        var lo = i * ST_TAIL_CHUNK
        var hi = min(n, lo + ST_TAIL_CHUNK)
        for k in range(lo, hi):  # driver-loop: over one chunk of tested features (one interval each)
            var q_lo: Float64
            var q_hi: Float64
            if alt == ST_ALT_LESS:
                q_lo = -inf64()
                q_hi = student_ppf(level, dfp[unsafe_offset=k])
            elif alt == ST_ALT_GREATER:
                q_lo = student_ppf(1.0 - level, dfp[unsafe_offset=k])
                q_hi = inf64()
            else:
                var tp = (1.0 - level) / 2.0
                q_lo = student_ppf(tp, dfp[unsafe_offset=k])
                q_hi = student_ppf(1.0 - tp, dfp[unsafe_offset=k])
            outp[unsafe_offset=k] = identical_mul64(q_lo, sep[unsafe_offset=k]) + estp[unsafe_offset=k]
            outp[unsafe_offset=n + k] = identical_mul64(q_hi, sep[unsafe_offset=k]) + estp[unsafe_offset=k]

    # a quantile: a start, then some eight of Student's tails; two of them for the two-sided interval
    var quantiles = 1 if alt == ST_ALT_LESS or alt == ST_ALT_GREATER else 2
    host_parallelize(task, st_tail_tasks(n), 8 * ST_STUDENT_TAIL_WORK * quantiles * n)


# ---------------------------------------------------------------- the tests' programs (lane FW-FN1, wave 6)
# Moved here from the door's test functions, unchanged: the stages of each test's ONE program, in the door's order
# (the test's own stage, then a resampling method's stages after it). The door hands the typed operands and words
# and runs the program it gets back.


def st_rank_sum_program(mut prog: EncProgram, x: StOperand, y: StOperand, d: Int, flags: Int, mwu: Bool, kmax: Int,
                        resampled: Bool, rs: StResample) raises -> StPlan:
    """mannwhitneyu / ranksums: `rank_sum_stage`, then a PermutationMethod's `resample_stage` when `resampled`."""
    var plan = rank_sum_stage(prog, x, y, d, flags, mwu, kmax)
    if resampled:
        _ = resample_stage(prog, plan, rs, ST_RS_MWU, x, y, d, flags, 0, List[Int](), False)
    return plan^


def st_signed_rank_program(mut prog: EncProgram, x: StOperand, y: StOperand, paired: Bool, d: Int, flags: Int,
                           zmode: Int, hw: Int, resampled: Bool, rs: StResample) raises -> StPlan:
    """wilcoxon: `signed_rank_stage`, then a PermutationMethod's `resample_stage` when `resampled` ('wilcox' drops
    the zeros in both)."""
    var plan = signed_rank_stage(prog, x, y, paired, d, flags, zmode, zmode == ST_Z_WILCOX, hw)
    if resampled:
        _ = resample_stage(prog, plan, rs, ST_RS_WILCOXON, x, y, d, flags, 0, List[Int](), zmode == ST_Z_WILCOX)
    return plan^


def st_ttest_ind_program(mut prog: EncProgram, x: StOperand, y: StOperand, d: Int, flags: Int, kind: Int,
                         trim_g: List[Int], resampled: Bool, rs: StResample, mut pw: Int) raises -> StPlan:
    """ttest_ind: `ttest_ind_stage`, then a resampling method's `resample_stage` when `resampled`; `pw` receives the
    null's host words' offset (-1 without one)."""
    var plan = ttest_ind_stage(prog, x, y, d, flags, kind, trim_g)
    pw = -1
    if resampled:
        pw = resample_stage(prog, plan, rs, ST_RS_TTEST, x, y, d, flags, kind, trim_g, False)
    return plan^


# ---------------------------------------------------------------- the calls' typed decisions (lane oracle-framework)
# Moved here from bindings/stats_tests_native_door.mojo (lane oracle-framework, 2026-12-04), which calls them where it
# formed them inline: the decisions a public call makes from its sizes and option words (the exact counts' bounds,
# Yuen's trimmed sizes, the corrections' method and levels, the p-value admission) are RUN, not Python, and the
# oracle checks (checks/native_tests/oracle_stats.mojo) take the same ones. Each is called once per public call on
# sizes and option words, as the door's inline code was: no lookup, copy or allocation was added on any path.


@fieldwise_init
struct StMwuWords(Copyable, Movable):
    """mannwhitneyu's exact-count words: `fits` (ST_F_FITS or 0) added to the flags; `kmax` the exact counts' bound
    (-1: no exact p-value can be asked)."""
    var fits: Int
    var kmax: Int


def st_mwu_words(n1: Int, n2: Int, method: Int, omit: Bool) raises -> StMwuWords:
    """The sizes check and the exact counts' bound of mannwhitneyu (x of n1, y of n2 samples along the axis)."""
    if n1 < 1 or n2 < 1:
        raise Error("ValueError: mannwhitneyu: `x` and `y` must be of nonzero size.")
    var small = min(n1, n2)
    var large = max(n1, n2)
    var fits = st_binom_fits(large, small)
    var kmax = -1
    if method == ST_M_EXACT:
        if not fits:
            raise Error("ValueError: mannwhitneyu: method='exact' counts the arrangements of the two samples"
                        " in 64-bit integers, which holds C(n1 + n2, n1) below 2**62; these sizes ("
                        + String(n1) + ", " + String(n2) + ") exceed it: use 'asymptotic' or 'auto'")
        kmax = (n1 * n2) // 2
    elif method == ST_M_AUTO and fits and (small <= 8 or omit):
        # SciPy takes the exact test only when a size is at most 8 (per feature under 'omit')
        kmax = min((n1 * n2) // 2, 4 * large)
    return StMwuWords(ST_F_FITS if fits else 0, kmax)


def st_signed_rank_hw(n: Int, method: Int, omit: Bool) raises -> Int:
    """wilcoxon's exact counts' (or the sign-flip ranks') words per feature for n samples, where SciPy's rules can
    ask for them (0: none); refuses method='exact' past ST_SR_EXACT_MAX samples."""
    if method == ST_M_EXACT and n > ST_SR_EXACT_MAX:
        raise Error("ValueError: wilcoxon: method='exact' counts the signed-rank null distribution in 64-bit"
                    " integers, at most " + String(ST_SR_EXACT_MAX) + " samples; got " + String(n)
                    + ": use 'asymptotic' or 'auto'")
    var ncap = -1
    if method == ST_M_EXACT:
        ncap = n
    elif method == ST_M_AUTO and (n <= 50 or omit):
        ncap = min(n, 50)
    var hw = 0
    if ncap >= 0:
        var half = (ncap * (ncap + 1) // 2) // 2
        hw = max(2 * (half + 1), 14)
    return hw


def st_trim_sizes(nx: Int, ny: Int, trim: Float64) -> List[Int]:
    """Yuen's trimmed counts: SciPy's g = int(m * trim) for every size m = 0 .. max(nx, ny) a feature can have once
    NaNs are left out; empty for trim = 0 (the untrimmed test)."""
    var trim_g = List[Int]()
    if trim > 0.0:
        var top = max(nx, ny)
        for m in range(top + 1):  # driver-loop: over the sample sizes 0 .. n, a parameter table (sizes only)
            trim_g.append(Int(Float64(m) * trim))
    return trim_g^


def st_check_sets(src: _F64P, m: Int, sets: Int, si: Int, sc: Int) -> Bool:
    """Every p-value in [0, 1] (no NaN): one flag per set, each set's task scanning its own m values."""
    var bad = List[Int](length=sets, fill=0)
    var badp = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(bad.unsafe_ptr()))

    def task(c: Int) {imm src, imm m, imm si, imm sc, imm badp}:
        for i in range(m):  # driver-loop: over one set's p-values (the admission of that set)
            var v = src[unsafe_offset=i * si + c * sc]
            if not (v >= 0.0 and v <= 1.0):
                badp[unsafe_offset=c] = 1
                return

    host_parallelize(task, sets, 2 * sets * m)
    for c in range(sets):  # small-loop(the sets' flags)
        if bad[c] != 0:
            return False
    return True


def st_lfdr_check(src: _F64P, m: Int) raises:
    """method='lfdr': a p-value of 0 is refused, as SciPy's isotonic_regression refuses its weight, the width below it
    (`local_fdr_correction`). One pass over the host's cores."""
    comptime CHUNK = 65536
    var zero = List[Bool](length=(m + CHUNK - 1) // CHUNK, fill=False)

    def task(c: Int) {imm src, imm m, mut zero}:
        for i in range(c * CHUNK, min((c + 1) * CHUNK, m)):  # the chunk's p-values
            if src[unsafe_offset=i] == 0.0:
                zero[c] = True
                return

    host_items(task, len(zero), m)
    for c in range(len(zero)):  # small-loop(the chunks' flags)
        if zero[c]:
            raise Error("ValueError: multipletests: method 'lfdr' takes p-values above 0 (the density is estimated from "
                        + "the widths between them): Weights w must be strictly positive.")


def st_multitest_method(mtext: String) raises -> Int:
    """multipletests' method word from its (lower-cased) name, statsmodels' spellings."""
    if mtext == "b" or mtext == "bonf" or mtext == "bonferroni":
        return ADJ_BONFERRONI
    if mtext == "s" or mtext == "sidak":
        return ADJ_SIDAK
    if mtext == "hs" or mtext == "holm-sidak":
        return ADJ_HOLM_SIDAK
    if mtext == "h" or mtext == "holm":
        return ADJ_HOLM
    if mtext == "fdr_bh" or mtext == "fdr_i" or mtext == "fdr_p" or mtext == "fdri" or mtext == "fdrp":
        return ADJ_BH
    if mtext == "fdr_by" or mtext == "fdr_n" or mtext == "fdr_c" or mtext == "fdrn" or mtext == "fdrcorr":
        return ADJ_BY
    if mtext == "sh" or mtext == "simes-hochberg":
        return MT_SIMES_HOCHBERG
    if mtext == "ho" or mtext == "hommel":
        return MT_HOMMEL
    if mtext == "fdr_tsbh" or mtext == "fdr_2sbh":
        return MT_FDR_TSBH
    if mtext == "fdr_tsbky" or mtext == "fdr_2sbky" or mtext == "fdr_twostage":
        return MT_FDR_TSBKY
    if mtext == "fdr_gbs":
        return MT_FDR_GBS
    if mtext == "lfdr" or mtext == "lfdr_sl":
        return MT_LFDR
    raise Error("ValueError: multipletests: method not recognized")


def st_multitest_levels(alpha: Float64, m: Int) -> Tuple[Float64, Float64]:
    """(alphacSidak, alphacBonf) of m tests; NaN for m = 0 (statsmodels :194-202). The portable pow
    (checks/numerics.mojo `identical_pow64`), not the platform libm's `**`, so the words are the same on every host."""
    if m < 1:
        return (nan[DType.float64](), nan[DType.float64]())
    return (1.0 - identical_pow64(1.0 - alpha, 1.0 / Float64(m)), alpha / Float64(m))
