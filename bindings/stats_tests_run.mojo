# SPDX-License-Identifier: Apache-2.0
"""RUN of the statistics functions (lane stats-kit-1, 2026-11-29): the typed operands and the stage builders of
their x_prep programs (units in x_prep/stats_tests.mojo and rank_genes_groups' x_prep/markers.mojo).

The door (bindings/stats_tests_native_door.mojo) is UNPACK (the operands as float32 words with their strides,
the method words), then ONE program built here and run, then the float64 tails (core/tails64.mojo), then PACK. No builder reads a field, a mode or an entry
table; no Python import (tools/python_free_dirs.sh). Every stage's units are the features (or the p-values), one
thread each; staging is a handful of words per stage, and the operands go to the device once.
"""
from core.preprocessing_program import prep_program_stage
from bindings.prep_encode_prog_run import EncProgram, enc_input
from x_prep.stats_tests import (
    ST_GATHER2, ST_GATHER1, ST_SEG_SORT, ST_STATS, ST_RANKSUM, ST_ANY, ST_RS_SCORE, ST_SIGNED_RANK, ST_SR_SCORE,
    ST_TRIM_STATS, ST_T_SCORE, ST_RANK_BLOCKS, ST_T_BLOCKS,
    ST_ANY_BLOCK, ST_SR_WORDS, ST_T_ONE,
)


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
    outside [0, 1]); `mask`, unused (-1)."""
    var out: Int
    var flag: Int
    var mask: Int


def _any_flag(mut prog: EncProgram, src: Int, count: Int, stride: Int, off: Int, isfloat: Bool, dst: Int):
    """dst (an int word) = 1 when an item of `count` (word src + i*stride + off) is > 0: one ST_ANY stage over
    blocks of ST_ANY_BLOCK items, one over the blocks' flags."""
    var nb = max(1, (count + ST_ANY_BLOCK - 1) // ST_ANY_BLOCK)
    var part = prog.work(nb)
    prep_program_stage(prog.program, ST_ANY, nb, src, count, stride, off, part, ST_ANY_BLOCK, 1 if isfloat else 0)
    prep_program_stage(prog.program, ST_ANY, 1, part, nb, 1, 0, dst, nb, 0)


def rank_sum_stage(mut prog: EncProgram, x: StOperand, y: StOperand, d: Int, flags: Int, mwu: Bool,
                   kmax: Int) -> StPlan:
    """mannwhitneyu / ranksums: the gather (NaNs left out per feature), rank_genes_groups' segment sort and exact
    rank sums with x a group against y as the reference group, then the score. `kmax` >= 0: the exact counts'
    bound (2 (kmax + 1) words per feature); -1: no exact p-value can be asked. OUT: THE TAIL WORDS (x_prep/stats_tests.mojo)."""
    var n = x.n + y.n
    var out = prog.alloc(ST_RANK_BLOCKS * d)
    # [any tie, any NaN]: host words (the door reads the NaN flag for nan_policy='raise')
    var anyw = prog.alloc(2)
    var xo = enc_input(prog, x.words, x.owner)
    var yo = enc_input(prog, y.words, y.owner)
    var g = prog.work(n * d)
    var start = prog.work(3 * d)
    var nans = prog.work(d)
    var r2t = prog.work(4 * d)
    var cur = prog.work(4 * d)
    var scr = -1
    if kmax >= 0:
        scr = prog.work(2 * (kmax + 1) * d)
    prep_program_stage(prog.program, ST_GATHER2, d, xo, x.n, x.si, x.sc, yo, y.n, y.si, y.sc, g, start, nans)
    prep_program_stage(prog.program, ST_SEG_SORT, 2 * d, g, n, d, start, 2)
    prep_program_stage(prog.program, ST_RANKSUM, d, g, n, 2, d, start, 1, cur, r2t, 1 if mwu else 0)
    if mwu:
        _any_flag(prog, r2t, d, 4, 2, True, anyw)
    _any_flag(prog, nans, d, 1, 0, False, anyw + 1)
    prep_program_stage(prog.program, ST_RS_SCORE, d, start, r2t, nans, out, d, flags, anyw, scr, max(kmax, 0),
                       x.n, y.n)
    return StPlan(out, anyw + 1, -1)


def signed_rank_stage(mut prog: EncProgram, x: StOperand, y: StOperand, paired: Bool, d: Int, flags: Int,
                      zmode: Int, zdrop: Bool, hw: Int) -> StPlan:
    """wilcoxon: the one-sample or paired differences (NaNs, and zeros under 'wilcox', left out per feature), their
    |d| sorted (rank_genes_groups' segment sort), the signed-rank sums, then the score. `hw` > 0: the exact
    counts' (or the sign-flip ranks') words per feature. OUT: THE TAIL WORDS (x_prep/stats_tests.mojo)."""
    var n = x.n
    var out = prog.alloc(ST_RANK_BLOCKS * d)
    # [any tie, any zero, any NaN]: host words
    var anyw = prog.alloc(3)
    var xo = enc_input(prog, x.words, x.owner)
    var yo = -1
    if paired:
        yo = enc_input(prog, y.words, y.owner)
    var dd = prog.work(n * d)
    var aa = prog.work(n * d)
    var start = prog.work(2 * d)
    var nans = prog.work(d)
    var nz = prog.work(d)
    var sr = prog.work(ST_SR_WORDS * d)
    var scr = -1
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
    return StPlan(out, anyw + 2, -1)


def ttest_ind_stage(mut prog: EncProgram, x: StOperand, y: StOperand, d: Int, flags: Int, kind: Int,
                    trim_g: List[Int]) -> StPlan:
    """ttest_ind: the gather, then rank_genes_groups' group means and variances (x a group, y the reference), or
    with `trim_g` (the door's int(m * trim) for m = 0 .. max size) the segment sort and Yuen's statistics; then the
    score. OUT: statistic, p-value, df, standard error, estimate."""
    var n = x.n + y.n
    var out = prog.alloc(ST_T_BLOCKS * d)
    var anyw = prog.alloc(1)
    var xo = enc_input(prog, x.words, x.owner)
    var yo = enc_input(prog, y.words, y.owner)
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
    return StPlan(out, anyw, -1)


def ttest_one_stage(mut prog: EncProgram, x: StOperand, y: StOperand, paired: Bool, d: Int, flags: Int,
                    pop: StOperand, pop_given: Bool, pop_value: Float64) -> StPlan:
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
    var dd = prog.work(n * d)
    var start = prog.work(3 * d)
    var nans = prog.work(d)
    var nz = prog.work(d)
    var stats = prog.work(4 * d)
    prep_program_stage(prog.program, ST_GATHER1, d, xo, n, x.si, x.sc, yo, y.si, y.sc, dd, -1, start, nans, 0, 3, nz)
    prep_program_stage(prog.program, ST_STATS, d, dd, n, 2, d, start, 1, stats)
    _any_flag(prog, nans, d, 1, 0, False, anyw)
    prep_program_stage(prog.program, ST_T_SCORE, d, start, stats, nans, out, d, flags, pop_at, ST_T_ONE, -1,
                       pop_stride)
    return StPlan(out, anyw, -1)


