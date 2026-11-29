# SPDX-License-Identifier: Apache-2.0
"""RUN of the statistics functions (lane stats-kit-1, 2026-11-29): the typed operands and the stage builders of
their x_prep programs (units in x_prep/stats_tests.mojo and rank_genes_groups' x_prep/markers.mojo).

The door (bindings/stats_tests_native_door.mojo) is UNPACK (the operands as float32 words with their strides,
the method words), then ONE program built here and run, then PACK. No builder reads a field, a mode or an entry
table; no Python import (tools/python_free_dirs.sh). Every stage's units are the features (or the p-values), one
thread each; staging is a handful of words per stage, and the operands go to the device once.
"""
from core.preprocessing_program import prep_program_stage
from bindings.prep_encode_prog_run import EncProgram, enc_input
from x_prep.py2mojo import P2M_BASE
from x_prep.markers import SC_BH_PART, SC_BH_SCAN, SC_ADJUST, RG_ADJ_BH, RG_ADJ_BONFERRONI, rg_bh_blocks
from x_prep.stats_tests import (
    ST_GATHER2, ST_GATHER1, ST_SEG_SORT, ST_STATS, ST_RANKSUM, ST_ANY, ST_RS_SCORE, ST_SIGNED_RANK, ST_SR_SCORE,
    ST_TRIM_STATS, ST_T_SCORE, ST_FDR_GATHER, ST_SCALE_CLIP, ST_STEP_PART, ST_STEP_SCAN, ST_SIDAK, ST_REJECT,
    ST_ANY_BLOCK, ST_SR_WORDS, ST_T_ONE, ST_STEP_HOLM, ST_STEP_HOLM_SIDAK,
)

#: x_prep/units.mojo `sort_cols`: q = [X, n, d, S, canon], S[c*n ..] = column c of the n x d row-major X sorted.
comptime OP_SORT_COLS = 0
#: x_prep/py2mojo.mojo `p2m_transpose_unit`: q = [SRC, n, w, DST], DST[j*n + i] = SRC[i*w + j].
comptime OP_TRANSPOSE = P2M_BASE + 9

#: multipletests methods (the door's words)
comptime MT_BONFERRONI = 0
comptime MT_SIDAK = 1
comptime MT_HOLM = 2
comptime MT_HOLM_SIDAK = 3
comptime MT_FDR_BH = 4
comptime MT_FDR_BY = 5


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
    unit's order); `flag`, the int word that is 1 when an input held a NaN (or, for the corrections, a p-value
    outside [0, 1]); `mask`, the reject bytes of multipletests (-1 elsewhere)."""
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
    bound (2 (kmax + 1) words per feature); -1: no exact p-value can be asked. OUT: statistic, p-value, z."""
    var n = x.n + y.n
    var out = prog.alloc(3 * d)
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
    counts' (or the sign-flip ranks') words per feature. OUT: statistic, p-value, z."""
    var n = x.n
    var out = prog.alloc(3 * d)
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
    var out = prog.alloc(5 * d)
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
    var out = prog.alloc(5 * d)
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


def fdr_stage(mut prog: EncProgram, ps: StOperand, batches: Int, by: Bool, cm: Float64, transpose_out: Bool) -> StPlan:
    """false_discovery_control over `batches` independent sets of ps.n p-values (p-value i of set b at i*si +
    b*sc): the gather (and the [0, 1] check), each set sorted (`sort_cols`, the device's parallel sort),
    rank_genes_groups' blocked Benjamini-Hochberg minimum and its lookup by value, Benjamini-Yekutieli as the
    scaled minimum (`cm` = sum 1/i, the door's), then the input's layout (`transpose_out`: the sets are columns).
    OUT: the adjusted p-values in the input's layout."""
    var m = ps.n
    var total = m * batches
    var out = prog.alloc(total)
    var bad = prog.alloc(1)
    var po = enc_input(prog, ps.words, ps.owner)
    var pv = prog.work(total)
    var xs = prog.work(total)
    var badw = prog.work(total)
    var srt = prog.work(total)
    var nb = rg_bh_blocks(m)
    var part = prog.work(batches * nb)
    var qq = prog.work(total)
    var cm_at = -1
    if by:
        var one: List[Float64] = [cm]
        cm_at = prog.put_floats(one)
    prep_program_stage(prog.program, ST_FDR_GATHER, total, po, m, batches, ps.si, ps.sc, pv, xs, badw)
    prep_program_stage(prog.program, OP_SORT_COLS, batches, xs, m, batches, srt, 0)
    prep_program_stage(prog.program, SC_BH_PART, batches * nb, srt, m, part)
    prep_program_stage(prog.program, SC_BH_SCAN, batches * nb, srt, m, qq, part)
    var adj = out
    if transpose_out:
        adj = prog.work(total)
    prep_program_stage(prog.program, SC_ADJUST, total, pv, srt, qq, m, RG_ADJ_BH, adj)
    if by:
        prep_program_stage(prog.program, ST_SCALE_CLIP, total, adj, cm_at, adj)
    if transpose_out:
        prep_program_stage(prog.program, OP_TRANSPOSE, total, adj, batches, m, out)
    _any_flag(prog, badw, total, 1, 0, False, bad)
    return StPlan(out, bad, -1)


def multitest_stage(mut prog: EncProgram, ps: StOperand, method: Int, threshold: Float64, is_sorted: Bool,
                    returnsorted: Bool, cm: Float64) -> StPlan:
    """multipletests over ps.n p-values: the gather (and the [0, 1] check), the sort (unless `is_sorted`), the
    corrected values over the sorted positions (Bonferroni through rank_genes_groups' adjust unit, Sidak, Holm and
    Holm-Sidak by the blocked running maximum, Benjamini-Hochberg by rank_genes_groups' blocked minimum,
    Benjamini-Yekutieli scaled from it), back to the input's order by value (unless `returnsorted`), and the
    reject mask: p <= `threshold` (Bonferroni, Sidak: the door's alpha / m and 1 - (1 - alpha)^(1/m)), else the
    corrected value <= `threshold` (alpha; the step rules' own equivalent). OUT: the corrected values; MASK: m
    bytes."""
    var m = ps.n
    var out = prog.alloc(m)
    var mask = prog.alloc((m + 3) // 4)
    var bad = prog.alloc(1)
    var po = enc_input(prog, ps.words, ps.owner)
    var thr: List[Float64] = [threshold]
    var thr_at = prog.put_floats(thr)
    var cm_at = -1
    if method == MT_FDR_BY:
        var one: List[Float64] = [cm]
        cm_at = prog.put_floats(one)
    var pv = prog.work(m)
    var xs = prog.work(m)
    var badw = prog.work(m)
    prep_program_stage(prog.program, ST_FDR_GATHER, m, po, m, 1, ps.si, 0, pv, xs, badw)
    var srt = pv
    if not is_sorted:
        srt = prog.work(m)
        prep_program_stage(prog.program, OP_SORT_COLS, 1, xs, m, 1, srt, 0)
    var qq = out
    if not returnsorted:
        qq = prog.work(m)
    var nb = rg_bh_blocks(m)
    if method == MT_BONFERRONI:
        prep_program_stage(prog.program, SC_ADJUST, m, srt, srt, srt, m, RG_ADJ_BONFERRONI, qq)
    elif method == MT_SIDAK:
        prep_program_stage(prog.program, ST_SIDAK, m, srt, m, qq)
    elif method == MT_HOLM or method == MT_HOLM_SIDAK:
        var which = ST_STEP_HOLM if method == MT_HOLM else ST_STEP_HOLM_SIDAK
        var part = prog.work(nb)
        prep_program_stage(prog.program, ST_STEP_PART, nb, srt, m, part, which)
        prep_program_stage(prog.program, ST_STEP_SCAN, nb, srt, m, qq, part, which)
    else:
        var part = prog.work(nb)
        prep_program_stage(prog.program, SC_BH_PART, nb, srt, m, part)
        prep_program_stage(prog.program, SC_BH_SCAN, nb, srt, m, qq, part)
        if method == MT_FDR_BY:
            prep_program_stage(prog.program, ST_SCALE_CLIP, m, qq, cm_at, qq)
    if not returnsorted:
        prep_program_stage(prog.program, SC_ADJUST, m, pv, srt, qq, m, RG_ADJ_BH, out)
    var src = out
    if method == MT_BONFERRONI or method == MT_SIDAK:
        src = srt if returnsorted else pv
    prep_program_stage(prog.program, ST_REJECT, m, src, thr_at, mask)
    _any_flag(prog, badw, m, 1, 0, False, bad)
    return StPlan(out, bad, mask)
