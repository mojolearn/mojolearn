# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RUN of the count-data transformers (lane sc-prep-1, 2026-11-28): the typed requests and the stage builders of
their x_prep programs (units in x_prep/sc_prep.mojo).

The door (bindings/prep_scprep_native_door.mojo) is UNPACK (X dense or CSR, the parameter words, the fitted
vectors), then the programs built here and run, then PACK. No builder reads a field, a mode or an entry table; no
Python import (tools/python_free_dirs.sh).

Input. `SpInput` names X: a dense owner (n * d float32 words) or the CSR owners (INDPTR n + 1, INDICES nnz int32
words, DATA nnz float32 words). `sp_input` records it in a program and returns the arena offsets every unit reads.

Gene blocks. The column statistics read a gene-major, batch-ordered copy of X, n x dc words per program; dc is the
most genes whose copy stays within SP_SCRATCH_WORDS (`sp_chunk_width`). It is a memory bound, never a shape rule:
every n and d take the same formula, and the blocks change no bit (each gene's units read only its column).
"""
from core.session_room import session_room
from x_prep.preprocessing_program import prep_program_stage
from x_prep.prep_encode_prog_run import EncProgram, enc_input
from x_prep.py2mojo import P2M_BASE
from x_prep.prims import logf
from x_prep.blocked import OP_DENSE_CSR
from x_prep.sc_prep import (
    SP_ZERO, SP_INCLUDE, SP_ROW_SUM, SP_EXCL_RULE, SP_MEDIAN_POS, SP_SCALE_ROWS, SP_LOG1P, SP_ORDER,
    SP_GATHER_DENSE, SP_GATHER_CSR, SP_SEG_STATS, SP_SEG_CLIP, SP_DISP, SP_MINMAX, SP_BIN_SEURAT, SP_PERCENTILES,
    SP_BIN_CR, SP_BIN_STATS, SP_RANK, SP_GROUP_START, SP_SCATTER, SP_SEG_MEDIAN, SP_ABSDEV, SP_NORM_DISP,
    SP_HV_CUT, SP_COMBINE, SP_HV_BATCH, SP_V3_KEY, SP_LOESS, SP_COUNT, SP_V3_CLIPVAL, SP_V3_NORMVAR,
    SP_V3_SELECT, SP_V3_HV, SP_SCAN_PART, SP_SCAN_TOP, SP_SCAN_FILL, SP_COMPACT, SP_COL_SELECT, SP_CSR_SELECT,
    SP_SCALE_APPLY, SP_SCALE_CSR, SP_PINV, SP_DENSIFY, SP_RESID, SP_RANK_KEYS, SP_RANK_SORT, sp_rank_chunks,
    SP_ORDER_COUNT, SP_ORDER_FOLD, SP_HVB_KEYS, SP_V3_KEYS, sp_order_blocks, SP_MINMAX_PART, SP_BIN_PART,
    sp_gene_blocks, SP_ASINH, SP_SINH, SP_FUNC_BASE, SP_ROWS_STRIDED, SP_CLOSE, SP_FUNC_NN, SP_FUNC_CODES,
    SP_DENSE, SP_CSR, SP_PRE_NONE, SP_PRE_EXPM1, SP_SEURAT, SP_CELL_RANGER, SP_SEURAT_V3, SP_SCAN_BLOCK,
    SP_CR_EDGES, FT_ELEM, SP_UT_BASE,
)
from x_prep.utils_units import UT_SCALE
from x_prep.func_special_words import SE_FIRST_WORD

#: x_prep ops reused from x_prep/units.mojo.
comptime OP_SORT_COLS = 0
#: col_stats: OUT rows of d = count, mean, population variance, min, max, maxabs (x_prep/prims.mojo)
comptime OP_COL_STATS = 1
#: affine: OUT = (X - C[c]) / S[c], C or S < 0 skipped (StandardScaler's transform)
comptime OP_AFFINE = 3
comptime OP_MATMUL = 13
comptime OP_EIGH = 18
#: x_prep/py2mojo.mojo `p2m_transpose_unit`: q = [SRC, n, w, DST], DST[j*n + i] = SRC[i*w + j], the word as it is.
comptime OP_TRANSPOSE = P2M_BASE + 9
#: std_scale: a variance row -> its scale, exactly zero -> one (StandardScaler's rule)
comptime OP_STD_SCALE = 102

#: The gene-major block's words (2^27 float32 words, 512 MiB of device scratch per program).
comptime SP_SCRATCH_WORDS = 134217728
#: Seurat's mean bins when the caller gives none (Scanpy's n_bins default).
comptime SP_DEFAULT_BINS = 20


def sp_chunk_width(n: Int, d: Int) raises -> Int:
    """Genes per block program: all of them when n x d fits SP_SCRATCH_WORDS, else the most that fit (at least
    one); fewer where the device has less free (core/device_room.mojo). Once a program, by its builder."""
    if n <= 0 or d <= 0:
        return max(d, 1)
    return max(1, min(d, session_room(min(n * d, SP_SCRATCH_WORDS), 4) // n))


def _blocks(n: Int) -> Int:
    return (n + SP_SCAN_BLOCK - 1) // SP_SCAN_BLOCK


@fieldwise_init
struct SpInput(Copyable, Movable):
    """X of one call: `csr` False: the owner `x` of n * d float32 words; True: the owners `indptr`, `indices`,
    `data` (nnz words each but indptr, n + 1)."""
    var n: Int
    var d: Int
    var csr: Bool
    var x: Int
    var indptr: Int
    var indices: Int
    var data: Int
    var nnz: Int


@fieldwise_init
struct SpPlaced(Copyable, Movable):
    """X's arena offsets: VALUES (dense X, or CSR DATA), INDPTR and INDICES (-1 for dense)."""
    var mode: Int
    var values: Int
    var indptr: Int
    var indices: Int


def sp_input(mut prog: EncProgram, x: SpInput) -> SpPlaced:
    if x.csr:
        var ip = enc_input(prog, x.n + 1, x.indptr)
        var ix = enc_input(prog, x.nnz, x.indices)
        var dv = enc_input(prog, x.nnz, x.data)
        return SpPlaced(SP_CSR, dv, ip, ix)
    var xo = enc_input(prog, x.n * x.d, x.x)
    return SpPlaced(SP_DENSE, xo, -1, -1)


# ---------------------------------------------------------------- the row-total normalizer


@fieldwise_init
struct RowTotalFit(Copyable, Movable):
    """The fit: `columns` the owner of the n_columns int32 indices the totals sum over (-1: every column), or,
    with n_columns -1, of the d float32 EXCL words of a boolean mask (1.0: the column is left out);
    `rule` Scanpy's exclude_highly_expressed with `max_fraction`; `median` True when target_sum is None."""
    var x: SpInput
    var columns: Int
    var n_columns: Int
    var rule: Bool
    var max_fraction: Float64
    var median: Bool


@fieldwise_init
struct RowTotalFitPlan(Copyable, Movable):
    """Host words: EXCL (d words, 1.0 for a column left out of the totals) and MEDIAN (one word: the median of
    the positive totals, NaN when none is)."""
    var excl: Int
    var median: Int


def _row_sum(mut prog: EncProgram, x: SpInput, at: SpPlaced, excl: Int, sums: Int):
    prep_program_stage(prog.program, SP_ROW_SUM, x.n, at.mode, at.values, at.indptr, at.indices, x.n, x.d, excl,
                       sums)


@fieldwise_init
struct RowTotalFitParts(Copyable, Movable):
    """The fit's stages as recorded: the host words EXCL and MEDIAN, X's arena offsets `at`, and (`has_sums`: the
    target is the median) SUMS, the work words of the row totals over the final EXCL. `sums` is an offset: only
    `has_sums` says whether it is one."""
    var excl: Int
    var median: Int
    var at: SpPlaced
    var sums: Int
    var has_sums: Bool


def rowtotal_fit_parts(mut prog: EncProgram, r: RowTotalFit) -> RowTotalFitParts:
    var x = r.x.copy()
    var at = sp_input(prog, x)
    var excl = prog.alloc(x.d)
    if r.columns >= 0 and r.n_columns < 0:
        # a boolean mask: `columns` owns the d EXCL words already (the door's one parallel conversion,
        # core/column_subset.mojo); they are copied into EXCL, which the rule below rewrites
        var given = enc_input(prog, x.d, r.columns)
        if x.d > 0:
            prep_program_stage(prog.program, OP_AFFINE, x.d, given, x.d, x.d, -1, -1, excl)
    elif r.columns >= 0:
        var idx = enc_input(prog, r.n_columns, r.columns)
        prep_program_stage(prog.program, SP_ZERO, x.d, excl, 1)
        if r.n_columns > 0:
            prep_program_stage(prog.program, SP_INCLUDE, r.n_columns, idx, excl)
    else:
        prep_program_stage(prog.program, SP_ZERO, x.d, excl, 0)
    if r.rule:
        var first = prog.work(x.n)
        _row_sum(prog, x, at, excl, first)
        var frac = prog.put_floats([r.max_fraction])
        prep_program_stage(prog.program, SP_EXCL_RULE, x.n, at.mode, at.values, at.indptr, at.indices, x.n, x.d,
                           first, frac, excl)
    var med = prog.alloc(1)
    var sums = -1
    if r.median:
        sums = prog.work(x.n)
        _row_sum(prog, x, at, excl, sums)
        var srt = prog.work(x.n)
        prep_program_stage(prog.program, OP_SORT_COLS, 1, sums, x.n, 1, srt, 0)
        prep_program_stage(prog.program, SP_MEDIAN_POS, 1, srt, x.n, med)
    return RowTotalFitParts(excl, med, at.copy(), sums, r.median)


def rowtotal_fit_stage(mut prog: EncProgram, r: RowTotalFit) -> RowTotalFitPlan:
    var parts = rowtotal_fit_parts(prog, r)
    return RowTotalFitPlan(parts.excl, parts.median)


@fieldwise_init
struct RowTotalBothPlan(Copyable, Movable):
    """The fit's host words (`RowTotalFitPlan`) and OUT of the transform chained in the same program."""
    var excl: Int
    var median: Int
    var out: Int


def rowtotal_fit_transform_stage(mut prog: EncProgram, r: RowTotalFit, target: Float64,
                                 region: Bool) raises -> RowTotalBothPlan:
    """fit_transform as ONE program (lane sc-kernels-fix-1; before, the fit's program and the transform's each
    sent X to the device): the fit's stages, then the transform's on the X, the EXCL words and (target_sum None)
    the row totals and the median word the fit left in the arena. `target` is the given target_sum; with
    `r.median` the divisor's word is the fitted median itself, the word the transform would have been given.
    The same units on the same words as the two programs: no bit moves."""
    var parts = rowtotal_fit_parts(prog, r)
    var x = r.x.copy()
    var sums = parts.sums
    var tw = parts.median
    if not parts.has_sums:
        # a given target_sum: the fit took no row totals of the final EXCL
        sums = prog.work(x.n)
        _row_sum(prog, x, parts.at, parts.excl, sums)
        tw = prog.put_floats([target])
    var o = prog.output(x.nnz if x.csr else x.n * x.d, region)
    prep_program_stage(prog.program, SP_SCALE_ROWS, x.n, parts.at.mode, parts.at.values, parts.at.indptr, x.n, x.d,
                       sums, tw, o)
    return RowTotalBothPlan(parts.excl, parts.median, o)


@fieldwise_init
struct RowTotalApply(Copyable, Movable):
    """The transform: `excl` the owner of the fitted d-word EXCL mask, `target` the fitted target_sum."""
    var x: SpInput
    var excl: Int
    var target: Float64
    var region: Bool


def rowtotal_apply_stage(mut prog: EncProgram, r: RowTotalApply) raises -> Int:
    """Returns OUT: n x d words (dense) or nnz words (CSR values, the input's structure)."""
    var x = r.x.copy()
    var at = sp_input(prog, x)
    var excl = enc_input(prog, x.d, r.excl)
    var sums = prog.work(x.n)
    _row_sum(prog, x, at, excl, sums)
    var tw = prog.put_floats([r.target])
    var o = prog.output(x.nnz if x.csr else x.n * x.d, r.region)
    prep_program_stage(prog.program, SP_SCALE_ROWS, x.n, at.mode, at.values, at.indptr, x.n, x.d, sums, tw, o)
    return o


# ---------------------------------------------------------------- the log transform


def log1p_stage(mut prog: EncProgram, x: SpInput, base: Float64, has_base: Bool, region: Bool) raises -> Int:
    """OUT = log1p of every value (dense) or of the stored values (CSR), over log(base) when given."""
    var at = sp_input(prog, x)
    var count = x.nnz if x.csr else x.n * x.d
    # the stage divides by log(base): taken here once (`logf`, the units' own spelling, flushed in and out),
    # never once per value in the unit (lane loop-audit-10); every column reads this one word
    var bw = prog.put_floats([Float64(logf(Float32(base)))]) if has_base else -1
    var o = prog.output(count, region)
    if count > 0:
        prep_program_stage(prog.program, SP_LOG1P, count, at.values, bw, o)
    return o


# ---------------------------------------------------------------- the cytometry arcsinh (lane sc-cyto-1)


def asinh_stage(mut prog: EncProgram, x: SpInput, cofactor: Float64, inverse: Bool, region: Bool) raises -> Int:
    """OUT = asinh(x / cofactor) of every value (dense) or of the stored values (CSR); `inverse`: OUT =
    sinh(x) * cofactor. ArcsinhTransformer's one stage: the cofactor is one float word every value reads."""
    var at = sp_input(prog, x)
    var count = x.nnz if x.csr else x.n * x.d
    var cw = prog.put_floats([cofactor])
    var o = prog.output(count, region)
    if count > 0:
        prep_program_stage(prog.program, SP_SINH if inverse else SP_ASINH, count, at.values, cw, o)
    return o


# ---------------------------------------------------------------- FunctionTransformer's named functions (lane w550-a1)


def _func_unit(mut prog: EncProgram, code: Int, a: Float64, b: Float64, count: Int, src: Int, dst: Int):
    """One stage of function word `code` over `count` values (x_prep/sc_prep.mojo THE NAMED FUNCTIONS): a special
    code (0 the identity) its own kind; an elementwise special function its own op word (x_prep/func_special.mojo); a
    Session element (THE SESSION'S ELEMENTS) the one kind SP_FUNC_NN with the code and its two float words `a`, `b`
    (`ft_words`, resolved by the caller once per call) put once."""
    if code < SP_FUNC_CODES:
        prep_program_stage(prog.program, SP_FUNC_BASE + code, count, src, dst)
    elif code >= FT_ELEM:
        prep_program_stage(prog.program, SE_FIRST_WORD + code - FT_ELEM, count, src, dst)
    else:
        var w = prog.put_floats([a, b])
        prep_program_stage(prog.program, SP_FUNC_NN, count, src, dst, code, w)


def func_stage(mut prog: EncProgram, x: SpInput, code: Int, a: Float64, b: Float64, region: Bool) raises -> Int:
    """OUT = the named function of word `code` (x_prep/sc_prep.mojo THE NAMED FUNCTIONS; 0 the identity; `a`, `b`
    its float words) of every value of the dense X. FunctionTransformer's transform (`code` its func) and
    inverse_transform (its inverse_func): one stage, one unit per value."""
    var at = sp_input(prog, x)
    var count = x.n * x.d
    var o = prog.output(count, region)
    if count > 0:
        _func_unit(prog, code, a, b, count, at.values, o)
    return o


def func_check_inverse_stage(mut prog: EncProgram, x: SpInput, func: Int, fa: Float64, fb: Float64, inverse: Int,
                             ia: Float64, ib: Float64) -> Int:
    """scikit-learn's FunctionTransformer._check_inverse_transform as one program: the rows X[::step] with step =
    max(1, n // 100) (SP_ROWS_STRIDED), func then inverse_func of them (two SP_FUNC stages), and the flag word of
    np.allclose(X[::step], the round trip) (SP_ZERO, then SP_CLOSE: 1 when any value is not close). Returns the flag's
    arena word (a host word: the only word the caller reads back). The sample, the round trip and the flag are the
    program's own words; nothing is kept."""
    var n = x.n
    var d = x.d
    var step = max(1, n // 100)
    var m = (n + step - 1) // step  # len(range(0, n, step))
    var count = m * d
    var at = sp_input(prog, x)
    var flag = prog.alloc(1)
    prep_program_stage(prog.program, SP_ZERO, 1, flag, 0)
    if count == 0:
        return flag
    var g = prog.work(count)
    var t = prog.work(count)
    var r = prog.work(count)
    prep_program_stage(prog.program, SP_ROWS_STRIDED, count, at.values, d, step, g)
    _func_unit(prog, func, fa, fb, count, g, t)
    _func_unit(prog, inverse, ia, ib, count, t, r)
    prep_program_stage(prog.program, SP_CLOSE, count, g, r, flag)
    return flag


# ---------------------------------------------------------------- the gene-major block programs


# ONE PROGRAM PER CALL (lane sc-kernels-fix-1, 2026-11-28). Before, every block of genes was its own program: X
# (and the codes) went to the device once per block, the row order was computed once per block, and each block's
# results came back to the host to be copied segment by segment into the whole-gene arrays (and, for
# rank_genes_groups, sent up again for the final program). Now X, the codes and the row order are recorded ONCE in
# the caller's program (`gene_blocks_begin`); the gene blocks are stages of that same program over ONE reused
# device block G (the memory bound is unchanged: n x `width` words), and every block's units write their genes'
# words of the whole-gene result in place. The stages after them (the dispersions, the loess, the selection, the
# marker result) read those words on the device. Same units, same order within a gene: no bit moves.


@fieldwise_init
struct GeneBlocks(Copyable, Movable):
    """The gene-major block of one program, recorded once (`gene_blocks_begin`): X and its arena offsets `at`,
    `groups` row groups with START (groups + 1 int work words) and PERM (n int words), and the reused block G
    (`width` x n words: for the block of genes [c0, c0 + dc), G[c*n + pos] = pre(X[PERM[pos], c0 + c]))."""
    var x: SpInput
    var at: SpPlaced
    var groups: Int
    var start: Int
    var perm: Int
    var g: Int
    var width: Int


def row_order_stage(mut prog: EncProgram, n: Int, codes_owner: Int, groups: Int, start: Int, perm: Int):
    """START (groups + 1 int words) and PERM (n int words) of the rows ordered by group code, a stable counting
    sort split over blocks of rows (x_prep/sc_prep.mojo THE ROW ORDER): every stage is one unit per block of
    rows, per group or per scan block. `codes_owner` < 0: one group, PERM the identity (one stage)."""
    if codes_owner < 0:
        prep_program_stage(prog.program, SP_ORDER, max(_blocks(n), 1), -1, n, 1, start, perm, -1)
        return
    var codes = enc_input(prog, n, codes_owner)
    var nblk = sp_order_blocks(n, groups)
    var cnt = prog.work(nblk * groups)
    var tot = prog.work(groups)
    var part = prog.work(_blocks(groups) + 1)
    _row_order_emit(prog, n, codes, groups, start, perm, cnt, tot, part)


def row_order_scratch_words(n: Int, groups: Int) -> Int:
    """The row order's counter words (CNT, TOT, PART of `row_order_stage`), dead once START and PERM are
    written (lane sc-leftovers-2: rank_genes_groups lays them over words its later stages write first)."""
    return sp_order_blocks(n, groups) * groups + groups + _blocks(groups) + 1


def row_order_stage_at(mut prog: EncProgram, n: Int, codes_owner: Int, groups: Int, start: Int, perm: Int,
                       scr: Int):
    """`row_order_stage` (`codes_owner` >= 0) with its counter words at `scr` (`row_order_scratch_words` words
    the caller holds free until the row order's last stage): the same stages over the same words in another
    place."""
    var codes = enc_input(prog, n, codes_owner)
    var cnt = scr
    var tot = cnt + sp_order_blocks(n, groups) * groups
    var part = tot + groups
    _row_order_emit(prog, n, codes, groups, start, perm, cnt, tot, part)


def _row_order_emit(mut prog: EncProgram, n: Int, codes: Int, groups: Int, start: Int, perm: Int, cnt: Int,
                    tot: Int, part: Int):
    """The row order's stages over the codes at `codes` and the counter words CNT, TOT, PART."""
    var nblk = sp_order_blocks(n, groups)
    prep_program_stage(prog.program, SP_ORDER_COUNT, nblk, codes, n, groups, cnt)
    prep_program_stage(prog.program, SP_ORDER_FOLD, groups, cnt, nblk, groups, tot)
    # START = the exclusive prefix of the group sizes, START[groups] = n (the int scan `keep_stage` uses)
    var sblk = _blocks(groups)
    prep_program_stage(prog.program, SP_SCAN_PART, sblk, tot, groups, part)
    prep_program_stage(prog.program, SP_SCAN_TOP, 1, part, sblk)
    prep_program_stage(prog.program, SP_SCAN_FILL, sblk, tot, groups, part, start)
    prep_program_stage(prog.program, SP_ORDER, nblk, codes, n, groups, start, perm, cnt)


def gene_blocks_begin(mut prog: EncProgram, x: SpInput, codes_owner: Int, groups: Int) raises -> GeneBlocks:
    """X, the group codes (`codes_owner` < 0: one group, the rows in order) and the row order, each recorded
    once for every gene block of this program; G is one work block the gene blocks reuse in turn. One builder for
    the column statistics here and for rank_genes_groups (x_prep/prep_markers_run.mojo), which gives its own
    block width (`gene_blocks_begin_width`)."""
    return gene_blocks_begin_width(prog, x, codes_owner, groups, sp_chunk_width(x.n, x.d))


def gene_blocks_begin_width(mut prog: EncProgram, x: SpInput, codes_owner: Int, groups: Int,
                            width: Int) -> GeneBlocks:
    """`gene_blocks_begin` with the caller's genes per block (at least one, at most d)."""
    var n = x.n
    var start = prog.work(groups + 1)
    var perm = prog.work(n)
    row_order_stage(prog, n, codes_owner, groups, start, perm)
    var at = sp_input(prog, x)
    var g = prog.work(n * width)
    return GeneBlocks(x.copy(), at.copy(), groups, start, perm, g, width)


def gene_gather_stage(mut prog: EncProgram, blk: GeneBlocks, c0: Int, dc: Int, pre: Int):
    """The genes [c0, c0 + dc) of X gathered into G in the row order, dense or CSR (one stage)."""
    var n = blk.x.n
    if blk.x.csr:
        prep_program_stage(prog.program, SP_GATHER_CSR, n, blk.at.indptr, blk.at.indices, blk.at.values, n, c0, dc,
                           blk.perm, blk.g, pre)
    else:
        prep_program_stage(prog.program, SP_GATHER_DENSE, n * dc, blk.at.values, n, blk.x.d, c0, blk.perm, blk.g,
                           pre)


def col_moments_stage(mut prog: EncProgram, blk: GeneBlocks, pre: Int, all_rows: Bool) -> Int:
    """The per-segment column moments of every gene, in this program. Returns OUT (host words): two
    segment-major blocks of segments x d words, the means, then the variances (ddof 1); segments = the batches,
    plus the whole-data segment when `all_rows`."""
    var n = blk.x.n
    var d = blk.x.d
    var batches = blk.groups
    var segments = batches + (1 if all_rows else 0)
    var o = prog.alloc(2 * segments * d)
    var c0 = 0
    while c0 < d:  # driver-loop: over the gene blocks of the block copy's memory bound (sizes only)
        var dc = min(blk.width, d - c0)
        gene_gather_stage(prog, blk, c0, dc, pre)
        prep_program_stage(prog.program, SP_SEG_STATS, segments * dc, blk.g, n, dc, blk.start, batches,
                           1 if all_rows else 0, o, c0, d)
        c0 += dc
    return o


def col_clipped_stage(mut prog: EncProgram, blk: GeneBlocks, clip: Int) -> Int:
    """seurat_v3's clipped sums of every gene, in this program: `clip` is the arena offset of the batches x d
    clip values the program holds (a work block of `hvg_v3_loess_stage`; an offset, so its sign says nothing).
    Returns OUT (work words, read by `hvg_v3_select_stage`): two blocks of batches x d words, the clipped sums,
    then the sums of squares."""
    var n = blk.x.n
    var d = blk.x.d
    var batches = blk.groups
    var o = prog.work(2 * batches * d)
    var c0 = 0
    while c0 < d:  # driver-loop: over the gene blocks of the block copy's memory bound (sizes only)
        var dc = min(blk.width, d - c0)
        gene_gather_stage(prog, blk, c0, dc, SP_PRE_NONE)
        prep_program_stage(prog.program, SP_SEG_CLIP, batches * dc, blk.g, n, dc, blk.start, batches, clip, c0, d,
                           o)
        c0 += dc
    return o


# ---------------------------------------------------------------- seurat and cell_ranger


@fieldwise_init
struct HvgDispersion(Copyable, Movable):
    """The whole-gene stages of seurat and cell_ranger: `mean`, `var_` the arena offsets of the batches x d moments
    this program computed (`col_moments_stage`); `n_top` (-1: the cutoffs `cuts` = min_mean, max_mean, min_disp,
    max_disp)."""
    var d: Int
    var batches: Int
    var flavor: Int
    var n_bins: Int
    var mean: Int
    var var_: Int
    var n_top: Int
    var cuts: List[Float64]


@fieldwise_init
struct HvgDispersionPlan(Copyable, Movable):
    """Host words, each d words (int words for HV and NBATCHES): the means, dispersions and normalized dispersions
    the attributes report (one batch: its own; several: the merged ones), HV, NBATCHES (-1: one batch)."""
    var means: Int
    var disp: Int
    var disp_norm: Int
    var hv: Int
    var nbatches: Int


def batch_sort_stage(mut prog: EncProgram, src: Int, d: Int, nb: Int) -> Int:
    """SORTED (nb x d work words): each batch's d words at src + b*d sorted ascending, NaN last, at SORTED + b*d.
    ONE `sort_cols` stage of nb columns (lane sc-kernels-fix-1; before, a host loop made one sort stage per
    batch, and the batches come from the labels): the batch-major block is transposed into the d rows x nb
    columns `sort_cols` reads, and its column-major result is the batch-major block. The device runs the stage as
    its sort over every thread (x_prep/dsort.mojo), the host one batch per task; one batch needs no transpose.
    A sort has one answer: the same words as a stage per batch."""
    var srt = prog.work(nb * d)
    if nb == 1:
        prep_program_stage(prog.program, OP_SORT_COLS, 1, src, d, 1, srt, 0)
        return srt
    var across = prog.work(nb * d)
    prep_program_stage(prog.program, OP_TRANSPOSE, nb * d, src, nb, d, across)
    prep_program_stage(prog.program, OP_SORT_COLS, nb, across, d, nb, srt, 0)
    return srt


def sp_sorted_pairs(mut prog: EncProgram, key: Int, group: Int, d: Int, nb: Int, desc: Int) -> Int:
    """PAIRS (a work block of 2 nb d words): each batch's (order word, gene) pairs of the keys at `key` in sorted
    chunks, by (group word at `group`, -1: one group; key ascending or descending; gene). The two stages every
    sort-based rank and place of x_prep/sc_prep.mojo reads (THE RANK, THE TOP-N CHOICES)."""
    var total = nb * d
    var pairs = prog.work(2 * total)
    prep_program_stage(prog.program, SP_RANK_KEYS, total, key, d, desc, pairs)
    prep_program_stage(prog.program, SP_RANK_SORT, nb * sp_rank_chunks(d), key, group, d, pairs)
    return pairs


def sp_rank_stages(mut prog: EncProgram, key: Int, group: Int, d: Int, nb: Int, desc: Int, rank: Int):
    """RANK (nb x d int words) of the keys at `key` within their `group` words (-1: one group), ascending or
    descending (`desc` 1), ties by gene: the three stages of x_prep/sc_prep.mojo THE RANK over one work block of
    2 nb d pair words (lane sc-leftovers-1; before, one SP_RANK stage counted d^2 per batch)."""
    _ = sp_rank_pairs_stages(prog, key, group, d, nb, desc, rank)


def sp_rank_pairs_stages(mut prog: EncProgram, key: Int, group: Int, d: Int, nb: Int, desc: Int,
                         rank: Int) -> Int:
    """`sp_rank_stages`, returning PAIRS (the sorted chunks the rank read) for a stage that reads them too (the
    group starts, x_prep/sc_prep.mojo `sp_group_start_unit`)."""
    var pairs = sp_sorted_pairs(prog, key, group, d, nb, desc)
    prep_program_stage(prog.program, SP_RANK, nb * d, key, group, d, desc, rank, pairs)
    return pairs


def hvg_dispersion_stage(mut prog: EncProgram, r: HvgDispersion) -> HvgDispersionPlan:
    var d = r.d
    var nb = r.batches
    var total = nb * d
    var mean = r.mean
    var var_ = r.var_
    var single = nb == 1
    var m = prog.alloc(total) if single else prog.work(total)
    var disp = prog.alloc(total) if single else prog.work(total)
    prep_program_stage(prog.program, SP_DISP, total, mean, var_, r.flavor, m, disp)
    var bins = prog.work(total)
    var gblk = sp_gene_blocks(d)
    var ng: Int
    if r.flavor == SP_SEURAT:
        ng = r.n_bins
        # each batch's range: the extremes of its blocks of genes, then their fold (x_prep/sc_prep.mojo THE GENE
        # BLOCKS OF A BATCH)
        var mm = prog.work(2 * nb)
        var mpart = prog.work(2 * nb * gblk)
        prep_program_stage(prog.program, SP_MINMAX_PART, nb * gblk, m, d, mpart)
        prep_program_stage(prog.program, SP_MINMAX, nb, mpart, gblk, mm)
        prep_program_stage(prog.program, SP_BIN_SEURAT, total, m, d, mm, ng, bins)
    else:
        ng = SP_CR_EDGES + 1
        var srt = batch_sort_stage(prog, m, d, nb)
        var pct = prog.work(nb * SP_CR_EDGES)
        prep_program_stage(prog.program, SP_PERCENTILES, nb * SP_CR_EDGES, srt, d, pct)
        prep_program_stage(prog.program, SP_BIN_CR, total, m, d, pct, bins)
    var avg = prog.work(nb * ng)
    var dev = prog.work(nb * ng)
    if r.flavor == SP_SEURAT:
        # each bin's mean, then its deviation about that mean: per pass, the blocks of genes add into their own
        # words per bin and one unit per (batch, bin) folds the blocks (THE GENE BLOCKS OF A BATCH)
        var bpart = prog.work(2 * nb * gblk * ng)
        var bmean = prog.work(nb * ng)
        var bcnt = prog.work(nb * ng)
        for which in range(2):  # small-loop(passes: the mean, then the deviation)
            prep_program_stage(prog.program, SP_BIN_PART, nb * gblk, disp, bins, d, ng, bmean, bpart, which)
            prep_program_stage(prog.program, SP_BIN_STATS, nb * ng, bpart, d, ng, bmean, bcnt, avg, dev, which)
    else:
        # the bin medians of the dispersions, then of the absolute deviations (statsmodels `mad`)
        var rank = prog.work(total)
        var start = prog.work(nb * (ng + 1))
        var seg = prog.work(total)
        var pairs = sp_rank_pairs_stages(prog, disp, bins, d, nb, 0, rank)
        prep_program_stage(prog.program, SP_GROUP_START, nb * (ng + 1), disp, bins, d, ng, start, pairs)
        prep_program_stage(prog.program, SP_SCATTER, total, disp, bins, rank, d, ng, start, seg)
        prep_program_stage(prog.program, SP_SEG_MEDIAN, nb * ng, seg, d, ng, start, avg)
        var dabs = prog.work(total)
        prep_program_stage(prog.program, SP_ABSDEV, total, disp, bins, avg, d, ng, dabs)
        var rank2 = prog.work(total)
        var start2 = prog.work(nb * (ng + 1))
        var seg2 = prog.work(total)
        var pairs2 = sp_rank_pairs_stages(prog, dabs, bins, d, nb, 0, rank2)
        prep_program_stage(prog.program, SP_GROUP_START, nb * (ng + 1), dabs, bins, d, ng, start2, pairs2)
        prep_program_stage(prog.program, SP_SCATTER, total, dabs, bins, rank2, d, ng, start2, seg2)
        prep_program_stage(prog.program, SP_SEG_MEDIAN, nb * ng, seg2, d, ng, start2, dev)
    var dn = prog.alloc(total) if single else prog.work(total)
    prep_program_stage(prog.program, SP_NORM_DISP, total, disp, bins, avg, dev, d, ng, r.flavor, dn)
    var cuts = prog.put_floats(r.cuts.copy())
    # the top-n choices read sorted chunks (x_prep/sc_prep.mojo THE TOP-N CHOICES); the cutoffs read none
    var top = r.n_top >= 0
    var cut_pairs = -1
    if top:
        cut_pairs = sp_sorted_pairs(prog, dn, -1, d, nb, 1)
    if single:
        var hv = prog.alloc(d)
        prep_program_stage(prog.program, SP_HV_CUT, d, m, dn, d, r.n_top, cuts, hv, cut_pairs)
        return HvgDispersionPlan(m, disp, dn, hv, -1)
    var hvb = prog.work(total)
    prep_program_stage(prog.program, SP_HV_CUT, total, m, dn, d, r.n_top, cuts, hvb, cut_pairs)
    var om = prog.alloc(d)
    var od = prog.alloc(d)
    var odn = prog.alloc(d)
    var nbat = prog.alloc(d)
    prep_program_stage(prog.program, SP_COMBINE, d, m, disp, dn, hvb, d, nb, om, od, odn, nbat)
    var hv = prog.alloc(d)
    var group = -1
    var key = -1
    var pairs = -1
    if top:
        group = prog.work(d)
        key = prog.work(d)
        prep_program_stage(prog.program, SP_HVB_KEYS, d, nbat, odn, nb, group, key)
        pairs = sp_sorted_pairs(prog, key, group, d, 1, 1)
    prep_program_stage(prog.program, SP_HV_BATCH, d, nbat, odn, om, d, r.n_top, cuts, hv, group, key, pairs)
    return HvgDispersionPlan(om, od, odn, hv, nbat)


# ---------------------------------------------------------------- seurat_v3


@fieldwise_init
struct HvgV3Loess(Copyable, Movable):
    """seurat_v3's first whole-gene stages: `mean`, `var_` the arena offsets of the batches x d moments and `start`
    of the batches + 1 row starts, all computed by this program; `span` the loess span."""
    var d: Int
    var batches: Int
    var mean: Int
    var var_: Int
    var start: Int
    var span: Float64


@fieldwise_init
struct HvgV3LoessPlan(Copyable, Movable):
    """Work words (read by the stages that follow in the same program, never by the host): REGSTD and CLIP
    (batches x d words each) and NCNT (batches int words)."""
    var regstd: Int
    var clip: Int
    var ncnt: Int


def hvg_v3_loess_stage(mut prog: EncProgram, r: HvgV3Loess) -> HvgV3LoessPlan:
    var d = r.d
    var nb = r.batches
    var total = nb * d
    var mean = r.mean
    var var_ = r.var_
    var start = r.start
    var lx = prog.work(total)
    var ly = prog.work(total)
    prep_program_stage(prog.program, SP_V3_KEY, total, mean, var_, lx, ly)
    # lane sc-cyto-2 (2026-11-29): each batch's (LX, LY) pairs in ascending LX (THE RANK of LX, one group per
    # batch; START[2 b + 1] = the batch's non-NaN count), so the loess unit folds its window of sorted
    # neighbours instead of every gene of the batch (audit perf-audit-11: d^2 per batch). Before: one sort of LX
    # alone (batch_sort_stage), Y read in gene order.
    var rank = prog.work(total)
    var rank_start = prog.work(2 * nb)
    var zero = prog.work(total)
    var sx = prog.work(total)
    var sy = prog.work(total)
    var pairs = sp_rank_pairs_stages(prog, lx, -1, d, nb, 0, rank)
    prep_program_stage(prog.program, SP_GROUP_START, 2 * nb, lx, -1, d, 1, rank_start, pairs)
    prep_program_stage(prog.program, SP_ZERO, total, zero, 0)
    prep_program_stage(prog.program, SP_SCATTER, total, lx, zero, rank, d, 1, rank_start, sx)
    prep_program_stage(prog.program, SP_SCATTER, total, ly, zero, rank, d, 1, rank_start, sy)
    var span = prog.put_floats([r.span])
    var est = prog.work(total)
    prep_program_stage(prog.program, SP_LOESS, total, lx, sy, sx, d, span, est, rank_start)
    var ncnt = prog.work(nb)
    prep_program_stage(prog.program, SP_COUNT, nb, start, ncnt)
    var reg = prog.work(total)
    var clip = prog.work(total)
    prep_program_stage(prog.program, SP_V3_CLIPVAL, total, mean, est, ncnt, d, reg, clip)
    return HvgV3LoessPlan(reg, clip, ncnt)


@fieldwise_init
struct HvgV3Select(Copyable, Movable):
    """seurat_v3's choice: the arena offsets (this program's own words) of the batch means, REGSTD, the clipped
    SUM and SQ (batches x d each) and NCNT (batches int words)."""
    var d: Int
    var batches: Int
    var mean: Int
    var regstd: Int
    var sums: Int
    var squares: Int
    var ncnt: Int
    var n_top: Int
    var paper: Bool  # 'seurat_v3_paper': the genes ordered by how many batches chose them, then by the median rank


@fieldwise_init
struct HvgV3SelectPlan(Copyable, Movable):
    """Host words, d each: VARNORM, RANK (the median rank, NaN when never in a batch's top), NBATCHES and HV (int
    words)."""
    var varnorm: Int
    var rank: Int
    var nbatches: Int
    var hv: Int


def hvg_v3_select_stage(mut prog: EncProgram, r: HvgV3Select) -> HvgV3SelectPlan:
    var d = r.d
    var nb = r.batches
    var total = nb * d
    var mean = r.mean
    var reg = r.regstd
    var sm = r.sums
    var sq = r.squares
    var ncnt = r.ncnt
    var nv = prog.work(total)
    prep_program_stage(prog.program, SP_V3_NORMVAR, total, mean, reg, sm, sq, ncnt, d, nv)
    var rank = prog.work(total)
    sp_rank_stages(prog, nv, -1, d, nb, 1, rank)
    var orank = prog.alloc(d)
    var onb = prog.alloc(d)
    var ovn = prog.alloc(d)
    prep_program_stage(prog.program, SP_V3_SELECT, d, rank, nv, d, nb, r.n_top, orank, onb, ovn)
    var hv = prog.alloc(d)
    # the choice's order as sorted chunks (x_prep/sc_prep.mojo THE TOP-N CHOICES)
    var group = prog.work(d)
    var key = prog.work(d)
    if r.paper:
        # (lane w1289b) 'seurat_v3_paper': more batches first, then the smaller median rank: the batched selection's words
        # (SP_HVB_KEYS: its count descending, a value descending, NaN last) of the ranks' negatives
        var minus = prog.put_floats([-1.0])
        var turned = prog.work(d)
        prep_program_stage(prog.program, SP_UT_BASE + UT_SCALE, d, orank, minus, 1, 1, -1, turned, -1)
        prep_program_stage(prog.program, SP_HVB_KEYS, d, onb, turned, nb, group, key)
    else:
        prep_program_stage(prog.program, SP_V3_KEYS, d, orank, onb, d, group, key)
    var pairs = sp_sorted_pairs(prog, key, group, d, 1, 1)
    prep_program_stage(prog.program, SP_V3_HV, d, orank, onb, d, r.n_top, hv, group, key, pairs)
    return HvgV3SelectPlan(ovn, orank, onb, hv)


# ---------------------------------------------------------------- the kept columns


@fieldwise_init
struct KeepPlan(Copyable, Movable):
    """Host words: IDX (d int words, the kept columns ascending in the first k), INV (d int words, -1 for a
    dropped column) and COUNT (one int word, k)."""
    var idx: Int
    var inv: Int
    var count: Int


def keep_stage(mut prog: EncProgram, d: Int, hv: Int) -> KeepPlan:
    """The kept-column tables of the int-word mask HV (an arena offset of this program)."""
    var nblk = _blocks(d)
    var part = prog.work(nblk + 1)
    var pos = prog.alloc(d + 1)
    prep_program_stage(prog.program, SP_SCAN_PART, nblk, hv, d, part)
    prep_program_stage(prog.program, SP_SCAN_TOP, 1, part, nblk)
    prep_program_stage(prog.program, SP_SCAN_FILL, nblk, hv, d, part, pos)
    var idx = prog.alloc(d)
    var inv = prog.alloc(d)
    prep_program_stage(prog.program, SP_COMPACT, d, hv, pos, idx, inv)
    return KeepPlan(idx, inv, pos + d)


def select_dense_stage(mut prog: EncProgram, x: SpInput, idx: Int, k: Int, region: Bool) raises -> Int:
    """OUT (n x k words): the kept columns IDX (the owner of k int words) of a dense X."""
    var at = sp_input(prog, x)
    var ix = enc_input(prog, k, idx)
    var o = prog.output(x.n * k, region)
    if x.n * k > 0:
        prep_program_stage(prog.program, SP_COL_SELECT, x.n * k, at.values, x.d, ix, k, o)
    return o


@fieldwise_init
struct CsrSelectPlan(Copyable, Movable):
    """Host words: OPTR (n + 1 int words), OIDX (int words) and ODATA, both sized nnz (the first OPTR[n] hold
    the result)."""
    var indptr: Int
    var indices: Int
    var data: Int


def _csr_starts_stage(mut prog: EncProgram, counts: Int, n: Int) -> Int:
    """A CSR answer's INDPTR (n + 1 int words) from its rows' entry counts: the exclusive prefix sums, by blocks."""
    var nblk = _blocks(n)
    var part = prog.work(nblk + 1)
    var optr = prog.alloc(n + 1)
    prep_program_stage(prog.program, SP_SCAN_PART, nblk, counts, n, part)
    prep_program_stage(prog.program, SP_SCAN_TOP, 1, part, nblk)
    prep_program_stage(prog.program, SP_SCAN_FILL, nblk, counts, n, part, optr)
    return optr


def csr_answer_hold(mut prog: EncProgram, words: Int):
    """Before the builder of a transform's dense output of `words` words: that output stays with the program (device words
    where it has them), zeroed, for `csr_answer_stage`; only the sparse answer comes back."""
    var at = prog.work(words)
    prep_program_stage(prog.program, SP_ZERO, words, at, 0)
    prog.held_output = at


def csr_answer_stage(mut prog: EncProgram, dense: Int, n: Int, d: Int, most: Int, floats: Bool) -> CsrSelectPlan:
    """The CSR matrix of the n x d dense words at `dense` that are not zero (x_prep/blocked.mojo `dense_csr_unit`; `floats`:
    float32 words, else int32): the rows' counts, their prefix sums, the entries, on the column the program runs on.
    `most`: a bound of the entries, known from the transform."""
    var cnt = prog.work(n)
    prep_program_stage(prog.program, OP_DENSE_CSR, n, dense, d, 1 if floats else 0, cnt, -1, -1, -1)
    var optr = _csr_starts_stage(prog, cnt, n)
    var oidx = prog.alloc(max(most, 1))
    var odat = prog.alloc(max(most, 1))
    prep_program_stage(prog.program, OP_DENSE_CSR, n, dense, d, 1 if floats else 0, -1, optr, oidx, odat)
    return CsrSelectPlan(optr, oidx, odat)


def select_csr_stage(mut prog: EncProgram, x: SpInput, inv: Int) -> CsrSelectPlan:
    """The kept columns of a CSR X: INV (the owner of d int words) renumbers them, -1 drops one."""
    var at = sp_input(prog, x)
    var iv = enc_input(prog, x.d, inv)
    var cnt = prog.work(x.n)
    prep_program_stage(prog.program, SP_CSR_SELECT, x.n, at.indptr, at.indices, at.values, iv, -1, -1, -1, cnt)
    var optr = _csr_starts_stage(prog, cnt, x.n)
    var oidx = prog.alloc(max(x.nnz, 1))
    var odat = prog.alloc(max(x.nnz, 1))
    prep_program_stage(prog.program, SP_CSR_SELECT, x.n, at.indptr, at.indices, at.values, iv, optr, oidx, odat,
                       -1)
    return CsrSelectPlan(optr, oidx, odat)


# ---------------------------------------------------------------- the clipped scaler


@fieldwise_init
struct ScaleApply(Copyable, Movable):
    """The transform: `mean`, `std` the owners of the d fitted words; `zero_center`; `max_value` (`clip` False:
    none). A CSR X takes only zero_center False (the door refuses the other)."""
    var x: SpInput
    var mean: Int
    var std: Int
    var zero_center: Bool
    var clip: Bool
    var max_value: Float64
    var region: Bool


def scale_apply_stage(mut prog: EncProgram, r: ScaleApply) raises -> Int:
    var x = r.x.copy()
    var at = sp_input(prog, x)
    var mean = enc_input(prog, x.d, r.mean)
    var std = enc_input(prog, x.d, r.std)
    return scale_apply_at(prog, x, at, mean, std, r)


def scale_apply_at(mut prog: EncProgram, x: SpInput, at: SpPlaced, mean: Int, std: Int,
                   r: ScaleApply) raises -> Int:
    """The transform's stage on words this program already holds: X at `at`, the d fitted means and deviations
    at the arena offsets `mean` and `std` (the transform's own inputs, or, for fit_transform as one program, the
    words the fit's stages just wrote; `r.mean` and `r.std` are not read here)."""
    var mv = prog.put_floats([r.max_value]) if r.clip else -1
    var count = x.nnz if x.csr else x.n * x.d
    var o = prog.output(count, r.region)
    if count > 0:
        if x.csr:
            prep_program_stage(prog.program, SP_SCALE_CSR, count, at.values, at.indices, std, mv, o)
        else:
            prep_program_stage(prog.program, SP_SCALE_APPLY, count, at.values, x.d, mean, std,
                               1 if r.zero_center else 0, mv, o)
    return o


# ---------------------------------------------------------------- covariate regression


@fieldwise_init
struct RegressFit(Copyable, Movable):
    """The fit: `cov` the owner of the n x k float32 covariates; `residuals` also writes the residual block (the
    fit_transform)."""
    var x: SpInput
    var cov: Int
    var k: Int
    var residuals: Bool
    var region: Bool


@fieldwise_init
struct RegressFitPlan(Copyable, Movable):
    """Host words: CMEAN, CSTD (k each), XMEAN (d), COEF (k x d) and OUT (n x d residuals, -1 when not asked)."""
    var cmean: Int
    var cstd: Int
    var xmean: Int
    var coef: Int
    var out: Int


def _standardized(mut prog: EncProgram, cov: Int, n: Int, k: Int, cmean: Int, cstd: Int) -> Int:
    var z = prog.work(n * k)
    prep_program_stage(prog.program, OP_AFFINE, n * k, cov, n * k, k, cmean, cstd, z)
    return z


def regress_fit_stage(mut prog: EncProgram, r: RegressFit) raises -> RegressFitPlan:
    var x = r.x.copy()
    var n = x.n
    var d = x.d
    var k = r.k
    var cov = enc_input(prog, n * k, r.cov)
    # the covariates' column means and population deviations (a constant column's deviation is one)
    var cstats = prog.alloc(6 * k)
    prep_program_stage(prog.program, OP_COL_STATS, k, cov, n, k, cstats)
    var cmean = cstats + k
    var cstd = prog.alloc(k)
    prep_program_stage(prog.program, OP_STD_SCALE, k, cstats + 2 * k, cstd)
    var z = _standardized(prog, cov, n, k, cmean, cstd)
    # the normal equations of the standardized covariates, one solve for every gene: G = Z'Z, its pseudo-inverse
    var gram = prog.work(k * k)
    prep_program_stage(prog.program, OP_MATMUL, k * k, z, 1, k, z, k, 1, gram, k, n, -1, -1)
    var eval = prog.work(k)
    var evec = prog.work(k * k)
    prep_program_stage(prog.program, OP_EIGH, 1, gram, k, k * k, eval, evec, 0)
    var pinv = prog.work(k * k)
    prep_program_stage(prog.program, SP_PINV, k * k, eval, evec, k, pinv)
    # B = G^+ Z' (k x n)
    var bm = prog.work(k * n)
    prep_program_stage(prog.program, OP_MATMUL, k * n, pinv, k, 1, z, 1, k, bm, n, k, -1, -1)
    # the centred X, in place in the residual block
    var at = sp_input(prog, x)
    var o = prog.output(n * d, r.region) if r.residuals else prog.work(n * d)
    if x.csr:
        prep_program_stage(prog.program, SP_DENSIFY, n, at.indptr, at.indices, at.values, d, o)
    else:
        prep_program_stage(prog.program, OP_AFFINE, n * d, at.values, n * d, d, -1, -1, o)
    var xstats = prog.alloc(6 * d)
    prep_program_stage(prog.program, OP_COL_STATS, d, o, n, d, xstats)
    var xmean = xstats + d
    prep_program_stage(prog.program, OP_AFFINE, n * d, o, n * d, d, xmean, -1, o)
    # every gene's coefficients at once: COEF = B Xc (k x d)
    var coef = prog.alloc(k * d)
    prep_program_stage(prog.program, OP_MATMUL, k * d, bm, n, 1, o, d, 1, coef, d, n, -1, -1)
    if r.residuals:
        prep_program_stage(prog.program, SP_RESID, n * d, o, d, z, k, coef)
        return RegressFitPlan(cmean, cstd, xmean, coef, o)
    return RegressFitPlan(cmean, cstd, xmean, coef, -1)


@fieldwise_init
struct RegressApply(Copyable, Movable):
    """The transform: the owners of the covariates (n x k) and the fitted CMEAN, CSTD (k), XMEAN (d), COEF."""
    var x: SpInput
    var cov: Int
    var k: Int
    var cmean: Int
    var cstd: Int
    var xmean: Int
    var coef: Int
    var region: Bool


def regress_apply_stage(mut prog: EncProgram, r: RegressApply) raises -> Int:
    var x = r.x.copy()
    var n = x.n
    var d = x.d
    var k = r.k
    var cov = enc_input(prog, n * k, r.cov)
    var cmean = enc_input(prog, k, r.cmean)
    var cstd = enc_input(prog, k, r.cstd)
    var xmean = enc_input(prog, d, r.xmean)
    var coef = enc_input(prog, k * d, r.coef)
    var z = _standardized(prog, cov, n, k, cmean, cstd)
    var at = sp_input(prog, x)
    var o = prog.output(n * d, r.region)
    if x.csr:
        prep_program_stage(prog.program, SP_DENSIFY, n, at.indptr, at.indices, at.values, d, o)
    else:
        prep_program_stage(prog.program, OP_AFFINE, n * d, at.values, n * d, d, -1, -1, o)
    prep_program_stage(prog.program, OP_AFFINE, n * d, o, n * d, d, xmean, -1, o)
    prep_program_stage(prog.program, SP_RESID, n * d, o, d, z, k, coef)
    return o
