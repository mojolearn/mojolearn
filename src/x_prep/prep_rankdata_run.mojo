# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RUN of `rankdata` (lane flowsom-1, 2026-11-29): the stages of one x_prep program that rank B slices of L values
(x_prep/sc_prep.mojo THE RANKDATA, on THE RANK's sorted chunks). Typed values only; no Python import
(tools/python_free_dirs.sh)."""
from x_prep.preprocessing_program import prep_program_stage
from x_prep.prep_encode_prog_run import EncProgram
from x_prep.prep_scprep_run import sp_sorted_pairs, OP_TRANSPOSE, _blocks
from x_prep.sc_prep import (
    SP_GROUP_START, SP_RANKDATA, SP_RANKDATA_DENSE, SP_RD_DENSE, SP_ZERO, SP_SCAN_PART, SP_SCAN_TOP, SP_SCAN_FILL,
)

#: nan_policy words (scipy's names)
comptime RD_PROPAGATE = 0
comptime RD_OMIT = 1
comptime RD_RAISE = 2


@fieldwise_init
struct RankdataPlan(Copyable, Movable):
    """OUT: the ranks in the input's layout (`wide`: float64, two host arena words each, low then high; else float32,
    one word each); TOTAL: with nan_policy 'raise', the arena word holding the count of ranked (non-NaN) values, else
    -1."""
    var out: Int
    var total: Int


def rankdata_stages(mut prog: EncProgram, x: Int, rows: Int, cols: Int, by_column: Bool, method: Int,
                    policy: Int, wide: Bool) -> RankdataPlan:
    """The ranks of X (`rows` x `cols` float words at arena `x`) along each row (B = rows slices of L = cols), or,
    `by_column`, along each column (X transposed on the device first; the rank units write each rank straight into
    the input's layout: lane w656, which removed the transpose of the ranks back). A flat or 1-D input is one row.
    Every stage is one unit per value, per chunk or per scan block. The ranks are float64 when `wide` (two words
    each), else float32 (audit w656a: SciPy's dtype is the input's floating type, so a float32 `a` answers float32:
    x_prep/sc_prep.mojo THE RANKDATA)."""
    var total = rows * cols
    var nb = cols if by_column else rows
    var nl = rows if by_column else cols
    var key = x
    if by_column:
        key = prog.work(total)
        prep_program_stage(prog.program, OP_TRANSPOSE, total, x, rows, cols, key)
    var pairs = sp_sorted_pairs(prog, key, -1, nl, nb, 0)
    # START[2 b + 1]: slice b's ranked (non-NaN) values (one group: SP_GROUP_START with NG = 1)
    var start = prog.work(2 * nb)
    prep_program_stage(prog.program, SP_GROUP_START, 2 * nb, key, -1, nl, 1, start, pairs)
    var wide_word = 1 if wide else 0
    var ranks = prog.alloc((1 + wide_word) * total)
    var column_word = 1 if by_column else 0
    var less = -1
    var heads = -1
    if method == SP_RD_DENSE:
        less = prog.work(total)
        heads = prog.work(total)
        prep_program_stage(prog.program, SP_ZERO, total, heads, 0)
    prep_program_stage(prog.program, SP_RANKDATA, total, key, nl, method, 0 if policy == RD_PROPAGATE else 1,
                       pairs, start, ranks, less, heads, nb, column_word, wide_word)
    if method == SP_RD_DENSE:
        var nblk = _blocks(total)
        var part = prog.work(nblk + 1)
        var pfx = prog.work(total + 1)
        prep_program_stage(prog.program, SP_SCAN_PART, nblk, heads, total, part)
        prep_program_stage(prog.program, SP_SCAN_TOP, 1, part, nblk)
        prep_program_stage(prog.program, SP_SCAN_FILL, nblk, heads, total, part, pfx)
        prep_program_stage(prog.program, SP_RANKDATA_DENSE, total, nl, less, pfx, ranks, nb, column_word,
                           wide_word)
    var out = ranks
    var count = -1
    if policy == RD_RAISE:
        # the ranked values of every slice summed: the int scan of START's words (2 per slice, the first 0)
        var sblk = _blocks(2 * nb)
        var spart = prog.work(sblk + 1)
        count = prog.alloc(2 * nb + 1)
        prep_program_stage(prog.program, SP_SCAN_PART, sblk, start, 2 * nb, spart)
        prep_program_stage(prog.program, SP_SCAN_TOP, 1, spart, sblk)
        prep_program_stage(prog.program, SP_SCAN_FILL, sblk, start, 2 * nb, spart, count)
        count += 2 * nb
    return RankdataPlan(out, count)
