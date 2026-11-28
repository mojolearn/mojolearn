# SPDX-License-Identifier: Apache-2.0
"""RUN of `rank_genes_groups` (lane sc-stats-1, 2026-11-28): the typed requests and the stage builders of its
x_prep programs (units in x_prep/markers.mojo).

The door (bindings/prep_markers_native_door.mojo) is UNPACK (the label codes, X dense or CSR, the method words),
then ONE program built here (`marker_stage`) and run, then PACK. No builder reads a field, a mode or an entry
table; no Python import (tools/python_free_dirs.sh).

The program's stages are the parallel units of x_prep/markers.mojo; staging is a handful of words per stage.
The gene blocks exist for one reason, a memory bound: the group-ordered copy of a block is n x dc device words,
and dc is the most genes whose copy stays within the count-data lane's bound (`sp_chunk_width`,
bindings/prep_scprep_run.mojo, which also records the block: `gene_blocks_begin`). It is never a shape rule:
every n and d take the same formula, and the blocks change no bit (each gene's units read only its column). The
blocks are stages of the one program over one reused device block: X goes to the device once per call and the
block results stay there until the sorted result is read.
"""
from core.preprocessing_program import prep_program_stage
from bindings.prep_encode_prog_run import EncProgram, enc_input
from bindings.prep_scprep_run import SpInput, gene_blocks_begin_width, gene_gather_stage, sp_chunk_width
from x_prep.py2mojo import P2M_BASE
from x_prep.sc_prep import SP_PRE_CANON, sp_rank_chunks
from x_prep.markers import (
    SC_SEG_SORT, SC_STATS, SC_RANKSUM, SC_SCORE,
    SC_BH_PART, SC_BH_SCAN, SC_ADJUST, SC_RANK_KEYS, SC_RANK_SORT, SC_RANK_GATHER, RG_WILCOXON, RG_TIE_CORRECT,
    RG_ADJ_BH, RG_ADJ_BONFERRONI, rg_bh_blocks,
)

#: x_prep/units.mojo `sort_cols`: q = [X, n, d, S, canon], S[c*n ..] = column c of the n x d row-major X sorted.
comptime OP_SORT_COLS = 0

#: x_prep/py2mojo.mojo `p2m_transpose_unit`: q = [SRC, n, w, DST], DST[j*n + i] = SRC[i*w + j], the word as it is.
comptime OP_TRANSPOSE = P2M_BASE + 9

comptime MARKER_WILCOXON = 0
comptime MARKER_T_TEST = 1


def marker_rows_out(groups: Int, reference: Int) -> Int:
    return groups if reference < 0 else groups - 1


@fieldwise_init
struct MarkerRun(Copyable, Movable):
    """The whole call as ONE program (lane sc-kernels-fix-1; before, one program per block of genes and one more
    for the result, with X sent up per block and the block results brought to the host and sent up again): the
    input `x` (dense or CSR owners, bindings/prep_scprep_run.mojo `SpInput`). `codes`: the owner of the n int32
    group codes in [0, groups). `reference` < 0: each group against the rest. `method`: MARKER_WILCOXON or
    MARKER_T_TEST. `bonferroni` selects that adjustment over Benjamini-Hochberg."""
    var x: SpInput
    var groups: Int
    var reference: Int
    var codes: Int
    var method: Int
    var tie_correct: Bool
    var bonferroni: Bool


@fieldwise_init
struct MarkerPlan(Copyable, Movable):
    """Arena offsets of the sorted result, the program's only host words: `names` (rows x d int words, each
    group's genes by score descending, a tie by the lower index) and `values` (four row-major rows x d blocks in
    that order: scores, p-values, adjusted p-values, log fold changes). The group sizes are the door's, counted
    from the codes before the program is built (core/code_counts.mojo)."""
    var names: Int
    var values: Int


# MEMORY (lane sc-kernels-fix-1, 2026-11-28). T = rows_out x d. Per gene of a block the program holds n words of G,
# 8 rows_out of statistics and rank sums and `cur_gene` merge cursors; across the blocks it holds the whole
# gene-major result (3 T) and the sorted result's host words (5 T); the eight result-sized work blocks reuse the
# gene blocks' words (`marker_stage`). The programs this one replaces held, per block program, 3 rows_out more
# words per gene (the block's own result) and none of the 8 T, and the row order took n + 3 groups fewer words.
# When the gene blocks are a real bound (n x d above the count-data lane's SP_SCRATCH_WORDS), the block is
# narrowed so that this program's words stay within what one of those block programs held: the 8 T + n + 3 groups
# are taken out of the block's budget. A sizes-only rule: every n, d and group count takes the same formula. When
# X fits one block the width stays d (no extra stages for a call that was one block before) and the program holds
# 5 T + n + 3 groups words more than that block program did.


def marker_block_width(n: Int, d: Int, groups: Int, rows_out: Int, cur_gene: Int) -> Int:
    """Genes per block of the one program (MEMORY, above): the count-data lane's width when X fits one block, else
    the most genes whose block, with the words kept across the blocks, stays within one former block program's
    words (at least one)."""
    var width = sp_chunk_width(n, d)
    if width >= d:
        return width
    var budget = width * (n + 11 * rows_out + cur_gene)
    var kept = 8 * rows_out * d + n + 3 * groups + 4
    var narrowed = (budget - kept) // (n + 8 * rows_out + cur_gene) if budget > kept else 1
    return max(1, min(width, narrowed))


def marker_stage(mut prog: EncProgram, r: MarkerRun) -> MarkerPlan:
    """X, the codes and the row order once (`gene_blocks_begin`); per block of genes (a memory bound) the gather
    and the test's stages over the one reused device block, each block's scores written into the whole gene-major
    result where it lies; then the stages over the whole result. Only the sorted result is host words."""
    var x = r.x.copy()
    var n = x.n
    var d = x.d
    var k = r.groups
    var ko = marker_rows_out(k, r.reference)
    var total = ko * d
    var wilcoxon = r.method == MARKER_WILCOXON
    var rest = r.reference < 0
    var cur_gene = (2 * k if rest else 4 * ko) if wilcoxon else 0
    var width = marker_block_width(n, d, k, ko, cur_gene)
    var blk = gene_blocks_begin_width(prog, x, r.codes, k, width)
    var start = blk.start
    var g = blk.g
    var stats = prog.work(4 * ko * width)
    var r2t = prog.work(4 * ko * width)
    var cur = prog.work(max(cur_gene * width, 1))
    var flags = (RG_WILCOXON if wilcoxon else 0) + (RG_TIE_CORRECT if r.tie_correct else 0)
    # the whole gene-major result of the blocks: scores, p-values, log fold changes (d x rows_out words each)
    var sg = prog.work(3 * total)
    var pg = sg + total
    var lg = sg + 2 * total
    var c0 = 0
    while c0 < d:  # driver-loop: over the gene blocks of the group-ordered copy's memory bound (sizes only)
        var dc = min(width, d - c0)
        gene_gather_stage(prog, blk, c0, dc, SP_PRE_CANON)
        if wilcoxon:
            prep_program_stage(prog.program, SC_SEG_SORT, k * dc, g, n, dc, start)
        prep_program_stage(prog.program, SC_STATS, ko * dc, g, n, k, dc, start, r.reference, stats)
        if wilcoxon:
            prep_program_stage(prog.program, SC_RANKSUM, dc if rest else ko * dc, g, n, k, dc, start, r.reference,
                               cur, r2t)
        prep_program_stage(prog.program, SC_SCORE, ko * dc, stats, start, k, dc, r.reference, flags, r2t, n, sg, c0,
                           d)
        c0 += dc
    # THE RESULT STAGES' WORK WORDS REUSE THE BLOCKS' (MEMORY, module note): after the last gene block nothing
    # reads G, the block statistics, the rank sums or the merge cursors, and the stages below write every word
    # they read. When those four blocks lie one after another (they do unless the scratch span ran out and one
    # fell back to arena words) and are long enough, the eight result-sized work blocks are cut from them.
    var bh_blocks = rg_bh_blocks(d)
    var region = (n + 8 * ko) * width + max(cur_gene * width, 1)
    var in_a_row = stats == g + n * width and r2t == stats + 4 * ko * width and cur == r2t + 4 * ko * width
    var reuse = in_a_row and 8 * total + ko * bh_blocks <= region
    var base = g
    if not reuse:
        base = prog.work(8 * total + ko * bh_blocks)
    var sc = base
    var pv = base + total
    var lf = base + 2 * total
    var adj = base + 3 * total
    var srt = base + 4 * total
    var q = base + 5 * total
    var keys = base + 6 * total
    var part = base + 8 * total
    prep_program_stage(prog.program, OP_TRANSPOSE, total, sg, d, ko, sc)
    prep_program_stage(prog.program, OP_TRANSPOSE, total, pg, d, ko, pv)
    prep_program_stage(prog.program, OP_TRANSPOSE, total, lg, d, ko, lf)
    if not r.bonferroni:
        # each row's p-values sorted: the gene-major block is d rows x KO columns to `sort_cols` (the device's
        # sort over every thread; column j, sorted, lands at srt + j*d), then the blocked cumulative minimum
        prep_program_stage(prog.program, OP_SORT_COLS, ko, pg, d, ko, srt, 0)
        prep_program_stage(prog.program, SC_BH_PART, ko * bh_blocks, srt, d, part)
        prep_program_stage(prog.program, SC_BH_SCAN, ko * bh_blocks, srt, d, q, part)
    prep_program_stage(prog.program, SC_ADJUST, total, pv, srt, q, d,
                       RG_ADJ_BONFERRONI if r.bonferroni else RG_ADJ_BH, adj)
    var names = prog.alloc(total)
    var values = prog.alloc(4 * total)
    prep_program_stage(prog.program, SC_RANK_KEYS, total, sc, keys, d)
    prep_program_stage(prog.program, SC_RANK_SORT, ko * sp_rank_chunks(d), keys, d)
    prep_program_stage(prog.program, SC_RANK_GATHER, total, keys, d, sc, pv, adj, lf, names, values, total)
    return MarkerPlan(names, values)
