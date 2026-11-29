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
from bindings.prep_scprep_run import (
    SpInput, GeneBlocks, sp_input, gene_gather_stage, sp_chunk_width, row_order_stage_at, row_order_scratch_words,
)
from x_prep.py2mojo import P2M_BASE
from x_prep.sc_prep import SP_PRE_CANON, sp_rank_chunks
from x_prep.markers import (
    SC_SEG_SORT, SC_STATS, SC_RANKSUM, SC_SCORE, SC_SCORE_OV, SC_RANK_KEYS_ABS, SC_PTS,
    SC_BH_PART, SC_BH_SCAN, SC_ADJUST, SC_RANK_KEYS, SC_RANK_SORT, SC_RANK_GATHER, RG_WILCOXON, RG_TIE_CORRECT,
    RG_ADJ_BH, RG_ADJ_BONFERRONI, rg_bh_blocks,
)

#: x_prep/units.mojo `sort_cols`: q = [X, n, d, S, canon], S[c*n ..] = column c of the n x d row-major X sorted.
comptime OP_SORT_COLS = 0

#: x_prep/py2mojo.mojo `p2m_transpose_unit`: q = [SRC, n, w, DST], DST[j*n + i] = SRC[i*w + j], the word as it is.
comptime OP_TRANSPOSE = P2M_BASE + 9

comptime MARKER_WILCOXON = 0
comptime MARKER_T_TEST = 1
#: Scanpy's t-test_overestim_var (lane sc-cyto-1): MARKER_T_TEST's stages with the score kind SC_SCORE_OV
comptime MARKER_T_TEST_OV = 2


def marker_rows_out(groups: Int, reference: Int) -> Int:
    return groups if reference < 0 else groups - 1


@fieldwise_init
struct MarkerRun(Copyable, Movable):
    """The whole call as ONE program (lane sc-kernels-fix-1; before, one program per block of genes and one more
    for the result, with X sent up per block and the block results brought to the host and sent up again): the
    input `x` (dense or CSR owners, bindings/prep_scprep_run.mojo `SpInput`). `codes`: the owner of the n int32
    group codes in [0, groups). `reference` < 0: each group against the rest. `method`: MARKER_WILCOXON or
    MARKER_T_TEST or MARKER_T_TEST_OV. `bonferroni` selects that adjustment over Benjamini-Hochberg."""
    var x: SpInput
    var groups: Int
    var reference: Int
    var codes: Int
    var method: Int
    var tie_correct: Bool
    var bonferroni: Bool
    # lane sc-cyto-2: Scanpy's rankby_abs (the names by |score|) and pts (the nonzero fractions)
    var rankby_abs: Bool
    var pts: Bool


@fieldwise_init
struct MarkerPlan(Copyable, Movable):
    """Arena offsets of the sorted result, the program's only host words: `names` (rows x d int words, each
    group's genes by score descending, a tie by the lower index) and `values` (four row-major rows x d blocks in
    that order: scores, p-values, adjusted p-values, log fold changes). The group sizes are the door's, counted
    from the codes before the program is built (core/code_counts.mojo)."""
    var names: Int
    var values: Int
    # lane sc-cyto-2: 2 K x d host words (pts, then pts_rest, group-major, genes in column order); -1 when not asked
    var pts: Int


# MEMORY (lane sc-leftovers-2, 2026-11-28; the one program is lane sc-kernels-fix-1's). Words of the arena (host
# words plus device work words), T = rows_out x d, P = rows_out x rg_bh_blocks(d), c = merge cursors per gene
# (2 groups against the rest, 4 rows_out against a reference, 0 for the t-test), X = X's input words (n d dense,
# 2 nnz + n + 1 CSR), w0 = sp_chunk_width(n, d), R = the row order's counters (`row_order_scratch_words`).
#   BEFORE lane sc-kernels-fix-1 (a program per gene block, then a result program; the peak is the larger):
#     OLD = max(X + 2 n + groups + 1 + w0 (n + 11 rows_out + c), 16 T)
#   lane sc-kernels-fix-1 (one program):
#     X + 2 n + groups + 1 + R + max(w (n + 8 rows_out + c), 8 T + P) + 8 T,
#     above OLD when X fit one block (w = w0 = d: by 5 T + R) and when 8 T + P overflowed the block region
#   NOW (the same program, the same stages, other places for words whose lives do not overlap):
#     X + 2 n + groups + 1 + 5 T + w (n + 8 rows_out) + C(w) + Rh(w) + V(w)
#     - H, the sorted result's host block (names T, values 4 T, written whole by the LAST stage), first holds the
#       row order's counters (dead before the first gather), then the gene-major scores, p-values and log fold
#       changes the blocks write (3 T, read only by the transposes and the p-value sort) and in its last 2 T the
#       merge cursors when c w <= 2 T (C(w) = 0; else c w work words). Rh(w) = 0 when R <= 5 T, else the counters
#       lie in G when R <= n w, else R own words.
#     - The eight result work blocks (the rank keys 2 T, six of T, the BH parts P) are laid first-fit over words
#       nothing reads after the last gather: X's own input words (dense X; CSR data, indices, indptr), then the
#       block region (G, statistics, rank sums, the cursors); V(w) is what is left, as own work words.
#     - w is the widest of a few candidate widths (`_marker_width`) whose words are at most OLD; when none is,
#       the candidate with the fewest words. A sizes-only rule: every n, d and group count takes the same formula.
#   Writing X's input words changes nothing a caller sees: inputs are copied into the arena (host words, or a
#   device copy from a resident slot, x_prep/arena_io.mojo `upload_ranges`) and input ranges never come back.


def _x_words(x: SpInput) -> Int:
    return 2 * x.nnz + x.n + 1 if x.csr else x.n * x.d


def _x_caps(x: SpInput) -> List[Int]:
    """The sizes of X's input ranges, in the order the result blocks are laid over them."""
    if x.csr:
        var caps: List[Int] = [x.nnz, x.nnz, x.n + 1]
        return caps^
    var dense: List[Int] = [x.n * x.d]
    return dense^


def _piece_sizes(total: Int, part_words: Int) -> List[Int]:
    """The result work blocks in their laying order: keys (2 T), sc, pv, lf, adj, srt, q (T each), part (P)."""
    var sizes: List[Int] = [2 * total, total, total, total, total, total, total, part_words]
    return sizes^


def _first_fit(sizes: List[Int], caps: List[Int]) -> List[Int]:
    """Each block's region (first that still holds it, in order), or -1."""
    var left = caps.copy()
    var slot_of = List[Int](length=len(sizes), fill=-1)
    for i in range(len(sizes)):  # small-loop(pieces: the eight result work blocks)
        for j in range(len(left)):  # small-loop(regions: X's input ranges and the block region)
            if sizes[i] > 0 and sizes[i] <= left[j]:
                slot_of[i] = j
                left[j] -= sizes[i]
                break
    return slot_of^


def _cur_at_h(cur_gene: Int, w: Int, d: Int, total: Int) -> Int:
    """Where in H the merge cursors lie, or -1 (own words): H's last 2 T (free while the blocks run), or with one
    block (w >= d) all of H (the one block's rank sums finish before its scores write the gene-major blocks;
    the score stage reads no cursor)."""
    var words = max(cur_gene * w, 1)
    if words <= 2 * total:
        return 3 * total
    if w >= d and words <= 5 * total:
        return 0
    return -1


def _block_words(n: Int, ko: Int, cur_gene: Int, w: Int, d: Int, total: Int) -> Int:
    """G, the statistics and the rank sums (and the cursors when H does not hold them): one contiguous region."""
    return w * (n + 8 * ko) + (0 if _cur_at_h(cur_gene, w, d, total) >= 0 else max(cur_gene * w, 1))


def _marker_words(n: Int, ko: Int, cur_gene: Int, w: Int, total: Int, part_words: Int, x: SpInput, rs: Int,
                  fixed: Int) -> Int:
    """The arena words of width w (MEMORY, above)."""
    var blockw = _block_words(n, ko, cur_gene, w, x.d, total)
    var caps = _x_caps(x)
    caps.append(blockw)
    var sizes = _piece_sizes(total, part_words)
    var slot_of = _first_fit(sizes, caps)
    var over = 0
    for i in range(len(sizes)):  # small-loop(pieces: the eight result work blocks)
        if slot_of[i] < 0:
            over += sizes[i]
    var rsw = 0 if rs <= 5 * total or rs <= n * w else rs
    return fixed + 5 * total + blockw + over + rsw


def _ceil_div(a: Int, b: Int) -> Int:
    return (a + b - 1) // b if a > 0 else 0


def _marker_width(n: Int, d: Int, groups: Int, ko: Int, cur_gene: Int, total: Int, part_words: Int, x: SpInput,
                  rs: Int, fixed: Int, before: Int) -> Int:
    """Genes per block (MEMORY, above): the widest candidate whose words are at most OLD, else the candidate with
    the fewest words (the wider on a tie). Candidates: w0; the widths the OLD bound allows with and without the
    cursors in H; and, for the result blocks X's input ranges do not hold, the narrowest widths whose block
    region holds each prefix of them. All in [1, w0]."""
    var w0 = sp_chunk_width(n, d)
    var old = before + max(_x_words(x) + 2 * n + groups + 1 + w0 * (n + 11 * ko + cur_gene), 16 * total)
    var room = old - fixed - 5 * total
    var cands: List[Int] = [w0, room // (n + 8 * ko), room // (n + 8 * ko + cur_gene)]
    var sizes = _piece_sizes(total, part_words)
    var slot_of = _first_fit(sizes, _x_caps(x))
    var need = 0
    for i in range(len(sizes)):  # small-loop(pieces: the eight result work blocks)
        if slot_of[i] < 0:
            need += sizes[i]
            cands.append(_ceil_div(need, n + 8 * ko))
            cands.append(_ceil_div(need, n + 8 * ko + cur_gene))
    var best_ok = 0
    var best = 0
    var best_words = 0
    for i in range(len(cands)):  # small-loop(candidates: at most nineteen widths)
        var w = max(1, min(w0, cands[i]))
        var words = _marker_words(n, ko, cur_gene, w, total, part_words, x, rs, fixed)
        if words <= old and w > best_ok:
            best_ok = w
        if best == 0 or words < best_words or (words == best_words and w > best):
            best = w
            best_words = words
    return best_ok if best_ok > 0 else best


def marker_stage(mut prog: EncProgram, r: MarkerRun) -> MarkerPlan:
    """X, the codes and the row order once (as `gene_blocks_begin`); per block of genes (a memory bound) the
    gather and the test's stages over the one reused device block, each block's scores written into the whole
    gene-major result where it lies; then the stages over the whole result. Only the sorted result is host words.
    Where each block of words lies: MEMORY, above."""
    var x = r.x.copy()
    var n = x.n
    var d = x.d
    var k = r.groups
    var ko = marker_rows_out(k, r.reference)
    var total = ko * d
    var wilcoxon = r.method == MARKER_WILCOXON
    var rest = r.reference < 0
    var cur_gene = (2 * k if rest else 4 * ko) if wilcoxon else 0
    var part_words = ko * rg_bh_blocks(d)
    var before = prog.host + prog.scratch_size
    # X, START, PERM and the codes: the words every width holds
    var fixed = before + _x_words(x) + (k + 1) + 2 * n
    var rs = row_order_scratch_words(n, k)
    var width = _marker_width(n, d, k, ko, cur_gene, total, part_words, x, rs, fixed, before)
    # H: names (T) then values (4 T), the program's only host output words, written whole by the last stage
    var h = prog.alloc(5 * total)
    # lane sc-cyto-2: the pts host words, only when asked (2 K d: a K x d block per output, beside H)
    var pts = prog.alloc(2 * k * d) if r.pts else -1
    var start = prog.work(k + 1)
    var perm = prog.work(n)
    var at = sp_input(prog, x)
    var g = prog.work(n * width)
    var stats = prog.work(4 * ko * width)
    var r2t = prog.work(4 * ko * width)
    var cur_h = _cur_at_h(cur_gene, width, d, total)
    var cur_in_h = cur_h >= 0
    var cur = h + cur_h if cur_in_h else prog.work(max(cur_gene * width, 1))
    # the row order's counters: in H (nothing else is there yet), else in G (written first by the first gather)
    var scr = h if rs <= 5 * total else (g if rs <= n * width else prog.work(rs))
    row_order_stage_at(prog, n, r.codes, k, start, perm, scr)
    var blk = GeneBlocks(x.copy(), at.copy(), k, start, perm, g, width)
    var flags = (RG_WILCOXON if wilcoxon else 0) + (RG_TIE_CORRECT if r.tie_correct else 0)
    # lane sc-cyto-1: the score kind, chosen once per call (outside the gene-block loop)
    var score_op = SC_SCORE_OV if r.method == MARKER_T_TEST_OV else SC_SCORE
    # the whole gene-major result of the blocks in H: scores, p-values, log fold changes (d x rows_out words each)
    var sg = h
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
                               cur, r2t, 1 if r.tie_correct else 0)
        prep_program_stage(prog.program, score_op, ko * dc, stats, start, k, dc, r.reference, flags, r2t, n, sg, c0,
                           d)
        if r.pts:
            prep_program_stage(prog.program, SC_PTS, k * dc, g, n, k, dc, start, pts, c0, d)
        c0 += dc
    # THE RESULT STAGES' WORK WORDS (MEMORY, above): after the last gather nothing reads X, G, the block
    # statistics, the rank sums or the merge cursors, and the stages below write every word they read. The eight
    # result work blocks are laid first-fit over X's input ranges, then the block region (its blocks lie one after
    # another unless the scratch span ran out and one fell back to arena words: then G alone), else own words.
    var region_at = List[Int]()
    if x.csr:
        region_at = [at.values, at.indices, at.indptr]
    else:
        region_at = [at.values]
    var region_cap = _x_caps(x)
    var in_a_row = (stats == g + n * width and r2t == stats + 4 * ko * width
                    and (cur_in_h or cur == r2t + 4 * ko * width))
    region_at.append(g)
    region_cap.append(_block_words(n, ko, cur_gene, width, d, total) if in_a_row else n * width)
    var sizes = _piece_sizes(total, part_words)
    var slot_of = _first_fit(sizes, region_cap)
    var used = List[Int](length=len(region_cap), fill=0)
    var placed = List[Int](length=len(sizes), fill=0)
    for i in range(len(sizes)):  # small-loop(pieces: the eight result work blocks)
        var j = slot_of[i]
        if j >= 0:
            placed[i] = region_at[j] + used[j]
            used[j] += sizes[i]
        else:
            placed[i] = prog.work(sizes[i])
    var keys = placed[0]
    var sc = placed[1]
    var pv = placed[2]
    var lf = placed[3]
    var adj = placed[4]
    var srt = placed[5]
    var q = placed[6]
    var part = placed[7]
    var bh_blocks = rg_bh_blocks(d)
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
    # the last stage writes H whole (the gene-major blocks and the cursors that lay there are read no more)
    var names = h
    var values = h + total
    # lane sc-cyto-2: the key kind chosen once per call
    prep_program_stage(prog.program, SC_RANK_KEYS_ABS if r.rankby_abs else SC_RANK_KEYS, total, sc, keys, d)
    prep_program_stage(prog.program, SC_RANK_SORT, ko * sp_rank_chunks(d), keys, d)
    prep_program_stage(prog.program, SC_RANK_GATHER, total, keys, d, sc, pv, adj, lf, names, values, total)
    return MarkerPlan(names, values, pts)
