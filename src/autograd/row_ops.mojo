# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Row bodies of the softmax family and the AUC sort's in-block stages (lane
# ag-pass6-rows, pass-6 ideas C and I), shared by HostExec and DeviceExec.
#
# IDEA C, ROW_COOP (the IDENTICAL route; the one-chain rows stay for FAST).
# Softmax, log-softmax, their VJP, the cross-entropy
# row loss and VJP and the fused mean-SCE VJP were one thread per row, a
# serial chain over the columns of software exponentials (~100 dependent
# operations each): 512 x 256 softmax 105 / 248 us NV / AMD, CE 512 x 256
# 48.8 / 127.5 (opbench, pass-6 ideas section 1 C). Under ROW_COOP every
# row sum is the fold32 order (core/fold32.mojo): slot j adds columns
# j, j + 32, j + 64, ... ascending from +0.0, then `tree32`. The device runs
# a row on one 32-lane coop cell (sequence/coop.mojo coop_row_*: lane j
# owns slot j, `coop_rw_total` is tree32); the host column and the device's
# one-thread rows (fewer than 32 columns, exec_device's coop rule) run the
# same 32 slots serially here. BIT VERSION for the sums (every column moves
# together: host, Metal, NVIDIA, AMD); the exponentials, the division, the
# max and the argmax are elementwise or order-free, so their words are the
# serial row's. The max is the serial `>` scan's (the first maximum; a NaN
# in column 0 sticks, a later NaN is skipped); the coop cell reproduces it
# exactly with (value, index) partials (`row_lane_takes`, `row_best_takes`).
# Gated on IDENTICAL like SEQ_LN_COOP: an Apple FAST build keeps today's
# rows until a FAST A/B decides.
#
# IDEA I, the AUC block sort (the only route; identical: same network,
# same pairs, same stage order as one launch per stage). roc_auc ran one
# OP_LS_BITONIC launch per (k, j) stage: 53 / 86 / 145 launches at n 512 /
# 4096 / 65536, all at the launch floor (205 / 318 / 565 us NV, 192 / 361 /
# 714 AMD). OP_ROW_BITONIC_BLOCK runs every stage whose partner distance is
# below ROW_SORT_BLOCK inside one block of ROW_SORT_BLOCK elements: one
# launch for all merge sizes k <= ROW_SORT_BLOCK, then per larger k one
# OP_LS_BITONIC launch per stage with j >= ROW_SORT_BLOCK and one block
# launch for its stages j < ROW_SORT_BLOCK. Launches at 65536 rows: 136 ->
# 1 + 21 + 6 = 28; at 4096: 78 -> 6; at 512: 45 -> 1. A stage's pairs are
# disjoint and a pair (i, i + j) with j < ROW_SORT_BLOCK stays inside its
# aligned block, so running the block's stages behind barriers is the same
# as launch boundaries: the same compare-exchanges on the same values.
#
# Each body reads and writes only the slots in its docstring and loads
# through branches, never through a pointer select (Metal rule,
# autograd/ops.mojo _ld_right). Every function a kernel reaches is
# @always_inline.
from std.math import nan
from sequence.ops import Args, FP, ld, st, add, sub, mul
from core.fold32 import FOLD_L, tree32
from core.lse_line import (
    lse_exp, lse_div, lse_line_max, lse_line_expsum, lse_softmax_from_max, lse_log_softmax_from_max,
    lse_line_best, lse_load, lse_log_total, lse_rest_at,
)
from checks.numerics import (
    GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL, ftz, identical_div, identical_exp,
)

# TOMBSTONE: MOJOLEARN_IDN_ROW_COOP_OFF (old path, no A/B recorded) deleted 2026-11-15 by
# lane/expdel2-24-neural; code recoverable at 5d81d356e0. ROW_COOP stays the IDENTICAL-mode alias.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ROW_COOP_OFF.patch
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (umbrella old-path switch) term removed here 2026-11-15 by lane/expdel2-24-neural;
# code recoverable at 0bbf0a6c7e. Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-24-neural.patch
from autograd.neural_fast_nvamd import NF_ROW_COOP  # lane fast-2-neural: the NVIDIA/AMD `fast` set takes this route too
comptime ROW_COOP = (GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL or NF_ROW_COOP)
# TOMBSTONE: MOJOLEARN_IDN_AUC_BLOCK_SORT_OFF (old path, no A/B recorded) deleted 2026-11-15 by
# lane/expdel2-24-neural; code recoverable at fe0b691d9b. The block sort is the only route (autograd/metrics.mojo).
# Restore: git apply experiments/removed/MOJOLEARN_IDN_AUC_BLOCK_SORT_OFF.patch

#: slots of a row fold (the coop cell's lanes; sequence/coop.mojo asserts
#: COOP_W == ROW_L)
comptime ROW_L = FOLD_L

# Pass-6 rows family, 2200.. (sequence/dispatch.mojo asserts it free).
comptime OP_ROW_BITONIC_BLOCK = 2200
comptime OP_ROW_FIRST = OP_ROW_BITONIC_BLOCK
comptime OP_ROW_LAST = OP_ROW_BITONIC_BLOCK

#: elements of one in-block sort: two arrays of 1024 floats are 8 KB of
#: threadgroup memory and ROW_SORT_BLOCK / 2 = 512 threads, inside every
#: vendor's block limits (Metal and AMD 1024 threads, 32 KB+ of shared
#: memory); a hardware bound, not a data size.
comptime ROW_SORT_BLOCK = 1024

#: label value of a padding slot in the AUC sort (real labels are 0 or 1);
#: autograd/loss_ops.mojo AUC_PAD is this value
comptime ROW_SORT_PAD = Float32(2)


# TOMBSTONE-NOTE (lane w530-t5, 2026-12-20): row_exp, row_first_max, row_lane_takes, row_best_takes and row_expsum32
# moved to core/lse_line.mojo (lse_exp, lse_line_max, lse_lane_takes, lse_best_takes, lse_line_expsum): the one body of
# log-sum-exp and softmax that the public special.logsumexp / softmax / log_softmax and every estimator's row share. The
# statements are the same, so the tape's words do not move. Code recoverable at 5027208c0e.


@always_inline
def row_div(a: Float32, b: Float32) -> Float32:
    return ftz(identical_div(a, b))


@always_inline
def row_softmax_fwd(t: Int, a: Args):
    """OP_AG_SOFTMAX_FWD under ROW_COOP: p0 x, p1 y, i0 = 1 for log-softmax,
    i1 cols. Thread t = row t, core/lse_line.mojo's line (stride 1): softmax
    parks each exponential in p1 (its own row) and reads it back for the
    division; p1 must not overlap p0."""
    var cols = a.i1
    var base = t * cols
    var best = lse_line_best(a.p0, base, 1, cols)
    var m = lse_load(a.p0, base, 1, best)
    if a.i0 == 0:
        lse_softmax_from_max(a.p0, a.p1, base, 1, cols, m)
    else:
        lse_log_softmax_from_max(a.p0, a.p1, base, 1, cols, m, lse_rest_at(m, best))


@always_inline
def row_softmax_vjp_term(a: Args, i: Int) -> Float32:
    """The dot product's term of element i: g, times y for softmax."""
    var g = ld(a.p1, i)
    if a.i0 == 0:
        g = mul(g, ld(a.p0, i))
    return g


@always_inline
def row_softmax_vjp_out(a: Args, i: Int, total: Float32):
    if a.i0 == 0:
        st(a.p2, i, mul(ld(a.p0, i), sub(ld(a.p1, i), total)))
    else:
        st(a.p2, i, sub(ld(a.p1, i), mul(ftz(identical_exp(ld(a.p0, i))), total)))


@always_inline
def row_softmax_vjp(t: Int, a: Args):
    """OP_AG_SOFTMAX_VJP under ROW_COOP: p0 forward output y, p1 upstream, p2
    destination, i0 = 1 for log-softmax, i1 cols. Thread t = row t; the row's
    dot product in the fold32 order."""
    var cols = a.i1
    var base = t * cols
    var s = Array[Float32, ROW_L](fill=Float32(0.0))
    var k = 0
    while k < cols:
        var n = min(ROW_L, cols - k)
        for j in range(n):
            s[j] = add(s[j], row_softmax_vjp_term(a, base + k + j))
        k += ROW_L
    var total = tree32(s)
    for c in range(cols):
        row_softmax_vjp_out(a, base + c, total)


@always_inline
def ce_code_flag(a: Args):
    """A row of OP_LS_CE_FWD met a code that is not a whole class in [0, i1): with i2 = 1 (a session's call, the
    deferred code check of autograd/ops_api.mojo) the session's code flag word p3[0] becomes 1, read with the
    session's next read-back, which then names the code and its position. Stored only from a refused row (every
    such row stores the same 1), so a call without a bad code pays nothing; other callers leave i2 = 0."""
    if a.i2 != 0:
        a.p3.unsafe_store(0, Float32(1))


@always_inline
def row_ce_fwd(t: Int, a: Args):
    """OP_LS_CE_FWD under ROW_COOP: p0 logits (rows x i1), p1 codes, p2 row
    loss = log(sum exp(z - m)) - (z_y - m). A code that is not a whole class in [0, i1) gives NaN (and
    ce_code_flag)."""
    var cols = a.i1
    var base = t * cols
    var code = ld(a.p1, t)
    var y = Int(code)
    if y < 0 or y >= cols or Float32(y) != code:
        a.p2.unsafe_store(t, nan[DType.float32]())
        ce_code_flag(a)
        return
    st(a.p2, t, row_ce_term(a, base, cols, y))


@always_inline
def row_ce_term(a: Args, base: Int, cols: Int, y: Int) -> Float32:
    """THE ONE BODY of a class code's softmax cross-entropy term, log(sum exp(z - m)) - (z_y - m) over the row of
    logits p0[base, base + cols) (y a class in [0, cols)): row_ce_fwd's and row_ce_kept_fwd's row on one thread. The
    logarithm is the log-softmax's own (core/lse_line.mojo `lse_log_total`), so a loss near 0 keeps its digits."""
    var best = lse_line_best(a.p0, base, 1, cols)
    var m = lse_load(a.p0, base, 1, best)
    var at = lse_rest_at(m, best)
    var ls = lse_log_total(lse_line_expsum(a.p0, base, 1, cols, m, at), at)
    return sub(ls, sub(ld(a.p0, base + y), m))


# ---------------------------------------------------------------- the class-code loss with torch's options
# (lane w601a, 2026-12-22). torch.nn.functional.cross_entropy over class codes with ignore_index and a per-class
# weight, as ONE fused row launch, ONE fold and one one-word step (Tape.cross_entropy_classes):
#   row t kept (code y a class):   p2[t] = w[y] * term_t,  p2[rows + t] = w[y]      (w[y] = 1 with no weight)
#   row t ignored (code = ignore): p2[t] = +0.0,           p2[rows + t] = +0.0
#   any other code:                p2[t] = NaN, p2[rows + t] = NaN and the session's code flag (the deferred check)
# The ignore test sits inside the branch a code outside [0, cols) already takes, so a kept row pays nothing for it
# (an ignore_index inside [0, cols) is served by the general class loss, autograd/ops_api.mojo). The weight half is
# the mean's denominator, folded in the same launches as the losses (a (2, rows) fold along the columns).
# Slots: p0 logits (rows x i1), p1 codes (float values), p2 the 2 x rows terms, p3 / i2 the code flag
# (ce_code_flag), p4 the class weights (WEIGHTED), i3 ignore_index, i4 = 1 when ignore_index is given, i5 rows.

from std.memory import bitcast

#: the one quiet NaN word (core/nan_canon.mojo NAN_CANON_BITS; autograd/nn_losses3_ops.mojo writes the same constant):
#: a gradient row of kept targets whose weights sum to 0 is this word, never a computed 0 / 0
comptime CE_KEPT_NAN_BITS: UInt32 = 0x7FC00000


@always_inline
def ce_kept_ignored(a: Args, code: Float32) -> Bool:
    """A code outside the classes that equals ignore_index (i3, given when i4 = 1)."""
    return a.i4 != 0 and code == Float32(a.i3)


@always_inline
def row_ce_kept_fwd[WEIGHTED: Bool](t: Int, a: Args):
    """OP_LS_CE_KEPT_FWD / OP_LS_CE_KEPT_WFWD on one thread a row (the slots above)."""
    var cols = a.i1
    var rows = a.i5
    var base = t * cols
    var code = ld(a.p1, t)
    var y = Int(code)
    if y < 0 or y >= cols or Float32(y) != code:
        if ce_kept_ignored(a, code):
            a.p2.unsafe_store(t, Float32(0))
            a.p2.unsafe_store(rows + t, Float32(0))
            return
        a.p2.unsafe_store(t, nan[DType.float32]())
        a.p2.unsafe_store(rows + t, nan[DType.float32]())
        ce_code_flag(a)
        return
    var term = row_ce_term(a, base, cols, y)
    comptime if WEIGHTED:
        var w = ld(a.p4, y)
        st(a.p2, t, mul(term, w))
        st(a.p2, rows + t, w)
    else:
        st(a.p2, t, term)
        a.p2.unsafe_store(rows + t, Float32(1))


@always_inline
def ce_kept_row_scale[WEIGHTED: Bool](a: Args, t: Int, y: Int) -> Float32:
    """The scale g of a KEPT row's (softmax - onehot) * g: p2 the upstream (i7 = 0 one word a row, reduction
    'none'; 1 the scalar, 'sum'; 2 the scalar times p5[0], the mean's 1 / (kept weight sum)), times w[y] (WEIGHTED,
    p4). The mean's word is the quiet NaN when the kept weights sum to 0 (the caller stores that row as NaN)."""
    var g = ld(a.p2, t if a.i7 == 0 else 0)
    if a.i7 == 2:
        g = mul(g, a.p5.unsafe_load(0))
    comptime if WEIGHTED:
        g = mul(g, ld(a.p4, y))
    return g


@always_inline
def ce_kept_zero_weight(a: Args) -> Bool:
    """The mean of kept targets whose weights sum to 0: its 1 / (weight sum) word is the quiet NaN (OP_LS_CE_KEPT_MEAN)."""
    if a.i7 != 2:
        return False
    var inv = a.p5.unsafe_load(0)
    return inv != inv


@always_inline
def row_ce_kept_grad[WEIGHTED: Bool](t: Int, a: Args):
    """OP_LS_CE_KEPT_VJP / OP_LS_CE_KEPT_WVJP on one thread a row: p0 logits, p1 codes, p2 upstream, p3 the logits'
    gradient (rows x i1), p4 class weights, p5 the mean's word, i1 cols, i7 the upstream's form
    (ce_kept_row_scale). An ignored row (any code that is not a class: the forward refused the others) is +0.0, a
    kept row (softmax - onehot) * g (row_ce_grad, the one body), or the quiet NaN word when the kept weights of a
    mean sum to 0 (torch: -w[y] / 0)."""
    var cols = a.i1
    var base = t * cols
    var code = ld(a.p1, t)
    var y = Int(code)
    if y < 0 or y >= cols or Float32(y) != code:
        for c in range(cols):
            a.p3.unsafe_store(base + c, Float32(0))
        return
    if ce_kept_zero_weight(a):
        for c in range(cols):
            a.p3.unsafe_store(base + c, bitcast[DType.float32](CE_KEPT_NAN_BITS))
        return
    row_ce_grad(t, a, ce_kept_row_scale[WEIGHTED](a, t, y))


@always_inline
def op_ce_kept_mean(t: Int, a: Args):
    """OP_LS_CE_KEPT_MEAN, one thread: p0 the fold's two words [sum of the kept terms, sum of the kept weights], p1
    the loss word = sum * (1 / weight sum), p2 the word 1 / weight sum the backward scales by. A weight sum of 0
    (every target ignored, or kept targets of weight 0) gives the quiet NaN word in both (torch's mean over no
    weight; the backward then writes +0.0 on ignored rows and NaN on kept ones), written as a constant. With no
    weight and no ignored target the sum of the kept weights is the row count exactly, and the loss is the word
    the unweighted mean made: the same fold and the same factor identical_div(1, rows)."""
    var wsum = a.p0.unsafe_load(1)
    if wsum == Float32(0):
        var nan_word = bitcast[DType.float32](CE_KEPT_NAN_BITS)
        a.p1.unsafe_store(0, nan_word)
        a.p2.unsafe_store(0, nan_word)
        return
    var inv = identical_div(Float32(1), wsum)
    a.p2.unsafe_store(0, inv)
    st(a.p1, 0, mul(ld(a.p0, 0), inv))


@always_inline
def row_ce_grad(t: Int, a: Args, g: Float32):
    """Row t of (softmax - onehot) * g into p3: p0 logits (rows x i1), p1
    codes. The cross-entropy VJP's and the fused SCE VJP's row."""
    var cols = a.i1
    var base = t * cols
    var y = Int(ld(a.p1, t))
    var m = lse_line_max(a.p0, base, 1, cols)
    var s = lse_line_expsum(a.p0, base, 1, cols, m)
    for c in range(cols):
        var p = lse_div(lse_exp(ld(a.p0, base + c), m), s)
        if c == y:
            p = sub(p, Float32(1))
        st(a.p3, base + c, mul(p, g))


@always_inline
def row_sort_after(ka: Float32, la: Float32, kb: Float32, lb: Float32) -> Bool:
    """(ka, la) sorts after (kb, lb): padding last, then by score."""
    if la == ROW_SORT_PAD:
        return lb != ROW_SORT_PAD
    if lb == ROW_SORT_PAD:
        return False
    return ka > kb


@always_inline
def row_bitonic_exchange(keys: FP, labels: FP, i: Int, j: Int, k: Int):
    """The compare-exchange of pair (i, i + j) at merge size k: ascending
    when i & k == 0 (op_ls_bitonic's body)."""
    var l = i + j
    var ka = ld(keys, i)
    var la = ld(labels, i)
    var kb = ld(keys, l)
    var lb = ld(labels, l)
    var swap: Bool
    if (i & k) == 0:
        swap = row_sort_after(ka, la, kb, lb)
    else:
        swap = row_sort_after(kb, lb, ka, la)
    if swap:
        st(keys, i, kb)
        st(labels, i, lb)
        st(keys, l, ka)
        st(labels, l, la)


@always_inline
def op_row_bitonic_block(t: Int, a: Args):
    """The in-block stages of the AUC sort, block t: p0 keys, p1 labels
    (exchanged together), i0 the first merge size, i1 the last (powers of
    two, i0 <= i1), i2 the block's elements B (a power of two, at most
    ROW_SORT_BLOCK, B <= the padded length). For k = i0, 2 i0, ..., i1 the
    stages j = min(k, B) / 2, ..., 1 over every pair of elements
    [t B, (t + 1) B), in the network's order. Global thread T = t B / 2 + q
    of a stage owns i = 2 j (T // j) + T % j = t B + 2 j (q // j) + q % j,
    since j divides B / 2. The device runs this block in one threadgroup
    (autograd/row_sort.mojo), the same exchanges behind barriers."""
    var B = a.i2
    var lo = t * B
    var k = a.i0
    while k <= a.i1:
        var j = min(k, B) // 2
        while j > 0:
            for q in range(B // 2):
                row_bitonic_exchange(a.p0, a.p1, lo + 2 * j * (q // j) + q % j, j, k)
            j //= 2
        k *= 2


@always_inline
def apply_rows[OP: Int](t: Int, a: Args):
    comptime if OP == OP_ROW_BITONIC_BLOCK:
        op_row_bitonic_block(t, a)
