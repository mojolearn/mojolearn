# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ONE BODY OF LOG-SUM-EXP, SOFTMAX, LOG-SOFTMAX AND LOGADDEXP (lane w530-t5, 2026-12-20; AGENTS.md "One body per
operation", "What we compute and is useful, we expose").

Every form of these operations calls the statements here: the public functions `special.logsumexp`,
`special.softmax` and `special.log_softmax` (core/lse_fn_entry.mojo: its host tasks and its device kernels), the
Session's `logsumexp` / `softmax` / `log_softmax` and the cross-entropy rows (autograd/session_ops_extra_ops.mojo,
autograd/row_ops.mojo, the device's 32-lane coop cells of sequence/coop.mojo), the attention, special-sampler and tape
softmax rows (autograd/nn_attention_ops.mojo, nn_qkv_ops.mojo, special_ops.mojo, autograd/ops.mojo, sequence/ops.mojo),
the NearestCentroid / neighbours probability rows (x_neighbors/items.mojo), the classifier probability rows
(x_prep/prims.mojo), the CNN cross-entropy row (x_cnn/ops.mojo), the GaussianMixture E-step on the device, the host and
its check oracle (mixture/), the CTC normaliser and its pair fold (autograd/nn_ctc_ops.mojo), the NUTS tree weights
(bayes/common.mojo), and the KernelDensity row kernels' terms (kde/: their chunk loops stay, see below). Each caller
keeps its own loop, launch and buffers and calls these bodies; none carries its own copy of the math.

A LINE. Every body works on one line of a float32 array: element k (0 <= k < n) is the word at base + k * stride. A
row of a row-major matrix is stride 1; a column, or the line of any axis of an n-dimensional array, is stride = the
product of the later extents. Loads are flushed (`ftz`), as the tape's `ld`.

THE ORDER (the fold32 order of core/fold32.mojo; the IDENTICAL route of the tape's rows since 2026-11-15, now the
only order). The maximum is the serial `>` scan from element 0: the first maximum wins, a NaN at element 0 sticks and a
later NaN never replaces (`lse_line_max`); its parallel form is 32 slot partials (`lse_slot_max`: slot j scans
elements j, j + 32, ... with `lse_lane_takes`) combined with `lse_best_takes`, a total order on positions, so any tree
of those choices returns the serial scan's element. Every sum is 32 slots: slot j adds the terms of elements
j, j + 32, j + 64, ... ascending from +0.0 (`lse_slot_sum`), then `tree32` (the serial forms leave out its +0.0 operands, which
changes no word: `lse_tree`). The host column, the 32-lane device cell
(one lane per slot) and the public function's slot kernels (one thread per slot) all compute exactly these slots and
this tree, so every vendor and the CPU column give the same words. Bits change against the serial ascending sum that
core/row_cells.mojo `softmax_row_from_max_f32`, the GMM E-step, the CTC pairwise fold and x_neighbors' rows used before
(every column together).

LOG-SUM-EXP of a line: m the maximum, total = sum_k exp(x_k - m) (at least 1 for a finite m without NaN: the maximum's
own term is exp(0)), result = m + log(total) (`lse_finish`). WITH WEIGHTS b (SciPy's `b`): an element of weight 0 adds
nothing even when it is infinite or NaN (SciPy's rule: its value is taken as -inf, for the maximum too); total =
sum_k b_k exp(x_k - m) may be negative or zero: the result is m + log(|total|) with the sign of total (+1, 0 with
result -inf, -1; NaN for a NaN total). AN INFINITE MAXIMUM (`lse_settle_*`): the line's first NaN when it holds one
(sign NaN); m = -inf: -inf, sign 0; m = +inf: +inf with the sign of the weights at the +inf elements (+1 without
weights), NaN when they have both signs (+inf - inf). The Session's rule since 2026-11-25, extended to weights. A
WEIGHTED line whose result is infinite is NaN when the plain sum sum_k b_k exp(x_k) holds a NaN product (a weight of 0
at +inf or NaN, an infinite weight at -inf, a NaN weight: `lse_settle_products`), as SciPy, which falls back to that
plain sum wherever its shifted result is not finite. The sign of an unweighted line is +1, 0 for -inf, NaN for NaN.

SOFTMAX: y_k = exp(x_k - m) / total, each exponential once (parked in y, read back for the division). LOG-SOFTMAX:
y_k = (x_k - m) - log(total). The shift m is the caller's: the tape and the estimators pass the line's maximum; SciPy's
`log_softmax` shifts by 0 where the maximum is not finite (core/lse_fn_entry.mojo passes that). LOGADDEXP (`lse_pair`):
log(exp(a) + exp(b)) = max + log1p(exp(min - max)), -inf the identity: the binary form a streaming fold uses (the NUTS
tree's weights, the CTC recursion's transitions).

THE KDE ROW KERNELS keep their own loops and fold orders (kde/impl/neighbors/kernel_density.mojo: the chunked, tiled
and fused forms reproduce `kde_lse_serial_sum_kernel`'s serial ascending order, which their DEVIATION 2625 notes
define; changing that order is the KDE family's own A/B, not this body's): they call `lse_exp` for every term and
`lse_finish` for the result, so the term and the finish are this body's words. So does cuML's multinomial loss kernel
(glm/impl/qn/glm_softmax.mojo: serial ascending, its gradient exp(eta - lse), a fused loss and gradient per row).

THE LANGUAGE-MODEL ROWS KEEP THEIR OWN MATH (AGENTS.md "One body per operation", the fused-kernel exception): the
chunked heads (training/chunked_lm_head_v2.mojo and its host twin, chunked_lm_head_panel_math.mojo) carry one row's
maximum and denominator across vocabulary panels (leaves of LMHEAD_GP_LEAF ids under a balanced tree, one device
thread a leaf: the profile that won its A/B, 33,017 -> 284.5 ms), and keep the target's shifted logit from the same
pass; the host's vector rows (training/loss_host_rows.mojo, byte_lm_host_kernels.mojo) compute the exponentials a
lane at a time and fold the denominator as the pinned GEMM's leaf-and-tree chain over the vocabulary, the order of
the loss contract their device rows make. The checks of training/checks/ compare each pair of columns word for word.

`@always_inline` bodies only: no launch, no allocation, no state, so they inline into every caller on every column. A
second binary that compiles this file holds nothing.
"""
from std.memory import bitcast
from checks.numerics import ftz, identical_div, identical_exp, identical_log, identical_log1p, identical_mul
from core.fold32 import FOLD_L

#: The slots of every sum and of the parallel maximum: the fold32 slots (a device cell's lanes, the public function's
#: threads per line).
comptime LSE_SLOTS = FOLD_L


@always_inline
def lse_neg_inf() -> Float32:
    """-inf, log(0)."""
    return bitcast[DType.float32](UInt32(0xFF800000))


@always_inline
def lse_pos_inf() -> Float32:
    return bitcast[DType.float32](UInt32(0x7F800000))


@always_inline
def lse_is_infinite(m: Float32) -> Bool:
    return m == lse_pos_inf() or m == lse_neg_inf()


@always_inline
def lse_exp(x: Float32, m: Float32) -> Float32:
    """exp(x - m), flushed: the term of every sum of this module (and of the KDE folds)."""
    return ftz(identical_exp(ftz(x - m)))


@always_inline
def lse_finish(m: Float32, total: Float32) -> Float32:
    """m + log(total), flushed: the log-sum-exp of a line from its shift and its shifted sum."""
    return ftz(m + ftz(identical_log(total)))


@always_inline
def lse_div(e: Float32, total: Float32) -> Float32:
    """A softmax output: the parked exponential over the line's sum."""
    return ftz(identical_div(e, total))


@always_inline
def lse_pair(a: Float32, b: Float32) -> Float32:
    """log(exp(a) + exp(b)) as max + log1p(exp(min - max)); -inf is the identity (a weight of zero). With a == b the
    result is a + log1p(1). (numpy.logaddexp; the form of bayes/common.mojo `lse` and the CTC recursion's
    `ctc_lse2` before 2026-12-20, which gave these words.)"""
    if a == lse_neg_inf():
        return b
    if b == lse_neg_inf():
        return a
    var hi = a if a >= b else b
    var lo = b if a >= b else a
    return ftz(hi + ftz(identical_log1p(ftz(identical_exp(ftz(lo - hi))))))


@always_inline
def lse_load[o: MutOrigin, //](x: MutPointer[Float32, o], base: Int, stride: Int, k: Int) -> Float32:
    """Element k of the line, flushed."""
    return ftz(x.unsafe_load(base + k * stride))


@always_inline
def lse_value[xo: MutOrigin, bo: MutOrigin, //, WEIGHTED: Bool](
    x: MutPointer[Float32, xo], b: MutPointer[Float32, bo], base: Int, stride: Int, k: Int,
) -> Float32:
    """Element k as the maximum sees it: -inf where its weight is 0 (WEIGHTED; b is read at the same position)."""
    comptime if WEIGHTED:
        if ftz(b.unsafe_load(base + k * stride)) == Float32(0.0):
            return lse_neg_inf()
    return lse_load(x, base, stride, k)


@always_inline
def lse_lane_takes(m: Float32, i: Int, v: Float32, c: Int) -> Bool:
    """A slot's scan step: does element c (value v) replace the slot's candidate (m, i)? i < 0 is no candidate yet.
    Element 0 is always taken (it starts the serial scan, NaN or not); another element starts a candidate only when it
    is not NaN, then replaces by `>`."""
    if i < 0:
        return c == 0 or v == v
    return v > m


@always_inline
def lse_best_takes(ma: Float32, ia: Int32, mb: Float32, ib: Int32) -> Bool:
    """Does partial (mb, ib) win over (ma, ia)? The serial scan's answer is element 0 when it is NaN, else the lowest
    element holding the largest non-NaN value (== ties, so -0.0 and +0.0 tie). This is a total order on distinct
    elements, so any tree of these choices gives that element, and the two lanes of a butterfly pair pick the same
    winner."""
    if ib < 0:
        return False
    if ia < 0:
        return True
    if ia == 0 and ma != ma:
        return False
    if ib == 0 and mb != mb:
        return True
    if mb > ma:
        return True
    return mb == ma and ib < ia


@always_inline
def lse_line_argmax[xo: MutOrigin, bo: MutOrigin, //, WEIGHTED: Bool](
    x: MutPointer[Float32, xo], b: MutPointer[Float32, bo], base: Int, stride: Int, n: Int,
) -> Int:
    """The position of the line's first maximum (the serial `>` scan from element 0); n >= 1."""
    var best = 0
    var m = lse_value[WEIGHTED](x, b, base, stride, 0)
    for k in range(1, n):
        var v = lse_value[WEIGHTED](x, b, base, stride, k)
        if v > m:
            m = v
            best = k
    return best


@always_inline
def lse_line_max[o: MutOrigin, //](x: MutPointer[Float32, o], base: Int, stride: Int, n: Int) -> Float32:
    """The line's maximum as the serial scan takes it (flushed word of its first maximum); n >= 1."""
    # (unweighted: `b` is never read; a second view of x under another origin, since one mutable pointer may not
    # be passed as two arguments)
    return lse_load(x, base, stride, lse_line_argmax[False](x, x.unsafe_origin_cast[MutAnyOrigin](), base, stride, n))


@always_inline
def lse_slot_max[xo: MutOrigin, bo: MutOrigin, //, WEIGHTED: Bool](
    x: MutPointer[Float32, xo], b: MutPointer[Float32, bo], base: Int, stride: Int, n: Int, slot: Int,
) -> Tuple[Float32, Int32]:
    """Slot `slot`'s candidate (value, position) over elements slot, slot + 32, ...; position -1: none."""
    var m = Float32(0.0)
    var i = -1
    var k = slot
    while k < n:
        var v = lse_value[WEIGHTED](x, b, base, stride, k)
        if lse_lane_takes(m, i, v, k):
            m = v
            i = k
        k += LSE_SLOTS
    return (m, Int32(i))


@always_inline
def lse_term[xo: MutOrigin, bo: MutOrigin, //, WEIGHTED: Bool](
    x: MutPointer[Float32, xo], b: MutPointer[Float32, bo], base: Int, stride: Int, k: Int, m: Float32,
) -> Float32:
    """Element k's term of the shifted sum: exp(x_k - m), times b_k (WEIGHTED; a weight of 0 is no term: the caller
    skips it, `lse_has_term`)."""
    var e = lse_exp(lse_load(x, base, stride, k), m)
    comptime if WEIGHTED:
        e = ftz(identical_mul(ftz(b.unsafe_load(base + k * stride)), e))
    return e


@always_inline
def lse_has_term[bo: MutOrigin, //, WEIGHTED: Bool](
    b: MutPointer[Float32, bo], base: Int, stride: Int, k: Int,
) -> Bool:
    comptime if WEIGHTED:
        return ftz(b.unsafe_load(base + k * stride)) != Float32(0.0)
    return True


@always_inline
def lse_slot_sum[xo: MutOrigin, bo: MutOrigin, //, WEIGHTED: Bool](
    x: MutPointer[Float32, xo], b: MutPointer[Float32, bo], base: Int, stride: Int, n: Int, m: Float32, slot: Int,
) -> Float32:
    """Slot `slot` of the shifted sum: the terms of elements slot, slot + 32, ... ascending from +0.0."""
    var acc = Float32(0.0)
    var k = slot
    while k < n:
        if lse_has_term[WEIGHTED](b, base, stride, k):
            acc = ftz(acc + lse_term[WEIGHTED](x, b, base, stride, k, m))
        k += LSE_SLOTS
    return acc


@always_inline
def lse_slot_park_sum[xo: MutOrigin, yo: MutOrigin, //](
    x: MutPointer[Float32, xo], y: MutPointer[Float32, yo], base: Int, stride: Int, n: Int, m: Float32, slot: Int,
) -> Float32:
    """`lse_slot_sum` (no weights) that also parks each exponential in y at the element's position (softmax: each
    exponential once). y may be x (element k is read before it is written)."""
    var acc = Float32(0.0)
    var k = slot
    while k < n:
        var e = lse_exp(lse_load(x, base, stride, k), m)
        acc = ftz(acc + e)
        y.unsafe_store(base + k * stride, e)
        k += LSE_SLOTS
    return acc


@always_inline
def lse_tree(mut s: Array[Float32, LSE_SLOTS], live: Int) -> Float32:
    """`tree32` of slots of which the first `live` hold sums and the others would hold +0.0, without adding those
    +0.0 operands (audit lane w530-t5a, 2026-12-20). Level h (16, 8, 4, 2, 1) adds s[l + h] into s[l] only where slot
    l + h is live; where it is not, tree32 adds +0.0, which returns s[l] itself for every word but -0.0. A slot sum
    starts at +0.0 and adds terms, so it is -0.0 only on a weighted line whose slot rounds to a negative zero, and there
    the line's result is the same either way (a total of 0.0 or -0.0 is -inf, sign 0; `lse_signed`). So the result is
    tree32's word, the device cells' and the slot kernels' (which add every one of the 32 slots), and a line of n <= 32
    elements pays n - 1 adds (was 31) and fills nothing. live <= 0 (an empty line) is +0.0."""
    if live <= 0:
        return Float32(0.0)
    var have = min(live, LSE_SLOTS)
    comptime for e in range(5):
        comptime off = LSE_SLOTS >> (e + 1)
        if have > off:
            for l in range(have - off):  # small-loop(the live pairs of one tree level: at most 16)
                s[l] = ftz(s[l] + s[l + off])
            have = off
    return s[0]


@always_inline
def lse_line_sum[xo: MutOrigin, bo: MutOrigin, //, WEIGHTED: Bool](
    x: MutPointer[Float32, xo], b: MutPointer[Float32, bo], base: Int, stride: Int, n: Int, m: Float32,
) -> Float32:
    """sum_k (b_k) exp(x_k - m) over the line, in the fold32 order (slot j adds the terms of elements j, j + 32, ...
    ascending from +0.0, then the tree). The line is read in element order, 32 at a time, each element into its slot,
    so each slot adds exactly `lse_slot_sum`'s terms in its order. A slot's first term is stored as it is: +0.0 + t is
    t for every term but -0.0 (an unweighted term is never negative; a weighted one only moves the sign of a zero
    total, `lse_tree`), so the line pays n - 1 adds in all, as a serial sum, and fills nothing."""
    var s = Array[Float32, LSE_SLOTS](uninitialized=True)
    var live = min(LSE_SLOTS, n)
    for j in range(live):  # small-loop(the line's first 32 elements: each slot's first term)
        if lse_has_term[WEIGHTED](b, base, stride, j):
            s[j] = lse_term[WEIGHTED](x, b, base, stride, j, m)
        else:
            s[j] = Float32(0.0)
    var k0 = LSE_SLOTS
    while k0 < n:
        for j in range(min(LSE_SLOTS, n - k0)):
            var k = k0 + j
            if lse_has_term[WEIGHTED](b, base, stride, k):
                s[j] = ftz(s[j] + lse_term[WEIGHTED](x, b, base, stride, k, m))
        k0 += LSE_SLOTS
    return lse_tree(s, live)


@always_inline
def lse_line_park_sum[xo: MutOrigin, yo: MutOrigin, //](
    x: MutPointer[Float32, xo], y: MutPointer[Float32, yo], base: Int, stride: Int, n: Int, m: Float32,
) -> Float32:
    """`lse_line_sum` (no weights) that also parks each exponential in y at its element's position (softmax: each
    exponential once). y may be x (element k is read before it is written); otherwise the lines must not overlap."""
    var s = Array[Float32, LSE_SLOTS](uninitialized=True)
    var live = min(LSE_SLOTS, n)
    for j in range(live):  # small-loop(the line's first 32 elements: each slot's first term)
        var e = lse_exp(lse_load(x, base, stride, j), m)
        s[j] = e
        y.unsafe_store(base + j * stride, e)
    var k0 = LSE_SLOTS
    while k0 < n:
        for j in range(min(LSE_SLOTS, n - k0)):
            var k = k0 + j
            var e = lse_exp(lse_load(x, base, stride, k), m)
            s[j] = ftz(s[j] + e)
            y.unsafe_store(base + k * stride, e)
        k0 += LSE_SLOTS
    return lse_tree(s, live)


@always_inline
def lse_line_expsum[o: MutOrigin, //](x: MutPointer[Float32, o], base: Int, stride: Int, n: Int, m: Float32) -> Float32:
    """sum_k exp(x_k - m), no weights (the tape's rows and the estimators' rows)."""
    return lse_line_sum[False](x, x.unsafe_origin_cast[MutAnyOrigin](), base, stride, n, m)  # (b is never read)


@always_inline
def lse_settle_nan[xo: MutOrigin, bo: MutOrigin, //, WEIGHTED: Bool](
    x: MutPointer[Float32, xo], b: MutPointer[Float32, bo], base: Int, stride: Int, n: Int,
) -> Int:
    """The position of the line's first NaN among the elements that count (weight not 0), -1 when none."""
    for k in range(n):
        if lse_has_term[WEIGHTED](b, base, stride, k):
            var v = lse_load(x, base, stride, k)
            if v != v:
                return k
    return -1


@always_inline
def lse_slot_settle[xo: MutOrigin, bo: MutOrigin, //, WEIGHTED: Bool](
    x: MutPointer[Float32, xo], b: MutPointer[Float32, bo], base: Int, stride: Int, n: Int, slot: Int,
) -> Tuple[Int32, Int32]:
    """Slot `slot`'s part of the settle of an infinite maximum: (its first NaN's position or -1, the signs of the
    weights at its +inf elements: bit 0 a positive weight, bit 1 a negative one; without weights bit 0 for any +inf)."""
    var first = -1
    var signs = 0
    var k = slot
    while k < n:
        if lse_has_term[WEIGHTED](b, base, stride, k):
            var v = lse_load(x, base, stride, k)
            if v != v:
                if first < 0:
                    first = k
            elif v == lse_pos_inf():
                comptime if WEIGHTED:
                    var w = ftz(b.unsafe_load(base + k * stride))
                    if w > Float32(0.0):
                        signs |= 1
                    elif w < Float32(0.0):
                        signs |= 2
                    else:
                        signs |= 3  # a NaN weight: +inf times NaN
                else:
                    signs |= 1
        k += LSE_SLOTS
    return (Int32(first), Int32(signs))


@always_inline
def lse_settle_value(m: Float32, nan_word: Float32, has_nan: Bool, signs: Int) -> Tuple[Float32, Float32]:
    """(result, sign) of a line whose maximum m is infinite, from its first NaN (has_nan, its word) and the signs of
    the weights at its +inf elements (module note)."""
    if has_nan:
        return (nan_word, nan_word)
    if m == lse_neg_inf():
        return (m, Float32(0.0))
    if signs == 1:
        return (m, Float32(1.0))
    if signs == 2:
        return (m, Float32(-1.0))
    var q = bitcast[DType.float32](UInt32(0x7FC00000))
    return (q, q)


@always_inline
def lse_signed(m: Float32, total: Float32) -> Tuple[Float32, Float32]:
    """(result, sign) of a line with a finite maximum m and its weighted shifted sum: m + log(|total|) with the sign of
    total; a zero total is -inf with sign 0; a NaN total is NaN, sign NaN."""
    if total > Float32(0.0):
        return (lse_finish(m, total), Float32(1.0))
    if total < Float32(0.0):
        return (lse_finish(m, ftz(-total)), Float32(-1.0))
    if total == Float32(0.0):
        return (lse_neg_inf(), Float32(0.0))
    return (total, total)


@always_inline
def lse_line[xo: MutOrigin, bo: MutOrigin, //, WEIGHTED: Bool](
    x: MutPointer[Float32, xo], b: MutPointer[Float32, bo], base: Int, stride: Int, n: Int,
) -> Tuple[Float32, Float32]:
    """(log-sum-exp, sign) of the line, serially (the host's and the one-thread forms; the slot kernels give the same
    words). An empty line is (-inf, 0), as SciPy's."""
    if n <= 0:
        return (lse_neg_inf(), Float32(0.0))
    var m = lse_value[WEIGHTED](x, b, base, stride, lse_line_argmax[WEIGHTED](x, b, base, stride, n))
    return lse_line_from_max[WEIGHTED](x, b, base, stride, n, m)


@always_inline
def lse_line_from_max[xo: MutOrigin, bo: MutOrigin, //, WEIGHTED: Bool](
    x: MutPointer[Float32, xo], b: MutPointer[Float32, bo], base: Int, stride: Int, n: Int, m: Float32,
) -> Tuple[Float32, Float32]:
    """`lse_line` after its maximum: for a caller that keeps the line's maximum m (the GMM E-step stores it), n >= 1."""
    var r: Tuple[Float32, Float32]
    if lse_is_infinite(m):
        var first = lse_settle_nan[WEIGHTED](x, b, base, stride, n)
        var signs = 0
        for j in range(min(LSE_SLOTS, n)):
            signs |= Int(lse_slot_settle[WEIGHTED](x, b, base, stride, n, j)[1])
        var word = lse_load(x, base, stride, first) if first >= 0 else Float32(0.0)
        r = lse_settle_value(m, word, first >= 0, signs)
    else:
        r = lse_signed(m, lse_line_sum[WEIGHTED](x, b, base, stride, n, m))
    comptime if WEIGHTED:
        return lse_settle_products[WEIGHTED](r[0], r[1], x, b, base, stride, n)
    return r


@always_inline
def lse_nan_products[xo: MutOrigin, bo: MutOrigin, //](
    x: MutPointer[Float32, xo], b: MutPointer[Float32, bo], base: Int, stride: Int, n: Int,
) -> Bool:
    """Does the plain weighted sum sum_k b_k exp(x_k) hold a NaN product: a NaN weight, a weight of 0 at +inf or NaN
    (0 * inf), or an infinite weight at -inf (inf * 0)? Serial over the line; read only for a line whose result is
    infinite (`lse_settle_products`), never on a line with a finite result."""
    for k in range(n):
        var w = ftz(b.unsafe_load(base + k * stride))
        var v = lse_load(x, base, stride, k)
        if w != w:
            return True
        if w == Float32(0.0) and (v != v or v == lse_pos_inf()):
            return True
        if lse_is_infinite(w) and v == lse_neg_inf():
            return True
    return False


@always_inline
def lse_settle_products[xo: MutOrigin, bo: MutOrigin, //, WEIGHTED: Bool](
    value: Float32, sign: Float32, x: MutPointer[Float32, xo], b: MutPointer[Float32, bo], base: Int, stride: Int,
    n: Int,
) -> Tuple[Float32, Float32]:
    """SciPy's rule where a weighted line's result is not finite: scipy.special.logsumexp then returns
    log(sum(b * exp(a))) over every element, so a NaN product there (`lse_nan_products`: a zero weight at +inf or NaN,
    an infinite weight at -inf, a NaN weight) makes the result NaN, sign NaN, even where the shifted sum skipped that
    element. A finite result, or a NaN one, is returned as it is; without weights there is no such product."""
    comptime if WEIGHTED:
        if value == value and lse_is_infinite(value) and lse_nan_products(x, b, base, stride, n):
            var q = bitcast[DType.float32](UInt32(0x7FC00000))
            return (q, q)
    return (value, sign)


@always_inline
def lse_softmax_from_max[xo: MutOrigin, yo: MutOrigin, //](
    x: MutPointer[Float32, xo], y: MutPointer[Float32, yo], base: Int, stride: Int, n: Int, m: Float32,
):
    """y_k = exp(x_k - m) / sum_k exp(x_k - m) along the line, m the caller's shift (the line's maximum): each
    exponential once, parked in y and read back for the division; the sum in the fold32 order. y may be x; otherwise
    the lines must not overlap."""
    var total = lse_line_park_sum(x, y, base, stride, n, ftz(m))
    for k in range(n):
        y.unsafe_store(base + k * stride, lse_div(lse_load(y, base, stride, k), total))


@always_inline
def lse_softmax_gathered[xo: MutOrigin, yo: MutOrigin, io: MutOrigin, //](
    x: MutPointer[Float32, xo], y: MutPointer[Float32, yo], idx: MutPointer[Int32, io], first: Int, n: Int,
    width: Int, off: Int,
):
    """`lse_softmax_from_max` (its maximum, its terms, the fold32 order, its division) of a line whose element k is the
    word at idx[first + k] * width + off, in x and in y alike: a graph row's edges, head `off` of `width`. n >= 1; the
    positions are distinct; y and x are different arrays."""
    var m = ftz(x.unsafe_load(Int(idx.unsafe_load(first)) * width + off))
    for k in range(1, n):  # the first maximum, as `lse_line_argmax` takes it
        var v = ftz(x.unsafe_load(Int(idx.unsafe_load(first + k)) * width + off))
        if v > m:
            m = v
    var s = Array[Float32, LSE_SLOTS](uninitialized=True)
    var live = min(LSE_SLOTS, n)
    for k in range(n):
        var at = Int(idx.unsafe_load(first + k)) * width + off
        var e = lse_exp(ftz(x.unsafe_load(at)), m)
        if k < LSE_SLOTS:  # each slot's first term
            s[k] = e
        else:
            s[k % LSE_SLOTS] = ftz(s[k % LSE_SLOTS] + e)
        y.unsafe_store(at, e)
    var total = lse_tree(s, live)
    for k in range(n):
        var at = Int(idx.unsafe_load(first + k)) * width + off
        y.unsafe_store(at, lse_div(ftz(y.unsafe_load(at)), total))


@always_inline
def lse_softmax_keys_ascending[xo: MutOrigin, yo: MutOrigin, //](
    x: MutPointer[Float32, xo], y: MutPointer[Float32, yo], base: Int, stride: Int, n: Int, m: Float32,
):
    """`lse_softmax_from_max` with the sum serial ascending from +0.0 instead of the fold32 order: the same terms
    (`lse_exp`) and division (`lse_div`), only the order of the adds differs. THE ONE KEPT DEPARTURE (AGENTS.md "One
    body per operation", the exception for a different order): the specialized Transformer's attention denominator
    folds the keys ascending (transformer/impl/llama/fused_attention.mojo), and an imported graph's
    `_transformer_softmax` (autograd/transformer_primitives_ops.mojo OP_TFP_SOFTMAX) must give its words, which
    checks/native_tests/transformer_ops_program.mojo checks word for word, together with the fold32 softmax differing.
    y may be x (element k is read before it is written)."""
    var mf = ftz(m)
    var total = Float32(0.0)
    for k in range(n):
        var e = lse_exp(lse_load(x, base, stride, k), mf)
        total = ftz(total + e)
        y.unsafe_store(base + k * stride, e)
    for k in range(n):
        y.unsafe_store(base + k * stride, lse_div(lse_load(y, base, stride, k), total))


@always_inline
def lse_log_softmax_from_max[xo: MutOrigin, yo: MutOrigin, //](
    x: MutPointer[Float32, xo], y: MutPointer[Float32, yo], base: Int, stride: Int, n: Int, m: Float32,
):
    """y_k = (x_k - m) - log(sum_k exp(x_k - m)) along the line, m the caller's shift. y may be x (every element is
    read for the sum before any is written)."""
    var mf = ftz(m)
    var log_total = ftz(identical_log(lse_line_expsum(x, base, stride, n, mf)))
    for k in range(n):
        y.unsafe_store(base + k * stride, ftz(ftz(lse_load(x, base, stride, k) - mf) - log_total))


@always_inline
def lse_scipy_log_softmax_shift(m: Float32) -> Float32:
    """SciPy's `log_softmax` shift: the line's maximum, or 0 where it is not finite."""
    if m == m and not lse_is_infinite(m):
        return m
    return Float32(0.0)
