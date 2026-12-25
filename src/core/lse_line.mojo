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

A LINE. Every body works on one line of an array: element k (0 <= k < n) is the word at base + k * stride. A
row of a row-major matrix is stride 1; a column, or the line of any axis of an n-dimensional array, is stride = the
product of the later extents. Loads are flushed (`uflush`), as the tape's `ld`.

TWO WIDTHS, ONE BODY (lane w874, 2026-12-25). The element word W is a compile-time parameter that a caller never writes: it is
its pointer's. Float32 is every caller's in the library; UInt64 holds a binary64 (core/width_words.mojo: the Apple GPU has no
float64 type), for `special.logsumexp` / `softmax` / `log_softmax` of float64 arrays (core/lse_fn_run.mojo; lane w871 had
given them a second copy of these statements). The statements, the order of every sum and the rules below are one text; the
width decides how one word is read (a float32 flushed), added, multiplied and published (a binary64 NaN is the one canonical
word). A float32 instance compiles to the operations it had.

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

LOG-SUM-EXP of a line: m the line's first maximum, rest = the sum of exp(x_k - m) over every OTHER element, result =
m + log1p(rest) (`lse_finish_rest`; lane w874, 2026-12-25). The maximum's own term is exp(0) = 1 exactly and is left out of the
sum (`skip` of the sums: a slot's loop is cut in two at that element, so no element pays a compare): inside it, a rest below
an ulp of 1 was lost, and with it every digit of a result near 0 (log(1 + e^-40) was 0 for 4.2e-18 in float64). Ties: the first
maximum is left out, the others are terms of 1 in rest. Where the maximum is not finite nothing is left out (`lse_rest_at`
-1) and the sum is the whole one, its logarithm `ulog`.
WITH WEIGHTS b (SciPy's `b`): an element of weight 0 adds
nothing even when it is infinite or NaN (SciPy's rule: its value is taken as -inf, for the maximum too); total =
c + rest, c the first maximum's weight and rest = sum_k b_k exp(x_k - m) over the others, may be negative or zero: the result
is m + log(|total|) with the sign of total (+1, 0 with result -inf, -1; NaN for a NaN total), where |total| is near 1 from
its distance to 1 (`lse_signed_rest`). Weights that cancel at tied maxima leave the other terms, as SciPy's (which adds the
ties' weights by themselves): a total 1024 times below |c| is formed again that way (`lse_tied`), on such a line only.
AN INFINITE MAXIMUM (`lse_settle_*`): the line's first NaN when it holds one
(sign NaN); m = -inf: -inf, sign 0; m = +inf: +inf with the sign of the weights at the +inf elements (+1 without
weights), NaN when they have both signs (+inf - inf). The Session's rule since 2026-11-25, extended to weights. A
WEIGHTED line whose result is infinite is NaN when the plain sum sum_k b_k exp(x_k) holds a NaN product (a weight of 0
at +inf or NaN, an infinite weight at -inf, a NaN weight: `lse_settle_products`), as SciPy, which falls back to that
plain sum wherever its shifted result is not finite. The sign of an unweighted line is +1, 0 for -inf, NaN for NaN.

SOFTMAX: y_k = exp(x_k - m) / total, each exponential once (parked in y, read back for the division), total the whole sum: a
quotient by a number near 1 needs no more. LOG-SOFTMAX: y_k = (x_k - m) - log(total), the logarithm from the rest too
(`lse_log_total`), so the maximum's own value, -log1p(rest), keeps its digits where it is near 0; the cross-entropy rows
(autograd/row_ops.mojo, sequence/coop.mojo, x_cnn/ops.mojo) take the same word. The shift m is the caller's: the tape and
the estimators pass the line's maximum; SciPy's
`log_softmax` shifts by 0 where the maximum is not finite (core/lse_fn_entry.mojo passes that). LOGADDEXP (`lse_pair`):
log(exp(a) + exp(b)) = max + log1p(exp(min - max)), -inf the identity: the binary form a streaming fold uses (the NUTS
tree's weights, the CTC recursion's transitions).

THE KDE ROW KERNELS keep their own loops and fold orders (kde/impl/neighbors/kernel_density.mojo: the chunked, tiled
and fused forms reproduce `kde_lse_serial_sum_kernel`'s serial ascending order, which their DEVIATION 2625 notes
define; changing that order is the KDE family's own A/B, not this body's): they call `lse_exp` for every term and
`lse_finish` for the result, so the term and the finish are this body's words. So does cuML's multinomial loss kernel
`lse_finish` for the result, so the term and the finish are this body's words. So does cuML's multinomial loss kernel
(glm/impl/qn/glm_softmax.mojo: serial ascending, its gradient exp(eta - lse), a fused loss and gradient per row) and the tree
density (cluster/space_tree_cells.mojo). `lse_finish` takes the WHOLE sum, the maximum's 1 inside it: these folds know the
maximum and not its place, and leaving it out would add a compare per element. Nothing is lost there: each subtracts
another number of the result's size from it (the kernel's norm, the row's own score), whose rounding is as large.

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
from checks.numerics import ftz, identical_exp, identical_log1p
from core.fold32 import FOLD_L
from core.width_words import (
    uabs, ucanon, ueq, uexp, uflush, uge, ugt, uisnan, ule, ulog, ulog1p, ult, uminus, unan, uneg, uneg_inf, unum, uover, uplus,
    upos_inf, utimes,
)

#: The slots of every sum and of the parallel maximum: the fold32 slots (a device cell's lanes, the public function's
#: threads per line).
comptime LSE_SLOTS = FOLD_L


@always_inline
def lse_neg_inf[W: DType = DType.float32]() -> Scalar[W]:
    """-inf, log(0)."""
    return uneg_inf[W]()


@always_inline
def lse_is_infinite[W: DType](m: Scalar[W]) -> Bool:
    return ueq(m, upos_inf[W]()) or ueq(m, uneg_inf[W]())


@always_inline
def lse_exp[W: DType](x: Scalar[W], m: Scalar[W]) -> Scalar[W]:
    """exp(x - m), flushed: the term of every sum of this module (and of the KDE folds)."""
    return uexp(uminus(x, m))


@always_inline
def lse_rest_at[W: DType](m: Scalar[W], best: Int) -> Int:
    """The element left out of a line's shifted sum: the first maximum's position `best`, whose term is exp(0) = 1, or -1 (none)
    where the maximum m is not finite."""
    if uisnan(m) or lse_is_infinite(m):
        return -1
    return best


@always_inline
def lse_log_total[W: DType](rest: Scalar[W], at: Int) -> Scalar[W]:
    """The logarithm of a line's shifted sum: log1p(rest) with the maximum's 1 left out of rest (at >= 0, `lse_rest_at`), else
    log(rest), the whole sum."""
    return ulog1p(rest) if at >= 0 else ulog(rest)


@always_inline
def lse_total[W: DType](rest: Scalar[W], at: Int) -> Scalar[W]:
    """The shifted sum itself, from the rest."""
    return uplus(unum[W, 1.0](), rest) if at >= 0 else rest


@always_inline
def lse_finish_rest[W: DType](m: Scalar[W], rest: Scalar[W], at: Int) -> Scalar[W]:
    """The log-sum-exp of a line from its shift and its shifted sum without the maximum's own term (module note)."""
    return uplus(m, lse_log_total(rest, at))


@always_inline
def lse_finish[W: DType](m: Scalar[W], total: Scalar[W]) -> Scalar[W]:
    """m + log(total), flushed: the same from the whole shifted sum, for the folds that hold the maximum's term in it."""
    return uplus(m, ulog(total))


@always_inline
def lse_div[W: DType](e: Scalar[W], total: Scalar[W]) -> Scalar[W]:
    """A softmax output: the parked exponential over the line's sum, as it is published."""
    return ucanon(uover(e, total))


@always_inline
def lse_log_div[W: DType](x: Scalar[W], m: Scalar[W], log_total: Scalar[W]) -> Scalar[W]:
    """A log-softmax output, (x - m) - log(total), as it is published."""
    return ucanon(uminus(uminus(x, m), log_total))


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
def lse_load[W: DType, o: MutOrigin, //](x: MutPointer[Scalar[W], o], base: Int, stride: Int, k: Int) -> Scalar[W]:
    """Element k of the line, flushed."""
    return uflush(x.unsafe_load(base + k * stride))


@always_inline
def lse_value[W: DType, xo: MutOrigin, bo: MutOrigin, //, WEIGHTED: Bool](
    x: MutPointer[Scalar[W], xo], b: MutPointer[Scalar[W], bo], base: Int, stride: Int, k: Int,
) -> Scalar[W]:
    """Element k as the maximum sees it: -inf where its weight is 0 (WEIGHTED; b is read at the same position)."""
    comptime if WEIGHTED:
        if ueq(lse_load(b, base, stride, k), unum[W, 0.0]()):
            return lse_neg_inf[W]()
    return lse_load(x, base, stride, k)


@always_inline
def lse_lane_takes[W: DType](m: Scalar[W], i: Int, v: Scalar[W], c: Int) -> Bool:
    """A slot's scan step: does element c (value v) replace the slot's candidate (m, i)? i < 0 is no candidate yet.
    Element 0 is always taken (it starts the serial scan, NaN or not); another element starts a candidate only when it
    is not NaN, then replaces by `>`."""
    if i < 0:
        return c == 0 or not uisnan(v)
    return ugt(v, m)


@always_inline
def lse_best_takes[W: DType](ma: Scalar[W], ia: Int32, mb: Scalar[W], ib: Int32) -> Bool:
    """Does partial (mb, ib) win over (ma, ia)? The serial scan's answer is element 0 when it is NaN, else the lowest
    element holding the largest non-NaN value (== ties, so -0.0 and +0.0 tie). This is a total order on distinct
    elements, so any tree of these choices gives that element, and the two lanes of a butterfly pair pick the same
    winner."""
    if ib < 0:
        return False
    if ia < 0:
        return True
    if ia == 0 and uisnan(ma):
        return False
    if ib == 0 and uisnan(mb):
        return True
    if ugt(mb, ma):
        return True
    return ueq(mb, ma) and ib < ia


@always_inline
def lse_line_argmax[W: DType, xo: MutOrigin, bo: MutOrigin, //, WEIGHTED: Bool](
    x: MutPointer[Scalar[W], xo], b: MutPointer[Scalar[W], bo], base: Int, stride: Int, n: Int,
) -> Int:
    """The position of the line's first maximum (the serial `>` scan from element 0); n >= 1."""
    var best = 0
    var m = lse_value[WEIGHTED](x, b, base, stride, 0)
    for k in range(1, n):
        var v = lse_value[WEIGHTED](x, b, base, stride, k)
        if ugt(v, m):
            m = v
            best = k
    return best


@always_inline
def lse_line_best[W: DType, o: MutOrigin, //](x: MutPointer[Scalar[W], o], base: Int, stride: Int, n: Int) -> Int:
    """`lse_line_argmax` of an unweighted line."""
    # (`b` is never read; a second view of x under another origin, since one mutable pointer may not be passed as two
    # arguments)
    return lse_line_argmax[False](x, x.unsafe_origin_cast[MutAnyOrigin](), base, stride, n)


@always_inline
def lse_line_max[W: DType, o: MutOrigin, //](
    x: MutPointer[Scalar[W], o], base: Int, stride: Int, n: Int,
) -> Scalar[W]:
    """The line's maximum as the serial scan takes it (flushed word of its first maximum); n >= 1."""
    return lse_load(x, base, stride, lse_line_best(x, base, stride, n))


@always_inline
def lse_slot_max[W: DType, xo: MutOrigin, bo: MutOrigin, //, WEIGHTED: Bool](
    x: MutPointer[Scalar[W], xo], b: MutPointer[Scalar[W], bo], base: Int, stride: Int, n: Int, slot: Int,
) -> Tuple[Scalar[W], Int32]:
    """Slot `slot`'s candidate (value, position) over elements slot, slot + 32, ...; position -1: none."""
    var m = unum[W, 0.0]()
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
def lse_term[W: DType, xo: MutOrigin, bo: MutOrigin, //, WEIGHTED: Bool](
    x: MutPointer[Scalar[W], xo], b: MutPointer[Scalar[W], bo], base: Int, stride: Int, k: Int, m: Scalar[W],
) -> Scalar[W]:
    """Element k's term of the shifted sum: exp(x_k - m), times b_k (WEIGHTED; a weight of 0 is no term: the caller
    skips it, `lse_has_term`)."""
    var e = lse_exp(lse_load(x, base, stride, k), m)
    comptime if WEIGHTED:
        e = utimes(lse_load(b, base, stride, k), e)
    return e


@always_inline
def lse_has_term[W: DType, bo: MutOrigin, //, WEIGHTED: Bool](
    b: MutPointer[Scalar[W], bo], base: Int, stride: Int, k: Int,
) -> Bool:
    comptime if WEIGHTED:
        return not ueq(lse_load(b, base, stride, k), unum[W, 0.0]())
    return True


@always_inline
def lse_slot_sum[W: DType, xo: MutOrigin, bo: MutOrigin, //, WEIGHTED: Bool](
    x: MutPointer[Scalar[W], xo], b: MutPointer[Scalar[W], bo], base: Int, stride: Int, n: Int, m: Scalar[W], slot: Int,
    skip: Int = -1,
) -> Scalar[W]:
    """Slot `slot` of the shifted sum: the terms of elements slot, slot + 32, ... ascending from +0.0, without element `skip`
    (-1: every one). The slot that holds `skip` runs up to it and then on from the element after it: the loop's body is
    the same and tests nothing."""
    var acc = unum[W, 0.0]()
    var k = slot
    var stop = skip if skip >= 0 and skip % LSE_SLOTS == slot else n
    while True:  # small-loop(at most two runs of the slot)
        while k < stop:
            if lse_has_term[WEIGHTED](b, base, stride, k):
                acc = uplus(acc, lse_term[WEIGHTED](x, b, base, stride, k, m))
            k += LSE_SLOTS
        if stop == n:
            break
        k = stop + LSE_SLOTS
        stop = n
    return acc


@always_inline
def lse_slot_park_sum[W: DType, xo: MutOrigin, yo: MutOrigin, //](
    x: MutPointer[Scalar[W], xo], y: MutPointer[Scalar[W], yo], base: Int, stride: Int, n: Int, m: Scalar[W], slot: Int,
) -> Scalar[W]:
    """`lse_slot_sum` (no weights) that also parks each exponential in y at the element's position (softmax: each
    exponential once). y may be x (element k is read before it is written)."""
    var acc = unum[W, 0.0]()
    var k = slot
    while k < n:
        var e = lse_exp(lse_load(x, base, stride, k), m)
        acc = uplus(acc, e)
        y.unsafe_store(base + k * stride, e)
        k += LSE_SLOTS
    return acc


@always_inline
def lse_tree[W: DType, //](mut s: Array[Scalar[W], LSE_SLOTS], live: Int) -> Scalar[W]:
    """`tree32` of slots of which the first `live` hold sums and the others would hold +0.0, without adding those
    +0.0 operands (audit lane w530-t5a, 2026-12-20). Level h (16, 8, 4, 2, 1) adds s[l + h] into s[l] only where slot
    l + h is live; where it is not, tree32 adds +0.0, which returns s[l] itself for every word but -0.0. A slot sum
    starts at +0.0 and adds terms, so it is -0.0 only on a weighted line whose slot rounds to a negative zero, and there
    the line's result is the same either way (a total of 0.0 or -0.0 is -inf, sign 0; `lse_signed`). So the result is
    tree32's word, the device cells' and the slot kernels' (which add every one of the 32 slots), and a line of n <= 32
    elements pays n - 1 adds (was 31) and fills nothing. live <= 0 (an empty line) is +0.0."""
    if live <= 0:
        return unum[W, 0.0]()
    var have = min(live, LSE_SLOTS)
    comptime for e in range(5):
        comptime off = LSE_SLOTS >> (e + 1)
        if have > off:
            for l in range(have - off):  # small-loop(the live pairs of one tree level: at most 16)
                s[l] = uplus(s[l], s[l + off])
            have = off
    return s[0]


@always_inline
def lse_line_sum[W: DType, xo: MutOrigin, bo: MutOrigin, //, WEIGHTED: Bool](
    x: MutPointer[Scalar[W], xo], b: MutPointer[Scalar[W], bo], base: Int, stride: Int, n: Int, m: Scalar[W],
    skip: Int = -1,
) -> Scalar[W]:
    """sum_k (b_k) exp(x_k - m) over the line, without element `skip` (-1: every one), in the fold32 order (slot j adds the
    terms of elements j, j + 32, ... ascending from +0.0, then the tree). The line is read in element order, 32 at a time,
    each element into its slot, so each slot adds exactly `lse_slot_sum`'s terms in its order. A slot's first term is stored
    as it is: +0.0 + t is t for every term but -0.0 (an unweighted term is never negative; a weighted one only moves the
    sign of a zero total, `lse_tree`), so the line pays at most n - 1 adds in all, as a serial sum, and fills nothing but
    `skip`'s slot. The line runs up to `skip` and then on from the element after it: no element is tested."""
    var s = Array[Scalar[W], LSE_SLOTS](uninitialized=True)
    var live = min(LSE_SLOTS, n)
    var k = 0
    var stop = skip if skip >= 0 else n
    while True:  # small-loop(at most two runs of the line)
        for j in range(k, min(stop, LSE_SLOTS)):  # small-loop(the line's first 32 elements: each slot's first term)
            if lse_has_term[WEIGHTED](b, base, stride, j):
                s[j] = lse_term[WEIGHTED](x, b, base, stride, j, m)
            else:
                s[j] = unum[W, 0.0]()
        k = max(k, min(stop, LSE_SLOTS))
        var first = k % LSE_SLOTS  # the slot of the run's next element
        while k < stop:
            var past = min(LSE_SLOTS, first + stop - k)
            for j in range(first, past):
                var e = k + j - first
                if lse_has_term[WEIGHTED](b, base, stride, e):
                    s[j] = uplus(s[j], lse_term[WEIGHTED](x, b, base, stride, e, m))
            k += past - first
            first = 0
        if stop == n:
            break
        if stop < LSE_SLOTS:
            s[stop] = unum[W, 0.0]()
        k = stop + 1
        stop = n
    return lse_tree(s, live)


@always_inline
def lse_line_park_sum[W: DType, xo: MutOrigin, yo: MutOrigin, //](
    x: MutPointer[Scalar[W], xo], y: MutPointer[Scalar[W], yo], base: Int, stride: Int, n: Int, m: Scalar[W],
    skip: Int = -1,
) -> Scalar[W]:
    """`lse_line_sum` (no weights) that also parks each exponential in y at its element's position (softmax: each
    exponential once); `skip`'s own, exp(0), is parked as 1 and not added. y may be x (element k is read before it is
    written); otherwise the lines must not overlap."""
    var s = Array[Scalar[W], LSE_SLOTS](uninitialized=True)
    var live = min(LSE_SLOTS, n)
    var k = 0
    var stop = skip if skip >= 0 else n
    while True:  # small-loop(at most two runs of the line)
        for j in range(k, min(stop, LSE_SLOTS)):  # small-loop(the line's first 32 elements: each slot's first term)
            var e = lse_exp(lse_load(x, base, stride, j), m)
            s[j] = e
            y.unsafe_store(base + j * stride, e)
        k = max(k, min(stop, LSE_SLOTS))
        var first = k % LSE_SLOTS  # the slot of the run's next element
        while k < stop:
            var past = min(LSE_SLOTS, first + stop - k)
            for j in range(first, past):
                var at = k + j - first
                var e = lse_exp(lse_load(x, base, stride, at), m)
                s[j] = uplus(s[j], e)
                y.unsafe_store(base + at * stride, e)
            k += past - first
            first = 0
        if stop == n:
            break
        y.unsafe_store(base + stop * stride, unum[W, 1.0]())
        if stop < LSE_SLOTS:
            s[stop] = unum[W, 0.0]()
        k = stop + 1
        stop = n
    return lse_tree(s, live)


@always_inline
def lse_line_expsum[W: DType, o: MutOrigin, //](
    x: MutPointer[Scalar[W], o], base: Int, stride: Int, n: Int, m: Scalar[W], skip: Int = -1,
) -> Scalar[W]:
    """sum_k exp(x_k - m) without element `skip` (-1: every one), no weights (the tape's rows and the estimators' rows)."""
    # (b is never read)
    return lse_line_sum[False](x, x.unsafe_origin_cast[MutAnyOrigin](), base, stride, n, m, skip)


@always_inline
def lse_settle_nan[W: DType, xo: MutOrigin, bo: MutOrigin, //, WEIGHTED: Bool](
    x: MutPointer[Scalar[W], xo], b: MutPointer[Scalar[W], bo], base: Int, stride: Int, n: Int,
) -> Int:
    """The position of the line's first NaN among the elements that count (weight not 0), -1 when none."""
    for k in range(n):
        if lse_has_term[WEIGHTED](b, base, stride, k):
            if uisnan(lse_load(x, base, stride, k)):
                return k
    return -1


@always_inline
def lse_slot_settle[W: DType, xo: MutOrigin, bo: MutOrigin, //, WEIGHTED: Bool](
    x: MutPointer[Scalar[W], xo], b: MutPointer[Scalar[W], bo], base: Int, stride: Int, n: Int, slot: Int,
) -> Tuple[Int32, Int32]:
    """Slot `slot`'s part of the settle of an infinite maximum: (its first NaN's position or -1, the signs of the
    weights at its +inf elements: bit 0 a positive weight, bit 1 a negative one; without weights bit 0 for any +inf)."""
    var first = -1
    var signs = 0
    var k = slot
    while k < n:
        if lse_has_term[WEIGHTED](b, base, stride, k):
            var v = lse_load(x, base, stride, k)
            if uisnan(v):
                if first < 0:
                    first = k
            elif ueq(v, upos_inf[W]()):
                comptime if WEIGHTED:
                    var w = lse_load(b, base, stride, k)
                    if ugt(w, unum[W, 0.0]()):
                        signs |= 1
                    elif ult(w, unum[W, 0.0]()):
                        signs |= 2
                    else:
                        signs |= 3  # a NaN weight: +inf times NaN
                else:
                    signs |= 1
        k += LSE_SLOTS
    return (Int32(first), Int32(signs))


@always_inline
def lse_settle_value[W: DType](
    m: Scalar[W], nan_word: Scalar[W], has_nan: Bool, signs: Int,
) -> Tuple[Scalar[W], Scalar[W]]:
    """(result, sign) of a line whose maximum m is infinite, from its first NaN (has_nan, its word) and the signs of
    the weights at its +inf elements (module note)."""
    if has_nan:
        return (nan_word, nan_word)
    if ueq(m, lse_neg_inf[W]()):
        return (m, unum[W, 0.0]())
    if signs == 1:
        return (m, unum[W, 1.0]())
    if signs == 2:
        return (m, uneg(unum[W, 1.0]()))
    return (unan[W](), unan[W]())

@always_inline
def lse_signed[W: DType](m: Scalar[W], total: Scalar[W]) -> Tuple[Scalar[W], Scalar[W]]:
    """(result, sign) of a line from its shift m and its whole weighted shifted sum: m + log(|total|) with the sign of
    total; a zero total is -inf with sign 0; a NaN total is NaN, sign NaN."""
    if ugt(total, unum[W, 0.0]()):
        return (lse_finish(m, total), unum[W, 1.0]())
    if ult(total, unum[W, 0.0]()):
        return (lse_finish(m, uflush(uneg(total))), uneg(unum[W, 1.0]()))
    if ueq(total, unum[W, 0.0]()):
        return (lse_neg_inf[W](), unum[W, 0.0]())
    return (total, total)


@always_inline
def lse_signed_rest[W: DType](m: Scalar[W], c: Scalar[W], rest: Scalar[W]) -> Tuple[Scalar[W], Scalar[W]]:
    """`lse_signed` of the sum c + rest, c the weight of the maximum's term and rest the other terms. Where the sum is between
    1/2 and 2 in size its logarithm is log1p of its distance to 1, (|c| - 1) + rest for a sum of c's sign: with |c| <= 2 the
    difference is c's own to its last digit, so a result near 0 keeps the digits of rest."""
    var total = uplus(c, rest)
    var size = uabs(total)
    if not (uge(size, unum[W, 0.5]()) and ule(size, unum[W, 2.0]()) and ule(uabs(c), unum[W, 2.0]())):
        return lse_signed(m, total)
    var below = ult(c, unum[W, 0.0]())
    var off = uplus(uminus(uabs(c), unum[W, 1.0]()), uneg(rest) if below else rest)  # |c + rest| = |1 + off|
    var negative = ult(total, unum[W, 0.0]())
    if negative != below:  # the sum has the other sign than c: 1 + off is below 0
        off = uminus(uneg(unum[W, 2.0]()), off)
    return (lse_finish_rest(m, off, 0), uneg(unum[W, 1.0]()) if negative else unum[W, 1.0]())


@always_inline
def lse_tied[W: DType, xo: MutOrigin, bo: MutOrigin, //](
    x: MutPointer[Scalar[W], xo], b: MutPointer[Scalar[W], bo], base: Int, stride: Int, n: Int, m: Scalar[W],
) -> Tuple[Scalar[W], Scalar[W], Int]:
    """(the sum of the weights at the elements equal to m, the shifted sum of the others, the number of the first): each serial
    ascending. Read only for a line whose weights cancel at its maximum (`lse_line_close`), never on another."""
    var c = unum[W, 0.0]()
    var rest = unum[W, 0.0]()
    var ties = 0
    for k in range(n):
        if lse_has_term[True](b, base, stride, k):
            if ueq(lse_load(x, base, stride, k), m):
                c = uplus(c, lse_load(b, base, stride, k))
                ties += 1
            else:
                rest = uplus(rest, lse_term[True](x, b, base, stride, k, m))
    return (c, rest, ties)


@always_inline
def lse_line_close[W: DType, xo: MutOrigin, bo: MutOrigin, //, WEIGHTED: Bool](
    x: MutPointer[Scalar[W], xo], b: MutPointer[Scalar[W], bo], base: Int, stride: Int, n: Int, m: Scalar[W], at: Int,
    rest: Scalar[W],
) -> Tuple[Scalar[W], Scalar[W]]:
    """(log-sum-exp, sign) of a line whose maximum m is not infinite, once per line: from its shifted sum without element `at`
    (`lse_rest_at`), or from the whole one for at = -1."""
    if at < 0 or uisnan(rest):
        return lse_signed(m, rest)
    comptime if WEIGHTED:
        var c = lse_load(b, base, stride, at)
        var others = rest
        if ult(utimes(uabs(uplus(c, rest)), unum[W, 1024.0]()), uabs(c)):
            var tied = lse_tied(x, b, base, stride, n, m)
            if tied[2] > 1:
                c = tied[0]
                others = tied[1]
        return lse_signed_rest(m, c, others)
    return (lse_finish_rest(m, rest, at), unum[W, 1.0]())


@always_inline
def lse_line[W: DType, xo: MutOrigin, bo: MutOrigin, //, WEIGHTED: Bool](
    x: MutPointer[Scalar[W], xo], b: MutPointer[Scalar[W], bo], base: Int, stride: Int, n: Int,
) -> Tuple[Scalar[W], Scalar[W]]:
    """(log-sum-exp, sign) of the line, serially (the host's and the one-thread forms; the slot kernels give the same
    words). An empty line is (-inf, 0), as SciPy's."""
    if n <= 0:
        return (lse_neg_inf[W](), unum[W, 0.0]())
    var best = lse_line_argmax[WEIGHTED](x, b, base, stride, n)
    return lse_line_from_max[WEIGHTED](x, b, base, stride, n, lse_value[WEIGHTED](x, b, base, stride, best), best)


@always_inline
def lse_line_from_max[W: DType, xo: MutOrigin, bo: MutOrigin, //, WEIGHTED: Bool](
    x: MutPointer[Scalar[W], xo], b: MutPointer[Scalar[W], bo], base: Int, stride: Int, n: Int, m: Scalar[W], best: Int,
) -> Tuple[Scalar[W], Scalar[W]]:
    """`lse_line` after its first maximum m, at position `best`: for a caller that keeps m (the GMM E-step stores it), n >= 1."""
    var r: Tuple[Scalar[W], Scalar[W]]
    if lse_is_infinite(m):
        var first = lse_settle_nan[WEIGHTED](x, b, base, stride, n)
        var signs = 0
        for j in range(min(LSE_SLOTS, n)):
            signs |= Int(lse_slot_settle[WEIGHTED](x, b, base, stride, n, j)[1])
        var word = lse_load(x, base, stride, first) if first >= 0 else unum[W, 0.0]()
        r = lse_settle_value(m, word, first >= 0, signs)
    else:
        var at = lse_rest_at(m, best)
        r = lse_line_close[WEIGHTED](x, b, base, stride, n, m, at,
                                     lse_line_sum[WEIGHTED](x, b, base, stride, n, m, at))
    comptime if WEIGHTED:
        return lse_settle_products[WEIGHTED](r[0], r[1], x, b, base, stride, n)
    return r


@always_inline
def lse_nan_products[W: DType, xo: MutOrigin, bo: MutOrigin, //](
    x: MutPointer[Scalar[W], xo], b: MutPointer[Scalar[W], bo], base: Int, stride: Int, n: Int,
) -> Bool:
    """Does the plain weighted sum sum_k b_k exp(x_k) hold a NaN product: a NaN weight, a weight of 0 at +inf or NaN
    (0 * inf), or an infinite weight at -inf (inf * 0)? Serial over the line; read only for a line whose result is
    infinite (`lse_settle_products`), never on a line with a finite result."""
    for k in range(n):
        var w = lse_load(b, base, stride, k)
        var v = lse_load(x, base, stride, k)
        if uisnan(w):
            return True
        if ueq(w, unum[W, 0.0]()) and (uisnan(v) or ueq(v, upos_inf[W]())):
            return True
        if lse_is_infinite(w) and ueq(v, lse_neg_inf[W]()):
            return True
    return False


@always_inline
def lse_settle_products[W: DType, xo: MutOrigin, bo: MutOrigin, //, WEIGHTED: Bool](
    value: Scalar[W], sign: Scalar[W], x: MutPointer[Scalar[W], xo], b: MutPointer[Scalar[W], bo], base: Int,
    stride: Int, n: Int,
) -> Tuple[Scalar[W], Scalar[W]]:
    """SciPy's rule where a weighted line's result is not finite: scipy.special.logsumexp then returns
    log(sum(b * exp(a))) over every element, so a NaN product there (`lse_nan_products`: a zero weight at +inf or NaN,
    an infinite weight at -inf, a NaN weight) makes the result NaN, sign NaN, even where the shifted sum skipped that
    element. A finite result, or a NaN one, is returned as it is; without weights there is no such product."""
    comptime if WEIGHTED:
        if not uisnan(value) and lse_is_infinite(value) and lse_nan_products(x, b, base, stride, n):
            return (unan[W](), unan[W]())
    return (value, sign)


@always_inline
def lse_softmax_from_max[W: DType, xo: MutOrigin, yo: MutOrigin, //](
    x: MutPointer[Scalar[W], xo], y: MutPointer[Scalar[W], yo], base: Int, stride: Int, n: Int, m: Scalar[W],
):
    """y_k = exp(x_k - m) / sum_k exp(x_k - m) along the line, m the caller's shift (the line's maximum): each
    exponential once, parked in y and read back for the division; the sum in the fold32 order. y may be x; otherwise
    the lines must not overlap."""
    var total = lse_line_park_sum(x, y, base, stride, n, uflush(m))
    for k in range(n):
        y.unsafe_store(base + k * stride, lse_div(lse_load(y, base, stride, k), total))


@always_inline
def lse_softmax_gathered[W: DType, xo: MutOrigin, yo: MutOrigin, io: MutOrigin, //](
    x: MutPointer[Scalar[W], xo], y: MutPointer[Scalar[W], yo], idx: MutPointer[Int32, io], first: Int, n: Int,
    width: Int, off: Int,
):
    """`lse_softmax_from_max` (its maximum, its terms, the fold32 order, its division) of a line whose element k is the
    word at idx[first + k] * width + off, in x and in y alike: a graph row's edges, head `off` of `width`. n >= 1; the
    positions are distinct; y and x are different arrays."""
    var m = uflush(x.unsafe_load(Int(idx.unsafe_load(first)) * width + off))
    for k in range(1, n):  # the first maximum, as `lse_line_argmax` takes it
        var v = uflush(x.unsafe_load(Int(idx.unsafe_load(first + k)) * width + off))
        if ugt(v, m):
            m = v
    var s = Array[Scalar[W], LSE_SLOTS](uninitialized=True)
    var live = min(LSE_SLOTS, n)
    for k in range(n):
        var at = Int(idx.unsafe_load(first + k)) * width + off
        var e = lse_exp(uflush(x.unsafe_load(at)), m)
        if k < LSE_SLOTS:  # each slot's first term
            s[k] = e
        else:
            s[k % LSE_SLOTS] = uplus(s[k % LSE_SLOTS], e)
        y.unsafe_store(at, e)
    var total = lse_tree(s, live)
    for k in range(n):
        var at = Int(idx.unsafe_load(first + k)) * width + off
        y.unsafe_store(at, lse_div(uflush(y.unsafe_load(at)), total))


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
def lse_log_softmax_from_max[W: DType, xo: MutOrigin, yo: MutOrigin, //](
    x: MutPointer[Scalar[W], xo], y: MutPointer[Scalar[W], yo], base: Int, stride: Int, n: Int, m: Scalar[W], at: Int,
):
    """y_k = (x_k - m) - log(sum_k exp(x_k - m)) along the line, m the caller's shift and `at` the position of the first element
    equal to it, or -1 (`lse_rest_at`; the sum is then the whole one). y may be x (every element is read for the sum before
    any is written)."""
    var mf = uflush(m)
    var log_total = lse_log_total(lse_line_expsum(x, base, stride, n, mf, at), at)
    for k in range(n):
        y.unsafe_store(base + k * stride, lse_log_div(lse_load(x, base, stride, k), mf, log_total))


@always_inline
def lse_scipy_log_softmax_shift[W: DType](m: Scalar[W]) -> Scalar[W]:
    """SciPy's `log_softmax` shift: the line's maximum, or 0 where it is not finite."""
    if not uisnan(m) and not lse_is_infinite(m):
        return m
    return unum[W, 0.0]()
