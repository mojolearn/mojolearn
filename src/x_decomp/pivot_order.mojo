# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE COLUMN ORDER OF A PIVOTED QR (lane w844, 2026-12-24; scipy.linalg.qr(pivoting=True) and qr_multiply's, LAPACK's
geqp3): XD_PIVOT_ORDER, one body of both executors (x_decomp/host.mojo, x_decomp/device.mojo). With the order p, the pivoted
factorization of A is the plain one of A[:, p], whose diagonal does not grow: the callers factor that.

THE STEPS. The columns are copied one after the other, scaled together by the power of two that brings the largest entry into
[1/2, 1). Step j: of the columns not taken, in the order they stand, the first whose remaining part is the longest is taken
and swapped into place j (LAPACK's rule, isamax's tie); then every column not taken loses its component along it and its
length is summed again (LAPACK updates the length and sums it again only when digits were lost). A complex matrix
(interleaved pairs) has each column's real parts, then its imaginary ones; the component is conj(v) . w.

WHERE IT STOPS (lane w1236: an interpolative decomposition takes few columns of many). At most `steps` columns are taken, the
bound of the loop; the columns not taken stand behind the taken ones. COUNTS, a second compiled form of the choice (lane w1236a),
is for a caller that gives a tolerance (0 or more): no column is taken once the longest remaining part is at most `tolerance`
times the first one's, and word n of `order` is how many were. Without one (a tolerance below 0: linalg.qr, qr_multiply, lstsq, a
rank asked for) a step has no test, load or store for it, and `order` has n words.

The steps are serial by nature: each choice needs the lengths the one before left. A step is one choice, a scan of the
lengths, and one pass over the columns, each column a task of its own: the sums run down a column in one fixed order, so the
order has the same bits on the host and on every GPU. State: none.

OVER THE WORD W (lane S10ea, 2027-01-02): float32, whose statements are the ones there were, or a binary64 number in 64 bits
(core/width_words.mojo), named by the matrix' pointer."""
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from core.host_parallel import host_parallelize
from core.width_num import d64_pow2_exponent
from core.width_words import uabs, ufma, ugt, ult, uneg, unum, uover, utimes
from x_decomp.cells import I32Ptr, QrWords
from x_decomp.norm_cell import norm_scale_exp
from x_decomp.width_cells import tw_ldexp


#: how many steps a GPU's run with a tolerance queues between two reads of the count
comptime PV_LOOK = 64


@always_inline
def _larger[W: DType](a: Scalar[W], b: Scalar[W]) -> Scalar[W]:
    comptime if W == DType.uint64:
        return b if ugt(b, a) else a
    else:
        return rebind[Scalar[W]](max(rebind[Float32](a), rebind[Float32](b)))


@always_inline
def _shift[W: DType](top: Scalar[W]) -> Int:
    """The power of two that brings the largest entry into [1/2, 1)."""
    comptime if W == DType.uint64:
        return d64_pow2_exponent(rebind[UInt64](top)) - 1
    else:
        return -norm_scale_exp(rebind[Float32](top))


@always_inline
def pv_load[W: DType](c: Int, x: QrWords[W], w: QrWords[W], lengths: QrWords[W], m: Int, n: Int, parts: Int):
    """Column c copied; `lengths[c]` its largest magnitude."""
    var top = unum[W, 0.0]()
    for q in range(parts):  # the real parts, then the imaginary ones
        for i in range(m):  # one column's rows
            var v = x.unsafe_load((i * n + c) * parts + q)
            w.unsafe_store((c * parts + q) * m + i, v)
            top = _larger(top, uabs(v))
    lengths.unsafe_store(c, top)


@always_inline
def pv_top[W: DType](lengths: QrWords[W], word: QrWords[W], n: Int):
    """The largest entry of the matrix into `word`."""
    var top = unum[W, 0.0]()
    for c in range(n):  # small-loop(the columns: one word each)
        top = _larger(top, lengths.unsafe_load(c))
    word.unsafe_store(0, top)


@always_inline
def pv_count_from[W: DType](order: I32Ptr, word: QrWords[W], n: Int, tolerance: Scalar[W]):
    """COUNTS' two words before the first step: no column taken, and the tolerance's square behind the largest entry."""
    order.unsafe_store(n, Int32(0))
    word.unsafe_store(1, utimes(tolerance, tolerance))


@always_inline
def pv_scale[W: DType](c: Int, w: QrWords[W], lengths: QrWords[W], word: QrWords[W], m: Int, parts: Int):
    """Column c brought to the common scale, and its squared length."""
    var e = _shift(word.unsafe_load(0))
    var sum = unum[W, 0.0]()
    for i in range(m * parts):  # one column's rows
        var v = tw_ldexp(w.unsafe_load(c * parts * m + i), e)
        w.unsafe_store(c * parts * m + i, v)
        sum = ufma(v, v, sum)
    lengths.unsafe_store(c, sum)


@always_inline
def pv_choose[W: DType, //, COUNTS: Bool](j: Int, lengths: QrWords[W], order: I32Ptr, word: QrWords[W], n: Int):
    """The pivot of step j swapped into place j; its squared length into `word`, and -1 in its place: taken.
    COUNTS: a step past the last one (word n of `order` stands behind j) moves nothing."""
    comptime if COUNTS:
        if Int(order.unsafe_load(n)) != j:
            word.unsafe_store(0, unum[W, 0.0]())  # (`pv_project` leaves every column as it is)
            return
    var best = j
    for t in range(j + 1, n):  # small-loop(the columns not taken: one word each)
        if ugt(lengths.unsafe_load(Int(order.unsafe_load(t))), lengths.unsafe_load(Int(order.unsafe_load(best)))):
            best = t
    var taken = order.unsafe_load(best)
    order.unsafe_store(best, order.unsafe_load(j))
    order.unsafe_store(j, taken)
    var square = lengths.unsafe_load(Int(taken))
    comptime if COUNTS:
        if j == 0:
            word.unsafe_store(1, utimes(word.unsafe_load(1), square))  # (the square of the length that ends the steps)
        var live = ugt(square, word.unsafe_load(1))
        if not live:  # (what is left is no longer than the tolerance: the column stays where it stood)
            order.unsafe_store(j, order.unsafe_load(best))
            order.unsafe_store(best, taken)
            word.unsafe_store(0, unum[W, 0.0]())
            return
        order.unsafe_store(n, Int32(j + 1))
    word.unsafe_store(0, square)
    lengths.unsafe_store(Int(taken), unum[W, -1.0]())


@always_inline
def pv_project[W: DType](c: Int, j: Int, w: QrWords[W], lengths: QrWords[W], order: I32Ptr, word: QrWords[W], m: Int, parts: Int):
    """Column c, if it is not taken, without its component along the pivot of step j."""
    var square = word.unsafe_load(0)
    if ult(lengths.unsafe_load(c), unum[W, 0.0]()) or not ugt(square, unum[W, 0.0]()):
        return
    var v = w.unsafe_offset(Int(order.unsafe_load(j)) * parts * m)
    var mine = w.unsafe_offset(c * parts * m)
    var re = unum[W, 0.0]()
    var im = unum[W, 0.0]()
    for i in range(m * parts):  # one column's rows
        re = ufma(v.unsafe_load(i), mine.unsafe_load(i), re)
    if parts == 2:
        for i in range(m):  # one column's rows
            im = ufma(v.unsafe_load(i), mine.unsafe_load(m + i), im)
            im = ufma(uneg(v.unsafe_load(m + i)), mine.unsafe_load(i), im)
    re = uover(re, square)
    im = uover(im, square)
    var sum = unum[W, 0.0]()
    for i in range(m):  # one column's rows
        var a = ufma(uneg(re), v.unsafe_load(i), mine.unsafe_load(i))
        if parts == 2:
            a = ufma(im, v.unsafe_load(m + i), a)
            var b = ufma(uneg(re), v.unsafe_load(m + i), mine.unsafe_load(m + i))
            b = ufma(uneg(im), v.unsafe_load(i), b)
            mine.unsafe_store(m + i, b)
            sum = ufma(b, b, sum)
        mine.unsafe_store(i, a)
        sum = ufma(a, a, sum)
    lengths.unsafe_store(c, sum)


def pivot_order_host[W: DType, //, COUNTS: Bool](x: QrWords[W], order: I32Ptr, m: Int, n: Int, parts: Int, steps: Int,
                                                 tolerance: Scalar[W]) raises:
    """XD_PIVOT_ORDER on the host column: `order` (n int32) the columns in the order they are taken; COUNTS: then how many were."""
    var held = List[Scalar[W]](unsafe_uninit_length=max(m * n * parts, 1))
    var sizes = List[Scalar[W]](length=max(n, 1), fill=unum[W, 0.0]())
    var one = List[Scalar[W]](length=2, fill=unum[W, 0.0]())
    var w = QrWords[W](unsafe_from_address=Int(held.unsafe_ptr()))
    var lengths = QrWords[W](unsafe_from_address=Int(sizes.unsafe_ptr()))
    var word = QrWords[W](unsafe_from_address=Int(one.unsafe_ptr()))
    for c in range(n):  # small-loop(the order before the first step)
        order.unsafe_store(c, Int32(c))

    def load(c: Int) {imm x, imm w, imm lengths, imm m, imm n, imm parts}:
        pv_load(c, x, w, lengths, m, n, parts)

    def scale(c: Int) {imm w, imm lengths, imm word, imm m, imm parts}:
        pv_scale(c, w, lengths, word, m, parts)

    host_parallelize(load, n, m * n * parts)
    pv_top(lengths, word, n)
    comptime if COUNTS:
        pv_count_from(order, word, n, tolerance)
    host_parallelize(scale, n, m * n * parts)
    for j in range(min(min(m, n), steps)):  # driver-loop: over the pivots, each chosen after the pass before (module note)
        pv_choose[COUNTS](j, lengths, order, word, n)
        comptime if COUNTS:
            if Int(order.unsafe_load(n)) <= j:
                break  # (nothing longer than the tolerance is left: the steps after this one move nothing)

        def project(c: Int) {imm j, imm w, imm lengths, imm order, imm word, imm m, imm parts}:
            pv_project(c, j, w, lengths, order, word, m, parts)

        host_parallelize(project, n, 2 * m * n * parts)
    _ = len(held)  # read through their addresses above
    _ = len(sizes)
    _ = len(one)


# ---------------------------------------------------------------- the device column's kernels


from core.launch_words import launch_tid as _first


def pv_load_kernel[W: DType](x: QrWords[W], w: QrWords[W], lengths: QrWords[W], order: I32Ptr, m: Int64, n: Int64, parts: Int64):
    """A column a thread; the order before the first step."""
    var c = _first()
    while c < Int(n):
        pv_load(c, x, w, lengths, Int(m), Int(n), Int(parts))
        order.unsafe_store(c, Int32(c))
        c += Int(grid_dim.x) * Int(block_dim.x)


def pv_top_kernel[W: DType](lengths: QrWords[W], word: QrWords[W], n: Int64):
    """One thread."""
    pv_top(lengths, word, Int(n))


def pv_top_count_kernel[W: DType](lengths: QrWords[W], order: I32Ptr, word: QrWords[W], n: Int64, tolerance: Scalar[W]):
    """One thread: `pv_top_kernel` of a run with a tolerance."""
    pv_top(lengths, word, Int(n))
    pv_count_from(order, word, Int(n), tolerance)


def pv_scale_kernel[W: DType](w: QrWords[W], lengths: QrWords[W], word: QrWords[W], m: Int64, n: Int64, parts: Int64):
    """A column a thread."""
    var c = _first()
    while c < Int(n):
        pv_scale(c, w, lengths, word, Int(m), Int(parts))
        c += Int(grid_dim.x) * Int(block_dim.x)


def pv_choose_kernel[W: DType, COUNTS: Bool](j: Int64, lengths: QrWords[W], order: I32Ptr, word: QrWords[W], n: Int64):
    """One thread."""
    pv_choose[COUNTS](Int(j), lengths, order, word, Int(n))


def pv_project_kernel[W: DType](j: Int64, w: QrWords[W], lengths: QrWords[W], order: I32Ptr, word: QrWords[W], m: Int64, n: Int64, parts: Int64):
    """A column a thread."""
    var c = _first()
    while c < Int(n):
        pv_project(c, Int(j), w, lengths, order, word, Int(m), Int(parts))
        c += Int(grid_dim.x) * Int(block_dim.x)
