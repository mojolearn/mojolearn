# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE LINEAR ALGEBRA OF A LEAST-SQUARES ITERATION, ON THE LIBRARY'S OWN COLUMN (lane w1006, 2026-12-28; AGENTS.md part 2
"a GPU request is never silently served on the CPU"): the factorizations, the triangular solves and the products of the
trust-region methods behind root(method='lm'), leastsq, least_squares and curve_fit, for every shape of problem. Before,
one host thread did them: about n^3 operations an iteration and again at each trial of the damping.

THE MODEL of the current point is T, the triangle of the QR of [J | r] (n + 1 columns, a problem of fewer rows than that
filled up with rows of zeros, which change no R): its first n columns R have J^T J = R^T R, and the last holds Q^T r.
T is made where the rows are (optimize/lsq_device.mojo) and never leaves the column. (tr_solver='lsmr', which factors
nothing of its own, takes the same T of a problem of more points than unknowns, and else the rows [J | r] themselves:
`tri` False. The products below read either. And of a multiple-shooting fit its ROWS IN BLOCKS, optimize/shooting_cells.mojo: what a
row has and no zero, so that they grow as the segments do and not as their square: `blocks`, lane S2a, `measure` and `curves`.
They are FACTORED by blocks too, `chain`, optimize/shooting_chain.mojo: `measure`, `reset`, `damped` and `newton` are then that
elimination's, which starts from D and the two diagonal blocks each time and keeps no A. Its solves do not say the image J D s:
MH_IMAGE holds NaN, so DH_BENT is no number and the method asks `curves` for the step it takes, once a trial.)
With the unknowns scaled by a diagonal D, the iteration asks:

  measure   g = J^T r and the columns' norms, a thread a column of T; the scale from the norms where the caller asks
            (MINPACK's); then, for a problem without bounds, A = R D, which is triangular as it stands, and its solve
  reset     with bounds: A, the triangle of [R D; diag(sqrt(diag))]
  damped    the triangle of [A; sqrt(alpha) I] (2 n rows) and its solve: one trial of More's iteration
  newton    dogbox's step over the free columns, plain or with a ridge below them
  curves    (J D u) . (J D v) for up to three vectors: the quadratic terms of a step
  covariance  R^-1 R^-T, and of a Jacobian without full rank its generalized inverse, from the SVD of R

A SOLVE is the least-squares step s = A^-1 b, the vector q = A^-T s of the step length's derivative, and R D s, the
step's own image, so that the step a trial takes brings its quadratic term with it.

THE BODIES. The factorization is the tree's Householder QR (x_decomp/householder_qr.mojo; its host twin, whose answer is the
same words, in a CPU library); a triangular solve is optimize/lsq_whole.mojo's, in blocks of WHOLE_BLOCK unknowns; the SVD
is x_decomp/svd_full.mojo's one-sided Jacobi and the cut of its values x_decomp/pinv_cell.mojo's; what is new here is the
cells between them, one thread or host task a word, a column or a row, which both columns call. No second body of anything.
Where the unknowns are few, optimize/lsq_small.mojo runs these same cells one stage after another in one launch.

WHAT COMES HOME: nothing (lane w1328). The diagonal, s, q and the image, g and the norms, vectors of n words, and the
curves, six words, stay in the model's own buffers, where the method's stages read them (optimize/lsq_drive_cells.mojo, a
launch's arguments); the vectors an operation takes (D, the bounds' diagonal block, the vectors of `curves`, dogbox's
free columns) are read from the solve's strip where they lie (`LsqWords`). Before, each operation was handed host
vectors and read its own home. A covariance comes home for a host call, the answer.

A CPU library holds the same words in lists and runs the same cells across the host's workers. No state."""
from max.gpu.host import DeviceBuffer, DeviceContext

from checks.numerics import _nd_add, _nd_div, _nd_mul, _nd_nan
from core.device_lent import device_view  # lane w1328: a lent start copied into the strip where it lies
from core.device_zero import enqueue_fill
from core.host_column import host_items
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from optimize.linalg_body import PF, PI, opt_max, opt_min, opt_sqrt
from optimize.lsq_cells import lsq_at, lsq_ints_at
from optimize.lsq_device import LSQ_TPB, _ctx, _gid, _grid, _up
from optimize.lsq_point import lsq_host_factor
from optimize.lsq_whole import TRI_TURNED, TRI_UPPER, tri_solve_device, tri_solve_host
from optimize.lsq_drive_words import DV_HELD, dv_at
from optimize.shooting_cells import shoot_column_along, shoot_column_square, shoot_row_along, shoot_row_words  # lane S2a
from optimize.shooting_chain import SegmentFactor
from optimize.simplex_body import VF, VI, lp_chunks, lp_width
from optimize.words import OPT_WS_WORDS
from x_decomp.cells import X_DECOMP_SVD_SWEEPS, X_DECOMP_SVD_TOL
from x_decomp.householder_qr import QR_SLICE_ROWS_PER_COL, qr_factor, qr_split_enqueue
from x_decomp.pinv_cell import pinv_cutoff, pinv_rtol_default, pinv_weight
from x_decomp.svd_full import svd_of_r

# ---- the vectors of `home`, n words each
comptime MH_DIAGONAL = 0  # of the triangle solved
comptime MH_STEP = 1      # s
comptime MH_TURNED = 2    # q
comptime MH_IMAGE = 3     # R D s
comptime MH_GRADIENT = 4
comptime MH_NORMS = 5
comptime MH_PARTS = 6
#: the vectors `curves` takes at once, and the products of two of them: (u, v), u <= v, at v (v + 1) / 2 + u
comptime MODEL_IMAGES = 3
comptime MODEL_PAIRS = 6

# ---- the device's buffers (one word each for those a solve does not use)
comptime _M_T = 0
comptime _M_A = 1
comptime _M_ROWS = 2     # what a factorization is given, and destroys
comptime _M_C = 3
comptime _M_HOME = 4
comptime _M_D = 5
comptime _M_ROOTS = 6
comptime _M_TAU = 7
comptime _M_SLICES = 8
comptime _M_CURVES = 9   # the images, their chunks' sums, the products
comptime _M_STRIP = 10   # optimize/lsq_small.mojo's damped solves and its step

# ---- `strip` (optimize/lsq_small.mojo): a damped solve's four vectors as `home`'s, then these
comptime SS_GRADIENT = 4
comptime SS_STEP = 5
comptime SS_PARTS = 6


# ---------------------------------------------------------------- the cells


@always_inline
def model_column_scale(c: Float32, keep: Bool, last: Float32) -> Float32:
    """scipy's `compute_jac_scale` for a column of norm c: 1 / c, 1 for a zero column at first (`keep` False), then
    never above its last value."""
    if keep:
        return opt_min(last, _nd_div(Float32(1), c))
    return _nd_div(Float32(1), c) if c > Float32(0) else Float32(1)


@always_inline
def model_column_cell(t: VF, d: VF, home: VF, n: Int, k: Int, rows: Int, jac: Bool, keep: Bool):
    """Column k of T (`rows` of them hold it: k + 1 of a triangle): its entry of J^T r, its norm and, with `jac`, its scale
    (`d` holds the last one)."""
    var wide = n + 1
    var g = Float32(0)
    var c = Float32(0)
    for i in range(rows):  # the column's rows, ascending
        var v = t[i * wide + k]
        g = _nd_add(g, _nd_mul(v, t[i * wide + n]))
        c = _nd_add(c, _nd_mul(v, v))
    _model_column_said(d, home, n, k, g, c, jac, keep)


@always_inline
def _model_column_said(d: VF, home: VF, n: Int, k: Int, g: Float32, c: Float32, jac: Bool, keep: Bool):
    """Column k's entry g of J^T r and its square c where the stages read them."""
    var norm = opt_sqrt(c)
    home[MH_GRADIENT * n + k] = g
    home[MH_NORMS * n + k] = norm
    if jac:
        d[k] = model_column_scale(norm, keep, d[k])


@always_inline
def model_blocks_column_cell(h: PI, t: PF, d: VF, home: VF, n: Int, k: Int, jac: Bool, keep: Bool):
    """`model_column_cell` of rows in blocks (lane S2a)."""
    var wide = shoot_row_words(h)
    var g = shoot_column_along(h, t, t.unsafe_offset(wide - 1), wide, k)
    _model_column_said(d, home, n, k, g, shoot_column_square(h, t, k), jac, keep)


@always_inline
def model_scaled_word(t: VF, d: VF, n: Int, i: Int, j: Int) -> Float32:
    """Entry (i, j) of [R D | Q^T r]."""
    var wide = n + 1
    if j == n:
        return t[i * wide + n]
    if j < i:
        return Float32(0)
    return _nd_mul(t[i * wide + j], d[j])


@always_inline
def model_below_word(i: Int, j: Int, root: Float32) -> Float32:
    """Entry (i, j) of the diagonal block below a triangle, `root` row i's."""
    return root if i == j else Float32(0)


@always_inline
def model_free_word(t: VF, free: VI, n: Int, kept: Int, i: Int, c: Int, ridge: Float32) -> Float32:
    """Entry (i, c) of dogbox's system [R_free | -Q^T r] over the `kept` free columns, the ridge's block behind its n + 1
    rows."""
    if i > n:
        return model_below_word(i - n - 1, c, ridge)
    if c == kept:
        return -t[i * (n + 1) + n]
    var j = Int(free[c])
    return t[i * (n + 1) + j] if j >= i else Float32(0)


@always_inline
def model_image_word(t: VF, d: VF, u: VF, n: Int, i: Int, first: Int) -> Float32:
    """Entry i of R D u; `first` the row's first column that can hold something (i of a triangle, else 0)."""
    var acc = Float32(0)
    for k in range(first, n):  # the row's entries, ascending
        acc = _nd_add(acc, _nd_mul(t[i * (n + 1) + k], _nd_mul(d[k], u[k])))
    return acc


@always_inline
def model_load_cell(r: VF, home: VF, ld: Int, m: Int, k: Int):
    """Before a solve of the triangle at r (m unknowns, its right-hand side in column m): the diagonal, and b."""
    home[MH_DIAGONAL * m + k] = r[k * ld + k]
    home[MH_STEP * m + k] = r[k * ld + m]


@always_inline
def model_between_cell(t: VF, d: VF, home: VF, n: Int, u: Int):
    """Between the two solves: s once more, for the second to work in (u < n), and the image of s."""
    if u < n:
        home[MH_TURNED * n + u] = home[MH_STEP * n + u]
    else:
        home[MH_IMAGE * n + u - n] = model_image_word(t, d, home.words_from(MH_STEP * n), n, u - n, u - n)


@always_inline
def model_curve_part(images: VF, m: Int, t: Int) -> Float32:
    """Chunk t mod `chunks` of the product t / `chunks` (MODEL_PAIRS) of the images, m words each: THE BLOCKED FOLD
    (optimize/simplex_body.mojo `lp_width`), its terms ascending from +0."""
    var chunks = lp_chunks(m)
    var width = lp_width(m)
    var pair = t // chunks
    var c = t - pair * chunks
    var v = 0
    while (v + 1) * (v + 2) // 2 <= pair:  # small-loop(at most three vectors)
        v += 1
    var one = images.words_from((pair - v * (v + 1) // 2) * m)
    var other = images.words_from(v * m)
    var acc = Float32(0)
    for i in range(c * width, min(m, (c + 1) * width)):  # one chunk of the rows, ascending
        acc = _nd_add(acc, _nd_mul(one[i], other[i]))
    return acc


@always_inline
def model_curve_word(parts: VF, chunks: Int, pair: Int) -> Float32:
    """A product from its chunks' sums, ascending."""
    var acc = Float32(0)
    for c in range(chunks):  # the chunks, ascending
        acc = _nd_add(acc, parts[pair * chunks + c])
    return acc


@always_inline
def model_curve_words(m: Int) -> Int:
    """The words `curves` works in: the images, the chunks' sums, the products."""
    return MODEL_IMAGES * m + MODEL_PAIRS * lp_chunks(m) + MODEL_PAIRS


@always_inline
def model_weight_word(s: VF, n: Int, rows: Int, k: Int) -> Float32:
    """1 / s_k, 0 for a singular value scipy's rule drops: at most eps max(rows, n) of the greatest."""
    var most = Float32(0)
    for i in range(n):  # the singular values
        most = opt_max(most, s[i])
    return pinv_weight(s[k], pinv_cutoff(most, Float32(0), pinv_rtol_default(rows, n)))


@always_inline
def model_inverse_word(v: VF, w: VF, n: Int, i: Int, j: Int) -> Float32:
    """Entry (i, j) of V diag(w^2) V^T, the singular vectors the columns of v, ascending."""
    var acc = Float32(0)
    for k in range(n):  # the singular values
        acc = _nd_add(acc, _nd_mul(_nd_mul(v[i * n + k], w[k]), _nd_mul(v[j * n + k], w[k])))
    return acc


@always_inline
def model_product_word(x: VF, n: Int, i: Int, j: Int) -> Float32:
    """Entry (i, j) of R^-1 R^-T from X = R^-T (row major): column i of X against column j."""
    var acc = Float32(0)
    for k in range(max(i, j), n):  # (the entries above X's diagonal are zeros)
        acc = _nd_add(acc, _nd_mul(x[k * n + i], x[k * n + j]))
    return acc


# ---------------------------------------------------------------- the kernels


def model_column_kernel(t: PF, d: PF, home: PF, n: Int32, rows: Int32, jac: Int32, keep: Int32):
    """`rows` 0: T is a triangle."""
    var k = _gid()
    if k < Int(n):
        model_column_cell(t, d, home, Int(n), k, Int(rows) if rows != Int32(0) else k + 1, jac != Int32(0), keep != Int32(0))


def model_blocks_column_kernel(h: PI, t: PF, d: PF, home: PF, n: Int32, jac: Int32, keep: Int32):
    var k = _gid()
    if k < Int(n):
        model_blocks_column_cell(h, t, d, home, Int(n), k, jac != Int32(0), keep != Int32(0))


def model_blocks_images_kernel(h: PI, t: PF, d: PF, u: PF, dst: PF, n: Int32, m: Int32, total: Int64):
    """`model_images_kernel` of rows in blocks."""
    var e = _gid()
    if e < Int(total):
        var v = e // Int(m)
        dst[unsafe_offset=e] = shoot_row_along[True](h, t, u.unsafe_offset(v * Int(n)), d, e - v * Int(m))


def model_scaled_kernel(t: PF, d: PF, dst: PF, n: Int32):
    """[R D | Q^T r], n rows, a thread a word."""
    var e = _gid()
    var wide = Int(n) + 1
    if e < Int(n) * wide:
        var i = e // wide
        var a = VF(dst)
        a[e] = model_scaled_word(t, d, Int(n), i, e - i * wide)


def model_bounded_kernel(t: PF, d: PF, roots: PF, dst: PF, n: Int32):
    """[R D | Q^T r] over the diagonal block sqrt(diag) of the bounds, 2 n rows."""
    var e = _gid()
    var wide = Int(n) + 1
    if e >= 2 * Int(n) * wide:
        return
    var i = e // wide
    var j = e - i * wide
    var rows = VF(dst)
    if i < Int(n):
        rows[e] = model_scaled_word(t, d, Int(n), i, j)
    else:
        rows[e] = model_below_word(i - Int(n), j, opt_sqrt(VF(roots)[i - Int(n)]))


def model_damped_kernel(a: PF, dst: PF, n: Int32, root: Float32):
    """[A | b] over sqrt(alpha) I, 2 n rows."""
    var e = _gid()
    var wide = Int(n) + 1
    if e >= 2 * Int(n) * wide:
        return
    var i = e // wide
    var rows = VF(dst)
    if i < Int(n):
        rows[e] = VF(a)[e]
    else:
        rows[e] = model_below_word(i - Int(n), e - i * wide, root)


def model_free_kernel(t: PF, free: MutPointer[Int32, MutAnyOrigin], dst: PF, n: Int32, kept: Int32, tall: Int32,
                      ridge: Float32):
    var e = _gid()
    var wide = Int(kept) + 1
    if e < Int(tall) * wide:
        var i = e // wide
        var rows = VF(dst)
        rows[e] = model_free_word(t, free, Int(n), Int(kept), i, e - i * wide, ridge)


def model_load_kernel(r: PF, home: PF, ld: Int32, m: Int32):
    var k = _gid()
    if k < Int(m):
        model_load_cell(r, home, Int(ld), Int(m), k)


def model_between_kernel(t: PF, d: PF, home: PF, n: Int32):
    var u = _gid()
    if u < 2 * Int(n):
        model_between_cell(t, d, home, Int(n), u)


def model_images_kernel(t: PF, d: PF, u: PF, dst: PF, n: Int32, m: Int32, tri: Int32, total: Int64):
    """Entry i of the image of vector v: thread v m + i."""
    var e = _gid()
    if e < Int(total):
        var v = e // Int(m)
        var i = e - v * Int(m)
        var images = VF(dst)
        images[e] = model_image_word(t, d, VF(u).words_from(v * Int(n)), Int(n), i, i if tri != Int32(0) else 0)


def model_curve_part_kernel(work: PF, m: Int32, total: Int64):
    var t = _gid()
    if t < Int(total):
        var parts = VF(work).words_from(MODEL_IMAGES * Int(m))
        parts[t] = model_curve_part(work, Int(m), t)


def model_curve_kernel(work: PF, m: Int32, pairs: Int32):
    var t = _gid()
    if t < Int(pairs):
        var parts = VF(work).words_from(MODEL_IMAGES * Int(m))
        var chunks = lp_chunks(Int(m))
        var said = parts.words_from(MODEL_PAIRS * chunks)
        said[t] = model_curve_word(parts, chunks, t)


def model_unit_kernel(dst: PF, r: PF, rdiag: PF, ld: Int64, n: Int64):
    """The n x n unit matrix, a thread a word, then the triangle's diagonal. (The parameter is not named as the host
    method `LsqModel.diagonal` is: tools/ops/check_metal_pointers.py follows names, and that method reads a host list
    by its address.)"""
    var e = _gid()
    var size = Int(n) * Int(n)
    if e < size:
        var i = e // Int(n)
        var x = VF(dst)
        x[e] = Float32(1) if e - i * Int(n) == i else Float32(0)
    elif e < size + Int(n):
        var k = e - size
        var to = VF(rdiag)
        to[k] = VF(r)[k * Int(ld) + k]


def model_product_kernel(x: PF, dst: PF, n: Int64, first: Int64, count: Int64):
    var t = _gid()
    if t < Int(count):
        var e = Int(first) + t
        var i = e // Int(n)
        var c = VF(dst)
        c[e] = model_product_word(x, Int(n), i, e - i * Int(n))


def model_square_kernel(t: PF, dst: PF, n: Int64):
    """R alone, n x n, a thread a word."""
    var e = _gid()
    if e < Int(n) * Int(n):
        var i = e // Int(n)
        var to = VF(dst)
        to[e] = VF(t)[i * (Int(n) + 1) + e - i * Int(n)]


def model_weight_kernel(s: PF, dst: PF, n: Int64, rows: Int64):
    var k = _gid()
    if k < Int(n):
        var w = VF(dst)
        w[k] = model_weight_word(s, Int(n), Int(rows), k)


def model_inverse_kernel(v: PF, w: PF, dst: PF, n: Int64, first: Int64, count: Int64):
    var t = _gid()
    if t < Int(count):
        var e = Int(first) + t
        var i = e // Int(n)
        var c = VF(dst)
        c[e] = model_inverse_word(v, w, Int(n), i, e - i * Int(n))


# ---------------------------------------------------------------- the model


@always_inline
def _at(words: List[Float32]) -> VF:
    """A list's words; its holder names it past the last use of them."""
    return VF(lsq_at(Int(words.unsafe_ptr())))


@always_inline
def _raw(mut buffer: DeviceBuffer[DType.float32]) -> PF:
    return buffer.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


struct LsqWords(Movable):
    """ONE SOLVE'S STRIP (lane w1328; optimize/lsq_drive_words.mojo) on the library's own column: `held`, a device buffer,
    in a GPU library, the list `words` in a CPU one; and the int32 words of dogbox's free columns, n of them, likewise. In
    a GPU library `words` is what was sent up at the solve's start: the upload reads it at the first wait, so it is kept
    to the solve's end, and nothing reads it again. The model's operations below take their vectors from here, where they
    lie: a copy on the device in the place of an upload."""

    var n: Int
    var words: List[Float32]
    var free: List[Int32]
    var held: List[DeviceBuffer[DType.float32]]
    var held_free: List[DeviceBuffer[DType.int32]]

    def __init__(out self, n: Int, var words: List[Float32]) raises:
        """`words`: the strip as the host wrote it (the settings, the bounds, the scale, a host start). Enqueued."""
        self.n = n
        self.words = words^
        self.free = List[Int32](length=max(n, 1), fill=Int32(0))
        self.held = List[DeviceBuffer[DType.float32]]()
        self.held_free = List[DeviceBuffer[DType.int32]]()
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            var ctx = _ctx()
            self.held.append(_up(ctx, Int(self.words.unsafe_ptr()), len(self.words)))
            self.held_free.append(ctx.enqueue_create_buffer[DType.int32](max(n, 1)))

    @always_inline
    def host_at(self, first: Int) -> PF:
        """In a CPU library: the words from `first` on. (Named so that no kernel's local shares its name: lane w1328
        called it `at`, and the merge check `metalptr`, which follows names, reached `lsq_at` through it.)"""
        return lsq_at(Int(self.words.unsafe_ptr())).unsafe_offset(first)

    def view(self, first: Int, count: Int) raises -> DeviceBuffer[DType.float32]:
        """In a GPU library: `count` words from `first` on, for a copy on the device or a pass that takes its point as a
        buffer. The strip's own buffer outlives it."""
        var whole = self.held[0].copy()
        var part = whole.create_sub_buffer[DType.float32](first, count)
        return part^

    def lend(mut self, first: Int, address: Int, count: Int) raises:
        """In a GPU library: the `count` words that lie at device `address` (a start a session lent) copied over the
        strip's from `first` on, there. Enqueued; the lender keeps its words to the call's end."""
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            var ctx = _ctx()
            var source = device_view[DType.float32](ctx, address, count)
            var place = self.view(first, count)
            ctx.enqueue_copy(dst_buf=place, src_buf=source)
            _ = place^  # views: the strip and the lender's words outlive the next wait
            _ = source^

    def place(mut self, first: Int, mut src: DeviceBuffer[DType.float32], src_first: Int, count: Int) raises:
        """In a GPU library: `count` words of the device buffer `src` from `src_first` on copied over the strip's from
        `first` on, there (audit w1334: bounds a call was lent on the device, checked and placed there). Enqueued; the
        caller holds `src` to its next wait."""
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            var ctx = _ctx()
            var part = src.create_sub_buffer[DType.float32](src_first, count)
            var into = self.view(first, count)
            ctx.enqueue_copy(dst_buf=into, src_buf=part)
            _ = into^  # views: the strip and `src` outlive the next wait
            _ = part^

    def close(mut self):
        """The device words released (the caller drains the context)."""
        self.held = List[DeviceBuffer[DType.float32]]()
        self.held_free = List[DeviceBuffer[DType.int32]]()


struct LsqModel(Movable):
    """One solve's words (module note): `held` on the device in a GPU library, the lists in a CPU one; `home` the vectors
    of the last operation, MH_PARTS of n words, there too (`held[_M_HOME]`, or the list)."""

    var n: Int
    var m: Int        # T's rows, and whether they are a triangle's
    var tri: Bool
    var small: Bool   # a GPU library, few unknowns: the steps are optimize/lsq_small.mojo's
    var held: List[DeviceBuffer[DType.float32]]
    var t: List[Float32]
    var a: List[Float32]
    var rows: List[Float32]
    var c: List[Float32]
    var d: List[Float32]
    var work: List[Float32]   # a CPU library's words of `curves`
    var home: List[Float32]   # a CPU library's vectors of the last operation
    #: lane S2a: the description of T's rows in blocks (optimize/shooting_cells.mojo SH_*; empty: T is a matrix), and its words on the device
    var blocks: List[Int32]
    var held_blocks: List[DeviceBuffer[DType.int32]]
    #: such rows' factorizations (one, or none where the method asks for products alone); whether the last `reset` put the bounds'
    #: diagonal block below them, and that block in a CPU library (a GPU library's: `held[_M_ROOTS]`)
    var chain: List[SegmentFactor]
    var boxed: Bool
    var box: List[Float32]

    def __init__(out self):
        self.chain = List[SegmentFactor]()
        self.boxed = False
        self.box = List[Float32]()
        self.blocks = List[Int32]()
        self.held_blocks = List[DeviceBuffer[DType.int32]]()
        self.n = 0
        self.m = 0
        self.tri = True
        self.small = False
        self.held = List[DeviceBuffer[DType.float32]]()
        self.t = List[Float32]()
        self.a = List[Float32]()
        self.rows = List[Float32]()
        self.c = List[Float32]()
        self.d = List[Float32]()
        self.work = List[Float32]()
        self.home = List[Float32]()

    def open_host(mut self, n: Int, m: Int, tri: Bool, factors: Bool) raises:
        """In a CPU library: the solve's words, made once (T comes with each linearization). `m`, `tri`: T's rows;
        `factors`: the operations that factor will be asked for."""
        self.n = n
        self.m = m
        self.tri = tri
        if factors and len(self.blocks) > 0:  # (once a solve, here and in `open_device`)
            self.chain.append(SegmentFactor(self.blocks))
            self.box = List[Float32](length=n, fill=Float32(0))
        elif factors:
            self.a = List[Float32](length=n * (n + 1), fill=Float32(0))
            self.rows = List[Float32](length=(2 * n + 1) * (n + 1), fill=Float32(0))
        self.d = List[Float32](length=n, fill=Float32(1))
        self.work = List[Float32](length=model_curve_words(m), fill=Float32(0))
        self.home = List[Float32](length=MH_PARTS * n, fill=Float32(0))
        if len(self.chain) > 0:
            for k in range(MH_IMAGE * n, (MH_IMAGE + 1) * n):  # small-loop(over the unknowns)
                self.home[k] = _nd_nan()

    def open_device(mut self, n: Int, m: Int, tri: Bool, factored: Bool, small: Bool,
                    block: DeviceBuffer[DType.float32]) raises:
        """In a GPU library: `block` is the buffer the linearizations leave T in. Enqueued; no wait."""
        var ctx = _ctx()
        var factors = factored and len(self.blocks) == 0
        if factored and not factors:
            self.chain.append(SegmentFactor(self.blocks))
        var wide = n + 1
        var tall = 2 * n + 1
        self.n = n
        self.m = m
        self.tri = tri
        self.small = small
        self.held.append(block.copy())
        self.held.append(ctx.enqueue_create_buffer[DType.float32](wide * wide if factors else 1))
        self.held.append(ctx.enqueue_create_buffer[DType.float32](tall * wide if factors else 1))
        self.held.append(ctx.enqueue_create_buffer[DType.float32](wide * wide if factors else 1))
        self.held.append(ctx.enqueue_create_buffer[DType.float32](MH_PARTS * n))
        self.held.append(ctx.enqueue_create_buffer[DType.float32](n))
        self.held.append(ctx.enqueue_create_buffer[DType.float32](n))
        self.held.append(ctx.enqueue_create_buffer[DType.float32](1))
        # a factorization over few free columns is cut into slices (`qr_slice_count`): at most tall wide /
        # QR_SLICE_ROWS_PER_COL words of their triangles, as optimize/nnls_device.mojo `_passive_room` counts them
        self.held.append(ctx.enqueue_create_buffer[DType.float32](
            max(tall * wide // QR_SLICE_ROWS_PER_COL, 1) if factors else 1))
        self.held.append(ctx.enqueue_create_buffer[DType.float32](model_curve_words(m)))
        self.held.append(ctx.enqueue_create_buffer[DType.float32](SS_PARTS * n if small else 1))
        if len(self.blocks) > 0:  # (once a solve: read by the copy to the solve's first wait, and held past it)
            var there = ctx.enqueue_create_buffer[DType.int32](len(self.blocks))
            ctx.enqueue_copy(dst_buf=there, src_ptr=self.blocks.unsafe_ptr())
            self.held_blocks.append(there^)
        if len(self.chain) > 0:
            var home = self.held[_M_HOME].copy()
            var image = home.create_sub_buffer[DType.float32](MH_IMAGE * n, n)
            enqueue_fill(ctx, image, _nd_nan())
            _ = image^  # a view: the model's words outlive the next wait
            _ = home^

    def close(mut self):
        """The device words released (the caller drains the context)."""
        self.chain = List[SegmentFactor]()
        self.held = List[DeviceBuffer[DType.float32]]()
        self.held_blocks = List[DeviceBuffer[DType.int32]]()

    # ---- the operations (lane w1328: every vector they take is read from the solve's strip where it lies, and what
    # they make stays in the model's own words: nothing is sent up or read home)

    def diagonal(mut self, src: LsqWords, first: Int) raises:
        """D = the n words of the strip from `first` on, for the operations below. Enqueued."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var given = src.host_at(first)
            for k in range(self.n):  # small-loop(over the unknowns)
                self.d[k] = given[unsafe_offset=k]
        else:
            var ctx = _ctx()
            var d = self.held[_M_D].copy()
            var part = src.view(first, self.n)
            ctx.enqueue_copy(dst_buf=d, src_buf=part)
            _ = part^  # a view: the strip outlives the next wait
            _ = d^

    def measure(mut self, jac: Bool, keep: Bool, solve: Bool) raises:
        """After a new T, D where `diagonal` left it: MH_GRADIENT and MH_NORMS; with `jac`, D from the norms and itself;
        with `solve`, A = R D and its solve too. `home` is read where it lies by the stage that follows
        (optimize/lsq_drive.mojo). Enqueued."""
        var n = self.n
        if len(self.blocks) > 0:  # (one length test a linearization)
            self._measure_blocks(jac, keep)
            if len(self.chain) > 0:
                self._chain_open()
                if solve:
                    self.boxed = False
                    self._chain_solve(Float32(0))
            return
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var t = _at(self.t)
            var d = _at(self.d)
            var home = _at(self.home)
            var rows = 0 if self.tri else self.m

            def column(k: Int) {imm t, imm d, imm home, imm n, imm rows, imm jac, imm keep}:
                model_column_cell(t, d, home, n, k, rows if rows > 0 else k + 1, jac, keep)

            host_items(column, n, n * max(rows, n))
            if solve:
                var a = _at(self.a)

                def scaled(i: Int) {imm t, imm d, imm a, imm n}:
                    for j in range(n + 1):  # one row
                        a[i * (n + 1) + j] = model_scaled_word(t, d, n, i, j)

                host_items(scaled, n, n * n)
                self._solve_host(Int(self.a.unsafe_ptr()))
        else:
            var ctx = _ctx()
            var t = self.held[_M_T].copy()
            var d = self.held[_M_D].copy()
            var home = self.held[_M_HOME].copy()
            var a = self.held[_M_A].copy()
            ctx.enqueue_function[model_column_kernel](
                _raw(t), _raw(d), _raw(home), Int32(n), Int32(0 if self.tri else self.m), Int32(1 if jac else 0),
                Int32(1 if keep else 0), grid_dim=(_grid(n), 1, 1), block_dim=(LSQ_TPB, 1, 1))
            if solve:
                ctx.enqueue_function[model_scaled_kernel](
                    _raw(t), _raw(d), _raw(a), Int32(n), grid_dim=(_grid(n * (n + 1)), 1, 1), block_dim=(LSQ_TPB, 1, 1))
                self._solve_device(ctx, a)
            _ = t^
            _ = d^
            _ = home^
            _ = a^

    def _measure_blocks(mut self, jac: Bool, keep: Bool) raises:
        """`measure` of rows in blocks (lane S2a), a thread or a host item a column. Enqueued."""
        var n = self.n
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var h_at = Int(self.blocks.unsafe_ptr())
            var t_at = Int(self.t.unsafe_ptr())
            var d = _at(self.d)
            var home = _at(self.home)

            def column(k: Int) {imm h_at, imm t_at, imm d, imm home, imm n, imm jac, imm keep}:
                model_blocks_column_cell(lsq_ints_at(h_at), lsq_at(t_at), d, home, n, k, jac, keep)

            host_items(column, n, len(self.t))
            _ = len(self.blocks)
            _ = len(self.t)
        else:
            var ctx = _ctx()
            var h = self.held_blocks[0].copy()
            var t = self.held[_M_T].copy()
            var d = self.held[_M_D].copy()
            var home = self.held[_M_HOME].copy()
            ctx.enqueue_function[model_blocks_column_kernel](
                h.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), _raw(t), _raw(d), _raw(home), Int32(n), Int32(1 if jac else 0),
                Int32(1 if keep else 0), grid_dim=(_grid(n), 1, 1), block_dim=(LSQ_TPB, 1, 1))
            _ = h^  # (the solve's own buffers, held to its end)
            _ = t^
            _ = d^
            _ = home^

    # ---- the rows in blocks, factored (module note, `chain`)

    def _blocks_at(mut self) raises -> Int:
        """The address of their description on this library's column."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return Int(self.blocks.unsafe_ptr())
        else:
            var h = self.held_blocks[0].copy()
            var address = Int(h.unsafe_ptr())
            _ = h^  # (the solve's own buffer, held to its end)
            return address

    def _held_at(mut self, which: Int) raises -> Int:
        """In a GPU library: the address of buffer `which` (_M_*)."""
        var words = self.held[which].copy()
        var address = Int(words.unsafe_ptr())
        _ = words^  # (the solve's own buffer, held to its end)
        return address

    def _chain_open(mut self) raises:
        """After a new T: the segments' triangles. Enqueued."""
        var h_at = self._blocks_at()
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            self.chain[0].compress(h_at, Int(self.t.unsafe_ptr()))
            _ = len(self.t)
        else:
            var t_at = self._held_at(_M_T)
            self.chain[0].compress(h_at, t_at)

    def _chain_solve(mut self, root: Float32) raises:
        """The solve of [J D; diag(diag)^1/2; root I], the middle block where `boxed`. Enqueued."""
        var h_at = self._blocks_at()
        var boxed = self.boxed
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            self.chain[0].solve(h_at, Int(self.d.unsafe_ptr()), Int(self.box.unsafe_ptr()), boxed, root, Int(self.home.unsafe_ptr()))
            _ = len(self.d)
            _ = len(self.box)
            _ = len(self.home)
        else:
            var d_at = self._held_at(_M_D)
            var box_at = self._held_at(_M_ROOTS)
            var home_at = self._held_at(_M_HOME)
            self.chain[0].solve(h_at, d_at, box_at, boxed, root, home_at)

    def _chain_newton(mut self, src: LsqWords, kept: Int, ridge: Float32) raises:
        """`newton` of rows in blocks: which unknowns are held is read from the strip. Enqueued."""
        var h_at = self._blocks_at()
        var first = dv_at(self.n, DV_HELD)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            self.chain[0].over_free(h_at, Int(src.host_at(first)), ridge, Int(src.free.unsafe_ptr()), kept, Int(self.home.unsafe_ptr()))
            _ = len(self.home)
        else:
            var strip = src.held[0].copy()
            var columns = src.held_free[0].copy()
            var home_at = self._held_at(_M_HOME)
            self.chain[0].over_free(h_at, Int(strip.unsafe_ptr()) + 4 * first, ridge, Int(columns.unsafe_ptr()), kept, home_at)
            _ = strip^  # (the solve's own buffers, held to its end)
            _ = columns^

    def reset(mut self, src: LsqWords, d_first: Int, diag_first: Int) raises:
        """With bounds: D the strip's n words from `d_first`, and A the triangle of [R D; diag(sqrt(diag))], diag the n
        words from `diag_first`, then its solve. Enqueued."""
        self.diagonal(src, d_first)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            if len(self.chain) > 0:  # (one length test an iteration, here and in the other column)
                var given = src.host_at(diag_first)
                for k in range(self.n):  # small-loop(over the unknowns)
                    self.box[k] = given[unsafe_offset=k]
                self.boxed = True
                self._chain_solve(Float32(0))
                return
            self._reset_host(src.host_at(diag_first))
        else:
            var ctx = _ctx()
            var roots = self.held[_M_ROOTS].copy()
            var part = src.view(diag_first, self.n)
            ctx.enqueue_copy(dst_buf=roots, src_buf=part)
            if len(self.chain) > 0:
                self.boxed = True
                self._chain_solve(Float32(0))
            else:
                self._reset_device(ctx)
            _ = part^  # a view: the strip outlives the next wait
            _ = roots^

    def _reset_host(mut self, diag: PF) raises:
        """`reset` in a CPU library, behind D."""
        var n = self.n
        var t = _at(self.t)
        var d = _at(self.d)
        var rows = _at(self.rows)
        var roots = VF(diag)

        def stack(i: Int) {imm t, imm d, imm rows, imm roots, imm n}:
            for j in range(n + 1):  # one row
                if i < n:
                    rows[i * (n + 1) + j] = model_scaled_word(t, d, n, i, j)
                else:
                    rows[i * (n + 1) + j] = model_below_word(i - n, j, opt_sqrt(roots[i - n]))

        host_items(stack, 2 * n, 2 * n * n)
        self.a = lsq_host_factor(self.rows, 2 * n, n + 1)
        self._solve_host(Int(self.a.unsafe_ptr()))

    def _reset_device(mut self, ctx: DeviceContext) raises:
        """`reset` in a GPU library, behind D and the roots' copy. Enqueued."""
        var n = self.n
        var t = self.held[_M_T].copy()
        var d = self.held[_M_D].copy()
        var roots = self.held[_M_ROOTS].copy()
        var rows = self.held[_M_ROWS].copy()
        var a = self.held[_M_A].copy()
        ctx.enqueue_function[model_bounded_kernel](
            _raw(t), _raw(d), _raw(roots), _raw(rows), Int32(n), grid_dim=(_grid(2 * n * (n + 1)), 1, 1),
            block_dim=(LSQ_TPB, 1, 1))
        self._factor(ctx, a)
        self._solve_device(ctx, a)
        _ = t^
        _ = d^
        _ = roots^
        _ = rows^
        _ = a^

    def damped(mut self, root: Float32) raises:
        """The triangle of [A; root I] and its solve (`root` the square root of the damping). Enqueued."""
        if len(self.chain) > 0:  # (one length test a damped factorization)
            self._chain_solve(root)
            return
        var n = self.n
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var a = _at(self.a)
            var rows = _at(self.rows)

            def stack(i: Int) {imm a, imm rows, imm n, imm root}:
                for j in range(n + 1):  # one row
                    rows[i * (n + 1) + j] = a[i * (n + 1) + j] if i < n else model_below_word(i - n, j, root)

            host_items(stack, 2 * n, 2 * n * n)
            self.c = lsq_host_factor(self.rows, 2 * n, n + 1)
            self._solve_host(Int(self.c.unsafe_ptr()))
        else:
            var ctx = _ctx()
            var a = self.held[_M_A].copy()
            var rows = self.held[_M_ROWS].copy()
            var c = self.held[_M_C].copy()
            ctx.enqueue_function[model_damped_kernel](
                _raw(a), _raw(rows), Int32(n), root, grid_dim=(_grid(2 * n * (n + 1)), 1, 1), block_dim=(LSQ_TPB, 1, 1))
            self._factor(ctx, c)
            self._solve_device(ctx, c)
            _ = a^
            _ = rows^
            _ = c^

    def newton(mut self, src: LsqWords, kept: Int, ridge: Float32) raises:
        """The least |R_free p + Q^T r| over the `kept` columns whose numbers are the first int32 words of the strip's
        free columns, with `ridge` I below them where it is not 0: the first `kept` words of `home` are the triangle's
        diagonal, the next `kept` are p. `qr_factor` waits where so few columns are free that the rows are cut into
        slices."""
        if len(self.chain) > 0:  # (one length test a solve)
            self._chain_newton(src, kept, ridge)
            return
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            self._newton_host(Int(src.free.unsafe_ptr()), kept, ridge)
        else:
            var columns = src.held_free[0].copy()
            self._newton_device(_ctx(), columns, kept, ridge)
            _ = columns^

    def _newton_host(mut self, free_at: Int, kept: Int, ridge: Float32) raises:
        """`newton` in a CPU library, the free columns' numbers at `free_at` (the caller's, alive for the call)."""
        var n = self.n
        var wide = kept + 1
        var tall = n + 1 + (kept if ridge != Float32(0) else 0)
        var t = _at(self.t)
        var rows = _at(self.rows)
        var columns = VI(MutPointer[Int32, MutAnyOrigin](unsafe_from_address=free_at))

        def gather(i: Int) {imm t, imm rows, imm columns, imm n, imm kept, imm wide, imm ridge}:
            for c in range(wide):  # one row
                rows[i * wide + c] = model_free_word(t, columns, n, kept, i, c, ridge)

        host_items(gather, tall, tall * wide)
        self.c = lsq_host_factor(self.rows, tall, wide)
        var r = _at(self.c)
        var home = _at(self.home)
        for k in range(kept):  # small-loop(over the free unknowns)
            model_load_cell(r, home, wide, kept, k)
        tri_solve_host[TRI_UPPER](Int(self.c.unsafe_ptr()), Int(home.words_from(MH_STEP * kept).raw()), wide, kept, 1)
        _ = len(self.home)

    def _newton_device(mut self, ctx: DeviceContext, mut columns: DeviceBuffer[DType.int32], kept: Int,
                       ridge: Float32) raises:
        """`newton` in a GPU library, the free columns' numbers in `columns`, which the caller holds to its next wait."""
        var n = self.n
        var wide = kept + 1
        var tall = n + 1 + (kept if ridge != Float32(0) else 0)
        var t = self.held[_M_T].copy()
        var rows = self.held[_M_ROWS].copy()
        var c = self.held[_M_C].copy()
        var slices = self.held[_M_SLICES].copy()
        var home = self.held[_M_HOME].copy()
        ctx.enqueue_function[model_free_kernel](
            _raw(t), columns.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), _raw(rows), Int32(n), Int32(kept),
            Int32(tall), ridge, grid_dim=(_grid(tall * wide), 1, 1), block_dim=(LSQ_TPB, 1, 1))
        _ = qr_factor(ctx, rows, slices, c, tall, wide)
        ctx.enqueue_function[model_load_kernel](_raw(c), _raw(home), Int32(wide), Int32(kept),
                                                grid_dim=(_grid(kept), 1, 1), block_dim=(LSQ_TPB, 1, 1))
        tri_solve_device[TRI_UPPER](ctx, _raw(c), _raw(home).unsafe_offset(MH_STEP * kept), wide, kept, 1)
        _ = t^
        _ = rows^
        _ = c^
        _ = slices^
        _ = home^

    def pairs_at(self) -> Int:
        """Where the products of `curves` lie in the model's words of them (`work`, `held[_M_CURVES]`)."""
        return MODEL_IMAGES * self.m + MODEL_PAIRS * lp_chunks(self.m)

    def curves(mut self, src: LsqWords, first: Int, count: Int) raises:
        """(R D u) . (R D v) of every two of the `count` vectors (at most MODEL_IMAGES) of n words that lie one behind
        another in the strip from `first` on, read there: (u, v), u <= v, at `pairs_at()` + v (v + 1) / 2 + u of the
        model's own words, where the stage that follows reads them (lane w1328). Enqueued; nothing read home."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            self._curves_host(VF(src.host_at(first)), count)
        else:
            var strip = src.held[0].copy()
            self._curves_device(_ctx(), _raw(strip).unsafe_offset(first), count)
            _ = strip^

    def _curves_host(mut self, u: VF, count: Int):
        """`curves` in a CPU library, the vectors at u: the products into `work` at `pairs_at()`."""
        var n = self.n
        var m = self.m
        var tri = self.tri
        var pairs = count * (count + 1) // 2
        var chunks = lp_chunks(m)
        var t = _at(self.t)
        var d = _at(self.d)
        var work = _at(self.work)
        var parts = work.words_from(MODEL_IMAGES * m)
        var said = parts.words_from(MODEL_PAIRS * chunks)

        def one(e: Int) {imm t, imm d, imm u, imm work, imm n, imm m, imm tri}:
            var v = e // m
            var i = e - v * m
            work[e] = model_image_word(t, d, u.words_from(v * n), n, i, i if tri else 0)

        if len(self.blocks) > 0:  # (lane S2a: one length test an operation)
            var h_at = Int(self.blocks.unsafe_ptr())

            def in_blocks(e: Int) {imm h_at, imm t, imm d, imm u, imm work, imm n, imm m}:
                var v = e // m
                work[e] = shoot_row_along[True](lsq_ints_at(h_at), t.raw(), u.words_from(v * n).raw(), d.raw(), e - v * m)

            host_items(in_blocks, count * m, count * len(self.t))
            _ = len(self.blocks)
        else:
            host_items(one, count * m, count * m * n)

        def part(e: Int) {imm work, imm parts, imm m}:
            parts[e] = model_curve_part(work, m, e)

        host_items(part, pairs * chunks, pairs * m)
        for pair in range(pairs):  # small-loop(at most six products)
            said[pair] = model_curve_word(parts, chunks, pair)
        _ = len(self.work)

    def _curves_device(mut self, ctx: DeviceContext, u: PF, count: Int) raises:
        """`curves` in a GPU library, the vectors at device u (the caller's, alive to its next wait). Enqueued."""
        var n = self.n
        var m = self.m
        var pairs = count * (count + 1) // 2
        var chunks = lp_chunks(m)
        var t = self.held[_M_T].copy()
        var d = self.held[_M_D].copy()
        var work = self.held[_M_CURVES].copy()
        if len(self.blocks) > 0:  # (lane S2a: one length test an operation)
            var h = self.held_blocks[0].copy()
            ctx.enqueue_function[model_blocks_images_kernel](
                h.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), _raw(t), _raw(d), u, _raw(work), Int32(n), Int32(m), Int64(count * m),
                grid_dim=(_grid(count * m), 1, 1), block_dim=(LSQ_TPB, 1, 1))
            _ = h^  # (the solve's own buffer, held to its end)
        else:
            ctx.enqueue_function[model_images_kernel](
                _raw(t), _raw(d), u, _raw(work), Int32(n), Int32(m), Int32(1 if self.tri else 0), Int64(count * m),
                grid_dim=(_grid(count * m), 1, 1), block_dim=(LSQ_TPB, 1, 1))
        ctx.enqueue_function[model_curve_part_kernel](_raw(work), Int32(m), Int64(pairs * chunks),
                                                      grid_dim=(_grid(pairs * chunks), 1, 1), block_dim=(LSQ_TPB, 1, 1))
        ctx.enqueue_function[model_curve_kernel](_raw(work), Int32(m), Int32(pairs), grid_dim=(1, 1, 1),
                                                 block_dim=(LSQ_TPB, 1, 1))
        _ = t^
        _ = d^
        _ = work^

    def covariance(mut self, dst: PF, mut diagonal: List[Float32]) raises:
        """R^-1 R^-T into dst (n x n, row major) and R's diagonal."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            triangle_covariance(self.t, self.n + 1, self.n, dst, diagonal)
        else:
            var t = self.held[_M_T].copy()
            _covariance_device(t, self.n + 1, self.n, dst, diagonal)
            _ = t^

    def covariance_there(mut self, address: Int, mut scratch: List[DeviceBuffer[DType.float32]]) raises:
        """In a GPU library: R^-1 R^-T (n x n, row major) into an answer's own device words at `address` (lane w1328:
        curve_fit's pcov and leastsq's cov_x of a call that keeps its answers): `_covariance_device`'s launches with the
        products written there; whether R has full rank is the solve's RANK stage's to say. Enqueued (audit w1334: it
        waited for itself, a second wait of a call that waits once for all its answers): the words it works in are
        appended to `scratch`, which the caller holds past that wait."""
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            var ctx = _ctx()
            var n = self.n
            var t = self.held[_M_T].copy()
            var x = ctx.enqueue_create_buffer[DType.float32](n * n)
            var own = ctx.enqueue_create_buffer[DType.float32](n)
            var c = device_view[DType.float32](ctx, address, n * n)
            _covariance_launches(ctx, t, n + 1, n, x, c, own)
            scratch.append(x^)
            scratch.append(own^)
            _ = t^  # (the solve's own buffer, held to its end)
            _ = c^  # a view: the words are the answer's own

    def pseudo_covariance_there(mut self, address: Int, points: Int) raises:
        """In a GPU library: `pseudo_covariance` into an answer's own device words at `address` (lane w1328). One wait."""
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            var ctx = _ctx()
            var c = device_view[DType.float32](ctx, address, self.n * self.n)
            self._pseudo_device(ctx, c, points)
            _ = c^  # a view: the words are the answer's own

    def _pseudo_device(mut self, ctx: DeviceContext, mut c: DeviceBuffer[DType.float32], points: Int) raises:
        """`pseudo_covariance` in a GPU library, into the n x n words of `c`; waits (the scratch is this call's)."""
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            var n = self.n
            var t = self.held[_M_T].copy()
            var square = ctx.enqueue_create_buffer[DType.float32](n * n)
            var v = ctx.enqueue_create_buffer[DType.float32](n * n)
            var s = ctx.enqueue_create_buffer[DType.float32](n)
            var w = ctx.enqueue_create_buffer[DType.float32](n)
            ctx.enqueue_function[model_square_kernel](_raw(t), _raw(square), Int64(n), grid_dim=(_grid(n * n), 1, 1),
                                                      block_dim=(LSQ_TPB, 1, 1))
            svd_of_r[False, True](ctx, square, v, s, n, X_DECOMP_SVD_SWEEPS, X_DECOMP_SVD_TOL)
            ctx.enqueue_function[model_weight_kernel](_raw(s), _raw(w), Int64(n), Int64(points),
                                                      grid_dim=(_grid(n), 1, 1), block_dim=(LSQ_TPB, 1, 1))
            var each = max(1, OPT_WS_WORDS // n)
            var first = 0
            while first < n * n:  # driver-loop: over the launch ranges of the entries (one unless the matrix is large)
                var count = min(each, n * n - first)
                ctx.enqueue_function[model_inverse_kernel](
                    _raw(v), _raw(w), _raw(c), Int64(n), Int64(first), Int64(count), grid_dim=(_grid(count), 1, 1),
                    block_dim=(LSQ_TPB, 1, 1))
                first += count
            ctx.synchronize()
            _ = t^
            _ = square^
            _ = v^
            _ = s^
            _ = w^

    def pseudo_covariance(mut self, dst: PF, points: Int) raises:
        """The Moore-Penrose inverse of J^T J into dst (n x n, row major), for a J without full rank: scipy's curve_fit after
        'trf' and 'dogbox'. J and R have the same singular values and right singular vectors, so it is V diag(1 / s^2) V^T
        over R's own, but for the values scipy's rule drops (`points` the residuals' count)."""
        var n = self.n
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            from x_decomp.pca_full_oracle import host_one_sided_jacobi_svd

            var square = List[Float32](length=n * n, fill=Float32(0))
            for i in range(n):  # small-loop(over the unknowns)
                for j in range(n):  # small-loop(over the unknowns)
                    square[i * n + j] = self.t[i * (n + 1) + j]
            var got = host_one_sided_jacobi_svd[skip_insignificant=True](square, n, X_DECOMP_SVD_SWEEPS, X_DECOMP_SVD_TOL)
            if not got.converged:
                raise Error("RuntimeError: mojolearn.optimize.curve_fit: the singular values of the Jacobian did not converge "
                            + "in " + String(X_DECOMP_SVD_SWEEPS) + " sweeps, so its covariance is not known")
            var weights = List[Float32](length=n, fill=Float32(0))
            for k in range(n):  # small-loop(over the singular values)
                weights[k] = model_weight_word(_at(got.s), n, points, k)
            var v = _at(got.v)
            var w = _at(weights)
            var c = VF(dst)

            def row(i: Int) {imm v, imm w, imm c, imm n}:
                for j in range(n):  # one row
                    c[i * n + j] = model_inverse_word(v, w, n, i, j)

            host_items(row, n, n * n * n)
            _ = len(got.v)
            _ = len(got.s)
            _ = len(weights)
        else:
            var ctx = _ctx()
            var c = ctx.enqueue_create_buffer[DType.float32](n * n)
            self._pseudo_device(ctx, c, points)
            ctx.enqueue_copy(dst_ptr=dst, src_buf=c)
            ctx.synchronize()
            _ = c^

    # ---- what they are made of

    def _factor(mut self, ctx: DeviceContext, mut dst: DeviceBuffer[DType.float32]) raises:
        """The triangle of the 2 n x (n + 1) rows in _M_ROWS, into dst. Enqueued: `qr_factor`'s own launches for a matrix
        of one slice, which 2 n rows of n + 1 columns always are (`qr_slice_count`), without its wait."""
        var rows = self.held[_M_ROWS].copy()
        var tau = self.held[_M_TAU].copy()
        qr_split_enqueue(ctx, _raw(rows), _raw(dst), _raw(tau), 2 * self.n, self.n + 1, self.n + 1, 1)
        _ = rows^  # (the solve's own buffers, held to its end)
        _ = tau^

    def _solve_device(mut self, ctx: DeviceContext, mut r: DeviceBuffer[DType.float32]) raises:
        """The first MH_GRADIENT vectors of the triangle in r (module note, A SOLVE). Enqueued."""
        var n = self.n
        var t = self.held[_M_T].copy()
        var d = self.held[_M_D].copy()
        var home = self.held[_M_HOME].copy()
        var h = _raw(home)
        ctx.enqueue_function[model_load_kernel](_raw(r), h, Int32(n + 1), Int32(n), grid_dim=(_grid(n), 1, 1),
                                                block_dim=(LSQ_TPB, 1, 1))
        tri_solve_device[TRI_UPPER](ctx, _raw(r), h.unsafe_offset(MH_STEP * n), n + 1, n, 1)
        ctx.enqueue_function[model_between_kernel](_raw(t), _raw(d), h, Int32(n), grid_dim=(_grid(2 * n), 1, 1),
                                                   block_dim=(LSQ_TPB, 1, 1))
        tri_solve_device[TRI_TURNED](ctx, _raw(r), h.unsafe_offset(MH_TURNED * n), n + 1, n, 1)
        _ = t^  # (the solve's own buffers, held to its end)
        _ = d^
        _ = home^

    def _solve_host(mut self, r_at: Int):
        """`_solve_device` in a CPU library, the triangle at r_at."""
        var n = self.n
        var r = VF(lsq_at(r_at))
        var t = _at(self.t)
        var d = _at(self.d)
        var home = _at(self.home)
        for k in range(n):  # small-loop(over the unknowns)
            model_load_cell(r, home, n + 1, n, k)
        tri_solve_host[TRI_UPPER](r_at, Int(home.words_from(MH_STEP * n).raw()), n + 1, n, 1)

        def between(u: Int) {imm t, imm d, imm home, imm n}:
            model_between_cell(t, d, home, n, u)

        host_items(between, 2 * n, n * n)
        tri_solve_host[TRI_TURNED](r_at, Int(home.words_from(MH_TURNED * n).raw()), n + 1, n, 1)
        _ = len(self.t)
        _ = len(self.d)
        _ = len(self.home)


# ---------------------------------------------------------------- a covariance


def triangle_covariance(r: List[Float32], ld: Int, n: Int, dst: PF, mut diagonal: List[Float32]) raises:
    """R^-1 R^-T into dst (n x n, row major) and R's diagonal, R the upper triangle of the n x n matrix in r (`ld` words
    between its rows): on the library's column."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var rows = _at(r)
        var x = List[Float32](length=n * n, fill=Float32(0))
        diagonal = List[Float32](length=n, fill=Float32(0))
        for k in range(n):  # small-loop(over the unknowns)
            x[k * n + k] = Float32(1)
            diagonal[k] = rows[k * ld + k]
        tri_solve_host[TRI_TURNED](Int(r.unsafe_ptr()), Int(x.unsafe_ptr()), ld, n, n)
        var inverse = _at(x)
        var c = VF(dst)

        def row(i: Int) {imm inverse, imm c, imm n}:
            for j in range(n):  # one row
                c[i * n + j] = model_product_word(inverse, n, i, j)

        host_items(row, n, n * n * n // 2)
        _ = len(r)
        _ = len(x)
    else:
        var ctx = _ctx()
        var up = _up(ctx, Int(r.unsafe_ptr()), len(r))
        _covariance_device(up, ld, n, dst, diagonal)
        _ = up^
        _ = len(r)


def _covariance_launches(ctx: DeviceContext, mut r: DeviceBuffer[DType.float32], ld: Int, n: Int,
                         mut x: DeviceBuffer[DType.float32], mut c: DeviceBuffer[DType.float32],
                         mut own: DeviceBuffer[DType.float32]) raises:
    """R^-1 R^-T of the triangle in r into c (n x n) and R's diagonal into `own`, x the n x n words it works in: the unit
    matrix solved against R^T, then the products, a thread an entry. Enqueued: the caller holds the four to its wait."""
    ctx.enqueue_function[model_unit_kernel](_raw(x), _raw(r), _raw(own), Int64(ld), Int64(n),
                                            grid_dim=(_grid(n * n + n), 1, 1), block_dim=(LSQ_TPB, 1, 1))
    tri_solve_device[TRI_TURNED](ctx, _raw(r), _raw(x), ld, n, n)
    var each = max(1, OPT_WS_WORDS // n)
    var first = 0
    while first < n * n:  # driver-loop: over the launch ranges of the entries (one unless the matrix is large)
        var count = min(each, n * n - first)
        ctx.enqueue_function[model_product_kernel](_raw(x), _raw(c), Int64(n), Int64(first), Int64(count),
                                                   grid_dim=(_grid(count), 1, 1), block_dim=(LSQ_TPB, 1, 1))
        first += count


def _covariance_device(mut r: DeviceBuffer[DType.float32], ld: Int, n: Int, dst: PF, mut diagonal: List[Float32]) raises:
    """`triangle_covariance` of a triangle on the device: the unit matrix solved against R^T, a thread a column of a block and
    a thread an entry behind it, then the products, a thread an entry; one wait."""
    var ctx = _ctx()
    var x = ctx.enqueue_create_buffer[DType.float32](n * n)
    var c = ctx.enqueue_create_buffer[DType.float32](n * n)
    var own = ctx.enqueue_create_buffer[DType.float32](n)
    diagonal = List[Float32](length=n, fill=Float32(0))
    _covariance_launches(ctx, r, ld, n, x, c, own)
    ctx.enqueue_copy(dst_ptr=dst, src_buf=c)
    ctx.enqueue_copy(dst_ptr=diagonal.unsafe_ptr(), src_buf=own)
    ctx.synchronize()
    _ = x^
    _ = c^
    _ = own^
