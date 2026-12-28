# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE LINEAR ALGEBRA OF A LEAST-SQUARES ITERATION, ON THE LIBRARY'S OWN COLUMN (lane w1006, 2026-12-28; AGENTS.md part 2
"a GPU request is never silently served on the CPU"): the factorizations, the triangular solves and the products of the
trust-region methods behind root(method='lm'), leastsq, least_squares and curve_fit, for every shape of problem. Before,
one host thread did them: about n^3 operations an iteration and again at each trial of the damping.

THE MODEL of the current point is T, the triangle of the QR of [J | r] (n + 1 columns, a problem of fewer rows than that
filled up with rows of zeros, which change no R): its first n columns R have J^T J = R^T R, and the last holds Q^T r.
T is made where the rows are (optimize/lsq_device.mojo `lsq_device_triangle`) and never leaves the column. With the
unknowns scaled by a diagonal D, the iteration asks:

  measure   g = J^T r and the columns' norms, a thread a column of T; the scale from the norms where the caller asks
            (MINPACK's); then, for a problem without bounds, A = R D, which is triangular as it stands, and its solve
  reset     with bounds: A, the triangle of [R D; diag(sqrt(diag))]
  damped    the triangle of [A; sqrt(alpha) I] (2 n rows) and its solve: one trial of More's iteration
  newton    dogbox's step over the free columns, plain or with a ridge below them
  images    R D u for up to three vectors u: the quadratic term of a step
  covariance  R^-1 R^-T

A SOLVE is the least-squares step s = A^-1 b, the vector q = A^-T s of the step length's derivative, and R D s, the
step's own image, so that the step a trial takes brings its quadratic term with it.

THE BODIES. The factorization is the tree's Householder QR (x_decomp/householder_qr.mojo; its host twin, whose answer is the
same words, in a CPU library); a triangular solve is optimize/lsq_whole.mojo's, in blocks of WHOLE_BLOCK unknowns; what is
new here is the cells between them, one thread or host task a word, a column or a row, which both columns call. No second
body of anything.

WHAT COMES HOME: the diagonal, s, q and the image, g and the norms: vectors of n words, one read an operation, which the
trust-region method (optimize/lsq_body.mojo) reads its scalars from. No matrix comes home but a covariance, the answer.

A CPU library holds the same words in lists and runs the same cells across the host's workers. No state."""
from max.gpu.host import DeviceBuffer, DeviceContext

from checks.numerics import _nd_add, _nd_div, _nd_mul
from core.host_column import host_items
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from optimize.linalg_body import PF, opt_min, opt_sqrt
from optimize.lsq_cells import lsq_at
from optimize.lsq_device import LSQ_TPB, _ctx, _gid, _grid, _up
from optimize.lsq_point import lsq_host_factor
from optimize.lsq_whole import TRI_TURNED, TRI_UPPER, tri_solve_device, tri_solve_host
from optimize.nnls_device import _passive_up
from optimize.simplex_body import VF, VI
from optimize.words import OPT_WS_WORDS
from x_decomp.householder_qr import QR_SLICE_ROWS_PER_COL, qr_factor, qr_split_enqueue

# ---- the vectors of `home`, n words each
comptime MH_DIAGONAL = 0  # of the triangle solved
comptime MH_STEP = 1      # s
comptime MH_TURNED = 2    # q
comptime MH_IMAGE = 3     # R D s
comptime MH_GRADIENT = 4
comptime MH_NORMS = 5
comptime MH_PARTS = 6
#: the vectors `images` takes at once
comptime MODEL_IMAGES = 3

# ---- the device's buffers
comptime _M_T = 0
comptime _M_A = 1
comptime _M_ROWS = 2     # what a factorization is given, and destroys
comptime _M_C = 3
comptime _M_HOME = 4
comptime _M_D = 5
comptime _M_ROOTS = 6
comptime _M_TAU = 7
comptime _M_SLICES = 8


# ---------------------------------------------------------------- the cells


@always_inline
def model_column_scale(c: Float32, keep: Bool, last: Float32) -> Float32:
    """scipy's `compute_jac_scale` for a column of norm c: 1 / c, 1 for a zero column at first (`keep` False), then
    never above its last value."""
    if keep:
        return opt_min(last, _nd_div(Float32(1), c))
    return _nd_div(Float32(1), c) if c > Float32(0) else Float32(1)


@always_inline
def model_column_cell(t: VF, d: VF, home: VF, n: Int, k: Int, jac: Bool, keep: Bool):
    """Column k of T: its entry of J^T r, its norm and, with `jac`, its scale (`d` holds the last one)."""
    var wide = n + 1
    var g = Float32(0)
    var c = Float32(0)
    for i in range(k + 1):  # the column's rows down to the diagonal, ascending
        var v = t[i * wide + k]
        g = _nd_add(g, _nd_mul(v, t[i * wide + n]))
        c = _nd_add(c, _nd_mul(v, v))
    var norm = opt_sqrt(c)
    home[MH_GRADIENT * n + k] = g
    home[MH_NORMS * n + k] = norm
    if jac:
        d[k] = model_column_scale(norm, keep, d[k])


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
def model_image_word(t: VF, d: VF, u: VF, n: Int, i: Int) -> Float32:
    """Entry i of R D u."""
    var acc = Float32(0)
    for k in range(i, n):  # the row's entries from the diagonal on, ascending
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
        home[MH_IMAGE * n + u - n] = model_image_word(t, d, home.words_from(MH_STEP * n), n, u - n)


@always_inline
def model_product_word(x: VF, n: Int, i: Int, j: Int) -> Float32:
    """Entry (i, j) of R^-1 R^-T from X = R^-T (row major): column i of X against column j."""
    var acc = Float32(0)
    for k in range(max(i, j), n):  # (the entries above X's diagonal are zeros)
        acc = _nd_add(acc, _nd_mul(x[k * n + i], x[k * n + j]))
    return acc


# ---------------------------------------------------------------- the kernels


def model_column_kernel(t: PF, d: PF, home: PF, n: Int32, jac: Int32, keep: Int32):
    var k = _gid()
    if k < Int(n):
        model_column_cell(t, d, home, Int(n), k, jac != Int32(0), keep != Int32(0))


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


def model_images_kernel(t: PF, d: PF, u: PF, dst: PF, n: Int32, count: Int32):
    """Entry i of the image of vector v: thread v n + i."""
    var e = _gid()
    if e < Int(n) * Int(count):
        var v = e // Int(n)
        var images = VF(dst)
        images[e] = model_image_word(t, d, VF(u).words_from(v * Int(n)), Int(n), e - v * Int(n))


def model_unit_kernel(dst: PF, r: PF, diagonal: PF, ld: Int64, n: Int64):
    """The n x n unit matrix, a thread a word, then the triangle's diagonal."""
    var e = _gid()
    var size = Int(n) * Int(n)
    if e < size:
        var i = e // Int(n)
        var x = VF(dst)
        x[e] = Float32(1) if e - i * Int(n) == i else Float32(0)
    elif e < size + Int(n):
        var k = e - size
        var to = VF(diagonal)
        to[k] = VF(r)[k * Int(ld) + k]


def model_product_kernel(x: PF, dst: PF, n: Int64, first: Int64, count: Int64):
    var t = _gid()
    if t < Int(count):
        var e = Int(first) + t
        var i = e // Int(n)
        var c = VF(dst)
        c[e] = model_product_word(x, Int(n), i, e - i * Int(n))


# ---------------------------------------------------------------- the model


@always_inline
def _at(words: List[Float32]) -> VF:
    """A list's words; its holder names it past the last use of them."""
    return VF(lsq_at(Int(words.unsafe_ptr())))


@always_inline
def _raw(mut buffer: DeviceBuffer[DType.float32]) -> PF:
    return buffer.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


struct LsqModel(Movable):
    """One solve's words (module note): `held` on the device in a GPU library, the lists in a CPU one; `home` the vectors
    of the last operation, MH_PARTS of n words, on the host in both."""

    var n: Int
    var held: List[DeviceBuffer[DType.float32]]
    var t: List[Float32]
    var a: List[Float32]
    var rows: List[Float32]
    var c: List[Float32]
    var d: List[Float32]
    var home: List[Float32]

    def __init__(out self):
        self.n = 0
        self.held = List[DeviceBuffer[DType.float32]]()
        self.t = List[Float32]()
        self.a = List[Float32]()
        self.rows = List[Float32]()
        self.c = List[Float32]()
        self.d = List[Float32]()
        self.home = List[Float32]()

    def open_host(mut self, n: Int):
        """In a CPU library: the solve's words, made once (the triangle comes with each linearization)."""
        self.n = n
        self.a = List[Float32](length=n * (n + 1), fill=Float32(0))
        self.rows = List[Float32](length=(2 * n + 1) * (n + 1), fill=Float32(0))
        self.d = List[Float32](length=n, fill=Float32(1))
        self.home = List[Float32](length=MH_PARTS * n, fill=Float32(0))

    def open_device(mut self, n: Int, triangle: DeviceBuffer[DType.float32]) raises:
        """In a GPU library: `triangle` is the buffer the linearizations leave T in. Enqueued; no wait."""
        var ctx = _ctx()
        var wide = n + 1
        var tall = 2 * n + 1
        self.n = n
        self.held.append(triangle.copy())
        self.held.append(ctx.enqueue_create_buffer[DType.float32](wide * wide))
        self.held.append(ctx.enqueue_create_buffer[DType.float32](tall * wide))
        self.held.append(ctx.enqueue_create_buffer[DType.float32](wide * wide))
        self.held.append(ctx.enqueue_create_buffer[DType.float32](MH_PARTS * n))
        self.held.append(ctx.enqueue_create_buffer[DType.float32](n))
        self.held.append(ctx.enqueue_create_buffer[DType.float32](n))
        self.held.append(ctx.enqueue_create_buffer[DType.float32](1))
        # a factorization over few free columns is cut into slices (`qr_slice_count`): at most tall wide /
        # QR_SLICE_ROWS_PER_COL words of their triangles, as optimize/nnls_device.mojo `_passive_room` counts them
        self.held.append(ctx.enqueue_create_buffer[DType.float32](max(tall * wide // QR_SLICE_ROWS_PER_COL, 1)))
        self.home = List[Float32](length=MH_PARTS * n, fill=Float32(0))

    def close(mut self):
        """The device words released (the caller drains the context)."""
        self.held = List[DeviceBuffer[DType.float32]]()

    # ---- the operations

    def measure(mut self, scale: PF, jac: Bool, keep: Bool, solve: Bool) raises:
        """After a new T: MH_GRADIENT and MH_NORMS; D from `scale` (n words of the caller's, alive for the call), or with
        `jac` from the norms and it; with `solve`, A = R D and its solve too."""
        var n = self.n
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var t = _at(self.t)
            var d = _at(self.d)
            var home = _at(self.home)
            for k in range(n):  # small-loop(over the unknowns)
                d[k] = scale[unsafe_offset=k]

            def column(k: Int) {imm t, imm d, imm home, imm n, imm jac, imm keep}:
                model_column_cell(t, d, home, n, k, jac, keep)

            host_items(column, n, n * n)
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
            ctx.enqueue_copy(dst_buf=d, src_ptr=scale)
            ctx.enqueue_function[model_column_kernel](
                _raw(t), _raw(d), _raw(home), Int32(n), Int32(1 if jac else 0), Int32(1 if keep else 0),
                grid_dim=(_grid(n), 1, 1), block_dim=(LSQ_TPB, 1, 1))
            if solve:
                ctx.enqueue_function[model_scaled_kernel](
                    _raw(t), _raw(d), _raw(a), Int32(n), grid_dim=(_grid(n * (n + 1)), 1, 1), block_dim=(LSQ_TPB, 1, 1))
                self._solve_device(ctx, a)
                self._read(ctx, 0, MH_PARTS * n)
            else:
                self._read(ctx, MH_GRADIENT * n, 2 * n)
            _ = t^
            _ = d^
            _ = home^
            _ = a^

    def reset(mut self, d_at: PF, diag: PF) raises:
        """With bounds: D = diag(d_at) and A the triangle of [R D; diag(sqrt(diag))], then its solve."""
        var n = self.n
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var t = _at(self.t)
            var d = _at(self.d)
            var rows = _at(self.rows)
            var roots = VF(diag)
            for k in range(n):  # small-loop(over the unknowns)
                d[k] = d_at[unsafe_offset=k]

            def stack(i: Int) {imm t, imm d, imm rows, imm roots, imm n}:
                for j in range(n + 1):  # one row
                    if i < n:
                        rows[i * (n + 1) + j] = model_scaled_word(t, d, n, i, j)
                    else:
                        rows[i * (n + 1) + j] = model_below_word(i - n, j, opt_sqrt(roots[i - n]))

            host_items(stack, 2 * n, 2 * n * n)
            self.a = lsq_host_factor(self.rows, 2 * n, n + 1)
            self._solve_host(Int(self.a.unsafe_ptr()))
        else:
            var ctx = _ctx()
            var t = self.held[_M_T].copy()
            var d = self.held[_M_D].copy()
            var roots = self.held[_M_ROOTS].copy()
            var rows = self.held[_M_ROWS].copy()
            var a = self.held[_M_A].copy()
            ctx.enqueue_copy(dst_buf=d, src_ptr=d_at)
            ctx.enqueue_copy(dst_buf=roots, src_ptr=diag)
            ctx.enqueue_function[model_bounded_kernel](
                _raw(t), _raw(d), _raw(roots), _raw(rows), Int32(n), grid_dim=(_grid(2 * n * (n + 1)), 1, 1),
                block_dim=(LSQ_TPB, 1, 1))
            self._factor(ctx, a)
            self._solve_device(ctx, a)
            self._read(ctx, 0, MH_GRADIENT * n)
            _ = t^
            _ = d^
            _ = roots^
            _ = rows^
            _ = a^

    def damped(mut self, root: Float32) raises:
        """The triangle of [A; root I] and its solve (`root` the square root of the damping)."""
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
            self._read(ctx, 0, MH_GRADIENT * n)
            _ = a^
            _ = rows^
            _ = c^

    def newton(mut self, free: List[Int32], ridge: Float32) raises:
        """The least |R_free p + Q^T r| over the f columns in `free`, with `ridge` I below them where it is not 0: the first
        f words of `home` are the triangle's diagonal, the next f are p."""
        var n = self.n
        var kept = len(free)
        var wide = kept + 1
        var tall = n + 1 + (kept if ridge != Float32(0) else 0)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var t = _at(self.t)
            var rows = _at(self.rows)
            var columns = VI(MutPointer[Int32, MutAnyOrigin](unsafe_from_address=Int(free.unsafe_ptr())))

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
            _ = len(free)
            _ = len(self.home)
        else:
            var ctx = _ctx()
            var t = self.held[_M_T].copy()
            var rows = self.held[_M_ROWS].copy()
            var c = self.held[_M_C].copy()
            var slices = self.held[_M_SLICES].copy()
            var home = self.held[_M_HOME].copy()
            var columns = _passive_up(ctx, free)
            ctx.enqueue_function[model_free_kernel](
                _raw(t), columns.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), _raw(rows), Int32(n), Int32(kept),
                Int32(tall), ridge, grid_dim=(_grid(tall * wide), 1, 1), block_dim=(LSQ_TPB, 1, 1))
            _ = qr_factor(ctx, rows, slices, c, tall, wide)
            ctx.enqueue_function[model_load_kernel](_raw(c), _raw(home), Int32(wide), Int32(kept),
                                                    grid_dim=(_grid(kept), 1, 1), block_dim=(LSQ_TPB, 1, 1))
            tri_solve_device[TRI_UPPER](ctx, _raw(c), _raw(home).unsafe_offset(MH_STEP * kept), wide, kept, 1)
            self._read(ctx, 0, 2 * kept)
            _ = t^
            _ = rows^
            _ = c^
            _ = slices^
            _ = home^
            _ = columns^
            _ = len(free)

    def images(mut self, u_at: PF, count: Int, dst: PF) raises:
        """R D u for the `count` vectors (at most MODEL_IMAGES) of n words at u_at, into dst."""
        var n = self.n
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var t = _at(self.t)
            var d = _at(self.d)
            var u = VF(u_at)
            var image = VF(dst)

            def one(e: Int) {imm t, imm d, imm u, imm image, imm n}:
                var v = e // n
                image[e] = model_image_word(t, d, u.words_from(v * n), n, e - v * n)

            host_items(one, count * n, count * n * n)
        else:
            var ctx = _ctx()
            var t = self.held[_M_T].copy()
            var d = self.held[_M_D].copy()
            var home = self.held[_M_HOME].copy()
            var u = _up(ctx, Int(u_at), count * n)
            ctx.enqueue_function[model_images_kernel](_raw(t), _raw(d), _raw(u), _raw(home), Int32(n), Int32(count),
                                                      grid_dim=(_grid(count * n), 1, 1), block_dim=(LSQ_TPB, 1, 1))
            var part = home.create_sub_buffer[DType.float32](0, count * n)
            ctx.enqueue_copy(dst_ptr=dst, src_buf=part)
            ctx.synchronize()
            _ = part^
            _ = t^
            _ = d^
            _ = home^
            _ = u^

    def covariance(mut self, dst: PF, mut diagonal: List[Float32]) raises:
        """R^-1 R^-T into dst (n x n, row major) and R's diagonal."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            triangle_covariance(self.t, self.n + 1, self.n, dst, diagonal)
        else:
            var t = self.held[_M_T].copy()
            _covariance_device(t, self.n + 1, self.n, dst, diagonal)
            _ = t^

    def triangle(mut self) raises -> List[Float32]:
        """T, (n + 1) x (n + 1) row major (lsmr's products and a covariance without full rank read it on the host)."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return self.t.copy()
        else:
            var ctx = _ctx()
            var t = self.held[_M_T].copy()
            var words = List[Float32](length=(self.n + 1) * (self.n + 1), fill=Float32(0))
            ctx.enqueue_copy(dst_ptr=words.unsafe_ptr(), src_buf=t)
            ctx.synchronize()
            _ = t^
            return words^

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

    def _read(mut self, ctx: DeviceContext, first: Int, count: Int) raises:
        """Words first .. first + count - 1 of the device's `home` into the host's: the operation's one read."""
        var home = self.held[_M_HOME].copy()
        var part = home.create_sub_buffer[DType.float32](first, count)
        ctx.enqueue_copy(dst_ptr=_at(self.home).words_from(first).raw(), src_buf=part)
        ctx.synchronize()
        _ = part^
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


def _covariance_device(mut r: DeviceBuffer[DType.float32], ld: Int, n: Int, dst: PF, mut diagonal: List[Float32]) raises:
    """`triangle_covariance` of a triangle on the device: the unit matrix solved against R^T, a thread a column of a block and
    a thread an entry behind it, then the products, a thread an entry; one wait."""
    var ctx = _ctx()
    var x = ctx.enqueue_create_buffer[DType.float32](n * n)
    var c = ctx.enqueue_create_buffer[DType.float32](n * n)
    var own = ctx.enqueue_create_buffer[DType.float32](n)
    diagonal = List[Float32](length=n, fill=Float32(0))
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
    ctx.enqueue_copy(dst_ptr=dst, src_buf=c)
    ctx.enqueue_copy(dst_ptr=diagonal.unsafe_ptr(), src_buf=own)
    ctx.synchronize()
    _ = x^
    _ = c^
    _ = own^
