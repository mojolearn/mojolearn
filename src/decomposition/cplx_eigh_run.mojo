# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE HERMITIAN EIGENPROBLEM (lane w801, 2026-12-23) of one complex64 matrix, on the host column and on this library's GPU:
A = V diag(w) V^H, w real and ascending, as scipy.linalg.eigh's LAPACK route (heevr: hetrd, then the real tridiagonal
problem, then unmtr).

  load       A whole from the triangle the caller names, or from that triangle's band (LAPACK's banded storage): the entry
             across the diagonal is the conjugate, the diagonal's imaginary parts are not read; scaled by a power of two
  reduction  n - 2 reflectors H = I - tau v v^H (cplx_cells.mojo `cx_house`), each from both sides at once: with y = tau A v
             and w = y - (tau / 2) (v^H y) v, H A H = A - v w^H - w v^H (hetd2), a row a unit
  phases     the tridiagonal matrix is D S D^H, S real with off-diagonal entries that are not negative, D diagonal
  solve      S = Y diag(w) Y^T: linalg.eigh_tridiagonal's own run (decomposition/tridiag_fn_run.mojo), so w is exactly real
  back       V = H_0 .. H_{n-3} D Y, a column a unit; then every column turned so that its largest entry is real and positive
             (`cx_lead_of`'s choice among equal ones)

Every unit is one function, called by the host's tasks and by the kernels alike. Searched before adding: `LinKit.eigh` and
linalg.eigh take a real symmetric matrix; the general Schur iteration (cplx_run.mojo) knows nothing of the symmetry.
CARE: once per matrix; without vectors nothing is kept or turned back. No state; the device context is the tridiagonal
functions' (TD_CTX_SLOT)."""
from max.gpu.host import DeviceBuffer
from core.fn_entry_kit import FN_F32, FnResult
from core.host_parallel import host_parallelize
from core.neural_context import process_ctx
from decomposition.cplx_cells import cx_at, cx_conj, cx_house, cx_lead_of, cx_mul, cx_phase, cx_put, cx_scale, cx_size
from decomposition.cplx_run import (
    cx_load, cxk_columns_kernel, cxk_house_kernel, _device_scale, _host_columns, _host_scaled,
)
from decomposition.eig_general_cells import CF, _ge_mulsub
from decomposition.eig_general_run import GE_TPB, _dfp, _dip, _fp, _gid, _grid, _ip
from decomposition.tridiag_fn_run import TD_CTX_SLOT, TdRun, tdf_run_device, tdf_run_host
from x_decomp.cells import F32Ptr
from x_decomp.eigh_tridiag_cells import tf_fma, tf_ldexp, tf_mul


# ---------------------------------------------------------------- the units


@always_inline
def ce_load_unit(i: Int, src: F32Ptr, h: F32Ptr, n: Int, rows: Int, lower: Bool):
    """Row i of the whole matrix. rows 0: src is n x n and one triangle of it is read; else the (rows, n) band."""
    for j in range(n):
        var high = max(i, j)
        var low = min(i, j)
        var z = CF(Float32(0.0), Float32(0.0))
        if rows == 0 or high - low < rows:
            var at = high * n + low if lower else low * n + high
            if rows > 0:
                at = (high - low) * n + low if lower else (rows - 1 - (high - low)) * n + high
            z = cx_at(src, at)
            if i == j:
                z = CF(z[0], Float32(0.0))
            elif (i > j) != lower:
                z = cx_conj(z)
        cx_put(h, i * n + j, z)


@always_inline
def ce_apply_unit(i: Int, h: F32Ptr, v: F32Ptr, y: F32Ptr, n: Int, top: Int):
    """y_i = the sum over j >= top of h_ij v_j, ascending."""
    var re = Float32(0.0)
    var im = Float32(0.0)
    for j in range(top, n):
        var a = cx_at(h, i * n + j)
        var b = cx_at(v, j)
        re = tf_fma(-a[1], b[1], tf_fma(a[0], b[0], re))
        im = tf_fma(a[1], b[0], tf_fma(a[0], b[1], im))
    cx_put(y, i, CF(re, im))


@always_inline
def ce_second(v: F32Ptr, tau: Float32, y: F32Ptr, n: Int, top: Int):
    """y = A v becomes w = tau y - (tau / 2) (v^H tau y) v (v^H A v is real)."""
    var g = Float32(0.0)
    for i in range(top, n):
        var a = cx_at(v, i)
        var b = cx_scale(tau, cx_at(y, i))
        cx_put(y, i, b)
        g = tf_fma(a[1], b[1], tf_fma(a[0], b[0], g))
    var by = CF(tf_mul(tf_mul(Float32(0.5), tau), g), Float32(0.0))
    for i in range(top, n):
        cx_put(y, i, _ge_mulsub(cx_at(y, i), by, cx_at(v, i)))


@always_inline
def ce_update_unit(i: Int, h: F32Ptr, v: F32Ptr, y: F32Ptr, n: Int, top: Int):
    """Row i of A - v w^H - w v^H, its columns from `top` on; the diagonal stays real."""
    var vi = cx_at(v, i)
    var wi = cx_at(y, i)
    for j in range(top, n):
        var z = _ge_mulsub(cx_at(h, i * n + j), vi, cx_conj(cx_at(y, j)))
        z = _ge_mulsub(z, wi, cx_conj(cx_at(v, j)))
        if i == j:
            z = CF(z[0], Float32(0.0))
        cx_put(h, i * n + j, z)


@always_inline
def ce_phases(h: F32Ptr, d: F32Ptr, turn: F32Ptr, n: Int):
    """The tridiagonal matrix in h as D S D^H: d the n diagonal words of S, then its n - 1 off-diagonal ones and a 0; turn D."""
    var own = CF(Float32(1.0), Float32(0.0))
    for i in range(n):
        d.unsafe_store(i, h.unsafe_load(2 * (i * n + i)))
        cx_put(turn, i, own)
        if i + 1 < n:
            var below = cx_at(h, (i + 1) * n + i)
            d.unsafe_store(n + i, cx_size(below))
            # (the product's length is brought back to 1: a chain of n of them would drift)
            own = cx_phase(cx_mul(cx_phase(below), own))
        else:
            d.unsafe_store(n + i, Float32(0.0))


@always_inline
def ce_turned_unit(i: Int, real: F32Ptr, turn: F32Ptr, z: F32Ptr, n: Int):
    """Row i of D Y."""
    var by = cx_at(turn, i)
    for j in range(n):
        cx_put(z, i * n + j, cx_scale(real.unsafe_load(i * n + j), by))


@always_inline
def ce_lead_unit(j: Int, z: F32Ptr, n: Int):
    """Column j of V times the conjugate phase of its leading entry, which becomes real and positive."""
    var x = z.unsafe_offset(2 * j)
    var lead = cx_lead_of(x, n, n)
    var held = cx_at(x, lead * n)
    var by = cx_conj(cx_phase(held))
    for i in range(n):
        cx_put(x, i * n, cx_mul(by, cx_at(x, i * n)))
    cx_put(x, lead * n, CF(cx_size(held), Float32(0.0)))


# ---------------------------------------------------------------- the tridiagonal problem


def _tridiagonal[DEVICE: Bool](d: List[Float32], n: Int, vectors: Bool, mut run: TdRun, mut fields: FnResult) raises:
    """w and (vectors) Y of the real tridiagonal matrix of d's n diagonal and n off-diagonal words, as the fields 0 and 1; on
    a GPU Y stays there, `run.kept[0]`."""
    run.stays = DEVICE
    run.nb = 1
    run.n = n
    run.count = n
    run.vectors = vectors
    run.d32 = List[Float32](length=n, fill=Float32(0.0))
    run.e32 = List[Float32](length=n, fill=Float32(0.0))
    for i in range(n):  # small-loop(the two diagonals, once per matrix)
        run.d32[i] = d[i]
        run.e32[i] = d[n + i]
    comptime if DEVICE:
        tdf_run_device(run, fields)
    else:
        tdf_run_host(run, fields)


def _two_fields() -> FnResult:
    var names: List[String] = [String("w"), String("v")]
    var dtypes: List[Int] = [FN_F32, FN_F32]
    return FnResult(names^, dtypes^)


@always_inline
def _field_words(fields: FnResult, which: Int) -> F32Ptr:
    """The float32 words of field `which`, which the caller names again after the last use of the pointer."""
    return (fields.fields[which].data.unsafe_ptr().unsafe_mut_cast[True]().unsafe_bitcast[Float32]()
            .unsafe_origin_cast[MutAnyOrigin]())


def _values(fields: FnResult, n: Int, e: Int) -> List[Float32]:
    """The eigenvalues, A's scale 2^e undone."""
    var words = _field_words(fields, 0)
    var w = List[Float32](length=n, fill=Float32(0.0))
    for i in range(n):  # small-loop(the eigenvalues, once per matrix)
        w[i] = tf_ldexp(words.unsafe_load(i), -e)
    _ = len(fields.fields)  # read through its pointer above
    return w^


# ---------------------------------------------------------------- the host column


def _host_eigh(src: F32Ptr, n: Int, rows: Int, lower: Bool, vectors: Bool, mut w: List[Float32],
               mut v: List[Float32]) raises:
    var hl = List[Float32](unsafe_uninit_length=2 * n * n)
    var steps = max(n - 2, 0)
    var rl = List[Float32](length=2 * n * max(steps, 1), fill=Float32(0.0))
    var tl = List[Float32](length=max(steps, 1), fill=Float32(0.0))
    var yl = List[Float32](length=2 * n, fill=Float32(0.0))
    var dl = List[Float32](length=2 * n, fill=Float32(0.0))
    var pl = List[Float32](length=2 * n, fill=Float32(0.0))
    var h = _fp(hl)
    var rp = _fp(rl)
    var tau = _fp(tl)
    var y = _fp(yl)
    var turn = _fp(pl)

    def load(i: Int) {imm src, imm h, imm n, imm rows, imm lower}:
        ce_load_unit(i, src, h, n, rows, lower)

    host_parallelize(load, n, 2 * n * n)
    var e = _host_scaled(h, h, n, 2 * n)
    for k in range(steps):  # driver-loop: over the reduction's steps (each reflector reads the last one's answer)
        var top = k + 1
        var own = rp.unsafe_offset(2 * n * k)
        cx_house(h, n, n, k, top, own, tau.unsafe_offset(k))
        if tl[k] == Float32(0.0):
            continue
        var left = n - top

        def apply(t: Int) {imm h, imm own, imm y, imm n, imm top}:
            ce_apply_unit(top + t, h, own, y, n, top)

        host_parallelize(apply, left, 8 * left * left)
        ce_second(own, tl[k], y, n, top)

        def update(t: Int) {imm h, imm own, imm y, imm n, imm top}:
            ce_update_unit(top + t, h, own, y, n, top)

        host_parallelize(update, left, 16 * left * left)
    ce_phases(h, _fp(dl), turn, n)
    var fields = _two_fields()
    var run = TdRun()
    _tridiagonal[False](dl, n, vectors, run, fields)
    w = _values(fields, n, e)
    if vectors:
        var real = _field_words(fields, 1)
        var z = _fp(v)

        def spread(i: Int) {imm real, imm turn, imm z, imm n}:
            ce_turned_unit(i, real, turn, z, n)

        host_parallelize(spread, n, 2 * n * n)
        _ = len(fields.fields)  # read through its pointer above
        for k in range(steps - 1, -1, -1):  # driver-loop: over the reflectors, the last one first
            if tl[k] != Float32(0.0):
                _host_columns(z, n, rp.unsafe_offset(2 * n * k), tl[k], n, k + 1, 0, y)

        def lead(j: Int) {imm z, imm n}:
            ce_lead_unit(j, z, n)

        host_parallelize(lead, n, 16 * n * n)
    _ = len(hl)  # every list is read through its pointer above
    _ = len(rl)
    _ = len(tl)
    _ = len(yl)
    _ = len(pl)


# ---------------------------------------------------------------- the device column


def cek_load_kernel(src: F32Ptr, h: F32Ptr, n: Int64, rows: Int64, lower: Int32):
    var i = _gid()
    if i < Int(n):
        ce_load_unit(i, src, h, Int(n), Int(rows), lower != Int32(0))


def cek_apply_kernel(h: F32Ptr, v: F32Ptr, tau: F32Ptr, y: F32Ptr, n: Int64, top: Int64):
    var i = Int(top) + _gid()
    if i < Int(n) and tau.unsafe_load(0) != Float32(0.0):
        ce_apply_unit(i, h, v, y, Int(n), Int(top))


def cek_second_kernel(v: F32Ptr, tau: F32Ptr, y: F32Ptr, n: Int64, top: Int64):
    if _gid() == 0 and tau.unsafe_load(0) != Float32(0.0):
        ce_second(v, tau.unsafe_load(0), y, Int(n), Int(top))


def cek_update_kernel(h: F32Ptr, v: F32Ptr, tau: F32Ptr, y: F32Ptr, n: Int64, top: Int64):
    var i = Int(top) + _gid()
    if i < Int(n) and tau.unsafe_load(0) != Float32(0.0):
        ce_update_unit(i, h, v, y, Int(n), Int(top))


def cek_phases_kernel(h: F32Ptr, d: F32Ptr, turn: F32Ptr, n: Int64):
    if _gid() == 0:
        ce_phases(h, d, turn, Int(n))


def cek_turned_kernel(real: F32Ptr, turn: F32Ptr, z: F32Ptr, n: Int64):
    var i = _gid()
    if i < Int(n):
        ce_turned_unit(i, real, turn, z, Int(n))


def cek_lead_kernel(z: F32Ptr, n: Int64):
    var j = _gid()
    if j < Int(n):
        ce_lead_unit(j, z, Int(n))


def _device_eigh(src: F32Ptr, there: Bool, n: Int, rows: Int, lower: Bool, vectors: Bool, mut w: List[Float32],
                 mut v: List[DeviceBuffer[DType.float32]]) raises:
    """`_host_eigh` on this library's GPU, the vectors left there: the host reads the tridiagonal matrix and the eigenvalues.
    there: src is device memory."""
    var steps = max(n - 2, 0)
    var words = 2 * n * n
    var ctx = process_ctx[TD_CTX_SLOT]()
    var given = 2 * n * (rows if rows > 0 else n)
    var sb = ctx.enqueue_create_buffer[DType.float32](given)
    var hb = ctx.enqueue_create_buffer[DType.float32](words)
    var rb = ctx.enqueue_create_buffer[DType.float32](2 * n * max(steps, 1))
    var tb = ctx.enqueue_create_buffer[DType.float32](max(steps, 1))
    var yb = ctx.enqueue_create_buffer[DType.float32](2 * n)
    var db = ctx.enqueue_create_buffer[DType.float32](2 * n)
    var pb = ctx.enqueue_create_buffer[DType.float32](2 * n)
    var eb = ctx.enqueue_create_buffer[DType.int32](1)
    var h = _dfp(hb)
    var rp = _dfp(rb)
    var tau = _dfp(tb)
    var y = _dfp(yb)
    var turn = _dfp(pb)
    cx_load(ctx, sb, src, given, there)
    ctx.enqueue_function[cek_load_kernel](_dfp(sb), h, Int64(n), Int64(rows), Int32(1 if lower else 0), grid_dim=_grid(n),
                                          block_dim=GE_TPB)
    _device_scale(ctx, h, y, _dip(eb), n, 2 * n)
    for k in range(steps):  # driver-loop: over the reduction's steps
        var top = k + 1
        var own = rp.unsafe_offset(2 * n * k)
        ctx.enqueue_function[cxk_house_kernel](h, own, tau.unsafe_offset(k), Int64(n), Int64(n), Int64(k), Int64(top), grid_dim=1,
                                               block_dim=1)
        ctx.enqueue_function[cek_apply_kernel](h, own, tau.unsafe_offset(k), y, Int64(n), Int64(top), grid_dim=_grid(n - top),
                                               block_dim=GE_TPB)
        ctx.enqueue_function[cek_second_kernel](own, tau.unsafe_offset(k), y, Int64(n), Int64(top), grid_dim=1, block_dim=1)
        ctx.enqueue_function[cek_update_kernel](h, own, tau.unsafe_offset(k), y, Int64(n), Int64(top), grid_dim=_grid(n - top),
                                                block_dim=GE_TPB)
    ctx.enqueue_function[cek_phases_kernel](h, _dfp(db), turn, Int64(n), grid_dim=1, block_dim=1)
    var dl = List[Float32](length=2 * n, fill=Float32(0.0))
    var el = List[Int32](length=1, fill=Int32(0))
    ctx.enqueue_copy(dst_ptr=_fp(dl), src_buf=db)
    ctx.enqueue_copy(dst_ptr=_ip(el), src_buf=eb)
    ctx.synchronize()
    var fields = _two_fields()
    var run = TdRun()
    _tridiagonal[True](dl, n, vectors, run, fields)
    w = _values(fields, n, Int(el[0]))
    if vectors:
        var zb = ctx.enqueue_create_buffer[DType.float32](words)
        var z = _dfp(zb)
        ctx.enqueue_function[cek_turned_kernel](_dfp(run.kept[0]), turn, z, Int64(n), grid_dim=_grid(n), block_dim=GE_TPB)
        for k in range(steps - 1, -1, -1):  # driver-loop: over the reflectors, the last one first
            ctx.enqueue_function[cxk_columns_kernel](z, rp.unsafe_offset(2 * n * k), tau.unsafe_offset(k), Int64(n), Int64(n), Int64(k + 1), Int64(0),
                                                     Int64(n), grid_dim=_grid(n), block_dim=GE_TPB)
        ctx.enqueue_function[cek_lead_kernel](z, Int64(n), grid_dim=_grid(n), block_dim=GE_TPB)
        ctx.synchronize()
        _ = len(run.kept)  # read by the launch the wait ended
        v.append(zb^)
    _ = sb^  # read by the queued launches and copies above: named past the drain
    _ = hb^
    _ = rb^
    _ = tb^
    _ = yb^
    _ = db^
    _ = pb^
    _ = eb^


# ---------------------------------------------------------------- both columns


struct CxVectors(Movable):
    """The eigenvectors of `cx_eigh`: n x n pairs in `host`, or on a GPU in `there[0]`; no word when none were asked for."""
    var host: List[Float32]
    var there: List[DeviceBuffer[DType.float32]]

    def __init__(out self):
        self.host = List[Float32]()
        self.there = List[DeviceBuffer[DType.float32]]()

    def on_device(self) -> Bool:
        return len(self.there) > 0

    def at(self) -> Int:
        """Their address, where they lie; the caller names this value after the last read of it."""
        return Int(self.there[0].unsafe_ptr()) if len(self.there) > 0 else Int(self.host.unsafe_ptr())


def cx_eigh[DEVICE: Bool](src: Int, there: Bool, n: Int, rows: Int, lower: Bool, vectors: Bool, mut w: List[Float32],
                          mut v: CxVectors) raises:
    """w (ascending) and, with `vectors`, V (n x n pairs) of the finite Hermitian matrix of order n >= 1 that the lower (or
    upper) triangle of the complex64 n x n matrix at address src (there: device memory) holds (rows 0), or its (rows, n)
    band."""
    var a = F32Ptr(unsafe_from_address=src)
    comptime if DEVICE:
        _device_eigh(a, there, n, rows, lower, vectors, w, v.there)
    else:
        v.host = List[Float32](length=2 * n * n if vectors else 0, fill=Float32(0.0))
        _host_eigh(a, n, rows, lower, vectors, w, v.host)
