# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""SLICED geqrf / orgqr ON THE DEVICE (lane hr-qr, 2026-10-02): the kernels
of x_decomp/qr_sliced.mojo's order. x_decomp/qr_sliced_host.mojo is their
host replay.

THE LAUNCHES, per step k (no host step, no host read-back between steps):
  geqrf: `qs_norm_part_kernel` (one thread per slice: its (s, q) pair),
         `qs_head_level_kernel` (the pair tree a level a launch, then dlarfg),
         `qs_scale_kernel` (one thread per row: the multipliers),
         `qs_dot_part_kernel` (one thread per (column, slice)),
         `qs_dot_fold_kernel` (one thread per column: the tree),
         `qs_update_kernel` (one thread per cell);
  orgqr: the last three over Q's columns, k descending.
Thread (column, slice) of `qs_dot_part_kernel`: a block is 32 consecutive
columns x 8 slices, so a warp reads one row segment of 32 consecutive words
per step of its chains and the reflector's word is a broadcast. No
threadgroup memory and no barrier anywhere.

Every launch is sliced to about QS_LAUNCH_CELLS multiply-adds (slices or
rows per launch; the slicing never changes a bit, the cells of one launch
are independent), and on the Apple column the host waits whenever the
enqueued work since the last wait passes QS_LAUNCH_CELLS: macOS cuts a long
command buffer silently.
"""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from checks.kernel_matrix import COLUMN_APPLE, TARGET_COLUMN
from core.width_words import ueq, ufma, uflush, unum
from x_decomp.qr_cells import QrWords, geqrf_scale_elem, geqrf_update_elem, orgqr_init_elem, orgqr_update_elem
from x_decomp.qr_sliced import (
    QS_LAUNCH_CELLS,
    QS_ROWS,
    qs_dot_finish,
    qs_head_finish,
    qs_pair,
    qs_slice_hi,
    qs_slice_lo,
    qs_slice_ssq,
    qs_slices,
)

comptime QS_TPB = 256
#: columns x slices of one dot block
comptime QS_COLS = 32
comptime QS_SL = QS_TPB // QS_COLS


@always_inline
def _grid(count: Int) -> Int:
    return (count + QS_TPB - 1) // QS_TPB if count > 0 else 1


def qs_norm_part_kernel[W: DType](a: QrWords[W], ps: QrWords[W], pq: QrWords[W], k: Int32, m: Int32, n: Int32, ns: Int32):
    """Slice c's (s, q) of column k below the diagonal."""
    var c = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if c >= Int(ns):
        return
    var K = Int(k)
    var r = qs_slice_ssq(a, Int(n), K, qs_slice_lo(K, c), qs_slice_hi(K, c, Int(m)))
    ps.unsafe_store(c, r[0])
    pq.unsafe_store(c, r[1])


def qs_head_level_kernel[W: DType](
    a: QrWords[W], tau: QrWords[W], scal: QrWords[W], ps: QrWords[W], pq: QrWords[W], k: Int32, n: Int32, ns: Int32, h: Int32
):
    """One level of `qs_pair_tree` at stride h, a thread per pair: p[a0] =
    qs_pair(p[a0], p[a0 + h]) for a0 = 2 h t (the tree's pairs, in place;
    the levels are launches, in order). At the last level (2 h >= ns) thread
    0 then finishes `qs_head` (dlarfg) from the tree's (s, q): the serial
    tree's pairs, the same values."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var H = Int(h)
    var NS = Int(ns)
    var a0 = t * 2 * H
    if a0 + H < NS:
        var r = qs_pair(ps.unsafe_load(a0), pq.unsafe_load(a0), ps.unsafe_load(a0 + H), pq.unsafe_load(a0 + H))
        ps.unsafe_store(a0, r[0])
        pq.unsafe_store(a0, r[1])
    if t == 0 and 2 * H >= NS:
        var tt = SIMD[W, 2](unum[W, 0.0](), unum[W, 0.0]())
        if NS > 0:
            tt = SIMD[W, 2](ps.unsafe_load(0), pq.unsafe_load(0))
        qs_head_finish(a, tau, scal, tt, Int(k), Int(n))


def qs_scale_kernel[W: DType](a: QrWords[W], scal: QrWords[W], k: Int32, m: Int32, n: Int32):
    var i = Int(k) + 1 + Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(m):
        geqrf_scale_elem(a, scal, Int(k), i, Int(n))


def qs_dot_part_kernel[W: DType](
    x: QrWords[W], xs: Int32, y: QrWords[W], ys: Int32, gate: QrWords[W], gi: Int32, dp: QrWords[W], nsmax: Int32,
    k: Int32, m: Int32, j0: Int32, ncols: Int32, c0: Int32, cnt: Int32,
):
    """Partial p[j, c] = the chain of ftz(x[i, k]) ftz(y[i, j]) over slice c's
    rows ascending, from 0, for columns j0 .. j0 + ncols - 1 and slices
    c0 .. c0 + cnt - 1; nothing when ftz(gate[gi]) is 0 (the step does not act)."""
    if ueq(uflush(gate.unsafe_load(Int(gi))), unum[W, 0.0]()):
        return
    var tid = Int(thread_idx.x)
    var ncg = (Int(ncols) + QS_COLS - 1) // QS_COLS
    var b = Int(block_idx.x)
    var jo = (b % ncg) * QS_COLS + tid % QS_COLS
    var co = (b // ncg) * QS_SL + tid // QS_COLS
    if jo >= Int(ncols) or co >= Int(cnt):
        return
    var j = Int(j0) + jo
    var c = Int(c0) + co
    var K = Int(k)
    var X = Int(xs)
    var Y = Int(ys)
    var lo = qs_slice_lo(K, c)
    var hi = qs_slice_hi(K, c, Int(m))
    var acc = unum[W, 0.0]()
    var i = lo
    var body = hi - ((hi - lo) % 4)
    while i < body:
        var x0 = uflush(x.unsafe_load(i * X + K))
        var x1 = uflush(x.unsafe_load((i + 1) * X + K))
        var x2 = uflush(x.unsafe_load((i + 2) * X + K))
        var x3 = uflush(x.unsafe_load((i + 3) * X + K))
        var y0 = uflush(y.unsafe_load(i * Y + j))
        var y1 = uflush(y.unsafe_load((i + 1) * Y + j))
        var y2 = uflush(y.unsafe_load((i + 2) * Y + j))
        var y3 = uflush(y.unsafe_load((i + 3) * Y + j))
        acc = ufma(x0, y0, acc)
        acc = ufma(x1, y1, acc)
        acc = ufma(x2, y2, acc)
        acc = ufma(x3, y3, acc)
        i += 4
    while i < hi:
        acc = ufma(uflush(x.unsafe_load(i * X + K)), uflush(y.unsafe_load(i * Y + j)), acc)
        i += 1
    dp.unsafe_store(j * Int(nsmax) + c, acc)


def qs_dot_fold_kernel[W: DType](
    y: QrWords[W], ys: Int32, gate: QrWords[W], gi: Int32, dp: QrWords[W], nsmax: Int32, w: QrWords[W], k: Int32, j0: Int32, ncols: Int32,
    ns: Int32,
):
    """w[j] = `qs_dot_finish`(y[k, j], the slice partials of column j); 0
    when the step does not act."""
    var jo = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if jo >= Int(ncols):
        return
    var j = Int(j0) + jo
    if ueq(uflush(gate.unsafe_load(Int(gi))), unum[W, 0.0]()):
        w.unsafe_store(j, unum[W, 0.0]())
        return
    w.unsafe_store(j, qs_dot_finish(y.unsafe_load(Int(k) * Int(ys) + j), dp.unsafe_offset(j * Int(nsmax)), Int(ns)))


def qs_geqrf_update_kernel[W: DType](
    a: QrWords[W], tau: QrWords[W], scal: QrWords[W], w: QrWords[W], k: Int32, n: Int32, r0: Int32, rows: Int32
):
    """`geqrf_update_elem` for rows r0 .. r0 + rows - 1 (>= k), columns > k."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var K = Int(k)
    var N = Int(n)
    var cols = N - K - 1
    if cols <= 0 or t >= Int(rows) * cols:
        return
    var i = Int(r0) + t // cols
    var j = K + 1 + t % cols
    geqrf_update_elem(a, tau, scal, K, i, j, N, w.unsafe_load(j))


def qs_orgqr_init_kernel[W: DType](q: QrWords[W], m: Int32, qc: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(m) * Int(qc):
        orgqr_init_elem(q, t // Int(qc), t % Int(qc), Int(qc))


def qs_orgqr_update_kernel[W: DType](
    h: QrWords[W], tau: QrWords[W], q: QrWords[W], w: QrWords[W], k: Int32, n: Int32, qc: Int32, r0: Int32, rows: Int32
):
    """`orgqr_update_elem` for rows r0 .. r0 + rows - 1 (>= k), every column."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var QC = Int(qc)
    if t >= Int(rows) * QC:
        return
    var i = Int(r0) + t // QC
    var j = t % QC
    orgqr_update_elem(h, tau, q, Int(k), i, j, Int(n), QC, w.unsafe_load(j))


@always_inline
def _ptr[W: DType](buf: DeviceBuffer[W]) -> QrWords[W]:
    return QrWords[W](unsafe_from_address=Int(buf.unsafe_ptr()))


struct _Pace(Movable):
    """The Apple column's wait: the host synchronizes once the work enqueued
    since the last wait passes QS_LAUNCH_CELLS (other columns never wait)."""
    var cells: Int

    def __init__(out self):
        self.cells = 0

    def add(mut self, ctx: DeviceContext, cells: Int) raises:
        comptime if TARGET_COLUMN == COLUMN_APPLE:
            self.cells += cells
            if self.cells >= QS_LAUNCH_CELLS:
                ctx.synchronize()
                self.cells = 0


def _dots[W: DType](
    ctx: DeviceContext, mut pace: _Pace, x: QrWords[W], xs: Int, y: QrWords[W], ys: Int, gate: QrWords[W], gi: Int,
    dp: QrWords[W], nsmax: Int, w: QrWords[W], k: Int, m: Int, j0: Int, ncols: Int,
) raises:
    """w[j0 .. j0 + ncols) for step k: the partial launches (sliced to
    QS_LAUNCH_CELLS), then the fold."""
    var ns = qs_slices(m - k - 1)
    if ncols <= 0:
        return
    if ns > 0:
        var per = QS_LAUNCH_CELLS // max(ncols * QS_ROWS, 1)
        per = max(QS_SL, (per // QS_SL) * QS_SL)
        var ncg = (ncols + QS_COLS - 1) // QS_COLS
        var c0 = 0
        while c0 < ns:
            var cnt = min(per, ns - c0)
            var nsg = (cnt + QS_SL - 1) // QS_SL
            ctx.enqueue_function[qs_dot_part_kernel[W]](
                x, Int32(xs), y, Int32(ys), gate, Int32(gi), dp, Int32(nsmax),
                Int32(k), Int32(m), Int32(j0), Int32(ncols), Int32(c0), Int32(cnt),
                grid_dim=ncg * nsg, block_dim=QS_TPB,
            )
            pace.add(ctx, ncols * cnt * QS_ROWS)
            c0 += cnt
    ctx.enqueue_function[qs_dot_fold_kernel[W]](
        y, Int32(ys), gate, Int32(gi), dp, Int32(nsmax), w, Int32(k), Int32(j0), Int32(ncols), Int32(ns),
        grid_dim=_grid(ncols), block_dim=QS_TPB,
    )
    pace.add(ctx, ncols * ns)


@always_inline
def _qs_pad(words: Int) -> Int:
    """A scratch part's words rounded up to 64."""
    return (words + 63) // 64 * 64


def qs_geqrf_words(m: Int, n: Int) -> Int:
    """Words the `scratch` of `qs_geqrf_device` holds."""
    var nsmax = max(qs_slices(m - 1), 1)
    return 64 + _qs_pad(max(n, 1)) + _qs_pad(max(n, 1) * nsmax) + nsmax


def qs_orgqr_words(m: Int, qc: Int) -> Int:
    """Words the `scratch` of `qs_orgqr_device` holds."""
    return _qs_pad(max(qc, 1)) + max(qc, 1) * max(qs_slices(m - 1), 1)


def qs_geqrf_device[W: DType](
    ctx: DeviceContext, da: DeviceBuffer[W], dt: DeviceBuffer[W], m: Int, n: Int,
    scratch: QrWords[W],
) raises:
    """geqrf in place on the device-resident row-major m x n `da`, tau into
    `dt` (min(m, n) floats), enqueued; the caller downloads and synchronizes,
    and holds `scratch` (device words, `qs_geqrf_words(m, n)`) to that wait."""
    var kk = m if m < n else n
    var nsmax = max(qs_slices(m - 1), 1)
    var a = _ptr(da)
    var t = _ptr(dt)
    var s = scratch
    var w = s.unsafe_offset(64)
    var p = w.unsafe_offset(_qs_pad(max(n, 1)))
    var pms = p.unsafe_offset(_qs_pad(max(n, 1) * nsmax))
    var pace = _Pace()
    for k in range(kk):
        var ns = qs_slices(m - k - 1)
        # the norm's pairs land in column k's partial row, free at step k
        var pq = p.unsafe_offset(k * nsmax)
        if ns > 0:
            ctx.enqueue_function[qs_norm_part_kernel[W]](
                a, pms, pq, Int32(k), Int32(m), Int32(n), Int32(ns), grid_dim=_grid(ns), block_dim=QS_TPB
            )
        # the head: the pair tree a level a launch, a thread per pair, and
        # dlarfg on the last level's thread 0
        var h = 1
        while True:
            var pairs = max(1, (ns + 2 * h - 1) // (2 * h))
            ctx.enqueue_function[qs_head_level_kernel[W]](
                a, t, s, pms, pq, Int32(k), Int32(n), Int32(ns), Int32(h), grid_dim=_grid(pairs), block_dim=QS_TPB
            )
            if 2 * h >= ns:
                break
            h *= 2
        pace.add(ctx, 2 * (m - k))
        if ns > 0:
            ctx.enqueue_function[qs_scale_kernel[W]](a, s, Int32(k), Int32(m), Int32(n), grid_dim=_grid(m - k - 1), block_dim=QS_TPB)
        var cols = n - k - 1
        if cols <= 0:
            continue
        _dots(ctx, pace, a, n, a, n, s, 1, p, nsmax, w, k, m, k + 1, cols)
        var per = max(1, QS_LAUNCH_CELLS // cols)
        var r0 = k
        while r0 < m:
            var rows = min(per, m - r0)
            ctx.enqueue_function[qs_geqrf_update_kernel[W]](
                a, t, s, w, Int32(k), Int32(n), Int32(r0), Int32(rows), grid_dim=_grid(rows * cols), block_dim=QS_TPB
            )
            pace.add(ctx, rows * cols)
            r0 += rows
    # lane n9b-device-svd-qr: enqueue only; the caller's own download waits.
    # The Apple pacing (`_Pace`) still waits per QS_LAUNCH_CELLS, reading
    # nothing.


def qs_orgqr_device[W: DType](
    ctx: DeviceContext, dh: DeviceBuffer[W], dt: DeviceBuffer[W], dq: DeviceBuffer[W],
    m: Int, n: Int, kk: Int, qc: Int, scratch: QrWords[W],
) raises:
    """The first qc columns of Q = H_0 ... H_{kk-1} into the device-resident
    m x qc `dq` from geqrf's (dh, dt), enqueued; the caller downloads and synchronizes,
    and holds `scratch` (device words, `qs_orgqr_words(m, qc)`) to that wait."""
    if qc <= 0:
        return
    var nsmax = max(qs_slices(m - 1), 1)
    var h = _ptr(dh)
    var t = _ptr(dt)
    var q = _ptr(dq)
    var w = scratch
    var p = w.unsafe_offset(_qs_pad(qc))
    var pace = _Pace()
    ctx.enqueue_function[qs_orgqr_init_kernel[W]](q, Int32(m), Int32(qc), grid_dim=_grid(m * qc), block_dim=QS_TPB)
    for r in range(kk):
        var k = kk - 1 - r
        _dots(ctx, pace, h, n, q, qc, t, k, p, nsmax, w, k, m, 0, qc)
        var per = max(1, QS_LAUNCH_CELLS // qc)
        var r0 = k
        while r0 < m:
            var rows = min(per, m - r0)
            ctx.enqueue_function[qs_orgqr_update_kernel[W]](
                h, t, q, w, Int32(k), Int32(n), Int32(qc), Int32(r0), Int32(rows), grid_dim=_grid(rows * qc), block_dim=QS_TPB
            )
            pace.add(ctx, rows * qc)
            r0 += rows
    # lane n9b-device-svd-qr: enqueue only, as `qs_geqrf_device`
