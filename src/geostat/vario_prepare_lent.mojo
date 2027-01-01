# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT vario_estimate AND standard_bins MAKE OF THEIR POINTS, ON THE DEVICE: geostat/vario_prepare.mojo's steps in a GPU library, by the
same words of one point or one edge, a thread each, in the same order. geostat/host_entry.mojo calls these once a call, and only for a call
that asks for one of them. Every address is device memory the caller holds to the call's end (an array lent, or a room of the call's own); no
array comes home: a count of the points kept, and one word that says a value is refused, do.

  the points kept  a mark a point, the marks' scan (core/device_fold.mojo) for its place, one launch an array that closes the kept ones up
  a sample         a mark at each of the first `size` places of the permutation, read by a kept point at its place among the kept

State: none. Called behind host_entry's compile-time test of the column only: a CPU library compiles no launch of it."""
from max.gpu.host import DeviceBuffer
from core.device_fold import device_count_nonzero_i32, device_exclusive_scan_total_from, scan_total_blocks
from core.device_lent import device_view
from core.session_context import sequence_ctx
from core.transfer import transfer_download_list
from geostat.items import FP, IP
from geostat.vario_lent import _TPB, _grid, _thread
from geostat.vario_prepare import (
    NORMAL_AS_IS, NORMAL_EXPM1, NORMAL_LESS_ONE, NORMAL_LOG, chord_of, edge_scaled, is_present, mask_keeps, mesh_place, normal_form, normal_positive,
    normal_takes, normal_word, sphere_words, vario_near, vario_sample_stream,
)
from randstreams.stream import rs_permutation_half, rs_permutation_walk, rs_stream_words


def k_mesh(axes: FP, dst: FP, n: Int64, d: Int32, count: Int64):
    """Thread t: word t of the mesh's points, (d, count)."""
    var t = _thread()
    var points = Int(count)
    if t >= points * Int(d):
        return
    var f = t // points
    var stride = points
    for _ in range(f + 1):  # the axes up to f
        stride //= Int(n)
    dst.unsafe_store(t, axes.unsafe_load(f * Int(n) + mesh_place(t - f * points, Int(n), stride)))


def k_sphere(pos: FP, dst: FP, n: Int64):
    """Thread i: point i of the unit sphere, (3, n), from its latitude and longitude, (2, n)."""
    var i = _thread()
    var points = Int(n)
    if i >= points:
        return
    var words = sphere_words(pos.unsafe_load(i), pos.unsafe_load(points + i))
    dst.unsafe_store(i, words[0])
    dst.unsafe_store(points + i, words[1])
    dst.unsafe_store(2 * points + i, words[2])


def k_chords(angles: FP, dst: FP, count: Int32, by: Float32):
    """Thread k: edge k, which `by` turns into radians, as a chord."""
    var k = _thread()
    if k < Int(count):
        dst.unsafe_store(k, chord_of(edge_scaled(angles.unsafe_load(k), by)))


def k_scaled(edges: FP, count: Int32, by: Float32):
    """Thread k: edge k in another unit, in place."""
    var k = _thread()
    if k < Int(count):
        edges.unsafe_store(k, edge_scaled(edges.unsafe_load(k), by))


def k_mark_mask(mask: FP, keep: IP, n: Int64):
    """Thread i: 1 where the mask keeps point i."""
    var i = _thread()
    if i < Int(n):
        keep.unsafe_store(i, Int32(1) if mask_keeps(mask.unsafe_load(i)) else Int32(0))


def k_mark_present(field: FP, keep: IP, n: Int64, missing: Float32, near: Float32):
    """Thread i: 1 where the value of point i is there."""
    var i = _thread()
    if i < Int(n):
        keep.unsafe_store(i, Int32(1) if is_present(field.unsafe_load(i), missing, near) else Int32(0))


def k_mark_drawn(drawn: IP, left: Int64, half: Int32, size: Int64, s0: Int32, s1: Int32, s2: Int32, s3: Int32):
    """Thread j: 1 at the place among the kept points of draw j. No two draws have one place."""
    var j = _thread()
    if j >= Int(size):
        return
    var stream = rs_stream_words(s0.cast[DType.uint32](), s1.cast[DType.uint32](), s2.cast[DType.uint32](), s3.cast[DType.uint32]())
    drawn.unsafe_store(Int(rs_permutation_walk(stream, left.cast[DType.uint64](), Int(half), UInt64(j))), Int32(1))


def k_mark_both(keep: IP, at: IP, drawn: IP, both: IP, n: Int64):
    """Thread i: 1 where point i is kept and its place among the kept is drawn."""
    var i = _thread()
    if i < Int(n):
        var kept = keep.unsafe_load(i) != Int32(0) and drawn.unsafe_load(Int(at.unsafe_load(i))) != Int32(0)
        both.unsafe_store(i, Int32(1) if kept else Int32(0))


def k_close_up(src: FP, keep: IP, at: IP, dst: FP, rows: Int32, n: Int64, m: Int64):
    """Thread t: word t of a (rows, n) array, of a kept column, at the column's place among the m kept."""
    var t = _thread()
    var wide = Int(n)
    if t >= Int(rows) * wide:
        return
    var f = t // wide
    var i = t - f * wide
    if keep.unsafe_load(i) != Int32(0):
        dst.unsafe_store(f * Int(m) + Int(at.unsafe_load(i)), src.unsafe_load(t))


def k_normal[FORM: Int](field: FP, dst: FP, bad: IP, n: Int64, trend: Float32, positive: Int32):
    """Thread i: value i less the trend, through the normalizer; 1 in `bad` for one it does not take."""
    var i = _thread()
    if i >= Int(n):
        return
    var v = field.unsafe_load(i)
    if positive != Int32(0) and not normal_takes(v, trend):
        bad.unsafe_store(0, Int32(1))
    dst.unsafe_store(i, normal_word[FORM](v, trend))


def mesh_there(axes: Int, n: Int, d: Int, count: Int, dst: Int) raises:
    """`vario_mesh`, into the d x count words at `dst`. Enqueued."""
    var ctx = sequence_ctx()
    var given = device_view[DType.float32](ctx, axes, d * n)
    var into = device_view[DType.float32](ctx, dst, d * count)
    ctx.enqueue_function[k_mesh](given.unsafe_ptr(), into.unsafe_ptr(), Int64(n), Int32(d), Int64(count), grid_dim=_grid(d * count),
                                 block_dim=_TPB)
    _ = given^  # views, read and written by the launch above
    _ = into^


def sphere_there(pos: Int, n: Int, dst: Int) raises:
    """`vario_sphere`, into the 3 n words at `dst`. Enqueued."""
    var ctx = sequence_ctx()
    var given = device_view[DType.float32](ctx, pos, 2 * n)
    var into = device_view[DType.float32](ctx, dst, 3 * n)
    ctx.enqueue_function[k_sphere](given.unsafe_ptr(), into.unsafe_ptr(), Int64(n), grid_dim=_grid(n), block_dim=_TPB)
    _ = given^  # views, read and written by the launch above
    _ = into^


def scaled_there(edges: Int, count: Int, by: Float32) raises:
    """The `count` edges at `edges` times `by`, in place. Enqueued."""
    var ctx = sequence_ctx()
    var words = device_view[DType.float32](ctx, edges, count)
    ctx.enqueue_function[k_scaled](words.unsafe_ptr(), Int32(count), by, grid_dim=_grid(count), block_dim=_TPB)
    _ = words^  # a view, read and written by the launch above


def chords_there(angles: Int, count: Int, by: Float32, dst: Int) raises:
    """`vario_chords`, into the `count` words at `dst`. Enqueued."""
    var ctx = sequence_ctx()
    var given = device_view[DType.float32](ctx, angles, count)
    var into = device_view[DType.float32](ctx, dst, count)
    ctx.enqueue_function[k_chords](given.unsafe_ptr(), into.unsafe_ptr(), Int32(count), by, grid_dim=_grid(count), block_dim=_TPB)
    _ = given^  # views, read and written by the launch above
    _ = into^


def unmasked_there(mask: Int, count: Int) raises -> Int:
    """`vario_unmasked` of a mask on the device. Waits."""
    if count < 1:
        return 0
    var ctx = sequence_ctx()
    var given = device_view[DType.float32](ctx, mask, count)
    var keep = ctx.enqueue_create_buffer[DType.int32](count)
    ctx.enqueue_function[k_mark_mask](given.unsafe_ptr(), keep.unsafe_ptr(), Int64(count), grid_dim=_grid(count), block_dim=_TPB)
    var kept = device_count_nonzero_i32(ctx, keep, count)
    _ = keep^
    _ = given^  # a view, read by the launch above
    return kept


struct KeptThere(Movable):
    """Which of n points a call reads: a mark a point, and how many are kept before each."""
    var keep: DeviceBuffer[DType.int32]
    var at: DeviceBuffer[DType.int32]
    var sums: DeviceBuffer[DType.int32]
    var n: Int

    def __init__(out self, n: Int) raises:
        var ctx = sequence_ctx()
        self.n = n
        self.keep = ctx.enqueue_create_buffer[DType.int32](max(n, 1))
        self.at = ctx.enqueue_create_buffer[DType.int32](n + 1)
        self.sums = ctx.enqueue_create_buffer[DType.int32](scan_total_blocks(n))

    def scan(mut self) raises:
        """The places, from the marks. Enqueued."""
        device_exclusive_scan_total_from(sequence_ctx(), self.keep, self.at, self.n, self.sums)

    def close_up(mut self, src: Int, rows: Int, m: Int, dst: Int) raises:
        """`vario_picked`: the kept columns of the (rows, n) words at `src`, into the (rows, m) at `dst`. Enqueued."""
        var ctx = sequence_ctx()
        var given = device_view[DType.float32](ctx, src, rows * self.n)
        var into = device_view[DType.float32](ctx, dst, max(rows * m, 1))
        ctx.enqueue_function[k_close_up](given.unsafe_ptr(), self.keep.unsafe_ptr(), self.at.unsafe_ptr(), into.unsafe_ptr(), Int32(rows),
                                         Int64(self.n), Int64(m), grid_dim=_grid(rows * self.n), block_dim=_TPB)
        _ = given^  # views, read and written by the launch above
        _ = into^


def kept_there(mask: Int, n: Int, left: Int, size: Int, seed: Int) raises -> KeptThere:
    """`vario_kept` of n >= 1 points, of which the mask (0: none) keeps `left`. May wait."""
    var ctx = sequence_ctx()
    var kept = KeptThere(n)
    if mask == 0:
        ctx.enqueue_memset(kept.keep, Int32(1))
    else:
        var given = device_view[DType.float32](ctx, mask, n)
        ctx.enqueue_function[k_mark_mask](given.unsafe_ptr(), kept.keep.unsafe_ptr(), Int64(n), grid_dim=_grid(n), block_dim=_TPB)
        _ = given^  # a view, read by the launch above
    kept.scan()
    if size < 0 or size >= left:
        return kept^
    var stream = vario_sample_stream(seed)
    var drawn = ctx.enqueue_create_buffer[DType.int32](left)
    ctx.enqueue_memset(drawn, Int32(0))
    ctx.enqueue_function[k_mark_drawn](
        drawn.unsafe_ptr(), Int64(left), Int32(rs_permutation_half(UInt64(left))), Int64(size), stream.seed_lo.cast[DType.int32](),
        stream.seed_hi.cast[DType.int32](), stream.stream_lo.cast[DType.int32](), stream.stream_hi.cast[DType.int32](),
        grid_dim=_grid(size), block_dim=_TPB)
    var both = KeptThere(n)
    ctx.enqueue_function[k_mark_both](kept.keep.unsafe_ptr(), kept.at.unsafe_ptr(), drawn.unsafe_ptr(), both.keep.unsafe_ptr(), Int64(n),
                                      grid_dim=_grid(n), block_dim=_TPB)
    both.scan()
    ctx.synchronize()
    _ = drawn^  # read by the launches above: named after the wait
    _ = kept^
    return both^


def present_there(field: Int, n: Int, no_data: Float64, mut left: Int) raises -> KeptThere:
    """`vario_present` of n >= 1 values, and how many are there (`left`). Waits."""
    var ctx = sequence_ctx()
    var kept = KeptThere(n)
    var given = device_view[DType.float32](ctx, field, n)
    ctx.enqueue_function[k_mark_present](given.unsafe_ptr(), kept.keep.unsafe_ptr(), Int64(n), Float32(no_data), vario_near(no_data),
                                         grid_dim=_grid(n), block_dim=_TPB)
    kept.scan()
    left = device_count_nonzero_i32(ctx, kept.keep, n)
    _ = given^  # a view, read by the launch above
    return kept^


def _normal_run[FORM: Int](field: Int, n: Int, trend: Float32, positive: Bool, dst: Int) raises -> Bool:
    var ctx = sequence_ctx()
    var given = device_view[DType.float32](ctx, field, n)
    var into = device_view[DType.float32](ctx, dst, n)
    var bad = ctx.enqueue_create_buffer[DType.int32](1)
    ctx.enqueue_memset(bad, Int32(0))
    ctx.enqueue_function[k_normal[FORM]](given.unsafe_ptr(), into.unsafe_ptr(), bad.unsafe_ptr(), Int64(n), trend,
                                         Int32(1) if positive else Int32(0), grid_dim=_grid(n), block_dim=_TPB)
    var found = transfer_download_list[DType.int32](ctx, bad, 1)
    _ = bad^
    _ = given^  # views, read and written by the launch above
    _ = into^
    return found[0] == 0


def normalized_there(field: Int, n: Int, trend: Float64, kind: Int, dst: Int) raises -> Bool:
    """`vario_normalized`, into the n words at `dst`; whether the normalizer takes every value. Waits."""
    if n < 1:
        return True
    var form = normal_form(kind)
    var positive = normal_positive(kind)
    var level = Float32(trend)
    if form == NORMAL_LOG:
        return _normal_run[NORMAL_LOG](field, n, level, positive, dst)
    if form == NORMAL_LESS_ONE:
        return _normal_run[NORMAL_LESS_ONE](field, n, level, positive, dst)
    if form == NORMAL_EXPM1:
        return _normal_run[NORMAL_EXPM1](field, n, level, positive, dst)
    return _normal_run[NORMAL_AS_IS](field, n, level, positive, dst)


def picked_there(mut kept: KeptThere, pos: Int, field: Int, d: Int, m: Int, pos_to: Int, field_to: Int) raises:
    """The points and the values of the m kept points, closed up. Waits."""
    kept.close_up(pos, d, m, pos_to)
    kept.close_up(field, 1, m, field_to)
    sequence_ctx().synchronize()
    _ = kept.n  # its marks are read by the launches above
