# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""vario_estimate's EDGES AND DIRECTIONS WHERE THEY LIE (geostat/host_entry.mojo `_vario`, a call lent an array on the device):
what geostat/door_run.mojo makes of host ones (`geo_vario_check_edges`, `geo_bin_centers`, `geo_vario_dirs_from_angles`,
`geo_vario_dirs_normalised`), one thread a bin or a direction, on the session's queue. One word comes home for each that can
refuse. No state."""
from max.gpu import block_dim, block_idx, thread_idx
from core.device_lent import device_view
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.session_context import sequence_ctx
from core.transfer import transfer_download_list
from checks.numerics import identical_cos, identical_sin
from geostat.items import FP, IP, gadd, gdiv, gfma, gmul, gsqrt

comptime _TPB = 128


@always_inline
def _thread() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


@always_inline
def _grid(n: Int) -> Int:
    return max((n + _TPB - 1) // _TPB, 1)


def k_edges_centers(edges: FP, centers: FP, bad: IP, nb: Int32):
    """One bin a thread: its centre, and 1 in `bad` where its edges do not rise."""
    var k = _thread()
    if k >= Int(nb):
        return
    var low = edges.unsafe_load(k)
    var high = edges.unsafe_load(k + 1)
    centers.unsafe_store(k, gmul(Float32(0.5), gadd(low, high)))
    if not (low < high):
        bad.unsafe_store(0, Int32(1))


def k_dirs_of(given: FP, dirs: FP, bad: IP, groups: Int32, d: Int32, angles: Int32):
    """One direction a thread: the unit vector of its angle, or of the vector given, 1 in `bad` for a zero one."""
    var g = _thread()
    if g >= Int(groups):
        return
    if angles != 0:
        dirs.unsafe_store(g * 2, identical_cos(given.unsafe_load(g)))
        dirs.unsafe_store(g * 2 + 1, identical_sin(given.unsafe_load(g)))
        return
    var nrm2 = Float32(0.0)
    for f in range(Int(d)):
        var v = given.unsafe_load(g * Int(d) + f)
        nrm2 = gfma(v, v, nrm2)
    if not (nrm2 > Float32(0.0)):
        bad.unsafe_store(0, Int32(1))
        return
    var nrm = gsqrt(nrm2)
    for f in range(Int(d)):
        dirs.unsafe_store(g * Int(d) + f, gdiv(given.unsafe_load(g * Int(d) + f), nrm))


def edges_there(edges: Int, nb: Int, centers: Int) raises -> Bool:
    """The centres of the nb >= 1 bins whose nb + 1 float32 edges lie at device `edges`, into device `centers`; whether every
    edge is below the next. Waits."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var ctx = sequence_ctx()
        var given = device_view[DType.float32](ctx, edges, nb + 1)
        var into = device_view[DType.float32](ctx, centers, nb)
        var bad = ctx.enqueue_create_buffer[DType.int32](1)
        ctx.enqueue_memset(bad, Int32(0))
        ctx.enqueue_function[k_edges_centers](
            given.unsafe_ptr(), into.unsafe_ptr(), bad.unsafe_ptr(), Int32(nb), grid_dim=_grid(nb), block_dim=_TPB)
        var found = transfer_download_list[DType.int32](ctx, bad, 1)
        _ = bad^
        _ = given^  # views, read and written by the launch above
        _ = into^
        return found[0] == 0


def dirs_there(given: Int, groups: Int, d: Int, angles: Bool, dirs: Int) raises -> Bool:
    """The `groups` unit vectors of d numbers at device `dirs` from the angles or the vectors at device `given`; whether every
    vector is not zero. Waits."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var ctx = sequence_ctx()
        var words = device_view[DType.float32](ctx, given, groups if angles else groups * d)
        var into = device_view[DType.float32](ctx, dirs, groups * d)
        var bad = ctx.enqueue_create_buffer[DType.int32](1)
        ctx.enqueue_memset(bad, Int32(0))
        ctx.enqueue_function[k_dirs_of](
            words.unsafe_ptr(), into.unsafe_ptr(), bad.unsafe_ptr(), Int32(groups), Int32(d), Int32(1 if angles else 0),
            grid_dim=_grid(groups), block_dim=_TPB)
        var found = transfer_download_list[DType.int32](ctx, bad, 1)
        _ = bad^
        _ = words^  # views, read and written by the launch above
        _ = into^
        return found[0] == 0
