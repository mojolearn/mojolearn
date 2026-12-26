# dbscan/core_device_impl.mojo -- typed DBSCAN core-row kernels and bodies (moved from
# bindings/dbscan_core_device.mojo on 2026-10-21; the shell keeps only the Python door).
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""DBSCAN's core arrays on the device (lane cpu4-python).

`dbscan_core_arrays` keeps the fit's core rows, their training indices and
their labels, in ascending training index. The GPU estimators binding ran
`bindings/py2mojo_cluster_est.mojo`'s host walk (the mask check, the
compaction and the row copies over every row); that walk stays the host
column (`bindings/_mojolearn_estimators_host.mojo`). Here the mask goes up,
is checked and turned into flags by one kernel, `device_compact_equal_i32`
(an exclusive scan: the host loop's ascending order) lists the core rows,
and one gather kernel writes the three arrays: integer moves and float32
copies only, the same bytes as the host column on every vendor.
"""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from core.device_fold import device_compact_equal_i32
from core.fold_x_device import fold_x_fill

comptime _TPB = 256
comptime _U8 = MutPointer[UInt8, MutAnyOrigin]
comptime _I32 = MutPointer[Int32, MutAnyOrigin]
comptime _F32 = MutPointer[Float32, MutAnyOrigin]


@always_inline
def _tid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


@always_inline
def _blocks(count: Int) -> Int:
    return (count + _TPB - 1) // _TPB if count > 0 else 1


def _core_flag_kernel(core: _U8, n_: Int32, flag: _I32, status: _I32):
    """flag[i] = core[i] (0 or 1); a byte above 1 sets status[0]."""
    var i = _tid()
    if i >= Int(n_):
        return
    var f = core.unsafe_load(i)
    if f > UInt8(1):
        status.unsafe_store(0, Int32(1))
    flag.unsafe_store(i, Int32(1) if f == UInt8(1) else Int32(0))


def _core_gather_kernel(
    rows: _I32, m_: Int32, d_: Int32, x: _F32, labels: _I32,
    idx: _I32, comp: _F32, lab: _I32,
):
    """One thread per (core row o, column j) of the (m, d) components:
    comp[o, j] = x[rows[o], j]; column 0 also writes idx[o] and lab[o]."""
    var t = _tid()
    var d = Int(d_)
    if t >= Int(m_) * d:
        return
    var o = t // d
    var j = t - o * d
    var r = Int(rows.unsafe_load(o))
    comp.unsafe_store(t, x.unsafe_load(r * d + j))
    if j == 0:
        idx.unsafe_store(o, Int32(r))
        lab.unsafe_store(o, labels.unsafe_load(r))




def dbscan_core_count(ctx: DeviceContext, ca: Int, n: Int) raises -> Int:
    """Flags the core rows of the fit's core mask at host address `ca` (n
    bytes, each 0 or 1) and returns their count m. Raises when the mask holds
    another value. Typed body of the former shell; same launches, same order."""
    var d_core = ctx.enqueue_create_buffer[DType.uint8](n)
    ctx.enqueue_copy(dst_buf=d_core, src_ptr=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=ca))
    var flag = ctx.enqueue_create_buffer[DType.int32](n)
    var status = ctx.enqueue_create_buffer[DType.int32](1)
    ctx.enqueue_memset(status, Int32(0))
    ctx.enqueue_function[_core_flag_kernel](
        d_core.unsafe_ptr(), Int32(n), flag.unsafe_ptr(), status.unsafe_ptr(),
        grid_dim=_blocks(n), block_dim=_TPB,
    )
    var hs = ctx.enqueue_create_host_buffer[DType.int32](1)
    ctx.enqueue_copy(dst_ptr=hs.unsafe_ptr(), src_buf=status)
    ctx.synchronize()
    var bad = hs.unsafe_ptr().unsafe_load(0) != Int32(0)
    _ = hs^
    _ = status^
    _ = d_core^
    if bad:
        raise Error("mojolearn DBSCAN: the fit's core mask holds a value other than 0 or 1")
    var rows = ctx.enqueue_create_buffer[DType.int32](n)
    var m = device_compact_equal_i32(ctx, flag, n, Int32(1), rows)
    _ = flag^
    _ = rows^
    return m


def dbscan_core_gather(ctx: DeviceContext, xa: Int, la: Int, ca: Int, n: Int, d: Int, m: Int,
                       idx_addr: Int, comp_addr: Int, lab_addr: Int) raises:
    """Gathers the m core rows (indices, components, labels) into the host
    buffers at `idx_addr` (m int32), `comp_addr` (m*d float32) and `lab_addr`
    (m int32). The row list is the same deterministic compaction
    `dbscan_core_count` built; recomputing it keeps every buffer typed here.
    X is the host rows at `xa`, uploaded once here."""
    if m <= 0:
        return
    var d_x = ctx.enqueue_create_buffer[DType.float32](n * d)
    fold_x_fill(ctx, d_x, xa, n * d)  # host rows, or a hand-off slot (lane w928)
    dbscan_core_gather_resident(ctx, d_x, la, ca, n, d, m, idx_addr, comp_addr, lab_addr)
    _ = d_x^


def dbscan_core_gather_resident(ctx: DeviceContext, mut d_x: DeviceBuffer[DType.float32], la: Int, ca: Int, n: Int,
                                d: Int, m: Int, idx_addr: Int, comp_addr: Int, lab_addr: Int) raises:
    """`dbscan_core_gather` over X already on the device (`d_x`, n x d float32 on `ctx`: the host form's upload,
    or a slot of the estimators image's resident store, lane vdf-scope-cluster4): the same kernels on the same
    words, so the same three arrays. `d_x` is only read."""
    if m <= 0:
        return
    if len(d_x) < n * d:
        raise Error("mojolearn DBSCAN: the core gather's X holds fewer than n * d words")
    var d_core = ctx.enqueue_create_buffer[DType.uint8](n)
    ctx.enqueue_copy(dst_buf=d_core, src_ptr=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=ca))
    var flag = ctx.enqueue_create_buffer[DType.int32](n)
    var status = ctx.enqueue_create_buffer[DType.int32](1)
    ctx.enqueue_memset(status, Int32(0))
    ctx.enqueue_function[_core_flag_kernel](
        d_core.unsafe_ptr(), Int32(n), flag.unsafe_ptr(), status.unsafe_ptr(),
        grid_dim=_blocks(n), block_dim=_TPB,
    )
    var rows = ctx.enqueue_create_buffer[DType.int32](n)
    var m2 = device_compact_equal_i32(ctx, flag, n, Int32(1), rows)
    _ = flag^
    _ = status^
    _ = d_core^
    if m2 != m:
        raise Error("mojolearn DBSCAN: core row count changed between passes")
    var d_l = ctx.enqueue_create_buffer[DType.int32](n)
    ctx.enqueue_copy(dst_buf=d_l, src_ptr=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=la))
    var o_idx = ctx.enqueue_create_buffer[DType.int32](m)
    var o_comp = ctx.enqueue_create_buffer[DType.float32](m * d)
    var o_lab = ctx.enqueue_create_buffer[DType.int32](m)
    ctx.enqueue_function[_core_gather_kernel](
        rows.unsafe_ptr(), Int32(m), Int32(d), d_x.unsafe_ptr(), d_l.unsafe_ptr(),
        o_idx.unsafe_ptr(), o_comp.unsafe_ptr(), o_lab.unsafe_ptr(),
        grid_dim=_blocks(m * d), block_dim=_TPB,
    )
    ctx.enqueue_copy(dst_ptr=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=idx_addr), src_buf=o_idx)
    ctx.enqueue_copy(dst_ptr=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=comp_addr), src_buf=o_comp)
    ctx.enqueue_copy(dst_ptr=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=lab_addr), src_buf=o_lab)
    ctx.synchronize()
    _ = o_idx^
    _ = o_comp^
    _ = o_lab^
    _ = d_l^
    _ = rows^
