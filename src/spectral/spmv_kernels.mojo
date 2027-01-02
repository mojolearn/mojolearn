# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE LAUNCHES OF y = A x (lane w1188, 2026-12-30: moved out of the Lanczos solver's file, unchanged, so that the linear
operators run the same product without compiling a solver). The order of a row's sum is spectral/spmv_order.mojo's.

  id_spmv_lanes_kernel   `identical`: one vector, a thread a lane of a row
  spmv_kernel            `fast`: one vector, a thread a row
  spmv_many_kernel       many vectors side by side, the words of the first two

A LEAF: numerics and the order alone. No state."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from std.memory import stack_allocation
from checks.numerics import ftz, identical_mul_add
from spectral.spmv_order import IDN_SPMV_LANES, SPMV_LANES, spmv_join, spmv_row, spmv_term

#: Rows a block of `id_spmv_lanes_kernel` serves (one lane group each).
comptime ID_SPMV_ROWS = 8
comptime ID_SPMV_TPB = SPMV_LANES * ID_SPMV_ROWS
#: a block of the one-thread-a-row form of `spmv_many_kernel`
comptime _ROWS_TPB = 256


def spmv_kernel(
    result: MutPointer[Float32, MutAnyOrigin],
    indptr: MutPointer[Int32, MutAnyOrigin],
    cols: MutPointer[Int32, MutAnyOrigin],
    vals: MutPointer[Float32, MutAnyOrigin],
    x: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
):
    """`cusparseSpMV(A, v) -> u` (`:304-313`): one thread per row, the
    row's entries in their canonical (ascending column) order, `acc =
    ftz(identical_mul_add(val, x[col], acc))` from `+0.0`. THE FIXED-ORDER
    CONTRACTION of the matvec: a pure function of the row's bits and of
    nothing about the launch."""
    var r = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if r >= Int(n_in):
        return
    var lo = Int(indptr.unsafe_load(r))
    var hi = Int(indptr.unsafe_load(r + 1))
    var acc = Float32(0.0)
    for j in range(lo, hi):
        acc = ftz(
            identical_mul_add(
                vals.unsafe_load(j), x.unsafe_load(Int(cols.unsafe_load(j))), acc
            )
        )
    result.unsafe_store(r, acc)


@always_inline
def _lanes_row[W: DType, //](
    indptr: MutPointer[Int32, MutAnyOrigin],
    cols: MutPointer[Int32, MutAnyOrigin],
    vals: MutPointer[Scalar[W], MutAnyOrigin],
    x: MutPointer[Scalar[W], MutAnyOrigin],
    r: Int,
    live: Bool,
) -> Scalar[W]:
    """Row r of A x by the SPMV_LANES threads of this thread's group, each a strided `fma` chain over the row's ascending
    entries; then the group's lane 0 folds the lane sums in the fixed pairwise tree and has the row (the others answer
    no word anyone reads). Every thread of the block passes the barrier, `live` or not. W: spectral/spmv_order.mojo's."""
    var part = stack_allocation[
        ID_SPMV_TPB, Scalar[W], address_space = AddressSpace.SHARED
    ]()
    var t = Int(thread_idx.x)
    var slot = t // SPMV_LANES
    var lane = t % SPMV_LANES
    var acc = Scalar[W](0)
    if live:
        var hi = Int(indptr.unsafe_load(r + 1))
        var j = Int(indptr.unsafe_load(r)) + lane
        while j < hi:
            acc = spmv_term[W](vals.unsafe_load(j), x.unsafe_load(Int(cols.unsafe_load(j))), acc)
            j += SPMV_LANES
    part[unsafe_offset=t] = acc
    barrier()
    if live and lane == 0:
        var base = slot * SPMV_LANES
        var w = SPMV_LANES // 2
        while w >= 1:
            for l in range(w):
                part[unsafe_offset=base + l] = spmv_join[W](part[unsafe_offset=base + l], part[unsafe_offset=base + l + w])
            w = w // 2
        acc = part[unsafe_offset=base]
    return acc


def id_spmv_lanes_kernel(
    result: MutPointer[Float32, MutAnyOrigin],
    indptr: MutPointer[Int32, MutAnyOrigin],
    cols: MutPointer[Int32, MutAnyOrigin],
    vals: MutPointer[Float32, MutAnyOrigin],
    x: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
):
    """`spmv_kernel` in the lane order of `spectral/spmv_order.mojo`: one
    thread per lane of a row (SPMV_LANES lanes, ID_SPMV_ROWS rows a block;
    `_lanes_row`). A pure function of the row's bits: the block shape only
    schedules."""
    var t = Int(thread_idx.x)
    var r = Int(block_idx.x) * ID_SPMV_ROWS + t // SPMV_LANES
    var live = r < Int(n_in)
    var y = _lanes_row(indptr, cols, vals, x, r, live)
    if live and t % SPMV_LANES == 0:
        result.unsafe_store(r, y)


def spmv_many_kernel[W: DType](
    result: MutPointer[Scalar[W], MutAnyOrigin],
    indptr: MutPointer[Int32, MutAnyOrigin],
    cols: MutPointer[Int32, MutAnyOrigin],
    vals: MutPointer[Scalar[W], MutAnyOrigin],
    x: MutPointer[Scalar[W], MutAnyOrigin],
    rows: Int64,
    total: Int64,
    x_step: Int64,
    y_step: Int64,
):
    """Row u mod `rows` of A times vector u / `rows`, u < `total`: vector v begins at x[v x_step], its product at
    result[v y_step]. The words `id_spmv_lanes_kernel` (`fast`: `spmv_kernel`) makes of each vector alone."""
    comptime if IDN_SPMV_LANES:
        var t = Int(thread_idx.x)
        var u = Int(block_idx.x) * ID_SPMV_ROWS + t // SPMV_LANES
        var live = u < Int(total)
        var v = u // Int(rows)
        var r = u - v * Int(rows)
        var y = _lanes_row(indptr, cols, vals, x.unsafe_offset(v * Int(x_step)), r, live)
        if live and t % SPMV_LANES == 0:
            result.unsafe_store(v * Int(y_step) + r, y)
    else:
        var u = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
        if u < Int(total):
            var v = u // Int(rows)
            var r = u - v * Int(rows)
            result.unsafe_store(v * Int(y_step) + r, spmv_row(indptr, cols, vals, x.unsafe_offset(v * Int(x_step)), r))


@always_inline
def spmv_many_blocks(total: Int) -> Int:
    """The blocks of a launch of `spmv_many_kernel` over `total` rows, of `spmv_many_threads` threads each."""
    comptime if IDN_SPMV_LANES:
        return (total + ID_SPMV_ROWS - 1) // ID_SPMV_ROWS
    else:
        return (total + _ROWS_TPB - 1) // _ROWS_TPB


@always_inline
def spmv_many_threads() -> Int:
    comptime if IDN_SPMV_LANES:
        return ID_SPMV_TPB
    else:
        return _ROWS_TPB
