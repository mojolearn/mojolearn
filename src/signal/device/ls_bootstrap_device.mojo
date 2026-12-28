# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The bootstrap false-alarm probability on the device: signal/ls_bootstrap.mojo's units, one per thread, a launch a stage
of a block. The times' span comes home once (it sizes the grid); nothing else does before the answer. No module state."""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.d64_words import dv
from core.d64_math import D64_PI
from core.launch_words import launch_tid as _tid
from signal.design_words import DW
from signal.host.ls_host import LsRequest
from signal.lombscargle import LS_SCAL_TMAX, LS_SCAL_TMIN, LS_SCAL_WORDS, LS_UNIT_CYCLES
from signal.ls_bootstrap import (
    LSB_SCAL, LsBootPlan, lsb_count_unit, lsb_peak_unit, lsb_power_unit, lsb_row_unit, lsb_table_unit,
)

comptime _TPB = 128


@always_inline
def _grid(total: Int) -> Int:
    return max((total + _TPB - 1) // _TPB, 1)


def lsb_table_kernel(units: Int32, first: Int32, x: DW, n: Int32, start: UInt64, df: UInt64, tmin: UInt64, table: DW):
    var t = _tid()
    if t < Int(units):
        lsb_table_unit(t, Int(first), x, Int(n), start, df, tmin, table)


def lsb_row_kernel(units: Int32, first: Int32, key: UInt64, y: DW, dy: DW, has_dy: Int32, n: Int32, rows: DW, scal: DW):
    var t = _tid()
    if t < Int(units):
        lsb_row_unit(t, Int(first), key, y, dy, has_dy != 0, Int(n), rows, scal)


def lsb_power_kernel(units: Int32, wide: Int32, n: Int32, norm: Int32, table: DW, rows: DW, scal: DW, power: DW):
    var t = _tid()
    if t < Int(units):
        lsb_power_unit(t, Int(wide), Int(n), Int(norm), table, rows, scal, power)


def lsb_peak_kernel(units: Int32, first: Int32, begins: Int32, wide: Int32, power: DW, peak: DW):
    var t = _tid()
    if t < Int(units):
        lsb_peak_unit(t, Int(first), begins != 0, Int(wide), power, peak)


def lsb_count_kernel(units: Int32, asked: DW, peak: DW, boots: Int32, dst: DW):
    var t = _tid()
    if t < Int(units):
        lsb_count_unit(t, asked, peak, Int(boots), dst)


def ls_bootstrap_device(ctx: DeviceContext, req: LsRequest, mut x: DeviceBuffer[DType.uint64], mut y: DeviceBuffer[DType.uint64],
                        mut dy: DeviceBuffer[DType.uint64], mut asked: DeviceBuffer[DType.uint64],
                        mut ws: DeviceBuffer[DType.uint64], mut dst: DeviceBuffer[DType.uint64]) raises:
    """The probability of each of `asked`'s powers into `dst`; `ws` holds `ls_prep`'s scalars behind 3 n words."""
    var n = req.n
    var scalars = List[UInt64](length=LS_SCAL_WORDS, fill=0)
    var held = ws.create_sub_buffer[DType.uint64](3 * n, LS_SCAL_WORDS)
    ctx.enqueue_copy(dst_ptr=scalars.unsafe_ptr(), src_buf=held)
    ctx.synchronize()
    var tmin = dv(scalars[LS_SCAL_TMIN])
    var tmax = dv(scalars[LS_SCAL_TMAX])
    var fmax = dv(req.fmax) if req.unit == LS_UNIT_CYCLES else dv(req.fmax) / (2.0 * dv(D64_PI))
    var p = LsBootPlan(n, fmax, tmin, tmax, req.boots, req.seed)
    var table = ctx.enqueue_create_buffer[DType.uint64](2 * n * p.wide)
    var rows = ctx.enqueue_create_buffer[DType.uint64](2 * n * p.many)
    var scal = ctx.enqueue_create_buffer[DType.uint64](LSB_SCAL * p.many)
    var power = ctx.enqueue_create_buffer[DType.uint64](p.many * p.wide)
    var peak = ctx.enqueue_create_buffer[DType.uint64](p.boots)
    var has_dy = Int32(1 if req.weights != 0 else 0)
    for f in range(0, p.nf, p.wide):  # driver-loop: over the blocks of frequencies
        var wide = min(p.wide, p.nf - f)
        ctx.enqueue_function[lsb_table_kernel](Int32(wide * n), Int32(f), x.unsafe_ptr(), Int32(n), p.start, p.df, p.tmin,
                                               table.unsafe_ptr(), grid_dim=_grid(wide * n), block_dim=_TPB)
        for r in range(0, p.boots, p.many):  # driver-loop: over the blocks of replicates
            var many = min(p.many, p.boots - r)
            if f == 0 or p.many < p.boots:  # (one block of replicates stays from the first frequencies on)
                ctx.enqueue_function[lsb_row_kernel](Int32(many), Int32(r), p.key, y.unsafe_ptr(), dy.unsafe_ptr(), has_dy,
                                                     Int32(n), rows.unsafe_ptr(), scal.unsafe_ptr(), grid_dim=_grid(many),
                                                     block_dim=_TPB)
            ctx.enqueue_function[lsb_power_kernel](Int32(many * wide), Int32(wide), Int32(n), Int32(req.fap_norm),
                                                   table.unsafe_ptr(), rows.unsafe_ptr(), scal.unsafe_ptr(),
                                                   power.unsafe_ptr(), grid_dim=_grid(many * wide), block_dim=_TPB)
            ctx.enqueue_function[lsb_peak_kernel](Int32(many), Int32(r), Int32(1 if f == 0 else 0), Int32(wide),
                                                  power.unsafe_ptr(), peak.unsafe_ptr(), grid_dim=_grid(many), block_dim=_TPB)
    ctx.enqueue_function[lsb_count_kernel](Int32(req.n_power), asked.unsafe_ptr(), peak.unsafe_ptr(), Int32(p.boots),
                                           dst.unsafe_ptr(), grid_dim=_grid(req.n_power), block_dim=_TPB)
    ctx.synchronize()
    _ = scalars^
    _ = held^
    _ = table^
    _ = rows^
    _ = scal^
    _ = power^
    _ = peak^
