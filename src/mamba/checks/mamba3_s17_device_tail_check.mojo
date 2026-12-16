# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""DEVICE CHECK: the Mamba-3 backward S17 operands and chunk-end tail
through the product entry on a GPU, against an independent float64
reference and against the host column's words for the same input.

Why it exists (lane w73a-mamba, 2026-12-14; GPU job nvc1-0003): on a device
build the S17 chunk-end tail of `d_dacs_rec` is a kernel of its own,
`mamba3_s17_tail_tree_kernel` (autograd/kernels/mamba3.mojo:
`M3_S17_TAIL_SHARED = not HOST_COLUMN`), launched by
`mamba3_backward_s17_operands_into` after the operands kernel (the shared,
half or plain form, whichever the target's page holds). Nothing compared it
with a reference on more than one chunk: the host check
(mamba3_s17_tail_tree_check) runs the host column's cell, the stored-word
Mamba-3 backward checks run one chunk (the carried state is zero, the tail
+0.0), and the tail dump (mamba3_backward_tail_dump) is registered nowhere.

What it requires, per case (three chunks or more, a ragged last chunk; the
host check's own operands first, then two batches at a wider chunk, then
the product's chunk size M3_CHUNK_SIZE):

  1. every `d_dacs_rec` cell the device returns, chunk-end tokens included,
     is within the shared float64 bound (mamba3_s17_tail_reference.mojo
     `s17_reference_bad`), and the last chunk's cells are exactly zero;
  2. the device's five outputs (`d_q_read`, `d_dacs_read`, `d_k_rec`,
     `d_v_rec`, `d_dacs_rec`) equal, word for word, the host column's form of
     the same call: the operands kernel's cell in a host loop, and at each
     chunk's last token (or the row's last token) the tail's lane chains
     (`_m3_s17_tail_lane`) and tree (`_m3_s17_tail_tree`) added as the host
     column's cell adds them. In `identical` mode the device and host
     columns return the same bits (the contract), so any difference is a
     defect of one side.

It prints each case's `d_dacs_rec` FNV-1a 64 digest; the first case's line
is the host check's line for the same operands.

Serial by nature on the host side: a few hundred cells and the float64
sums, under a second per case; the device side is the product's launches.
"""
from std.memory import bitcast

from autograd.kernels.mamba3 import (
    M3_S17_TAIL_SHARED,
    _m3_s17_tail_lane,
    _m3_s17_tail_tree,
    mamba3_backward_s17_operands_into,
    mamba3_s17_operands_kernel_cell,
)
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL, ftz
from mamba.checks.mamba3_fixture import M3_CHUNK_SIZE, M3_D_STATE, M3_EXPAND, M3_HEADDIM, Mamba3Dims
from mamba.checks.mamba3_s17_tail_reference import (
    s17_fill,
    s17_fill_dacs,
    s17_fnv,
    s17_reference_bad,
)
from mamba.impl.modules.mamba3_transfer import m3_download, m3_upload
from max.gpu.host import DeviceContext


def _host_form(
    d_q_read: MutPointer[Float32, MutAnyOrigin],
    d_dacs_read: MutPointer[Float32, MutAnyOrigin],
    d_k_rec: MutPointer[Float32, MutAnyOrigin],
    d_v_rec: MutPointer[Float32, MutAnyOrigin],
    d_dacs_rec: MutPointer[Float32, MutAnyOrigin],
    d_y: MutPointer[Float32, MutAnyOrigin],
    q: MutPointer[Float32, MutAnyOrigin],
    k: MutPointer[Float32, MutAnyOrigin],
    v: MutPointer[Float32, MutAnyOrigin],
    dacs: MutPointer[Float32, MutAnyOrigin],
    states: MutPointer[Float32, MutAnyOrigin],
    d_states: MutPointer[Float32, MutAnyOrigin],
    b: Int,
    l: Int,
    nh: Int,
    qs: Int,
):
    """The host column's words of `mamba3_backward_s17_operands_into`: its
    cell over every row, then (where this build's cell leaves the tail to the
    tail kernel) the host column's own tail step at each chunk-end token,
    `d_dacs_rec = ftz(d_dacs_rec + tree)` over the same helpers."""
    var nc = (l + qs - 1) // qs
    for th in range(b * l * nh):
        mamba3_s17_operands_kernel_cell(
            th, d_q_read, d_dacs_read, d_k_rec, d_v_rec, d_dacs_rec, d_y, q, k, v, dacs, states, d_states,
            Int32(b), Int32(l), Int32(nh), Int32(qs),
        )
    comptime if M3_S17_TAIL_SHARED:
        for th in range(b * l * nh):
            var h = th % nh
            var token = (th // nh) % l
            var bb = th // (nh * l)
            var c = token // qs
            var inner = token % qs
            if inner == qs - 1 or token == l - 1:
                var lanes = Array[Float32, M3_D_STATE](fill=Float32(0))
                for n in range(M3_D_STATE):
                    lanes[n] = _m3_s17_tail_lane(k, v, dacs, states, d_states, bb, c, h, n, l, nh, qs, nc)
                d_dacs_rec.unsafe_store(th, ftz(d_dacs_rec.unsafe_load(th) + _m3_s17_tail_tree(lanes)))


def _words(name: String, dev: List[Float32], host: List[Float32]) -> Int:
    """The cells where the device word differs from the host column's (the first five printed)."""
    if len(dev) != len(host):
        print("FAIL", name, "device cells", len(dev), "host cells", len(host))
        return 1
    var diff = 0
    for i in range(len(dev)):
        if bitcast[DType.uint32](dev[i]) != bitcast[DType.uint32](host[i]):
            if diff < 5:
                print("FAIL", name, "cell", i, "device", dev[i], "host column", host[i])
            diff += 1
    if diff != 0:
        print("FAIL", name, diff, "of", len(dev), "cells differ from the host column")
    return diff


def _run_case(ctx: DeviceContext, b: Int, nh: Int, qs: Int, l: Int) raises -> Int:
    var nc = (l + qs - 1) // qs
    if nc < 3 or l % qs == 0:
        raise Error("mamba3 S17 device tail check: a case needs three chunks or more and a ragged last chunk")
    var rows = b * l * nh
    var chunk_cells = b * nc * nh * M3_HEADDIM * M3_D_STATE
    var dims = Mamba3Dims.of(nh * (M3_HEADDIM // M3_EXPAND))
    if dims.nheads != nh:
        raise Error("mamba3 S17 device tail check: Mamba3Dims gives " + String(dims.nheads) + " heads, not " + String(nh))

    # the inputs, host side (the generator and seed of the host check: its first case is the host check's input)
    var d_y = List[Float32](length=rows * M3_HEADDIM, fill=Float32(0.0))
    var q = List[Float32](length=rows * M3_D_STATE, fill=Float32(0.0))
    var k = List[Float32](length=rows * M3_D_STATE, fill=Float32(0.0))
    var v = List[Float32](length=rows * M3_HEADDIM, fill=Float32(0.0))
    var states = List[Float32](length=chunk_cells, fill=Float32(0.0))
    var d_states = List[Float32](length=chunk_cells, fill=Float32(0.0))
    var dacs = List[Float32](length=b * nh * nc * qs, fill=Float32(0.0))
    var p_dy = d_y.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var p_q = q.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var p_k = k.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var p_v = v.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var p_st = states.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var p_ds = d_states.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var p_dacs = dacs.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var seed = UInt64(20261118)
    s17_fill(p_dy, rows * M3_HEADDIM, seed)
    s17_fill(p_q, rows * M3_D_STATE, seed)
    s17_fill(p_k, rows * M3_D_STATE, seed)
    s17_fill(p_v, rows * M3_HEADDIM, seed)
    s17_fill(p_st, chunk_cells, seed)
    s17_fill(p_ds, chunk_cells, seed)
    s17_fill_dacs(p_dacs, b * nh * nc, qs)

    # the device column: the product entry (the operands kernel, then the tail tree kernel)
    var g_dy = m3_upload(ctx, d_y)
    var g_q = m3_upload(ctx, q)
    var g_k = m3_upload(ctx, k)
    var g_v = m3_upload(ctx, v)
    var g_dacs = m3_upload(ctx, dacs)
    var g_st = m3_upload(ctx, states)
    var g_ds = m3_upload(ctx, d_states)
    var g_dq = ctx.enqueue_create_buffer[DType.float32](rows * M3_D_STATE)
    var g_ddr = ctx.enqueue_create_buffer[DType.float32](rows)
    var g_dk = ctx.enqueue_create_buffer[DType.float32](rows * M3_D_STATE)
    var g_dv = ctx.enqueue_create_buffer[DType.float32](rows * M3_HEADDIM)
    var g_ddc = ctx.enqueue_create_buffer[DType.float32](rows)
    mamba3_backward_s17_operands_into(
        ctx, g_dq, g_ddr, g_dk, g_dv, g_ddc, g_dy, g_q, g_k, g_v, g_dacs, g_st, g_ds, b, l, dims, qs,
    )
    ctx.synchronize()
    var o_dq = m3_download(ctx, g_dq, rows * M3_D_STATE)
    var o_ddr = m3_download(ctx, g_ddr, rows)
    var o_dk = m3_download(ctx, g_dk, rows * M3_D_STATE)
    var o_dv = m3_download(ctx, g_dv, rows * M3_HEADDIM)
    var o_ddc = m3_download(ctx, g_ddc, rows)
    # the device buffers the queued launches read stay alive to here
    _ = g_dy^
    _ = g_q^
    _ = g_k^
    _ = g_v^
    _ = g_dacs^
    _ = g_st^
    _ = g_ds^
    _ = g_dq^
    _ = g_ddr^
    _ = g_dk^
    _ = g_dv^
    _ = g_ddc^

    # the host column's form of the same call
    var h_dq = List[Float32](length=rows * M3_D_STATE, fill=Float32(0.0))
    var h_ddr = List[Float32](length=rows, fill=Float32(0.0))
    var h_dk = List[Float32](length=rows * M3_D_STATE, fill=Float32(0.0))
    var h_dv = List[Float32](length=rows * M3_HEADDIM, fill=Float32(0.0))
    var h_ddc = List[Float32](length=rows, fill=Float32(0.0))
    _host_form(
        h_dq.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        h_ddr.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        h_dk.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        h_dv.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        h_ddc.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        p_dy, p_q, p_k, p_v, p_dacs, p_st, p_ds, b, l, nh, qs,
    )

    var bad = s17_reference_bad(o_ddc.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), p_k, p_v, p_dacs, p_st, p_ds, b, l, nh, qs)
    bad += _words("d_q_read", o_dq, h_dq)
    bad += _words("d_dacs_read", o_ddr, h_ddr)
    bad += _words("d_k_rec", o_dk, h_dk)
    bad += _words("d_v_rec", o_dv, h_dv)
    bad += _words("d_dacs_rec", o_ddc, h_ddc)
    print(
        "mamba3 S17 device tail case b", b, "nh", nh, "qs", qs, "l", l, "chunks", nc,
        "d_dacs_rec words", rows, "fnv1a64", s17_fnv(o_ddc.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), rows),
        "bad", bad,
    )
    # the host lists the pointers above read stay alive to here
    _ = len(d_y) + len(q) + len(k) + len(v) + len(states) + len(d_states) + len(dacs)
    _ = len(h_dq) + len(h_ddr) + len(h_dk) + len(h_dv) + len(h_ddc) + len(o_ddc)
    return bad


def run_checks() raises:
    if GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL:
        raise Error("mamba3 S17 device tail check: requires IDENTICAL")
    var ctx = DeviceContext()
    var bad = 0
    # the host check's operands (b 1, nh 2, qs 4, l 10: chunks of 4, 4, 2)
    bad += _run_case(ctx, 1, 2, 4, 10)
    # two batches at a wider chunk (chunks of 8, 8, 5)
    bad += _run_case(ctx, 2, 2, 8, 21)
    # the product's chunk size (chunks of 64, 64, 22)
    bad += _run_case(ctx, 1, 2, M3_CHUNK_SIZE, 2 * M3_CHUNK_SIZE + 22)
    if bad != 0:
        print("mamba3 S17 device tail check: FAIL", bad)
        raise Error("mamba3 S17 device tail check: FAIL")
    print("mamba3 S17 device tail check: PASS")
