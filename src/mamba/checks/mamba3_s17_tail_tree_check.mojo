# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""HOST CHECK: the Mamba-3 backward S17 chunk-end tail (`d_dacs_rec`) of the
host column against a float64 restatement of the same sum, on a three-chunk
row with a partial last chunk, and the tail's tree against the GEMM
contract's own fold.

Why it exists: the stored-word checks of the Mamba-3 backward
(training/checks/samba_tape_step_check.mojo, L = 32) run one chunk, where the
next chunk's carried state is zero and the tail is +0.0 on every arm, so they
cannot see the tail's order. This check runs l > qs.

What it requires (the lane folds and the tree, the one order since the
serial chain's deletion on 2026-11-20):

  1. every `d_dacs_rec` cell is within `S17_TOL` x (the sum of the absolute
     terms) of the float64 sum of the same terms: the same mathematics, a
     different summation order (mamba/checks/mamba3_s17_tail_reference.mojo,
     shared with the device column's check);
  2. a non-chunk-end token's cell and the last chunk's cells carry no tail
     (the float64 tail is exactly zero there);
  3. `_m3_s17_tail_tree` returns the bits of
     `gemm/host/gemm_oracle.mojo::fold_balanced_tree` (contract 7.2) on
     M3_D_STATE partials, for several seeds.

It prints the FNV-1a 64 digest of the `d_dacs_rec` words; the device
column's check (mamba/checks/mamba3_s17_device_tail_check.mojo) runs the
same operands (its first case) through the product entry and prints the
same line, so the two columns' words can be read side by side. No GPU: the
host column only (on a device build the tail is a separate kernel that
this check does not launch). Serial by nature: one row of 20 cells, under
a second; nothing to split.

    mojo run -D MOJOLEARN_NUMERIC_IDENTICAL=1 -D MOJOLEARN_COLUMN_CPU -I . -I bindings mamba/checks/mamba3_s17_tail_tree_check.mojo

Exit 1 on any failure.
"""
from std.memory import bitcast

from gemm.host.gemm_oracle import fold_balanced_tree
from mamba.checks.mamba3_fixture import M3_D_STATE, M3_HEADDIM
from max.gpu.host import DeviceContext
from autograd.kernels.mamba3 import (
    _m3_s17_tail_tree,
    mamba3_s17_operands_kernel_cell,
)
# the generator, the dACS fill, the digest and the float64 reference with its bound (S17_TOL) are shared with the
# device column's check (mamba/checks/mamba3_s17_device_tail_check.mojo, lane w73a-mamba 2026-12-14): one spelling
from mamba.checks.mamba3_s17_tail_reference import (
    s17_fill,
    s17_fill_dacs,
    s17_fnv,
    s17_next,
    s17_reference_bad,
)

comptime CHK_B = 1
comptime CHK_NH = 2
comptime CHK_QS = 4
comptime CHK_L = 10


def run_checks() raises:
    var b = CHK_B
    var nh = CHK_NH
    var qs = CHK_QS
    var l = CHK_L
    var nc = (l + qs - 1) // qs
    var rows = b * l * nh
    var chunk_cells = b * nc * nh * M3_HEADDIM * M3_D_STATE
    # the host column's buffers: a CPU context (core/host_column.mojo)
    var ctx = DeviceContext(api="cpu")
    var d_q_read = ctx.enqueue_create_buffer[DType.float32](rows * M3_D_STATE)
    var d_dacs_read = ctx.enqueue_create_buffer[DType.float32](rows)
    var d_k_rec = ctx.enqueue_create_buffer[DType.float32](rows * M3_D_STATE)
    var d_v_rec = ctx.enqueue_create_buffer[DType.float32](rows * M3_HEADDIM)
    var d_dacs_rec = ctx.enqueue_create_buffer[DType.float32](rows)
    var d_y = ctx.enqueue_create_buffer[DType.float32](rows * M3_HEADDIM)
    var q = ctx.enqueue_create_buffer[DType.float32](rows * M3_D_STATE)
    var k = ctx.enqueue_create_buffer[DType.float32](rows * M3_D_STATE)
    var v = ctx.enqueue_create_buffer[DType.float32](rows * M3_HEADDIM)
    var dacs = ctx.enqueue_create_buffer[DType.float32](b * nh * nc * qs)
    var states = ctx.enqueue_create_buffer[DType.float32](chunk_cells)
    var d_states = ctx.enqueue_create_buffer[DType.float32](chunk_cells)
    ctx.synchronize()
    # the buffers' pointers, held once (`var` buffers: a mutable pointer; the buffers stay alive to the end)
    var p_dq = d_q_read.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var p_ddr = d_dacs_read.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var p_dk = d_k_rec.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var p_dv = d_v_rec.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var p_ddc = d_dacs_rec.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var p_dy = d_y.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var p_q = q.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var p_k = k.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var p_v = v.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var p_dacs = dacs.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var p_st = states.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var p_ds = d_states.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var seed = UInt64(20261118)
    s17_fill(p_dy, rows * M3_HEADDIM, seed)
    s17_fill(p_q, rows * M3_D_STATE, seed)
    s17_fill(p_k, rows * M3_D_STATE, seed)
    s17_fill(p_v, rows * M3_HEADDIM, seed)
    s17_fill(p_st, chunk_cells, seed)
    s17_fill(p_ds, chunk_cells, seed)
    s17_fill_dacs(p_dacs, b * nh * nc, qs)

    for th in range(rows):
        mamba3_s17_operands_kernel_cell(
            th, p_dq, p_ddr, p_dk, p_dv, p_ddc, p_dy, p_q, p_k, p_v, p_dacs, p_st, p_ds,
            Int32(b), Int32(l), Int32(nh), Int32(qs),
        )

    var bad = s17_reference_bad(p_ddc, p_k, p_v, p_dacs, p_st, p_ds, b, l, nh, qs)
    print("d_dacs_rec", "tree", "words", rows, "fnv1a64", s17_fnv(p_ddc, rows))

    var tree_seed = UInt64(7)
    for trial in range(8):
        var lanes = Array[Float32, M3_D_STATE](fill=Float32(0))
        var listed = List[Float32]()
        for i in range(M3_D_STATE):
            var value = s17_next(tree_seed)
            # one trial in two spreads the magnitudes so the pairing matters
            if (trial & 1) == 1 and (i % 5) == 0:
                value = value * Float32(4096.0)
            lanes[i] = value
            listed.append(value)
        var mine = _m3_s17_tail_tree(lanes)
        var theirs = fold_balanced_tree(listed)
        if bitcast[DType.uint32](mine) != bitcast[DType.uint32](theirs):
            print("FAIL tree trial", trial, "tail tree", mine, "contract 7.2 fold", theirs)
            bad += 1

    # the buffers the pointers above read stay alive to here
    _ = len(d_q_read) + len(d_dacs_read) + len(d_k_rec) + len(d_v_rec) + len(d_dacs_rec) + len(d_y)
    _ = len(q) + len(k) + len(v) + len(dacs) + len(states) + len(d_states)
    if bad != 0:
        print("mamba3 S17 tail check: FAIL", bad)
        raise Error("mamba3 S17 tail check: FAIL")
    print("mamba3 S17 tail check: PASS")
