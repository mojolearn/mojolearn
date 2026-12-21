# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Native scalar bodies shared by HostExec and DeviceExec. Forward seams match
# transformer/impl/llama/modeling_llama.mojo S1..S10; no float algebra rewrites.
from sequence.ops import Args, FP
from autograd.ops import op_ag_softmax_vjp
from core.lse_line import lse_line_max, lse_softmax_keys_ascending
from checks.numerics import ftz, identical_mul, identical_mul_add, identical_div, identical_rsqrt, identical_sin, identical_cos
from autograd.rms_norm_body import rms_sq_step, rms_rstd, rms_scale
from transformer.experiments.norm_profile_contract import NN24_NORM_LANES8, NN24_LANES, norm_profile_dot
# TOMBSTONE: MOJOLEARN_IDN_NORM_FIXED_LANES (fixed 32-lane norm fold; EXP:2246 PENDING, opt-in arm never measured) deleted 2026-11-15 by lane/expdel2-25-neural; code recoverable at 085ef605b2.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_NORM_FIXED_LANES.expdel2-25-neural.patch.
# TOMBSTONE: MOJOLEARN_IDN_NORM_FIXED_LANES (NOISE: A/B nvc-ab-20261124T095727Z-92fd9f NVIDIA L40S, 3 cells 0.96..0.99, all SAME) deleted 2026-11-24 by lane/ab-outcome-2 (ab2-ngemm); code recoverable at ba83d4655f.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_IDN_NORM_FIXED_LANES.ab-outcome-2.patch; record in docs/TOMBSTONES.md.
from gemm.contract import contract_leaf_size, leaf_count
from gemm.experiments.neural_profile import NEURAL_PROFILE_CHANGED, NEURAL_LEAF, NEURAL_CHAINS, neural_partition, neural_cell

comptime OP_TFP_FIRST = 4700
comptime OP_TFP_RMS = 4700
comptime OP_TFP_RMS_DX = 4701
comptime OP_TFP_RMS_DW = 4702
comptime OP_TFP_ROPE_TABLE = 4703
comptime OP_TFP_ROPE = 4704
comptime OP_TFP_LINEAR = 4705
comptime OP_TFP_SOFTMAX = 4706
comptime OP_TFP_SOFTMAX_VJP = 4707
comptime OP_TFP_LAST = 4707


def _linear(cell: Int, a: Args):
    # Same neural GEMM partition/profile as the specialized Transformer. The
    # ordinary sequence matmul has a different reduction contract and cannot
    # substitute for this model's leaf + balanced-tree projection arithmetic.
    var leaf = contract_leaf_size(a.i2)
    var leaves = leaf_count(a.i2, leaf)
    comptime if NEURAL_PROFILE_CHANGED:
        var part = neural_partition[NEURAL_LEAF](a.i2)
        leaf = part[0]
        leaves = part[1]
    # Args carries executor-owned buffers with an untracked origin. Borrow
    # those same live buffers for the shared scalar helper; no owner moves,
    # pointer reconstruction or lifetime extension occurs at this boundary.
    var left = a.p0.unsafe_origin_cast[MutAnyOrigin]()
    var right = a.p1.unsafe_origin_cast[MutAnyOrigin]()
    var value = neural_cell[NEURAL_CHAINS](left, right, cell // a.i1, cell % a.i1,
        a.i2, leaf, leaves, a.i3, a.i4, a.i5, a.i6)
    a.p2.unsafe_store(cell, value)


def _rms(row: Int, a: Args):
    var d = a.i0
    var base = row * d
    var acc = Float32(0)
    for j in range(d):  # device-loop: pinned ascending fused sum of squares
        acc = rms_sq_step(ftz(a.p0.unsafe_load(base + j)), acc)
    comptime if NN24_NORM_LANES8:
        var values = a.p0.unsafe_origin_cast[MutAnyOrigin]()
        acc = norm_profile_dot[NN24_LANES](values, values, base, base, d)
    var rstd = rms_rstd(acc, d, a.f0)
    a.p3.unsafe_store(row, rstd)
    for j in range(d):  # device-loop: two separate rounded products per feature
        a.p2.unsafe_store(base + j, rms_scale(a.p0.unsafe_load(base + j), rstd, a.p1.unsafe_load(j)))


def _rms_dx(row: Int, a: Args):
    var d = a.i0
    var base = row * d
    var dot = Float32(0)
    for j in range(d):  # device-loop: native row derivative and fused dot order
        var dh = ftz(identical_mul(ftz(a.p2.unsafe_load(base + j)), ftz(a.p1.unsafe_load(j))))
        a.p5.unsafe_store(base + j, dh)
        dot = ftz(identical_mul_add(dh, ftz(a.p0.unsafe_load(base + j)), dot))
    comptime if NN24_NORM_LANES8:
        var products = a.p5.unsafe_origin_cast[MutAnyOrigin]()
        var values = a.p0.unsafe_origin_cast[MutAnyOrigin]()
        dot = norm_profile_dot[NN24_LANES](products, values, base, base, d)
    var rstd = ftz(a.p4.unsafe_load(row))
    var r2 = ftz(identical_mul(rstd, rstd))
    var r3 = ftz(identical_mul(r2, rstd))
    var dv = ftz(identical_div(ftz(identical_mul(Float32(-0.5), ftz(identical_mul(dot, r3)))), Float32(d)))
    for j in range(d):  # device-loop: same unfused dx1 + dx2 seams as the block
        var dx1 = ftz(identical_mul(ftz(a.p5.unsafe_load(base + j)), rstd))
        var twice_x = ftz(identical_mul(Float32(2), ftz(a.p0.unsafe_load(base + j))))
        var dx2 = ftz(identical_mul(dv, twice_x))
        a.p3.unsafe_store(base + j, ftz(dx1 + dx2))


def _rms_dw(column: Int, a: Args):
    var acc = Float32(0)
    for row in range(a.i1):  # device-loop: graph weight gradient, ascending rows
        var at = row * a.i0 + column
        var inner = ftz(identical_mul(ftz(a.p0.unsafe_load(at)), ftz(a.p4.unsafe_load(row))))
        var term = ftz(identical_mul(ftz(a.p2.unsafe_load(at)), inner))
        acc = ftz(identical_mul_add(Float32(1), term, acc))
    a.p3.unsafe_store(column, acc)


def _rope_table(cell: Int, a: Args):
    var half = a.i0
    var pos = cell // half + a.i1
    var frequency = cell % half
    var angle = ftz(identical_mul(Float32(pos), ftz(a.p0.unsafe_load(frequency))))
    a.p1.unsafe_store(cell, ftz(identical_cos(angle)))
    a.p2.unsafe_store(cell, ftz(identical_sin(angle)))


def _rope(cell: Int, a: Args):
    var width = a.i0
    var length = a.i1
    var hd = a.i2
    var half = hd // 2
    var j = cell % hd
    var table_at = ((cell // width) % length) * half + (j % half)
    var paired = cell + half if j < half else cell - half
    var rotated = ftz(a.p0.unsafe_load(paired))
    if (j < half) != (a.i3 != 0):
        rotated = -rotated
    var own = ftz(identical_mul(ftz(a.p0.unsafe_load(cell)), ftz(a.p1.unsafe_load(table_at))))
    var other = ftz(identical_mul(rotated, ftz(a.p2.unsafe_load(table_at))))
    a.p3.unsafe_store(cell, ftz(own + other))


def apply_transformer_primitive[OP: Int](cell: Int, a: Args):
    comptime if OP == OP_TFP_RMS:
        _rms(cell, a)
    elif OP == OP_TFP_RMS_DX:
        _rms_dx(cell, a)
    elif OP == OP_TFP_RMS_DW:
        _rms_dw(cell, a)
    elif OP == OP_TFP_ROPE_TABLE:
        _rope_table(cell, a)
    elif OP == OP_TFP_ROPE:
        _rope(cell, a)
    elif OP == OP_TFP_LINEAR:
        _linear(cell, a)
    elif OP == OP_TFP_SOFTMAX:
        # Transformer contract S17 folds keys ascending. The ordinary graph
        # softmax dispatch uses fold32 (core/lse_line.mojo); this row keeps
        # the specialized model's ascending-key denominator, the body's one
        # kept departure (lse_softmax_keys_ascending; audit lane w530-t5a:
        # lane w530-t5 had moved op_ag_softmax_fwd, which this row called,
        # onto fold32, breaking that contract).
        var cols = a.i1
        var base = cell * cols
        lse_softmax_keys_ascending(a.p0, a.p1, base, 1, cols, lse_line_max(a.p0, base, 1, cols))
    elif OP == OP_TFP_SOFTMAX_VJP:
        op_ag_softmax_vjp(cell, a)
