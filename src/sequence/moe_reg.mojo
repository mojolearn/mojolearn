# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The MoE block's tiled router and the grouping of its (token, pick) pairs by expert on the device, in one block a
launch (lane apple-fast-moespeed, 2026-10-03). Every identical build and `fast` on Apple run both. The register-tiled
expert products of the same lane, which `fast` alone runs, are in sequence/moe_reg_fast.mojo (audit w1051a), with the
measurements of the three.

MOJOLEARN_MOE_REGTILE: the router's logits are a tiled kernel (one thread per (token, expert), the token block's x slab
shared), its softmax and top-k one thread per token as before. EVERY CELL'S CHAIN IS THE ITEM'S (`op_moe_route`): the
same `ld` operands in ascending order through the same `fma3` from +0.0; a short tail slab runs only its `cnt` terms.

MOJOLEARN_MOE_DEVGROUP (with REGTILE): the pairs are grouped by expert on the
device (counts by atomic add, the offsets by one thread per expert, each pair
its slot by atomic add), so the forward has no host round trip. The slot
order inside an expert varies run to run; no cell's chain reads another
pair, so the words do not.
"""
from max.gpu import block_dim, block_idx, thread_idx
from std.memory import stack_allocation
from std.atomic import Atomic
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier

from core.accelerator_target import TARGET_HAS_APPLE_GPU
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST, NUMERIC_IDENTICAL, ftz, identical_div
from sequence.ops import FP, add, fma3, ld, st
from core.lse_line import lse_softmax_from_max

# FAST + Apple default since the M3 A/B (lane/apple-fast-moespeed 2813b2dff,
# n=1, synthetic, output digest identical): REGTILE 789 -> 72.7 ms;
# REGTILE+DEVGROUP 73.4 -> 71.9 ms, and DEVGROUP drops the host sync/sort
# round trip. DEVGROUP needs REGTILE. The old
# -D MOJOLEARN_MOE_REGTILE / MOJOLEARN_MOE_DEVGROUP names are harmless.
# lane/idn-gates (2026-10-04): REGTILE (and DEVGROUP with it) is also the
# IDENTICAL default on every vendor: every cell's chain is the item's (the
# same flushed operands, ascending, through the same fma3 from +0.0) and the
# route tail is the item's statements on the stored logits.
# TOMBSTONE: MOJOLEARN_IDN_GATES_OFF (old path; EXP:2479 DELETED) read deleted here 2026-11-15 by lane/expdel2-29-neural; code recoverable at 3dfeb158c0.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_GATES_OFF.expdel2-29-neural.patch
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old path umbrella; EXP:2438 DELETED) read deleted here 2026-11-15 by lane/expdel2-29-neural; code recoverable at 3dfeb158c0.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-29-neural.patch
# TOMBSTONE: MOJOLEARN_MOE_REGTILE_OFF (old path; EXP:588 KEPT 499e1b72c, promoted on the M3 (FAST) only; the IDENTICAL
# NVIDIA/AMD A/B of REGTILE against moe_tiled is owed) deleted 2026-11-15 by lane/expdel2-29-neural; code recoverable at 253d6543b0.
# Restore: git apply experiments/removed/MOJOLEARN_MOE_REGTILE_OFF.patch
comptime MOE_REGTILE = (GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU) or GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
# TOMBSTONE: MOJOLEARN_MOE_DEVGROUP_OFF (old path; EXP:587 KEPT 499e1b72c, promoted on the M3 (FAST) only; the IDENTICAL
# NVIDIA/AMD A/B is owed) deleted 2026-11-15 by lane/expdel2-29-neural; code recoverable at 2ca18f9b39.
# Restore: git apply experiments/removed/MOJOLEARN_MOE_DEVGROUP_OFF.patch
comptime MOE_DEVGROUP = MOE_REGTILE

#: threads per block
comptime RT = 256
#: the most experts the one-block grouping below groups: `moe_group_zero_kernel` clears the E counts and the E cursors with
#: one thread a word of ONE block (2 E <= RT) and `moe_group_offsets_kernel` has one thread an offset (E + 1 <= RT). A
#: larger E takes the grouping of any number of blocks (sequence/moe_group.mojo), which writes the same offsets; the
#: products of an identical build are the same GEMMs after either (audit w1051a: the limit was written 127 at its use)
comptime MOE_BLOCK_EXPERTS = RT // 2
#: the router's logits: token block x experts <= RT, slab of RLK
comptime RLK = 8


def moe_logits_reg_kernel(x: FP, wg: FP, logits: FP, n_tok: Int32, d_model: Int32, n_experts: Int32):
    """logits[t, e] = the item's chain x[t, :] . W_g[e, :] over d ascending,
    one thread per (t, e), a block RT // E tokens (E <= RT)."""
    var T = Int(n_tok)
    var D = Int(d_model)
    var En = Int(n_experts)
    var bt = RT // En
    var tid = Int(thread_idx.x)
    var tl = tid // En
    var e = tid - tl * En
    var t0 = Int(block_idx.x) * bt
    var t = t0 + tl
    var live = tl < bt and t < T
    var xs = stack_allocation[RT * RLK, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var wsh = stack_allocation[RT * RLK, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var acc = Float32(0.0)
    var d0 = 0
    while d0 < D:
        var cnt = min(RLK, D - d0)
        var q = tid
        while q < bt * RLK:
            var row = q // RLK
            var col = q - row * RLK
            var v = Float32(0.0)
            if col < cnt and t0 + row < T:
                v = ld(x, (t0 + row) * D + d0 + col)
            xs[unsafe_offset=q] = v
            q += RT
        q = tid
        while q < En * RLK:
            var row = q // RLK
            var col = q - row * RLK
            var v = Float32(0.0)
            if col < cnt:
                v = ld(wg, row * D + d0 + col)
            wsh[unsafe_offset=q] = v
            q += RT
        barrier()
        if live:
            for i in range(cnt):
                acc = fma3(xs[unsafe_offset=tl * RLK + i], wsh[unsafe_offset=e * RLK + i], acc)
        barrier()
        d0 += RLK
    if live:
        st(logits, t * En + e, acc)


@always_inline
def _div(a: Float32, b: Float32) -> Float32:
    return ftz(identical_div(a, b))


def moe_route_tail_kernel(
    logits: FP, sel: FP, w: FP, pr: FP, n_tok: Int32, n_experts: Int32, top_k: Int32, renorm: Int32,
):
    """`op_moe_route` after its logits, one thread per token, from the stored
    logits (the same words the item kept in `s`): the max, the softmax, the
    k picks by strict greater-than (ties to the lower expert), the
    renormalisation."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(n_tok):
        return
    var E = Int(n_experts)
    var k = Int(top_k)
    var mx = Float32(0.0)
    for e in range(E):
        var s = logits.unsafe_load(t * E + e)
        if e == 0 or s > mx:
            mx = s
    # the router's softmax: core/lse_line.mojo, the one body (op_moe_route's statements, sequence/moe.mojo; audit lane
    # w530-t5a: the fold32 sum, bits change on every column), from the stored logits and this loop's maximum
    lse_softmax_from_max(logits, pr, t * E, 1, E, mx)
    var tot = Float32(0.0)
    for j in range(k):
        var best = -1
        var bv = Float32(0.0)
        for e in range(E):
            var taken = False
            for i in range(j):
                if Int(sel.unsafe_load(t * k + i)) == e:
                    taken = True
            if taken:
                continue
            var v = ld(pr, t * E + e)
            if best < 0 or v > bv:
                best = e
                bv = v
        sel.unsafe_store(t * k + j, Float32(best))
        st(w, t * k + j, bv)
        tot = add(tot, bv)
    if renorm != 0:
        for j in range(k):
            st(w, t * k + j, _div(ld(w, t * k + j), tot))


def moe_group_zero_kernel(cnt: FP, n_experts: Int32):
    """counts[0..E) and cursors[E..2E) to zero (int32 words)."""
    var i = Int(thread_idx.x)
    if i < 2 * Int(n_experts):
        cnt.unsafe_bitcast[Int32]().unsafe_store(i, Int32(0))


def moe_group_count_kernel(sel: FP, cnt: FP, n_pairs: Int32):
    """counts[e] += 1 for each pair's expert, one thread per pair."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n_pairs):
        var e = Int(sel.unsafe_load(i))
        _ = Atomic.fetch_add(cnt.unsafe_bitcast[Int32]().unsafe_offset(e), Int32(1))


def moe_group_offsets_kernel(cnt: FP, poff: FP, n_experts: Int32):
    """poff[e] = sum of counts below e, one thread per e (and E itself)."""
    var e = Int(thread_idx.x)
    var En = Int(n_experts)
    if e <= En:
        var ci = cnt.unsafe_bitcast[Int32]()
        var s = 0
        for j in range(e):
            s += Int(ci.unsafe_load(j))
        poff.unsafe_store(e, Float32(s))


def moe_group_scatter_kernel(sel: FP, cnt: FP, poff: FP, order: FP, n_pairs: Int32, n_experts: Int32):
    """order[poff[e] + slot] = pair, the slot by atomic add on e's cursor."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n_pairs):
        var e = Int(sel.unsafe_load(i))
        var slot = Atomic.fetch_add(cnt.unsafe_bitcast[Int32]().unsafe_offset(Int(n_experts)).unsafe_offset(e), Int32(1))
        order.unsafe_store(Int(poff.unsafe_load(e)) + Int(slot), Float32(i))
