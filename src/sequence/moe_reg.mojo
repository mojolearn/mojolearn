# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The MoE block on Apple FAST: register-tiled expert products, a tiled
router and the expert grouping on the device (lane apple-fast-moespeed,
2026-10-03).

WHERE THE TIME WENT (M3 board, FAST, synthetic 8,192 x 1,024, E 8, F 2,816,
top-2: 788.7 ms against torch-eager-bf16 37.7 ms). The two expert products
are 94 GFLOP; `moe_hidden_tiled_kernel` / `moe_out_tiled_kernel`
(sequence/moe_tiled.mojo) give each thread ONE output cell of a 16 x 8 tile,
so every fma reads two words from threadgroup memory (the x word and the
weight word): about 120 GFLOP/s. The router (`op_moe_route`) is one thread
per token, a serial 8 x 1,024 chain reading the token's x row strided across
the threads. Between the two, the entry synchronised, downloaded the picks,
grouped the pairs by expert on the host and uploaded four arrays.

MOJOLEARN_MOE_REGTILE (FAST + Apple): each thread holds a 4 x 4 block of
cells (the hidden product 4 x 4 gate AND 4 x 4 up chains), a block 64 pairs x
64 outputs of one expert, the operands staged RK = 16 at a time, so a slab
step is 8 (12) threadgroup reads for 16 (32) fmas. The router's logits are a
tiled kernel (one thread per (token, expert), the token block's x slab
shared), its softmax and top-k one thread per token as before. EVERY CELL'S
CHAIN IS THE ITEM'S: the same `ld` operands in ascending order through the
same `fma3` from +0.0; a short tail slab runs only its `cnt` terms. So the
words equal the tiled kernels' on the same build: no bit moves.

MOJOLEARN_MOE_DEVGROUP (with REGTILE): the pairs are grouped by expert on the
device (counts by atomic add, the offsets by one thread per expert, each pair
its slot by atomic add), so the forward has no host round trip. The slot
order inside an expert varies run to run; no cell's chain reads another
pair, so the words do not. The products' grids are the upper bound
(T k / 64 + E) x tiles; a block past its expert's pairs returns at once.
"""
from max.gpu import block_dim, block_idx, thread_idx
from std.memory import stack_allocation
from std.atomic import Atomic
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier

from core.accelerator_target import TARGET_HAS_APPLE_GPU
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST, NUMERIC_IDENTICAL, ftz, identical_div, identical_exp
from sequence.moe_act import moe_act
from sequence.ops import FP, add, fma3, ld, mul, st, sub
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

#: pairs per block, outputs per block, reduction slab, threads per block
comptime RM = 64
comptime RN = 64
comptime RK = 16
comptime RT = 256
#: threads along each tile axis (RT = RS * RS), cells per thread per axis
comptime RS = 16
comptime RC = 4
#: padded threadgroup row stride (writes transpose: no bank conflicts)
comptime RMP = RM + 1
comptime RNP = RN + 1
#: the router's logits: token block x experts <= RT, slab of RLK
comptime RLK = 8


def moe_reg_blocks(n_pairs: Int, n_experts: Int, n_out: Int) -> Int:
    """The products' grid upper bound: sum over e of ceil(c_e / RM) x tiles
    <= (n_pairs / RM + E) x tiles."""
    return (n_pairs // RM + n_experts) * ((n_out + RN - 1) // RN)


@always_inline
def _block_map(poff: FP, En: Int, nq: Int, b: Int) -> Tuple[Int, Int]:
    """(expert, tile within the expert) of block b, the experts' blocks in
    expert order; (-1, 0) past the last."""
    var base = 0
    for e in range(En):
        var c = Int(poff.unsafe_load(e + 1)) - Int(poff.unsafe_load(e))
        var nb = ((c + RM - 1) // RM) * nq
        if b < base + nb:
            return (e, b - base)
        base += nb
    return (-1, 0)


def moe_hidden_reg_kernel(
    x: FP, gu: FP, order: FP, poff: FP, h: FP, d_model: Int32, n_ff: Int32, top_k: Int32, n_experts: Int32,
):
    """'silu': the fused product, no activation word among its arguments."""
    _hidden_reg[False](x, gu, order, poff, h, d_model, n_ff, top_k, n_experts, 0)


def moe_hidden_reg_act_kernel(
    x: FP, gu: FP, order: FP, poff: FP, h: FP,
    d_model: Int32, n_ff: Int32, top_k: Int32, n_experts: Int32, act: Int32,
):
    """The same product under the activation of code `act`."""
    _hidden_reg[True](x, gu, order, poff, h, d_model, n_ff, top_k, n_experts, Int(act))


@always_inline
def _hidden_reg[ANY: Bool](
    x: FP, gu: FP, order: FP, poff: FP, h: FP,
    d_model: Int32, n_ff: Int32, top_k: Int32, n_experts: Int32, act: Int,
):
    """h[pair, f] = silu(g) * u (ANY: the activation of code `act`), g and u the item's chains over d, a block
    RM pairs x RN features of one expert, RC x RC cells a thread."""
    var D = Int(d_model)
    var F = Int(n_ff)
    var k = Int(top_k)
    var En = Int(n_experts)
    var nq = (F + RN - 1) // RN
    var m = _block_map(poff, En, nq, Int(block_idx.x))
    var e = m[0]
    if e < 0:
        return
    var ti = m[1] // nq
    var qi = m[1] - ti * nq
    var p0 = Int(poff.unsafe_load(e)) + ti * RM
    var p1 = Int(poff.unsafe_load(e + 1))
    var q0 = qi * RN
    var tid = Int(thread_idx.x)
    var tr = tid // RS
    var tc = tid - tr * RS
    var xs = stack_allocation[RK * RMP, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var gs = stack_allocation[RK * RNP, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var us = stack_allocation[RK * RNP, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    # the rows this thread stages: pair rows tr + RS l (their tokens), feature rows tr + RS l
    var ltok = Array[Int, RC](fill=-1)
    comptime for l in range(RC):
        var rp = p0 + tr + RS * l
        if rp < p1:
            ltok[l] = Int(order.unsafe_load(rp)) // k
    var g = Array[Float32, RC * RC](fill=Float32(0.0))
    var u = Array[Float32, RC * RC](fill=Float32(0.0))
    var d0 = 0
    while d0 < D:
        var cnt = min(RK, D - d0)
        comptime for l in range(RC):
            var xv = Float32(0.0)
            if tc < cnt and ltok[l] >= 0:
                xv = ld(x, ltok[l] * D + d0 + tc)
            xs[unsafe_offset=tc * RMP + tr + RS * l] = xv
            var f = q0 + tr + RS * l
            var gv = Float32(0.0)
            var uv = Float32(0.0)
            if tc < cnt and f < F:
                gv = ld(gu, (e * 2 * F + f) * D + d0 + tc)
                uv = ld(gu, (e * 2 * F + F + f) * D + d0 + tc)
            gs[unsafe_offset=tc * RNP + tr + RS * l] = gv
            us[unsafe_offset=tc * RNP + tr + RS * l] = uv
        barrier()
        if cnt == RK:
            comptime for i in range(RK):
                var av = Array[Float32, RC](fill=Float32(0.0))
                var gb = Array[Float32, RC](fill=Float32(0.0))
                var ub = Array[Float32, RC](fill=Float32(0.0))
                comptime for c in range(RC):
                    av[c] = xs[unsafe_offset=i * RMP + tr + RS * c]
                    gb[c] = gs[unsafe_offset=i * RNP + tc + RS * c]
                    ub[c] = us[unsafe_offset=i * RNP + tc + RS * c]
                comptime for a in range(RC):
                    comptime for b in range(RC):
                        g[a * RC + b] = fma3(av[a], gb[b], g[a * RC + b])
                        u[a * RC + b] = fma3(av[a], ub[b], u[a * RC + b])
        else:
            for i in range(cnt):
                var av = Array[Float32, RC](fill=Float32(0.0))
                var gb = Array[Float32, RC](fill=Float32(0.0))
                var ub = Array[Float32, RC](fill=Float32(0.0))
                comptime for c in range(RC):
                    av[c] = xs[unsafe_offset=i * RMP + tr + RS * c]
                    gb[c] = gs[unsafe_offset=i * RNP + tc + RS * c]
                    ub[c] = us[unsafe_offset=i * RNP + tc + RS * c]
                comptime for a in range(RC):
                    comptime for b in range(RC):
                        g[a * RC + b] = fma3(av[a], gb[b], g[a * RC + b])
                        u[a * RC + b] = fma3(av[a], ub[b], u[a * RC + b])
        barrier()
        d0 += RK
    comptime for a in range(RC):
        var rp = p0 + tr + RS * a
        if rp < p1:
            var pair = Int(order.unsafe_load(rp))
            comptime for b in range(RC):
                var f = q0 + tc + RS * b
                if f < F:
                    st(h, pair * F + f, mul(moe_act[ANY](g[a * RC + b], act), u[a * RC + b]))


def moe_out_reg_kernel(
    h: FP, dn: FP, order: FP, poff: FP, s: FP,
    d_model: Int32, n_ff: Int32, n_experts: Int32,
):
    """s[pair, d] = the item's chain h[pair, :] . down[e, d, :] over f
    ascending, a block RM pairs x RN outputs of one expert."""
    var D = Int(d_model)
    var F = Int(n_ff)
    var En = Int(n_experts)
    var nq = (D + RN - 1) // RN
    var m = _block_map(poff, En, nq, Int(block_idx.x))
    var e = m[0]
    if e < 0:
        return
    var ti = m[1] // nq
    var qi = m[1] - ti * nq
    var p0 = Int(poff.unsafe_load(e)) + ti * RM
    var p1 = Int(poff.unsafe_load(e + 1))
    var q0 = qi * RN
    var tid = Int(thread_idx.x)
    var tr = tid // RS
    var tc = tid - tr * RS
    var hs = stack_allocation[RK * RMP, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var ws = stack_allocation[RK * RNP, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var lpair = Array[Int, RC](fill=-1)
    comptime for l in range(RC):
        var rp = p0 + tr + RS * l
        if rp < p1:
            lpair[l] = Int(order.unsafe_load(rp))
    var acc = Array[Float32, RC * RC](fill=Float32(0.0))
    var f0 = 0
    while f0 < F:
        var cnt = min(RK, F - f0)
        comptime for l in range(RC):
            var hv = Float32(0.0)
            if tc < cnt and lpair[l] >= 0:
                hv = ld(h, lpair[l] * F + f0 + tc)
            hs[unsafe_offset=tc * RMP + tr + RS * l] = hv
            var d = q0 + tr + RS * l
            var wv = Float32(0.0)
            if tc < cnt and d < D:
                wv = ld(dn, (e * D + d) * F + f0 + tc)
            ws[unsafe_offset=tc * RNP + tr + RS * l] = wv
        barrier()
        if cnt == RK:
            comptime for i in range(RK):
                var av = Array[Float32, RC](fill=Float32(0.0))
                var bv = Array[Float32, RC](fill=Float32(0.0))
                comptime for c in range(RC):
                    av[c] = hs[unsafe_offset=i * RMP + tr + RS * c]
                    bv[c] = ws[unsafe_offset=i * RNP + tc + RS * c]
                comptime for a in range(RC):
                    comptime for b in range(RC):
                        acc[a * RC + b] = fma3(av[a], bv[b], acc[a * RC + b])
        else:
            for i in range(cnt):
                var av = Array[Float32, RC](fill=Float32(0.0))
                var bv = Array[Float32, RC](fill=Float32(0.0))
                comptime for c in range(RC):
                    av[c] = hs[unsafe_offset=i * RMP + tr + RS * c]
                    bv[c] = ws[unsafe_offset=i * RNP + tc + RS * c]
                comptime for a in range(RC):
                    comptime for b in range(RC):
                        acc[a * RC + b] = fma3(av[a], bv[b], acc[a * RC + b])
        barrier()
        f0 += RK
    comptime for a in range(RC):
        if lpair[a] >= 0:
            comptime for b in range(RC):
                var d = q0 + tc + RS * b
                if d < D:
                    s.unsafe_store(lpair[a] * D + d, acc[a * RC + b])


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
