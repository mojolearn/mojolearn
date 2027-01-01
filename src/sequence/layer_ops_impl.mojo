# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The LayerNorm and sparse MoE entries over `Exec` (audit w981a, 2026-12-28: moved word for word out of
sequence/ops_impl.mojo, which holds the recurrent, MLP and series fits, so that the layer operations' library unit and
the layer members read none of them: an edit of a fit leaves their build keys alone). Each `<name>_impl` takes the
call's addresses and integer parameters as `List[Int]` and its float parameters as `List[Float64]`, and returns the
count the entry hands back. The same launches on the same words: no bit moves. No state."""
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from sequence.exec_trait import Exec
from sequence.exec_device import exec_lent, exec_in, exec_out, exec_land, exec_free  # lane w923
from sequence.ops import FP, Args, dummy_ptr, OP_MOE_OUT, OP_MOE_ROUTE
from sequence.layernorm_core import layer_norm_fwd_core, layer_norm_bwd_core
from sequence.moe_act_words import moe_options
from sequence.moe_act_launch import moe_launch_hidden
from sequence.moe_reg import MOE_BLOCK_EXPERTS, MOE_DEVGROUP
from sequence.moe_group import TILE_P, TILE_Q, moe_group_blocks
from sequence.ops_args import fptr, ival, fval

#: LN_FAST_NOFILL OUTCOME (M3 afc_ab_def, full board size, 1 run per arm,
#: 2026-10-04, lane/apple-fast-rec-ab2 @ 40027eb8e): layernorm 48.2 -> 45.5 ms,
#: output digest identical A == B. KEEP: the FAST + Apple default since then
#: (the old -D MOJOLEARN_LN_FAST_NOFILL name is harmless). Every other build
#: keeps the alloc + upload form.
# TOMBSTONE: MOJOLEARN_LN_FAST_NOFILL_OFF (superseded: LN_FAST_NOFILL won M3 afc_ab_def layernorm 48.2 -> 45.5 ms, digest
# identical) deleted 2026-11-15 by lane/expdel-04-neural; code recoverable at 3004379441.
# Restore: git apply experiments/removed/MOJOLEARN_LN_FAST_NOFILL_OFF.patch
comptime LN_NOFILL = GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU


def _ln_matrix[E: Exec](mut ex: E, address: Int, what: String, count: Int) raises -> FP:
    """layer_norm's x or dy on the executor."""
    var host = fptr(address, what)
    comptime if LN_NOFILL:
        if not exec_lent[E](address):
            return ex.bind(host, count)
    return exec_in(ex, Int(host), count)


def layer_norm_impl[E: Exec](mut ex: E, addrs: List[Int], ip: List[Int], fp: List[Float64]) raises -> Int:
    """LayerNorm forward and, with dy, backward (`sequence/layernorm.mojo`).
    addrs = [x (M, D), weight (D) or 0, bias (D) or 0, y (M, D) out (0 allowed
    with backward), dy (M, D) or 0, dx out or 0, dweight out or 0, dbias out or 0];
    ip = [M, D, has_weight, has_bias, backward]; fp = [eps]."""
    if len(addrs) != 8 or len(ip) != 5 or len(fp) != 1:
        raise Error("layer_norm: requires 8 addresses, 5 integer and 1 float parameters")
    var M = ival(ip, 0)
    var D = ival(ip, 1)
    var hw = ival(ip, 2) != 0
    var hb = ival(ip, 3) != 0
    var bwd = ival(ip, 4) != 0
    if M < 1 or D < 1:
        raise Error("layer_norm: M and D must be >= 1")
    # (lane w923) each array is a host address or a hand-off word, read and written where it lies
    # (sequence/exec_device.mojo `exec_in`); the order of addrs is the order of `held` below
    var lent = False
    for k in range(8):  # small-loop(the call's eight arrays)
        lent = lent or exec_lent[E](addrs[k])
    var X = _ln_matrix(ex, addrs[0], "x", M * D)
    var W = exec_in(ex, Int(fptr(addrs[1], "weight")), D) if hw else ex.alloc(D)
    var Bb = exec_in(ex, Int(fptr(addrs[2], "bias")), D) if hb else ex.alloc(D)
    var Y = exec_out(ex, addrs[3], M * D)
    var mean = ex.alloc(M)
    var rstd = ex.alloc(M)
    layer_norm_fwd_core(ex, X, W, Bb, Y, mean, rstd, M, D, hw, hb, fval(fp, 0))
    var DY = dummy_ptr()
    var DX = dummy_ptr()
    var DW = dummy_ptr()
    var DB = dummy_ptr()
    if bwd:
        DY = _ln_matrix(ex, addrs[4], "dy", M * D)
        DX = exec_out(ex, addrs[5], M * D)
        DW = exec_out(ex, addrs[6], D)
        DB = exec_out(ex, addrs[7], D)
        layer_norm_bwd_core(ex, X, W, DY, DX, DW, DB, mean, rstd, M, D, hw)
        exec_land(ex, Int(fptr(addrs[5], "dx")), DX, M * D)
        if hw:
            exec_land(ex, Int(fptr(addrs[6], "dweight")), DW, D)
        if hb:
            exec_land(ex, Int(fptr(addrs[7], "dbias")), DB, D)
    # a backward call may pass y = 0: y is then recomputed on the device (for
    # mean / rstd) but never crosses back (lane py-sequence)
    if not bwd or addrs[3] != 0:
        exec_land(ex, Int(fptr(addrs[3], "y")), Y, M * D)
    ex.sync()
    if lent:  # (the lent words forgotten by the executor, whose queue has drained)
        var held: List[FP] = [X, W, Bb, Y, DY, DX, DW, DB]
        for k in range(8):  # small-loop(the call's eight arrays)
            if exec_lent[E](addrs[k]):
                exec_free(ex, addrs[k], held[k])
    return M * D


def moe_forward_impl[E: Exec](mut ex: E, addrs: List[Int], ip: List[Int]) raises -> Int:
    """The Mixtral sparse MoE block forward (`sequence/moe.mojo`).
    addrs = [x (T, D), router (E, D), gate_up (E, 2F, D), down (E, D, F),
    y (T, D) out, logits (T, E) out, selected (T, k) out as floats,
    weights (T, k) out]; ip = [T, D, F, E, k, renormalise]."""
    if len(addrs) != 8 or len(ip) != 6:
        raise Error("moe_forward: requires 8 addresses and 6 integer parameters")
    var T = ival(ip, 0)
    var D = ival(ip, 1)
    var F = ival(ip, 2)
    var En = ival(ip, 3)
    var k = ival(ip, 4)
    if T < 1 or D < 1 or F < 1 or En < 1 or k < 1 or k > En:
        raise Error("moe_forward: T, D, F, E >= 1 and 1 <= k <= E")
    var Wg = ex.alloc_unfilled(En * D)
    ex.upload(Wg, fptr(addrs[1], "router"), En * D)
    var Gu = ex.alloc_unfilled(En * 2 * F * D)
    ex.upload(Gu, fptr(addrs[2], "gate_up_proj"), En * 2 * F * D)
    var Dn = ex.alloc_unfilled(En * D * F)
    ex.upload(Dn, fptr(addrs[3], "down_proj"), En * D * F)
    return moe_forward_run_impl(ex, addrs, T, D, F, En, k, ival(ip, 5), Wg, Gu, Dn)


# TOMBSTONE: moe_backward_impl / moe_backward_run_impl (superseded) deleted 2026-11-09 by lane/m1-followups-misc; code recoverable at 5b5490960d.
# Restore: git apply experiments/removed/MOE_BACKWARD_IMPL_CHAIN.patch
# The public moe_backward is autograd/route_ops.mojo moe_backward_addrs (the tape step's one address entry).


def _moe_devgroup_rest[E: Exec](
    mut ex: E, T: Int, D: Int, F: Int, En: Int, k: Int,
    X: FP, Gu: FP, Dn: FP, Sel: FP, W: FP, Y: FP, H: FP, act: Int,
) raises:
    """`moe_forward_core` after the route with the grouping on the device
    (MOJOLEARN_MOE_DEVGROUP): the same launches, the same words. Ends on a
    sync; the caller reads the outputs (lane neural-io-2: the downloads moved
    to `moe_forward_run_impl`, so the resident entry can skip them)."""
    if En > MOE_BLOCK_EXPERTS:
        raise Error("moe_forward devgroup: E <= " + String(MOE_BLOCK_EXPERTS) + " (the grouping kernels' one block)")
    var Order = ex.alloc(T * k)
    var Poff = ex.alloc(En + 1)
    var Cnt = ex.alloc(2 * En)
    var S = ex.alloc(T * k * D)
    var b = Args()
    b.p0 = X
    b.p1 = Gu
    b.p2 = Sel
    b.p3 = H
    b.p4 = Order
    b.p5 = Poff
    b.p7 = Cnt
    b.i0 = D
    b.i1 = F
    b.i2 = k
    b.i3 = En
    b.i4 = 1
    b.i6 = 1
    moe_launch_hidden(ex, b, T * k * F, act)
    var c = Args()
    c.p0 = H
    c.p1 = Dn
    c.p2 = Sel
    c.p3 = W
    c.p4 = Y
    c.p5 = S
    c.p6 = Order
    c.p7 = Poff
    c.i0 = D
    c.i1 = F
    c.i2 = k
    c.i3 = En
    c.i4 = 1
    c.i6 = 1  # grouped on the device (moe_mma_fast's out product reads this)
    ex.launch[OP_MOE_OUT](c, T * D)
    ex.sync()


def moe_forward_run_impl[E: Exec](
    mut ex: E, addrs: List[Int], T: Int, D: Int, F: Int, En: Int, k: Int, renorm: Int, Wg: FP, Gu: FP, Dn: FP,
) raises -> Int:
    """The MoE forward from x (addrs[0]) into addrs[4..7], the weights
    already on `ex`'s side at `Wg`, `Gu`, `Dn`: the executor's own upload
    (`moe_forward_impl`), or a device copy kept between calls (the GPU
    binding's `moe_forward` with a weight handle, lane gap-neural-overhead2).
    The same launches on the same words either way."""
    var X = ex.alloc_unfilled(T * D)
    ex.upload(X, fptr(addrs[0], "x"), T * D)
    var Y = ex.alloc(T * D)
    var L = ex.alloc(T * En)
    var Sel = ex.alloc(T * k)
    var W = ex.alloc(T * k)
    moe_forward_core(ex, X, Y, L, Sel, W, T, D, F, En, k, renorm, Wg, Gu, Dn)
    # four copies behind one wait (a `download` waits by itself)
    ex.download_async(fptr(addrs[4], "y"), Y, T * D)
    ex.download_async(fptr(addrs[5], "logits"), L, T * En)
    ex.download_async(fptr(addrs[6], "selected"), Sel, T * k)
    ex.download_async(fptr(addrs[7], "weights"), W, T * k)
    ex.sync()
    return T * D


def moe_forward_core[E: Exec](
    mut ex: E, X: FP, Y: FP, L: FP, Sel: FP, W: FP,
    T: Int, D: Int, F: Int, En: Int, k: Int, options: Int, Wg: FP, Gu: FP, Dn: FP,
) raises:
    """`options` is norm_topk_prob + 2 * hidden_act's code (sequence/moe_act.mojo).
    The MoE forward's launches from x at `X` into y (T, D) at `Y`, the
    router logits (T, E) at `L`, the picks (T, k, as floats) at `Sel` and
    their weights (T, k) at `W`, ending on a sync. Every output cell is
    stored by the route (L, Sel, W: `op_moe_route` and its tiled twins store
    each token's E logits and k picks) and the combine (Y: every (tok, d)
    from +0.0), so the outputs need no fill. Lane neural-io-2 split it out of
    `moe_forward_run_impl` (the host-array entry: upload x, this, download the
    four outputs) for an MoEBlock over device tensors
    (sequence/nn_graph_layer_member.mojo: nothing crosses the bus): the same
    launches on the same words, no bit moves."""
    var chosen = moe_options(options)
    var renorm = chosen[0]
    var act = chosen[1]
    var Pr = ex.alloc(T * En)
    var H = ex.alloc(T * k * F)
    var a = Args()
    a.p0 = X
    a.p1 = Wg
    a.p2 = L
    a.p3 = Sel
    a.p4 = W
    a.p5 = Pr
    a.i0 = D
    a.i1 = En
    a.i2 = k
    a.i3 = renorm
    ex.launch[OP_MOE_ROUTE](a, T)
    comptime if MOE_DEVGROUP:
        # lane apple-fast-moespeed: the device groups the pairs by expert
        # (sequence/moe_reg.mojo); no host round trip. The host executor
        # runs the items and reads none of Order, Poff, Cnt.
        if En <= MOE_BLOCK_EXPERTS:
            _moe_devgroup_rest(ex, T, D, F, En, k, X, Gu, Dn, Sel, W, Y, H, act)
            return
    # The pairs (token, pick) grouped by expert for the tiled device
    # products (lane neural-pass29, sequence/moe_tiled_fast.mojo): `order` the
    # pair indices grouped by expert, `poff` each expert's first pair,
    # `boff` each expert's first block of TILE_P pairs x TILE_Q outputs.
    # Grouped ON THE DEVICE inside the hidden product's launch (a.i6 = 2,
    # sequence/moe_group.mojo; lane cgr5-owed), any E; the grids are the
    # upper bound. The host executor runs the items and reads none of these.
    var n_ftiles = (F + TILE_Q - 1) // TILE_Q
    var n_dtiles = (D + TILE_Q - 1) // TILE_Q
    var blocks_h = moe_group_blocks(T * k, En, n_ftiles)
    var blocks_o = moe_group_blocks(T * k, En, n_dtiles)
    var Order = ex.alloc(T * k)
    var Poff = ex.alloc(En + 1)
    var BoffH = ex.alloc(En + 1)
    var BoffO = ex.alloc(En + 1)
    var Cnt = ex.alloc(2 * En)
    var S = ex.alloc(T * k * D)
    var b = Args()
    b.p0 = X
    b.p1 = Gu
    b.p2 = Sel
    b.p3 = H
    b.p4 = Order
    b.p5 = Poff
    b.p6 = BoffH
    b.i0 = D
    b.i1 = F
    b.i2 = k
    b.i3 = En
    b.p7 = Cnt
    b.p8 = BoffO
    b.i4 = blocks_h
    b.i5 = n_ftiles
    b.i6 = 2
    b.i7 = n_dtiles
    moe_launch_hidden(ex, b, T * k * F, act)
    var c = Args()
    c.p0 = H
    c.p1 = Dn
    c.p2 = Sel
    c.p3 = W
    c.p4 = Y
    c.p5 = S
    c.p6 = Order
    c.p7 = Poff
    c.p8 = BoffO
    c.i0 = D
    c.i1 = F
    c.i2 = k
    c.i3 = En
    c.i4 = blocks_o
    c.i5 = n_dtiles
    ex.launch[OP_MOE_OUT](c, T * D)
    ex.sync()
