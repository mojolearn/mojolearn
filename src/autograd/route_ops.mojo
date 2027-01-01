# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# MoE block backward on the tape (lane ag-moe-backward, 2026-10-19;
# the tape plan's path 5, now plan EXECUTOR_CONSOLIDATION_AND_CLEANUP (git history)).
# The kernels are autograd/kernels/moe.mojo.
#
# NEW CAPABILITY, NEW BITS: there is no hand MoE backward, so the tape owns
# the structure and every VJP is a new kernel; the words are defined by the
# fold orders below, the same on the host column and every GPU column (the
# bodies are Exec element functions), one bit version with all columns.
# The tape is the only MoE backward (lane x9-moe-gcn-rules, 2026-11-09): the
# MOJOLEARN_AUTOGRAD_MOE_OFF refusal arm is deleted (tombstone below).
#
# ---------------------------------------------------------------- the tape graph
#   x      (variable_into dx)        [T, D]
#   router (variable_into drouter)   [E, D]
#   gate_up(variable_into dgate_up) [E, 2F * D]
#   down   (variable_into ddown)     [E, D * F]
#   w = MOE_ROUTE(x, router)          [T, k]   logits, softmax, top-k, renormalised
#                                              weights (OP_MOE_ROUTE, the forward's
#                                              own launch); the picks and logits are
#                                              saved (non-differentiable, outside the
#                                              tape: the picks are piecewise constant)
#   h = MOE_HIDDEN(x, gate_up)        [P, F]   silu(gate) * up per pair (the gather
#                                              of x by the routing order inside;
#                                              OP_MOE_HIDDEN, the forward's op, item form)
#   y = MOE_OUT(h, down, w)           [T, D]   grad storage = the caller's dy (the seed,
#                                              read in place, no copy; OP_MOE_OUT, item form)
# Between the route and the hidden product the driver groups the pairs by
# expert (stable: each expert's pairs in ascending pair index), once; the
# hidden and out VJPs fold each expert's weight gradient over that order.
#
# ---------------------------------------------------------------- accumulation order
# x has two consumers. Contributions are applied in decreasing consumer
# index (autograd/tape.mojo): MOE_HIDDEN's dx (the k picks' terms added in
# ascending pick order) is written into dx first, then MOE_ROUTE's dx_r goes
# to scratch and the tape's OP_AG_ACCUMULATE adds it: dx = dx_e + dx_r.
# Every other gradient has one consumer and is written once in place. Inside
# the rules: dw[p] = h[p] . Q[p] over f; ddown and dgate_up over each
# expert's pairs ascending; drouter over tokens ascending; every
# contraction the identical GEMM's contract cell (leaves + balanced tree).
#
# ---------------------------------------------------------------- launch inventory
# forward: OP_MOE_ROUTE (T), grouping COUNT (E nb) + TOTAL (E) + BASE
# (E nb + 1) + SCATTER (P), OP_MOE_HIDDEN (P F), OP_MOE_OUT (T D)  = 7
# (the hidden and out ops with a.i4 = a.i6 = 0: their item bodies on every
# executor, h in pair order, which the VJPs below index; the grouped and
# register-tiled device forms store h in slot order and stay forward-only)
# backward: OUT: Q+dh (P F), DW (P), DDOWN (E D F); HIDDEN: DGU (P F), DX
# (T D), DGATEUP (E 2F D); ROUTE: ROUTE_VJP (T E), ROUTER_DX (T D),
# ROUTER_DW (E D); the tape's ACCUMULATE of dx (T D)                  = 10
# No zero fills (every rule writes every element of every destination,
# an expert with no pairs included), no host waits but the closing sync.
from std.sys.compile import is_defined

from autograd.tape import Tape, Tensor, BackwardRules
from sequence.exec_trait import Exec
from sequence.ops import FP, Args, OP_MOE_OUT, OP_MOE_ROUTE
from sequence.moe_act_words import moe_options
from sequence.moe_act_launch import moe_launch_dgu, moe_launch_hidden
from autograd.arg_words import fptr_word
from autograd.kernels.moe import (
    MOEB_GROUP_BLOCK,
    OP_MOEB_DDOWN,
    OP_MOEB_DGATEUP,
    OP_MOEB_DW,
    OP_MOEB_DX,
    OP_MOEB_GROUP_BASE,
    OP_MOEB_GROUP_COUNT,
    OP_MOEB_GROUP_SCATTER,
    OP_MOEB_GROUP_TOTAL,
    OP_MOEB_Q,
    OP_MOEB_ROUTE_VJP,
    OP_MOEB_ROUTER_DW,
    OP_MOEB_ROUTER_DX,
    moeb_group_blocks,
)

# TOMBSTONE: MOJOLEARN_AUTOGRAD_MOE_OFF (removed: the tape is the only MoE backward) deleted 2026-11-09 by lane/x9-moe-gcn-rules; code recoverable at origin/integ/pre-0867-w2 f59d913b0b.
# Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_MOE_OFF.patch

# Tags 112-114 (LayerNorm 1, recurrent 16-18, transformer 32-47, Mamba 48-63, LM 64-71).
comptime MOE_ROUTE = 112
comptime MOE_HIDDEN = 113
comptime MOE_OUT = 114

#: the pair indices travel as float words: exact below 2^24
comptime MOE_MAX_PAIRS = 1 << 24


@fieldwise_init
struct MoeRules(BackwardRules):
    """The MoE block's VJPs. Holds the routing (picks, logits) and the
    grouping (order, poff) the forward left on the executor; they must
    outlive the backward."""

    var T: Int
    var D: Int
    var F: Int
    var En: Int
    var k: Int
    var renorm: Int
    var sel: FP
    var logits: FP
    var order: FP
    var poff: FP
    var act: Int  # hidden_act's code (sequence/moe_act.mojo; 0 silu)

    def supports(self, tag: Int) -> Bool:
        return tag >= MOE_ROUTE and tag <= MOE_OUT

    def zeroed_destination(self, tag: Int, saved: Args, edge: Int) -> Bool:
        # every launch below stores every element of the destination it writes
        return False

    def writes_total(self, tag: Int, saved: Args, edge: Int) -> Bool:
        # the plain contract: the tape adds x's two contributions
        return False

    def apply[E: Exec](
        self, mut ex: E, tag: Int, saved: Args, output: FP, upstream: FP,
        inputs: List[FP], gradients: List[FP], rows: List[Int], cols: List[Int],
    ) raises:
        if tag == MOE_OUT:
            self._out(ex, upstream, inputs, gradients)
        elif tag == MOE_HIDDEN:
            self._hidden(ex, upstream, inputs, gradients)
        elif tag == MOE_ROUTE:
            self._route(ex, output, upstream, inputs, gradients)
        else:
            raise Error("unknown MoE backward rule")

    def _out[E: Exec](self, mut ex: E, dy: FP, inputs: List[FP], gradients: List[FP]) raises:
        # inputs [h, down, w]; gradients [dh, ddown, dw]
        var P = self.T * self.k
        var q = ex.alloc_unfilled(P * self.F)  # (each scratch here is written whole by the launch that makes it)
        var a = Args()
        a.p0 = dy
        a.p1 = inputs[1]
        a.p2 = self.sel
        a.p3 = q
        a.p4 = inputs[2]
        a.p5 = gradients[0]
        a.i0 = self.D
        a.i1 = self.F
        a.i2 = self.k
        ex.launch[OP_MOEB_Q](a, P * self.F)
        var b = Args()
        b.p0 = inputs[0]
        b.p1 = q
        b.p2 = gradients[2]
        b.i1 = self.F
        ex.launch[OP_MOEB_DW](b, P)
        var c = Args()
        c.p0 = dy
        c.p1 = inputs[0]
        c.p2 = inputs[2]
        c.p3 = self.order
        c.p4 = self.poff
        c.p5 = gradients[1]
        c.i0 = self.D
        c.i1 = self.F
        c.i2 = self.k
        ex.launch[OP_MOEB_DDOWN](c, self.En * self.D * self.F)
        ex.free(q)

    def _hidden[E: Exec](self, mut ex: E, dh: FP, inputs: List[FP], gradients: List[FP]) raises:
        # inputs [x, gate_up]; gradients [dx, dgate_up]
        var P = self.T * self.k
        var dgu = ex.alloc_unfilled(P * 2 * self.F)
        var a = Args()
        a.p0 = inputs[0]
        a.p1 = inputs[1]
        a.p2 = self.sel
        a.p4 = dh
        a.p5 = dgu
        a.i0 = self.D
        a.i1 = self.F
        a.i2 = self.k
        moe_launch_dgu(ex, a, P * self.F, self.act)
        var b = Args()
        b.p0 = dgu
        b.p1 = inputs[1]
        b.p2 = self.sel
        b.p3 = gradients[0]
        b.i0 = self.D
        b.i1 = self.F
        b.i2 = self.k
        ex.launch[OP_MOEB_DX](b, self.T * self.D)
        var c = Args()
        c.p0 = dgu
        c.p1 = inputs[0]
        c.p3 = self.order
        c.p4 = self.poff
        c.p5 = gradients[1]
        c.i0 = self.D
        c.i1 = self.F
        c.i2 = self.k
        ex.launch[OP_MOEB_DGATEUP](c, self.En * 2 * self.F * self.D)
        ex.free(dgu)

    def _route[E: Exec](self, mut ex: E, w: FP, dw: FP, inputs: List[FP], gradients: List[FP]) raises:
        # inputs [x, router]; gradients [dx, drouter]; output w
        var dl = ex.alloc_unfilled(self.T * self.En)
        var a = Args()
        a.p0 = self.logits
        a.p1 = self.sel
        a.p2 = w
        a.p3 = dw
        a.p4 = dl
        a.i1 = self.En
        a.i2 = self.k
        a.i3 = self.renorm
        ex.launch[OP_MOEB_ROUTE_VJP](a, self.T * self.En)
        var b = Args()
        b.p0 = dl
        b.p1 = inputs[1]
        b.p2 = gradients[0]
        b.i0 = self.D
        b.i1 = self.En
        ex.launch[OP_MOEB_ROUTER_DX](b, self.T * self.D)
        var c = Args()
        c.p0 = dl
        c.p1 = inputs[0]
        c.p2 = gradients[1]
        c.i0 = self.D
        c.i1 = self.En
        c.i2 = self.T
        ex.launch[OP_MOEB_ROUTER_DW](c, self.En * self.D)
        ex.free(dl)


def moe_group_pairs[E: Exec](mut ex: E, sel: FP, order: FP, poff: FP, n_pairs: Int, n_experts: Int) raises:
    """The pairs grouped by expert, stable: order[poff[e] .. poff[e + 1])
    holds expert e's pair indices ascending (as float words). Integer
    counts only, so the result is exact on every executor."""
    var nb = moeb_group_blocks(n_pairs)
    var cnt = ex.alloc(n_experts * nb)
    var tot = ex.alloc(n_experts)
    var base = ex.alloc(n_experts * nb)
    var a = Args()
    a.p0 = sel
    a.p1 = cnt
    a.p2 = tot
    a.p3 = poff
    a.p4 = base
    a.p5 = order
    a.i0 = n_pairs
    a.i1 = n_experts
    a.i2 = nb
    ex.launch[OP_MOEB_GROUP_COUNT](a, n_experts * nb)
    ex.launch[OP_MOEB_GROUP_TOTAL](a, n_experts)
    ex.launch[OP_MOEB_GROUP_BASE](a, n_experts * nb + 1)
    ex.launch[OP_MOEB_GROUP_SCATTER](a, n_pairs)
    ex.free(base)
    ex.free(tot)
    ex.free(cnt)


def moe_backward_shape_check(T: Int, D: Int, F: Int, En: Int, k: Int) raises:
    """The MoE backward's one shape check (the address entry below and the
    tape step both call it; the bindings no longer repeat it)."""
    if T < 1 or D < 1 or F < 1 or En < 1 or k < 1 or k > En:
        raise Error("moe_backward: T, D, F, E >= 1 and 1 <= k <= E")
    if T * k >= MOE_MAX_PAIRS:
        raise Error("moe_backward: T * k must be below 2^24")


def moe_tape_train_step[E: Exec](
    mut ex: E, X: FP, Wg: FP, Gu: FP, Dn: FP, DY: FP,
    DX: FP, DWg: FP, DGu: FP, DDn: FP, Y: FP, L: FP, Sel: FP, W: FP,
    T: Int, D: Int, F: Int, En: Int, k: Int, options: Int,
) raises:
    """`options` is norm_topk_prob + 2 * hidden_act's code (sequence/moe_act.mojo).
    One MoE block forward and backward on the tape, every buffer on
    `ex`'s side: from x [T, D], the router [E, D], gate_up [E, 2F, D],
    down [E, D, F] and the output cotangent dy [T, D], the forward's y,
    logits, picks and weights into Y, L, Sel, W and the gradients of x and
    the three weights into DX, DWg, DGu, DDn. Ends on a sync."""
    # removed-define refusal, here (every MoE backward reaches this function) and in core/experiment_guards_neural.mojo
    # TOMBSTONE: MOJOLEARN_AUTOGRAD_MOE_OFF (removed) deleted 2026-11-09 by lane/x9-moe-gcn-rules; code recoverable at origin/integ/pre-0867-w2 f59d913b0b.
    # Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_MOE_OFF.patch
    comptime assert not is_defined["MOJOLEARN_AUTOGRAD_MOE_OFF"](), "removed 2026-11-09 (lane/x9-moe-gcn-rules): MOJOLEARN_AUTOGRAD_MOE_OFF (the refusal of the MoE backward) is deleted; the tape is the only MoE backward. Restore with experiments/removed/MOJOLEARN_AUTOGRAD_MOE_OFF.patch"
    moe_backward_shape_check(T, D, F, En, k)
    var chosen = moe_options(options)
    var renorm = chosen[0]
    var act = chosen[1]
    var P = T * k
    # ---- forward: the route (the forward's own launch), the grouping, the products
    var Pr = ex.alloc(T * En)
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
    var order = ex.alloc(P)
    var poff = ex.alloc(En + 1)
    moe_group_pairs(ex, Sel, order, poff, P, En)
    var H = ex.alloc_unfilled(P * F)
    var b = Args()
    b.p0 = X
    b.p1 = Gu
    b.p2 = Sel
    b.p3 = H
    b.i0 = D
    b.i1 = F
    b.i2 = k
    # a.i4 = a.i6 = 0 (Args' zeros): the item body, h in pair order
    moe_launch_hidden(ex, b, P * F, act)
    var c = Args()
    c.p0 = H
    c.p1 = Dn
    c.p2 = Sel
    c.p3 = W
    c.p4 = Y
    c.i0 = D
    c.i1 = F
    c.i2 = k
    ex.launch[OP_MOE_OUT](c, T * D)
    # ---- record (no launches) and differentiate
    var tape = Tape()
    var x = tape.variable_into(ex, X, DX, T, D)
    var wg = tape.variable_into(ex, Wg, DWg, En, D)
    var gu = tape.variable_into(ex, Gu, DGu, En, 2 * F * D)
    var dn = tape.variable_into(ex, Dn, DDn, En, D * F)
    var w = tape.custom(ex, [x, wg], W, T, k, MOE_ROUTE, Args())
    var h = tape.custom(ex, [x, gu], H, P, F, MOE_HIDDEN, Args())
    var y = tape.custom_into(ex, [h, dn, w], Y, DY, T, D, MOE_OUT, Args())
    var seed = tape.variable(ex, DY, T, D, False)
    var rules = MoeRules(T, D, F, En, k, renorm, Sel, L, order, poff, act)
    tape.backward_with_rules(ex, y, seed, rules)
    tape.release(ex)
    ex.sync()
    ex.free(H)
    ex.free(poff)
    ex.free(order)
    ex.free(Pr)


def moe_backward_addrs[E: Exec](mut ex: E, addrs: List[Int], ip: List[Int], resident: List[Int]) raises -> Int:
    """`moe_backward_io` with host x, dy and dx (every binding's host-array
    entry)."""
    return moe_backward_io(ex, addrs, ip, resident, List[Int]())


def moe_backward_io[E: Exec](mut ex: E, addrs: List[Int], ip: List[Int], resident: List[Int],
                             io: List[Int]) raises -> Int:
    """The public `moe_backward` (every binding: CPU and GPU) straight onto
    the tape step `moe_tape_train_step`: upload x, dy and (unless resident)
    the three weights, run the tape, download the eight outputs.
    addrs = [x (T, D), router (E, D), gate_up (E, 2F, D), down (E, D, F),
    dy (T, D), dx (T, D) out, drouter (E, D) out, dgate_up (E, 2F, D) out,
    ddown (E, D, F) out, y (T, D) out, logits (T, E) out, selected (T, k)
    out as floats, weights (T, k) out]; ip = [T, D, F, E, k, renormalise + 2 * hidden_act's code]
    plus an optional seventh word (a `moe_weights_put` handle the GPU
    binding resolved into `resident`). `resident` is empty (upload the
    weights at addrs[1..3]) or the three device addresses of the router,
    gate_up and down copies, which are then read in place (addrs[1..3]
    unread). Lane m1-followups-misc replaced the hand chain
    `moe_backward_impl` / `moe_backward_run_impl` (sequence/ops_impl.mojo)
    and the Python doors `moe_backward_py` / `moe_backward_run` with this
    one entry: the same uploads, launches and downloads, no bit moves.

    `io` (lane vdf-seq, 2026-11-24: device-resident input consumed in place)
    is empty (x and dy uploaded from addrs[0] / addrs[4], dx downloaded to
    addrs[5]) or the three device addresses of resident x, dy and dx
    (T x D floats each, `seq_tensor_ptr`): x and dy are then read in place
    and dx is written in place (addrs[0], addrs[4], addrs[5] unread). The
    launches and their values are the same: no bit moves."""
    if len(io) != 0 and len(io) != 3:
        raise Error("moe_backward: the resident x, dy and dx are three device addresses")
    if len(addrs) != 13 or (len(ip) != 6 and len(ip) != 7):
        raise Error("moe_backward: requires 13 addresses and 6 or 7 integer parameters")
    if len(resident) != 0 and len(resident) != 3:
        raise Error("moe_backward: the resident weights are three device addresses")
    var T = ip[0]
    var D = ip[1]
    var F = ip[2]
    var En = ip[3]
    var k = ip[4]
    var renorm = ip[5]
    moe_backward_shape_check(T, D, F, En, k)
    var Wg: FP
    var Gu: FP
    var Dn: FP
    if len(resident) == 3:
        Wg = fptr_word(resident[0], "router")
        Gu = fptr_word(resident[1], "gate_up_proj")
        Dn = fptr_word(resident[2], "down_proj")
    else:
        Wg = ex.alloc_unfilled(En * D)
        ex.upload(Wg, fptr_word(addrs[1], "router"), En * D)
        Gu = ex.alloc_unfilled(En * 2 * F * D)
        ex.upload(Gu, fptr_word(addrs[2], "gate_up_proj"), En * 2 * F * D)
        Dn = ex.alloc_unfilled(En * D * F)
        ex.upload(Dn, fptr_word(addrs[3], "down_proj"), En * D * F)
    var X: FP
    var DY: FP
    var DX: FP
    if len(io) == 3:
        X = fptr_word(io[0], "x")
        DY = fptr_word(io[1], "dy")
        DX = fptr_word(io[2], "dx")
    else:
        X = ex.alloc_unfilled(T * D)
        ex.upload(X, fptr_word(addrs[0], "x"), T * D)
        DY = ex.alloc_unfilled(T * D)
        ex.upload(DY, fptr_word(addrs[4], "dy"), T * D)
        DX = ex.alloc(T * D)
    var DWg = ex.alloc(En * D)
    var DGu = ex.alloc(En * 2 * F * D)
    var DDn = ex.alloc(En * D * F)
    var Y = ex.alloc(T * D)
    var L = ex.alloc(T * En)
    var Sel = ex.alloc(T * k)
    var W = ex.alloc(T * k)
    moe_tape_train_step(ex, X, Wg, Gu, Dn, DY, DX, DWg, DGu, DDn, Y, L, Sel, W, T, D, F, En, k, renorm)
    var dsts: List[FP] = [
        fptr_word(addrs[6], "drouter"), fptr_word(addrs[7], "dgate_up"), fptr_word(addrs[8], "ddown"),
        fptr_word(addrs[9], "y"), fptr_word(addrs[10], "logits"), fptr_word(addrs[11], "selected"),
        fptr_word(addrs[12], "weights"),
    ]
    var srcs: List[FP] = [DWg, DGu, DDn, Y, L, Sel, W]
    var counts: List[Int] = [En * D, En * 2 * F * D, En * D * F, T * D, T * En, T * k, T * k]
    if len(io) != 3:
        dsts.append(fptr_word(addrs[5], "dx"))
        srcs.append(DX)
        counts.append(T * D)
    for j in range(len(dsts)):  # small-loop(the step's seven or eight answers): a queued copy each, one wait
        ex.download_async(dsts[j], srcs[j], counts[j])
    ex.sync()
    return T * D
