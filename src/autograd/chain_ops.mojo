# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# THE CHAIN FAMILY (lane w1199, 2026-12-31): the bodies a fused chain of elementwise steps needs beyond its forward
# launch (autograd/import_ops.mojo THE CHAIN, OP_IMP_CHAIN_FWD, which stays where it is). Codes OP_CHN_FIRST ..
# OP_CHN_LAST (4620..4669) are this family; sequence/dispatch.mojo routes and fences them. Shared by HostExec and
# DeviceExec, so the host column and every GPU run the same bodies. The proofs, step by step:
# ~/mojolearn-evidence/w1199/proofs.md.
#
# THE BACKWARD OF A CHAIN (OP_CHN_VJP, OP_CHN_VJP_PART). The chain's forward keeps r <- F(g_s(r, o_s)) in a register
# (F = ftz), r[0] = F(lead[t]), r[s + 1] the word step s stores. Its backward into ONE operand (the TARGET: a slot of
# the launch) is one launch: per output word t the upstream word g = ld(upstream, t) walks the steps from the last to
# the first,
#     g <- F(v_s(g, r[s], r[s + 1], o_s)),
# v_s the VJP word the step's OWN backward launch computes: `_unary_vjp_value` (the tape's maps), `imp_unary_vjp_value`
# (the import family's maps), `bin_vjp_value` (the four pairs): called, not copied (AGENTS.md "One body per
# operation"). The walk ends at the step that reads the target beside the register, with that operand's VJP word, or
# after the first step, where g is the gradient word of the register's first word (the lead).
# WHY THESE ARE THE UNFUSED BACKWARD'S WORDS (autograd/tape.mojo `_backward`). Between two steps the unfused graph holds
# an intermediate with ONE reader (that is what made it a chain), so its gradient is one contribution, the FIRST:
#   a tape map or pair writes st(p.grad, t, v) = F(v) (OP_AG_UNARY_VJP, OP_AG_BIN_VJP), and the step before loads
#   ld = F(F(v)) = F(v);
#   a same-shape add's operand, and a subtraction's first, BORROWS the add's gradient buffer (no launch, no word
#   changed): the step before loads F of the word the add loaded, which is that word (it was stored through st);
#   the import family's map writes st(p.grad, t, v) whole (its destination is not zero-filled: autograd/
#   import_rules.mojo `zeroed_destination`); a kind without a gradient leaves a zero-filled destination, and
#   `imp_unary_vjp_value` answers +0.0 for it: the same word;
#   a step that reads the step before it TWICE (x op x) has two edges into the one intermediate: the first is written,
#   the second added by OP_AG_ACCUMULATE: add(F(v0), F(v1)), which is what `chain_vjp_through` computes;
#   an import-family pair (pow, minimum, maximum; a comparison and a logical pair have no gradient) is a custom node
#   whose rule writes st(`imp_binary_vjp_value`) whole into an operand of its output's very shape (OP_IMP_BIN_VJP;
#   autograd/import_api.mojo `_binary_vjp`), and leaves a zero-filled destination for a kind without a gradient, for
#   which that function answers +0.0. (An operand of such a pair that broadcasts, or has the output's words in another
#   rank, takes that rule's own fold: the session does not launch the chain's backward for it.)
# The registers the VJP words read are the forward's words: r[s] for s below the last is recomputed by the forward's
# own loop on the same operand words, and the last one is loaded from the stored output (st stored F(r) = r). Only the
# registers a walk reads are made (the host says how many: Args.i10): relu, sigmoid, tanh, exp, sqrt and the
# reciprocal differentiate from their RESULT, a scale and the pass-through pairs from nothing, so the activation after
# a trained layer recomputes nothing or a cheap step or two.
# No fused multiply-add can appear and nothing is reassociated, by the forward's argument (autograd/import_ops.mojo THE
# CHAIN; proofs.md section 0): every product is the pinned product, and every word that passes from one step to the
# next passes through F's select.
#
# THE SLOTS, both bodies: the chain's table exactly as its forward launch carried it (p1 .. p7 the operands, i0 the
# steps, i1 / i2 the output's matrix view, i3 .. i8 the step words, f0 .. f7 the float pairs), and
#   p8 the upstream gradient (the node's), p9 the forward's output;
#   i9 the target's slot (1 .. 7; 1 is the lead);
#   i10 which registers the walk reads: bits 0-3 how many of r[0], r[1], .. are made (0: none; 1: the lead's word is
#       loaded; k: and steps 0 .. k - 2 run), bit 4 the last register is loaded from p9;
#   OP_CHN_VJP: p0 the destination, one word an output word (the target has the output's shape);
#   OP_CHN_VJP_PART (the target broadcasts: its gradient is the blocked fold of the VJP words over the axes it
#       broadcasts along, the fold of autograd/ops.mojo THE BLOCKED FOLD with the thread mapping, the leaf length and the
#       partial layout of OP_AGK_BIN_VJP_PART): p0 the leaf partials, p10 the finished outputs where a fold is one
#       leaf an output; i11 bits 0-1 the axis + 1 (AXIS_ALL, AXIS_ROWS, AXIS_COLS), bit 2 one leaf an output, bit 3 the
#       target's VJP is the upstream itself (an add's operand, a subtraction's first): the unfused backward then folds
#       the stored upstream with OP_AG_REDUCE_PART, whose one-leaf form multiplies by its factor 1, where
#       OP_AGK_BIN_VJP_PART does not; the bit keeps that statement.
#
# A CHAIN INTO A REDUCTION (OP_CHN_FOLD_PART): sum(chain(x)) or mean(chain(x)), over every word or an axis of the
# matrix view, with the chain's word computed in the fold's own leaf: the n words are never stored. The same bits as
# the chain's launch followed by the tape's blocked fold (autograd/tape.mojo `_reduce`, autograd/fold.mojo
# `blocked_fold`), by LOSS_REDUCED's argument (autograd/fold_ops.mojo): the unfused leaf (OP_AG_REDUCE_PART) adds
# ld(chain's stored word) = F(F(r)) = r, the word `chain_word` returns; the leaf's thread mapping, length, order of
# adds (ascending from +0.0) and finish (`ag_part_finish`: one leaf an output stores mul(add(0, s), factor), else the
# partial) are its statements, and the tree above the leaves is the fold's own launches. Slots: the chain's table
# with at most THREE float pairs (f0 .. f5), and p0 the leaf partials, p10 the finished outputs where a fold is one
# leaf an output, f6 the fold's factor (1, or 1 / count for a mean), i11 bits 0-1 the axis + 1, bit 2 one leaf an
# output. Compiled only with -D MOJOLEARN_GRAPH_CHAIN_FOLD (autograd/chain_api.mojo CHAIN_FOLD).
#
# Metal rules (autograd/ops.mojo `_ld_right`; AGENTS.md part 6): an operand is read through a branch a slot, never a
# pointer select; every function a body reaches is @always_inline; the walk is ONE loop with one body, as the forward
# is. The kinds are run-time words, as in the unfused bodies; the bodies are compiled only into a build made with
# -D MOJOLEARN_GRAPH_CHAIN_BACKWARD (autograd/chain_rule.mojo CHAIN_BACKWARD), so no default build meets the shader
# compiler with them.
from sequence.ops import Args, ld, st, add, mul
from checks.numerics import ftz
from autograd.ops import (
    RELU, MULTIPLY, DIVIDE, AXIS_ALL, AXIS_ROWS, AG_FOLD_LEAF, AG_VEC, F4, ld4, st4, _unary_vjp_value, bin_vjp_value,
)
from autograd.import_ops import (
    CHAIN_TAPE, CHAIN_IMPORT, CHAIN_PAIR, CHAIN_AT_SAME, _chain_word, _chain_f0, _chain_f1, _chain_ld, _chain_ld4,
    _chain_at, chain_value, imp_unary_vjp_value, chain_word, CHAIN_PAIR_IMPORT, imp_binary_vjp_value,
    IMP_POW, IMP_MINIMUM, IMP_MAXIMUM,
)

comptime OP_CHN_VJP = 4620
comptime OP_CHN_VJP_PART = 4621
comptime OP_CHN_FOLD_PART = 4622
comptime OP_CHN_FIRST = 4620
comptime OP_CHN_LAST = 4669

#: Args.i10 (the file's note)
comptime CHN_MADE_MASK = 15
comptime CHN_READS_OUTPUT = 16
#: Args.i11 of OP_CHN_VJP_PART (the file's note)
comptime CHN_FOLD_AXIS_MASK = 3
comptime CHN_FOLD_SINGLE = 4
comptime CHN_FOLD_PASSES = 8


@always_inline
def _reg(k: Int, r0: Float32, r1: Float32, r2: Float32, r3: Float32, r4: Float32, r5: Float32, r6: Float32) -> Float32:
    """Register k of seven (a branch a register, the same on every thread)."""
    if k == 0:
        return r0
    if k == 1:
        return r1
    if k == 2:
        return r2
    if k == 3:
        return r3
    if k == 4:
        return r4
    if k == 5:
        return r5
    return r6


@always_inline
def _reg4(k: Int, r0: F4, r1: F4, r2: F4, r3: F4, r4: F4, r5: F4, r6: F4) -> F4:
    """`_reg` for four lanes."""
    if k == 0:
        return r0
    if k == 1:
        return r1
    if k == 2:
        return r2
    if k == 3:
        return r3
    if k == 4:
        return r4
    if k == 5:
        return r5
    return r6


@always_inline
def chain_vjp_through(a: Args, w: Int, g: Float32, r_in: Float32, r_out: Float32, o: Float32) -> Float32:
    """The VJP word of step word `w` into THE REGISTER it read (the step before it): g the upstream word, r_in the
    register the step read, r_out the word it stored, o the other operand's word (a pair that reads one). The unfused
    step's own function, with what its launch hands it: relu its RESULT where the body reads an input (autograd/tape.mojo
    `_backward`, lane w1009), log its input, the others of the tape's maps their result; an import map its input and its
    result; a pair the operand on the register's side. A step that read the register on both sides has two edges: the
    first's word written, the second's added (OP_AG_ACCUMULATE), each flushed as its store flushes it."""
    var family = w & 3
    var kind = (w >> 2) & 63
    if family == CHAIN_TAPE:
        var x = r_in
        if kind == RELU:
            x = r_out
        return _unary_vjp_value(kind, g, x, r_out, _chain_f0(a, (w >> 13) & 3))
    if family == CHAIN_IMPORT:
        return imp_unary_vjp_value(kind, g, r_in, r_out, _chain_f0(a, (w >> 13) & 3), _chain_f1(a, (w >> 13) & 3))
    if ((w >> 8) & 7) == 0:
        var first = ftz(_pair_vjp(w, 0, g, r_in, r_in, r_out))
        return add(first, ftz(_pair_vjp(w, 1, g, r_in, r_in, r_out)))
    if family == CHAIN_PAIR:
        return _pair_vjp(w, 0, g, r_in, o, r_out)
    return _pair_vjp(w, 1, g, o, r_in, r_out)


@always_inline
def _pair_vjp(w: Int, e: Int, g: Float32, x: Float32, y: Float32, z: Float32) -> Float32:
    """The VJP word of pair step word `w` into its operand e (0: x, 1: y), z the pair's stored word: the tape's four
    (`bin_vjp_value`), or the import family's (CHAIN_PAIR_IMPORT: `imp_binary_vjp_value`, whose launch, OP_IMP_BIN_VJP,
    stores it from the same loaded words; a kind without a gradient answers +0.0, the word of its zero-filled
    destination; no chain step is a `where`, so its condition word is 0)."""
    var kind = (w >> 2) & 63
    if (w & CHAIN_PAIR_IMPORT) != 0:
        return imp_binary_vjp_value(kind, e, g, x, y, z, Float32(0))
    return bin_vjp_value(kind, e, g, x, y, z)


@always_inline
def chain_vjp_operand(w: Int, g: Float32, r_in: Float32, r_out: Float32, o: Float32) -> Float32:
    """The VJP word of pair step word `w` into THE OPERAND it read beside the register: the pair's second operand
    where the register stood first (CHAIN_PAIR), its first where the register stood second."""
    if (w & 3) == CHAIN_PAIR:
        return _pair_vjp(w, 1, g, r_in, o, r_out)
    return _pair_vjp(w, 0, g, o, r_in, r_out)


@always_inline
def _reads_other(w: Int, target: Int) -> Bool:
    """Whether the backward of pair step word `w` loads the operand beside the register: a product's walk through reads
    it (the other factor) and its operand's own VJP does not (it reads the register); a quotient reads its divisor, which
    is that operand where the register stood first. An add and a subtraction read nothing (`bin_vjp_value`)."""
    var kind = (w >> 2) & 63
    if (w & CHAIN_PAIR_IMPORT) != 0:
        # (the import family's VJP reads both operands for every kind with a gradient: which of the two won, the base
        # and the exponent)
        return kind == IMP_POW or kind == IMP_MINIMUM or kind == IMP_MAXIMUM
    if kind == MULTIPLY:
        return ((w >> 8) & 7) != target
    return kind == DIVIDE and (w & 3) == CHAIN_PAIR


@always_inline
def chain_vjp_word(a: Args, t: Int) -> Float32:
    """The gradient word of the target (Args.i9) at output word t, before its store's flush (the file's note)."""
    var steps = a.i0
    var target = a.i9
    var made = a.i10 & CHN_MADE_MASK
    var r0 = Float32(0)
    var r1 = Float32(0)
    var r2 = Float32(0)
    var r3 = Float32(0)
    var r4 = Float32(0)
    var r5 = Float32(0)
    var r6 = Float32(0)
    if made > 0:
        # the forward's own loop (autograd/import_ops.mojo `op_imp_chain_fwd`), as far as the walk reads
        var r = ld(a.p1, t)
        r0 = r
        for s in range(made - 1):
            var w = _chain_word(a, s)
            var o = r
            var slot = (w >> 8) & 7
            if (w & 2) != 0 and slot != 0:
                o = _chain_ld(a, slot, _chain_at(a, (w >> 11) & 3, t))
            r = ftz(chain_value(a, w, r, o))
            var k = s + 1
            r1 = r if k == 1 else r1
            r2 = r if k == 2 else r2
            r3 = r if k == 3 else r3
            r4 = r if k == 4 else r4
            r5 = r if k == 5 else r5
    if (a.i10 & CHN_READS_OUTPUT) != 0:
        var stored = ld(a.p9, t)
        r1 = stored if steps == 1 else r1
        r2 = stored if steps == 2 else r2
        r3 = stored if steps == 3 else r3
        r4 = stored if steps == 4 else r4
        r5 = stored if steps == 5 else r5
        r6 = stored if steps == 6 else r6
    var g = ld(a.p8, t)
    var back = steps - 1
    while back >= 0:  # small-loop(a chain's steps: at most six), ONE body
        var w = _chain_word(a, back)
        var slot = (w >> 8) & 7
        var pair = (w & 2) != 0
        var r_in = _reg(back, r0, r1, r2, r3, r4, r5, r6)
        var r_out = _reg(back + 1, r0, r1, r2, r3, r4, r5, r6)
        var o = Float32(0)
        if pair and slot != 0 and _reads_other(w, target):
            o = _chain_ld(a, slot, _chain_at(a, (w >> 11) & 3, t))
        if pair and slot == target:
            return chain_vjp_operand(w, g, r_in, r_out, o)
        g = ftz(chain_vjp_through(a, w, g, r_in, r_out, o))
        back -= 1
    return g


@always_inline
def chain_vjp_word4(a: Args, t0: Int) -> F4:
    """`chain_vjp_word` for output words t0 .. t0 + 3 (autograd/ops.mojo FOUR ELEMENTS A THREAD): 16-byte loads of the
    upstream, the stored output, the lead and every operand of the output's shape; the scalar functions a lane."""
    var steps = a.i0
    var target = a.i9
    var made = a.i10 & CHN_MADE_MASK
    var r0 = F4(0)
    var r1 = F4(0)
    var r2 = F4(0)
    var r3 = F4(0)
    var r4 = F4(0)
    var r5 = F4(0)
    var r6 = F4(0)
    if made > 0:
        var r = ld4(a.p1, t0)
        r0 = r
        for s in range(made - 1):
            var w = _chain_word(a, s)
            var o = r
            var slot = (w >> 8) & 7
            if (w & 2) != 0 and slot != 0:
                var place = (w >> 11) & 3
                if place == CHAIN_AT_SAME:
                    o = _chain_ld4(a, slot, t0)
                else:
                    comptime for k in range(AG_VEC):
                        o[k] = _chain_ld(a, slot, _chain_at(a, place, t0 + k))
            var y = F4(0)
            comptime for k in range(AG_VEC):
                y[k] = ftz(chain_value(a, w, r[k], o[k]))
            r = y
            var at = s + 1
            r1 = r if at == 1 else r1
            r2 = r if at == 2 else r2
            r3 = r if at == 3 else r3
            r4 = r if at == 4 else r4
            r5 = r if at == 5 else r5
    if (a.i10 & CHN_READS_OUTPUT) != 0:
        var stored = ld4(a.p9, t0)
        r1 = stored if steps == 1 else r1
        r2 = stored if steps == 2 else r2
        r3 = stored if steps == 3 else r3
        r4 = stored if steps == 4 else r4
        r5 = stored if steps == 5 else r5
        r6 = stored if steps == 6 else r6
    var g = ld4(a.p8, t0)
    var back = steps - 1
    while back >= 0:  # small-loop(a chain's steps: at most six), ONE body
        var w = _chain_word(a, back)
        var slot = (w >> 8) & 7
        var pair = (w & 2) != 0
        var r_in = _reg4(back, r0, r1, r2, r3, r4, r5, r6)
        var r_out = _reg4(back + 1, r0, r1, r2, r3, r4, r5, r6)
        var o = F4(0)
        if pair and slot != 0 and _reads_other(w, target):
            var place = (w >> 11) & 3
            if place == CHAIN_AT_SAME:
                o = _chain_ld4(a, slot, t0)
            else:
                comptime for k in range(AG_VEC):
                    o[k] = _chain_ld(a, slot, _chain_at(a, place, t0 + k))
        var v = F4(0)
        if pair and slot == target:
            comptime for k in range(AG_VEC):
                v[k] = chain_vjp_operand(w, g[k], r_in[k], r_out[k], o[k])
            return v
        comptime for k in range(AG_VEC):
            v[k] = ftz(chain_vjp_through(a, w, g[k], r_in[k], r_out[k], o[k]))
        g = v
        back -= 1
    return g


@always_inline
def op_chn_vjp(t: Int, a: Args):
    """p0[t] = the target's gradient word at output word t (the file's note). Thread t = element t."""
    st(a.p0, t, chain_vjp_word(a, t))


@always_inline
def op_chn_vjp4(t0: Int, a: Args):
    """`op_chn_vjp` for output words t0 .. t0 + 3: one 16-byte store, each lane flushed as st flushes."""
    st4(a.p0, t0, chain_vjp_word4(a, t0))


@always_inline
def _chn_vjp_chain(a: Args, base: Int, stride: Int, count: Int) -> Float32:
    """The VJP words at base + k stride, k = 0 .. count - 1, each flushed as the word a store of it would hold, added
    ascending from +0.0: autograd/ops.mojo `_vjp_chain`'s adds in its order (that body issues eight terms ahead of their
    adds; the adds and their order are these)."""
    var s = Float32(0)
    for k in range(count):  # small-loop(one leaf of the blocked fold: at most AG_FOLD_LEAF = 64 terms), ONE body
        s = add(s, ftz(chain_vjp_word(a, base + k * stride)))
    return s


@always_inline
def op_chn_vjp_part(t: Int, a: Args):
    """Leaf t of the blocked fold of a broadcast target's VJP words (the file's note): autograd/ops.mojo
    `_agk_bin_vjp_part_v2`'s thread mapping and partial layout over the output's matrix view (i1 rows, i2 cols), leaves
    of AG_FOLD_LEAF terms. One leaf an output (CHN_FOLD_SINGLE): the finished word, +0.0 + the chain, to p10[t], times
    the factor 1 where the unfused fold is OP_AG_REDUCE_PART's (CHN_FOLD_PASSES: `ag_part_finish`'s statement); else the
    partial to p0[t]."""
    var rows = a.i1
    var cols = a.i2
    var B = AG_FOLD_LEAF
    var axis = (a.i11 & CHN_FOLD_AXIS_MASK) - 1
    var s: Float32
    if axis == AXIS_ALL:
        var lo = t * B
        s = _chn_vjp_chain(a, lo, 1, min(B, rows * cols - lo))
    elif axis == AXIS_ROWS:
        var c = t % cols
        var lo = (t // cols) * B
        s = _chn_vjp_chain(a, lo * cols + c, cols, min(B, rows - lo))
    else:
        var nb = max((cols + B - 1) // B, 1)
        var r = t // nb
        var lo = (t % nb) * B
        s = _chn_vjp_chain(a, r * cols + lo, 1, min(B, cols - lo))
    chn_vjp_part_finish(t, a, s)


@always_inline
def chn_vjp_part_finish(t: Int, a: Args, s: Float32):
    """The end of a leaf thread of OP_CHN_VJP_PART (the scalar body and the staged leaves, autograd/fold_kernels.mojo):
    one leaf an output: +0.0 + the chain to p10[t], times 1 where the unfused fold is OP_AG_REDUCE_PART's
    (CHN_FOLD_PASSES); else the partial to p0[t]."""
    if (a.i11 & CHN_FOLD_SINGLE) != 0:
        var v = add(Float32(0), s)
        if (a.i11 & CHN_FOLD_PASSES) != 0:
            v = mul(v, Float32(1))
        st(a.p10, t, v)
    else:
        st(a.p0, t, s)


@always_inline
def chn_part_axis(a: Args) -> Int:
    """The axis of a chain family fold leaf (Args.i11, bits 0-1: the axis + 1)."""
    return (a.i11 & CHN_FOLD_AXIS_MASK) - 1


@always_inline
def chn_fold_term(a: Args, i: Int) -> Float32:
    """Term i of OP_CHN_FOLD_PART (the scalar body's and the staged leaves'): the chain's word at i, the word a store of
    it holds and the unfused fold loads back."""
    var word = chain_word(a, i)
    return word


@always_inline
def _chn_fold_chain(a: Args, base: Int, stride: Int, count: Int) -> Float32:
    """The chain's words at base + k stride, k = 0 .. count - 1, added ascending from +0.0: autograd/ops.mojo
    `_fold_chain`'s adds in its order over the words its loads would return (that body issues eight loads ahead of
    their adds; the adds and their order are these)."""
    var s = Float32(0)
    for k in range(count):  # small-loop(one leaf of the blocked fold: at most AG_FOLD_LEAF = 64 terms), ONE body
        s = add(s, chn_fold_term(a, base + k * stride))
    return s


@always_inline
def op_chn_fold_part(t: Int, a: Args):
    """Leaf t of the blocked fold of a chain's words (the file's note, A CHAIN INTO A REDUCTION): autograd/ops.mojo
    `_ag_reduce_part_v2`'s thread mapping and partial layout over the chain's matrix view (i1 rows, i2 cols), leaves of
    AG_FOLD_LEAF terms, and `ag_part_finish`'s store: one leaf an output (CHN_FOLD_SINGLE) the finished word
    (+0.0 + the chain) times the factor f6 to p10[t], else the partial to p0[t]."""
    var rows = a.i1
    var cols = a.i2
    var B = AG_FOLD_LEAF
    var axis = (a.i11 & CHN_FOLD_AXIS_MASK) - 1
    var s: Float32
    if axis == AXIS_ALL:
        var lo = t * B
        s = _chn_fold_chain(a, lo, 1, min(B, rows * cols - lo))
    elif axis == AXIS_ROWS:
        var c = t % cols
        var lo = (t // cols) * B
        s = _chn_fold_chain(a, lo * cols + c, cols, min(B, rows - lo))
    else:
        var nb = max((cols + B - 1) // B, 1)
        var r = t // nb
        var lo = (t % nb) * B
        s = _chn_fold_chain(a, r * cols + lo, 1, min(B, cols - lo))
    chn_fold_part_finish(t, a, s)


@always_inline
def chn_fold_part_finish(t: Int, a: Args, s: Float32):
    """The end of a leaf thread of OP_CHN_FOLD_PART (the scalar body and the staged leaves): autograd/ops.mojo
    `ag_part_finish`'s store of a sum or a mean: one leaf an output: (+0.0 + the chain) times the factor f6 to p10[t];
    else the partial to p0[t]."""
    if (a.i11 & CHN_FOLD_SINGLE) != 0:
        st(a.p10, t, mul(add(Float32(0), s), a.f6))
    else:
        st(a.p0, t, s)


# `fast` ALONE (lane w1199): the chain's forward with a multiply and the add after it as one fused multiply-add
# (autograd/chain_ops_fast.mojo, a marked fast-only module: OP_CHN_FWD_FMA). The dispatch only: no `identical` build
# launches the code or compiles a statement of that body.
from checks.mode_policy import FAST_BUILD

comptime OP_CHN_FWD_FMA = 4623


@always_inline
def _apply_chain_fast(t: Int, a: Args):
    """OP_CHN_FWD_FMA's body, in a `fast` build (nothing in any other)."""
    comptime if FAST_BUILD:
        from autograd.chain_ops_fast import op_chn_fwd_fma
        op_chn_fwd_fma(t, a)
    return


@always_inline
def apply_chain[OP: Int](t: Int, a: Args):
    """The OP_CHN_FIRST..OP_CHN_LAST family (sequence/dispatch.mojo)."""
    comptime if OP == OP_CHN_VJP:
        op_chn_vjp(t, a)
    elif OP == OP_CHN_VJP_PART:
        op_chn_vjp_part(t, a)
    elif OP == OP_CHN_FOLD_PART:
        op_chn_fold_part(t, a)
    elif OP == OP_CHN_FWD_FMA:
        _apply_chain_fast(t, a)
