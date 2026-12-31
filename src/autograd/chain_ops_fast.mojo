# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`fast` ALONE: A MULTIPLY AND THE ADD THAT FOLLOWS IT, INSIDE A CHAIN, AS ONE FUSED MULTIPLY-ADD (lane w1199,
2026-12-31; ~/mojolearn-evidence/w1176/next/chain_fma_fast.md).

Compiled into a build only where it does NOT promise identical bits (`checks/mode_policy.mojo` `FAST_BUILD`):
autograd/chain_api.mojo `_launch_forward` reaches `chain_fma_mark`, autograd/chain_ops.mojo `_apply_chain_fast` and
autograd/fold_kernels.mojo's two small routes reach the bodies, each through one `comptime if FAST_BUILD` at the top of
a function, and through nothing else. An experiment behind its own define, DEFAULT OFF until its A/B (AGENTS.md
"Experiments"; docs/apple-fast/EXPERIMENTS.md MOJOLEARN_GRAPH_FAST_FMA_CHAIN, "written, A/B owed"); defining it in an
`identical` build is a compile error there (autograd/chain_api.mojo `_launch_forward`).

  -D MOJOLEARN_GRAPH_FAST_FMA_CHAIN=1   GRAPH_FAST_FMA_CHAIN. In a chain's one launch (autograd/import_ops.mojo THE
        CHAIN), a step multiply(register, a) of the tape's own followed by its add or subtract of an operand b is
        r <- fma(register, a, b) (subtract: fma(register, a, -b); b minus the product: fma(-register, a, b)): ONE
        rounding where the identical chain rounds the product (the pinned product) and then the sum, and one
        instruction for two where the device has it. The product is read by the add alone (every step of a chain is
        read by the next alone), so nothing else sees that it was never rounded. The value differs from the identical
        chain's by at most one rounding of the product (it is the more accurate one). What it saves: an operation a
        word a pair. Only a chain that records no gradient takes it: a recorded chain's backward makes the forward's
        registers again with the identical loop, and is left on the identical forward so that the two agree.

The launch's words are the chain's (autograd/import_ops.mojo THE CHAIN) with two more bits a step word, written by
`chain_fma_mark` on the host once a launch: bit 16 (CHAIN_FMA_HEAD) on the multiply (its product is not formed: its
two factors are kept), bit 17 (CHAIN_FMA_TAIL) on the add or subtract that takes them.

Self-contained: this module imports the chain's cells (autograd/import_ops.mojo, a kernel body file that dispatches to
nothing here) and the tape's kinds, never autograd/chain_ops.mojo, autograd/chain_api.mojo or
autograd/fold_kernels.mojo, so the dispatch adds no import cycle. State: none."""
from std.math import fma
from std.sys.compile import is_defined
from sequence.ops import Args, ld, st
from checks.numerics import ftz
from autograd.ops import ADD, SUBTRACT, MULTIPLY, AG_VEC, F4, ld4, st4
from autograd.import_ops import (
    CHAIN_PAIR, CHAIN_PAIR_IMPORT, CHAIN_AT_SAME, _chain_word, _chain_ld, _chain_ld4, _chain_at, chain_value,
)

#: DEFAULT ON IN `fast`, BY JUDGMENT (Fable, lane w1251, 2026-12-31; AGENTS.md "Fable judges the optimizer's switches";
#: no A/B owed): -D MOJOLEARN_GRAPH_FAST_FMA_CHAIN_OFF=1 ends it. Lane w1223 wrote "FAST-ON as soon as the chain is on":
#: one rounding for two (the more accurate value), one instruction for two, in a launch the chain makes anyway; the
#: chain is on wherever the build holds its kernels (autograd/chain_rule.mojo CHAIN_KERNEL), and where it does not this
#: launch is never reached. `fast` is judged on speed and on quality that does not go down: both hold by reading. The
#: old opt-in word, -D MOJOLEARN_GRAPH_FAST_FMA_CHAIN, is still refused in an `identical` build
#: (autograd/chain_api.mojo `chain_launch`) and changes nothing in a `fast` one.
comptime GRAPH_FAST_FMA_CHAIN = not is_defined["MOJOLEARN_GRAPH_FAST_FMA_CHAIN_OFF"]()
#: the two bits of a step word (the module note)
comptime CHAIN_FMA_HEAD = 1 << 16
comptime CHAIN_FMA_TAIL = 1 << 17


@always_inline
def _word_put(mut a: Args, step: Int, word: Int):
    if step == 0:
        a.i3 = word
    elif step == 1:
        a.i4 = word
    elif step == 2:
        a.i5 = word
    elif step == 3:
        a.i6 = word
    elif step == 4:
        a.i7 = word
    else:
        a.i8 = word


def chain_fma_mark(mut a: Args) -> Bool:
    """Mark, in the launch's step words, every multiply of the tape's own that the next step, its add or subtract of an
    operand (not of the register itself), absorbs; True when one was marked (the launch is then this module's). Once a
    launch: one walk over at most six step words."""
    var marked = False
    var s = 0
    while s + 1 < a.i0:  # small-loop(a chain's steps: at most six)
        var w = _chain_word(a, s)
        var after = _chain_word(a, s + 1)
        var product = (w & 2) != 0 and (w & CHAIN_PAIR_IMPORT) == 0 and ((w >> 2) & 63) == MULTIPLY
        var after_kind = (after >> 2) & 63
        var adds = ((after & 2) != 0 and (after & CHAIN_PAIR_IMPORT) == 0
                    and (after_kind == ADD or after_kind == SUBTRACT) and ((after >> 8) & 7) != 0)
        if product and adds:
            _word_put(a, s, w | CHAIN_FMA_HEAD)
            _word_put(a, s + 1, after | CHAIN_FMA_TAIL)
            marked = True
            s += 2
        else:
            s += 1
    return marked


@always_inline
def _fma_tail(w: Int, px: Float32, py: Float32, b: Float32) -> Float32:
    """The add or subtract that absorbs the product px py: px py + b; px py - b where the register stood first in a
    subtraction; b - px py where it stood second. One rounding."""
    if ((w >> 2) & 63) == ADD:
        return fma(px, py, b)
    if (w & 3) == CHAIN_PAIR:
        return fma(px, py, -b)
    return fma(-px, py, b)


@always_inline
def chain_word_fma(a: Args, t: Int) -> Float32:
    """THE CHAIN's word at output word t with its marked pairs fused: autograd/import_ops.mojo `chain_word`'s loop, a
    marked multiply keeping its two factors for the step after it."""
    var r = ld(a.p1, t)
    var px = Float32(0)
    var py = Float32(0)
    for s in range(a.i0):
        var w = _chain_word(a, s)
        var o = r
        var slot = (w >> 8) & 7
        if (w & 2) != 0 and slot != 0:
            o = _chain_ld(a, slot, _chain_at(a, (w >> 11) & 3, t))
        if (w & CHAIN_FMA_HEAD) != 0:
            px = r
            py = o
        elif (w & CHAIN_FMA_TAIL) != 0:
            r = ftz(_fma_tail(w, px, py, o))
        else:
            r = ftz(chain_value(a, w, r, o))
    return r


@always_inline
def op_chn_fwd_fma(t: Int, a: Args):
    """p0[t] = `chain_word_fma`. Thread t = element t."""
    st(a.p0, t, chain_word_fma(a, t))


@always_inline
def op_chn_fwd_fma4(t0: Int, a: Args):
    """`op_chn_fwd_fma` for output words t0 .. t0 + 3 (autograd/ops.mojo FOUR ELEMENTS A THREAD): 16-byte loads of the
    first operand and of every operand of the output's shape, one 16-byte store, the scalar functions a lane."""
    var r = ld4(a.p1, t0)
    var px = F4(0)
    var py = F4(0)
    for s in range(a.i0):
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
        if (w & CHAIN_FMA_HEAD) != 0:
            px = r
            py = o
        else:
            var y = F4(0)
            if (w & CHAIN_FMA_TAIL) != 0:
                comptime for k in range(AG_VEC):
                    y[k] = ftz(_fma_tail(w, px[k], py[k], o[k]))
            else:
                comptime for k in range(AG_VEC):
                    y[k] = ftz(chain_value(a, w, r[k], o[k]))
            r = y
    st4(a.p0, t0, r)
