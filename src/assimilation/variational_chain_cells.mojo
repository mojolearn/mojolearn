# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE UNIT OF A LAUNCH of a weak-constraint window eliminated by blocks (assimilation/variational_chain.mojo states the system): what the chain of
optimize/lsq_chain_cells.mojo is given, its own cells over float64 in 64-bit words, and the way back to the control. A unit writes words that no other unit
of its launch reads or writes. No allocation, no state.

WHERE THINGS STAND. Q = W n columns: column w n + c is the move of window w's linearized trajectory with number c of the state where a segment starts.
  slopes, weighed   by segment, column and number: F' and F' Q^-1, F a segment's move from its start to the next one's
  seen              by step, column and whitened number: the observations' moves, 0 in a missing row
The launch's integers that do not change stand as raw words at a header, HC_*, then the segments' first steps and the window's steps behind them."""
from assimilation.variational_words import (
    HC_BACK_B, HC_BACK_Q, HC_COLUMNS, HC_LEN, HC_ONE, HC_RIGHT, HC_S, HC_SEEN, HC_SLOPES, HC_W, HC_WEIGHED, HC_WIDE_B, HC_WIDE_Q, HC_WIDTH, HC_WINDOWS,
    VC_CHAIN_BACK, VC_CHAIN_EYES, VC_CHAIN_MERGE, VC_CHAIN_ROOT, VC_CHAIN_SHARE, WS_LEN, WS_ON,
)
from core.d64_words import D64, D64_ONE, D64_ZERO, dfma, dneg
from optimize.lsq_chain_cells import ChainShape, chain_back_cell, chain_square_merge_cell, chain_square_root_cell
from optimize.quad_words import QuadArgs
from optimize.word_column import WordP

comptime _W = DType.uint64


@always_inline
def _whole(w: WordP, head: Int, which: Int) -> Int:
    return Int(w[unsafe_offset=head + which])


@always_inline
def _shape(w: WordP, head: Int) -> ChainShape:
    return ChainShape(_whole(w, head, HC_ONE), 0, _whole(w, head, HC_W), _whole(w, head, HC_S))


@always_inline
def _inverse(w: WordP, at: Int, wide: Bool, n: Int, i: Int, c: Int) -> D64:
    """Word (i, c) of a covariance's inverse, a matrix or the variances' ones."""
    if wide:
        return w[unsafe_offset=at + i * n + c]
    return w[unsafe_offset=at + i] if i == c else D64_ZERO


@always_inline
def variational_chain_eyes(u: Int, a: QuadArgs, w: WordP):
    """VC_CHAIN_EYES. Number u % n of column u // n % Q where segment u // (Q n) starts: 1 where it is the number that the column moves. i0 the header."""
    var s = _shape(w, a.i0)
    var each = s.B * s.n * s.n
    var k = u // each
    var column = (u - k * each) // s.n
    var j = u - k * each - column * s.n
    var t = _whole(w, a.i0, HC_LEN + k)
    w[unsafe_offset=_whole(w, a.i0, HC_COLUMNS) + t * each + column * s.n + j] = D64_ONE if column % s.n == j else D64_ZERO


@always_inline
def variational_chain_share(t: Int, a: QuadArgs, w: WordP):
    """VC_CHAIN_SHARE. Word t of the segments' shares [s_k | s_(k+1) | right side], above the diagonal. i0 the header, i1 the shares."""
    var s = _shape(w, a.i0)
    var n = s.n
    var wide = s.wide()
    var g = t // s.triangle()
    var i = (t - g * s.triangle()) // wide
    var c = t - g * s.triangle() - i * wide
    var window = g // s.S
    var k = g - window * s.S
    var joined = k < s.S - 1
    var acc = D64_ZERO
    if c < i or i >= 2 * n or (not joined and (i >= n or (c >= n and c < 2 * n))):
        w[unsafe_offset=a.i1 + t] = acc
        return
    var columns = s.B * n
    var mine = window * n + i  # (the column that moves number i of the segment's start)
    var slopes = _whole(w, a.i0, HC_SLOPES) + (k * columns + mine) * n
    var weighed = _whole(w, a.i0, HC_WEIGHED) + k * columns * n
    if c == 2 * n:
        if i < n:
            var right = _whole(w, a.i0, HC_RIGHT) + (window * s.S + k) * n
            acc = w[unsafe_offset=right + i]
            for j in range(n if joined else 0):  # the next start's, through the segment
                acc = dfma(dneg(w[unsafe_offset=slopes + j]), w[unsafe_offset=right + n + j], acc)
    elif i >= n:
        acc = _inverse(w, _whole(w, a.i0, HC_BACK_Q), _whole(w, a.i0, HC_WIDE_Q) != 0, n, i - n, c - n)
    elif c >= n:
        acc = dneg(w[unsafe_offset=weighed + mine * n + c - n])
    else:
        if k == 0:
            acc = _inverse(w, _whole(w, a.i0, HC_BACK_B), _whole(w, a.i0, HC_WIDE_B) != 0, n, i, c)
        var width = _whole(w, a.i0, HC_WIDTH)
        var seen = _whole(w, a.i0, HC_SEEN)
        for step in range(_whole(w, a.i0, HC_LEN + k), _whole(w, a.i0, HC_LEN + k + 1)):  # the segment's steps
            var one = seen + (step * columns + mine) * width
            var other = seen + (step * columns + window * n + c) * width
            for e in range(width):  # an observation's whitened numbers
                acc = dfma(w[unsafe_offset=one + e], w[unsafe_offset=other + e], acc)
        for j in range(n if joined else 0):  # the model's error behind the segment
            acc = dfma(w[unsafe_offset=weighed + (window * n + c) * n + j], w[unsafe_offset=slopes + j], acc)
    w[unsafe_offset=a.i1 + t] = acc


@always_inline
def variational_chain_control(u: Int, a: QuadArgs, w: WordP):
    """VC_CHAIN_CONTROL. Number u of the control's step, e_k = s_k - F s_(k-1), of the moves s; 0 in a window that has ended. i0 the header, i1 s, i2 dst."""
    var s = _shape(w, a.i0)
    var n = s.n
    var g = u // n
    var i = u - g * n
    var window = g // s.S
    var k = g - window * s.S
    var acc = D64_ZERO
    if w[unsafe_offset=_whole(w, a.i0, HC_WINDOWS) + window * WS_LEN + WS_ON] != D64_ZERO:
        acc = w[unsafe_offset=a.i1 + u]
        if k > 0:
            var slopes = _whole(w, a.i0, HC_SLOPES) + ((k - 1) * s.B + window) * n * n
            for c in range(n):  # the numbers of the start before
                acc = dfma(dneg(w[unsafe_offset=slopes + c * n + i]), w[unsafe_offset=a.i1 + u - i - n + c], acc)
    w[unsafe_offset=a.i2 + u] = acc


@always_inline
def variational_chain_unit[CELL: Int](u: Int, a: QuadArgs, w: WordP):
    """Unit u of the launch CELL, one of VC_CHAIN_*. Of the chain's own: i0 the header, i1 the shares, i2 the pivot rows, i3 s, i4 the level."""
    comptime if CELL == VC_CHAIN_EYES:
        variational_chain_eyes(u, a, w)
    elif CELL == VC_CHAIN_SHARE:
        variational_chain_share(u, a, w)
    elif CELL == VC_CHAIN_MERGE:
        chain_square_merge_cell[_W](_shape(w, a.i0), w.unsafe_offset(a.i1), w.unsafe_offset(a.i2), a.i4, u)
    elif CELL == VC_CHAIN_ROOT:
        chain_square_root_cell[_W](_shape(w, a.i0), w.unsafe_offset(a.i1), w.unsafe_offset(a.i2), u)
    elif CELL == VC_CHAIN_BACK:
        chain_back_cell[_W](_shape(w, a.i0), w.unsafe_offset(a.i2), w.unsafe_offset(a.i3), a.i4, u)
    else:
        variational_chain_control(u, a, w)
