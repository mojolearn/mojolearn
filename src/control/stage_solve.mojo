# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE STAGE OF A RICCATI SWEEP (lane w1296): the control's step k and gain K of min over v in 1/2 v'(Quu + mu I) v + (qu + Qux dx)' v, and the
value function's two derivatives that the stage hands to the one before it. Float64 in 64-bit words, one thread a problem; the small Cholesky
factor is the library's own (cholesky/chol_cell.mojo).

THE CONTROLS HELD. In an optimization (HELD False) the bounds lo <= u + v <= hi are kept by projected Newton steps (Bertsekas 1982; Tassa,
Mansard and Todorov 2014): a control at a bound whose gradient pushes outward is held, the others take the Newton step of their own block, cut
back where it leaves the box, until the set stands still under a whole step. In an adjoint (HELD True) the set is the solution's own and one solve
ends it. A held control has a row of zeros in K.

THE VALUE, for any k and K: V = Qxx + K'(Quu K + Qux) + Qxu K, v = qx + K'(Quu k + qu) + Qxu k, with Quu without mu.

Every sum ascends, a product added in one rounding (core/d64_words.mojo `dfma`). No launch, no allocation, no state. UNSAFE MEMORY OPERATIONS:
offsets inside the call's one array, the family's form."""
from cholesky.chol_cell import chol_backward_d64, chol_factor_d64, chol_forward_d64
from core.d64_words import D64, D64_HALF, D64_ONE, D64_ZERO, dadd, dge, dgt, dfma, dle, dlt, dmul, dneg, dsub

comptime WP = MutPointer[UInt64, MutAnyOrigin]
comptime HP = MutPointer[Int32, MutAnyOrigin]


@always_inline
def dot_from(w: WP, a: Int, step_a: Int, b: Int, step_b: Int, count: Int, first: D64) -> D64:
    """`first` and the sum over k < count, ascending, of w[a + k step_a] w[b + k step_b]."""
    var total = first
    for k in range(count):  # the terms
        total = dfma(w[unsafe_offset=a + k * step_a], w[unsafe_offset=b + k * step_b], total)
    return total


@always_inline
def stage_slots(n: Int, m: Int) -> Int:
    """The words of `stage_solve`'s and `stage_value`'s own: the factor, the free controls, the gradient, the step, the point tried, and Quu K + Qux."""
    return m * m + 4 * m + m * n


@always_inline
def _objective(w: WP, quu: Int, across: Int, qu: Int, mu: D64, m: Int, v: Int) -> D64:
    var total = D64_ZERO
    for a in range(m):  # small-loop(the controls)
        var row = dfma(mu, w[unsafe_offset=v + a], dot_from(w, quu + a * across, 1, v, 1, m, D64_ZERO))
        total = dfma(w[unsafe_offset=v + a], dfma(D64_HALF, row, w[unsafe_offset=qu + a]), total)
    return total


@always_inline
def stage_solve[HELD: Bool](w: WP, own: Int, quu: Int, across: Int, qu: Int, mu: D64, n: Int, m: Int, bounded: Bool, lo: Int, hi: Int,
                            u: Int, held: HP, gain: Int) -> Bool:
    """The step into column 0 and the gain into columns 1 .. n of the m x (1 + n) words at `gain`; Quu from w[quu], its rows (and Qux before them)
    `across` apart. False: the block of the free controls is not positive definite."""
    var factor = own
    var free = factor + m * m
    var slope = free + m
    var step = slope + m
    var tried = step + m
    var wide = 1 + n
    var k = tried + m  # (the first words of Quu K + Qux, which is formed after)
    # (k is kept beside the factor until it is final: with n >= 1 the m words fit there)
    for a in range(m):  # small-loop(the controls)
        w[unsafe_offset=k + a] = D64_ZERO
        w[unsafe_offset=free + a] = D64_ZERO
    var whole = False
    for turn in range(2 * m + 8):  # small-loop(the faces of the box a solve passes through)
        var same = turn > 0
        for a in range(m):  # small-loop(the controls)
            var g = dfma(mu, w[unsafe_offset=k + a], dot_from(w, quu + a * across, 1, k, 1, m, w[unsafe_offset=qu + a]))
            w[unsafe_offset=slope + a] = g
            var is_free = D64_ONE
            comptime if HELD:
                if held[unsafe_offset=a] != Int32(0):
                    is_free = D64_ZERO
            else:
                if bounded:
                    var low = dsub(w[unsafe_offset=lo + a], w[unsafe_offset=u + a])
                    var high = dsub(w[unsafe_offset=hi + a], w[unsafe_offset=u + a])
                    if (dle(w[unsafe_offset=k + a], low) and dgt(g, D64_ZERO)) or (dge(w[unsafe_offset=k + a], high) and dlt(g, D64_ZERO)):
                        is_free = D64_ZERO
            if w[unsafe_offset=free + a] != is_free:
                same = False
            w[unsafe_offset=free + a] = is_free
        if same and whole:
            break
        for a in range(m):  # small-loop(the free block, 1 on the diagonal of a held control)
            for c in range(m):
                var element = D64_ONE if a == c else D64_ZERO
                if w[unsafe_offset=free + a] != D64_ZERO and w[unsafe_offset=free + c] != D64_ZERO:
                    element = w[unsafe_offset=quu + a * across + c]
                    if a == c:
                        element = dadd(element, mu)
                w[unsafe_offset=factor + a * m + c] = element
        if chol_factor_d64(w, factor, factor, m) != 0:
            return False
        for a in range(m):  # small-loop(the controls)
            w[unsafe_offset=step + a] = dneg(w[unsafe_offset=slope + a]) if w[unsafe_offset=free + a] != D64_ZERO else D64_ZERO
        chol_forward_d64(w, factor, m, w, step, 1, step, 1)
        chol_backward_d64(w, factor, m, w, step, 1, step, 1)
        whole = True
        comptime if not HELD:
            if bounded:
                for a in range(m):  # small-loop(the controls)
                    var to = dadd(w[unsafe_offset=k + a], w[unsafe_offset=step + a])
                    if not (dge(to, dsub(w[unsafe_offset=lo + a], w[unsafe_offset=u + a]))
                            and dle(to, dsub(w[unsafe_offset=hi + a], w[unsafe_offset=u + a]))):
                        whole = False
        if whole:
            for a in range(m):  # small-loop(the controls)
                w[unsafe_offset=k + a] = dadd(w[unsafe_offset=k + a], w[unsafe_offset=step + a])
            if HELD or not bounded:
                break
            continue
        var here = _objective(w, quu, across, qu, mu, m, k)
        var scale = D64_ONE
        var lower = False
        for _ in range(24):  # small-loop(the halvings of a projected step)
            for a in range(m):  # small-loop(the controls)
                var low = dsub(w[unsafe_offset=lo + a], w[unsafe_offset=u + a])
                var high = dsub(w[unsafe_offset=hi + a], w[unsafe_offset=u + a])
                var to = dfma(scale, w[unsafe_offset=step + a], w[unsafe_offset=k + a])
                if dlt(to, low):
                    to = low
                if dgt(to, high):
                    to = high
                w[unsafe_offset=tried + a] = to
            if dlt(_objective(w, quu, across, qu, mu, m, tried), here):
                lower = True
                break
            scale = dmul(scale, D64_HALF)
        if not lower:
            break  # (no projected step lowers it: k stands at float64's resolution, over the factor of its own face)
        for a in range(m):  # small-loop(the controls)
            w[unsafe_offset=k + a] = w[unsafe_offset=tried + a]
    for a in range(m):  # small-loop(the controls)
        w[unsafe_offset=gain + a * wide] = w[unsafe_offset=k + a]
        for c in range(n):  # K's right side: -Qux, the rows of Q before Quu
            var element = D64_ZERO
            if w[unsafe_offset=free + a] != D64_ZERO:
                element = dneg(w[unsafe_offset=quu - n + a * across + c])
            w[unsafe_offset=gain + a * wide + 1 + c] = element
    for c in range(n):  # K, a solve a state
        var column = gain + 1 + c
        chol_forward_d64(w, factor, m, w, column, wide, column, wide)
        chol_backward_d64(w, factor, m, w, column, wide, column, wide)
    return True


@always_inline
def stage_value(w: WP, own: Int, q: Int, across: Int, qv: Int, n: Int, m: Int, gain: Int, value: Int):
    """V (n x n) and then v (n) at w[value], of Q (z x z at w[q]) and its gradient at w[qv] under the stage's k and K (module note)."""
    var wide = 1 + n
    var quu = q + n * across + n
    var weighed = own + m * m + 4 * m    # Quu K + Qux, m x n
    var pushed = own + m * m + m         # Quu k + qu, in the gradient's place
    for a in range(m):  # small-loop(the controls)
        w[unsafe_offset=pushed + a] = dot_from(w, quu + a * across, 1, gain, wide, m, w[unsafe_offset=qv + n + a])
        for c in range(n):
            w[unsafe_offset=weighed + a * n + c] = dot_from(w, quu + a * across, 1, gain + 1 + c, wide, m, w[unsafe_offset=quu - n + a * across + c])
    for r in range(n):
        for c in range(r + 1):  # the lower triangle, mirrored
            var element = dot_from(w, gain + 1 + r, wide, weighed + c, n, m, w[unsafe_offset=q + r * across + c])
            element = dot_from(w, q + n * across + r, across, gain + 1 + c, wide, m, element)
            w[unsafe_offset=value + r * n + c] = element
            w[unsafe_offset=value + c * n + r] = element
        var first = dot_from(w, gain + 1 + r, wide, pushed, 1, m, w[unsafe_offset=qv + r])
        w[unsafe_offset=value + n * n + r] = dot_from(w, q + n * across + r, across, gain, wide, m, first)
