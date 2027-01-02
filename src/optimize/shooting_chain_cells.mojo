# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A MULTIPLE-SHOOTING FIT'S ROWS IN BLOCKS AS A CHAIN WITH A BORDER (optimize/lsq_chain_cells.mojo): a segment is a node, its start the node's unknowns,
q the border, a trajectory a chain. optimize/lsq_model.mojo runs these cells between the chain's operations:

  compress  a segment's rows, its observations' and its gap's, gathered from optimize/shooting_cells.mojo's rows in blocks and reduced to a triangle
  lay       the scales d and the unknowns' own rows e, from a vector of the unknowns into the chain's order; a given first state is no unknown: d 0, e 1
  take      the factor's diagonal and the two solutions back into the unknowns' order

No launch, no allocation, no state. The arithmetic is pkpd/width_steps.mojo's, over the word W of the chain's cells."""
from core.width_words import uneg
from optimize.linalg_body import PI
from optimize.lsq_chain_cells import ChainShape, chain_compress_cell, chain_diagonal
from optimize.shooting_cells import (
    SH_B, SH_M, SH_N, SH_P, SH_Q, SH_S, SH_X, sh, shoot_data, shoot_first, shoot_row_words, shoot_start_of, shoot_state, shoot_trajectory,
)
from optimize.simplex_body import LpWords
from optimize.width_vectors import is_zero, wone, wzero
from pkpd.width_steps import WPtr, oa, om, osqrt


@always_inline
def shoot_chain(h: PI) -> ChainShape:
    return ChainShape(sh(h, SH_N), sh(h, SH_P), sh(h, SH_B), sh(h, SH_S))


@always_inline
def shoot_stack_at(h: PI, b: Int, k: Int) -> Int:
    """The first row of segment k of trajectory b where the rows are gathered: its observations' and n more, and a row of sums, a segment. b = B, k = 0:
    how many there are."""
    return b * (sh(h, SH_Q) * sh(h, SH_M) + sh(h, SH_S) * (sh(h, SH_N) + 1)) + sh(h, SH_Q) * shoot_first(h, k) + k * (sh(h, SH_N) + 1)


@always_inline
def shoot_segment_seen(h: PI, k: Int) -> Int:
    """The rows segment k of a trajectory has of the observations."""
    return sh(h, SH_Q) * (shoot_first(h, k + 1) - shoot_first(h, k))


@always_inline
def shoot_segment_row(h: PI, b: Int, k: Int, t: Int) -> Int:
    """The t-th row of segment k of trajectory b: the observations' by number observed and then by time, then its gap's."""
    var data = shoot_segment_seen(h, k)
    if t >= data:
        return shoot_data(h) + (b * (sh(h, SH_S) - 1) + k) * sh(h, SH_N) + t - data
    var seen = data // sh(h, SH_Q)
    var i = t // seen
    return (b * sh(h, SH_Q) + i) * sh(h, SH_M) + shoot_first(h, k) + t - i * seen


@always_inline
def shoot_compress_cell[W: DType](h: PI, rows: WPtr[W], stack: LpWords[W], triangles: LpWords[W], g: Int):
    """Segment g's rows [s_k | s_(k+1) | q | r], in `shoot_segment_row`'s order, and their triangle."""
    var s = shoot_chain(h)
    var n = s.n
    var p = s.p
    var wide = s.wide()
    var k = g
    var b = shoot_trajectory(h, k)
    var data = shoot_segment_seen(h, k)
    var count = data + (n if k < s.S - 1 else 0)
    var mine = stack.words_from(shoot_stack_at(h, b, k) * wide)
    for t in range(count):  # the segment's rows
        var src = rows.unsafe_offset(shoot_segment_row(h, b, k, t) * shoot_row_words(h))
        var row = mine.words_from(t * wide)
        for c in range(n):  # the segment's start, and the next one's
            row[c] = src[unsafe_offset=c]
            row[n + c] = src[unsafe_offset=n + p] if t - data == c else wzero[W]()
        for c in range(p):  # the numbers
            row[2 * n + c] = src[unsafe_offset=n + c]
        row[wide - 1] = src[unsafe_offset=n + p + 1]
    chain_compress_cell[W](s, mine, count, triangles.words_from(g * s.triangle()))


@always_inline
def shoot_chain_unknown(h: PI, t: Int) -> Int:
    """The unknown that word t of a vector in the chain's order is; negative for a given first state."""
    var p = sh(h, SH_P)
    if t < p:
        return t
    var g = (t - p) // sh(h, SH_N)
    return shoot_state(h, g, t - p - g * sh(h, SH_N))


@always_inline
def shoot_chain_word(h: PI, a: Int) -> Int:
    """`shoot_chain_unknown` turned round."""
    var p = sh(h, SH_P)
    if a < p:
        return a
    var i = 0
    var g = shoot_start_of(h, a, i)
    return p + g * sh(h, SH_N) + i


@always_inline
def shoot_chain_lay_cell[W: DType](h: PI, scale: WPtr[W], diag: WPtr[W], boxed: Bool, root: Scalar[W], d: LpWords[W], e: LpWords[W], t: Int):
    """Word t of d and e: the unknown's scale, and the root of its diagonal (`boxed`: the bounds' block) and the damping, root^2, together."""
    var a = shoot_chain_unknown(h, t)
    if a < 0:
        d[t] = wzero[W]()
        e[t] = wone[W]()
        return
    d[t] = scale[unsafe_offset=a]
    if not boxed:
        e[t] = root
        return
    var own = diag[unsafe_offset=a]
    e[t] = osqrt(oa(own, om(root, root)))


@always_inline
def shoot_chain_free_cell[W: DType](h: PI, held: WPtr[W], ridge: Scalar[W], d: LpWords[W], e: LpWords[W], t: Int):
    """Word t of d and e for dogbox's step over the unknowns that are not held (`held` 0), with `ridge` below them."""
    var a = shoot_chain_unknown(h, t)
    var free = False
    if a >= 0:
        free = is_zero(held[unsafe_offset=a])
    d[t] = wone[W]() if free else wzero[W]()
    e[t] = ridge if free else wone[W]()


@always_inline
def shoot_chain_take_cell[W: DType](h: PI, pivots: LpWords[W], border: LpWords[W], x: LpWords[W], z: LpWords[W], home: LpWords[W], u: Int):
    """Word u of a solve's three vectors, X words each, as optimize/lsq_model.mojo's MH_DIAGONAL, MH_STEP and MH_TURNED lie."""
    var size = sh(h, SH_X)
    var which = u // size
    var at = shoot_chain_word(h, u - which * size)
    if which == 0:
        home[u] = chain_diagonal[W](shoot_chain(h), pivots, border, at)
    elif which == 1:
        home[u] = x[at]
    else:
        home[u] = z[at]


@always_inline
def shoot_chain_taken_cell[W: DType](h: PI, pivots: LpWords[W], border: LpWords[W], x: LpWords[W], free: PI, kept: Int, home: LpWords[W], c: Int):
    """dogbox's: the diagonal at the c-th free unknown, and its step, which is less the solution (`LsqModel.newton`)."""
    var at = shoot_chain_word(h, Int(free[unsafe_offset=c]))
    home[c] = chain_diagonal[W](shoot_chain(h), pivots, border, at)
    home[kept + c] = uneg(x[at])
