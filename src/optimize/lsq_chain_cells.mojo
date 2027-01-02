# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""LEAST SQUARES OF A CHAIN OF BLOCKS WITH A COMMON BORDER, A UNIT AT A TIME (optimize/lsq_chain.mojo runs these on the library's column, a thread or a
host task's item a unit): a multiple-shooting fit's steps (optimize/lsq_model.mojo), and any problem of states in a row, each tied to the next.

THE PROBLEM. B chains of S nodes; node i of a chain has n unknowns s_i, and p unknowns q, the border, are common to all. Every row of the matrix holds
words of one node, of the node behind it and of q alone: a row is [s_i | s_(i+1) | q | r], W = 2 n + p + 1 words with its right-hand side r.

THE ELIMINATION is by pairs of neighbours (S. J. Wright, Stable parallel algorithms for two-point boundary value problems, SIAM J. Sci. Stat. Comput.
13, 1992; for a square system optimize/bvp_cells.mojo), in orthogonal steps alone, so that no product of the matrix with itself is formed:

  compress  once a matrix: a segment's rows, those of node i and of what ties it to the next, into the W x W triangle of their QR
  leaf      once a factorization: that triangle, its columns scaled by d, over a row e_k for each of the node's unknowns: 2 n rows over
            [s_i s_(i+1) q r], a BLOCK, and p rows that hold q alone
  merge     two neighbouring blocks over (a, k) and (k, b): the 4 n rows over [s_k s_a s_b q r], V = 3 n + p + 1 words, are reflected so that the
            first n give s_k from its neighbours, the PIVOT ROWS [R | L | U | P | c], 2 n are the block over (a, b), and n hold q alone
  root      the last block of a chain: its first n rows are node 0's pivot rows, the others hold q alone
  border    all the rows that hold q alone, and p rows of its own d and e: one tall matrix, whose QR is the library's

All pairs of a level at once, ceil(log2 S) levels: node i > 0 is eliminated at the level j of its lowest set bit, its neighbours then being i - 2^j and
i + 2^j (none from S on). The blocks stay in place, at their first node.

AN UNKNOWN THAT IS NOT THERE, or is held, has d = 0 and e = 1: its column is zeros and its own row says x = 0, so the answer is 0 and no case of it is
made anywhere.

THE SOLVES. R x = c: the border, the roots, then the levels from the last to the first (`chain_back_cell`). R^T z = x: the levels from the first to the
last, each node gathering what the eliminated neighbours of every lower level hold of it, then the border (`chain_turned_cell`).

THE SYMMETRIC FORM, for a positive definite matrix that is no product of rows (a cost's second derivative): a segment's share is a symmetric matrix over
[s_i s_(i+1) q | b] and the same pairs are eliminated by Cholesky's method, which needs no pivoting there (`chain_square_*`). The pivot rows are laid
alike, so the way back is the same cell.

VECTORS lie as q, then the nodes, a chain's behind another's: p + B S n words. No launch, no allocation, no state; sums in the order stated."""
from checks.numerics import _nd_add, _nd_div, _nd_mul, _nd_nan, _nd_sub
from cholesky.trsm_cell import trsm_pivot, trsm_term
from optimize.linalg_body import opt_cholesky, opt_cholesky_solve, opt_sqrt
from optimize.simplex_body import VF
from x_decomp.tsqr_core import ts_fma, ts_reflector, ts_scale


struct ChainShape(ImplicitlyCopyable, Movable):
    """The sizes, and the places that follow from them (Int words only)."""

    var n: Int
    var p: Int
    var B: Int
    var S: Int

    @always_inline
    def __init__(out self, n: Int, p: Int, B: Int, S: Int):
        self.n = n
        self.p = p
        self.B = B
        self.S = S

    @always_inline
    def nodes(self) -> Int:
        return self.B * self.S

    @always_inline
    def wide(self) -> Int:
        """W: the words of a row over two nodes."""
        return 2 * self.n + self.p + 1

    @always_inline
    def over(self) -> Int:
        """V: the words of a row over three, a pivot row's."""
        return 3 * self.n + self.p + 1

    @always_inline
    def unknowns(self) -> Int:
        return self.p + self.nodes() * self.n

    @always_inline
    def triangle(self) -> Int:
        return self.wide() * self.wide()

    @always_inline
    def block(self) -> Int:
        return 2 * self.n * self.wide()

    @always_inline
    def pivots(self) -> Int:
        return self.n * self.over()

    @always_inline
    def leaf_room(self) -> Int:
        """What a leaf works in: the triangle without its last row, n rows below it, a row of sums."""
        return (self.wide() + self.n) * self.wide()

    @always_inline
    def merge_room(self) -> Int:
        return (4 * self.n + 1) * self.over()

    @always_inline
    def border_rows(self) -> Int:
        """q's own rows, p a leaf, n a node."""
        return self.p + self.nodes() * (self.p + self.n)

    @always_inline
    def pairs(self, level: Int) -> Int:
        """The pairs of blocks a chain has at a level."""
        return ((self.S + (1 << level) - 1) >> level) // 2

    def levels(self) -> Int:
        """The levels of the elimination: 0 of chains of one node."""
        var j = 0
        while (1 << j) < self.S:  # small-loop(the logarithm of a chain's nodes)
            j += 1
        return j

    @always_inline
    def eliminated(self, level: Int, t: Int, mut left: Int, mut right: Int) -> Int:
        """The node that pair t of a level eliminates, and its two neighbours there (-1: none behind it)."""
        var each = self.pairs(level)
        var b = t // each
        var i = (2 * (t - b * each) + 1) << level
        var k = b * self.S + i
        left = k - (1 << level)
        right = k + (1 << level) if i + (1 << level) < self.S else -1
        return k


# ---------------------------------------------------------------- one reflection


@always_inline
def chain_reflect(top: VF, low: VF, cols: Int, rows: Int, j: Int, sums: VF):
    """The reflection that takes column j of the `rows` rows at `low` (`cols` words each) into the one row at `top`, on the columns from j on: sign, size
    and scalar are x_decomp/tsqr_core.mojo's. A column that is zeros below is left. `sums`: cols words of the unit's own. The rows are passed in
    their order, twice, and a column's sum starts with its word at `top`."""
    var rest = Float32(0)
    for i in range(rows):  # column j, ascending
        rest = ts_fma(low[i * cols + j], low[i * cols + j], rest)
    if rest == Float32(0):
        return
    var x0 = top[j]
    var made = ts_reflector(x0, opt_sqrt(ts_fma(x0, x0, rest)))
    var over = _nd_div(Float32(1), made[1])
    for k in range(j + 1, cols):  # the other columns
        sums[k] = top[k]
    for i in range(rows):  # the rows below
        var v = _nd_mul(low[i * cols + j], over)
        low[i * cols + j] = v
        for k in range(j + 1, cols):  # one row
            sums[k] = ts_fma(v, low[i * cols + k], sums[k])
    top[j] = made[0]
    for k in range(j + 1, cols):  # the other columns
        var share = ts_scale(made[2], sums[k])
        sums[k] = share
        top[k] = _nd_sub(top[k], share)
    for i in range(rows):  # the rows below
        var v = low[i * cols + j]
        for k in range(j + 1, cols):  # one row
            low[i * cols + k] = ts_fma(-v, sums[k], low[i * cols + k])
        low[i * cols + j] = Float32(0)


# ---------------------------------------------------------------- the factorization


@always_inline
def chain_compress_cell(s: ChainShape, stack: VF, rows: Int, triangle: VF):
    """The triangle of the QR of a segment's `rows` rows of W words at `stack`, which are used up; a row of sums stands behind them. A segment of fewer
    rows than W leaves rows of zeros."""
    var wide = s.wide()
    var sums = stack.words_from(rows * wide)
    for j in range(min(wide, rows - 1)):  # the columns
        chain_reflect(stack.words_from(j * wide), stack.words_from((j + 1) * wide), wide, rows - j - 1, j, sums)
    for i in range(wide):  # the triangle's rows
        for k in range(wide):  # one row
            triangle[i * wide + k] = stack[i * wide + k] if k >= i and i < rows else Float32(0)


@always_inline
def chain_leaf_cell(s: ChainShape, triangles: VF, d: VF, e: VF, blocks: VF, border: VF, work: VF, g: Int):
    """Segment g's block and its p rows of the border. `d`, `e`: a word an unknown, in the vectors' order."""
    var n = s.n
    var p = s.p
    var wide = s.wide()
    var c = triangles.words_from(g * s.triangle())
    var room = work.words_from(g * s.leaf_room())
    var low = room.words_from((wide - 1) * wide)
    var sums = low.words_from(n * wide)
    var own = p + g * n
    var last = g % s.S == s.S - 1
    for i in range(wide - 1):  # the triangle's rows, the residual's own left out
        for k in range(wide):  # one row
            var v = c[i * wide + k]
            if k < n:
                v = _nd_mul(v, d[own + k])
            elif k < 2 * n:
                v = Float32(0) if last else _nd_mul(v, d[own + k])
            elif k < wide - 1:
                v = _nd_mul(v, d[k - 2 * n])
            room[i * wide + k] = v
    for i in range(n):  # the node's own rows
        for k in range(wide):  # one row
            low[i * wide + k] = e[own + i] if i == k else Float32(0)
    for j in range(wide - 1):  # the columns
        chain_reflect(room.words_from(j * wide), low, wide, n, j, sums)
    var block = blocks.words_from(g * s.block())
    for w in range(s.block()):  # the block's words
        block[w] = room[w]
    var mine = border.words_from((p + g * p) * (p + 1))
    for i in range(p):  # the border's rows
        for k in range(p + 1):  # one row
            mine[i * (p + 1) + k] = room[(2 * n + i) * wide + 2 * n + k]


@always_inline
def chain_merge_cell(s: ChainShape, blocks: VF, pivots: VF, border: VF, work: VF, level: Int, t: Int):
    """Pair t of a level: the node between eliminated, its pivot rows, the pair's block in the first one's place, n rows of the border."""
    var n = s.n
    var p = s.p
    var wide = s.wide()
    var over = s.over()
    var a = 0
    var b = 0
    var k = s.eliminated(level, t, a, b)
    var first = blocks.words_from(a * s.block())
    var second = blocks.words_from(k * s.block())
    var room = work.words_from(t * s.merge_room())
    var sums = room.words_from(4 * n * over)
    for i in range(2 * n):  # the rows of the two blocks
        var up = room.words_from(i * over)
        var down = room.words_from((2 * n + i) * over)
        for c in range(n):  # the three nodes' columns: the one between, the first, the last
            up[c] = first[i * wide + n + c]
            up[n + c] = first[i * wide + c]
            up[2 * n + c] = Float32(0)
            down[c] = second[i * wide + c]
            down[n + c] = Float32(0)
            down[2 * n + c] = second[i * wide + n + c]
        for c in range(p + 1):  # the border's, and the right-hand side
            up[3 * n + c] = first[i * wide + 2 * n + c]
            down[3 * n + c] = second[i * wide + 2 * n + c]
    for j in range(3 * n):  # the columns (the second block's last n rows hold nothing of the node between)
        var rows = (3 * n if j < n else 4 * n) - j - 1
        chain_reflect(room.words_from(j * over), room.words_from((j + 1) * over), over, rows, j, sums)
    var mine = pivots.words_from(k * s.pivots())
    for w in range(s.pivots()):  # the pivot rows' words
        mine[w] = room[w]
    for i in range(2 * n):  # the block's rows
        for c in range(wide):  # one row
            first[i * wide + c] = room[(n + i) * over + n + c]
    _to_border(s, border, room.words_from(3 * n * over + 3 * n), over, k)


@always_inline
def _to_border(s: ChainShape, border: VF, rows: VF, stride: Int, k: Int):
    """Node k's n rows of the border, from the n rows whose words of q begin at `rows`, `stride` apart."""
    var p = s.p
    var mine = border.words_from((p + s.nodes() * p + k * s.n) * (p + 1))
    for i in range(s.n if p > 0 else 0):  # (without a border they hold what no unknown reaches)
        for c in range(p + 1):  # one row
            mine[i * (p + 1) + c] = rows[i * stride + c]


@always_inline
def chain_root_cell(s: ChainShape, blocks: VF, pivots: VF, border: VF, d: VF, e: VF, t: Int):
    """Unit t < B: chain t's first node, from its last block, which is triangular already. Behind them p units: q's own rows."""
    var n = s.n
    var p = s.p
    if t >= s.B:
        var i = t - s.B
        for c in range(p + 1):  # one row
            border[i * (p + 1) + c] = e[i] if c == i else Float32(0)
        return
    var wide = s.wide()
    var over = s.over()
    var k = t * s.S
    var block = blocks.words_from(k * s.block())
    var mine = pivots.words_from(k * s.pivots())
    for i in range(n):  # the pivot rows
        for c in range(n):  # the node's own columns; no neighbour is left
            mine[i * over + c] = block[i * wide + c]
            mine[i * over + n + c] = Float32(0)
            mine[i * over + 2 * n + c] = Float32(0)
        for c in range(p + 1):  # the border's, and the right-hand side
            mine[i * over + 3 * n + c] = block[i * wide + 2 * n + c]
    _to_border(s, border, block.words_from(n * wide + 2 * n), wide, k)


# ---------------------------------------------------------------- the solves


@always_inline
def chain_node_back(s: ChainShape, pivots: VF, x: VF, k: Int, left: Int, right: Int):
    """Node k's unknowns from its pivot rows, its neighbours' (-1: none) and the border's, the last first."""
    var n = s.n
    var p = s.p
    var over = s.over()
    var rows = pivots.words_from(k * s.pivots())
    var own = x.words_from(p + k * n)
    for back in range(n):  # the node's unknowns, the last first
        var i = n - 1 - back
        var row = rows.words_from(i * over)
        var acc = row[over - 1]
        if left >= 0:
            for c in range(n):  # the neighbour before
                acc = trsm_term(row[n + c], x[p + left * n + c], acc)
        if right >= 0:
            for c in range(n):  # the neighbour behind
                acc = trsm_term(row[2 * n + c], x[p + right * n + c], acc)
        for c in range(p):  # the border
            acc = trsm_term(row[3 * n + c], x[c], acc)
        for c in range(i + 1, n):  # the triangle's row
            acc = trsm_term(row[c], own[c], acc)
        own[i] = trsm_pivot(acc, row[i])


@always_inline
def chain_back_cell(s: ChainShape, pivots: VF, x: VF, level: Int, t: Int):
    """Pair t of a level, `level` -1: chain t's first node."""
    if level < 0:
        chain_node_back(s, pivots, x, t * s.S, -1, -1)
        return
    var left = 0
    var right = 0
    var k = s.eliminated(level, t, left, right)
    chain_node_back(s, pivots, x, k, left, right)


@always_inline
def chain_turned_cell(s: ChainShape, pivots: VF, x: VF, z: VF, levels: Int, level: Int, t: Int):
    """Node k's words of R^T z = x, k the node of pair t of a level (-1: chain t's first node, which every level's pair stands beside): x's own less what
    the nodes eliminated at each lower level, one on either side, hold in k's columns."""
    var n = s.n
    var p = s.p
    var over = s.over()
    var left = 0
    var right = 0
    var k = t * s.S if level < 0 else s.eliminated(level, t, left, right)
    var i = k % s.S
    var below = levels if level < 0 else level
    var rows = pivots.words_from(k * s.pivots())
    var own = z.words_from(p + k * n)
    for c in range(n):  # the node's unknowns, the first first
        var acc = x[p + k * n + c]
        for j in range(below):  # the lower levels
            var far = 1 << j
            if i > 0:
                var at = k - far
                for r in range(n):  # the node before, in its columns of the one behind it
                    acc = trsm_term(pivots[at * s.pivots() + r * over + 2 * n + c], z[p + at * n + r], acc)
            if i + far < s.S:
                var at = k + far
                for r in range(n):  # the node behind, in its columns of the one before it
                    acc = trsm_term(pivots[at * s.pivots() + r * over + n + c], z[p + at * n + r], acc)
        for r in range(c):  # the triangle's column
            acc = trsm_term(rows[r * over + c], own[r], acc)
        own[c] = trsm_pivot(acc, rows[c * over + c])


@always_inline
def chain_share_cell(s: ChainShape, pivots: VF, z: VF, shares: VF, t: Int):
    """Word t = k p + c: what node k's words of z have in the border's column c."""
    var k = t // s.p
    var c = t - k * s.p
    var acc = Float32(0)
    for r in range(s.n):  # the node's rows
        acc = ts_fma(pivots[k * s.pivots() + r * s.over() + 3 * s.n + c], z[s.p + k * s.n + r], acc)
    shares[t] = acc


@always_inline
def chain_shared_cell(s: ChainShape, x: VF, shares: VF, z: VF, c: Int):
    """The border's right-hand side of R^T z = x, word c: x's less the nodes' shares, ascending."""
    var acc = x[c]
    for k in range(s.nodes()):  # the nodes
        acc = _nd_sub(acc, shares[k * s.p + c])
    z[c] = acc


@always_inline
def chain_diagonal(s: ChainShape, pivots: VF, border: VF, a: Int) -> Float32:
    """The factor's diagonal at unknown a; `border`: the (p + 1) x (p + 1) triangle."""
    if a < s.p:
        return border[a * (s.p + 2)]
    var k = (a - s.p) // s.n
    var i = a - s.p - k * s.n
    return pivots[k * s.pivots() + i * (s.over() + 1)]


# ---------------------------------------------------------------- the symmetric form


@always_inline
def chain_square_free_cell(s: ChainShape, shares: VF, held: VF, blocks: VF, t: Int):
    """Word t of the W x W shares copied for an elimination, with the unknowns that are held (`held` not 0, in the vectors' order) out of it: rows and
    columns of zeros, 1 on a node's own diagonal (the border's is `chain_square_border_cell`'s), 0 on the right."""
    var n = s.n
    var wide = s.wide()
    var g = t // s.triangle()
    var w = t - g * s.triangle()
    var i = w // wide
    var c = w - i * wide
    var v = shares[t]
    var own = s.p + g * n
    for side in range(2):  # small-loop(the row's unknown, and the column's)
        var place = i if side == 0 else c
        if place < wide - 1:
            var a = place - 2 * n if place >= 2 * n else own + place
            if a < s.unknowns() and (place < n or place >= 2 * n or g % s.S < s.S - 1) and held[a] != Float32(0):
                v = Float32(1) if i == c and i < n else Float32(0)
    blocks[t] = v


@always_inline
def chain_square_pivot(s: ChainShape, rows: VF):
    """The n pivot rows [K | L | U | P | b] of a node, K its symmetric block: K = R^T R and the others R^-T times them. A pivot that is not positive is
    a NaN, which every unknown behind it then is."""
    var over = s.over()
    for r in range(s.n):  # the rows, each after the ones before it
        for c in range(r, over):  # one row
            var acc = rows[r * over + c]
            for j in range(r):  # the rows before it
                acc = trsm_term(rows[j * over + r], rows[j * over + c], acc)
            if c == r:
                acc = opt_sqrt(acc) if acc > Float32(0) else _nd_nan()
            else:
                acc = trsm_pivot(acc, rows[r * over + r])
            rows[r * over + c] = acc


@always_inline
def _less(v: Float32, rows: VF, over: Int, n: Int, a: Int, b: Int) -> Float32:
    """v less the product of the pivot rows' columns a and b."""
    var acc = v
    for r in range(n):  # the pivot rows
        acc = trsm_term(rows[r * over + a], rows[r * over + b], acc)
    return acc


@always_inline
def chain_square_merge_cell(s: ChainShape, blocks: VF, pivots: VF, level: Int, t: Int):
    """Pair t of a level, of symmetric shares (read above the diagonal): the node between eliminated, and the pair's share in the first one's place."""
    var n = s.n
    var p = s.p
    var wide = s.wide()
    var over = s.over()
    var a = 0
    var b = 0
    var k = s.eliminated(level, t, a, b)
    var first = blocks.words_from(a * s.triangle())
    var second = blocks.words_from(k * s.triangle())
    var rows = pivots.words_from(k * s.pivots())
    for r in range(n):  # the pivot rows
        for c in range(n):  # the three nodes' columns
            rows[r * over + c] = _nd_add(first[min(n + r, n + c) * wide + max(n + r, n + c)], second[min(r, c) * wide + max(r, c)])
            rows[r * over + n + c] = first[c * wide + n + r]
            rows[r * over + 2 * n + c] = second[r * wide + n + c]
        for c in range(p + 1):  # the border's, and the right-hand side
            rows[r * over + 3 * n + c] = _nd_add(first[(n + r) * wide + 2 * n + c], second[r * wide + 2 * n + c])
    chain_square_pivot(s, rows)
    for i in range(wide):  # the pair's share, above the diagonal
        for c in range(i, wide):  # one row
            var v = Float32(0)
            if i < n:
                if c < n or c >= 2 * n:
                    v = first[i * wide + c]
            elif i < 2 * n:
                v = second[i * wide + c]
            else:
                v = _nd_add(first[i * wide + c], second[i * wide + c])
            first[i * wide + c] = _less(v, rows, over, n, n + i, n + c)


@always_inline
def chain_square_root_cell(s: ChainShape, blocks: VF, pivots: VF, t: Int):
    """Chain t's first node from its last share; what is left of the share is the border's."""
    var n = s.n
    var wide = s.wide()
    var over = s.over()
    var k = t * s.S
    var share = blocks.words_from(k * s.triangle())
    var rows = pivots.words_from(k * s.pivots())
    for r in range(n):  # the pivot rows
        for c in range(n):  # the node's own columns; no neighbour is left
            rows[r * over + c] = share[min(r, c) * wide + max(r, c)]
            rows[r * over + n + c] = Float32(0)
            rows[r * over + 2 * n + c] = Float32(0)
        for c in range(s.p + 1):  # the border's, and the right-hand side
            rows[r * over + 3 * n + c] = share[r * wide + 2 * n + c]
    chain_square_pivot(s, rows)
    for i in range(2 * n, wide):  # the border's part, above the diagonal
        for c in range(i, wide):  # one row
            share[i * wide + c] = _less(share[i * wide + c], rows, over, n, n + i, n + c)


@always_inline
def chain_square_border_word(s: ChainShape, blocks: VF, held: VF, border: VF, t: Int):
    """Word t of the border's system [A (p x p) | b (p)], the chains' parts added, ascending; a held unknown's diagonal is 1."""
    var p = s.p
    var i = t // p if t < p * p else t - p * p
    var c = t - i * p if t < p * p else p
    var at = (2 * s.n + min(i, c)) * s.wide() + 2 * s.n + max(i, c)
    var acc = Float32(0)
    for b in range(s.B):  # the chains
        acc = _nd_add(acc, blocks[b * s.S * s.triangle() + at])
    if i == c and held[i] != Float32(0):
        acc = Float32(1)
    border[t] = acc


@always_inline
def chain_square_border_cell(s: ChainShape, border: VF, x: VF):
    """The border's unknowns, in one thread: p is a few numbers beside the chains."""
    var p = s.p
    var b = border.words_from(p * p)
    var sound = opt_cholesky(border.raw(), p)
    if sound:
        opt_cholesky_solve(border.raw(), p, b.raw())
    for c in range(p):  # the border
        x[c] = b[c] if sound else _nd_nan()


@always_inline
def chain_square_row(s: ChainShape, shares: VF, x: VF, g: Int, i: Int) -> Float32:
    """Row i < W - 1 of segment g's symmetric share times x, ascending."""
    var n = s.n
    var wide = s.wide()
    var share = shares.words_from(g * s.triangle())
    var own = s.p + g * n
    var acc = Float32(0)
    for c in range(wide - 1):  # one row
        if c >= n and c < 2 * n and g % s.S == s.S - 1:
            continue
        var v = x[c - 2 * n] if c >= 2 * n else x[own + c]
        acc = ts_fma(share[min(i, c) * wide + max(i, c)], v, acc)
    return acc


@always_inline
def chain_square_times(s: ChainShape, shares: VF, x: VF, a: Int) -> Float32:
    """Word a of the whole symmetric matrix times x: the segments' parts, ascending. One segment or two for a node's unknown, all of them for q's."""
    if a < s.p:
        var acc = Float32(0)
        for g in range(s.nodes()):  # the segments
            acc = _nd_add(acc, chain_square_row(s, shares, x, g, 2 * s.n + a))
        return acc
    var g = (a - s.p) // s.n
    var i = a - s.p - g * s.n
    var acc = Float32(0)
    if g % s.S > 0:
        acc = chain_square_row(s, shares, x, g - 1, s.n + i)
    return _nd_add(acc, chain_square_row(s, shares, x, g, i))
