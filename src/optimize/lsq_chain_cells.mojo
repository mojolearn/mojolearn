# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""LEAST SQUARES OF A CHAIN OF BLOCKS WITH A COMMON BORDER, A UNIT AT A TIME (optimize/lsq_chain.mojo runs these on the library's column, a thread or a
host task's item a unit): a multiple-shooting fit's steps (optimize/lsq_model.mojo), a weak-constraint assimilation's (assimilation/variational_chain.mojo),
and any problem of states in a row, each tied to the next.

THE PROBLEM. B chains of S nodes; node i of a chain has n unknowns s_i, and p unknowns q, the border, are common to all. Every row of the matrix holds
words of one node, of the node behind it and of q alone: a row is [s_i | s_(i+1) | q | r], 2 n + p + 1 words (`wide`) with its right-hand side r.

THE ELIMINATION is by pairs of neighbours (S. J. Wright, Stable parallel algorithms for two-point boundary value problems, SIAM J. Sci. Stat. Comput.
13, 1992; for a square system optimize/bvp_cells.mojo), in orthogonal steps alone, so that no product of the matrix with itself is formed:

  compress  once a matrix: a segment's rows, those of node i and of what ties it to the next, into the triangle of their QR
  leaf      once a factorization: that triangle, its columns scaled by d, over a row e_k for each of the node's unknowns: 2 n rows over
            [s_i s_(i+1) q r], a BLOCK, and p rows that hold q alone
  merge     two neighbouring blocks over (a, k) and (k, b): the 4 n rows over [s_k s_a s_b q r], 3 n + p + 1 words (`over`), are reflected so that the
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

THE SADDLE FORM, for a symmetric matrix under ties s_(i+1) = G_i s_i + P_i q that hold exactly, each with its multiplier. The pair (s_k, the multiplier of the
tie that ends at k) has the pivot block [[H, -I], [-I, 0]], which is its own exchange: n eigenvalues of either sign whatever H is, so it is never singular
and nothing is searched for. To eliminate it is to put the tie in the place of s_k: the pivot rows are [I | -G | 0 | -P | 0], the pair's tie the two one
behind the other, its share H_a + T^T H_k T with T = [G P; 0 I] (`chain_tie_cell`, `chain_saddle_merge_cell`). What is left is the matrix on the ties' null
space, over the chains' first nodes and q: THE CONDITION is that it is positive definite (the whole matrix then has as many negative eigenvalues as there
are ties, the inertia of a strict least point under constraints), and there Cholesky's pivots say so: one that is not positive is a NaN. The ties'
products grow as the chain's own solutions do, and with them what rounding is told from. The multipliers of a given gradient come back by the levels
(`chain_pull_cell`).

THE WORD. Every cell is written once over the word W of core/width_words.mojo: DType.float32, or DType.uint64, a binary64 in 64 bits. An instance holds
no trace of the other.

VECTORS lie as q, then the nodes, a chain's behind another's: p + B S n words. No launch, no allocation, no state; sums in the order stated."""
from checks.numerics import _nd_add, _nd_div, _nd_mul, _nd_sub
from cholesky.trsm_cell import trsm_pivot, trsm_pivot_d64, trsm_term, trsm_term_d64
from core.d64_words import dadd, ddiv, dfma, dmul, dneg, dsqrt, dsub
from core.width_words import ueq, ugt, unan, uneg, unum
from optimize.linalg_body import opt_sqrt
from optimize.simplex_body import LpWords
from x_decomp.tsqr_core import ts_fma, ts_reflector, ts_scale


# ---------------------------------------------------------------- the word's operations (a float32's are those of checks/numerics.mojo and of the QR)


@always_inline
def _zero[W: DType]() -> Scalar[W]:
    return unum[W, Float32(0)]()


@always_inline
def _one[W: DType]() -> Scalar[W]:
    return unum[W, Float32(1)]()


@always_inline
def _add[W: DType](a: Scalar[W], b: Scalar[W]) -> Scalar[W]:
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](dadd(rebind[UInt64](a), rebind[UInt64](b)))
    else:
        return rebind[Scalar[W]](_nd_add(rebind[Float32](a), rebind[Float32](b)))


@always_inline
def _sub[W: DType](a: Scalar[W], b: Scalar[W]) -> Scalar[W]:
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](dsub(rebind[UInt64](a), rebind[UInt64](b)))
    else:
        return rebind[Scalar[W]](_nd_sub(rebind[Float32](a), rebind[Float32](b)))


@always_inline
def _mul[W: DType](a: Scalar[W], b: Scalar[W]) -> Scalar[W]:
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](dmul(rebind[UInt64](a), rebind[UInt64](b)))
    else:
        return rebind[Scalar[W]](_nd_mul(rebind[Float32](a), rebind[Float32](b)))


@always_inline
def _fma[W: DType](a: Scalar[W], b: Scalar[W], c: Scalar[W]) -> Scalar[W]:
    """a b + c in one rounding."""
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](dfma(rebind[UInt64](a), rebind[UInt64](b), rebind[UInt64](c)))
    else:
        return rebind[Scalar[W]](ts_fma(rebind[Float32](a), rebind[Float32](b), rebind[Float32](c)))


@always_inline
def _step[W: DType](l: Scalar[W], x: Scalar[W], acc: Scalar[W]) -> Scalar[W]:
    """acc - l x in one rounding, a substitution's step."""
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](trsm_term_d64(rebind[UInt64](l), rebind[UInt64](x), rebind[UInt64](acc)))
    else:
        return rebind[Scalar[W]](trsm_term(rebind[Float32](l), rebind[Float32](x), rebind[Float32](acc)))


@always_inline
def _pivot[W: DType](acc: Scalar[W], d: Scalar[W]) -> Scalar[W]:
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](trsm_pivot_d64(rebind[UInt64](acc), rebind[UInt64](d)))
    else:
        return rebind[Scalar[W]](trsm_pivot(rebind[Float32](acc), rebind[Float32](d)))


@always_inline
def _root[W: DType](a: Scalar[W]) -> Scalar[W]:
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](dsqrt(rebind[UInt64](a)))
    else:
        return rebind[Scalar[W]](opt_sqrt(rebind[Float32](a)))


@always_inline
def _reflector[W: DType](x0: Scalar[W], norm: Scalar[W], mut diagonal: Scalar[W], mut tau: Scalar[W]) -> Scalar[W]:
    """A reflection's diagonal and scalar, and one over its first word: x_decomp/tsqr_core.mojo `ts_reflector`'s, the sign opposite x0's (a zero's: plus)."""
    comptime if W == DType.uint64:
        var x = rebind[UInt64](x0)
        var size = rebind[UInt64](norm)
        var up = not ugt[DType.uint64](UInt64(0), x)
        var d = dneg(size) if up else size
        var u = dsub(x, d)
        diagonal = rebind[Scalar[W]](d)
        tau = rebind[Scalar[W]](ddiv(u if up else dneg(u), size))
        return rebind[Scalar[W]](ddiv(rebind[UInt64](_one[W]()), u))
    else:
        var made = ts_reflector(rebind[Float32](x0), rebind[Float32](norm))
        diagonal = rebind[Scalar[W]](made[0])
        tau = rebind[Scalar[W]](made[2])
        return rebind[Scalar[W]](_nd_div(Float32(1), made[1]))


@always_inline
def _scaled[W: DType](tau: Scalar[W], total: Scalar[W]) -> Scalar[W]:
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](dmul(rebind[UInt64](tau), rebind[UInt64](total)))
    else:
        return rebind[Scalar[W]](ts_scale(rebind[Float32](tau), rebind[Float32](total)))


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
        """The words of a row over two nodes."""
        return 2 * self.n + self.p + 1

    @always_inline
    def over(self) -> Int:
        """The words of a row over three, a pivot row's."""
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
    def tie(self) -> Int:
        """A tie's words: G and P by rows."""
        return self.n * (self.n + self.p)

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
def chain_reflect[W: DType](top: LpWords[W], low: LpWords[W], cols: Int, rows: Int, j: Int, sums: LpWords[W]):
    """The reflection that takes column j of the `rows` rows at `low` (`cols` words each) into the one row at `top`, on the columns from j on: sign, size
    and scalar are `_reflector`'s. A column that is zeros below is left. `sums`: cols words of the unit's own. The rows are passed in
    their order, twice, and a column's sum starts with its word at `top`."""
    var rest = _zero[W]()
    for i in range(rows):  # column j, ascending
        rest = _fma[W](low[i * cols + j], low[i * cols + j], rest)
    if ueq[W](rest, _zero[W]()):
        return
    var x0 = top[j]
    var diagonal = _zero[W]()
    var tau = _zero[W]()
    var over = _reflector[W](x0, _root[W](_fma[W](x0, x0, rest)), diagonal, tau)
    for k in range(j + 1, cols):  # the other columns
        sums[k] = top[k]
    for i in range(rows):  # the rows below
        var v = _mul[W](low[i * cols + j], over)
        low[i * cols + j] = v
        for k in range(j + 1, cols):  # one row
            sums[k] = _fma[W](v, low[i * cols + k], sums[k])
    top[j] = diagonal
    for k in range(j + 1, cols):  # the other columns
        var share = _scaled[W](tau, sums[k])
        sums[k] = share
        top[k] = _sub[W](top[k], share)
    for i in range(rows):  # the rows below
        var v = uneg[W](low[i * cols + j])
        for k in range(j + 1, cols):  # one row
            low[i * cols + k] = _fma[W](v, sums[k], low[i * cols + k])
        low[i * cols + j] = _zero[W]()


# ---------------------------------------------------------------- the factorization


@always_inline
def chain_compress_cell[W: DType](s: ChainShape, stack: LpWords[W], rows: Int, triangle: LpWords[W]):
    """The triangle of the QR of a segment's `rows` rows of `wide` words at `stack`, which are used up; a row of sums stands behind them. A segment of
    fewer rows leaves rows of zeros."""
    var wide = s.wide()
    var sums = stack.words_from(rows * wide)
    for j in range(min(wide, rows - 1)):  # the columns
        chain_reflect[W](stack.words_from(j * wide), stack.words_from((j + 1) * wide), wide, rows - j - 1, j, sums)
    for i in range(wide):  # the triangle's rows
        for k in range(wide):  # one row
            triangle[i * wide + k] = stack[i * wide + k] if k >= i and i < rows else _zero[W]()


@always_inline
def chain_leaf_cell[W: DType](s: ChainShape, triangles: LpWords[W], d: LpWords[W], e: LpWords[W], blocks: LpWords[W], border: LpWords[W], work: LpWords[W],
                              g: Int):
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
                v = _mul[W](v, d[own + k])
            elif k < 2 * n:
                v = _zero[W]() if last else _mul[W](v, d[own + k])
            elif k < wide - 1:
                v = _mul[W](v, d[k - 2 * n])
            room[i * wide + k] = v
    for i in range(n):  # the node's own rows
        for k in range(wide):  # one row
            low[i * wide + k] = e[own + i] if i == k else _zero[W]()
    for j in range(wide - 1):  # the columns
        chain_reflect[W](room.words_from(j * wide), low, wide, n, j, sums)
    var block = blocks.words_from(g * s.block())
    for w in range(s.block()):  # the block's words
        block[w] = room[w]
    var mine = border.words_from((p + g * p) * (p + 1))
    for i in range(p):  # the border's rows
        for k in range(p + 1):  # one row
            mine[i * (p + 1) + k] = room[(2 * n + i) * wide + 2 * n + k]


@always_inline
def chain_merge_cell[W: DType](s: ChainShape, blocks: LpWords[W], pivots: LpWords[W], border: LpWords[W], work: LpWords[W], level: Int, t: Int):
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
            up[2 * n + c] = _zero[W]()
            down[c] = second[i * wide + c]
            down[n + c] = _zero[W]()
            down[2 * n + c] = second[i * wide + n + c]
        for c in range(p + 1):  # the border's, and the right-hand side
            up[3 * n + c] = first[i * wide + 2 * n + c]
            down[3 * n + c] = second[i * wide + 2 * n + c]
    for j in range(3 * n):  # the columns (the second block's last n rows hold nothing of the node between)
        var rows = (3 * n if j < n else 4 * n) - j - 1
        chain_reflect[W](room.words_from(j * over), room.words_from((j + 1) * over), over, rows, j, sums)
    var mine = pivots.words_from(k * s.pivots())
    for w in range(s.pivots()):  # the pivot rows' words
        mine[w] = room[w]
    for i in range(2 * n):  # the block's rows
        for c in range(wide):  # one row
            first[i * wide + c] = room[(n + i) * over + n + c]
    _to_border[W](s, border, room.words_from(3 * n * over + 3 * n), over, k)


@always_inline
def _to_border[W: DType](s: ChainShape, border: LpWords[W], rows: LpWords[W], stride: Int, k: Int):
    """Node k's n rows of the border, from the n rows whose words of q begin at `rows`, `stride` apart."""
    var p = s.p
    var mine = border.words_from((p + s.nodes() * p + k * s.n) * (p + 1))
    for i in range(s.n if p > 0 else 0):  # (without a border they hold what no unknown reaches)
        for c in range(p + 1):  # one row
            mine[i * (p + 1) + c] = rows[i * stride + c]


@always_inline
def chain_root_cell[W: DType](s: ChainShape, blocks: LpWords[W], pivots: LpWords[W], border: LpWords[W], d: LpWords[W], e: LpWords[W], t: Int):
    """Unit t < B: chain t's first node, from its last block, which is triangular already. Behind them p units: q's own rows."""
    var n = s.n
    var p = s.p
    if t >= s.B:
        var i = t - s.B
        for c in range(p + 1):  # one row
            border[i * (p + 1) + c] = e[i] if c == i else _zero[W]()
        return
    var wide = s.wide()
    var k = t * s.S
    var block = blocks.words_from(k * s.block())
    _root_rows[W](s, block, pivots.words_from(k * s.pivots()))
    _to_border[W](s, border, block.words_from(n * wide + 2 * n), wide, k)


@always_inline
def _root_rows[W: DType](s: ChainShape, src: LpWords[W], rows: LpWords[W]):
    """A chain's first node's n pivot rows out of the first n rows, over [s_0 | nothing | q r], of its last block or share: no neighbour is left."""
    var n = s.n
    var wide = s.wide()
    var over = s.over()
    for i in range(n):  # the pivot rows
        for c in range(n):  # the nodes' columns
            rows[i * over + c] = src[i * wide + c]
            rows[i * over + n + c] = _zero[W]()
            rows[i * over + 2 * n + c] = _zero[W]()
        for c in range(s.p + 1):  # the border's, and the right-hand side
            rows[i * over + 3 * n + c] = src[i * wide + 2 * n + c]


# ---------------------------------------------------------------- the solves


@always_inline
def chain_node_back[W: DType](s: ChainShape, pivots: LpWords[W], x: LpWords[W], k: Int, left: Int, right: Int):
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
                acc = _step[W](row[n + c], x[p + left * n + c], acc)
        if right >= 0:
            for c in range(n):  # the neighbour behind
                acc = _step[W](row[2 * n + c], x[p + right * n + c], acc)
        for c in range(p):  # the border
            acc = _step[W](row[3 * n + c], x[c], acc)
        for c in range(i + 1, n):  # the triangle's row
            acc = _step[W](row[c], own[c], acc)
        own[i] = _pivot[W](acc, row[i])


@always_inline
def chain_back_cell[W: DType](s: ChainShape, pivots: LpWords[W], x: LpWords[W], level: Int, t: Int):
    """Pair t of a level, `level` -1: chain t's first node."""
    if level < 0:
        chain_node_back[W](s, pivots, x, t * s.S, -1, -1)
        return
    var left = 0
    var right = 0
    var k = s.eliminated(level, t, left, right)
    chain_node_back[W](s, pivots, x, k, left, right)


@always_inline
def chain_turned_cell[W: DType](s: ChainShape, pivots: LpWords[W], x: LpWords[W], z: LpWords[W], levels: Int, level: Int, t: Int):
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
                    acc = _step[W](pivots[at * s.pivots() + r * over + 2 * n + c], z[p + at * n + r], acc)
            if i + far < s.S:
                var at = k + far
                for r in range(n):  # the node behind, in its columns of the one before it
                    acc = _step[W](pivots[at * s.pivots() + r * over + n + c], z[p + at * n + r], acc)
        for r in range(c):  # the triangle's column
            acc = _step[W](rows[r * over + c], own[r], acc)
        own[c] = _pivot[W](acc, rows[c * over + c])


@always_inline
def chain_share_cell[W: DType](s: ChainShape, pivots: LpWords[W], z: LpWords[W], shares: LpWords[W], t: Int):
    """Word t = k p + c: what node k's words of z have in the border's column c."""
    var k = t // s.p
    var c = t - k * s.p
    var acc = _zero[W]()
    for r in range(s.n):  # the node's rows
        acc = _fma[W](pivots[k * s.pivots() + r * s.over() + 3 * s.n + c], z[s.p + k * s.n + r], acc)
    shares[t] = acc


@always_inline
def chain_shared_cell[W: DType](s: ChainShape, x: LpWords[W], shares: LpWords[W], z: LpWords[W], c: Int):
    """The border's right-hand side of R^T z = x, word c: x's less the nodes' shares, ascending."""
    var acc = x[c]
    for k in range(s.nodes()):  # the nodes
        acc = _sub[W](acc, shares[k * s.p + c])
    z[c] = acc


@always_inline
def chain_diagonal[W: DType](s: ChainShape, pivots: LpWords[W], border: LpWords[W], a: Int) -> Scalar[W]:
    """The factor's diagonal at unknown a; `border`: the (p + 1) x (p + 1) triangle."""
    if a < s.p:
        return border[a * (s.p + 2)]
    var k = (a - s.p) // s.n
    var i = a - s.p - k * s.n
    return pivots[k * s.pivots() + i * (s.over() + 1)]


# ---------------------------------------------------------------- the symmetric form


@always_inline
def chain_square_free_cell[W: DType](s: ChainShape, shares: LpWords[W], held: LpWords[W], blocks: LpWords[W], t: Int):
    """Word t of the shares copied for an elimination, with the unknowns that are held (`held` not 0, in the vectors' order) out of it: rows and
    columns of zeros, 1 on a node's own diagonal (the border's is `chain_square_border_word`'s), 0 on the right."""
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
            if a < s.unknowns() and (place < n or place >= 2 * n or g % s.S < s.S - 1) and not ueq[W](held[a], _zero[W]()):
                v = _one[W]() if i == c and i < n else _zero[W]()
    blocks[t] = v


@always_inline
def chain_square_pivot[W: DType](rows: LpWords[W], n: Int, over: Int):
    """The n pivot rows [K | .. | b] of `over` words, K symmetric: K = R^T R and the others R^-T times them. A pivot that is not positive is a NaN, which
    every unknown behind it then is."""
    for r in range(n):  # the rows, each after the ones before it
        for c in range(r, over):  # one row
            var acc = rows[r * over + c]
            for j in range(r):  # the rows before it
                acc = _step[W](rows[j * over + r], rows[j * over + c], acc)
            if c == r:
                acc = _root[W](acc) if ugt[W](acc, _zero[W]()) else unan[W]()
            else:
                acc = _pivot[W](acc, rows[r * over + r])
            rows[r * over + c] = acc


@always_inline
def _less[W: DType](v: Scalar[W], rows: LpWords[W], over: Int, n: Int, a: Int, b: Int) -> Scalar[W]:
    """v less the product of the pivot rows' columns a and b."""
    var acc = v
    for r in range(n):  # the pivot rows
        acc = _step[W](rows[r * over + a], rows[r * over + b], acc)
    return acc


@always_inline
def chain_square_merge_cell[W: DType](s: ChainShape, blocks: LpWords[W], pivots: LpWords[W], level: Int, t: Int):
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
            rows[r * over + c] = _add[W](first[min(n + r, n + c) * wide + max(n + r, n + c)], second[min(r, c) * wide + max(r, c)])
            rows[r * over + n + c] = first[c * wide + n + r]
            rows[r * over + 2 * n + c] = second[r * wide + n + c]
        for c in range(p + 1):  # the border's, and the right-hand side
            rows[r * over + 3 * n + c] = _add[W](first[(n + r) * wide + 2 * n + c], second[r * wide + 2 * n + c])
    chain_square_pivot[W](rows, n, over)
    for i in range(wide):  # the pair's share, above the diagonal
        for c in range(i, wide):  # one row
            var v = _zero[W]()
            if i < n:
                if c < n or c >= 2 * n:
                    v = first[i * wide + c]
            elif i < 2 * n:
                v = second[i * wide + c]
            else:
                v = _add[W](first[i * wide + c], second[i * wide + c])
            first[i * wide + c] = _less[W](v, rows, over, n, n + i, n + c)


@always_inline
def chain_square_root_cell[W: DType](s: ChainShape, blocks: LpWords[W], pivots: LpWords[W], t: Int):
    """Chain t's first node from its last share; what is left of the share is the border's."""
    var n = s.n
    var wide = s.wide()
    var over = s.over()
    var k = t * s.S
    var share = blocks.words_from(k * s.triangle())
    var rows = pivots.words_from(k * s.pivots())
    _root_rows[W](s, share, rows)  # (a pivot reads above its diagonal alone)
    chain_square_pivot[W](rows, n, over)
    for i in range(2 * n, wide):  # the border's part, above the diagonal
        for c in range(i, wide):  # one row
            share[i * wide + c] = _less[W](share[i * wide + c], rows, over, n, n + i, n + c)


@always_inline
def chain_square_border_word[W: DType](s: ChainShape, blocks: LpWords[W], held: LpWords[W], border: LpWords[W], t: Int):
    """Word t of the border's system, p rows of [A | b], the chains' parts added, ascending; a held unknown's diagonal is 1."""
    var p = s.p
    var i = t // (p + 1)
    var c = t - i * (p + 1)
    var at = (2 * s.n + min(i, c)) * s.wide() + 2 * s.n + max(i, c)
    var acc = _zero[W]()
    for b in range(s.B):  # the chains
        acc = _add[W](acc, blocks[b * s.S * s.triangle() + at])
    if i == c and not ueq[W](held[i], _zero[W]()):
        acc = _one[W]()
    border[t] = acc


@always_inline
def chain_square_border_cell[W: DType](s: ChainShape, border: LpWords[W], x: LpWords[W]):
    """The border's unknowns, in one thread: p is a few numbers beside the chains."""
    var p = s.p
    var over = p + 1
    chain_square_pivot[W](border, p, over)
    for back in range(p):  # the border, the last first
        var i = p - 1 - back
        var acc = border[i * over + p]
        for c in range(i + 1, p):  # the triangle's row
            acc = _step[W](border[i * over + c], x[c], acc)
        x[i] = _pivot[W](acc, border[i * over + i])


@always_inline
def chain_square_row[W: DType](s: ChainShape, shares: LpWords[W], x: LpWords[W], g: Int, i: Int) -> Scalar[W]:
    """Row i, not the last, of segment g's symmetric share times x, ascending."""
    var n = s.n
    var wide = s.wide()
    var share = shares.words_from(g * s.triangle())
    var own = s.p + g * n
    var acc = _zero[W]()
    for c in range(wide - 1):  # one row
        if c >= n and c < 2 * n and g % s.S == s.S - 1:
            continue
        var v = x[c - 2 * n] if c >= 2 * n else x[own + c]
        acc = _fma[W](share[min(i, c) * wide + max(i, c)], v, acc)
    return acc


@always_inline
def chain_square_times[W: DType](s: ChainShape, shares: LpWords[W], x: LpWords[W], a: Int) -> Scalar[W]:
    """Word a of the whole symmetric matrix times x: the segments' parts, ascending. One segment or two for a node's unknown, all of them for q's."""
    if a < s.p:
        var acc = _zero[W]()
        for g in range(s.nodes()):  # the segments
            acc = _add[W](acc, chain_square_row[W](s, shares, x, g, 2 * s.n + a))
        return acc
    var g = (a - s.p) // s.n
    var i = a - s.p - g * s.n
    var acc = _zero[W]()
    if g % s.S > 0:
        acc = chain_square_row[W](s, shares, x, g - 1, s.n + i)
    return _add[W](acc, chain_square_row[W](s, shares, x, g, i))


# ---------------------------------------------------------------- the saddle form


@always_inline
def chain_tie_cell[W: DType](s: ChainShape, ties: LpWords[W], slopes: LpWords[W], pivots: LpWords[W], level: Int, t: Int):
    """Pair t of a level, of ties alone: node k's pivot rows, the pair's tie in the first one's place, and in `slopes`, a gradient a node, the first
    node's with what k's has by the tie. Node k's own tie and slope stay as they are, from k to its neighbour behind."""
    var n = s.n
    var p = s.p
    var over = s.over()
    var a = 0
    var b = 0
    var k = s.eliminated(level, t, a, b)
    var first = ties.words_from(a * s.tie())
    var second = ties.words_from(k * s.tie())
    var rows = pivots.words_from(k * s.pivots())
    for r in range(n):  # the pivot rows
        for c in range(n):  # the nodes' columns
            rows[r * over + c] = _one[W]() if r == c else _zero[W]()
            rows[r * over + n + c] = uneg[W](first[r * (n + p) + c])
            rows[r * over + 2 * n + c] = _zero[W]()
        for c in range(p):  # the border's
            rows[r * over + 3 * n + c] = uneg[W](first[r * (n + p) + n + c])
        rows[r * over + over - 1] = _zero[W]()
    for c in range(n):  # the first node's slope
        var acc = slopes[p + a * n + c]
        for r in range(n):  # the tie's column
            acc = _step[W](rows[r * over + n + c], slopes[p + k * n + r], acc)
        slopes[p + a * n + c] = acc
    if b < 0:
        return
    for r in range(n):  # the two ties, one behind the other
        for c in range(n + p):  # one row
            var acc = second[r * (n + p) + c] if c >= n else _zero[W]()
            var from_first = n + c if c < n else 2 * n + c
            for j in range(n):  # the node between
                acc = _step[W](second[r * (n + p) + j], rows[j * over + from_first], acc)
            first[r * (n + p) + c] = acc


@always_inline
def chain_pull_cell[W: DType](s: ChainShape, ties: LpWords[W], slopes: LpWords[W], pulls: LpWords[W], level: Int, t: Int):
    """After every level of `chain_tie_cell`, pair t of a level, the last level first: what the gradients of a chain from node k on are in s_k, the ties
    holding. It is the multiplier of the tie that ends at k."""
    var n = s.n
    var p = s.p
    var left = 0
    var right = 0
    var k = s.eliminated(level, t, left, right)
    var tie = ties.words_from(k * s.tie())
    for c in range(n):  # the node
        var acc = slopes[p + k * n + c]
        if right >= 0:
            for r in range(n):  # the tie's column
                acc = _fma[W](tie[r * (n + p) + c], pulls[p + right * n + r], acc)
        pulls[p + k * n + c] = acc


@always_inline
def chain_saddle_merge_cell[W: DType](s: ChainShape, shares: LpWords[W], pivots: LpWords[W], level: Int, t: Int):
    """Pair t of a level, of symmetric shares that hold nothing of the next node, k's pivot rows being `chain_tie_cell`'s: H_a + T^T H_k T in the first
    one's place, above the diagonal. The next node's rows of share k, which hold nothing, are what it works in."""
    var n = s.n
    var p = s.p
    var wide = s.wide()
    var over = s.over()
    var a = 0
    var b = 0
    var k = s.eliminated(level, t, a, b)
    var first = shares.words_from(a * s.triangle())
    var second = shares.words_from(k * s.triangle())
    var rows = pivots.words_from(k * s.pivots())
    var half = second.words_from(n * wide)
    for r in range(n):  # H_k's rows of s_k, times T, over [s_a | q | r]
        for c in range(n + p + 1):  # one row
            var acc = second[r * wide + n + c] if c >= n else _zero[W]()
            if c < n + p:
                var by = n + c if c < n else 2 * n + c
                for j in range(n):  # the node between
                    acc = _step[W](second[min(r, j) * wide + max(r, j)], rows[j * over + by], acc)
            half[r * wide + c] = acc
    for i in range(n + p):  # the pair's share
        var place = i if i < n else n + i
        var by = n + i if i < n else 2 * n + i
        for c in range(i, n + p + 1):  # one row, above the diagonal
            var column = c if c < n else n + c
            var acc = first[place * wide + column]
            if i >= n:
                acc = _add[W](acc, second[place * wide + column])
                if c < n + p:
                    for j in range(n):  # q's rows of H_k, times the tie
                        acc = _step[W](second[j * wide + place], rows[j * over + 2 * n + c], acc)
            for j in range(n):  # the tie's column, times H_k T
                acc = _step[W](rows[j * over + by], half[j * wide + c], acc)
            first[place * wide + column] = acc


@always_inline
def chain_saddle_left[W: DType](s: ChainShape, shares: LpWords[W], x: LpWords[W], a: Int) -> Scalar[W]:
    """Word a, one of q's or of a chain's first node, of the matrix on the ties' null space times x, less its right-hand side: what a held unknown's own
    equation is left with. `shares`: every level merged."""
    var wide = s.wide()
    if a >= s.p:
        var g = (a - s.p) // s.n
        var i = a - s.p - g * s.n
        return _sub[W](chain_square_row[W](s, shares, x, g, i), shares[g * s.triangle() + i * wide + wide - 1])
    var acc = _zero[W]()
    for b in range(s.B):  # the chains
        var g = b * s.S
        acc = _add[W](acc, chain_square_row[W](s, shares, x, g, 2 * s.n + a))
        acc = _sub[W](acc, shares[g * s.triangle() + (2 * s.n + a) * wide + wide - 1])
    return acc
