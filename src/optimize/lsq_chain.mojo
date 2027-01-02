# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""LEAST SQUARES OF A CHAIN OF BLOCKS WITH A COMMON BORDER, ON THE LIBRARY'S OWN COLUMN: the order of optimize/lsq_chain_cells.mojo's launches. The cells'
module note states the problem, the elimination and the words' places.

WHAT A CALLER DOES, over the addresses this value hands out (`words_at`):
  CH_TRIANGLE   lays each segment's W x W triangle there (`chain_compress_cell`), once a matrix
  CH_D, CH_E    lays the columns' scales and the unknowns' own rows, a word an unknown, before each `factor`
  factor()      the orthogonal elimination; then
  solve()       x = the least |[A diag(d); diag(e)] x - [r; 0]| into CH_X
  turned()      z = R^-T x into CH_Z: |z|^2 = x^T (the matrix' square)^-1 x
  the factor's diagonal is `chain_diagonal`'s of CH_PIVOTS and CH_R
or, of a positive definite matrix given by symmetric shares (`square`):
  CH_TRIANGLE   lays each segment's share there; CH_E: not 0 for an unknown that is held at 0
  solve_square()  x = the solution into CH_X, NaN where the matrix is not positive definite; the shares stand
or, of a symmetric matrix under ties that hold exactly (`saddle`; the cells' note THE SADDLE FORM):
  CH_TIES, CH_D   lays each segment's tie to the next, and a gradient a node; then
  multipliers()   what that gradient is from each node on, into CH_Z: the multiplier of the tie that ends there
  CH_TRIANGLE   lays the shares, which hold nothing of the next node; CH_E as above, for the border and the chains' first nodes alone
  solve_saddle()  x into CH_X, NaN where the matrix is not positive definite on the ties' null space; at a chain's first share stands that matrix
Nothing here knows whose segments they are. A problem without a border has p = 0, one chain B = 1.

LAUNCHES: a factorization ceil(log2 S) + 2 and the border's QR (two a column of it); a solve ceil(log2 S) + 3 and the border's triangle; `turned` two
more. MEMORY grows as the segments do: about K (2 W^2 + (W + n) W + n (V + 2 W)) words, K = B S.

THE COST RULE (`chain_pays`): from the sizes alone.

CARE: a solve's words are made once; an operation allocates nothing, and waits only where the border's QR is cut into slices (`qr_factor`).
State: none beyond this value's. UNSAFE MEMORY OPERATIONS: the kernels' arguments, and the addresses of this value's own lists in a CPU library."""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.host_column import host_items
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from optimize.linalg_body import PF
from optimize.lsq_cells import lsq_at
from optimize.lsq_chain_cells import (
    ChainShape, chain_back_cell, chain_leaf_cell, chain_merge_cell, chain_pull_cell, chain_root_cell, chain_saddle_merge_cell, chain_share_cell,
    chain_shared_cell, chain_square_border_cell, chain_square_border_word, chain_square_free_cell, chain_square_merge_cell, chain_square_root_cell,
    chain_tie_cell, chain_turned_cell,
)
from optimize.lsq_device import LSQ_TPB, _ctx, _gid, _grid
from optimize.lsq_point import lsq_host_factor
from optimize.lsq_whole import TRI_TURNED, TRI_UPPER, tri_solve_device, tri_solve_host
from optimize.words import OPT_LP_LAUNCH_WORDS
from x_decomp.householder_qr import qr_factor, qr_slice_count

# ---- the words (`ChainFactor.words_at`)
comptime CH_TRIANGLE = 0  # a segment's triangle, or its symmetric share
comptime CH_D = 1
comptime CH_E = 2
comptime CH_BLOCKS = 3
comptime CH_PIVOTS = 4
comptime CH_WORK = 5
comptime CH_BORDER = 6    # the rows that hold q alone; the symmetric form: its system
comptime CH_R = 7         # their triangle, (p + 1) x (p + 1)
comptime CH_SLICES = 8
comptime CH_X = 9
comptime CH_Z = 10
comptime CH_SHARES = 11
comptime CH_TIES = 12     # the saddle form: a segment's tie, its slopes at CH_D and the multipliers at CH_Z

#: this column's word; the cells are written over either (optimize/lsq_chain_cells.mojo THE WORD)
comptime _F = DType.float32


def chain_pays(s: ChainShape, unknowns: Int, longest: Int) -> Bool:
    """THE COST RULE: whether a least squares of `unknowns` unknowns is eliminated by blocks. As a matrix it takes two launches a column, one after
    another (x_decomp/householder_qr.mojo), and a few more. By blocks it takes the launches counted in the module note, and one thread reflects all
    the rows of one segment, `longest` of them at most: 4 longest W^2 words. A launch is worth OPT_LP_LAUNCH_WORDS words (optimize/words.mojo). So many
    segments go by blocks, and few segments of very long data as a matrix, whose launches spread the rows. REASONED, NOT MEASURED; no size is named,
    and no vendor: the choice decides which elimination an answer is rounded by, so it is the same everywhere."""
    if s.nodes() < 2:
        return False
    var launches = 3 * s.levels() + 2 * (s.p + 1) + 13
    return 4 * longest * s.triangle() + launches * OPT_LP_LAUNCH_WORDS < (2 * (unknowns + 1) + 6) * OPT_LP_LAUNCH_WORDS


# ---------------------------------------------------------------- the kernels


def chain_leaf_kernel(triangles: PF, d: PF, e: PF, blocks: PF, border: PF, work: PF, n: Int32, p: Int32, B: Int32, S: Int32):
    var g = _gid()
    var s = ChainShape(Int(n), Int(p), Int(B), Int(S))
    if g < s.nodes():
        chain_leaf_cell[_F](s, triangles, d, e, blocks, border, work, g)


def chain_merge_kernel(blocks: PF, pivots: PF, border: PF, work: PF, n: Int32, p: Int32, B: Int32, S: Int32, level: Int32):
    var t = _gid()
    var s = ChainShape(Int(n), Int(p), Int(B), Int(S))
    if t < s.B * s.pairs(Int(level)):
        chain_merge_cell[_F](s, blocks, pivots, border, work, Int(level), t)


def chain_root_kernel(blocks: PF, pivots: PF, border: PF, d: PF, e: PF, n: Int32, p: Int32, B: Int32, S: Int32):
    var t = _gid()
    var s = ChainShape(Int(n), Int(p), Int(B), Int(S))
    if t < s.B + s.p:
        chain_root_cell[_F](s, blocks, pivots, border, d, e, t)


def chain_start_kernel(r: PF, x: PF, p: Int32):
    """The border's right-hand side: the last column of its triangle."""
    var c = _gid()
    if c < Int(p):
        x[unsafe_offset=c] = r[unsafe_offset=c * (Int(p) + 1) + Int(p)]


def chain_back_kernel(pivots: PF, x: PF, n: Int32, p: Int32, B: Int32, S: Int32, level: Int32):
    var t = _gid()
    var s = ChainShape(Int(n), Int(p), Int(B), Int(S))
    if t < (s.B if level < Int32(0) else s.B * s.pairs(Int(level))):
        chain_back_cell[_F](s, pivots, x, Int(level), t)


def chain_turned_kernel(pivots: PF, x: PF, z: PF, n: Int32, p: Int32, B: Int32, S: Int32, levels: Int32, level: Int32):
    var t = _gid()
    var s = ChainShape(Int(n), Int(p), Int(B), Int(S))
    if t < (s.B if level < Int32(0) else s.B * s.pairs(Int(level))):
        chain_turned_cell[_F](s, pivots, x, z, Int(levels), Int(level), t)


def chain_share_kernel(pivots: PF, z: PF, shares: PF, n: Int32, p: Int32, B: Int32, S: Int32):
    var t = _gid()
    var s = ChainShape(Int(n), Int(p), Int(B), Int(S))
    if t < s.nodes() * s.p:
        chain_share_cell[_F](s, pivots, z, shares, t)


def chain_shared_kernel(x: PF, shares: PF, z: PF, n: Int32, p: Int32, B: Int32, S: Int32):
    var c = _gid()
    if c < Int(p):
        chain_shared_cell[_F](ChainShape(Int(n), Int(p), Int(B), Int(S)), x, shares, z, c)


@always_inline
def _share_word(s: ChainShape, firsts: Bool, t: Int) -> Int:
    """The t-th word of the shares, or (`firsts`) of the chains' first ones."""
    if not firsts:
        return t
    var b = t // s.triangle()
    return b * s.S * s.triangle() + t - b * s.triangle()


def chain_square_free_kernel(shares: PF, held: PF, blocks: PF, n: Int32, p: Int32, B: Int32, S: Int32, firsts: Int32):
    var t = _gid()
    var s = ChainShape(Int(n), Int(p), Int(B), Int(S))
    if t < (s.B if firsts != Int32(0) else s.nodes()) * s.triangle():
        chain_square_free_cell[_F](s, shares, held, blocks, _share_word(s, firsts != Int32(0), t))


def chain_tie_kernel(ties: PF, slopes: PF, pivots: PF, n: Int32, p: Int32, B: Int32, S: Int32, level: Int32):
    var t = _gid()
    var s = ChainShape(Int(n), Int(p), Int(B), Int(S))
    if t < s.B * s.pairs(Int(level)):
        chain_tie_cell[_F](s, ties, slopes, pivots, Int(level), t)


def chain_pull_kernel(ties: PF, slopes: PF, pulls: PF, n: Int32, p: Int32, B: Int32, S: Int32, level: Int32):
    var t = _gid()
    var s = ChainShape(Int(n), Int(p), Int(B), Int(S))
    if t < s.B * s.pairs(Int(level)):
        chain_pull_cell[_F](s, ties, slopes, pulls, Int(level), t)


def chain_saddle_merge_kernel(shares: PF, pivots: PF, n: Int32, p: Int32, B: Int32, S: Int32, level: Int32):
    var t = _gid()
    var s = ChainShape(Int(n), Int(p), Int(B), Int(S))
    if t < s.B * s.pairs(Int(level)):
        chain_saddle_merge_cell[_F](s, shares, pivots, Int(level), t)


def chain_square_merge_kernel(blocks: PF, pivots: PF, n: Int32, p: Int32, B: Int32, S: Int32, level: Int32):
    var t = _gid()
    var s = ChainShape(Int(n), Int(p), Int(B), Int(S))
    if t < s.B * s.pairs(Int(level)):
        chain_square_merge_cell[_F](s, blocks, pivots, Int(level), t)


def chain_square_root_kernel(blocks: PF, pivots: PF, n: Int32, p: Int32, B: Int32, S: Int32):
    var t = _gid()
    if t < Int(B):
        chain_square_root_cell[_F](ChainShape(Int(n), Int(p), Int(B), Int(S)), blocks, pivots, t)


def chain_square_gather_kernel(blocks: PF, held: PF, border: PF, n: Int32, p: Int32, B: Int32, S: Int32):
    var t = _gid()
    if t < Int(p) * (Int(p) + 1):
        chain_square_border_word[_F](ChainShape(Int(n), Int(p), Int(B), Int(S)), blocks, held, border, t)


def chain_square_border_kernel(border: PF, x: PF, n: Int32, p: Int32, B: Int32, S: Int32):
    if _gid() == 0:
        chain_square_border_cell[_F](ChainShape(Int(n), Int(p), Int(B), Int(S)), border, x)


@always_inline
def _raw(mut buffer: DeviceBuffer[DType.float32]) -> PF:
    return buffer.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


# ---------------------------------------------------------------- one problem's words


def chain_sizes(s: ChainShape, square: Bool, saddle: Bool = False) -> List[Int]:
    """The float32 words of each of CH_*, in their order."""
    var nodes = s.nodes()
    var wide = s.p + 1
    var border = s.p * wide if square else s.border_rows() * wide
    var factors = not square and s.p > 0
    var sizes: List[Int] = [
        nodes * s.triangle(), s.unknowns(), s.unknowns(), nodes * (s.triangle() if square else s.block()), nodes * s.pivots(),
        1 if square else nodes * s.leaf_room(), border, wide * wide if factors else 1,
        qr_slice_count(s.border_rows(), wide) * wide * wide if factors else 1, s.unknowns(), 1 if square and not saddle else s.unknowns(), nodes * s.p if factors else 1,
        nodes * s.tie() if saddle else 1]
    return sizes^


struct ChainFactor(Movable):
    """The words of one problem's factorizations (module note): `held` on the device in a GPU library, `words` in a CPU one, in the same order."""

    var s: ChainShape
    var levels: Int
    var held: List[DeviceBuffer[DType.float32]]
    var words: List[List[Float32]]

    def __init__(out self, s: ChainShape, square: Bool, saddle: Bool = False) raises:
        """`square`: for `solve_square` alone, or (`saddle`) for `multipliers` and `solve_saddle`. Enqueued; no wait."""
        self.s = s
        self.levels = s.levels()
        self.held = List[DeviceBuffer[DType.float32]]()
        self.words = List[List[Float32]]()
        var sizes = chain_sizes(s, square, saddle)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            for k in range(len(sizes)):  # small-loop(the buffers)
                self.words.append(List[Float32](length=max(sizes[k], 1), fill=Float32(0)))
        else:
            var ctx = _ctx()
            for k in range(len(sizes)):  # small-loop(the buffers)
                self.held.append(ctx.enqueue_create_buffer[DType.float32](max(sizes[k], 1)))

    def words_at(mut self, which: Int) raises -> Int:
        """The address of words `which` (CH_*) on this library's column."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return Int(self.words[which].unsafe_ptr())
        else:
            var words = self.held[which].copy()
            var address = Int(words.unsafe_ptr())
            _ = words^  # (this value holds the buffer)
            return address

    def factor(mut self) raises:
        """The elimination of [A diag(d); diag(e)] from the triangles, CH_D and CH_E. Enqueued."""
        var s = self.s
        var nodes = s.nodes()
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var triangles = self.words_at(CH_TRIANGLE)
            var d = self.words_at(CH_D)
            var e = self.words_at(CH_E)
            var blocks = self.words_at(CH_BLOCKS)
            var pivots = self.words_at(CH_PIVOTS)
            var work = self.words_at(CH_WORK)
            var border = self.words_at(CH_BORDER)

            def leaf(g: Int) {imm s, imm triangles, imm d, imm e, imm blocks, imm border, imm work}:
                chain_leaf_cell[_F](s, lsq_at(triangles), lsq_at(d), lsq_at(e), lsq_at(blocks), lsq_at(border), lsq_at(work), g)

            host_items(leaf, nodes, 4 * nodes * s.n * s.triangle())
            for level in range(self.levels):  # driver-loop: over the elimination's levels
                var pairs = s.B * s.pairs(level)

                def merge(t: Int) {imm s, imm blocks, imm pivots, imm border, imm work, imm level}:
                    chain_merge_cell[_F](s, lsq_at(blocks), lsq_at(pivots), lsq_at(border), lsq_at(work), level, t)

                host_items(merge, pairs, 40 * pairs * s.n * s.n * s.over())

            def root(t: Int) {imm s, imm blocks, imm pivots, imm border, imm d, imm e}:
                chain_root_cell[_F](s, lsq_at(blocks), lsq_at(pivots), lsq_at(border), lsq_at(d), lsq_at(e), t)

            host_items(root, s.B + s.p, (s.B + s.p) * s.over())
            if s.p > 0:
                var r = lsq_host_factor(self.words[CH_BORDER], s.border_rows(), s.p + 1)
                self.words[CH_R] = r^
        else:
            var ctx = _ctx()
            var n = Int32(s.n)
            var p = Int32(s.p)
            var B = Int32(s.B)
            var S = Int32(s.S)
            var triangles = self.held[CH_TRIANGLE].copy()
            var d = self.held[CH_D].copy()
            var e = self.held[CH_E].copy()
            var blocks = self.held[CH_BLOCKS].copy()
            var pivots = self.held[CH_PIVOTS].copy()
            var work = self.held[CH_WORK].copy()
            var border = self.held[CH_BORDER].copy()
            ctx.enqueue_function[chain_leaf_kernel](
                _raw(triangles), _raw(d), _raw(e), _raw(blocks), _raw(border), _raw(work), n, p, B, S, grid_dim=(_grid(nodes), 1, 1),
                block_dim=(LSQ_TPB, 1, 1))
            for level in range(self.levels):  # driver-loop: over the elimination's levels
                ctx.enqueue_function[chain_merge_kernel](
                    _raw(blocks), _raw(pivots), _raw(border), _raw(work), n, p, B, S, Int32(level), grid_dim=(_grid(s.B * s.pairs(level)), 1, 1),
                    block_dim=(LSQ_TPB, 1, 1))
            ctx.enqueue_function[chain_root_kernel](_raw(blocks), _raw(pivots), _raw(border), _raw(d), _raw(e), n, p, B, S,
                                                    grid_dim=(_grid(s.B + s.p), 1, 1), block_dim=(LSQ_TPB, 1, 1))
            if s.p > 0:
                var slices = self.held[CH_SLICES].copy()
                var r = self.held[CH_R].copy()
                _ = qr_factor(ctx, border, slices, r, s.border_rows(), s.p + 1)
                _ = slices^
                _ = r^
            _ = triangles^  # (this value's own buffers)
            _ = d^
            _ = e^
            _ = blocks^
            _ = pivots^
            _ = work^
            _ = border^

    def solve(mut self) raises:
        """R x = c. Enqueued."""
        var p = self.s.p
        if p > 0:
            comptime if MEMBER_ROUTE_COLUMN_HOST:
                for c in range(p):  # small-loop(the border)
                    self.words[CH_X][c] = self.words[CH_R][c * (p + 1) + p]
                tri_solve_host[TRI_UPPER](self.words_at(CH_R), self.words_at(CH_X), p + 1, p, 1)
            else:
                var ctx = _ctx()
                var r = self.held[CH_R].copy()
                var x = self.held[CH_X].copy()
                ctx.enqueue_function[chain_start_kernel](_raw(r), _raw(x), Int32(p), grid_dim=(_grid(p), 1, 1), block_dim=(LSQ_TPB, 1, 1))
                tri_solve_device[TRI_UPPER](ctx, _raw(r), _raw(x), p + 1, p, 1)
                _ = r^  # (this value's own buffers)
                _ = x^
        self._back()

    def _back(mut self) raises:
        """The nodes behind the border: the roots, then the levels from the last to the first. Enqueued."""
        var s = self.s
        for back in range(self.levels + 1):  # driver-loop: over the elimination's levels
            var level = -1 if back == 0 else self.levels - back
            var count = s.B if back == 0 else s.B * s.pairs(level)
            comptime if MEMBER_ROUTE_COLUMN_HOST:
                var pivots = self.words_at(CH_PIVOTS)
                var x = self.words_at(CH_X)

                def one(t: Int) {imm s, imm pivots, imm x, imm level}:
                    chain_back_cell[_F](s, lsq_at(pivots), lsq_at(x), level, t)

                host_items(one, count, count * s.pivots())
            else:
                var pivots = self.held[CH_PIVOTS].copy()
                var x = self.held[CH_X].copy()
                _ctx().enqueue_function[chain_back_kernel](_raw(pivots), _raw(x), Int32(s.n), Int32(s.p), Int32(s.B), Int32(s.S), Int32(level),
                                                           grid_dim=(_grid(count), 1, 1), block_dim=(LSQ_TPB, 1, 1))
                _ = pivots^  # (this value's own buffers)
                _ = x^

    def turned(mut self) raises:
        """R^T z = x. Enqueued."""
        var s = self.s
        for step in range(self.levels + 1):  # driver-loop: over the elimination's levels
            var level = step if step < self.levels else -1
            var count = s.B if level < 0 else s.B * s.pairs(level)
            comptime if MEMBER_ROUTE_COLUMN_HOST:
                var pivots = self.words_at(CH_PIVOTS)
                var x = self.words_at(CH_X)
                var z = self.words_at(CH_Z)
                var levels = self.levels

                def one(t: Int) {imm s, imm pivots, imm x, imm z, imm levels, imm level}:
                    chain_turned_cell[_F](s, lsq_at(pivots), lsq_at(x), lsq_at(z), levels, level, t)

                host_items(one, count, count * s.pivots() * (step + 1))
            else:
                var pivots = self.held[CH_PIVOTS].copy()
                var x = self.held[CH_X].copy()
                var z = self.held[CH_Z].copy()
                _ctx().enqueue_function[chain_turned_kernel](
                    _raw(pivots), _raw(x), _raw(z), Int32(s.n), Int32(s.p), Int32(s.B), Int32(s.S), Int32(self.levels), Int32(level),
                    grid_dim=(_grid(count), 1, 1), block_dim=(LSQ_TPB, 1, 1))
                _ = pivots^  # (this value's own buffers)
                _ = x^
                _ = z^
        if s.p == 0:
            return
        var words = s.nodes() * s.p
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var pivots = self.words_at(CH_PIVOTS)
            var x = self.words_at(CH_X)
            var z = self.words_at(CH_Z)
            var shares = self.words_at(CH_SHARES)

            def share(t: Int) {imm s, imm pivots, imm z, imm shares}:
                chain_share_cell[_F](s, lsq_at(pivots), lsq_at(z), lsq_at(shares), t)

            host_items(share, words, words * s.n)

            def shared(c: Int) {imm s, imm x, imm z, imm shares}:
                chain_shared_cell[_F](s, lsq_at(x), lsq_at(shares), lsq_at(z), c)

            host_items(shared, s.p, words)
            tri_solve_host[TRI_TURNED](self.words_at(CH_R), z, s.p + 1, s.p, 1)
        else:
            var ctx = _ctx()
            var pivots = self.held[CH_PIVOTS].copy()
            var x = self.held[CH_X].copy()
            var z = self.held[CH_Z].copy()
            var shares = self.held[CH_SHARES].copy()
            var r = self.held[CH_R].copy()
            ctx.enqueue_function[chain_share_kernel](_raw(pivots), _raw(z), _raw(shares), Int32(s.n), Int32(s.p), Int32(s.B), Int32(s.S),
                                                     grid_dim=(_grid(words), 1, 1), block_dim=(LSQ_TPB, 1, 1))
            ctx.enqueue_function[chain_shared_kernel](_raw(x), _raw(shares), _raw(z), Int32(s.n), Int32(s.p), Int32(s.B), Int32(s.S),
                                                      grid_dim=(_grid(s.p), 1, 1), block_dim=(LSQ_TPB, 1, 1))
            tri_solve_device[TRI_TURNED](ctx, _raw(r), _raw(z), s.p + 1, s.p, 1)
            _ = pivots^  # (this value's own buffers)
            _ = x^
            _ = z^
            _ = shares^
            _ = r^

    def _tied(mut self, level: Int, pulls: Bool) raises:
        """One level of the ties, or (`pulls`) of the multipliers. Enqueued."""
        var s = self.s
        var pairs = s.B * s.pairs(level)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var ties = self.words_at(CH_TIES)
            var slopes = self.words_at(CH_D)
            var pivots = self.words_at(CH_PIVOTS)
            var z = self.words_at(CH_Z)

            def tie(t: Int) {imm s, imm ties, imm slopes, imm pivots, imm level}:
                chain_tie_cell[_F](s, lsq_at(ties), lsq_at(slopes), lsq_at(pivots), level, t)

            def pull(t: Int) {imm s, imm ties, imm slopes, imm z, imm level}:
                chain_pull_cell[_F](s, lsq_at(ties), lsq_at(slopes), lsq_at(z), level, t)

            if pulls:
                host_items(pull, pairs, pairs * s.tie())
            else:
                host_items(tie, pairs, pairs * s.n * s.tie())
        else:
            var ctx = _ctx()
            var ties = self.held[CH_TIES].copy()
            var slopes = self.held[CH_D].copy()
            if pulls:
                var z = self.held[CH_Z].copy()
                ctx.enqueue_function[chain_pull_kernel](_raw(ties), _raw(slopes), _raw(z), Int32(s.n), Int32(s.p), Int32(s.B), Int32(s.S), Int32(level),
                                                        grid_dim=(_grid(pairs), 1, 1), block_dim=(LSQ_TPB, 1, 1))
                _ = z^
            else:
                var pivots = self.held[CH_PIVOTS].copy()
                ctx.enqueue_function[chain_tie_kernel](_raw(ties), _raw(slopes), _raw(pivots), Int32(s.n), Int32(s.p), Int32(s.B), Int32(s.S), Int32(level),
                                                       grid_dim=(_grid(pairs), 1, 1), block_dim=(LSQ_TPB, 1, 1))
                _ = pivots^
            _ = ties^  # (this value's own buffers)
            _ = slopes^

    def multipliers(mut self) raises:
        """From CH_TIES and the gradients at CH_D the ties' multipliers into CH_Z, and the pivot rows `solve_saddle` takes. Enqueued."""
        for level in range(self.levels):  # driver-loop: over the elimination's levels
            self._tied(level, False)
        for back in range(self.levels):  # driver-loop: over the elimination's levels, the last first
            self._tied(self.levels - 1 - back, True)

    def solve_saddle(mut self) raises:
        """The saddle form, behind `multipliers`, factored and solved (module note). Enqueued."""
        var s = self.s
        for level in range(self.levels):  # driver-loop: over the elimination's levels
            var pairs = s.B * s.pairs(level)
            comptime if MEMBER_ROUTE_COLUMN_HOST:
                var shares = self.words_at(CH_TRIANGLE)
                var pivots = self.words_at(CH_PIVOTS)

                def merge(t: Int) {imm s, imm shares, imm pivots, imm level}:
                    chain_saddle_merge_cell[_F](s, lsq_at(shares), lsq_at(pivots), level, t)

                host_items(merge, pairs, 2 * pairs * s.n * s.over() * s.over())
            else:
                var shares = self.held[CH_TRIANGLE].copy()
                var pivots = self.held[CH_PIVOTS].copy()
                _ctx().enqueue_function[chain_saddle_merge_kernel](_raw(shares), _raw(pivots), Int32(s.n), Int32(s.p), Int32(s.B), Int32(s.S), Int32(level),
                                                                   grid_dim=(_grid(pairs), 1, 1), block_dim=(LSQ_TPB, 1, 1))
                _ = shares^  # (this value's own buffers)
                _ = pivots^
        self._square(True)

    def solve_square(mut self) raises:
        """The symmetric form, factored and solved (module note). Enqueued."""
        self._square(False)

    def _square(mut self, firsts: Bool) raises:
        """Cholesky's elimination of the shares, every level, or (`firsts`) of the chains' first nodes, to which the ties have brought all the others; then
        the border and the way back."""
        var s = self.s
        var words = (s.B if firsts else s.nodes()) * s.triangle()
        var merged = 0 if firsts else self.levels
        var system = s.p * (s.p + 1)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var shares = self.words_at(CH_TRIANGLE)
            var held = self.words_at(CH_E)
            var blocks = self.words_at(CH_BLOCKS)
            var pivots = self.words_at(CH_PIVOTS)
            var border = self.words_at(CH_BORDER)

            def free(t: Int) {imm s, imm shares, imm held, imm blocks, imm firsts}:
                chain_square_free_cell[_F](s, lsq_at(shares), lsq_at(held), lsq_at(blocks), _share_word(s, firsts, t))

            host_items(free, words, 4 * words)
            for level in range(merged):  # driver-loop: over the elimination's levels
                var pairs = s.B * s.pairs(level)

                def merge(t: Int) {imm s, imm blocks, imm pivots, imm level}:
                    chain_square_merge_cell[_F](s, lsq_at(blocks), lsq_at(pivots), level, t)

                host_items(merge, pairs, pairs * s.n * s.over() * s.over())

            def root(t: Int) {imm s, imm blocks, imm pivots}:
                chain_square_root_cell[_F](s, lsq_at(blocks), lsq_at(pivots), t)

            host_items(root, s.B, s.B * s.n * s.over() * s.over())
            if s.p > 0:

                def gather(t: Int) {imm s, imm blocks, imm held, imm border}:
                    chain_square_border_word[_F](s, lsq_at(blocks), lsq_at(held), lsq_at(border), t)

                host_items(gather, system, system * s.B)
                chain_square_border_cell[_F](s, lsq_at(border), lsq_at(self.words_at(CH_X)))
        else:
            var ctx = _ctx()
            var n = Int32(s.n)
            var p = Int32(s.p)
            var B = Int32(s.B)
            var S = Int32(s.S)
            var shares = self.held[CH_TRIANGLE].copy()
            var held = self.held[CH_E].copy()
            var blocks = self.held[CH_BLOCKS].copy()
            var pivots = self.held[CH_PIVOTS].copy()
            var border = self.held[CH_BORDER].copy()
            var x = self.held[CH_X].copy()
            ctx.enqueue_function[chain_square_free_kernel](_raw(shares), _raw(held), _raw(blocks), n, p, B, S, Int32(1 if firsts else 0),
                                                           grid_dim=(_grid(words), 1, 1), block_dim=(LSQ_TPB, 1, 1))
            for level in range(merged):  # driver-loop: over the elimination's levels
                ctx.enqueue_function[chain_square_merge_kernel](_raw(blocks), _raw(pivots), n, p, B, S, Int32(level),
                                                                grid_dim=(_grid(s.B * s.pairs(level)), 1, 1), block_dim=(LSQ_TPB, 1, 1))
            ctx.enqueue_function[chain_square_root_kernel](_raw(blocks), _raw(pivots), n, p, B, S, grid_dim=(_grid(s.B), 1, 1),
                                                           block_dim=(LSQ_TPB, 1, 1))
            if s.p > 0:
                ctx.enqueue_function[chain_square_gather_kernel](_raw(blocks), _raw(held), _raw(border), n, p, B, S,
                                                                 grid_dim=(_grid(system), 1, 1), block_dim=(LSQ_TPB, 1, 1))
                ctx.enqueue_function[chain_square_border_kernel](_raw(border), _raw(x), n, p, B, S, grid_dim=(1, 1, 1), block_dim=(LSQ_TPB, 1, 1))
            _ = shares^  # (this value's own buffers)
            _ = held^
            _ = blocks^
            _ = pivots^
            _ = border^
            _ = x^
        self._back()

    def close(mut self):
        """The device words released (the caller drains the context)."""
        self.held = List[DeviceBuffer[DType.float32]]()
