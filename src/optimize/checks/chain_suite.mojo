# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""optimize/lsq_chain_cells.mojo against answers worked by hand (the TestSuite entry is checks/native_tests/lsq_chain_check.mojo). The cells are run one
after another in the calling thread, in optimize/lsq_chain.mojo's order, so the elimination is judged apart from a fit and from a library's launches.

THE PROBLEM: y1' = a, y2' = y1, cut at 0, 1, .., S and seen at each of those times, the last segment at its end too. Node k is the state s_k = (u, v), the
border a. A segment's four rows: u and v, then u + a and v + u + a / 2 less the next node's (the gap), or as they are (the last segment's end).

THREE SEGMENTS, by hand, for a = 2, s = (1, -1), (0, 1), (1, 2): the rows times it are (1, -1, 3, 0), (0, 1, 1, 0), (1, 2, 3, 4), and their transpose times
that is b = (9, 4, -1, -2, 1, 7, 6); b . x = 18 + 4 + 1 + 0 + 1 + 7 + 12 = 43, the sum of the twelve numbers' squares. With a held at 0 and the same
states the rows give (1, -1, 1, -1), (0, 1, -1, -1), (1, 2, 1, 3), so b = (., 1, -2, -3, 1, 6, 6) and a's own equation reads 1 + 3/2 + 1 - 1/2 - 1 - 1/2."""
from checks.native_tests.testsuite_cases import require
from checks.numerics import _nd_add, _nd_div, _nd_mul
from optimize.linalg_body import opt_abs
from optimize.lsq_cells import lsq_at
from optimize.lsq_chain import chain_pays, chain_sizes
from optimize.lsq_chain_cells import (
    ChainShape, chain_back_cell, chain_compress_cell, chain_leaf_cell, chain_merge_cell, chain_pull_cell, chain_reflect, chain_root_cell,
    chain_saddle_left, chain_saddle_merge_cell, chain_share_cell, chain_shared_cell, chain_square_border_cell, chain_square_border_word,
    chain_square_free_cell, chain_square_merge_cell, chain_square_root_cell, chain_square_times, chain_tie_cell, chain_turned_cell,
)
from optimize.simplex_body import VF
from optimize.words import OPT_WS_WORDS


def _words(words: List[Float32]) -> VF:
    """A list's words; the caller names the list after their last use."""
    return VF(lsq_at(Int(words.unsafe_ptr())))


def _rows(s: ChainShape, k: Int, target: List[Float32], dst: VF):
    """Segment k's four rows [s_k | s_(k+1) | a | r]."""
    for t in range(4):  # small-loop(the rows)
        var row = dst.words_from(t * 6)
        var c = t % 2
        for w in range(6):  # small-loop(a row)
            row[w] = Float32(0)
        row[c] = Float32(1)
        if t >= 2:
            if c == 1:
                row[0] = Float32(1)
            row[4] = Float32(1) if c == 0 else Float32(0.5)
            if k < s.S - 1:
                row[2 + c] = Float32(-1)
        row[5] = target[4 * k + t]


struct _Chain(Movable):
    """One factored problem of S segments, every word of it in lists."""

    var s: ChainShape
    var words: List[List[Float32]]  # CH_*, as optimize/lsq_chain.mojo orders them

    def __init__(out self, S: Int, target: List[Float32], below: Float32):
        """`below`: what stands on the diagonal under the rows, the damping's root."""
        self.s = ChainShape(2, 1, 1, S)
        self.words = List[List[Float32]]()
        var sizes = chain_sizes[DType.float32](self.s, False)
        for k in range(len(sizes)):  # small-loop(the buffers)
            self.words.append(List[Float32](length=sizes[k], fill=Float32(0)))
        for a in range(self.s.unknowns()):  # small-loop(the unknowns)
            self.words[1][a] = Float32(1)
            self.words[2][a] = below
        var stack = List[Float32](length=5 * 6, fill=Float32(0))
        for k in range(S):  # small-loop(the segments)
            _rows(self.s, k, target, _words(stack))
            chain_compress_cell(self.s, _words(stack), 4, _words(self.words[0]).words_from(k * 36))
        for k in range(S):  # small-loop(the segments)
            chain_leaf_cell(self.s, _words(self.words[0]), _words(self.words[1]), _words(self.words[2]), _words(self.words[3]), _words(self.words[6]),
                            _words(self.words[5]), k)
        for level in range(self.s.levels()):  # small-loop(the levels)
            for t in range(self.s.pairs(level)):  # small-loop(a level's pairs)
                chain_merge_cell(self.s, _words(self.words[3]), _words(self.words[4]), _words(self.words[6]), _words(self.words[5]), level, t)
        for t in range(2):  # small-loop(the chain, and the border's row)
            chain_root_cell(self.s, _words(self.words[3]), _words(self.words[4]), _words(self.words[6]), _words(self.words[1]), _words(self.words[2]), t)
        var border = _words(self.words[6])
        var sums = List[Float32](length=2, fill=Float32(0))
        chain_reflect(border, border.words_from(2), 2, self.s.border_rows() - 1, 0, _words(sums))
        _ = len(stack)  # read through their addresses above
        _ = len(sums)
        _ = len(self.words)

    def solve(mut self) -> List[Float32]:
        """R x = c: the border, the root, the levels from the last."""
        self.words[9][0] = _nd_div(self.words[6][1], self.words[6][0])
        chain_back_cell(self.s, _words(self.words[4]), _words(self.words[9]), -1, 0)
        for back in range(self.s.levels()):  # small-loop(the levels)
            var level = self.s.levels() - 1 - back
            for t in range(self.s.pairs(level)):  # small-loop(a level's pairs)
                chain_back_cell(self.s, _words(self.words[4]), _words(self.words[9]), level, t)
        _ = len(self.words)
        return self.words[9].copy()

    def turned(mut self, x: List[Float32]) -> Float32:
        """|R^-T x|^2."""
        var levels = self.s.levels()
        for step in range(levels + 1):  # small-loop(the levels, then the root)
            var level = step if step < levels else -1
            for t in range(1 if level < 0 else self.s.pairs(level)):  # small-loop(a level's pairs)
                chain_turned_cell(self.s, _words(self.words[4]), _words(x), _words(self.words[10]), levels, level, t)
        for k in range(self.s.S):  # small-loop(the nodes)
            chain_share_cell(self.s, _words(self.words[4]), _words(self.words[10]), _words(self.words[11]), k)
        chain_shared_cell(self.s, _words(x), _words(self.words[11]), _words(self.words[10]), 0)
        self.words[10][0] = _nd_div(self.words[10][0], self.words[6][0])
        var size = Float32(0)
        for a in range(self.s.unknowns()):  # small-loop(the unknowns)
            size = _nd_add(size, _nd_mul(self.words[10][a], self.words[10][a]))
        _ = len(x)
        _ = len(self.words)
        return size


def _near(got: List[Float32], wanted: List[Float32], tolerance: Float32, name: String) raises:
    for a in range(len(wanted)):  # small-loop(the numbers)
        require(opt_abs(got[a] - wanted[a]) <= tolerance, name + ": word " + String(a) + " is " + String(got[a]) + " for " + String(wanted[a]))


def check_chain_three_segments() raises:
    """The elimination gives the seven numbers back from the rows times them, and |R^-T b|^2 = b . x. The matrix' condition is below 100: 1e-5 a unit."""
    var target: List[Float32] = [1.0, -1.0, 3.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 2.0, 3.0, 4.0]
    var chain = _Chain(3, target, Float32(0))
    var x: List[Float32] = [2.0, 1.0, -1.0, 0.0, 1.0, 1.0, 2.0]
    _near(chain.solve(), x, Float32(5e-5), String("x"))
    var b: List[Float32] = [9.0, 4.0, -1.0, -2.0, 1.0, 7.0, 6.0]
    var size = chain.turned(b)
    require(opt_abs(size - Float32(43)) <= Float32(2e-3), String("|R^-T b|^2 is ") + String(size) + " for 43")


def check_chain_normal_equations() raises:
    """Of five segments and a right-hand side that no state meets, what is left over is orthogonal to every column: an odd count, whose last block waits for
    two levels. With 2 on the diagonal below the rows, the damping of a trust region's step, it is -4 x."""
    for step in range(2):  # small-loop(without the damping, then with it)
        _left_over(Float32(2 * step))


def _left_over(below: Float32) raises:
    var target: List[Float32] = [1.0, 2.0, 0.0, -1.0, 3.0, 1.0, 1.0, 0.0, -2.0, 4.0, 0.0, 1.0, 2.0, -3.0, 1.0, 1.0, 0.0, 5.0, -1.0, 2.0]
    var chain = _Chain(5, target, below)
    var x = chain.solve()
    var left = List[Float32](length=chain.s.unknowns(), fill=Float32(0))
    var rows = List[Float32](length=4 * 6, fill=Float32(0))
    var size = Float32(0)
    for k in range(5):  # small-loop(the segments)
        _rows(chain.s, k, target, _words(rows))
        for t in range(4):  # small-loop(a segment's rows)
            var r = -rows[t * 6 + 5] + rows[t * 6 + 4] * x[0]
            for c in range(4 if k < 4 else 2):  # small-loop(the two nodes)
                r += rows[t * 6 + c] * x[1 + 2 * k + c]
            size += r * r
            left[0] += rows[t * 6 + 4] * r
            for c in range(4 if k < 4 else 2):  # small-loop(the two nodes)
                left[1 + 2 * k + c] += rows[t * 6 + c] * r
    for a in range(chain.s.unknowns()):  # small-loop(the unknowns)
        left[a] += below * below * x[a]
    _ = len(rows)
    require(size > Float32(1),String("the right-hand side is met: nothing is judged"))
    _near(left, List[Float32](length=chain.s.unknowns(), fill=Float32(0)), Float32(1e-4), String("the rows' transpose times what is left"))


def check_chain_square() raises:
    """The symmetric form of the three segments, each share the product of its rows with themselves: b gives x, also with a held, whose own equation then
    reads 3/2."""
    var s = ChainShape(2, 1, 1, 3)
    var zeros = List[Float32](length=12, fill=Float32(0))
    for holds in range(2):  # small-loop(every unknown free, then a held)
        var b: List[Float32] = [9.0, 4.0, -1.0, -2.0, 1.0, 7.0, 6.0]
        var wanted: List[Float32] = [2.0, 1.0, -1.0, 0.0, 1.0, 1.0, 2.0]
        var pushed = b.copy()
        var held = List[Float32](length=7, fill=Float32(0))
        if holds == 1:
            b = [5.0, 1.0, -2.0, -3.0, 1.0, 6.0, 6.0]
            wanted[0] = Float32(0)
            pushed = b.copy()
            pushed[0] = Float32(1.5)
            held[0] = Float32(1)
        var words = List[List[Float32]]()
        var sizes = chain_sizes[DType.float32](s, True)
        for k in range(len(sizes)):  # small-loop(the buffers)
            words.append(List[Float32](length=sizes[k], fill=Float32(0)))
        var rows = List[Float32](length=4 * 6, fill=Float32(0))
        for k in range(3):  # small-loop(the segments)
            _rows(s, k, zeros, _words(rows))
            for i in range(5):  # small-loop(a share's rows)
                for c in range(i, 5):  # small-loop(above the diagonal)
                    for t in range(4):  # small-loop(the segment's rows)
                        words[0][k * 36 + i * 6 + c] += rows[t * 6 + i] * rows[t * 6 + c]
            for i in range(2):  # small-loop(the node's right-hand side)
                words[0][k * 36 + i * 6 + 5] = b[1 + 2 * k + i]
        words[0][4 * 6 + 5] = b[0]
        for t in range(3 * 36):  # small-loop(the shares' words)
            chain_square_free_cell(s, _words(words[0]), _words(held), _words(words[3]), t)
        for level in range(s.levels()):  # small-loop(the levels)
            for t in range(s.pairs(level)):  # small-loop(a level's pairs)
                chain_square_merge_cell(s, _words(words[3]), _words(words[4]), level, t)
        chain_square_root_cell(s, _words(words[3]), _words(words[4]), 0)
        for t in range(2):  # small-loop(the border's system)
            chain_square_border_word(s, _words(words[3]), _words(held), _words(words[6]), t)
        chain_square_border_cell(s, _words(words[6]), _words(words[9]))
        chain_back_cell(s, _words(words[4]), _words(words[9]), -1, 0)
        for back in range(s.levels()):  # small-loop(the levels)
            var level = s.levels() - 1 - back
            for t in range(s.pairs(level)):  # small-loop(a level's pairs)
                chain_back_cell(s, _words(words[4]), _words(words[9]), level, t)
        _near(words[9], wanted, Float32(2e-4), String("x of the symmetric form"))
        var times = List[Float32]()
        for a in range(7):  # small-loop(the unknowns)
            times.append(chain_square_times(s, _words(words[0]), _words(words[9]), a))
        _near(times, pushed, Float32(1e-3), String("the matrix times x"))
        _ = len(words)
        _ = len(held)


def check_chain_saddle() raises:
    """The saddle form of three nodes of one unknown and a border of one, under s1 = 2 s0 + q and s2 = 3 s1 - q, so s2 = 6 s0 + 2 q. The shares' own numbers are
    1, -1 and 2, the words beside q 1, 0 and 1, and q's 1 each: an indefinite matrix, and on the ties' null space, over (s0, q), 1 - 4 + 72 = 69,
    (-2 + 24) + (1 + 6) = 29 and (-1 + 8) + 4 + 3 = 14, positive definite. b = (q 2 | 4, 3, 5) is there (4 + 2 3 + 6 5, 2 + 3 + 2 5) = (40, 15), which
    s0 = 1, q = -1 meets, so s1 = 1 and s2 = 4. With q held and b0 = 33: s0 = 1, s1 = 2, s2 = 6, and q's equation is left with 29 - 15. The gradient
    (1, 2, 3) is 3 from the last node on, 2 + 3 3 = 11 from the one before, 1 + 2 11 = 23 from the first. With -2 for the 2 the first is 1 - 4 - 72: no
    least point, and the answer no number."""
    var s = ChainShape(1, 1, 1, 3)
    for turn in range(3):  # small-loop(every unknown free, then q held, then a matrix with no least point)
        var words = List[List[Float32]]()
        var sizes = chain_sizes[DType.float32](s, True, True)
        for k in range(len(sizes)):  # small-loop(the buffers)
            words.append(List[Float32](length=sizes[k], fill=Float32(0)))
        var own: List[Float32] = [1.0, -1.0, Float32(-2) if turn == 2 else Float32(2)]
        var beside: List[Float32] = [1.0, 0.0, 1.0]
        var right: List[Float32] = [Float32(33) if turn == 1 else Float32(4), 3.0, 5.0]
        for k in range(3):  # small-loop(the nodes)
            words[0][k * 16] = own[k]
            words[0][k * 16 + 2] = beside[k]
            words[0][k * 16 + 3] = right[k]
            words[0][k * 16 + 10] = Float32(1)
            words[1][1 + k] = Float32(k + 1)
        words[0][11] = Float32(2)
        words[2][0] = Float32(1) if turn == 1 else Float32(0)
        var ties: List[Float32] = [2.0, 1.0, 3.0, -1.0, 0.0, 0.0]
        words[12] = ties.copy()
        for level in range(2):  # small-loop(the levels)
            chain_tie_cell(s, _words(words[12]), _words(words[1]), _words(words[4]), level, 0)
        for back in range(2):  # small-loop(the levels)
            chain_pull_cell(s, _words(words[12]), _words(words[1]), _words(words[10]), 1 - back, 0)
        require(words[10][2] == Float32(11) and words[10][3] == Float32(3), String("the ties' multipliers"))
        require(words[1][1] == Float32(23), String("the gradient in the first node"))
        for level in range(2):  # small-loop(the levels)
            chain_saddle_merge_cell(s, _words(words[0]), _words(words[4]), level, 0)
        for t in range(16):  # small-loop(the first share's words)
            chain_square_free_cell(s, _words(words[0]), _words(words[2]), _words(words[3]), t)
        chain_square_root_cell(s, _words(words[3]), _words(words[4]), 0)
        for t in range(2):  # small-loop(the border's system)
            chain_square_border_word(s, _words(words[3]), _words(words[2]), _words(words[6]), t)
        chain_square_border_cell(s, _words(words[6]), _words(words[9]))
        chain_back_cell(s, _words(words[4]), _words(words[9]), -1, 0)
        for back in range(2):  # small-loop(the levels)
            chain_back_cell(s, _words(words[4]), _words(words[9]), 1 - back, 0)
        if turn == 2:
            require(words[9][1] != words[9][1], String("a matrix with no least point has an answer"))
            continue
        var wanted: List[Float32] = [-1.0, 1.0, 1.0, 4.0]
        var left = Float32(0)
        if turn == 1:
            wanted = [0.0, 1.0, 2.0, 6.0]
            left = Float32(14)
        # (the condition on the null space is 82 / 1.5 = 55, and the last node has 6 of the first's error)
        _near(words[9], wanted, Float32(2e-4), String("x of the saddle form"))
        var over = chain_saddle_left(s, _words(words[0]), _words(words[9]), 0)
        require(opt_abs(over - left) <= Float32(5e-3), String("q's own equation is left with ") + String(over))
        _ = len(words)


def check_chain_memory() raises:
    """Ten thousand segments of two states and one number: below 10 MB, where the Jacobian alone is 40,000 rows of 20,002 words, twelve times what one
    launch's workspace may have; and the rule takes the blocks there, and a matrix for one segment."""
    var s = ChainShape(2, 1, 1, 10000)
    var words = 0
    var sizes = chain_sizes[DType.float32](s, False)
    for k in range(len(sizes)):  # small-loop(the buffers)
        words += sizes[k]
    require(4 * words < 10000000, String("a factorization's bytes: ") + String(4 * words))
    require(40000 * (s.unknowns() + 1) > 10 * OPT_WS_WORDS, String("the matrix' words"))
    require(chain_pays(s, s.unknowns(), 6), String("ten thousand segments go by blocks"))
    require(not chain_pays(ChainShape(2, 1, 1, 1), 3, 6), String("one segment is a matrix"))


def run_checks() raises:
    check_chain_three_segments()
    check_chain_normal_equations()
    check_chain_square()
    check_chain_saddle()
    check_chain_memory()
