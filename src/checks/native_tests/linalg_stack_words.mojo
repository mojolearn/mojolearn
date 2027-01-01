# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A STACK OF SYSTEMS HAS THE WORDS OF ITS SYSTEMS SOLVED ONE BY ONE (lane w1437; x_decomp/lu_stack.mojo against the sequences of
one matrix, x_decomp/lu_told.mojo and x_decomp/chol_told.mojo): every byte of x, and the reciprocal condition number that the
warning of an ill-conditioned matrix prints. Three matrices a stack, the second one ill-conditioned:

    0  linalg.solve              order 70: two of the 64-row blocks a GPU solves a triangle in, three of the one-matrix factor's 32
    1  linalg.solve, transposed  the same
    2  linalg.inv                the same
    3  linalg.solve, 'pos'       order 39: two of the blocked Cholesky factor's 32-column panels
    4  linalg.inv, 'pos'         the same
    5  linalg.solve              order 300, above the 256 rows a stack searches for a pivot at once; the elimination of the second matrix
                                 overflows (`_overflowing`): its answer is NaN, and its factor is regular only for a search that passes
                                 over the NaN (a stack that stopped at it called the matrix singular)

The matrices are made from whole numbers, so that nearly every step of a factor rounds; what an answer should BE is judged by the
verify tests (src/core/schema/verify_lanes.d/linalg_w1421.json). Fault arms: tools/identity_lanes/native_faults.checks."""
from std.testing import TestSuite

from checks.native_tests.parity_b_common import Kw
from checks.native_tests.parity_c_common import Block
from checks.native_tests.parity_c_common2 import fn_call
from checks.native_tests.testsuite_cases import check_cases_serial, require
from core.result_array import RESULT_NOTICES
from core.result_store import ResultArray

comptime ITEMS = 3
comptime NRHS = 2
comptime CASES = 6
comptime OVERFLOWS = 5


def _matrix(item: Int, n: Int, symmetric: Bool) -> List[Float32]:
    """Diagonally dominant, so that its factor exists and a symmetric one is positive definite; the second matrix has its last row
    and column scaled by 2^-14, which leaves a symmetric one positive definite and puts its condition number past 2^23."""
    var cells = List[Float32](length=n * n, fill=Float32(0))
    for i in range(n):  # small-loop(fixture: one small matrix)
        for j in range(n):
            var p = min(i, j) if symmetric else i
            var q = max(i, j) if symmetric else j
            var v = Float32((p * 7 + q * 13 + p * q + 3 * item) % 23 - 11) * Float32(0.173)
            if i == j:
                v = Float32(2 * n + i % 5)
            if item == 1 and i == n - 1:
                v = v * Float32(0.00006103515625)
            if item == 1 and j == n - 1:
                v = v * Float32(0.00006103515625)
            # (a general matrix stands on its head, so that every step of its factor exchanges two rows)
            cells[(i if symmetric else n - 1 - i) * n + j] = v
    return cells^


def _overflowing(n: Int) -> List[Float32]:
    """The identity (n above 260) but for the rows 0, 1, 2, 258 and 259. With M = 3e38, columns 0, 1, 2 (and 259) of them are

        0    1  0  M          step 0 takes row 0 off rows 1 and 258:     1    0  1  -inf      (-M - M)
        1    1  1  -M                                                    258  0  1  -inf
        2    0  0  0  (1)     step 1 takes row 1 off row 258:            258  0  0  NaN       (-inf + inf)
        258  1  1  -M
        259  0  0  2  (0)

    Step 2 then looks down column 2: 0 in row 2, NaN in row 258, which is the first of the second 256 rows, and 2 in row 259. The
    pivot is the 2."""
    var cells = List[Float32](length=n * n, fill=Float32(0))
    for i in range(n):  # small-loop(fixture: one small matrix)
        cells[i * n + i] = Float32(1)
    var big = Float32(3e38)
    cells[2] = big
    for row in range(1, 259, 257):  # small-loop(rows 1 and 258)
        cells[row * n] = Float32(1)
        cells[row * n + 1] = Float32(1)
        cells[row * n + 2] = -big
    cells[2 * n + 2] = Float32(0)
    cells[2 * n + 259] = Float32(1)
    cells[259 * n + 2] = Float32(2)
    cells[259 * n + 259] = Float32(0)
    return cells^


def _of(which: Int, item: Int, n: Int) -> List[Float32]:
    """Matrix `item` of a case's stack."""
    if which == OVERFLOWS and item == 1:
        return _overflowing(n)
    return _matrix(item, n, which == 3 or which == 4)


def _sides(item: Int, n: Int) -> List[Float32]:
    var cells = List[Float32](length=n * NRHS, fill=Float32(0))
    for i in range(n * NRHS):  # small-loop(fixture: one system's right-hand sides)
        cells[i] = Float32((i * 5 + 11 * item) % 17 - 8) * Float32(0.37)
    return cells^


def _answer(which: Int, n: Int, a: List[Float32], b: List[Float32], items: Int) raises -> List[ResultArray]:
    """The call over `items` matrices (0: one matrix, no stack's axis)."""
    var inverts = which == 2 or which == 4
    var kw = Kw()
    if which == 1:
        kw.put_bool("transposed", True)
    if which == 3 or which == 4:
        kw.put_text("assume_a", "pos")
    var keys = List[String]()
    keys.append(String("a"))
    var of_a = List[Int]()
    var of_b = List[Int]()
    if items > 0:
        of_a.append(items)
        of_b.append(items)
    of_a.append(n)
    of_a.append(n)
    of_b.append(n)
    of_b.append(NRHS)
    var block = Block()
    block.f32(a, of_a)
    if not inverts:
        keys.append(String("b"))
        block.f32(b, of_b)
    return fn_call(String("linalg.inv") if inverts else String("linalg.solve"), kw, keys, block)


def _notice(fields: List[ResultArray]) -> Int:
    """The place of the warning among the fields, -1 for none."""
    for f in range(len(fields)):  # small-loop(a call's fields)
        if fields[f].name == RESULT_NOTICES:
            return f
    return -1


def body(which: Int) raises:
    var n = 300 if which == OVERFLOWS else (39 if which >= 3 else 70)
    var a = List[Float32]()
    var b = List[Float32]()
    for item in range(ITEMS):  # small-loop(fixture: the stack)
        a.extend(_of(which, item, n))
        b.extend(_sides(item, n))
    var stack = _answer(which, n, a, b, ITEMS)
    var per = n * (n if which == 2 or which == 4 else NRHS) * 4
    require(len(stack[0].data) == ITEMS * per, "the stack answers " + String(len(stack[0].data)) + " bytes")
    var said = _notice(stack)
    require(said >= 0, "the stack's second matrix is not warned of")
    for item in range(ITEMS):  # small-loop(the stack's matrices, each alone)
        var alone = _answer(which, n, _of(which, item, n), _sides(item, n), 0)
        require(len(alone[0].data) == per, "matrix " + String(item) + " answers " + String(len(alone[0].data)) + " bytes alone")
        for i in range(per):  # small-loop(one answer's bytes)
            require(stack[0].data[item * per + i] == alone[0].data[i], "matrix " + String(item) + ", byte " + String(i) + " of "
                    + String(per) + ": " + String(stack[0].data[item * per + i]) + " in the stack, " + String(alone[0].data[i])
                    + " alone")
        var own = _notice(alone)
        require((own >= 0) == (item == 1), "matrix " + String(item) + " alone: whether it is warned of")
        if own < 0:
            continue
        # the two texts differ in the slice they name, "1" and "0", and nowhere else
        ref one = alone[own].data
        ref many = stack[said].data
        require(len(one) == len(many), "the two warnings have " + String(len(many)) + " and " + String(len(one)) + " bytes")
        var moved = 0
        for i in range(len(one)):  # small-loop(a warning's bytes)
            if one[i] != many[i]:
                moved += 1
        require(moved == 1, "the two warnings differ in " + String(moved) + " bytes: another condition number")


def _shared_body(which: Int) raises:
    """Systems of ONE matrix, its factor made once (x_decomp/shared_sides.mojo): 0 order 520, above what a stack takes at once, three
    systems; 1 'pos' of order 39, two systems, fewer than a stack is taken for. Each system's words are those it has alone."""
    var n = 39 if which == 1 else 520
    var items = 2 if which == 1 else 3
    var a = _matrix(1, n, which == 1)  # (the ill-conditioned one: every system is warned of)
    var b = List[Float32]()
    for item in range(items):  # small-loop(fixture: the stack)
        b.extend(_sides(item, n))
    var kw = Kw()
    if which == 1:
        kw.put_text("assume_a", "pos")
    var keys: List[String] = [String("a"), String("b")]
    var one: List[Int] = [n, n]
    var many: List[Int] = [items, n, NRHS]
    var block = Block()
    block.f32(a, one)
    block.f32(b, many)
    var stack = fn_call(String("linalg.solve"), kw, keys, block)
    var per = n * NRHS * 4
    require(len(stack[0].data) == items * per, "the stack answers " + String(len(stack[0].data)) + " bytes")
    require(_notice(stack) >= 0, "the systems of an ill-conditioned matrix are not warned of")
    for item in range(items):  # small-loop(the stack's systems, each alone)
        var alone = _answer(3 if which == 1 else 0, n, a, _sides(item, n), 0)
        for i in range(per):  # small-loop(one answer's bytes)
            require(stack[0].data[item * per + i] == alone[0].data[i], "system " + String(item) + ", byte " + String(i) + " of "
                    + String(per) + ": " + String(stack[0].data[item * per + i]) + " in the stack, " + String(alone[0].data[i])
                    + " alone")


def test_systems_of_one_matrix_have_their_own_words() raises:
    check_cases_serial("linalg_stack_words, one matrix", 2, _shared_body)


def test_a_stack_has_the_words_of_its_systems() raises:
    check_cases_serial("linalg_stack_words", CASES, body)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
