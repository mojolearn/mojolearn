# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STEPS THE ESTIMATES OF THIS FAMILY ARE MADE OF, on the kit of the call's column (lane w1363, 2026-12-31). A matrix is a number
of the kit (x_decomp/linalg_ops_kit_run.mojo): host words on the CPU column, device words on a GPU one, where it stays between steps.

  cx_basis     a matrix X of independent columns as X = U R with U's columns orthonormal and R = diag(s) V' diag(length): the thin
               singular value decomposition (interpolative/decompose.mojo ip_svd) of X with its columns at length 1. Least squares
               is then beta = R^-1 U' y, and no product X'X is formed, whose error is the square of X's
  cx_spread    (U o e) P: each row's part in a coefficient, so that a robust covariance is its product with itself
  cx_fields    the answers

THE HOST reads the singular values, one a column: by them a column that depends on the others is refused in words.
CARE: once a fit; the loops are over columns. State: none. Unsafe memory operations: none of this file's own beyond the kit's
pointers, read before the kit ends."""
from std.math import isfinite
from core.d64_words import dsqrt64
from core.fn_entry_kit import FN_F64, FN_I64
from core.result_words import result_bytes
from core.tails64 import nan64
from decomposition.eig_general_cells import GE_EPS
from decomposition.planar_kit import KitPair, MxIntPtr, StackOut, mx_adjoint, mx_cols
from decomposition.tri_wave_run import Planar
from gemm.linalg_fn_entry import linalg_fn_count, linalg_fn_field
from interpolative.decompose import ip_svd
from x_decomp.cells import OP_COPYB, OP_SQ, OP_SQRT
from x_decomp.linalg_ops_kit_run import LinKit, OP_DIV, OP_MUL, OP_SCALE, OP_SUB


def cx_refused(who: String, text: String) -> Error:
    return Error("ValueError: mojolearn.causal." + who + ": " + text)


# ---------------------------------------------------------------- small words


def cx_matrix(mut kit: LinKit, words: List[Float32], rows: Int, cols: Int) raises -> Int:
    """Host words, a few a column, as a matrix of the kit."""
    var m = kit.zeros(rows, cols)
    var p = kit.ptr(m)
    for i in range(rows * cols):  # small-loop(a few numbers a column)
        p[unsafe_offset=i] = words[i]
    return m


def cx_words(mut kit: LinKit, m: Int) raises -> List[Float32]:
    """The words of a matrix of a few numbers a column, home; the matrix stays where it lies."""
    var view = kit.reshape(m, kit.r(m), kit.c(m))
    var p = kit.ptr(view)
    var words = List[Float32](capacity=kit.n(m))
    for i in range(kit.n(m)):  # small-loop(a few numbers a column)
        words.append(p[unsafe_offset=i])
    return words^


def cx_ones(mut kit: LinKit, rows: Int, cols: Int) raises -> Int:
    """A matrix of ones, made on the kit's column: no row of it is written by the host of a GPU library."""
    if kit.resident:
        # (OP_COPYB answers its second operand, whatever the fresh words of the first are)
        var fresh = kit.device_output(rows, cols)
        return kit.ew(OP_COPYB, fresh, kit.constant(Float32(1.0)))
    return kit.constant(Float32(1.0), rows, cols)


# ---------------------------------------------------------------- least squares


struct CxBasis(Movable):
    """X = u diag(s) v' diag(length), u (n, k) with orthonormal columns."""
    var u: Int
    #: R^-1 = diag(1 / length) v diag(1 / s), (k, k)
    var back: Int
    #: 1 / s, a row
    var over: Int
    #: diag(1 / length) v
    var turn: Int

    def __init__(out self, u: Int, back: Int, over: Int, turn: Int):
        self.u = u
        self.back = back
        self.over = over
        self.turn = turn


def cx_basis[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, x: Int, who: String, what: String, mut held: List[Planar]) raises -> CxBasis:
    """Of x (n, k), k >= 1. A column that is 0, or that the others make up to float32's rounding, is refused."""
    var n = kit.r(x)
    var k = kit.c(x)
    if n < k:
        raise cx_refused(who, what + " has " + String(k) + " columns and only " + String(n) + " rows")
    var rank = 0
    var made = cx_factor[DEVICE](a, kit, x, rank, held)
    if rank < k:
        raise cx_refused(who, what + " has a column that is zero or that its other columns make up: " + String(rank) + " of "
            + String(k) + " columns are independent in float32")
    return made^


def cx_factor[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, x: Int, mut rank: Int, mut held: List[Planar]) raises -> CxBasis:
    """`cx_basis` of x (n, k), n >= k >= 1, and its rank in float32: below k what is answered is not read."""
    var n = kit.r(x)
    var k = kit.c(x)
    var length = kit.ew(OP_SQRT, kit._sum(kit.ew(OP_SQ, x), True))
    var even = kit.ew(OP_DIV, x, length)
    var s = 0
    var vh = KitPair(-1, -1)
    var u = ip_svd[DEVICE](a, kit, KitPair(even, -1), s, vh, held)
    var values = cx_words(kit, s)
    var least = Float64(values[0]) * Float64(GE_EPS) * Float64(max(n, k))
    rank = 0
    while rank < k and Float64(values[rank]) > least:  # small-loop(the singular values)
        rank += 1
    var one = kit.constant(Float32(1.0), 1, k)
    var over = kit.ew(OP_DIV, one, s)
    var v = mx_adjoint(kit, vh)
    var turn = kit.ew(OP_DIV, v.re, kit.reshape(length, k, 1))
    var back = kit.ew(OP_MUL, turn, over)
    return CxBasis(u.re, back, over, turn)


def cx_least_value[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, x: Int, mut held: List[Planar]) raises -> Float64:
    """The smallest singular value of x (n, k), n >= k >= 1."""
    var s = 0
    var vh = KitPair(-1, -1)
    _ = ip_svd[DEVICE](a, kit, KitPair(x, -1), s, vh, held)
    var values = cx_words(kit, s)
    return Float64(values[kit.c(x) - 1])


def cx_solved(mut kit: LinKit, lhs: Int, rhs: Int, who: String, what: String) raises -> Int:
    """lhs^-1 rhs of a small square matrix."""
    var singular = False
    var x = kit.gesv(lhs, rhs, singular)
    if singular:
        raise cx_refused(who, what)
    return x


def cx_outside(mut kit: LinKit, x: Int, u: Int) raises -> Int:
    """x less its part in the range of the orthonormal u, taken off twice (the second time what rounding left)."""
    var once = kit.ew(OP_SUB, x, kit.mm(u, kit.mm(u, x, ta=True)))
    return kit.ew(OP_SUB, once, kit.mm(u, kit.mm(u, once, ta=True)))


def cx_squares(mut kit: LinKit, x: Int) raises -> Int:
    """The sum of squares of each column, a row."""
    return kit._sum(kit.ew(OP_SQ, x), True)


def cx_spread(mut kit: LinKit, basis: Int, e: Int, by: Int) raises -> Int:
    """(basis o e) by: each row's part in each coefficient. e (n, 1)."""
    return kit.mm(kit.ew(OP_MUL, basis, e), by)


def cx_product(mut kit: LinKit, psi: Int, scale: Float64) raises -> Int:
    """scale psi' psi."""
    return kit.ew(OP_SCALE, kit.mm(psi, psi, ta=True), scalar=scale)


def cx_errors(mut kit: LinKit, cov: Int) raises -> Int:
    """The roots of the diagonal of a covariance (k, k), a row: standard errors."""
    var k = kit.r(cov)
    return kit.ew(OP_SQRT, kit.strided(cov, k, k + 1))


def cx_column(mut kit: LinKit, x: Int, j: Int) raises -> Int:
    return mx_cols(kit, KitPair(x, -1), j, j + 1).re


# ---------------------------------------------------------------- answers


def cx_field(a: MxIntPtr, mut kit: LinKit, var name: String, shape: List[Int], m: Int) raises:
    """The float32 field `name` of the matrix m's words, by rows; on the device where an array was lent there."""
    var made = StackOut(a, name^, shape, False)
    if linalg_fn_count(shape) > 0:
        made.put(kit, m, 0)
    made.end(a)


def cx_numbers(a: MxIntPtr, var name: String, shape: List[Int], values: List[Float64]) raises:
    """A host field of a few float64 numbers."""
    if len(values) == 0:
        linalg_fn_field(a, name^, FN_F64, shape, List[UInt8](length=8, fill=UInt8(0)))
        return
    var bytes = result_bytes(values.unsafe_ptr(), len(values))
    linalg_fn_field(a, name^, FN_F64, shape, bytes^)


def cx_number(a: MxIntPtr, var name: String, value: Float64) raises:
    cx_numbers(a, name^, List[Int](), [value])


def cx_wholes(a: MxIntPtr, var name: String, shape: List[Int], values: List[Int64]) raises:
    """A host field of a few whole numbers."""
    if len(values) == 0:
        linalg_fn_field(a, name^, FN_I64, shape, List[UInt8](length=8, fill=UInt8(0)))
        return
    var bytes = result_bytes(values.unsafe_ptr(), len(values))
    linalg_fn_field(a, name^, FN_I64, shape, bytes^)


def cx_whole(a: MxIntPtr, var name: String, value: Int) raises:
    cx_wholes(a, name^, List[Int](), [Int64(value)])


def cx_ratio(num: Float64, den: Float64) -> Float64:
    """num / den, NaN over a 0."""
    return num / den if den != 0.0 else nan64()


def cx_root(x: Float64) -> Float64:
    return dsqrt64(x) if x > 0.0 else 0.0


def cx_level(alpha: Float64, who: String) raises -> Float64:
    """alpha of an interval of probability 1 - alpha."""
    if not isfinite(alpha) or alpha <= 0.0 or alpha >= 1.0:
        raise cx_refused(who, "alpha must be between 0 and 1, got " + String(alpha))
    return alpha
