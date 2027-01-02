# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The small shared bodies of docs/plans/SCIENTIFIC_COMPOSITION.md part (e), called directly, against answers worked by hand
(lane w903, 2026-12-25, the audit of lane w886's folds: these had no test at their own door, so a caller's test passed over a
fault in them wherever its system was 1 x 1 or its matrix diagonal). One block below a test says how its numbers were worked.
Host only: a device column runs the same statements over the same words (core/d64_words.mojo)."""
from std.math import isinf, isnan
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from cholesky.chol_cell import (
    CholWords, chol_backward_d64, chol_factor64, chol_factor_d64, chol_forward_d64, chol_inverse64, chol_solve64,
)
from core.d64_math import choose_exact, dfactorial, dtau_b
from core.d64_words import D64_NAN, dv, dw
from core.special_d64 import sd_expit_core, sd_expm1_core, sd_log_choose
from core.special_scalar import special_expm1
from core.sym_jacobi64 import sym_jacobi64
from core.tails64 import softplus64
from signal.csp import csp_ged64_serial, csp_ged64_words
from survival.km_words import km_log_term


def _near(got: Float64, want: Float64, tolerance: Float64, what: String) raises:
    require(abs(got - want) <= tolerance, what + ": " + String(got) + ", not " + String(want))


def _words(mut w: List[UInt64]) -> CholWords:
    """The list's words as the bodies take them (a kernel's buffer has no origin to name): the pointer's origin is widened, no
    address is made a number, and every caller names the list again after its last call."""
    return w.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


# A = [[4, 2, 2], [2, 5, 3], [2, 3, 6]] = L L' with L = [[2, 0, 0], [1, 2, 0], [1, 1, 2]]: every pivot and quotient is a whole
# number, so nothing rounds. A (1, -1, 2) = (6, 3, 11), and L^-1 of that is (3, 0, 4). The determinant is (2 2 2)^2 = 64 and the
# cofactors give the inverse [[21, -6, -4], [-6, 20, -8], [-4, -8, 16]] / 64. [[1, 2], [2, 1]] has the second pivot 1 - 4 = -3.


def test_cholesky_words() raises:
    var a: List[Float64] = [4.0, 9.0, 9.0, 2.0, 5.0, 9.0, 2.0, 3.0, 6.0]  # (9: above the diagonal, not read)
    var lower: List[Float64] = [2.0, 0.0, 0.0, 1.0, 2.0, 0.0, 1.0, 1.0, 2.0]
    var b: List[Float64] = [6.0, 3.0, 11.0]
    var half: List[Float64] = [3.0, 0.0, 4.0]
    var x: List[Float64] = [1.0, -1.0, 2.0]
    # A from word 1, L from word 10, the right side two words apart from word 19, the answers from word 25
    var w = List[UInt64](length=28, fill=dw(7.0))
    for i in range(9):  # small-loop(the matrix)
        w[1 + i] = dw(a[i])
    for i in range(3):  # small-loop(the right side)
        w[19 + 2 * i] = dw(b[i])
    var p = _words(w)
    require(chol_factor_d64(p, 1, 10, 3) == 0, "the factor of a positive definite matrix")
    chol_forward_d64(p, 10, 3, p, 19, 2, 25, 1)
    for i in range(9):  # small-loop(the factor)
        _near(dv(w[10 + i]), lower[i], 0.0, "factor word " + String(i))
        _near(dv(w[1 + i]), a[i], 0.0, "the matrix, read alone, word " + String(i))
    for i in range(3):  # small-loop(the half solve)
        _near(dv(w[25 + i]), half[i], 0.0, "forward " + String(i))
    chol_backward_d64(p, 10, 3, p, 25, 1, 25, 1)
    for i in range(3):  # small-loop(the solution, in place)
        _near(dv(w[25 + i]), x[i], 0.0, "backward " + String(i))
    var two: List[Float64] = [1.0, 2.0, 2.0, 1.0]
    for i in range(4):  # small-loop(a matrix that is not positive definite)
        w[i] = dw(two[i])
    require(chol_factor_d64(p, 0, 0, 2) == 2, "an indefinite matrix names its second minor")
    w[0] = D64_NAN
    require(chol_factor_d64(p, 0, 0, 2) == 1, "a pivot that is no number names its minor")
    _ = len(w)


def test_cholesky_list() raises:
    # the same matrix in rows of four numbers, the fourth another's
    var a: List[Float64] = [4.0, 9.0, 9.0, 8.0, 2.0, 5.0, 9.0, 8.0, 2.0, 3.0, 6.0, 8.0]
    require(chol_factor64(a, 3, 4) == 0, "the factor of a positive definite matrix")
    var lower: List[Float64] = [2.0, 9.0, 9.0, 8.0, 1.0, 2.0, 9.0, 8.0, 1.0, 1.0, 2.0, 8.0]
    for i in range(12):  # small-loop(the factor, and what is not its)
        _near(a[i], lower[i], 0.0, "factor number " + String(i))
    var b: List[Float64] = [6.0, 3.0, 11.0]
    chol_solve64(a, 3, 4, b)
    var x: List[Float64] = [1.0, -1.0, 2.0]
    for i in range(3):  # small-loop(the solution)
        _near(b[i], x[i], 0.0, "solution " + String(i))
    var square: List[Float64] = [2.0, 0.0, 0.0, 1.0, 2.0, 0.0, 1.0, 1.0, 2.0]
    var inverse = chol_inverse64(square, 3)
    var wanted: List[Float64] = [21.0, -6.0, -4.0, -6.0, 20.0, -8.0, -4.0, -8.0, 16.0]
    for i in range(9):  # small-loop(the inverse)
        _near(inverse[i], wanted[i] / 64.0, 0.0, "inverse " + String(i))
    # 2 I + J, every number of J 1, has the inverse (I - J / 5) / 2: 0.4 and -0.1, one word on both sides of the diagonal
    var heavy: List[Float64] = [3.0, 1.0, 1.0, 1.0, 3.0, 1.0, 1.0, 1.0, 3.0]
    require(chol_factor64(heavy, 3, 3) == 0, "the factor of 2 I + J")
    var mirrored = chol_inverse64(heavy, 3)
    for i in range(3):  # small-loop(the inverse's rows)
        for j in range(3):  # small-loop(the inverse's columns)
            _near(mirrored[i * 3 + j], 0.4 if i == j else -0.1, 1e-15,"rounded inverse")
            require(mirrored[i * 3 + j] == mirrored[j * 3 + i], "the inverse is symmetric word for word")
    var two: List[Float64] = [1.0, 2.0, 2.0, 1.0]
    require(chol_factor64(two, 2, 2) == 2, "an indefinite matrix names its second minor")


def test_symmetric_jacobi() raises:
    # [[2, 2], [2, -1]]: trace 1 and determinant -6, so 3 and -2, with the vectors (2, 1) and (-1, 2) over the root of 5. The
    # rotation's theta is (-1 - 2) / 4 = -3/4, the sign that turns t: t = -1/2 leaves 2 + 1 = 3 first
    var a: List[Float64] = [2.0, 2.0, 2.0, -1.0]
    var v: List[Float64] = [1.0, 0.0, 0.0, 1.0]
    sym_jacobi64(a, 2, v, 30, 1e-300)
    var values: List[Float64] = [3.0, 0.0, 0.0, -2.0]
    var vectors: List[Float64] = [0.8944271909999159, -0.4472135954999579, 0.4472135954999579, 0.8944271909999159]
    for i in range(4):  # small-loop(two values and two vectors)
        _near(a[i], values[i], 4e-15,"eigenvalue word " + String(i))
        _near(v[i], vectors[i], 1e-15, "eigenvector word " + String(i))


def test_two_class_decomposition() raises:
    # CSP in float64 (signal/csp.mojo). Two channels a, b with class variances (4, 1) and (1, 9), seen as a + b and a - b: the
    # sums over four times are [[20, 12], [12, 20]] and [[40, -32], [-32, 40]]. A change of channels leaves the first class's
    # shares: 1 / (1 + 9) and 4 / (4 + 1). The patterns are the filters' inverse. (The fit itself takes this path only where
    # the float32 one refuses, so identity.judged.csp does not reach it.)
    var g: List[UInt64] = [
        dw(20.0), dw(12.0), dw(12.0), dw(20.0), dw(40.0), dw(-32.0), dw(-32.0), dw(40.0),
    ]
    var codes: List[Int32] = [0, 1]
    var w = List[UInt64](length=csp_ged64_words(2), fill=0)
    var f = List[Float32](length=10, fill=Float32(0))
    var info = csp_ged64_serial(_words(g), codes.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), _words(w),
                                f.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), 2, 2, 4, False, False, 0, 2, 6)
    require(info == 0, "the decomposition answers " + String(info))
    _near(Float64(f[0]), 0.1, 1e-7, "the lesser share")
    _near(Float64(f[1]), 0.8, 1e-7, "the greater share")
    for i in range(2):  # small-loop(the patterns' rows)
        for j in range(2):  # small-loop(the filters' columns)
            var dot = Float64(f[6 + 2 * i]) * Float64(f[2 + j]) + Float64(f[7 + 2 * i]) * Float64(f[4 + j])
            _near(dot, 1.0 if i == j else 0.0, 1e-6, "pattern " + String(i) + " on filter " + String(j))
    _ = len(g)
    _ = len(codes)
    _ = len(w)


def test_counts() raises:
    require(choose_exact(10, 3) == 120 and choose_exact(10, 7) == 120, "10 over 3 and over 7 are 120")
    require(choose_exact(5, 0) == 1 and choose_exact(5, 5) == 1, "5 over 0 and over 5 are 1")
    require(choose_exact(30, 15) == 155117520, "30 over 15 is 155117520")
    _near(dv(dfactorial(0)), 1.0, 0.0, "0!")
    _near(dv(dfactorial(10)), 3628800.0, 0.0, "10!")
    _near(dv(sd_log_choose(dw(7.0), dw(3.0))), 3.5553480614894135, 2e-14, "log of 7 over 3 = log 35")
    var above = dv(sd_log_choose(dw(2.0), dw(3.0)))
    require(isinf(above) and above < 0.0, "log of 2 over 3 = log 0")
    # five pairs in order, none against it, one tied in y, of six: 5 / sqrt(6 5)
    _near(dv(dtau_b(5, 6, 5)), 0.9128709291752769, 1e-15,"tau-b of 5 of 6 and 5 pairs")


def test_exponentials() raises:
    _near(Float64(special_expm1(Float32(1.0))), 1.718281828459045, 3e-7, "e - 1")
    _near(Float64(special_expm1(Float32(0.001))), 0.0010005002142, 2e-10, "expm1 of the float32 next to 0.001")
    _near(Float64(special_expm1(Float32(-200.0))), -1.0, 0.0, "expm1 far below 0")
    _near(Float64(special_expm1(Float32(88.0))), 1.6516362549940018e38, 1.7e32, "e^88 - 1, where (u - 1) x is past float32")
    _near(softplus64(0.0), 0.6931471805599453, 2e-16, "log 2")
    _near(softplus64(2.0), 2.1269280110429727, 1e-15, "log(1 + e^2)")
    _near(softplus64(-40.0), 4.248354255291589e-18, 1e-32, "e^-40 less a square")
    require(isnan(softplus64(dv(D64_NAN))), "softplus of no number")
    _near(dv(sd_expit_core(dw(1.0986122886681098))), 0.75, 4e-16, "the logistic of log 3 is 3 / 4")
    _near(dv(sd_expm1_core(dw(0.6931471805599453))), 1.0, 1e-15, "expm1 of log 2")
    _near(dv(sd_expm1_core(dw(1e-10))), 1.00000000005e-10, 1e-25, "expm1 near 0: x + x^2 / 2")


def test_kaplan_meier_step() raises:
    var emptied = False
    _near(dv(km_log_term(dw(4.0), dw(1.0), emptied)), -0.2876820724517809, 1e-15,"log(3 / 4)")
    require(not emptied, "three are left of four")
    _near(dv(km_log_term(dw(0.0), dw(1.0), emptied)), 0.0, 0.0, "nobody at risk")
    require(not emptied, "nobody at risk empties nothing")
    _near(dv(km_log_term(dw(2.0), dw(2.0), emptied)), 0.0, 0.0, "the last two")
    require(emptied, "two deaths of two empty the risk set")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
