# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""LocallyLinearEmbedding(eigen_solver='arpack', max_iter=1), stage by stage, on the rows of the verify test
identity.params.lle-lanczos-tol (lane w937, 2026-12-26; the rows and the solver's own stage by lane w940).

WHAT THE FIRST RUN DECIDED (CPU job nvc-cpuchk-20261226T202035Z, the rows then a chain: the origin and
x_i = e_(i-1) + e_i / 2, i = 1 .. 60). The sparse rows, the weights (1/5, 2/5, 2/5) and the factor were right; one round
at tol=0 was served, with the Ritz value 23.5749. That is the chain's top eigenvalue (mode 2 of
(0.2013 + 0.7987 (1 - cos t))^-2 on about 59 links: 23.6; the constant vector, M's null one, takes mode 1's place), and
the reading taken is that the round met 1e-7: the test's arithmetic was wrong, not the solver. It took the inverse's
eigenvalues as crowded evenly, 3 percent apart, where they are GRADED: ten of the sixty lie above 10 and forty below 2.5,
and one round's residual there is estimated at some 5e-8 of the Ritz value (lane w940a; an estimate on both sides of
which 1e-7 can fall, so no test asks for that outcome). The stopping test is |beta_20 s_20| <= tol x the largest Ritz
value, tol at least 1e-7, line for line KernelPCA's (x_decomp/kpca_owner.mojo `_lanczos_top`), whose twin test of an
evenly crowded kernel was refused in the same job. ARPACK's test is the same with float64's machine precision for tol=0
(dsaupd: BOUNDS(I) <= TOL |RITZ(I)|, https://github.com/opencollab/arpack-ng/blob/3.9.1/SRC/dsaupd.f), and
scikit-learn 1.9.1's null_space hands it tol and max_iter as they are (sklearn/manifold/_locally_linear.py): a round that
converged is served there too. So the rows changed, not the solver, and the solver's claim is measured on three diagonal
matrices, two of them with an outcome known by hand.

THE ROWS NOW: 41 rows of 40 columns, the origin and a ring, x_i = e_(i-1) + e_(i mod 40) / 8, i = 1 .. 40. By hand:
|x_i|^2 = s = 65/64, x_i x_(i+1) = 1/8 (the ring closes: x_40 x_1 = 1/8) and every other product is 0, so x_i's three
neighbors are the origin (65/64) and the two beside it (57/32; all others 65/32), with no tie. With p = (1/8) / s = 8/65
the local system has the weights (1 - 2 p, p, p) = (0.7538, 0.1231, 0.1231); with reg=1e-3 (r = reg (5 - 4 p) added to
its diagonal) beta = (p + r) / (1 + 4 r - 4 p r + r^2 - 2 p^2), alpha = (1 - 2 (1 - p) beta) / (1 + r): (0.74824,
0.12588, 0.12588). Every ring row is the same, so I - W acts on the ring's modes as 1 - 0.251764 cos t, t = 2 pi k / 40:
M's eigenvalues there are its squares, in pairs, from 0.56450 (k = 1) to 1.56691 (k = 20), and the origin's column gives
41 x 0.74824^2 = 22.95. The origin's own row f (neighbors 1, 2, 3: the lowest of the 40 at 65/64; weights 0.3496, 0.3007,
0.3496) adds f f^T, which only raises eigenvalues, each at most to the next one: one of each pair stays where it was and
the largest becomes 24.0. So the inverse's top eigenvalue is 1 / 0.56450 = 1.77147 exactly; the next are 1.7547 (the
raised one of the first pair: 1 + sum c_k / (mu_k^2 - x) = 0), 1.7288, 1.6962, 1.6620, 1.6159 and so on down to 0.63,
with one at 0.042 and the null vector's 0. THE FIRST ROUND'S RESIDUAL FROM BELOW: its Ritz vector is p(B) q with p of
degree 19, so for any 20 of the other eigenvalues x_i, p(top) = sum L_i p(x_i) (Lagrange), and with a start vector of
equal parts residual >= 1 / sqrt(sum (L_i / (top - x_i))^2). With 1.7547, 1.7288, 1.6962, 1.6620, 1.6159, 1.5207, 1.4176,
1.3127, 1.2129, 1.1223, 1.0455, 0.9825, 0.9212, 0.8603, 0.8054, 0.7588, 0.6902, 0.6414, 0.042 and 0 that root is 408:
2.4e-3, which is 1.4e-3 of the Ritz value, 14,000 times what tol=0 asks and 140 times 1e-5. (The start vector is a fixed
random one: its parts move the figure by a small factor.)

Each stage is a test of its own, so one run says which one is wrong, with its numbers in the message and the log:

    test_even_spectrum_refuses_and_the_claim_is_true, test_separated_spectrum_is_served_at_zero,
    test_graded_spectrum_claim_is_true
                                   `mani_lanczos_top` itself on a DIAGONAL matrix, whose eigenpairs are known: one round
                                   (max_iter=1) at tol=0 and at tol=1. A served pair's residual |(d - theta) v|, taken
                                   here from the diagonal, is within what the solver claimed (tol, at least 1e-7, of the
                                   Ritz value; 1e-5 of slack for float32). The even one (1 + i / 40, i = 0 .. 40) is
                                   refused at tol=0: with a start of equal parts the part of the Ritz vector off the top
                                   one is at least sqrt(C(80, 20) / C(80, 40)) = 5.7e-3 (the discrete Chebyshev
                                   polynomials' sum), its residual at least 1/40 of that, 7e-5 of the Ritz value: 700
                                   times the 1e-7. The separated one (2, and i / 39, i = 0 .. 39) is served at tol=0:
                                   T_19(3) = 1.7e14, so the residual is float32's rounding of beta_20 s_20, about
                                   0.25 x 6e-8, under a tenth of the 2e-7 allowed. The graded one is like the old chain's: 0
                                   and (0.2 + 0.8 (1 - cos(i pi / 61)))^-2 from i = 2; its line says whether one round meets
                                   tol=0 and the residual measured: with "served from tol=0.0" and a residual of 1e-6 or
                                   less, the solver was right to serve the old rows
    test_csr_is_the_dense_rows     the sparse X as the core makes it dense (core/sparse_admit.mojo `sparse_densify`) is
                                   the rows themselves
    test_weights_and_factor        a ring row's neighbors and weights (the origin 0.7482, the two beside it 0.1259),
                                   F u = 0, and R^T R = F^T F for the triangular factor the solve starts from
    test_first_round_refuses       `lle_lanczos_run` on that F with max_iter=1: refused at tol=0 and at 1e-5, served at
                                   1000; printed: the least of the three served and its Ritz value
    test_whole_basis_is_exact      the same with no max_iter: the basis grows to all 41 vectors, which is exact, and
                                   the reconstruction error is M's least eigenvalue past the null one, 0.56450 by hand
    test_fit_refuses               `lle_fit_run` whole, as the member calls it, on the dense rows
    test_member_fit_on_dense_rows_refuses, test_member_fit_on_csr_rows_refuses (lane w937a)
                                   the estimator made by name, its settings packed, fitted through the core's fit on the
                                   dense rows and on the CSR descriptor; a served fit says how many of the words it kept
                                   are not the rows'

A diagonal test red: the solver's stopping test is wrong (x_decomp/mani_decomp_run.mojo `mani_lanczos_top`). They
green and test_first_round_refuses red: the matrix `lle_lanczos_run` builds is not M's inverse on these rows. The first
seven green and the dense member's fit served: the settings (eigen_solver, max_iter, tol) do not reach
decomposition/xdecomp_member.mojo `_fit_lle`. Only the CSR one served: the sparse X loses its values on the way (its
line says how many). All green: what is wrong lies in the C entry or in the verify's own reading of the test.

FAIL-PROOF: `lz_top_cap` (x_decomp/lanczos_step.mojo) answering the most basis vectors whatever max_iter
(x_decomp/sabotage/w845_lanczos_max_iter.patch) fails the even diagonal test, test_first_round_refuses and the three
fits. SERIAL: about a dozen small solves of 41 and 60 rows, milliseconds each. TestSuite prints MILLISECONDS: the first
run's "FAIL [ 58.364 ]" on 61 rows was 58 ms (its six tests 202 ms, the whole process under a second)."""
from std.math import cos, sqrt
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from checks.numerics import GLOBAL_NUMERIC_MODE
from checks.native_tests.parity_b_common import Kw, pb_new, pb_free, pb_attr, _fit_call_at
from core.c_array_block import C_SPARSE_CSR, c_sparse_words
from core.entry_table import EntryRef, entry_ref_call, entry_ref_word
from core.abi.abi_core import MemberMatrix, MEMBER_OP_FIT
from core.member_csr_input import MEMBER_LAYOUT_SPARSE
from core.member_dtypes import MEMBER_F32, MEMBER_I32
from core.sparse_admit import sparse_densify, sparse_desc_read
from x_decomp.descriptor_host import x_decomp_host_v1
from x_decomp.descriptor_schema import XD_CAPABILITIES, XD_OPERATION_COUNT
from x_decomp.mani_decomp_run import LleFit, LlePlan, lle_fit_run, lle_lanczos_run, mani_knn, mani_lanczos_top
from x_decomp.mani_kit_run import MImage, MRun

comptime _N = 41  # rows: the origin and the ring
comptime _D = 40  # columns, and the ring's length
comptime _SIDE = 0.125  # x_i's second word
comptime _HUB = 0.74824  # by hand (module docstring): the origin's weight in a ring row
comptime _BESIDE = 0.12588  # and each ring neighbor's
comptime _LEAST = 0.56450  # (1 - 2 x 0.125882 cos(2 pi / 40))^2: M's least eigenvalue past the null one
comptime _REFUSED = "did not converge"
comptime _FIT_REFUSED = "did not converge for 1 components of 41 samples within max_iter=1"
comptime _PI = 3.141592653589793
#: what a served pair's measured residual may exceed the solver's claim by: float32's rounding of the vector
comptime _CLAIM_SLACK = 1e-5
#: x_decomp/lanczos_step.mojo LZ_TOP_TOL: what tol=0 asks
comptime _TOL_FLOOR = 1e-7


def _dense_rows() -> List[Float32]:
    var x = List[Float32](length=_N * _D, fill=Float32(0.0))
    for i in range(1, _N):  # small-loop(the test's rows)
        x[i * _D + i - 1] = Float32(1.0)
        x[i * _D + i % _D] = Float32(_SIDE)
    return x^


def _host_image() raises -> MImage:
    var entry = EntryRef(x_decomp_host_v1, entry_ref_word(Int(GLOBAL_NUMERIC_MODE), 0, XD_OPERATION_COUNT))
    var capabilities = entry_ref_call(entry, XD_CAPABILITIES, List[Int](), List[Int](), List[Float64]())
    return MImage(entry, 1, capabilities, False, -1)


def _factor(mut run: MRun, k: Int, x: List[Float32], mut weights: Int, mut neighbors: Int) raises -> Int:
    """I - W of the rows, as `lle_fit_run` makes it for method='standard', n_neighbors=3, reg=1e-3."""
    var m = run.from_snapshot(k, Int(x.unsafe_ptr()), _N, _D, 2, "X")
    var knn = mani_knn(run, k, m, m, 3, True, 0, 2.0)
    neighbors = knn[0]
    weights = run.barycenter(k, m, m, neighbors, 1e-3)
    return run.graph_lle_iw(k, neighbors, weights, _N)


struct _Csr(Movable):
    """The rows as the verify test gives them: float32 values, int32 indices (ascending in each row) and row pointers,
    and their descriptor."""
    var data: List[Float32]
    var indices: List[Int32]
    var starts: List[Int32]
    var words: List[Int64]

    def __init__(out self):
        self.data = List[Float32]()
        self.indices = List[Int32]()
        self.starts = [Int32(0), Int32(0)]  # (the origin stores nothing)
        for i in range(1, _N):  # small-loop(the test's rows)
            if i < _D:
                self.data.append(Float32(1.0))
                self.data.append(Float32(_SIDE))
                self.indices.append(Int32(i - 1))
                self.indices.append(Int32(i))
            else:  # the row that closes the ring: its second word is column 0
                self.data.append(Float32(_SIDE))
                self.data.append(Float32(1.0))
                self.indices.append(Int32(0))
                self.indices.append(Int32(i - 1))
            self.starts.append(Int32(2 * i))
        self.words = c_sparse_words(C_SPARSE_CSR, _N, _D, len(self.data), Int(self.data.unsafe_ptr()), MEMBER_F32,
                                    Int(self.indices.unsafe_ptr()), MEMBER_I32, Int(self.starts.unsafe_ptr()), MEMBER_I32)


def _diagonal_round(name: String, d: List[Float64]) raises -> Float64:
    """One round (max_iter=1) of `mani_lanczos_top` for the top pair of diag(d) at tol=0, then at tol=1: the least of
    the two it is served at (-1: neither). A served pair's residual is measured from the diagonal itself and required
    within the solver's claim. Prints the tolerance, the Ritz value and the measured residual over it."""
    var n = len(d)
    var tols: List[Float64] = [0.0, 1.0]
    var least = -1.0
    var theta = 0.0
    var measured = 0.0
    var run = MRun()
    try:
        var k = run.image(_host_image())
        var a = run.zeros(n, n)
        var words = run.ptr(a)
        for i in range(n):  # small-loop(the diagonal)
            words[i * n + i] = Float32(d[i])
        for t in range(len(tols)):  # small-loop(the two tolerances, to the first that is met)
            var got = mani_lanczos_top(run, k, a, 1, tols[t], 1)
            if not got[0]:
                continue
            least = tols[t]
            theta = run.at(got[1], 0)
            var total = 0.0
            var size = 0.0
            for i in range(n):  # small-loop(the pair's words)
                var v = run.at(got[2], i)
                var r = (Float64(Float32(d[i])) - theta) * v
                total += r * r
                size += v * v
            require(size > 0.98 and size < 1.02, name + ": the served vector has squared length " + String(size))
            measured = sqrt(total) / theta
            break
    finally:
        run.close()
    var said = (name + ": one round is served from tol=" + String(least) + ", Ritz value " + String(theta)
                + ", residual measured " + String(measured) + " of it")
    print("lle_lanczos_check:", said)
    require(least >= 0.0, said + ": tol=1 is met once the Ritz value is half the top eigenvalue (the residual's square is "
            + "at most (the top eigenvalue - the Ritz value) times the Ritz value)")
    var claim = least
    if claim < _TOL_FLOOR:
        claim = _TOL_FLOOR
    require(measured <= claim + _CLAIM_SLACK, said + ": the solver stopped on a residual it did not have")
    return least


def test_even_spectrum_refuses_and_the_claim_is_true() raises:
    var d = List[Float64]()
    for i in range(_N):  # small-loop(the diagonal)
        d.append(1.0 + Float64(i) / Float64(_N - 1))
    var least = _diagonal_round(String("the even spectrum 1 .. 2"), d)
    require(least > _CLAIM_SLACK, "the even spectrum 1 .. 2: 20 steps met tol=0, which by hand they cannot")


def test_separated_spectrum_is_served_at_zero() raises:
    var d = List[Float64]()
    d.append(2.0)
    for i in range(_N - 1):  # small-loop(the diagonal)
        d.append(Float64(i) / Float64(_N - 2))
    var least = _diagonal_round(String("the separated spectrum 2, 0 .. 1"), d)
    require(least == 0.0, "the separated spectrum 2, 0 .. 1: a round that converged was refused at tol=0")


def test_graded_spectrum_claim_is_true() raises:
    var d = List[Float64]()
    d.append(0.0)
    for i in range(2, 61):  # small-loop(the diagonal; the chain's mode 1 is not there: module docstring)
        var mu = 0.2 + 0.8 * (1.0 - cos(Float64(i) * _PI / 61.0))
        d.append(1.0 / (mu * mu))
    _ = _diagonal_round(String("the graded spectrum of the chain's inverse"), d)


def test_csr_is_the_dense_rows() raises:
    var x = _dense_rows()
    var csr = _Csr()
    var desc = sparse_desc_read(Int(csr.words.unsafe_ptr()), _N, _D, String("LocallyLinearEmbedding"))
    var held = List[Float32]()
    var view = sparse_densify(desc, String("LocallyLinearEmbedding"), held)
    _ = len(csr.words) + len(csr.data) + len(csr.indices) + len(csr.starts)  # read by address above (AGENTS.md part 6)
    require(view.rows == _N and view.cols == _D and len(held) == _N * _D, "the dense copy has another shape")
    for t in range(_N * _D):  # small-loop(the test's words)
        require(held[t] == x[t], "the dense copy holds " + String(held[t]) + " at word " + String(t) + ", the rows "
                + String(x[t]))


def test_weights_and_factor() raises:
    var x = _dense_rows()
    var run = MRun()
    try:
        var k = run.image(_host_image())
        var weights = -1
        var neighbors = -1
        var f = _factor(run, k, x, weights, neighbors)
        _ = len(x)
        var said = String("row 20: neighbors")
        for a in range(3):  # small-loop(a row's neighbors)
            said += " " + String(run.at(neighbors, 60 + a)) + " (" + String(run.at(weights, 60 + a)) + ")"
        print("lle_lanczos_check:", said)
        require(run.at(neighbors, 60) == 0.0 and abs(run.at(weights, 60) - _HUB) < 0.002
                and abs(run.at(weights, 61) - _BESIDE) < 0.002 and abs(run.at(weights, 62) - _BESIDE) < 0.002, said)
        var sums = run.mm(k, f, run.fill(1.0, _N, 1), False, False)
        var r = run.tall_r(k, f)
        var gram_f = run.mm(k, f, f, True, False)
        var gram_r = run.mm(k, r, r, True, False)
        for i in range(_N):  # small-loop(the test's rows)
            require(abs(run.at(sums, i)) < 1e-5, "row " + String(i) + " of I - W sums to " + String(run.at(sums, i)))
        # (word 0 is 1 + 40 x 0.74824^2 = 23.4: float32's rounding of the factor is some 1e-5 there)
        for t in range(_N * _N):  # small-loop(the test's words)
            require(abs(run.at(gram_f, t) - run.at(gram_r, t)) < 1e-3, "R^T R is " + String(run.at(gram_r, t))
                    + " at word " + String(t) + ", F^T F " + String(run.at(gram_f, t)))
    finally:
        run.close()


def test_first_round_refuses() raises:
    var x = _dense_rows()
    var run = MRun()
    try:
        var k = run.image(_host_image())
        var weights = -1
        var neighbors = -1
        var f = _factor(run, k, x, weights, neighbors)
        _ = len(x)
        var tols: List[Float64] = [0.0, 1e-5, 1000.0]
        var least = -1.0
        var ritz = 0.0
        for t in range(len(tols)):  # small-loop(the tolerances, ascending, to the first that is met)
            var fit = LleFit()
            try:
                lle_lanczos_run(run, k, f, 1, tols[t], 1, fit)
            except error:
                require(String(error).find(_REFUSED) >= 0, "tol=" + String(tols[t]) + " refused in other words: "
                        + String(error))
                continue
            least = tols[t]
            ritz = 1.0 / fit.reconstruction_error
            break
        var said = ("one round is served from tol=" + String(least) + " on, with the Ritz value " + String(ritz))
        print("lle_lanczos_check:", said)
        require(least < 0.0 or least > 1e-5, said + ": 20 steps cannot reach that by hand")
        require(least > 0.0, said + ": tol=1000 is met by every residual (at most 0.9 where the Ritz value is above "
                + "1)")
        # at most the inverse's top eigenvalue 1 / 0.56450 = 1.7715. Above 1: T_19 stretched over [0, 1.7288] is 190 at
        # the top, so the Ritz value is at least 1.7715 (1 - (t / 190)^2), t the start vector's part off the top one
        # over its part on it (about 6 for 41 equal parts; 125 would still do)
        require(ritz > 1.0 and ritz < 1.78, said + ": not the inverse's top eigenvalue, 1.77 by hand")
    finally:
        run.close()


def test_whole_basis_is_exact() raises:
    var x = _dense_rows()
    var run = MRun()
    try:
        var k = run.image(_host_image())
        var weights = -1
        var neighbors = -1
        var f = _factor(run, k, x, weights, neighbors)
        _ = len(x)
        var fit = LleFit()
        lle_lanczos_run(run, k, f, 1, 0.0, 0, fit)
        var said = String("no max_iter, tol=0: the reconstruction error is ") + String(fit.reconstruction_error)
        print("lle_lanczos_check:", said)
        require(abs(fit.reconstruction_error - _LEAST) < 1e-3, said + ", by hand " + String(Float64(_LEAST)))
    finally:
        run.close()


def test_fit_refuses() raises:
    var x = _dense_rows()
    var plan = LlePlan()
    plan.nn = 3
    plan.nc = 1
    plan.auto_solver = False
    plan.arpack = True
    plan.max_iter = 1
    plan.eig_tol = 0.0
    var words = String("")
    var run = MRun()
    try:
        var k = run.image(_host_image())
        var m = run.from_snapshot(k, Int(x.unsafe_ptr()), _N, _D, 2, "X")
        try:
            var fit = lle_fit_run(run, k, k, m, plan)
            print("lle_lanczos_check: the whole fit is served, reconstruction error", fit.reconstruction_error)
        except error:
            words = String(error)
        _ = len(x)
    finally:
        run.close()
    require(words.find(_FIT_REFUSED) >= 0,
            "tol=0, max_iter=1 on the dense rows: " + (words if words.byte_length() > 0 else String("served")))


def _member_fit(name: String, dense: Bool) raises:
    """The estimator made by name with the verify test's settings and fitted through core/member_state_ops.mojo
    `member_state_fit`, on the dense rows or on their CSR descriptor (int32 indices and pointers, as the test gives them):
    refused in the solver's words. A served fit says how many words of its kept rows (`fit_X_`) are not the caller's."""
    var x = _dense_rows()
    var csr = _Csr()
    var kw = Kw()
    kw.put_int(String("n_neighbors"), 3)
    kw.put_int(String("n_components"), 1)
    kw.put_text(String("eigen_solver"), String("arpack"))
    kw.put_int(String("max_iter"), 1)
    kw.put_float(String("tol"), 0.0)
    var state = pb_new(String("LocallyLinearEmbedding"), kw)
    try:
        var at = Int(x.unsafe_ptr()) if dense else Int(csr.words.unsafe_ptr())
        var said = String("")
        try:
            _fit_call_at(state, at, MEMBER_F32 if dense else MEMBER_LAYOUT_SPARSE, _N, _D, MemberMatrix(), 0,
                         MemberMatrix(), MEMBER_OP_FIT, Kw())
        except error:
            said = String(error)
        _ = len(csr.words) + len(csr.data) + len(csr.indices) + len(csr.starts)  # read by the fit (AGENTS.md part 6)
        if said.byte_length() == 0:
            var kept = pb_attr(state, String("fit_X_"))
            var other = 0
            for t in range(len(kept)):  # small-loop(the test's words)
                if t >= len(x) or kept[t] != Float64(x[t]):
                    other += 1
            var error_ = pb_attr(state, String("reconstruction_error_"))
            said = ("served: " + String(other) + " of the " + String(len(kept)) + " words the fit kept are not the rows', "
                    + "reconstruction error " + String(error_[0]))
        _ = len(x)
        print("lle_lanczos_check:", name + ":", said)
        require(said.find(_FIT_REFUSED) >= 0, name + ": " + said)
    finally:
        pb_free(state)


def test_member_fit_on_dense_rows_refuses() raises:
    _member_fit(String("the estimator's fit on the dense rows"), True)


def test_member_fit_on_csr_rows_refuses() raises:
    _member_fit(String("the estimator's fit on the CSR rows"), False)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
