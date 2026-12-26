# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""LocallyLinearEmbedding(eigen_solver='arpack', max_iter=1), stage by stage, on the rows of the verify test
identity.params.lle-lanczos-tol (lane w937, 2026-12-26). That test's first fit (tol=0) was served where the arithmetic
says one round of 20 Lanczos steps cannot meet 1e-7; three lanes read both paths to the end and found no cause. Each
stage is a test of its own here, so one run says which one is wrong, with its numbers in the message and the log:

    test_csr_is_the_dense_rows     the sparse X as the core makes it dense (core/sparse_admit.mojo `sparse_densify`) is
                                   the rows themselves
    test_weights_and_factor        a middle row's neighbors and weights (the origin 1/5, the two beside it 2/5), F u = 0,
                                   and R^T R = F^T F for the triangular factor the solve starts from
    test_first_round_refuses       `lle_lanczos_run` on that F: refused at tol=0; printed: the least tol (a power of
                                   ten) one round is served at, which is the size of the round's residual, and 1 / the
                                   sum of the kept eigenvalues, the Ritz value
    test_fit_refuses               `lle_fit_run` whole, as the member calls it, on the dense rows
    test_member_fit_on_dense_rows_refuses, test_member_fit_on_csr_rows_refuses (lane w937a)
                                   the estimator made by name, its settings packed, fitted through the core's fit on the
                                   dense rows and on the CSR descriptor; a served fit says how many of the words it kept
                                   are not the rows'

The first four green and the dense member's fit served: the settings (eigen_solver, max_iter, tol) do not reach
decomposition/xdecomp_member.mojo `_fit_lle`. Only the CSR one served: the sparse X loses its values on the way (its
line says how many). All six green: what is wrong lies in the C entry or in the verify's own reading of the test.

THE ROWS: the origin and x_i = e_(i-1) + e_i / 2, i = 1 .. 60. By hand (the verify test's note): the inverse the
iteration runs on has eigenvalues near 25 (1 - 4 t^2), t = k pi / 61, 3 percent apart at the top. The Ritz value of any
round is at most the greatest of them, below 25.1, and the residual of 20 steps is of order 1e-3 of it or more.

FAIL-PROOF: `lz_top_cap` (x_decomp/lanczos_step.mojo) answering the most basis vectors whatever max_iter fails
test_first_round_refuses and the three fits. SERIAL: six small fits of 61 rows, milliseconds together."""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from checks.numerics import GLOBAL_NUMERIC_MODE
from checks.native_tests.parity_b_common import Kw, pb_new, pb_free, pb_attr, _fit_call_at
from core.c_array_block import C_SPARSE_CSR, c_sparse_words
from core.entry_table import EntryRef, entry_ref_call, entry_ref_word
from core.member_abi import MemberMatrix, MEMBER_OP_FIT
from core.member_csr_input import MEMBER_LAYOUT_SPARSE
from core.member_dtypes import MEMBER_F32, MEMBER_I32
from core.sparse_admit import sparse_densify, sparse_desc_read
from x_decomp.descriptor_host import x_decomp_host_v1
from x_decomp.descriptor_schema import XD_CAPABILITIES, XD_OPERATION_COUNT
from x_decomp.mani_decomp_run import LleFit, LlePlan, lle_fit_run, lle_lanczos_run, mani_knn
from x_decomp.mani_kit_run import MImage, MRun

comptime _N = 61
comptime _REFUSED = "did not converge"
comptime _FIT_REFUSED = "did not converge for 1 components of 61 samples within max_iter=1"


def _dense_rows() -> List[Float32]:
    var x = List[Float32](length=_N * _N, fill=Float32(0.0))
    for i in range(1, _N):  # small-loop(the test's rows)
        x[i * _N + i - 1] = Float32(1.0)
        x[i * _N + i] = Float32(0.5)
    return x^


def _host_image() raises -> MImage:
    var entry = EntryRef(x_decomp_host_v1, entry_ref_word(Int(GLOBAL_NUMERIC_MODE), 0, XD_OPERATION_COUNT))
    var capabilities = entry_ref_call(entry, XD_CAPABILITIES, List[Int](), List[Int](), List[Float64]())
    return MImage(entry, 1, capabilities, False, -1)


def _factor(mut run: MRun, k: Int, x: List[Float32], mut weights: Int, mut neighbors: Int) raises -> Int:
    """I - W of the rows, as `lle_fit_run` makes it for method='standard', n_neighbors=3, reg=1e-3."""
    var m = run.from_snapshot(k, Int(x.unsafe_ptr()), _N, _N, 2, "X")
    var knn = mani_knn(run, k, m, m, 3, True, 0, 2.0)
    neighbors = knn[0]
    weights = run.barycenter(k, m, m, neighbors, 1e-3)
    return run.graph_lle_iw(k, neighbors, weights, _N)


struct _Csr(Movable):
    """The rows as the verify test gives them: float32 values, int32 indices and row pointers, and their descriptor."""
    var data: List[Float32]
    var indices: List[Int32]
    var starts: List[Int32]
    var words: List[Int64]

    def __init__(out self):
        self.data = List[Float32]()
        self.indices = List[Int32]()
        self.starts = [Int32(0), Int32(0)]  # (the origin stores nothing)
        for i in range(1, _N):  # small-loop(the test's rows)
            self.data.append(Float32(1.0))
            self.data.append(Float32(0.5))
            self.indices.append(Int32(i - 1))
            self.indices.append(Int32(i))
            self.starts.append(Int32(2 * i))
        self.words = c_sparse_words(C_SPARSE_CSR, _N, _N, len(self.data), Int(self.data.unsafe_ptr()), MEMBER_F32,
                                    Int(self.indices.unsafe_ptr()), MEMBER_I32, Int(self.starts.unsafe_ptr()), MEMBER_I32)


def test_csr_is_the_dense_rows() raises:
    var x = _dense_rows()
    var csr = _Csr()
    var desc = sparse_desc_read(Int(csr.words.unsafe_ptr()), _N, _N, String("LocallyLinearEmbedding"))
    var held = List[Float32]()
    var view = sparse_densify(desc, String("LocallyLinearEmbedding"), held)
    _ = len(csr.words) + len(csr.data) + len(csr.indices) + len(csr.starts)  # read by address above (AGENTS.md part 6)
    require(view.rows == _N and view.cols == _N and len(held) == _N * _N, "the dense copy has another shape")
    for t in range(_N * _N):  # small-loop(the test's words)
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
        var said = String("row 30: neighbors")
        for a in range(3):  # small-loop(a row's neighbors)
            said += " " + String(run.at(neighbors, 90 + a)) + " (" + String(run.at(weights, 90 + a)) + ")"
        print("lle_lanczos_check:", said)
        require(run.at(neighbors, 90) == 0.0 and abs(run.at(weights, 90) - 0.2) < 0.01
                and abs(run.at(weights, 91) - 0.4) < 0.01 and abs(run.at(weights, 92) - 0.4) < 0.01, said)
        var sums = run.mm(k, f, run.fill(1.0, _N, 1), False, False)
        var r = run.tall_r(k, f)
        var gram_f = run.mm(k, f, f, True, False)
        var gram_r = run.mm(k, r, r, True, False)
        for i in range(_N):  # small-loop(the test's rows)
            require(abs(run.at(sums, i)) < 1e-5, "row " + String(i) + " of I - W sums to " + String(run.at(sums, i)))
        for t in range(_N * _N):  # small-loop(the test's words)
            require(abs(run.at(gram_f, t) - run.at(gram_r, t)) < 1e-4, "R^T R is " + String(run.at(gram_r, t))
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
        var tols: List[Float64] = [0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 1000.0]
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
        var said = ("one round is served from tol=" + String(least) + " on (the size of its residual), with the Ritz value "
                    + String(ritz))
        print("lle_lanczos_check:", said)
        require(least > 1e-5, said + ": 20 steps cannot reach that by hand")
        require(ritz > 0.25 and ritz < 25.1, said + ": outside the inverse's spectrum")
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
        var m = run.from_snapshot(k, Int(x.unsafe_ptr()), _N, _N, 2, "X")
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
            _fit_call_at(state, at, MEMBER_F32 if dense else MEMBER_LAYOUT_SPARSE, _N, _N, MemberMatrix(), 0,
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
