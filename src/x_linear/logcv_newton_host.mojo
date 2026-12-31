# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
# SHIPS: compiled into a CPU host binding; product, not only a check.
"""LogisticRegressionCV's solver='newton-cg', 'newton-cholesky', 'sag' and 'saga' on the host column: each fit of a fold and
a C is LogisticRegression's own solver of that name (glm/host/qn_oracle.mojo `host_qn_fit`) over the fold's training rows,
in their order, so it is that estimator's fit of those rows (an epoch of 'sag' is one step a training row). The rows are
taken out of X once a fold, for all its Cs; the final fit reads X itself. The objective is LogisticRegression's,
C sum w_i loss_i + (1 - ratio) |w|^2 / 2 + ratio |w|_1: the L-BFGS path's, whose minimizer does not depend on what it is
divided by. The device column is x_linear/logcv_newton.mojo. No GPU import."""
from std.memory import ArcPointer

from glm.host.qn_oracle import host_qn_fit
from glm.host.qn_sparse_host import HostQnX
from glm.impl.linear_model.qn import QN_LOSS_LOGISTIC, QN_LOSS_SOFTMAX
from x_decomp.ops import FP, IP, copy, ld, ldi, st
from x_linear.cv_roles import cv_train
from x_linear.logcv import LCV_ROLES_AFTER
from x_linear.ops_host import par_rows

#: the solver's own settings, LogisticRegression's (glm/logistic_member.mojo): the L-BFGS memory, which Newton's method
#: does not read, and the line search's most trials
comptime LCV_NEWTON_MEMORY = 5
comptime LCV_NEWTON_TRIALS = 50


struct LcvNewtonHost(Movable):
    """The rows of the current fold's fits, and the fit's solver word."""

    var x: ArcPointer[HostQnX]
    #: the rows' labels, and their weights (empty without sample or class weights)
    var labels: List[Float32]
    var weights: List[Float32]
    var solver: Int

    def __init__(out self, x: FP, d: Int, solver: Int) raises:
        self.x = ArcPointer[HostQnX](HostQnX(Int(x), 0, d, False))
        self.labels = List[Float32]()
        self.weights = List[Float32]()
        self.solver = solver

    def keep(mut self, x: FP, y: FP, n: Int, d: Int, fold: Int, sw: Bool) raises:
        """The training rows of `fold` (-1: every row) for the fits that follow. Once a fold."""
        self.labels = List[Float32](capacity=n)
        self.weights = List[Float32](capacity=n if sw else 0)
        var picked = List[Int32](capacity=n)
        for i in range(n):  # (a list in order: each entry's place is the count before it)
            if cv_train(y.unsafe_offset(n), i, fold, LCV_ROLES_AFTER):
                picked.append(Int32(i))
                self.labels.append(ld(y, i))
                if sw:
                    self.weights.append(ld(y, 2 * n + i))
        var rows = len(picked)
        if rows == n:
            self.x = ArcPointer[HostQnX](HostQnX(Int(x), n, d, False))
            return
        var words = List[Float32](length=rows * d, fill=Float32(0))
        var dst = FP(unsafe_from_address=Int(words.unsafe_ptr()))
        var ix = IP(unsafe_from_address=Int(picked.unsafe_ptr()))

        def take(lo: Int, hi: Int) {imm x, imm ix, imm dst, imm d}:
            for a in range(lo, hi):
                copy(dst, a * d, x, ldi(ix, a) * d, d)

        par_rows(take, rows, work=rows * d)
        _ = len(picked)  # read through its address above
        var held = HostQnX(Int(x), 0, d, False)
        swap(held.dense, words)
        self.x = ArcPointer[HostQnX](held^)

    def minimize(self, d: Int, kp: Int, fi: Bool, c: Float32, ratio: Float32, th: FP, max_iter: Int,
                 tol: Float32) raises -> Int:
        """One fit of the kept rows from the theta at `th` (class k's words at k (d + 1), the intercept last), which takes
        the answer; returns the steps, or the epochs, taken. `ratio`: the elastic-net ratio, above 0 with 'saga' alone."""
        var rows = len(self.labels)
        if max_iter < 1 or rows < 1:  # (refit=False asks for no final fit)
            return 0
        var dims = d + 1 if fi else d
        var coef = List[Float32](length=kp * dims, fill=Float32(0))
        for k in range(kp):
            for j in range(dims):
                coef[k + kp * j] = ld(th, k * (d + 1) + j)
        var found = host_qn_fit(
            self.x, self.labels.copy(), rows, d, max(kp, 2), Float64(ratio) / Float64(c),
            (1.0 - Float64(ratio)) / Float64(c), Float64(tol), Float64(tol) * 0.01, max_iter,
            LCV_NEWTON_TRIALS, LCV_NEWTON_MEMORY, fi, True, len(self.weights) > 0,
            QN_LOSS_LOGISTIC if kp == 1 else QN_LOSS_SOFTMAX,
            self.weights.copy(), coef, warm=True, solver=self.solver,
        )
        for k in range(kp):
            for j in range(dims):
                st(th, k * (d + 1) + j, coef[k + kp * j])
        return found.n_iter
