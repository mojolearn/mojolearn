# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
# SHIPS: compiled into a CPU host binding; product, not only a check.
"""LogisticRegressionCV's solver='newton-cg', 'newton-cholesky', 'sag' and 'saga' on the host column: each fit of a fold and
a C is LogisticRegression's own solver of that name (glm/host/qn_oracle.mojo `host_qn_fit`) over every row, the rows
outside the fold's training rows weighing 0, so X is copied once a fit and never a fold. ('sag' and 'saga' draw their rows
from every row, so an epoch is n steps, a held-out row's among them: its gradient is 0.) The objective is
LogisticRegression's, C sum w_i loss_i + (1 - ratio) |w|^2 / 2 + ratio |w|_1: the L-BFGS path's, whose minimizer does not
depend on what it is divided by. The device column is x_linear/logcv_newton.mojo. No GPU import."""
from std.memory import ArcPointer

from glm.host.qn_oracle import host_qn_fit
from glm.host.qn_sparse_host import HostQnX
from glm.impl.linear_model.qn import QN_LOSS_LOGISTIC, QN_LOSS_SOFTMAX
from x_decomp.ops import FP, ld, st
from x_linear.logcv import lcv_newton_weight

#: the solver's own settings, LogisticRegression's (glm/logistic_member.mojo): the L-BFGS memory, which Newton's method
#: does not read, and the line search's most trials
comptime LCV_NEWTON_MEMORY = 5
comptime LCV_NEWTON_TRIALS = 50


struct LcvNewtonHost(Movable):
    """The fit's X and its solver word, made once a fit."""

    var x: ArcPointer[HostQnX]
    var solver: Int

    def __init__(out self, x: FP, n: Int, d: Int, solver: Int) raises:
        self.x = ArcPointer[HostQnX](HostQnX(Int(x), n, d, False))
        self.solver = solver

    def minimize(self, y: FP, n: Int, d: Int, kp: Int, fi: Bool, fold: Int, sw: Bool, c: Float32, ratio: Float32,
                 th: FP, max_iter: Int, tol: Float32) raises -> Int:
        """One fit from the theta at `th` (class k's words at k (d + 1), the intercept last), which takes the answer;
        returns the steps, or the epochs, taken. `ratio`: the elastic-net ratio, above 0 with 'saga' alone."""
        if max_iter < 1:  # (refit=False asks for no final fit)
            return 0
        var labels = List[Float32](length=n, fill=Float32(0))
        var weights = List[Float32](length=n, fill=Float32(0))
        for i in range(n):
            labels[i] = ld(y, i)
            weights[i] = lcv_newton_weight(y, n, i, fold, sw)
        var dims = d + 1 if fi else d
        var coef = List[Float32](length=kp * dims, fill=Float32(0))
        for k in range(kp):
            for j in range(dims):
                coef[k + kp * j] = ld(th, k * (d + 1) + j)
        var found = host_qn_fit(
            self.x, labels^, n, d, max(kp, 2), Float64(ratio) / Float64(c), (1.0 - Float64(ratio)) / Float64(c),
            Float64(tol), Float64(tol) * 0.01, max_iter,
            LCV_NEWTON_TRIALS, LCV_NEWTON_MEMORY, fi, True, True, QN_LOSS_LOGISTIC if kp == 1 else QN_LOSS_SOFTMAX,
            weights^, coef, warm=True, solver=self.solver,
        )
        for k in range(kp):
            for j in range(dims):
                st(th, k * (d + 1) + j, coef[k + kp * j])
        return found.n_iter
