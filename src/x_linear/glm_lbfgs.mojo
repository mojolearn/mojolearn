# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE GLM OBJECTIVE AND GRADIENT FOR solver='lbfgs' (lane w749a, 2026-12-23): PoissonRegressor, GammaRegressor
and TweedieRegressor minimized by x_linear/lbfgs.mojo (the host column) and x_linear/lbfgs_device.mojo (a GPU
column), beside the Newton-Cholesky fit of x_linear/glm.mojo (solver='newton-cholesky').

Reference: scikit-learn 1.9.1 `sklearn/linear_model/_glm/glm.py` `_GeneralizedLinearRegressor.fit` with
solver='lbfgs': scipy's L-BFGS-B over `LinearModelLoss.loss_gradient`, `maxiter=max_iter`, `gtol=tol`. The
objective is x_linear/glm.mojo's (the same `_unit` terms, the same denominator and penalty):

    f(w, b)  = (1 / den) sum_i s_i loss(y_i, eta_i) + alpha / 2 |w|^2,   eta_i = x_i . w + b
    df/dw_j  = (1 / den) sum_i s_i dloss/deta_i x_ij + alpha w_j
    df/db    = (1 / den) sum_i s_i dloss/deta_i

den = n, or sum s with sample_weight. Stops as `lbfgs` stops: max |gradient| <= tol (scikit-learn's gtol), no
decrease of f at float32 resolution, or max_iter. The two solvers minimize the same convex objective and are two
algorithms: their coefficients agree to the tolerance, not bit for bit, and n_iter_ counts different iterations.

ONE BODY: the three functions below are every column's statements. The host column (x_linear/glm_lbfgs_host.mojo)
maps the rows on the host pool and folds FOLD_BLOCK partials; a GPU column (x_linear/glm_lbfgs_grid.mojo) runs a
thread a row, a thread a (block, task) and a thread a task. Every sum is the blocked order of x_linear/tops.mojo
(each block from zero, rows ascending; the partials folded blocks ascending), so the words are the same.

The request's int word GLM_IP_SOLVER carries the solver; a request without it (the checks' callers) is
Newton-Cholesky, as before this lane.
"""
from x_decomp.ops import FP, fa, fm, fd, fmad, ld, st
from x_linear.team import Team
from x_linear.vfold import vdot
from x_linear.tops import chain_fmad, fold_fa
from x_linear.glm import _unit

#: the solver word of a GLM request (ip[GLM_IP_SOLVER]); core/schema/xlinear.json's spellings carry the same codes
comptime GLM_SOLVER_NEWTON = 0
comptime GLM_SOLVER_LBFGS = 1
comptime GLM_IP_SOLVER = 5
#: int words of a whole GLM request: [max_iter, fit_intercept, link, sample_weight, warm, solver]
comptime GLM_IP_WORDS = 6


@always_inline
def glm_lb_row_terms(i: Int, y: FP, n: Int, eta: Float32, power: Float32, link: Int, sw: Bool, lt: FP, gr: FP):
    """Row i at its linear predictor eta: the loss term into lt[i] and d loss / d eta into gr[i], each times the
    row's sample weight (y = targets n | weights n) when sw."""
    var yi = ld(y, i)
    var l = _unit(power, link, yi, eta, 0)
    var g = _unit(power, link, yi, eta, 1)
    if sw:
        var wi = ld(y, n + i)
        l = fm(wi, l)
        g = fm(wi, g)
    st(lt, i, l)
    st(gr, i, g)


@always_inline
def glm_lb_part(o: Int, cells: Int, d: Int, x: FP, lt: FP, gr: FP, lo: Int, cnt: Int) -> Float32:
    """Task o over the rows [lo, lo + cnt), from zero, rows ascending: o < d a coefficient's gradient cell
    (sum gr_i x_io), o == d < cells the intercept's (sum gr_i), o == cells the loss (sum lt_i)."""
    if o < cells:
        if o < d:
            return chain_fmad(gr, lo, 1, x, lo * d + o, d, cnt)
        return fold_fa(gr, lo, 1, cnt)
    return fold_fa(lt, lo, 1, cnt)


def glm_lb_finish_t(v: Team, g: FP, goff: Int, th: FP, toff: Int, d: Int, cells: Int, alpha: Float32,
                    den: Float32, acc: Float32, parts: FP) -> Float32:
    """The objective's last statements on the folded sums (g[goff:goff + cells] the gradient sums, acc the loss
    sum), on a team (the device L-BFGS's finish block) or a team of one: |w|^2 in the vfold order, each cell
    scaled by 1 / den and the coefficients' cells given their penalty term, a thread a cell. Every thread returns
    f. The scaling is x_linear/glm.mojo `glm_g_item`'s (the Newton step's gradient): the same words."""
    var wn = vdot(v, th, toff, th, toff, d, parts)
    var inv = fd(Float32(1), den)
    for j in range(v.tid, cells, v.nt):
        var gj = fm(ld(g, goff + j), inv)
        if j < d:
            gj = fmad(alpha, ld(th, toff + j), gj)
        st(g, goff + j, gj)
    v.sync()
    return fa(fd(acc, den), fm(fm(Float32(0.5), alpha), wn))
