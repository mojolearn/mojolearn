# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The gradient and the Hessian of MixedGLM's Laplace objective in (beta, theta) at a fit's answer, on the host column
(lane w1116; analytic since lane w1116c). The device column is mixedmodels/glmm_curvature_device.mojo. Reached only by
the operation MM_NATIVE_OP_GLMM_CURVATURE, which the member calls at the first read of `objective_hessian` or
`objective_gradient`; no fit comes here.

THE ANSWER (the operation's step word 0): the ANALYTIC derivatives, mixedmodels/glmm_deriv_words.mojo's one body: one
evaluation of the objective at the point (the fit's own, which leaves every group's mode), then the leaves of groups
across the cores and the fixed tree over their K + K K words.

THE CROSS-CHECK (a step word above 0; no product call passes one): mixedmodels/curvature.mojo's central differences of
the objective's values at that relative step, 2 K^2 + 1 evaluations, about six digits at 2^-10. Kept so that a check
can set the two side by side; SERIAL BY NATURE (the sequence of evaluations, each the whole machine's work).

LONG GROUPS (audit w1116a). A fit whose groups are long evaluates its objective a block of rows a unit
(mixedmodels/glmm_blocks.mojo), and that evaluation leaves the same words the derivative body reads: every row's
x . beta and Z L and every group's mode. So such a model is answered by the SAME analytic body (it was answered by the
differences: a size test, `glmm_rows_long`, and no reason of the mathematics). The body's unit stays a leaf of groups a
thread, a group's rows that thread's loop: its passes are sums over the group's rows that depend on the pass before
(the mode's direction, then dH, then every row's dc and ds, then the column), four a direction, and no block form of
them is written; the leaves run across the cores. A model of a few very long groups therefore makes this one read
with few busy cores, once per fit and only for a caller who asks."""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from core.d64_words import D64_HALF, dw, dv, dadd, dmul
from mixedmodels.common import F64P, MmLayout, mm_tasks, mm_leaf_count, mm_inf
from mixedmodels.wptr import mm_wptr, mm_sptr
from mixedmodels.gee_words import mmw_tree_fold_host
from mixedmodels.glmm import GlmmData, glmm_eval
from mixedmodels.glmm_deriv_words import (
    glmm_deriv_leaf_w, glmm_deriv_width, glmm_deriv_work_words, glmm_deriv_row_words,
)
from mixedmodels.curvature import MmCurvature


def glmm_curvature_text() -> String:
    return String("ValueError: MixedGLM: the Laplace objective is not finite beside the fitted values, so its "
                  + "derivatives there are not defined")


def glmm_deriv_publish(parts: List[Float64], k: Int, dst: Int) raises:
    """The folded partial (K, K K, the count of groups with no factor) into the caller's K + K K float64 words at
    `dst`: the gradient, then the Hessian row-major with each pair of mirrored entries averaged (the columns are
    computed one direction at a time and agree to the modes' accuracy). Host code of both columns."""
    if not (parts[k + k * k] == 0.0):
        raise Error(glmm_curvature_text())
    var words = F64P(unsafe_from_address=dst)
    for i in range(k):  # small-loop(the parameters)
        if not (parts[i] - parts[i] == 0.0):
            raise Error(glmm_curvature_text())
        words[unsafe_offset=i] = parts[i]
    for a in range(k):  # small-loop(the parameters)
        for b in range(a, k):  # small-loop(the parameters)
            var upper = parts[k + a * k + b]
            var lower = parts[k + b * k + a]
            var mean = dv(dmul(D64_HALF, dadd(dw(upper), dw(lower))))
            if not (mean - mean == 0.0):
                raise Error(glmm_curvature_text())
            words[unsafe_offset=k + a * k + b] = mean
            words[unsafe_offset=k + b * k + a] = mean


def glmm_curvature_host(y: F64P, x: F64P, z: F64P, n: Int, p: Int, q: Int, layout: MmLayout, family: Int,
                        point: List[Float64], step: Float64, dst: Int) raises:
    """K + K K float64 words into the caller's buffer at `dst` (K = p + q (q + 1) / 2): the objective's gradient at
    `point` = (beta, theta), then its Hessian row-major. `step` 0: the analytic derivatives; above 0: the central
    differences at that relative step (the module note)."""
    var d = GlmmData(y, x, z, n, p, q, layout)
    if step > 0.0:
        # the cross-check alone (audit w1116a: a model with long groups came here too and was answered by the
        # differences; it is answered by the analytic body below like every other, see LONG GROUPS in the module note)
        var differences = MmCurvature(point, step, True)
        while not differences.done():  # driver-loop: over the schedule's evaluations (serial by nature; each on every core)
            var trial = differences.trial.copy()
            differences.tell(glmm_eval(d, family, trial))
        if not differences.finite:
            raise Error(glmm_curvature_text())
        differences.publish(dst)
        return
    # the objective at the point: every row's x . beta and Z L, every group's mode (d.xb, d.zl, d.modes)
    var value = glmm_eval(d, family, point)
    if not (value < mm_inf()):
        raise Error(glmm_curvature_text())
    var k = len(point)
    var leaves = mm_leaf_count(d.groups)
    var width = glmm_deriv_width(p, q)
    var parts = List[Float64](length=leaves * width, fill=0.0)
    var work = List[Float64](length=leaves * glmm_deriv_work_words(q), fill=0.0)
    var rows = List[Float64](length=max(n, 1) * glmm_deriv_row_words(q), fill=0.0)
    var pp = mm_wptr(parts)
    var wp = mm_wptr(work)
    var rp = mm_wptr(rows)
    var yp = mm_wptr(d.y)
    var xp = mm_wptr(d.x)
    var zp = mm_wptr(d.z)
    var xbp = mm_wptr(d.xb)
    var zlp = mm_wptr(d.zl)
    var mp = mm_wptr(d.modes)
    var sp = mm_sptr(d.starts)
    var g_count = d.groups
    # a row is read four times a direction, a few q q products each
    var units = mm_tasks(leaves, n * k * (p + 4 * q * q + 16))
    var chunk = host_predict_chunk(leaves, units)

    def task(unit: Int) {imm chunk, imm leaves, imm g_count, imm family, imm yp, imm xp, imm zp, imm p, imm q,
                         imm sp, imm xbp, imm zlp, imm mp, imm rp, imm wp, imm pp}:
        for leaf in range(unit * chunk, min((unit + 1) * chunk, leaves)):  # this task's leaves
            glmm_deriv_leaf_w(leaf, g_count, family, yp, xp, zp, p, q, sp, xbp, zlp, mp, rp, wp, pp)

    host_parallelize(task, units)
    mmw_tree_fold_host(pp, leaves, width)
    _ = len(work)
    _ = len(rows)
    # the leaves read the column's own lists through their addresses: named past the join
    _ = len(d.y)
    _ = len(d.x)
    _ = len(d.z)
    _ = len(d.xb)
    _ = len(d.zl)
    _ = len(d.modes)
    _ = len(d.starts)
    glmm_deriv_publish(parts, k, dst)
    _ = len(parts)  # pp is parts' address: named past the leaves, the tree and the publication
