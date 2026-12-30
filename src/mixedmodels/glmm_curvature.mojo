# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The gradient and the Hessian of MixedGLM's Laplace objective in (beta, theta) at a fit's answer, on the host column
(lane w1116; analytic since lane w1116c). The device column is mixedmodels/glmm_curvature_device.mojo. Reached only by
the operation MM_NATIVE_OP_GLMM_CURVATURE, which the member calls at the first read of `objective_hessian` or
`objective_gradient`; no fit comes here.

THE ANSWER (the operation's step word 0): the ANALYTIC derivatives, mixedmodels/glmm_deriv_words.mojo's one body: one
evaluation of the objective at the point (the fit's own, which leaves every group's mode), then its TWO STAGES across
the cores (one unit a group for the gradient, one unit a (group, direction) for each Hessian column) and the fixed tree
over the groups' K + K K words, in ascending group order.

THE CROSS-CHECK (a step word above 0; no product call passes one): mixedmodels/curvature.mojo's central differences of
the objective's values at that relative step, 2 K^2 + 1 evaluations, about six digits at 2^-10. Kept so that a check
can set the two side by side; SERIAL BY NATURE (the sequence of evaluations, each the whole machine's work).

LONG GROUPS (audit w1116a). A fit whose groups are long evaluates its objective a block of rows a unit
(mixedmodels/glmm_blocks.mojo), and that evaluation leaves the same words the derivative body reads: every row's
x . beta and Z L and every group's mode. So such a model is answered by the SAME analytic body (it was answered by the
differences: a size test, `glmm_rows_long`, and no reason of the mathematics). LANE w1121: the body's unit is no longer
a leaf of 32 groups but a group (stage A) and a (group, direction) (stage B), so the units of a model with a few long
groups are its groups times its K parameters, not one per 32 groups. The four passes of ONE column are sums over the
group's rows that each depend on the pass before (the mode's direction, then dH, then every row's dc and ds, then the
column), so they stay that unit's serial loops; no block form of them is written. The fold is the fixed tree over the
groups, so the words do not depend on the worker count, and the same pairs are folded in the same order on the host
column and on the device (mixedmodels/gee_words.mojo `mmw_tree_fold_host`, mixedmodels/device_common.mojo
`mmw_tree_device`) for any number of groups. The fold's association moved with lane w1121 (bits change); a model of
TWO groups is the one pair a serial sum also makes, so only a model of three or more groups has different words than
before."""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from core.d64_words import D64_HALF, dw, dv, dadd, dmul
from mixedmodels.common import F64P, MmLayout, mm_tasks, mm_inf
from mixedmodels.wptr import mm_wptr, mm_sptr
from mixedmodels.gee_words import mmw_tree_fold_host
from mixedmodels.glmm import GlmmData, glmm_eval
from mixedmodels.glmm_deriv_words import (
    glmm_deriv_gradient_unit_w, glmm_deriv_column_unit_w, glmm_deriv_width, glmm_deriv_group_words,
    glmm_deriv_col_words, glmm_deriv_row_words, glmm_deriv_drow_words,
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
    var groups = max(d.groups, 1)
    var width = glmm_deriv_width(p, q)
    var parts = List[Float64](length=groups * width, fill=0.0)
    var work = List[Float64](length=groups * glmm_deriv_group_words(q), fill=0.0)
    # lane w1121: one column unit's own dH, du, dtau and dw, and its own ds and dc of every row
    var cwork = List[Float64](length=max(groups * k, 1) * glmm_deriv_col_words(q), fill=0.0)
    var rows = List[Float64](length=max(n, 1) * glmm_deriv_row_words(q), fill=0.0)
    var drows = List[Float64](length=max(n * k, 1) * glmm_deriv_drow_words(q), fill=0.0)
    var pp = mm_wptr(parts)
    var wp = mm_wptr(work)
    var cwp = mm_wptr(cwork)
    var rp = mm_wptr(rows)
    var drp = mm_wptr(drows)
    var yp = mm_wptr(d.y)
    var xp = mm_wptr(d.x)
    var zp = mm_wptr(d.z)
    var xbp = mm_wptr(d.xb)
    var zlp = mm_wptr(d.zl)
    var mp = mm_wptr(d.modes)
    var sp = mm_sptr(d.starts)
    var g_count = d.groups
    # STAGE A, one unit a group: its H, its rows' cumulants and c_j, and its gradient
    var units = mm_tasks(groups, n * (p + q * q + 16))
    var chunk = host_predict_chunk(groups, units)

    def task(unit: Int) {imm chunk, imm groups, imm g_count, imm family, imm yp, imm xp, imm zp, imm p, imm q,
                         imm sp, imm xbp, imm zlp, imm mp, imm rp, imm wp, imm pp}:
        for g in range(unit * chunk, min((unit + 1) * chunk, groups)):  # this task's groups
            glmm_deriv_gradient_unit_w(g, g_count, family, yp, xp, zp, p, q, sp, xbp, zlp, mp, rp, wp, pp)

    host_parallelize(task, units)
    # STAGE B, one unit a (group, direction): that column of the group's Hessian (a row is read four times a column,
    # a few q q products each)
    var columns = groups * k
    var col_units = mm_tasks(columns, n * k * (p + 4 * q * q + 16))
    var col_chunk = host_predict_chunk(columns, col_units)

    def col_task(unit: Int) {imm col_chunk, imm columns, imm g_count, imm n, imm xp, imm zp, imm p, imm q, imm sp,
                             imm zlp, imm mp, imm rp, imm drp, imm wp, imm cwp, imm pp}:
        for u in range(unit * col_chunk, min((unit + 1) * col_chunk, columns)):  # this task's columns
            glmm_deriv_column_unit_w(u, g_count, n, xp, zp, p, q, sp, zlp, mp, rp, drp, wp, cwp, pp)

    host_parallelize(col_task, col_units)
    mmw_tree_fold_host(pp, groups, width)
    _ = len(work)
    _ = len(cwork)
    _ = len(rows)
    _ = len(drows)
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
