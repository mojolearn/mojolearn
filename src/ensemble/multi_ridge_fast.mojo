# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""MULTIOUTPUTREGRESSOR OVER A RIDGE, FITTED IN ONE PROGRAM (lane w1090; EXP:244, kept on an M3: 163.0 to 53.2 ms). Every
output is one right-hand side of one factored Gram matrix (glm/impl/ridge_multi.mojo), where a member set solves one Ridge
an output. The answer is the same fitted state: each output's Ridge member is given its coefficients, its intercept and the
means as a loaded model gives them (MEMBER_OP_IMPORT), so predict, estimators_ and a save read what they read after the
member set. Until lane w1090 the route stood behind words only the deleted Python door sent (e8b04101e1), so no fit
took it. ensemble/ensemble_member.mojo `_fit_multi` asks it inside `comptime if MULTIOUT_RIDGE`, false in every identical
build.

COST: the test is a few compares a fit; the fit is the four launches of xtrees/trees_meta_ridge_run.mojo and four host
copies an output (a coefficient row, the means, two scalars)."""
from core.device_route import DEVICE_GPU
from core.abi.abi_core import (
    MemberMatrix, MemberPlan, MEMBER_BLOCK_COEF, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_SCALARS, MEMBER_IMPORT_DONE,
    MEMBER_OP_IMPORT, member_call, member_new,
)
from core.member_dtypes import MEMBER_F64
from core.member_chain import member_steps_free
from core.member_families import MEMBER_FAMILY_LINEAR
from glm.linear_entry_table import LinearEntryKey
from glm.seam_ridge_multi import seam_ridge_multi_table
from xtrees.linear_multi_calls import ridge_multi_available, ridge_multi_ref
from xtrees.trees_meta_ridge_run import RidgeMultiFit, ridge_multi_fit_run

#: Ridge's FIT option words that name another solve than its own (glm/linear_member.mojo): positive, and solver, 0 the
#: library's choice (glm/ridge_named_run.mojo RIDGE_SOLVER_AUTO)
comptime _OPTION_POSITIVE = 0
comptime _OPTION_SOLVER = 3


def multi_ridge_serves(plan: MemberPlan, rows: Int, cols: Int, outputs: Int, weighted: Bool) -> Bool:
    """Whether `outputs` copies of the estimator `plan` are fitted as one program: a Ridge on a GPU by its own solver, over
    two columns or more, with no row weights. A few compares, once a fit."""
    if (plan.family != MEMBER_FAMILY_LINEAR or plan.route.device != DEVICE_GPU or weighted or outputs < 2 or rows < 2
            or cols < 2 or len(plan.params) != 3 or plan.params[0] != 1.0):
        return False
    if len(plan.fit_options) > _OPTION_POSITIVE and plan.fit_options[_OPTION_POSITIVE] != 0.0:
        return False
    return len(plan.fit_options) <= _OPTION_SOLVER or plan.fit_options[_OPTION_SOLVER] == 0.0


def multi_ridge_fit(plans: List[MemberPlan], x: Int, rows: Int, cols: Int, y: Int, mut states: List[Int]) raises:
    """The rows x len(plans) float32 targets at `y` on the rows x cols float32 rows at `x` (host words, finite): a fitted
    Ridge state an output into `states`. On a raise every state made is freed."""
    var outputs = len(plans)
    ref plan = plans[0]
    var key = LinearEntryKey(plan.route.mode, plan.route.vendor)
    if not ridge_multi_available(key):  # (the first such fit of the process)
        seam_ridge_multi_table()
    var intercept = plan.params[1] != 0.0
    var fit = RidgeMultiFit(x, y, rows, cols, outputs, plan.params[2], intercept)
    var sums = List[Float64](length=cols, fill=0.0)
    var means64 = List[Float64](length=cols, fill=0.0)
    var x_mean = List[Float32](length=cols, fill=0.0)
    var work = List[Float32](length=rows * cols if intercept else 1, fill=0.0)
    var coef = List[Float32](length=outputs * cols, fill=0.0)
    var y_mean = List[Float32](length=outputs, fill=0.0)
    var icpt = List[Float32](length=outputs, fill=0.0)
    fit.sums = Int(sums.unsafe_ptr())
    fit.means64 = Int(means64.unsafe_ptr())
    fit.x_mean = Int(x_mean.unsafe_ptr())
    fit.work = Int(work.unsafe_ptr())
    fit.coef = Int(coef.unsafe_ptr())
    fit.y_mean = Int(y_mean.unsafe_ptr())
    fit.icpt = Int(icpt.unsafe_ptr())
    ridge_multi_fit_run(ridge_multi_ref(key), fit)
    states = List[Int](length=outputs, fill=0)
    try:
        for j in range(outputs):  # driver-loop: over the outputs (each one's fitted state)
            var unit = member_new(plans[j])
            states[j] = unit.state
            var scalars: List[Float64] = [Float64(icpt[j]) if intercept else 0.0, Float64(y_mean[j]) if intercept else 0.0]
            unit.flags = 0
            unit.block = MEMBER_BLOCK_COEF
            unit.x = MemberMatrix(Int(coef.unsafe_ptr()) + 4 * j * cols, 1, cols)
            _ = member_call(plans[j].member, MEMBER_OP_IMPORT, unit)
            unit.block = MEMBER_BLOCK_FAMILY
            unit.x = MemberMatrix(Int(x_mean.unsafe_ptr()), 1, cols)
            _ = member_call(plans[j].member, MEMBER_OP_IMPORT, unit)
            unit.block = MEMBER_BLOCK_SCALARS
            unit.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, 2, MEMBER_F64)
            unit.flags = MEMBER_IMPORT_DONE
            _ = member_call(plans[j].member, MEMBER_OP_IMPORT, unit)
            _ = len(scalars)  # read by the import above through its address
    except error:
        member_steps_free(plans, states)
        raise error^
    _ = len(sums) + len(means64) + len(x_mean) + len(work)  # every buffer is read through its address above
    _ = len(coef) + len(y_mean) + len(icpt)
