# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ORDERED BOOSTING'S LEAF TASKS TOGETHER ANSWER WHAT THEY ANSWER ONE AT A TIME (lane w1165), through the C functions.

A GPU's Ordered fit holds a tree's leaf tasks (one a learn permutation and fold, and the model's) in flight together and
walks them in lock step (gbdt/methods/ordered_boosting.mojo `_walk_in_lock_step`); the CPU column runs the same tasks one
after another. In `identical` mode the two fits are the same bits, so a task that read another one's state (its inverse
bin order, its step denominators, its walk) would part them:

  test_grouped_tasks    QueryRMSE, PairLogit, YetiRank (three leaf steps a tree, l2_leaf_reg 0) and QuerySoftMax (its one)
                        on 40 groups of 4 rows
  test_monotone_tasks   RMSE and Poisson with a sign on each of two columns, three leaf steps a tree

Each fit: 160 rows (more than one fold a permutation), 4 trees of depth 3. With several steps the tasks of a tree end
after different numbers of rounds: at l2_leaf_reg 0 an RMSE step lands on the optimum, so a later step that rounding
turns down is halved until one is taken or 100 were tried, while the other tasks have finished.

Light: a few hundred rows; serial (one C call at a time a process). A GPU library only: a CPU library is one column.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from native.parity_b_common import Kw, pb_new, pb_free, pb_fit_kw, pb_call, pb_attr, pb_used, f64s, det_x, same_values

comptime ROWS = 160
comptime COLS = 3
comptime GROUP = 4


def _targets(x: List[Float32], kind: String) -> List[Float32]:
    """A target the columns explain in part: grades 0 to 3 for the ranking losses, counts for Poisson."""
    var y = List[Float32](capacity=ROWS)
    for i in range(ROWS):  # small-loop(a check's rows)
        var v = 2.0 * x[i * COLS] - x[i * COLS + 1] + 0.5 * x[i * COLS + 2]
        if kind == "RMSE" or kind == "QueryRMSE":
            y.append(v)
        else:
            var grade = Float32(0.0)
            if v > -0.5:
                grade = Float32(1.0)
            if v > 0.25:
                grade = Float32(2.0)
            if v > 1.0:
                grade = Float32(3.0)
            y.append(grade)
    return y^


def _fit(loss: String, steps: Int, signs: Bool, grouped: Bool, cpu: Bool) raises -> Int:
    var kw = Kw()
    kw.put_text(String("loss_function"), loss)
    kw.put_text(String("boosting_type"), String("Ordered"))
    kw.put_text(String("score_function"), String("Cosine"))
    kw.put_text(String("bootstrap_type"), String("No"))
    kw.put_text(String("numeric_mode"), String("identical"))
    kw.put_int(String("n_estimators"), 4)
    kw.put_int(String("max_depth"), 3)
    kw.put_int(String("border_count"), 15)
    kw.put_int(String("leaf_estimation_iterations"), steps)
    kw.put_float(String("learning_rate"), 1.0)
    kw.put_float(String("l2_leaf_reg"), 0.0)
    kw.put_float(String("random_strength"), 0.0)
    kw.put_int(String("random_state"), 3)
    if signs:
        var s: List[Float64] = [1.0, -1.0, 0.0]
        kw.put_numbers(String("monotone_constraints"), s^)
    if cpu:
        kw.put_text(String("device"), String("cpu"))
    var x = det_x(ROWS, COLS, 11)
    var fit_kw = Kw()
    if grouped:
        var groups = List[Float64](capacity=ROWS)
        for i in range(ROWS):  # small-loop(a check's rows)
            groups.append(Float64(i // GROUP))
        fit_kw.put_numbers(String("group_id"), groups^)
    var h = pb_new(String("GradientBoosting"), kw)
    try:
        pb_fit_kw(h, x, ROWS, COLS, _targets(x, loss), fit_kw)
    except error:
        pb_free(h)
        raise error^
    return h


def _same_on_both(loss: String, steps: Int, signs: Bool, grouped: Bool) raises:
    var gpu = _fit(loss, steps, signs, grouped, False)
    var cpu = 0
    try:
        cpu = _fit(loss, steps, signs, grouped, True)
        require(pb_used(gpu)[1] != 0 and pb_used(cpu)[1] == 0, loss + ": the two fits ran on one device")
        var x = det_x(ROWS, COLS, 11)
        var together = f64s(pb_call(gpu, String("predict"), x, ROWS, COLS)[0])
        var apart = f64s(pb_call(cpu, String("predict"), x, ROWS, COLS)[0])
        var moved = False
        for i in range(len(together)):  # small-loop(a check's rows)
            if together[i] != together[0]:
                moved = True
        require(moved, loss + ": every row has one prediction (the fixture decides nothing)")
        require(same_values(together, apart), loss + ": the tasks together and one at a time predict differently")
        require(
            same_values(pb_attr(gpu, String("loss_curve_")), pb_attr(cpu, String("loss_curve_"))),
            loss + ": the tasks together and one at a time leave different learn losses",
        )
    finally:
        pb_free(gpu)
        if cpu != 0:
            pb_free(cpu)


def test_grouped_tasks() raises:
    _same_on_both(String("QueryRMSE"), 3, False, True)
    _same_on_both(String("PairLogit"), 3, False, True)
    _same_on_both(String("YetiRank"), 3, False, True)
    _same_on_both(String("QuerySoftMax"), 1, False, True)


def test_monotone_tasks() raises:
    _same_on_both(String("RMSE"), 3, True, False)
    _same_on_both(String("Poisson"), 3, True, False)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
