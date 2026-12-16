# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A FITTED COPY OWNS ITS NESTED STATES (lane w39-owners, 2026-12-12; core/meta_fitted_copy.mojo,
core/member_meta_archive.mojo `meta_walk_copy`, parallel/parallel_drive.mojo `par_twin_fitted`).

THE DEFECT: `meta_fitted_copy` imported a META's META_BLOCK_NESTED block (its nested state HANDLES) into the copy as
they were, so the source and the copy owned the same nested states: freeing either freed the other's (a ParallelPredictor
twin, a Bagging's estimators_ set with fitted meta-estimators). Now a state that owns states is copied by the model
file's walk: every nested state made again in the copy, on the copy's own plans. And a META twin was refused outright
(`member_host_clone`); the twin is now `meta_clone`'s.

THE DATA AND THE ANSWER, BY HAND: x0 = 1 2 3 4 5, y = 2 x0 (an exact line; every model below fits it exactly up to
float32 solves, so predict is 2 4 6 8 10 within 1e-4):

  unit 0  VotingRegressor([("a", LinearRegression()), ("b", LinearRegression())]): the mean of two exact lines
  unit 1  StackingRegressor([("a", LinearRegression())], final_estimator=LinearRegression(), cv=2): each fold's base
          fit on 2 or 3 points of the line predicts its held-out rows exactly, so the final fit is y = 1 * base + 0
  unit 2  Pipeline([("scale", StandardScaler()), ("lr", LinearRegression())]): an affine scaling of X leaves a
          least-squares fit's predictions unchanged
  unit 3  GridSearchCV(LinearRegression(), {"fit_intercept": [True]}, cv=2): one candidate, refitted on every row
  unit 4  BaggingRegressor(Pipeline(StandardScaler, LinearRegression), 2, bootstrap=False): estimators_ set to two
          fitted Pipelines whose handles are then freed (the late-bound walk, `_bag_case`): the mean of two exact lines

Each unit: fit; the fitted twin made (`par_twin_fitted`: `meta_clone` then `meta_fitted_copy`) and minted; the SOURCE
freed; predict from the twin (by hand); the twin's state blob saved, the twin freed, the blob loaded, predict (by
hand). Fail-proof: restore the plain import in `meta_fitted_copy` for a META: the twin's predict reads nested states
the source's FREE freed (or the twin's free frees them twice); restore `member_host_clone` in `par_twin_copy`: every
unit is refused "a clone of the meta-estimator ... is made by the META core".

PARALLEL PLAN: the five units are independent across the host cores (`check_cases`), each with its own states.
"""
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.parity_b_common import (
    Kw, pb_new, pb_new0, pb_free, pb_fit, pb_call, f64s, pb_state_save, pb_state_load, pb_call_kw,
)
from checks.native_tests.parity_b_common import pb_grid
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_BOOL
from core.member_state_table import member_state_find
from core.member_state_ops import member_state_mint_made
from parallel.parallel_drive import par_twin_fitted
from std.testing import TestSuite

comptime N = 5


def _x() -> List[Float32]:
    var x: List[Float32] = [1.0, 2.0, 3.0, 4.0, 5.0]
    return x^


def _y() -> List[Float32]:
    var y: List[Float32] = [2.0, 4.0, 6.0, 8.0, 10.0]
    return y^


def _near(label: String, got: List[Float64]) raises:
    var by_hand: List[Float64] = [2.0, 4.0, 6.0, 8.0, 10.0]
    require(len(got) == N, label + ": " + String(len(got)) + " words, by hand 5")
    for k in range(N):  # small-loop(oracle: one 5-row result)
        require(abs(got[k] - by_hand[k]) <= 1e-4, label + ": row " + String(k) + " is " + String(got[k])
            + ", by hand " + String(by_hand[k]) + " (y = 2 x0)")


def _pipeline_of(scale: Int, lr: Int) raises -> Int:
    """Pipeline([("scale", scale), ("lr", lr)]) made by name (it holds its own copies of the two steps)."""
    var kw = Kw()
    var steps: List[Int] = [scale, lr]
    kw.put_estimators(String("steps"), [String("scale"), String("lr")], steps)
    return pb_new(String("Pipeline"), kw)


def _pipeline() raises -> Int:
    """A fresh unfitted Pipeline(StandardScaler, LinearRegression); its step handles freed (the Pipeline holds copies)."""
    var lr = pb_new0(String("LinearRegression"))
    var scale = 0
    try:
        scale = pb_new0(String("StandardScaler"))
        return _pipeline_of(scale, lr)
    finally:
        if scale != 0:
            pb_free(scale)
        pb_free(lr)


def _bag_case() raises:
    """Unit 4 (lane w49-native, wave49-core-causes entry 2): the late-bound fitted-copy walk. A BaggingRegressor of
    Pipeline members (n_estimators=2, max_features=1.0, bootstrap=False, random_state=0) fitted on the line; two
    Pipelines of the same form fitted on the same line; estimators_ set with their handles; the two SOURCE handles
    freed; the bag predicts 2 4 6 8 10 within 1e-4 (each member is y = 2 x0 exactly; the mean of two). Fail-proof:
    `_blocks_copy` in place of `meta_fitted_copy_late` in `_set_bag_estimators` reads the freed sources' nested
    states (or refuses); without the mint's publication (core/member_state_ops.mojo `member_state_mint_made`) the set
    is refused "the fitted copy of an estimator that holds estimators member (family -1003) ..."."""
    var proto = _pipeline()
    var bag = 0
    var p0 = 0
    var p1 = 0
    try:
        var kw = Kw()
        kw.put_estimator(String("estimator"), proto)
        kw.put_int(String("n_estimators"), 2)
        kw.put_float(String("max_features"), 1.0)
        kw.put_bool(String("bootstrap"), False)
        kw.put_int(String("random_state"), 0)
        bag = pb_new(String("BaggingRegressor"), kw)
        pb_free(proto)  # the bag holds its own copy
        proto = 0
        pb_fit(bag, _x(), N, 1, _y())
        _near(String("BaggingRegressor(Pipeline)"), f64s(pb_call(bag, String("predict"), _x(), N, 1)[0]))
        p0 = _pipeline()
        p1 = _pipeline()
        pb_fit(p0, _x(), N, 1, _y())
        pb_fit(p1, _x(), N, 1, _y())
        var set_kw = Kw()
        var members: List[Int] = [p0, p1]
        set_kw.put_estimators(String("value"), List[String](), members)
        _ = pb_call_kw(bag, String("set_estimators"), List[Float32](), 0, 0, set_kw)
        pb_free(p0)  # the SOURCES freed: the bag's members are its own copies
        p0 = 0
        pb_free(p1)
        p1 = 0
        _near(String("BaggingRegressor(Pipeline) after estimators_ was set and its sources freed"),
              f64s(pb_call(bag, String("predict"), _x(), N, 1)[0]))
    finally:
        if p1 != 0:
            pb_free(p1)
        if p0 != 0:
            pb_free(p0)
        if bag != 0:
            pb_free(bag)
        if proto != 0:
            pb_free(proto)


def _made(unit: Int) raises -> Int:
    """The unit's unfitted meta-estimator (module note); every nested handle freed before it is used (the META holds
    its own copies)."""
    var a = pb_new0(String("LinearRegression"))
    var b = 0
    var made = 0
    try:
        if unit == 0:
            b = pb_new0(String("LinearRegression"))
            var kw = Kw()
            var both: List[Int] = [a, b]
            kw.put_estimators(String("estimators"), [String("a"), String("b")], both)
            made = pb_new(String("VotingRegressor"), kw)
        elif unit == 1:
            b = pb_new0(String("LinearRegression"))
            var kw = Kw()
            var bases: List[Int] = [a]
            kw.put_estimators(String("estimators"), [String("a")], bases)
            kw.put_estimator(String("final_estimator"), b)
            kw.put_int(String("cv"), 2)
            made = pb_new(String("StackingRegressor"), kw)
        elif unit == 2:
            b = pb_new0(String("StandardScaler"))
            made = _pipeline_of(b, a)
        else:
            var kw = Kw()
            kw.put_estimator(String("estimator"), a)
            kw.put_int(String("cv"), 2)
            made = pb_new(String("GridSearchCV"), kw)
            var flags = List[SchemaValue]()
            flags.append(SchemaValue(SCHEMA_VALUE_BOOL, 1.0, String("")))
            pb_grid(made, 0, String("fit_intercept"), flags)
    finally:
        if b != 0:
            pb_free(b)
        pb_free(a)
    return made


def copy_case(unit: Int) raises:
    if unit == 4:
        _bag_case()
        return
    var names: List[String] = [String("VotingRegressor"), String("StackingRegressor"), String("Pipeline"),
                               String("GridSearchCV")]
    var label = names[unit] + " fitted copy"
    var src = _made(unit)
    var twin = 0
    var other = 0
    try:
        pb_fit(src, _x(), N, 1, _y())
        _near(names[unit], f64s(pb_call(src, String("predict"), _x(), N, 1)[0]))
        twin = member_state_mint_made(par_twin_fitted(member_state_find(src)))
        pb_free(src)  # the source's FREE frees ITS nested states only
        src = 0
        _near(label + " after the source was freed", f64s(pb_call(twin, String("predict"), _x(), N, 1)[0]))
        var bytes = pb_state_save(twin)  # walks the twin's own nested states
        pb_free(twin)
        twin = 0
        other = pb_state_load(bytes)
        _near(label + ", state blob loaded after the copy was freed",
              f64s(pb_call(other, String("predict"), _x(), N, 1)[0]))
    finally:
        if other != 0:
            pb_free(other)
        if twin != 0:
            pb_free(twin)
        if src != 0:
            pb_free(src)


def test_meta_copy_owner() raises:
    check_cases("meta_copy_owner", 5, copy_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
