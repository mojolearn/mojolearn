# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CAUSAL MEMBER'S NATIVE CHECK (lane causal, E3a META-CAUSAL, 2026-12-07): the seven causal classes made the way
the C library makes them by name (core/meta_admit_causal.mojo `meta_admit_causal`: the constructor's fields and the
nuisance members admitted; then the member's NEW) and run through the member ABI (causal/causal_member.mojo), on the
host column, against values that follow from the mathematics:

  LogisticRegressionPropensityModel  one all-zero covariate, 3 treated of 8, penalty None: the fitted probability
                                     is 3/8 on every row, so intercept_ = log(3/5) (to the solver's tolerance) and
                                     n_features_in_ = 1
  IPWEstimator                       y = [1, 3, 2, 6], T = [0, 1, 0, 1], given scores 1/2, Horvitz-Thompson:
                                     h = 2 T Y - 2 (1 - T) Y = [-2, 6, -4, 12], effect_ = 12 / 4 = 3 exactly
  DRLearner                          fitted on W only (no X): intercept_ is the ATE (bindings/causal_dr_door.mojo:252)
  NearestNeighborMatch               scores [0.1, 0.2, 0.35, 0.5], T = [1, 0, 1, 0], replace, no caliper, no
                                     shuffle: row 0's nearest control is row 1 (0.1), row 2's are rows 1 and 3 at
                                     0.15 each, the tie to the smaller row: pairs (0, 1), (2, 1)
  SLearner                           models_coef_ is one row of d + 3 words (coefficients on X and on each arm, intercept)
  TLearner                           Y = x (1 + T): n_features_in_ 1 and effect(x) = x (to the float32 solve)
  XLearner                           models_coef_ holds five rows of d + 1 words

The fault arms of tools/identity_lanes/native_faults.checks block "causal member" make each of these fail (the arm
names the case). Cost: a few states of a few rows each; serial by nature (eight small cases).
"""
from std.testing import TestSuite
from std.math import log
from checks.native_tests.testsuite_cases import require
from core.abi.abi_core import (
    MemberPlan, MemberCall, MemberMatrix, member_call, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT,
    MEMBER_OP_EXPORT, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_FIT_OPTIONS, MEMBER_FAMILY_QUERY,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I64
from core.member_schema import schema_find
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_INT,
)
from core.meta_words import MetaNested  # audit untangle2-meta: its definition (ensemble/meta_admit.mojo re-exported it)
from ensemble.meta_admit_causal import meta_admit_causal

comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]


struct _State(Movable):
    var plan: MemberPlan
    var state: Int

    def __init__(out self, var plan: MemberPlan, state: Int):
        self.plan = plan^
        self.state = state


def _make(name: String, keys: List[String], values: List[SchemaValue]) raises -> _State:
    """`name` made as the C library makes a causal estimator by name: its admission, then NEW."""
    var index = schema_find(name)
    require(index >= 0, "no schema estimator " + name)
    ref e = schema_estimator_ref(index)[]
    var nested = List[MetaNested]()
    var plan = meta_admit_causal(e, keys, values, nested)
    var call = MemberCall(plan.route)
    call.params = Int(plan.params.unsafe_ptr())
    call.param_count = len(plan.params)
    _ = member_call(plan.member, MEMBER_OP_NEW, call)
    _ = len(plan.params)  # read by NEW through the address above
    return _State(plan^, call.state)


def _free(s: _State) raises:
    var call = MemberCall(s.plan.route, s.state)
    _ = member_call(s.plan.member, MEMBER_OP_FREE, call)


def _fit(s: _State, x: List[Float32], rows: Int, cols: Int, y: List[Float64], options: List[Float64]) raises:
    var call = MemberCall(s.plan.route, s.state)
    if len(x) > 0:
        call.x = MemberMatrix(Int(x.unsafe_ptr()), rows, cols, MEMBER_F32)
    if len(y) > 0:
        call.y = MemberMatrix(Int(y.unsafe_ptr()), len(y), 1, MEMBER_F64)
    if len(options) > 0:
        call.flags = MEMBER_FIT_OPTIONS
        call.params = Int(options.unsafe_ptr())
        call.param_count = len(options)
    _ = member_call(s.plan.member, MEMBER_OP_FIT, call)
    _ = len(x)
    _ = len(y)
    _ = len(options)


def _scalars(s: _State) raises -> List[Float64]:
    var call = MemberCall(s.plan.route, s.state)
    call.block = MEMBER_BLOCK_SCALARS
    _ = member_call(s.plan.member, MEMBER_OP_EXPORT, call)
    var out = List[Float64]()
    var p = _F64P(unsafe_from_address=call.dst.data)
    for k in range(call.dst.rows * call.dst.cols):  # small-loop(a state's few scalars)
        out.append(p[k])
    return out^


def _first_word(s: _State, block: Int) raises -> Float64:
    var call = MemberCall(s.plan.route, s.state)
    call.block = MEMBER_BLOCK_FAMILY + block
    _ = member_call(s.plan.member, MEMBER_OP_EXPORT, call)
    return _F64P(unsafe_from_address=call.dst.data)[0]


def _block_count(s: _State, block: Int) raises -> Int:
    var call = MemberCall(s.plan.route, s.state)
    call.block = MEMBER_BLOCK_FAMILY + block
    _ = member_call(s.plan.member, MEMBER_OP_EXPORT, call)
    return call.dst.rows * call.dst.cols


def _block_rows(s: _State, block: Int) raises -> Int:
    var call = MemberCall(s.plan.route, s.state)
    call.block = MEMBER_BLOCK_FAMILY + block
    _ = member_call(s.plan.member, MEMBER_OP_EXPORT, call)
    return call.dst.rows


def _treatment_options(t: List[Float64], fixed: Int = 3) -> List[Float64]:
    """A method keyword array at option words [0] count, [1] given, [2] columns, `fixed` fixed words in all (the
    meta-learners' fit has a fourth, inference's form, 0: None), then its values."""
    var o: List[Float64] = [Float64(len(t)), 1.0, 0.0]
    while len(o) < fixed:  # small-loop(the method's other fixed option words)
        o.append(0.0)
    for k in range(len(t)):  # small-loop(a few treatment values)
        o.append(t[k])
    return o^


def _text(s: String) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_TEXT, 0.0, s.copy())


def test_propensity_intercept() raises:
    var keys: List[String] = ["penalty"]
    var values = List[SchemaValue]()
    values.append(SchemaValue(SCHEMA_VALUE_NONE, 0.0, String("None")))
    var s = _make("LogisticRegressionPropensityModel", keys, values)
    var x = List[Float32](length=8, fill=0.0)
    var t: List[Float64] = [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    _fit(s, x, 8, 1, t, List[Float64]())
    var sc = _scalars(s)
    _free(s)
    require(abs(sc[0] - log(0.6)) < 1e-3, "LogisticRegressionPropensityModel intercept_ " + String(sc[0])
        + ", log(3/5) by hand")
    require(sc[2] == 1.0, "LogisticRegressionPropensityModel n_features_in_ " + String(sc[2]))


def test_ipw_horvitz_thompson() raises:
    var keys: List[String] = ["weighting"]
    var values = List[SchemaValue]()
    values.append(_text("horvitz_thompson"))
    var s = _make("IPWEstimator", keys, values)
    var y: List[Float64] = [1.0, 3.0, 2.0, 6.0]
    var t: List[Float64] = [0.0, 1.0, 0.0, 1.0]
    var o: List[Float64] = [4.0, 1.0, 0.0, 4.0, 1.0, 0.0]
    for k in range(4):  # small-loop(the treatment)
        o.append(t[k])
    for _ in range(4):  # small-loop(the given scores)
        o.append(0.5)
    _fit(s, List[Float32](), 0, 0, y, o)
    var sc = _scalars(s)
    _free(s)
    require(sc[0] == 3.0, "IPWEstimator horvitz_thompson effect_ " + String(sc[0]) + ", 3 by hand")


def test_dr_intercept_without_x() raises:
    var s = _make("DRLearner", List[String](), List[SchemaValue]())
    var n = 12
    var y = List[Float64]()
    var t = List[Float64]()
    var w = List[Float64]()
    for i in range(n):  # small-loop(twelve rows)
        t.append(Float64(i % 2))
        w.append(Float64(i % 6) * 0.5)
        y.append(Float64(i % 6) + 1.5 * Float64(i % 2))
    # option words: T [0] count [1] given [2] cols; W [3] count [4] given [5] cols (1); [6] to [8] groups; [9] inference,
    # [10] n_bootstrap_samples, [11] bootstrap_type; then T's values, W's values
    var o: List[Float64] = [Float64(n), 1.0, 0.0, Float64(n), 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    for i in range(n):  # small-loop(T)
        o.append(t[i])
    for i in range(n):  # small-loop(W)
        o.append(w[i])
    _fit(s, List[Float32](), 0, 0, y, o)
    var ate = _first_word(s, 8)  # causal/causal_member.mojo CAUSAL_B_DR_ATE
    var intercept = _first_word(s, 14)  # CAUSAL_B_DR_INTERCEPT
    _free(s)
    require(intercept == ate, "DRLearner fitted without X: intercept_ " + String(intercept) + " is not ate_ " + String(ate))


def test_match_pairs() raises:
    var keys: List[String] = ["caliper", "replace", "shuffle"]
    var values = List[SchemaValue]()
    values.append(SchemaValue(SCHEMA_VALUE_NONE, 0.0, String("None")))
    values.append(SchemaValue(SCHEMA_VALUE_BOOL, 1.0, Int64(1), String("True")))
    values.append(SchemaValue(SCHEMA_VALUE_BOOL, 0.0, Int64(0), String("False")))
    var s = _make("NearestNeighborMatch", keys, values)
    var score: List[Float64] = [0.1, 0.2, 0.35, 0.5]
    var arms: List[Float64] = [1.0, 0.0, 1.0, 0.0]
    var o = _treatment_options(arms)
    var call = MemberCall(s.plan.route, s.state)
    call.x = MemberMatrix(Int(score.unsafe_ptr()), 4, 1, MEMBER_F64)
    call.flags = MEMBER_FIT_OPTIONS | MEMBER_FAMILY_QUERY
    call.block = 1  # match
    call.params = Int(o.unsafe_ptr())
    call.param_count = len(o)
    _ = member_call(s.plan.member, MEMBER_OP_PREDICT, call)
    _ = len(score)
    _ = len(o)
    var ec = MemberCall(s.plan.route, s.state)
    ec.block = MEMBER_BLOCK_FAMILY + 32
    _ = member_call(s.plan.member, MEMBER_OP_EXPORT, ec)
    var treated = _I64P(unsafe_from_address=ec.dst.data)
    var t0 = Int(treated[0])
    var t1 = Int(treated[1])
    var pairs = ec.dst.rows * ec.dst.cols
    var cc = MemberCall(s.plan.route, s.state)
    cc.block = MEMBER_BLOCK_FAMILY + 33
    _ = member_call(s.plan.member, MEMBER_OP_EXPORT, cc)
    var control = _I64P(unsafe_from_address=cc.dst.data)
    var c0 = Int(control[0])
    var c1 = Int(control[1])
    _free(s)
    require(pairs == 2 and t0 == 0 and t1 == 2 and c0 == 1 and c1 == 1, "NearestNeighborMatch pairs ("
        + String(t0) + ", " + String(c0) + "), (" + String(t1) + ", " + String(c1) + "), (0, 1), (2, 1) by hand")


def _meta_xy(mut x: List[Float32], mut y: List[Float64], mut t: List[Float64]):
    for i in range(8):  # small-loop(eight rows)
        var tt = Float64(i % 2)
        x.append(Float32(i))
        t.append(tt)
        y.append(Float64(i) * (1.0 + tt))


def test_s_learner_coef_row() raises:
    var s = _make("SLearner", List[String](), List[SchemaValue]())
    var x = List[Float32]()
    var y = List[Float64]()
    var t = List[Float64]()
    _meta_xy(x, y, t)
    _fit(s, x, 8, 1, y, _treatment_options(t, 4))
    var words = _block_count(s, 0)
    var rows = _block_rows(s, 0)
    _free(s)
    require(words == 4 and rows == 1, "SLearner models_coef_ holds " + String(words) + " words in " + String(rows)
            + " rows, one row of d + 3 = 4")


def test_t_learner_effect() raises:
    var s = _make("TLearner", List[String](), List[SchemaValue]())
    var x = List[Float32]()
    var y = List[Float64]()
    var t = List[Float64]()
    _meta_xy(x, y, t)
    _fit(s, x, 8, 1, y, _treatment_options(t, 4))
    var sc = _scalars(s)
    var call = MemberCall(s.plan.route, s.state)
    call.x = MemberMatrix(Int(x.unsafe_ptr()), 8, 1, MEMBER_F32)
    _ = member_call(s.plan.member, MEMBER_OP_PREDICT, call)
    var ec = MemberCall(s.plan.route, s.state)
    ec.block = MEMBER_BLOCK_FAMILY + 32
    _ = member_call(s.plan.member, MEMBER_OP_EXPORT, ec)
    var eff = _F64P(unsafe_from_address=ec.dst.data)
    var n = ec.dst.rows * ec.dst.cols
    var worst = 0.0
    for i in range(n):  # small-loop(eight effects)
        worst = max(worst, abs(eff[i] - Float64(i)))
    _ = len(x)
    _free(s)
    require(sc[0] == 1.0, "TLearner n_features_in_ " + String(sc[0]))
    require(n == 8 and worst < 1e-3, "TLearner effect(x) is not x: " + String(n) + " rows, worst " + String(worst))


def test_x_learner_coef_rows() raises:
    var s = _make("XLearner", List[String](), List[SchemaValue]())
    var x = List[Float32]()
    var y = List[Float64]()
    var t = List[Float64]()
    _meta_xy(x, y, t)
    _fit(s, x, 8, 1, y, _treatment_options(t, 4))
    var words = _block_count(s, 0)
    _free(s)
    require(words == 10, "XLearner models_coef_ holds " + String(words) + " words, five rows of d + 1 = 10")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
