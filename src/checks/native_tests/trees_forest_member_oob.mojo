# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The forest member's out-of-bag output (core/forest_member_run.mojo, parameter word 11, blocks `FM_BLOCK_OOB` /
`FM_BLOCK_OOB_SCORE`; lane mf-oob3, 2026-11-23) against the forest's OWN fit body.

X = default_rng(1).random((120, 4), float32), y = X0 + 0.5 X1, labels (X0 + X1 > 1) (`fixtures/trees_ada/`, the
pack lane mf-ada's generator writes; no new fixture). The member is the plan `forest_member_admit_common` writes for
the estimator (`member_plan_of`, checks/native_tests/mf_ada_fits.mojo) on the RF host image's forest entry. The
oracle is what `RandomForest*.fit` runs with oob_score=True on the host column: the door's request
(`forest_request` over `rf_config`, the column-major X `_x_for(X, False)` stages, the ForestFit oob and score words)
and the host image's fit body `_rf_fit_forest` (core/mojolearn_rf_host_run.mojo, `rf_host_oob` inside it). Each
case requires the member's five model blocks and both out-of-bag blocks equal to the oracle's word for word, and the
node counts block equal to the oracle's counts (with sample_weight too: an out-of-bag fit draws its rows by weight
and fits them by count):

  0 rfc    RandomForestClassifier(n_estimators=8, max_depth=3, oob_score=True, random_state=0) on the labels
  1 rfcw   the same with sample_weight w_i = 1 + (i mod 3)
  2 rfr    RandomForestRegressor(n_estimators=8, max_depth=3, oob_score=True, random_state=0) on y
  3 rfrw   the regressor with sample_weight (served since b6e2405ceb): its kind's mask has MEMBER_CAN_SAMPLE_WEIGHT, and
           its `oob_score_` is the R^2 of its own `oob_prediction_` over the rows some tree left out
  4 et     ExtraTreesClassifier(n_estimators=8, max_depth=2, bootstrap=True, oob_score=True, random_state=0) (served
           since 43663fd2d0): each row of `oob_decision_function_` is a distribution over the two classes (or zeros,
           for a row every tree drew), and `oob_score_` is the share of the rows some tree left out whose first
           largest class is their label; the same with bootstrap=False is refused in scikit-learn's words
  5 plain  rfc without word 11: both out-of-bag blocks refused in words

Cases 3 and 4 are scored by the pass after the fit (`_forest_oob`, through the x_trees glue entry), which the host
image's own fit body does not make: they are judged by the definition of the score, worked here in float64.

The cases are independent fits and run across the host cores. Fail-proof edits (each must fail, then be
restored): in `_fit`, `column_major` without `or slot[].oob` fails 0 and 2 ("oob" words differ: `rf_host_oob` reads
X column-major); `score=` passed 0 fails 0-2 (the fit's "requested together" refusal); `_capabilities`' weights
answer False fails 3; `_forest_oob`'s "only available if bootstrap=True" refusal removed fails 4; `_export`'s
`len(slot[].oob_score) == 0` refusal removed fails 5. The rows the pass scores (in bag for out of bag) are judged by
the verify lanes identity.oob-weighted.rf-reg and identity.oob-multi.et-reg (arms w707a-oob-in-bag-scored and
w707a-forest-oob-draws).
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require, fixture_f32, assert_same_words
from checks.native_tests.bm_rest_boost_fits import publish_host_images
from checks.native_tests.mf_ada_fits import publish_host_members, member_plan_of
from checks.native_tests.py2mojo_forest_fits import RfSpec, rf_config, column_major
from checks.native_tests.bm_trees_et_fits import EtSpec, et_config
from core.entry_table import entry_ref_unresolved
from core.member_abi import (
    MemberPlan, MemberMatrix, member_new, member_call, member_call_of, member_free, member_kind_capabilities,
    MEMBER_OP_FIT, MEMBER_OP_EXPORT, MEMBER_F32, MEMBER_I32, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX,
    MEMBER_CAN_SAMPLE_WEIGHT,
)
from core.member_families import MEMBER_FAMILY_FOREST, MEMBER_FAMILY_EXTRA_TREES
from ensemble.forest_member_run import FM_BLOCK_OOB, FM_BLOCK_OOB_SCORE
from ensemble.forest_member_flags import FM_BLOCK_NODE_COUNTS
from ensemble.mojolearn_rf_host_run import _rf_fit_forest
from ensemble.forest_config_run import forest_request
from xtrees.trees_forest_run import ForestFit

comptime DIR = "src/checks/native_tests/fixtures/trees_ada/"
comptime N = 120
comptime D = 4
comptime CASES = 6
comptime REFUSE_DRAWS = "Out of bag estimation only available if bootstrap=True"
comptime REFUSE_PLAIN = "fitted without out-of-bag outputs"


def _labels(x: List[Float32]) -> List[Int32]:
    var out = List[Int32](length=N, fill=Int32(0))
    for i in range(N):  # small-loop(fixture labels: one per row)
        out[i] = Int32(1) if x[i * D] + x[i * D + 1] > Float32(1.0) else Int32(0)
    return out^


def _weights() -> List[Float32]:
    var w = List[Float32](length=N, fill=Float32(0))
    for i in range(N):  # small-loop(fixture weights: one per row)
        w[i] = Float32(1 + i % 3)
    return w^


def _spec(classifier: Bool) -> RfSpec:
    var s = RfSpec(classifier, 8, 0)
    s.max_depth = 3
    return s^


struct Oracle(Movable):
    """The forest's own oob fit: the five model arrays, the out-of-bag words and the score."""
    var offsets: List[Int32]
    var colid: List[Int32]
    var quesval: List[Float32]
    var left: List[Int32]
    var leaves: List[Float32]
    var counts: List[Int32]  # each node's training row count (the host fit keeps them on every fit)
    var oob: List[Float64]
    var score: List[Float64]

    def __init__(out self, s: RfSpec, x: List[Float32], codes: List[Int32], y: List[Float32],
                 weights: List[Float32]) raises:
        var classifier = s.classifier
        var weighted = len(weights) > 0
        var staged = column_major(x, N, D)
        var oob = List[Float64](length=N * (2 if classifier else 1), fill=0.0)
        var score = List[Float64](length=1, fill=0.0)
        var fit = ForestFit(classifier, rowmajor_ok=False, weights=Int(weights.unsafe_ptr()) if weighted else 0,
                            oob=Int(oob.unsafe_ptr()), score=Int(score.unsafe_ptr()))
        var y_addr = Int(codes.unsafe_ptr()) if classifier else Int(y.unsafe_ptr())
        var request = forest_request(rf_config(s), entry_ref_unresolved(), N, D, 2 if classifier else 0,
                                     Int(staged.unsafe_ptr()), y_addr, fit, False)
        request.gil_free = True
        if classifier:
            var r = _rf_fit_forest[True, False](request)
            self.offsets = r.offsets.copy()
            self.colid = r.colid.copy()
            self.quesval = r.quesval.copy()
            self.left = r.left_child.copy()
            self.leaves = r.leaves.copy()
            self.counts = r.counts.copy()
        else:
            var r = _rf_fit_forest[False, False](request)
            self.offsets = r.offsets.copy()
            self.colid = r.colid.copy()
            self.quesval = r.quesval.copy()
            self.left = r.left_child.copy()
            self.leaves = r.leaves.copy()
            self.counts = r.counts.copy()
        self.oob = oob^  # the fit wrote these words through their addresses (their last named use)
        self.score = score^
        _ = staged^  # the fit read these words through their addresses
        _ = request^
        _ = len(codes)
        _ = len(y)
        _ = len(weights)


def _member_fit(plan: MemberPlan, x: List[Float32], codes: List[Int32], y: List[Float32],
                weights: List[Float32]) raises -> Int:
    """A new state of `plan` fitted on row-major X (the member stages the column-major copy itself)."""
    var call = member_new(plan)
    try:
        call.x = MemberMatrix(Int(x.unsafe_ptr()), N, D, MEMBER_F32)
        if plan.kind == 0:
            call.y = MemberMatrix(Int(codes.unsafe_ptr()), N, 1, MEMBER_I32)
            call.classes = 2
        else:
            call.y = MemberMatrix(Int(y.unsafe_ptr()), N, 1, MEMBER_F32)
        if len(weights) > 0:
            call.weights = MemberMatrix(Int(weights.unsafe_ptr()), N, 1, MEMBER_F32)
        _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        member_free(plan, call)
        raise error^
    _ = len(x)  # the fit read these words through their addresses
    _ = len(codes)
    _ = len(y)
    _ = len(weights)
    return call.state


def _block[dt: DType](plan: MemberPlan, state: Int, block: Int) raises -> List[Scalar[dt]]:
    """A copy of one exported block (by name)."""
    var call = member_call_of(plan, state)
    call.block = block
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    var count = call.dst.rows * call.dst.cols
    var src = MutPointer[Scalar[dt], MutUntrackedOrigin](unsafe_from_address=call.dst.data)
    var out = List[Scalar[dt]](length=count, fill=Scalar[dt](0))
    for i in range(count):  # small-loop(one exported block's words)
        out[i] = src[i]
    return out^


def _refused(plan: MemberPlan, state: Int, block: Int, words: String, what: String) raises:
    try:
        _ = _block[DType.float64](plan, state, block)
    except problem:
        require(words in String(problem), what + ": unexpected refusal: " + String(problem))
        return
    raise Error(what + ": the block was not refused")


def _against_oracle(name: String, classifier: Bool, x: List[Float32], codes: List[Int32], y: List[Float32],
                    weights: List[Float32]) raises:
    var s = _spec(classifier)
    var want = Oracle(s, x, codes, y, weights)
    var plan = member_plan_of(rf_config(s), MEMBER_FAMILY_FOREST, classifier, True)
    var state = _member_fit(plan, x, codes, y, weights)
    var call = member_call_of(plan, state)
    try:
        assert_same_words[DType.int32](_block[DType.int32](plan, state, MEMBER_BLOCK_FAMILY), want.offsets,
                                       name + ": offsets")
        assert_same_words[DType.int32](_block[DType.int32](plan, state, MEMBER_BLOCK_FAMILY + 1), want.colid,
                                       name + ": colid")
        assert_same_words[DType.float32](_block[DType.float32](plan, state, MEMBER_BLOCK_FAMILY + 2), want.quesval,
                                         name + ": quesval")
        assert_same_words[DType.int32](_block[DType.int32](plan, state, MEMBER_BLOCK_FAMILY + 3), want.left,
                                       name + ": left_child")
        assert_same_words[DType.float32](_block[DType.float32](plan, state, MEMBER_BLOCK_FAMILY + 4), want.leaves,
                                         name + ": leaves")
        assert_same_words[DType.float64](_block[DType.float64](plan, state, FM_BLOCK_OOB), want.oob,
                                         name + (": oob_decision_function_" if classifier else ": oob_prediction_"))
        assert_same_words[DType.float64](_block[DType.float64](plan, state, FM_BLOCK_OOB_SCORE), want.score,
                                         name + ": oob_score_")
        # The node counts (FM_BLOCK_NODE_COUNTS, 2026-12-15): every fit keeps the fit's own counts, word for word the
        # host fit body's. The weighted case here (rfcw) is an out-of-bag fit, so a bootstrap fit: its weights steer
        # the row draw and the drawn rows are fitted by count, so its counts are the draws' row counts too (a fit over
        # the weighted objective, without bootstrap, keeps weight units: tests/native/parity_b_trees_check.mojo
        # check_forest_refusals_close). Was refused for a fit with sample_weight, which kept none.
        assert_same_words[DType.int32](_block[DType.int32](plan, state, FM_BLOCK_NODE_COUNTS), want.counts,
                                       name + ": node counts")
        # The index walk: six blocks (no importances), the node counts, then the two out-of-bag blocks
        # (oob output, oob_score_; `_block_of` in ensemble/forest_member_run.mojo): lane META-SAVE (da3319829b, on
        # purpose: a saved forest carries its oob outputs through the walk and import) added the out-of-bag blocks to
        # the walk (lane native-fix, 2026-12-08, moved the count from 6 to 8); the node counts (2026-12-15, so a saved
        # or cloned state keeps them) make it 9, with or without sample_weight. On purpose since then: lane w520-s4a's
        # feature_importances_ (held by every fit from its split gains) and tree_'s node moments, and lane w610a's
        # per-tree importances (each tree's vector, folded with the forest's; estimators_[i].feature_importances_) make
        # it 12: the six, the importances, the per-tree importances, the node counts, the node moments, the two
        # out-of-bag blocks. caa7b6bce6 (the warm start continues the importances of the kept trees) added the last,
        # the importance accumulator (FM_BLOCK_IMP_ACC): 13.
        var walk = member_call_of(plan, state)
        walk.block = 0
        walk.flags = MEMBER_BLOCK_BY_INDEX
        _ = member_call(plan.member, MEMBER_OP_EXPORT, walk)
        var blocks = 13
        require(walk.out_cols == blocks, name + ": an out-of-bag state walks " + String(walk.out_cols) + " blocks, not "
                + String(blocks))
    finally:
        member_free(plan, call)


def _regressor_score(oob: List[Float64], score: List[Float64], y: List[Float32]) raises:
    """`oob_score_` is 1 - sum (y - p)^2 / sum (y - mean)^2 over the rows some tree left out: every target of the
    fixture is positive, so a left-out row's prediction, a mean of them, is positive and the other rows hold 0."""
    require(len(oob) == N and len(score) == 1, "rfrw: one out-of-bag prediction a row and one score")
    var held = 0
    var total = 0.0
    for i in range(N):  # small-loop(fixture rows)
        if oob[i] != 0.0:
            held += 1
            total += Float64(y[i])
    require(held > N // 2, "rfrw: " + String(held) + " rows have an out-of-bag prediction")
    var mean = total / Float64(held)
    var residual = 0.0
    var spread = 0.0
    for i in range(N):  # small-loop(fixture rows)
        if oob[i] != 0.0:
            var r = Float64(y[i]) - oob[i]
            var d = Float64(y[i]) - mean
            residual += r * r
            spread += d * d
    var want = 1.0 - residual / spread
    require(abs(score[0] - want) <= 1e-9, "rfrw: oob_score_ " + String(score[0]) + ", its predictions' R^2 "
            + String(want))


def _classifier_score(oob: List[Float64], score: List[Float64], codes: List[Int32]) raises:
    """Each left-out row holds a distribution over the two classes, and `oob_score_` is the share of those rows whose
    first largest class is the label (two integer counts, one division)."""
    require(len(oob) == 2 * N and len(score) == 1, "et: two out-of-bag values a row and one score")
    var held = 0
    var right = 0
    for i in range(N):  # small-loop(fixture rows)
        var a = oob[2 * i]
        var b = oob[2 * i + 1]
        if a == 0.0 and b == 0.0:
            continue
        held += 1
        require(a >= 0.0 and b >= 0.0 and abs(a + b - 1.0) <= 1e-6,
                "et: row " + String(i) + " holds no distribution: " + String(a) + ", " + String(b))
        if (1 if b > a else 0) == Int(codes[i]):
            right += 1
    require(held > N // 2, "et: " + String(held) + " rows have an out-of-bag distribution")
    var want = Float64(right) / Float64(held)
    require(abs(score[0] - want) <= 1e-12, "et: oob_score_ " + String(score[0]) + ", its rows' accuracy " + String(want))


def run_case(unit: Int) raises:
    var x = fixture_f32(DIR + "ada-x.f32", N * D)
    var codes = _labels(x)
    var y = fixture_f32(DIR + "ada-y.f32", N)
    var none = List[Float32]()
    if unit == 0:
        _against_oracle("rfc", True, x, codes, y, none)
    elif unit == 1:
        _against_oracle("rfcw", True, x, codes, y, _weights())
    elif unit == 2:
        _against_oracle("rfr", False, x, codes, y, none)
    elif unit == 3:
        var plan = member_plan_of(rf_config(_spec(False)), MEMBER_FAMILY_FOREST, False, True)
        require((member_kind_capabilities(plan) & MEMBER_CAN_SAMPLE_WEIGHT) != 0,
                "rfrw: an out-of-bag regressor does not advertise sample weights")
        var state = _member_fit(plan, x, codes, y, _weights())
        var call = member_call_of(plan, state)
        try:
            _regressor_score(_block[DType.float64](plan, state, FM_BLOCK_OOB),
                             _block[DType.float64](plan, state, FM_BLOCK_OOB_SCORE), y)
        finally:
            member_free(plan, call)
    elif unit == 4:
        var e = EtSpec(True, 8, 0)
        e.max_depth = 2
        e.bootstrap = True
        var plan = member_plan_of(et_config(e), MEMBER_FAMILY_EXTRA_TREES, True, True)
        var state = _member_fit(plan, x, codes, y, none)
        var call = member_call_of(plan, state)
        try:
            _classifier_score(_block[DType.float64](plan, state, FM_BLOCK_OOB),
                              _block[DType.float64](plan, state, FM_BLOCK_OOB_SCORE), codes)
        finally:
            member_free(plan, call)
        e.bootstrap = False
        var whole = member_plan_of(et_config(e), MEMBER_FAMILY_EXTRA_TREES, True, True)
        try:
            var held = member_call_of(whole, _member_fit(whole, x, codes, y, none))
            member_free(whole, held)
        except problem:
            require(REFUSE_DRAWS in String(problem), "et: unexpected refusal: " + String(problem))
            return
        raise Error("et: out-of-bag outputs of trees grown on every row were not refused")
    else:
        var plan = member_plan_of(rf_config(_spec(True)), MEMBER_FAMILY_FOREST, True, False)
        var state = _member_fit(plan, x, codes, y, none)
        var call = member_call_of(plan, state)
        try:
            _refused(plan, state, FM_BLOCK_OOB, REFUSE_PLAIN, "plain: oob block")
            _refused(plan, state, FM_BLOCK_OOB_SCORE, REFUSE_PLAIN, "plain: oob score block")
        finally:
            member_free(plan, call)


def test_forest_member_oob_matches_the_forest_fit() raises:
    publish_host_images()
    publish_host_members()
    check_cases("forest_member_oob", CASES, run_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
