# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE META ADMISSION WITHOUT PYTHON (lane p3-e0 META-CORE, pass 3; docs/plans/C_LIBRARY_PASS3_SPEC.md 3.3-3.5, 7.1
row E0, deciding test: "a META state built by meta_admit with no Python image loaded fits").

No case publishes anything: no x_trees glue table, no member table, no image. Every entry the META runs is named at
compile time by core/member_route_rows_meta.mojo (the trees glue in the plan's `route.second`) and by the nested
LogisticRegression plans (glm/logistic_member.mojo on the CPU QN entry, built as checks/native_tests/
meta_member_kind.mojo `_logistic` builds them). The expectations are the DOOR'S WORDS of meta_member_kind.mojo cases
1 and 10 (the same typed RUNs of xtrees/trees_meta_vote_run.mojo the Python door runs, over the members' own
answers fitted directly), with the glue entry the route row names:

1. NO PYTHON IMAGE: the x_trees glue table is not published in this process (xtrees/glue_calls.mojo `xt_ref`
   refuses with the table's "provider is not published" words), so every later fit read no table;
2. THE ROUTE ROW: `meta_route(39, ...)` is the ensemble member with the glue in `second` (its layout word the one
   `xt_ref` builds for this column and mode); family 40 (SEARCH, a placeholder) is refused in the row's words; the
   CPU column's store entries (`meta_route_entries`) carry the Python door's flags (no ranges, output ranges);
3. A SOFT VOTE BUILT BY THE ADMISSION FITS: `meta_admit_plan` over two `meta_nested_of_plan` LogisticRegression
   plans (weights 1.0, 2.0), META fit + predict_proba == `vote_soft_run`, predict == `vote_codes_run` over the
   members fitted directly; a second fit gives the same bits;
4. THE OWNED CLONES: a soft vote over [case 3's vote, a LogisticRegression] admitted with the inner plan CLONED
   (`meta_nested_of_plan`) and the inner admission released before the outer fit: the outer fit runs on the clone
   and equals the door's words over an inner vote fitted directly; `meta_admit_release(outer)` releases the clone
   (a later clone of it is refused with the store's "released" words);
5. `meta_admit_cap` (the door's `_cap_of`) and `meta_nested_serves` (the door's `_admit_nested` test: a classifier
   leaf is no regressor member; THE TARGET-FREE rule does not take a classifier leaf for a regressor; audit
   p3-e0-audit: the class type decides before the kind's bit, so a transformer class whose kind reads class codes is
   served by neither, and a target-free leaf serves a classifier's fit-only admission only);
6. THE NESTED PRICE: the seven words behind the plan's own, by hand, of a stack over a logistic model, of a
   FrozenEstimator and of a OneVsRest (fault arm: ensemble/sabotage/w969a_price_final_folds.patch).

FAIL-PROOF EDITS (each must make a case fail): return `xt_ref(...)` unconditionally in core/ensemble_member.mojo
`_glue_of` (cases 3, 4: the table is not published); drop `meta_plan_adopt(handle, owned)` in core/meta_admit.mojo
`meta_admit_plan` (case 4: the clone survives the outer's release); keep the source handle (drop
`nested.plan.params[1] = Float64(copy)`) in `_own_meta_clone` (case 4: the outer fit reads the released inner
entry and raises "this meta member plan was released").
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.numerics import GLOBAL_NUMERIC_MODE
from core.device_route import DEVICE_CPU
from core.entry_table import EntryRef, entry_ref_word
from ensemble.ensemble_member import META_VOTE_CLASSIFIER, meta_plan_clone
from core.member_abi import (
    MemberCall, MemberMatrix, MemberPlan, MemberRef, member_call, member_call_of, member_new, member_free,
    MEMBER_OP_CAPABILITIES, MEMBER_OP_FIT, MEMBER_OP_OUTPUTS, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA,
    MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_CAN_FIT, MEMBER_CAN_PREDICT, MEMBER_CAN_PREDICT_PROBA,
    MEMBER_CAN_TRANSFORM, MEMBER_CAN_CLASSIFIER, MEMBER_IGNORES_Y,
)
from core.member_families import (
    MEMBER_FAMILY_ENSEMBLE, MEMBER_FAMILY_LOGISTIC, MEMBER_FAMILY_SEARCH, MEMBER_FAMILY_SELECT, MEMBER_FAMILY_NEIGHBORS,
)
from core.member_fit_work import member_fit_work
from core.meta_words import META_FROZEN, META_OVR, META_PARAM_COUNT, META_STACK_CLASSIFIER
from core.member_route_rule import MEMBER_ROUTE_DEVICE_DEFAULT, MEMBER_ROUTE_MODE_DEFAULT
from ensemble.member_route_rows_meta import meta_route
from model_selection.msel_route_entries import meta_route_entries, meta_route_glue  # audit untangle2-meta: moved there
from ensemble.meta_admit import (
    MetaNested, meta_nested_of_plan, meta_nested_serves, meta_admit_cap, meta_admit_plan, meta_admit_handle,
    meta_admit_release,
)
from core.native_unit_os_threads_run import native_unit_cores
from xtrees.trees_entry_table import TreesEntryKey
from glm.logistic_member import logistic_member_v2
from glm.host.logistic_native_host import qn_host_native_v1
from glm.logistic_native_api import QnNativeDriver
from glm.logistic_route import LogisticRoute, logistic_route_pack
from xtrees.glue_abi import XT_OP_COUNT
from xtrees.glue_calls import xt_ref
from xtrees.trees_meta_vote_run import STACK_PROBA, VoteMember, VoteRows, vote_soft_run, vote_codes_run

comptime N = 60
comptime D = 3
comptime K = 3
comptime CASES = 6


def _x() -> List[Float32]:
    """meta_member_kind.mojo's fixture X."""
    var x = List[Float32](length=N * D, fill=0.0)
    for i in range(N):  # small-loop(fixture)
        for j in range(D):  # small-loop(fixture)
            x[i * D + j] = Float32((i * 7 + j * 5) % 11) * 0.25 - 1.0 + Float32(i % 3) * 0.5 * Float32(j + 1)
    return x^


def _codes() -> List[Int32]:
    """meta_member_kind.mojo's fixture codes (every class N / 3 rows)."""
    var y = List[Int32](length=N, fill=Int32(0))
    for i in range(N):  # small-loop(fixture)
        y[i] = Int32((i + i // 5) % K)
    return y^


def _logistic(l2: Float64) raises -> MemberPlan:
    """A LogisticRegression member plan on the CPU QN entry, the words of meta_member_kind.mojo `_logistic`
    (LogisticRegression()'s own words as bindings/member_logistic_boundary_door.mojo admits them), its family's
    capability union asked as `member_resolve` asks it."""
    var plan = MemberPlan()
    plan.route = logistic_route_pack(LogisticRoute(DEVICE_CPU, Int(GLOBAL_NUMERIC_MODE), 0, False, False,
                                                   QnNativeDriver(qn_host_native_v1)))
    plan.member = MemberRef(EntryRef(logistic_member_v2, 0), 0)
    var probe = MemberCall(plan.route)
    plan.member.capabilities = member_call(plan.member, MEMBER_OP_CAPABILITIES, probe)
    plan.params = [0.0, 1.0, 0.0, l2, 1000.0, 50.0, 5.0, 1.0, 1e-4, 1e-6]
    plan.classes = K
    return plan^


def _fit(plan: MemberPlan, x: List[Float32], y: List[Int32]) raises -> Int:
    var call = member_new(plan)
    call.x = MemberMatrix(Int(x.unsafe_ptr()), N, D)
    call.y = MemberMatrix(Int(y.unsafe_ptr()), N, 1, MEMBER_I32)
    call.classes = K
    try:
        _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except e:
        member_free(plan, call)
        raise e^
    return call.state


def _free(plan: MemberPlan, state: Int):
    var call = MemberCall(plan.route, state)
    member_free(plan, call)


def _proba32(plan: MemberPlan, state: Int, x: List[Float32]) raises -> List[Float32]:
    """A member's predict_proba (N x K), float64 rounded word by word to float32 (the door's admission)."""
    var call = member_call_of(plan, state)
    call.flags = MEMBER_OP_PREDICT_PROBA
    _ = member_call(plan.member, MEMBER_OP_OUTPUTS, call)
    var words = List[Float32](length=N * K, fill=0.0)
    call.x = MemberMatrix(Int(x.unsafe_ptr()), N, D)
    if call.out_dtype == MEMBER_F64:
        var wide = List[Float64](length=N * K, fill=0.0)
        call.dst = MemberMatrix(Int(wide.unsafe_ptr()), N, K, MEMBER_F64)
        _ = member_call(plan.member, MEMBER_OP_PREDICT_PROBA, call)
        for i in range(N * K):  # small-loop(oracle: the door's float32 admission)
            words[i] = wide[i].cast[DType.float32]()
        _ = wide^
    else:
        call.dst = MemberMatrix(Int(words.unsafe_ptr()), N, K, MEMBER_F32)
        _ = member_call(plan.member, MEMBER_OP_PREDICT_PROBA, call)
    return words^


def _meta_proba(plan: MemberPlan, state: Int, x: List[Float32]) raises -> List[Float64]:
    var got = List[Float64](length=N * K, fill=-7.0)
    var call = member_call_of(plan, state)
    call.x = MemberMatrix(Int(x.unsafe_ptr()), N, D)
    call.dst = MemberMatrix(Int(got.unsafe_ptr()), N, K, MEMBER_F64)
    _ = member_call(plan.member, MEMBER_OP_PREDICT_PROBA, call)
    return got^


def _meta_codes(plan: MemberPlan, state: Int, x: List[Float32]) raises -> List[Int32]:
    var got = List[Int32](length=N, fill=Int32(-1))
    var call = member_call_of(plan, state)
    call.x = MemberMatrix(Int(x.unsafe_ptr()), N, D)
    call.dst = MemberMatrix(Int(got.unsafe_ptr()), N, 1, MEMBER_I32)
    _ = member_call(plan.member, MEMBER_OP_PREDICT, call)
    return got^


def _same(a: List[Float64], b: List[Float64], what: String) raises:
    require(len(a) == len(b), what + ": lengths differ")
    for i in range(len(a)):  # small-loop(oracle: every word)
        require(a[i] == b[i], what + " word " + String(i) + ": META " + String(a[i]) + " != door " + String(b[i]))


def _same_i32(a: List[Int32], b: List[Int32], what: String) raises:
    require(len(a) == len(b), what + ": lengths differ")
    for i in range(len(a)):  # small-loop(oracle: every code)
        require(a[i] == b[i], what + " code " + String(i) + ": META " + String(a[i]) + " != door " + String(b[i]))


def _iota() -> List[Int32]:
    var cols = List[Int32](length=K, fill=Int32(0))
    for c in range(K):  # small-loop(fixture)
        cols[c] = Int32(c)
    return cols^


def _door_vote(pa: List[Float32], pb: List[Float32], wa: Float64, wb: Float64, x: List[Float32],
               mut proba: List[Float64], mut codes: List[Int32]) raises:
    """The door's soft-vote words over two members' float32 probability blocks, with the route row's glue."""
    var cols = _iota()
    var rows = VoteRows(Int(x.unsafe_ptr()), N, D)
    var door: List[VoteMember] = [VoteMember(Int(pa.unsafe_ptr()), K, Int(cols.unsafe_ptr()), wa),
                                  VoteMember(Int(pb.unsafe_ptr()), K, Int(cols.unsafe_ptr()), wb)]
    _ = vote_soft_run(meta_route_glue(), rows, door, K, Int(proba.unsafe_ptr()))
    var acc = List[Float64](length=N * K, fill=0.0)
    _ = vote_codes_run(meta_route_glue(), rows, door, K, True, Int(acc.unsafe_ptr()), Int(codes.unsafe_ptr()))
    _ = acc^
    _ = cols^


def _vote_by_admit(var a: MemberPlan, var b: MemberPlan, wa: Float64, wb: Float64) raises -> MemberPlan:
    """A soft VotingClassifier plan made by the C admission: the two nested plans through `meta_nested_of_plan`,
    the C `_finish` through `meta_admit_plan` (no cv, no worker bound, not serving)."""
    var nested = List[MetaNested]()
    nested.append(meta_nested_of_plan(a^))
    nested.append(meta_nested_of_plan(b^))
    var weights: List[Float64] = [wa, wb]
    var plan = meta_admit_plan(META_VOTE_CLASSIFIER, 1.0, 0, 0, False, nested, weights^, List[Int](),
                               List[Float64](), List[List[Int32]](), List[List[Int32]]())
    plan.classes = K
    return plan^


def check_no_python_image() raises:
    var refused = False
    try:
        _ = xt_ref(TreesEntryKey(Int(GLOBAL_NUMERIC_MODE), 0))
    except e:
        refused = "provider is not published" in String(e)
    require(refused, "the x_trees glue table is published in this process: the check would not prove a fit "
        + "without a Python image")


def check_route_row() raises:
    var plan = meta_route(MEMBER_FAMILY_ENSEMBLE, MEMBER_ROUTE_DEVICE_DEFAULT, MEMBER_ROUTE_MODE_DEFAULT, -1)
    require(plan.family == MEMBER_FAMILY_ENSEMBLE, "meta_route: family")
    require(plan.route.device == DEVICE_CPU and plan.route.vendor == 0, "meta_route: the CPU column")
    require(plan.route.mode == Int(GLOBAL_NUMERIC_MODE), "meta_route: the library's mode")
    require(plan.route.has_second, "meta_route: no glue in route.second")
    require(plan.route.second.word == entry_ref_word(Int(GLOBAL_NUMERIC_MODE), 0, XT_OP_COUNT),
            "meta_route: the glue's layout word is not xt_ref's")
    var refused = String("")
    try:
        _ = meta_route(MEMBER_FAMILY_SEARCH, MEMBER_ROUTE_DEVICE_DEFAULT, MEMBER_ROUTE_MODE_DEFAULT, -1)
    except e:
        refused = String(e)
    require("is not one of the META families these rows route" in refused,
            "meta_route(40): not refused in the row's words: " + refused)
    var entries = meta_route_entries()
    require(not entries.metric.ranges and entries.metric.output_ranges and not entries.metric.store,
            "meta_route_entries: the host metric route's flags are not the host image's")
    require(not entries.prep.has_out and not entries.prep.dev_store, "meta_route_entries: host x_prep flags")
    require(not entries.split.ranges and not entries.split.store, "meta_route_entries: host split route flags")


def check_vote_by_admit() raises:
    var x = _x()
    var y = _codes()
    # the door's words: the members fitted directly, their float32 blocks voted
    var a = _logistic(1.0)
    var b = _logistic(0.25)
    var sa = _fit(a, x, y)
    var sb = _fit(b, x, y)
    var pa = _proba32(a, sa, x)
    var pb = _proba32(b, sb, x)
    var want = List[Float64](length=N * K, fill=0.0)
    var want_codes = List[Int32](length=N, fill=Int32(0))
    _door_vote(pa, pb, 1.0, 2.0, x, want, want_codes)
    _free(a, sa)
    _free(b, sb)
    # the META made by the C admission, fitted twice
    var meta = _vote_by_admit(_logistic(1.0), _logistic(0.25), 1.0, 2.0)
    require(meta.route.has_second, "the admitted META plan carries no glue")
    require(meta.member.can(MEMBER_CAN_PREDICT_PROBA), "the admitted META plan has no family union")
    var first = _fit(meta, x, y)
    var got = _meta_proba(meta, first, x)
    _same(got, want, "admitted soft vote predict_proba")
    _same_i32(_meta_codes(meta, first, x), want_codes, "admitted soft vote predict")
    var second = _fit(meta, x, y)
    _same(_meta_proba(meta, second, x), got, "admitted soft vote, second fit")
    _free(meta, first)
    _free(meta, second)
    meta_admit_release(meta)
    _ = pa^
    _ = pb^
    _ = x^
    _ = y^


def check_owned_clones() raises:
    var x = _x()
    var y = _codes()
    # the door's words: an inner vote fitted directly (its float64 probabilities rounded to float32, the door's
    # admission of a nested block) and a logistic member, voted with weights 1.0 and 1.0
    var inner_door = _vote_by_admit(_logistic(1.0), _logistic(0.25), 1.0, 2.0)
    var si = _fit(inner_door, x, y)
    var wide = _meta_proba(inner_door, si, x)
    var pa = List[Float32](length=N * K, fill=0.0)
    for i in range(N * K):  # small-loop(oracle: the door's float32 admission of a float64 block)
        pa[i] = wide[i].cast[DType.float32]()
    var c = _logistic(0.5)
    var sc = _fit(c, x, y)
    var pc = _proba32(c, sc, x)
    var want = List[Float64](length=N * K, fill=0.0)
    var want_codes = List[Int32](length=N, fill=Int32(0))
    _door_vote(pa, pc, 1.0, 1.0, x, want, want_codes)
    _free(inner_door, si)
    _free(c, sc)
    meta_admit_release(inner_door)
    # the outer META over a CLONE of a fresh inner admission, the inner released before the outer fit
    var inner = _vote_by_admit(_logistic(1.0), _logistic(0.25), 1.0, 2.0)
    var nested = List[MetaNested]()
    nested.append(meta_nested_of_plan(inner.copy()))
    require(len(nested[0].owned) == 1, "the nested META plan was not cloned")
    var clone = nested[0].owned[0]
    require(clone != meta_admit_handle(inner), "the clone is the inner entry itself")
    nested.append(meta_nested_of_plan(_logistic(0.5)))
    meta_admit_release(inner)
    var weights: List[Float64] = [1.0, 1.0]
    var outer = meta_admit_plan(META_VOTE_CLASSIFIER, 1.0, 0, 0, False, nested, weights^, List[Int](),
                                List[Float64](), List[List[Int32]](), List[List[Int32]]())
    outer.classes = K
    require(len(nested[0].owned) == 0, "the outer entry did not adopt the clone")
    var state = _fit(outer, x, y)
    _same(_meta_proba(outer, state, x), want, "outer vote over the cloned inner, predict_proba")
    _same_i32(_meta_codes(outer, state, x), want_codes, "outer vote over the cloned inner, predict")
    _free(outer, state)
    meta_admit_release(outer)
    var released = String("")
    try:
        _ = meta_plan_clone(clone)
    except e:
        released = String(e)
    require("was released" in released, "the outer release left its clone live: " + released)
    _ = pa^
    _ = pc^
    _ = wide^
    _ = x^
    _ = y^


def check_cap_and_serves() raises:
    require(meta_admit_cap(3) == 3, "n_jobs=3")
    require(meta_admit_cap(-1) == 0, "n_jobs=-1 (None)")
    require(meta_admit_cap(0) == 0, "n_jobs=0")
    require(meta_admit_cap(-2) == max(native_unit_cores() - 1, 1), "n_jobs=-2")
    var leaf = meta_nested_of_plan(_logistic(1.0))
    require(leaf.classifier(), "a LogisticRegression member is a classifier kind")
    var needs = MEMBER_CAN_FIT | MEMBER_CAN_PREDICT
    require(meta_nested_serves(leaf, needs, True), "a classifier leaf serves a classifier meta-estimator")
    require(not meta_nested_serves(leaf, needs, False), "a classifier leaf served a regressor meta-estimator")
    require(not meta_nested_serves(leaf, MEMBER_CAN_FIT, False),
            "THE TARGET-FREE rule took a classifier leaf for a regressor meta-estimator")
    # Audit p3-e0-audit: the door matches a leaf by its CLASS type first (bindings/member_ensemble_boundary_door.mojo
    # :433-434 `plan["classifier"]`), then by the kind mask (:487). A SelectKBest(f_classif) is a transformer class
    # whose kind reads class codes (core/select_member.mojo:1101-1103: MEMBER_CAN_CLASSIFIER): for a classifier
    # meta-estimator's fit-only admission the door takes the TARGET-FREE path (:455-467), which needs
    # MEMBER_IGNORES_Y (a selector reads y): not served; for a regressor meta-estimator the kind's classifier bit
    # differs (:487): not served.
    var select_plan = MemberPlan()
    select_plan.family = MEMBER_FAMILY_SELECT
    var select = MetaNested(select_plan^, MEMBER_CAN_FIT | MEMBER_CAN_TRANSFORM | MEMBER_CAN_CLASSIFIER)
    select.type_classifier = False
    require(not meta_nested_serves(select, MEMBER_CAN_FIT, True),
            "a transformer class with a class-code kind served a classifier meta-estimator's fit (not target-free)")
    require(not meta_nested_serves(select, MEMBER_CAN_FIT, False),
            "a class-code kind served a regressor meta-estimator")
    # THE TARGET-FREE MEMBER (:430, :455-467): a NearestNeighbors-like leaf (not a classifier class, its fit reads no
    # target) serves a classifier meta-estimator's FIT-ONLY admission, and nothing that needs predict.
    var free_plan = MemberPlan()
    free_plan.family = MEMBER_FAMILY_NEIGHBORS
    var target_free = MetaNested(free_plan^, MEMBER_CAN_FIT | MEMBER_IGNORES_Y)
    require(not target_free.classifier(), "a kind without MEMBER_CAN_CLASSIFIER defaults to a non-classifier class")
    require(meta_nested_serves(target_free, MEMBER_CAN_FIT, True),
            "THE TARGET-FREE rule refused a fit-only leaf whose fit reads no target")
    require(not meta_nested_serves(target_free, MEMBER_CAN_FIT | MEMBER_CAN_PREDICT, True),
            "THE TARGET-FREE rule served a leaf for a predicting classifier meta-estimator")


def _priced_leaf() raises -> MetaNested:
    """A LogisticRegression of max_iter 1000, its family stated (the price reads it)."""
    var plan = _logistic(1.0)
    plan.family = MEMBER_FAMILY_LOGISTIC
    return meta_nested_of_plan(plan^)


def check_nested_price() raises:
    """The words a META's admission writes behind its own six (lane w969; core/member_fit_work.mojo), by hand. A pass of a linear
    model is n (4 d + 32) operations and 1,000 iterations are priced as 500 passes; an answer is n (4 d + 32)."""
    # a stack of one base under four folds and its final estimator: 5 fits and 1
    var nested = List[MetaNested]()
    nested.append(_priced_leaf())
    nested.append(_priced_leaf())
    var kinds: List[Int] = [STACK_PROBA]
    var plan = meta_admit_plan(META_STACK_CLASSIFIER, 0.0, 4, 0, False, nested, List[Float64](), kinds^,
                               List[Float64](), List[List[Int32]](), List[List[Int32]]())
    require(len(plan.params) == META_PARAM_COUNT, "the price is not behind the plan's six words")
    # 256 x 4: 6 x 500 x 256 x 48; the same on 256 times the rows; two answers of 256 x 48, and of 256 x (4 x 256 + 32)
    require(plan.params[6] == 36864000.0, "few rows, few columns: " + String(plan.params[6]))
    require(plan.params[7] == 9437184000.0, "many rows, few columns: " + String(plan.params[7]))
    require(plan.params[10] == 24576.0, "the answers over few columns: " + String(plan.params[10]))
    require(plan.params[11] == 540672.0, "the answers over many columns: " + String(plan.params[11]))
    # (read through its logarithm: within one part in a thousand)
    var price = member_fit_work(MEMBER_FAMILY_ENSEMBLE, plan.params, 256, 4)
    require(abs(price - 36864000) < 36864, "the price read back: " + String(price))
    meta_admit_release(plan)
    # a FrozenEstimator: used as it was fitted, so a fit of it is no work and an answer is one of the model's
    var given = List[MetaNested]()
    given.append(_priced_leaf())
    var frozen = meta_admit_plan(META_FROZEN, 0.0, 0, 0, False, given, List[Float64](), List[Int](), List[Float64](),
                                 List[List[Int32]](), List[List[Int32]]())
    require(frozen.params[6] == 0.0 and frozen.params[10] == 12288.0, "a frozen estimator's words")
    require(member_fit_work(MEMBER_FAMILY_ENSEMBLE, frozen.params, 100000, 50) == 1, "a frozen estimator's fit")
    meta_admit_release(frozen)
    # a OneVsRest: priced for one clone, which a fit of five classes makes five times (the stack above makes none a class)
    require(plan.params[12] == 0.0, "a stack's word of what it clones for")
    var binary = List[MetaNested]()
    binary.append(_priced_leaf())
    var rest = meta_admit_plan(META_OVR, 0.0, 0, 0, False, binary, List[Float64](), List[Int](), List[Float64](),
                               List[List[Int32]](), List[List[Int32]]())
    require(rest.params[6] == 6144000.0 and rest.params[12] == 2.0, "a OneVsRest's words")
    var five = member_fit_work(MEMBER_FAMILY_ENSEMBLE, rest.params, 256, 4, 0, 5)
    require(abs(five - 30720000) < 30720, "five classes: " + String(five))
    meta_admit_release(rest)


def test_p3_e0_meta_admit() raises:
    # case 1 first and alone: no case may publish, and none does (module note)
    check_no_python_image()
    def run_case(which: Int) raises:
        if which == 0:
            check_no_python_image()
        elif which == 1:
            check_route_row()
        elif which == 2:
            check_vote_by_admit()
        elif which == 3:
            check_owned_clones()
        elif which == 4:
            check_nested_price()
        else:
            check_cap_and_serves()
    check_cases("p3_e0_meta_admit", CASES, run_case)
    check_no_python_image()  # and still none after every fit


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
