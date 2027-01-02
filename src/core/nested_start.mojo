# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ESTIMATOR A BOOSTING STARTS FROM (lane w1072): the caller's side. GradientBoostingClassifier / Regressor(init=<an
estimator>) fits a copy of that estimator on the fit's rows, and its predictions are where every row's scores start
(gbdt/gbdt_member.mojo THE START; sklearn/ensemble/_gb.py `_init_state`, `_init_raw_predictions`).

THE FITTED COPY IS A STATE OF THE STATE TABLE, of any class (a pipeline, a search): it is fitted by the one fit body of
a state another state holds (core/held_state_fit.mojo), read as `init_`, saved whole in the holder's file and hashed by
its own digest. NOTHING WRITES IT AFTER ITS FIT (the holder's next cold fit makes another), so the copies of one fitted
booster SHARE it: each HOLDS it (core/member_state_table.mojo, counted), and the last one's release frees it. The
holder's export names it as MEMBER_BLOCK_HELD (core/member_held_block.mojo).

THE CAUSAL LEARNERS' MODELS (follow-up w1073b): a DRLearner's, an IPWEstimator's and the meta-learners' propensity and outcome
models of any class are fitted and asked by the same operations (causal/given_models.mojo). Each learner holds an unfitted copy
of its own (`nested_start_open`), whose fitted copies it holds for as long as its effect reads them.

THE LATE ENTRY, as core/nested_regressor.mojo: the copy and its fit need the resolver, which imports the holder's member,
so the holder calls ensemble/nested_start_entry.mojo `nested_start_v1` through the late-bound slot
(core/member_late_entry.mojo), published by core/member_state_ops.mojo before a state that names such an estimator is
fitted or loaded.

A leaf: no member, no route. One late-entry read (a lock and a scan of a few entries) per call, never per row or tree."""
from core.entry_table import EntryRef, entry_ref_call
from core.abi.abi_core import MemberPlan, member_block_view, MEMBER_BLOCK_FAMILY
# lane w1443: the fits of a set
from core.abi.abi_core import MEMBER_OP_CAPABILITIES, MEMBER_OP_FIT, MemberCall, member_call, member_call_of
from core.abi.abi_members import MEMBERS_ALONE, MEMBERS_FAILED, MemberFitMembers, member_fit_members
from core.abi.abi_reads import MEMBER_READS_MEMBERS
from core.device_route import DEVICE_CPU
from core.member_dtypes import MEMBER_I64
from core.nested_regressor import nested_regressor_copy
from core.member_families import MEMBER_FAMILY_GBDT, MEMBER_FAMILY_LINEAR_EXT
from core.member_held_block import MEMBER_BLOCK_HELD
from core.member_late_entry import member_late_entry
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_ESTIMATOR
from core.seam_words import seam_word  # the read of one word of a span (the held handle, an int64 word)

#: the late-bound slot's key (core/nested_clusterer.mojo NESTED_CLUSTERER_LATE_KEY names the others)
comptime NESTED_START_LATE_KEY = -1009
#: addresses [X, y, the sample weights or 0], ints [the caller's estimator, n, d, the class count (0: y is float32
#: targets, else int32 class codes)] -> the fitted copy, held once by the caller. Each address is a host one or a hand-off
#: slot's word
comptime NESTED_START_FIT = 1
#: addresses [X, the float32 n x cols answer], ints [the fitted copy, n, d, cols, NESTED_ANSWER_*'s bits] -> the
#: call's `crossed`. X and the answer are host addresses or hand-off slots' words
comptime NESTED_START_ANSWER = 2
#: the bits of its last word (`nested_start_answer`)
comptime NESTED_ANSWER_PROBABILITIES = 1
comptime NESTED_ANSWER_MISSING = 2
#: ints [the fitted copy]: held once more; refused when it is gone
comptime NESTED_START_HOLD = 3
#: ints [the fitted copy]: one holder lets go, the last one's release frees it
comptime NESTED_START_DROP = 4
#: ints [the fitted copy] -> a new fitted state of its own, the caller's (`init_`)
comptime NESTED_START_COPY = 5
#: ints [the caller's estimator] -> an unfitted copy of it, held once by the caller, which may then free or change theirs
comptime NESTED_START_OPEN = 6
#: ints [NESTED_LINEAR_*], floats [its settings] -> an unfitted linear model with them, held once by the caller
comptime NESTED_START_LINEAR = 7
#: ints [an estimator] -> what its class answers (core/member_abi.mojo MEMBER_CAN_* and MEMBER_DEVICE_*)
comptime NESTED_START_MASK = 8
#: ints [an estimator] -> 1 where copies of it may be made, fitted and asked on several host threads at once, else 0
comptime NESTED_START_APART = 9
#: ints [an estimator] -> what NESTED_START_FIT reads in hand-off slots for it, NESTED_SLOT_* bits; an array given in a slot
#: that its bit does not name is brought home once, counted
comptime NESTED_START_SLOTS = 10
#: X and, beside it, y (float32 targets, or int32 class codes)
comptime NESTED_SLOT_TARGETS = 1
#: and the float32 sample weights
comptime NESTED_SLOT_WEIGHTS = 2
#: addresses [a `NestedFitSet`]: THE FITS OF A SET (below), those not made ready yet; asked by `nested_start_fit_set`, and, at
#: a fit's own member call, by `nested_fit_call`
comptime NESTED_START_SET = 11
#: ints [an estimator] -> 1 where its kind fits several members in one operation (core/abi/abi_members.mojo), else 0
comptime NESTED_START_TOGETHER = 12
#: a LogisticRegression: C, tol, max_iter, fit_intercept (0 / 1), its penalty (0 None, 1 'l1', 2 'l2')
comptime NESTED_LINEAR_LOGISTIC = 0
#: a LinearRegression: fit_intercept
comptime NESTED_LINEAR_OLS = 1
comptime NESTED_LINEAR_WORDS = 5  # the most settings one takes
#: the blocks (MEMBER_BLOCK_FAMILY + these) by which a causal learner names the fitted models it holds, k x 2 int64 [clone, state]
#: (causal/causal_member.mojo `_export`): its outcome, effect and final models, and a DRLearner's featurizer
comptime CAUSAL_HELD_MODELS = 48
comptime CAUSAL_HELD_FEATURIZER = 49


def _run(operation: Int, addresses: List[Int], ints: List[Int]) raises -> Int:
    return _run_with(operation, addresses, ints, List[Float64]())


def _run_with(operation: Int, addresses: List[Int], ints: List[Int], floats: List[Float64]) raises -> Int:
    var entry = EntryRef(member_late_entry(NESTED_START_LATE_KEY, String("boosting start")), 0)
    return entry_ref_call(entry, operation, addresses, ints, floats)


def nested_start_open(estimator: Int) raises -> Int:
    """An unfitted copy of the live state `estimator`, which `nested_start_fit` takes any number of times; the caller holds
    it (`nested_start_drop`)."""
    return _run(NESTED_START_OPEN, List[Int](), [estimator])


def nested_start_linear(which: Int, settings: List[Float64]) raises -> Int:
    """The same of a linear model no caller made (`which`: NESTED_LINEAR_*)."""
    return _run_with(NESTED_START_LINEAR, List[Int](), [which], settings)


def nested_start_mask(estimator: Int) raises -> Int:
    return _run(NESTED_START_MASK, List[Int](), [estimator])


def nested_start_slots(estimator: Int) raises -> Int:
    """What `nested_start_fit` of this estimator reads in hand-off slots (NESTED_SLOT_*), given each array's word
    (core/fold_x_word.mojo); 0 on a CPU column. Once per fit."""
    return _run(NESTED_START_SLOTS, List[Int](), [estimator])


def nested_start_apart(estimator: Int) raises -> Bool:
    """Whether `nested_start_fit`, `nested_start_answer` and `nested_start_drop` of this estimator may run on several host
    threads at once (ensemble/nested_start_entry.mojo `_apart`)."""
    return _run(NESTED_START_APART, List[Int](), [estimator]) != 0


def nested_start_fit(estimator: Int, x: Int, y: Int, weights: Int, n: Int, d: Int, classes: Int) raises -> Int:
    """A copy of the live state `estimator` fitted on the rows; the caller holds it (`nested_start_drop`)."""
    return _run(NESTED_START_FIT, [x, y, weights], [estimator, n, d, classes])


# ---------------------------------------------------------------- the fits of a set (lane w1443)
#
# SEVERAL NESTED FITS, THEIR MEMBERS FITTED TOGETHER. A nested fit is the host door's (core/member_host_door.mojo `_fit_steps`):
# casts, admission, labels, options, THE MEMBER'S OWN FIT, and what the record keeps of it. The family's operation of several
# members takes the member calls themselves, which a fit has made ready only when it stands at its member call, with every
# word the call names on its own frame. So a set's fits are made ready ONE INSIDE ANOTHER: fit 0 goes to its member call
# (`nested_fit_call`), which, before it calls, has the next fit made ready, and so on; at the last one every call stands,
# and the operation is asked once for those of one kind (`nested_fit_set_run`). Then each fit, the last first, finds its member
# answered (or calls it itself, where it was left alone) and ends as it always does. No fit is taken apart: each runs its
# lone fit's statements in their order, on its own frame, and no two of them share a word they write.
# A FIT THAT DOES NOT STAND AT SUCH A CALL (a refusal before it; a meta-estimator's, whose fits are its members') is over
# when it returns, and the next is made ready after it. A member's own refusal is raised at its call, in its own fit.
# DEPTH: a frame of the door a fit, so a caller puts at most NESTED_SET_MOST in one set.
# NO STATIC RECURSION: the door reaches the next fit through the late entry, as the caller does.

#: the most fits of one set (the note above: a frame each)
comptime NESTED_SET_MOST = 16


struct NestedFitSet(Movable):
    """The fits of a set: per fit `nested_start_fit`'s words, and what came of it (`fitted`, 0 where `errors` says why not).
    The caller keeps every addressed word, and lets every fitted copy go (`nested_start_drop`)."""
    var estimators: List[Int]
    var x: List[Int]
    var y: List[Int]
    var weights: List[Int]
    var rows: List[Int]
    var cols: List[Int]
    var classes: List[Int]
    var fitted: List[Int]
    var errors: List[String]
    var at: Int  # the next fit to make ready
    var ran: Bool
    # the fits that stand at their member call, in their order: the call's and the plan's addresses, and the answer
    var calls: List[Int]
    var plans: List[Int]
    var status: List[Int32]
    var words: List[String]

    def __init__(out self):
        self.estimators = List[Int]()
        self.x = List[Int]()
        self.y = List[Int]()
        self.weights = List[Int]()
        self.rows = List[Int]()
        self.cols = List[Int]()
        self.classes = List[Int]()
        self.fitted = List[Int]()
        self.errors = List[String]()
        self.at = 0
        self.ran = False
        self.calls = List[Int]()
        self.plans = List[Int]()
        self.status = List[Int32]()
        self.words = List[String]()

    def add(mut self, estimator: Int, x: Int, y: Int, weights: Int, n: Int, d: Int, classes: Int):
        """One more fit, by `nested_start_fit`'s words."""
        self.estimators.append(estimator)
        self.x.append(x)
        self.y.append(y)
        self.weights.append(weights)
        self.rows.append(n)
        self.cols.append(d)
        self.classes.append(classes)
        self.fitted.append(0)
        self.errors.append(String(""))


comptime NestedFitSetAt = MutPointer[NestedFitSet, MutUntrackedOrigin]


def nested_start_together(estimator: Int) raises -> Bool:
    """Whether the estimator's kind fits several members in one operation: worth a set. Once per fit of the caller."""
    return _run(NESTED_START_TOGETHER, List[Int](), [estimator]) != 0


@no_inline
def nested_start_fit_set(mut fits: NestedFitSet) raises:
    """Every fit of the set, at most NESTED_SET_MOST (the note above). Raises no fit's refusal: it is in `errors`."""
    if len(fits.estimators) > NESTED_SET_MOST:
        raise Error("mojolearn: internal error (please report it): a set of nested fits is larger than its limit")
    _ = _run(NESTED_START_SET, [Int(MutPointer(to=fits))], List[Int]())


@no_inline
def nested_fit_call(fits: Int, plan: MemberPlan, mut call: MemberCall) raises:
    """The member's own FIT of a fit that is one of the set at address `fits`, in the host door's place for it: the rest of
    the set is made ready and the members are fitted together, then this one's refusal is raised, or, where it was left
    alone, its call is made."""
    var own = NestedFitSetAt(unsafe_from_address=fits)
    var place = len(own[].calls)
    own[].calls.append(Int(MutPointer(to=call)))
    own[].plans.append(Int(Pointer(to=plan)))
    own[].status.append(MEMBERS_ALONE)
    own[].words.append(String(""))
    _ = _run(NESTED_START_SET, [fits], List[Int]())
    if own[].status[place] == MEMBERS_FAILED:
        raise Error(own[].words[place])
    if own[].status[place] == MEMBERS_ALONE:
        _ = member_call(plan.member, MEMBER_OP_FIT, call)


def nested_fit_set_run(fits: Int):
    """The members that stand at their calls, asked of their families: one operation for each kind and route of two or more
    whose kind says it fits several (MEMBER_READS_MEMBERS). Never raises: a request refused leaves its members alone."""
    var own = NestedFitSetAt(unsafe_from_address=fits)
    var count = len(own[].calls)
    var taken = List[Bool](length=count, fill=False)
    for a in range(count):  # driver-loop: over the members ready (the kinds among them, two at most in a causal fit)
        if taken[a]:
            continue
        ref lead = MutPointer[MemberPlan, MutUntrackedOrigin](unsafe_from_address=own[].plans[a])[]
        var places = List[Int]()
        var calls = List[Int]()
        for b in range(a, count):  # small-loop(the members ready)
            ref plan = MutPointer[MemberPlan, MutUntrackedOrigin](unsafe_from_address=own[].plans[b])[]
            if (not taken[b] and plan.family == lead.family and plan.kind == lead.kind
                    and plan.route.device == lead.route.device and plan.route.mode == lead.route.mode
                    and plan.route.vendor == lead.route.vendor):
                taken[b] = True
                places.append(b)
                calls.append(own[].calls[b])
        if len(places) < 2 or lead.route.device == DEVICE_CPU:
            continue
        var status = List[Int32](length=len(places), fill=MEMBERS_ALONE)
        var words = List[String](length=len(places), fill=String(""))
        try:
            var first = MutPointer[MemberCall, MutUntrackedOrigin](unsafe_from_address=calls[0])
            var asked = member_call_of(lead, first[].state)
            _ = member_call(lead.member, MEMBER_OP_CAPABILITIES, asked)
            if (asked.reads & MEMBER_READS_MEMBERS) != 0:
                var request = MemberFitMembers(Int(calls.unsafe_ptr()), len(calls), Int(status.unsafe_ptr()),
                                               Int(words.unsafe_ptr()))
                member_fit_members(lead.member, lead.route, first[].state, request)
        except:
            continue  # (every member's own call)
        for k in range(len(places)):  # small-loop(the members asked)
            own[].status[places[k]] = status[k]
            own[].words[places[k]] = words[k].copy()
        _ = len(calls)  # read through its address by the request above


def nested_start_answer(fitted: Int, x: Int, n: Int, d: Int, cols: Int, probabilities: Bool, dst: Int,
                        missing: Bool = False) raises -> Int:
    """The fitted copy's predictions (or class probabilities) of the rows, float32 n x cols at `dst`. `missing`: the rows may
    hold missing values, which a tree looks for (core/abi/abi_finite.mojo MEMBER_X_NONFINITE). Answers how many
    steps of them came to host memory (core/member_abi.mojo `MemberCall.crossed`)."""
    return _run(NESTED_START_ANSWER, [x, dst],
                [fitted, n, d, cols, (NESTED_ANSWER_PROBABILITIES if probabilities else 0) | (NESTED_ANSWER_MISSING if missing else 0)])


def nested_start_hold(fitted: Int) raises:
    _ = _run(NESTED_START_HOLD, List[Int](), [fitted])


def nested_start_drop(fitted: Int):
    """Never raises (a holder's FREE never raises); nothing for 0."""
    if fitted == 0:
        return
    try:
        _ = _run(NESTED_START_DROP, List[Int](), [fitted])
    except:
        pass


def nested_start_copy(fitted: Int) raises -> Int:
    return _run(NESTED_START_COPY, List[Int](), [fitted])


def nested_start_of(plan: MemberPlan, state: Int) raises -> Int:
    """The fitted copy the boosting state `state` starts from, 0 for one that starts at a constant and for every other
    family (one compare). Asked once per save, digest or read of `init_`."""
    if plan.family != MEMBER_FAMILY_GBDT:
        return 0
    var view = member_block_view(plan, state, MEMBER_BLOCK_HELD)
    if view.rows * view.cols != 1 or view.dtype != MEMBER_I64 or view.data == 0:
        return 0
    return seam_word(view.data, 1, 0)


def causal_held_block(name: String) -> Int:
    """The block of a causal learner that names the fitted states attribute `name` shows (models_, models_final_, featurizer_;
    lane w1106g), 0 for any other attribute."""
    if name == "models_" or name == "models_final_":
        return MEMBER_BLOCK_FAMILY + CAUSAL_HELD_MODELS
    return MEMBER_BLOCK_FAMILY + CAUSAL_HELD_FEATURIZER if name == "featurizer_" else 0


def causal_held_pairs(plan: MemberPlan, state: Int, block: Int) raises -> List[Int]:
    """The fitted models a causal learner holds, as its block's int64 [clone, state] pairs, one after another: clone 0 a state of
    the state table, else a state of that clone's own (core/nested_regressor.mojo). Once per read of the attribute."""
    var view = member_block_view(plan, state, block)
    var pairs = List[Int]()
    for k in range(view.rows * 2):  # small-loop(the learner's few models)
        pairs.append(seam_word(view.data, view.rows * 2, k))
    return pairs^


def causal_held_copy(clone: Int, state: Int) raises -> Int:
    """One of them as a NEW fitted state, which the caller owns."""
    return nested_start_copy(state) if clone == 0 else nested_regressor_copy(clone, state)


def nested_start_named(family: Int, keys: List[String], values: List[SchemaValue]) -> Bool:
    """Whether these named values of a class of `family` give an estimator to start from. One compare for every other
    family, else a scan of the few named values; once per construction, set_params or load."""
    if family != MEMBER_FAMILY_GBDT:
        return False
    for k in range(min(len(keys), len(values))):  # small-loop(the named values)
        if keys[k] == "init":
            return values[k].kind == SCHEMA_VALUE_ESTIMATOR
    return False


def nested_fit_handles(family: Int, values: List[SchemaValue]) -> List[Int]:
    """The caller's estimators a class of `family`, no meta-estimator, copies at its own fits from their states as they
    then are: a boosting's `init`, a RANSACRegressor's `estimator`. Whoever keeps such a class's settings (the state
    itself, a meta-estimator over it, a copy of a fitted one) holds these, so a caller that freed them does not break the
    next fit. Two compares for every other family, else a scan of the few named values; once per construction, set_params
    or handle read."""
    var named = List[Int]()
    if family != MEMBER_FAMILY_GBDT and family != MEMBER_FAMILY_LINEAR_EXT:
        return named^
    for k in range(len(values)):  # small-loop(the named values)
        if values[k].kind == SCHEMA_VALUE_ESTIMATOR and len(values[k].handles) > 0 and values[k].handles[0] > 0:
            named.append(Int(values[k].handles[0]))
    return named^
