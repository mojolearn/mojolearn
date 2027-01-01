# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ADABOOST FIT'S TYPED VALUES (lane untangle3, 2026-12-09: SPLIT out of xtrees/trees_ada_fit_run.mojo with
their statements unchanged; that module imports them back). The META member (ensemble/ensemble_member.mojo `_fit_ada`)
builds `AdaFitPlan`, reads `AdaFitResult` and releases its rounds with the two release helpers; the AdaBoost admission
(ensemble/meta_admit_boost.mojo) names the seed word. They name these, not the RUN: the RUN (`ada_fit_run`, the
boosting rounds' loop) is compiled in the trees unit and reached once per AdaBoost fit through
xtrees/seam_ada_fit.mojo, so the meta unit compiles none of the forest member's run (core/seam_ids_u3.mojo).

(`AdaFitPlan.units` is the member set of a base that is no tree: core/member_set_run.mojo, which both units compile
already.) Words, two structs and three small host helpers (the release paths and the deviance target check's extreme, called
once per fit or per bagging member, never per row): no member store, no state.
"""
from core.entry_table import EntryRef
from core.fit_loop_clock import FitLoop
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.abi.abi_core import MemberPlan, member_call_of, member_free
from core.member_dtypes import MEMBER_F32, MEMBER_I32
from core.device_route import DeviceRoute
from core.io.io_core import member_handoff_new
from core.io.io_columns import member_identity_columns
from core.member_predict_dst import MemberLeft, member_left_keep
from core.member_set_run import MemberSetRun
from core.member_admit_words import FM_HEAD
from core.label_weights_native_api import LabelWeightsDriver
from ensemble.forest_calls import xf_export_release
from ensemble.forest_config_run import ForestConfig, FOREST_TARGET_ANY

#: The member seed's parameter slot (`random_state`) in the RF layout
#: (`_rf_config`: rows, cols, classes, n_estimators, max_depth, max_leaves,
#: fraction, n_bins, min_samples_leaf, min_samples_split,
#: min_impurity_decrease, bootstrap, max_samples, random_state, ...). The
#: members of one fit differ only there (`_member_like`).
comptime ADA_SEED_SLOT = 13
#: The seed slot's three words in a forest member's MEMBER_OP_NEW parameters
#: (core/forest_member_run.mojo: `FM_HEAD` head words, then three per slot:
#: the int reading's Int64 bits, the float reading, the no-reading flag).
#: Slot 13 is `random_state` in the ET layout too (`_et_config`), so one word
#: serves RandomForest, DecisionTree, ExtraTrees and a random-splitter
#: tree's inner forest.
comptime ADA_MEMBER_SEED_WORD = FM_HEAD + 3 * ADA_SEED_SLOT


struct AdaFitPlan(Movable):
    """One AdaBoost fit as typed values (see the module docstring).

    Addresses: `x` the row-major float32 X (n x d), `xcm` its column-major
    copy (classifier only; the fit without a session reads it, and the member
    rounds' fits with MEMBER_X_F_ORDER: lane p3-e1b SHARED NEED 5), `codes` the
    int32 class codes 0..k-1 (classifier), `y` the float32 targets
    (regressor), `class_rows` the float32 class_weight row weights (0: none),
    `weights` the float64 boosting weights (n words, rescaled in place). The
    door keeps every buffer alive until `ada_fit_run` returns."""
    var classifier: Bool
    var n: Int
    var d: Int
    var k: Int
    var rounds: Int
    var rate: Float64
    var seed: Int
    var loss: Int
    #: the `tree_base` word of the steps: the base is a DecisionTree*
    var tree_base: Int
    var config: ForestConfig
    var glue: EntryRef
    var forest: EntryRef
    var caps: Int
    var session: Int
    var device_rounds: Bool
    #: the member's predict engine words (`ForestState`)
    var fast: Bool
    var groves: Bool
    #: the squared_error criterion code (the session fits only that criterion)
    var squared: Int
    var x: Int
    var xcm: Int
    var codes: Int
    var y: Int
    var class_rows: Int
    var weights: Int
    var multiply: Optional[LabelWeightsDriver]
    #: member rounds (module docstring): the admitted base's member plan
    #: (its seed words rewritten per round) and the regressor's target need
    #: (`forest_target_need` of `config`, which then holds the base's (or
    #: its inner forest's) configuration for the check's words)
    var member_route: Bool
    var member_plan: MemberPlan
    var target_need: Int
    #: THE UNIT ROUNDS, the member rounds of a base that is no tree (`unit_rounds`): round `it` is fitted as unit `it` of
    #: `units` (admitted by the caller, one unit a round over this fit's X and targets), which reads `round_weights` (a
    #: classifier: n float32 weights that sum to one) or `round_rows` (a regressor: the n drawn rows), rewritten each round
    var unit_rounds: Bool
    var units: MemberSetRun
    var round_weights: List[Float32]
    var round_rows: List[Int32]
    #: THE ROUNDS IN SLOTS (lane w1177; xtrees/trees_ada_fit_run.mojo), where `x`, `codes` or `y`, and `weights` are words of
    #: slots (`there`): what every round rewrites, one slot each for the whole fit, which the fit owns (`round_slots`): the
    #: float32 weights (a classifier), or the drawn row numbers, those rows of X and their targets (a regressor), with the
    #: column numbers of the gather; `class_words` the class_weight's float32 word a class (empty: none)
    var round_slots: List[MemberLeft]
    var slot_weights: Int
    var slot_rows: Int
    var slot_x: Int
    var slot_y: Int
    var columns: List[Int32]
    var class_words: List[Float32]
    #: (lane w1196) a classifier's member reads its weights on the host: each round's come home into `round_weights`, counted
    var weights_home: Bool

    def __init__(out self, classifier: Bool, n: Int, d: Int, k: Int, rounds: Int, rate: Float64, seed: Int,
                 var config: ForestConfig, glue: EntryRef, forest: EntryRef, caps: Int, session: Int):
        self.classifier = classifier
        self.n = n
        self.d = d
        self.k = k
        self.rounds = rounds
        self.rate = rate
        self.seed = seed
        self.loss = 0
        self.tree_base = 1
        self.config = config^
        self.glue = glue.copy()
        self.forest = forest.copy()
        self.caps = caps
        self.session = session
        self.device_rounds = False
        self.fast = False
        self.groves = False
        self.squared = -1
        self.x = 0
        self.xcm = 0
        self.codes = 0
        self.y = 0
        self.class_rows = 0
        self.weights = 0
        self.multiply = None
        self.member_route = False
        self.member_plan = MemberPlan()
        self.target_need = FOREST_TARGET_ANY
        self.unit_rounds = False
        self.units = MemberSetRun(0, 0, 0, MEMBER_F32, MEMBER_I32)
        self.round_weights = List[Float32]()
        self.round_rows = List[Int32]()
        self.round_slots = List[MemberLeft]()
        self.slot_weights = 0
        self.slot_rows = 0
        self.slot_x = 0
        self.slot_y = 0
        self.columns = List[Int32]()
        self.class_words = List[Float32]()
        self.weights_home = False

    def there(self) -> Bool:
        """The rounds' weights are the words of a slot, and so are X and the targets."""
        return self.weights < 0

    def slots_made(mut self, route: DeviceRoute) raises:
        """The slots that the member rounds of a fit in slots rewrite (`round_slots`). Once per fit, before the first."""
        if self.classifier:
            self.slot_weights = member_left_keep(self.round_slots, member_handoff_new(route, self.n, 1))
            return
        self.slot_rows = member_left_keep(self.round_slots, member_handoff_new(route, self.n, 1, MEMBER_I32))
        self.slot_x = member_left_keep(self.round_slots, member_handoff_new(route, self.n, self.d))
        self.slot_y = member_left_keep(self.round_slots, member_handoff_new(route, self.n, 1))
        self.columns = member_identity_columns(self.d)


struct AdaFitResult(Movable):
    """The kept rounds, in round order (member j holds `_sub_seed(seed, j)`):
    each round's owned export handle, its estimator weight and error.
    `launched` marks a fit without a session (its export keeps the forest
    door's export selection); the others export "into". On the member
    route `handles` are the kept member STATES (`members` True) and
    `notices` the fit notice words of every fitted member round, in round
    order (the DecisionTree rounds have none)."""
    var handles: List[Int]
    var alphas: List[Float64]
    var errors: List[Float64]
    var launched: Bool
    var members: Bool
    var notices: List[Float64]
    # The fit loop record (lane alm-left, 2026-11-24; core/fit_loop_clock.mojo;
    # the estimator's `fit_loop_`): the boosting rounds the loop ran (kept or
    # not) and the loop region's time.
    var loop: FitLoop

    def __init__(out self):
        self.handles = List[Int]()
        self.alphas = List[Float64]()
        self.errors = List[Float64]()
        self.launched = False
        self.members = False
        self.notices = List[Float64]()
        self.loop = FitLoop.empty()


def ada_release_handles(forest: EntryRef, mut handles: List[Int]):
    """Release every owned export handle (non-raising: error paths)."""
    for i in range(len(handles)):  # small-loop(kept rounds: at most n_estimators handles, error path only)
        try:
            xf_export_release(forest, handles[i])
        except:
            pass
    handles = List[Int]()


def ada_release_members(plan: MemberPlan, mut states: List[Int]):
    """Free every kept member state (non-raising: error paths and the PACK)."""
    for i in range(len(states)):  # small-loop(kept rounds: at most n_estimators states, error path only)
        if states[i] != 0:
            try:
                var call = member_call_of(plan, states[i])
                member_free(plan, call)
            except:
                pass  # non-raising release: a state whose call cannot be rebuilt is left to the process
    states = List[Int]()


def ada_target_extreme(src: Int, rows: Int, largest: Bool) -> Float64:
    """`_extreme` for another caller of the deviance target check (lane p3-e0b: core/ensemble_member.mojo
    `_bag_target_check`, a BaggingRegressor's members): one body of the statistics."""
    return _extreme(src, rows, largest)


def _extreme(src: Int, rows: Int, largest: Bool) -> Float64:
    """The smallest (or largest) of `rows` >= 1 finite float32 words at
    `src` (the forest door's `reduce_stat`): per-task extremes, then theirs
    (any order gives the same value), split over the host workers."""
    var tasks = host_predict_task_count_work(rows, rows)
    var chunk = host_predict_chunk(rows, tasks)
    var source = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=src)
    var tops = List[Float32](length=max(tasks, 1), fill=source[unsafe_offset=0])
    var top_words = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(tops.unsafe_ptr()))

    def task(unit: Int) {imm source, imm top_words, imm chunk, imm rows, imm largest}:
        var first = unit * chunk
        var last = min(first + chunk, rows)
        if first >= last:
            return
        var top = source[unsafe_offset=first]
        for i in range(first + 1, last):  # native data loop (one host task's rows)
            if (source[unsafe_offset=i] > top) if largest else (source[unsafe_offset=i] < top):
                top = source[unsafe_offset=i]
        top_words[unsafe_offset=unit] = top

    host_parallelize(task, tasks)
    var best = tops[0]
    for t in range(1, len(tops)):  # small-loop(tasks): one extreme per host task
        if (tops[t] > best) if largest else (tops[t] < best):
            best = tops[t]
    return Float64(best)
