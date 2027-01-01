# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE META FAMILY'S WORDS AND TYPES, MODEL-FREE (lane split-seams-a, round 3, 2026-12-08): what the core's shared code
(the C entry, core/member_state_ops.mojo, core/member_host_params.mojo, core/member_meta_archive.mojo) names of the
META family without running a META member: the ENSEMBLE kinds and NEW words (moved unchanged from
core/ensemble_member.mojo), the nested clone and the fit-time admission's answer (`MetaNested`, `MetaAdmitFit`, moved
unchanged from core/meta_admit.mojo), a fitted META's view (`MetaStateView`, from core/ensemble_member.mojo) and the
one-compare questions asked of every state (`meta_admit_renews`, `meta_admit_handle`, `meta_admit_search_serves`, from
core/meta_admit_named.mojo, core/meta_admit.mojo, core/meta_admit_search.mojo, core/meta_admit_vote.mojo). Those
modules import them back, so every statement is the one it was. A split build's front compiles this file and calls the
META members through core/seam_meta.mojo (the meta unit). Imports no member and no kernel.
"""
from std.memory import bitcast
from core.abi.abi_core import MemberPlan, MemberMatrix, MEMBER_CAN_CLASSIFIER, MEMBER_BLOCK_FAMILY
from core.member_dtypes import MEMBER_I32, MEMBER_I64
from core.member_predict_dst import MemberLeft  # audit w1090g: `MetaAdmitFit.left`, the slot of codes made on the device
from core.io.io_words import member_handoff_recoded  # lane w1090i: `MetaAdmitFit.codes_there`
# lane w1143: of one output of several
from core.io.io_columns import member_handoff_columns
from core.io.io_core import member_handoff_new
from core.device_route import DEVICE_CPU, DeviceRoute
from core.member_families import MEMBER_FAMILY_ENSEMBLE
from core.member_fit_handed import step_array_rows  # an array of one value a row, cut to a fold's rows
from core.member_fit_handed import address_words, address_of_words  # AN ADDRESS IN WORDS: the one form
from core.hostptr import list_f32, list_f64  # lane w1086a2: `MetaStepWeights.column_copy`, `take_groups`
from core.member_labels_types import MemberLabels
from core.member_schema_types import SchemaValue, SchemaEstimator
from core.meta_iterimp_words import II_OWNER_RENEW  # lane w35-core: `meta_iterimp_renews` (a words leaf)
from core.label_values import META_VALUES_MARK, label_values_group, label_values_pick  # what one fit's codes stand for

# ---- the ENSEMBLE kinds and NEW words (core/ensemble_member.mojo, moved unchanged)
comptime META_VOTE_CLASSIFIER = 0
comptime META_VOTE_REGRESSOR = 1
comptime META_STACK_CLASSIFIER = 2
comptime META_STACK_REGRESSOR = 3
comptime META_OVR = 4
comptime META_CALIBRATED = 5
comptime META_BAG_CLASSIFIER = 6
comptime META_BAG_REGRESSOR = 7
comptime META_ADA_CLASSIFIER = 8
comptime META_ADA_REGRESSOR = 9
#: Lane mf-search4: GridSearchCV / RandomizedSearchCV (THE SEARCH KIND; both
#: classes carry the mark (39, 10), the admission writes the regressor word
#: for a regressor base) and MultiOutputClassifier / MultiOutputRegressor
#: (THE MULTI-OUTPUT KIND).
comptime META_SEARCH_CLASSIFIER = 10
comptime META_SEARCH_REGRESSOR = 11
comptime META_MULTI_CLASSIFIER = 12
comptime META_MULTI_REGRESSOR = 13
# Lane mf-meta5: THE RFE KIND (RFE over a classifier / a regressor base; one mark (39, 14), the admission
# picks the kind from its base).
comptime META_RFE_CLASSIFIER = 14
comptime META_RFE_REGRESSOR = 15
comptime META_KIND_LAST = META_RFE_REGRESSOR
#: Lane ENS2 (wave 6), THE ITERATIVEIMPUTER KIND (core/meta_iterimp_run.mojo): IterativeImputer's fit and
#: transform, the next number after META_RFE_REGRESSOR at ececfa32c1 (no NEXT FREE was recorded). Deliberately
#: OUTSIDE META_VOTE_CLASSIFIER .. META_KIND_LAST: it is never a nested META member (the boundary's admission
#: walks that range only), and NEW reads none of the plan store (`_new_iterimp`). NEW words: [0] META_ITERIMP,
#: the rest 0. FIT / TRANSFORM take their request box (`MemberCall.params`, `param_count` META_ITERIMP_BOX);
#: no EXPORT / IMPORT: the caller reads the FIT box and hands imported step states with `meta_iterimp_adopt`.
comptime META_ITERIMP = 16
#: Lane w25-pipeline (2026-12-12), THE PIPELINE KIND (ensemble/meta_pipeline_run.mojo): scikit-learn's Pipeline, its
#: steps the nested members; one schema kind (17, core/schema/pipeline.json), the admission picks 17 for a final step
#: whose class is a classifier and 18 for any other final step (a regressor, a transformer, a clusterer, passthrough),
#: as RFE's picks 14 / 15. The next numbers after META_ITERIMP; outside META_VOTE_CLASSIFIER .. META_KIND_LAST like it
#: (that range is the older kinds' NEW check), accepted by NEW by name (core/ensemble_member.mojo `_pipe_kind`).
comptime META_PIPE_CLASSIFIER = 17
comptime META_PIPE_REGRESSOR = 18
#: Lane w25-pipeline, THE UNION KIND (ensemble/meta_union_run.mojo): FeatureUnion (19) and ColumnTransformer (20), one
#: body, the entries independent units; accepted by NEW by name like the Pipeline kinds.
comptime META_UNION = 19
comptime META_COLUMNS = 20
#: Lane w25-pipeline, THE TRANSFORMED-TARGET KIND (ensemble/meta_ttr_run.mojo): TransformedTargetRegressor.
comptime META_TTR = 21
#: Lane w550-a7 (2026-12-20), THE MORE KINDS (ensemble/meta_more_run.mojo, admission ensemble/meta_admit_more.mojo):
#: scikit-learn's OneVsOneClassifier (22), OutputCodeClassifier (23), ClassifierChain (24), RegressorChain (25),
#: SelfTrainingClassifier (26), FixedThresholdClassifier (27), TunedThresholdClassifierCV (28) and FrozenEstimator
#: (29). The next free consecutive numbers after META_TTR (audit w550-a7a: the table has no holes), outside
#: META_VOTE_CLASSIFIER .. META_KIND_LAST like the Pipeline kinds; accepted by NEW by name (`meta_more_kind`). Each
#: holds ONE nested plan, the base estimator, cloned into as many units as its fit makes (THE UNIT KINDS' rule).
#: NEXT FREE: 31.
comptime META_OVO = 22
comptime META_ECOC = 23
comptime META_CHAIN_CLASSIFIER = 24
comptime META_CHAIN_REGRESSOR = 25
comptime META_SELF_TRAINING = 26
comptime META_FIXED_THRESHOLD = 27
comptime META_TUNED_THRESHOLD = 28
comptime META_FROZEN = 29
#: A CLASSIFIER IN A REGRESSOR'S PLACE (ensemble/ensemble_member.mojo `_fit_numbered`): scikit-learn's BaggingRegressor,
#: AdaBoostRegressor, MultiOutputRegressor, RegressorChain and TransformedTargetRegressor hand their numbers to whatever
#: estimator they are given, and a classifier takes the distinct ones for its classes and answers them. No class of its own:
#: those admissions put it between themselves and a classifier (ensemble/meta_admit.mojo `meta_numbered`), and nothing
#: they hand out shows it (ensemble/meta_admit_result.mojo). One of the kinds above in every other way.
comptime META_NUMBERED = 30
#: The first of the fit option words such a one is given with its classifier's NEW words of this fit after it (a Bagging's
#: member's, an AdaBoost's round's: their own random_state).
comptime META_NUMBERED_WORDS: Float64 = -6.0e300
#: the six words of `meta_admit_plan` below, then the seven of its nested fits' price (core/member_fit_work.mojo
#: MEMBER_NESTED_AT, MEMBER_NESTED_WORDS; lane w969), which NEW does not read
comptime META_PARAM_COUNT = 13
#: NEW parameter [5] (lane mf-door7, 2026-11-23): 1.0 marks a SERVING search plan (the admission of a fitted
#: search for a caller that only predicts: bindings/member_ensemble_boundary_door.mojo
#: `_admit_search_serving`), whose one candidate is the fitted best (imported as candidate 0); 0.0 otherwise.
#: NEW does not read it.
comptime META_PARAM_SERVING = 5
comptime META_BLOCK_NESTED = MEMBER_BLOCK_FAMILY
#: THE SEARCH KIND's fitted words (float64, export / import): [best index,
#: folds, best score, candidates m, train flag, sampler seed, tables S,
#: refitted (1.0)], then PER SCORER TABLE (S >= 1, in the scorers' order;
#: lane mf-search4b) m x folds test scores (candidate-major), m means, m
#: deviations, m ranks, and with the train flag m x folds train scores and
#: m train means. The best index and score are the refit scorer's.
comptime META_BLOCK_SEARCH = MEMBER_BLOCK_FAMILY + 7
#: THE ADOPTION (audit w550-a7a; core/member_host_params.mojo `member_host_adopt_fitted`, at a construction by name and at
#: set_params): IMPORT int64 1 x m, the C state handle of each FITTED estimator (`call.class_counts`: one Int class count
#: each, 0 no classifier), whose state the META member copies ONCE as its own (core/meta_fitted_copy_late.mojo
#: `meta_fitted_copy_late`, the one walk of every fitted copy; the caller's handles stay the caller's): a FrozenEstimator's estimator (m 1, its one unit; MEMBER_BLOCK_SCALARS and
#: MEMBER_IMPORT_DONE follow); kept apart, copied by each fit into the fitted estimator it answers with: a
#: TunedThresholdClassifierCV(cv='prefit')'s (m 1, `_fit_tuned`), and since lane w931 a SelectFromModel(prefit=True)'s
#: (m 1; its importances are read and its selection made at once, `_prefit_read`), the FrozenEstimator a CalibratedClassifierCV is given (m 1,
#: `_fit_cal`) and a Stacking(cv='prefit')'s bases (m of them, in member order, 'drop' left out, `_fit_stack_prefit`);
#: all of ensemble/ensemble_member.mojo. The next block after its META_BLOCK_CHAIN_METHOD (FAMILY + 50).
comptime META_BLOCK_ADOPT = MEMBER_BLOCK_FAMILY + 51
#: Lane w931: the classes the adopted bases of a StackingClassifier(cv='prefit') were fitted on (int64 1 x w: per base its
#: labels' dtype, count, text length, words and text bytes; dtype -1 and the class count alone for a base fitted on
#: codes), in the restore walk of such a state only: with
#: stack_method='predict' a base stacks its LABELS, and estimators_ answers them (scikit-learn's estimators_ ARE the
#: given estimators), so a loaded state needs them. The next block after META_BLOCK_ADOPT.
comptime META_BLOCK_PREFIT_LABELS = MEMBER_BLOCK_FAMILY + 52
#: EXPORT by name only, answered in `call.value` (no view): the scorer that this fitted state's `score` runs on the y it is
#: handed when a LogisticRegressionCV, a search or an RFECV with a `scoring` answers it, itself or through any depth of
#: Pipelines, searches without a `scoring`, RFEs and FrozenEstimators; 0 otherwise (core/member_score_labels.mojo `member_final_scorer`). (FAMILY + 54
#: is ensemble/ensemble_member.mojo META_BLOCK_EXECUTION.)
comptime META_BLOCK_FINAL_SCORER = MEMBER_BLOCK_FAMILY + 53
#: EXPORT by name only, answered in `call.value` (no view; lanes w1143, w1177): SCORES_ALONE where this fitted state's `score`
#: is the accuracy or the R^2 of its own predictions, SCORES_ITSELF where a `scoring` or a nested estimator's score of another
#: kind (a D^2) answers it, SCORES_ELSEWHERE otherwise (core/member_score_labels.mojo `member_scores_by`). NEXT FREE: FAMILY + 56.
comptime META_BLOCK_SCORES_ALONE = MEMBER_BLOCK_FAMILY + 55
#: Lane w931: scikit-learn's words for SelectFromModel(prefit=True) over an estimator that is not fitted, raised by its
#: fit and by every read of its mask (feature_selection/_from_model.py `fit`, `_get_support_mask`)
comptime META_SELECT_UNFITTED = (
    "NotFittedError: When `prefit=True`, `estimator` is expected to be a fitted estimator."
)
#: `call.flags` of MEMBER_OP_EXPORT, family-local (lane typed-core-L7, wave
#: 4h, THE NESTED ADOPTION): RELEASE nested state `call.classes` of
#: `META_BLOCK_NESTED` to the caller WITHOUT freeing it: its handle word
#: becomes 0 in this state (FREE skips it), and the caller owns the state now
#: (a PACK that adopted it into its clone's hold, as the public door's member
#: set adopted each fitted member). No block is answered.
comptime META_EXPORT_RELEASE = 1048576
#: `call.flags` of MEMBER_OP_EXPORT with `MEMBER_BLOCK_NOTICES`, family-local (2^45: no shared call flag and no other
#: member's; 2^22, its first value, is the shared MEMBER_X_CSR): the warnings of a fit that REFUSED, answered once after it
#: (core/member_state_ops.mojo `_refused_notices`); rows 0 when the last fit returned, or was refused before it reached this
#: state. This is its one definition: ensemble/ensemble_member.mojo and x_prep/meta_iterimp_owner.mojo read it.
comptime META_EXPORT_REFUSED = 35184372088832


# ---- the nested clone (core/meta_admit.mojo, moved unchanged)


struct MetaNested(Copyable, Movable):
    """One nested estimator, cloned for a META (core/meta_admit.mojo module note). `plan.params` are its NEW words;
    `plan.member` carries its family's capability union (core/ensemble_member.mojo `_nested_outputs` asks
    `plan.member.can`); `mask` is its kind-exact capability mask (what the Python admission asks with
    `member_kind_capabilities`); `owned` the plan store entries cloned for a nested META (adopted by the META's entry in
    `meta_admit_plan`, released by `meta_nested_release` when the admission fails first). `type_classifier`: the nested
    CLASS is a classifier, what the Python door reads as `plan["classifier"]` (the class's `_estimator_type`,
    bindings/member_ensemble_boundary_door.mojo:433): the schema estimator's role for a state made by name
    (`meta_nested_of_state`), else the kind's classifier bit (a plan built in core with no schema estimator: the
    caller may set it from the schema it read)."""
    var plan: MemberPlan
    var mask: Int
    var type_classifier: Bool
    var index: Int
    var name: String
    var keys: List[String]
    var values: List[SchemaValue]
    var owned: List[Int]
    # native-fix3 (2026-12-09): the admission REFUSED FIRST (its plan holds no member; its fit raises the door's words
    # before reading anything): this entry's clone is released and only its settings (`index`, `keys`, `values`) are
    # kept by the META's record (core/member_host_params.mojo `member_host_meta_new_named`), for clone, save and
    # get_params after the caller frees the handle (capi/mojolearn_core.h THREADS: a META clones its nested estimators
    # when it is made); its fit stages are not checked (the refusal comes first, as the Python door's)
    var settings_only: Bool
    # lane nested-meta (P3 a3): the nested estimator's LENT ARRAY words (its record's aux, D11), its own float32 copy
    # made once per construction (core/meta_admit.mojo `meta_nested_lend`; `plan.lent_rows / _cols / _slot` say their
    # shape and slot); `meta_admit_plan` moves them into the META's plan store entry, which lends them by address to
    # every nested fit and frees them with the META. Empty for every nested estimator without (no allocation).
    var aux: List[Float32]
    # lane w22-meta (THE NESTED SEARCH RENEW): the C state handle this clone was made from (core/meta_admit.mojo
    # `meta_nested_of_handle`), 0 for a plan built in core; a carrier's fit-time admission admits a nested SEARCH again
    # from that state (ensemble/meta_admit_named.mojo `meta_carrier_renew`)
    var source: Int
    # lane w32-meta (THE NESTED CV SPLITTER): an x_linear CV leaf (RidgeCV, LassoCV, ElasticNetCV,
    # LogisticRegressionCV) whose `cv` is a splitter (a native splitter or explicit (train, test) pairs): a copy of the
    # splitter's spec minted into the splitter spec store (model_selection/msel_split_spec_run.mojo `msel_spec_mint`),
    # its handle OWNED here (0: none) and written as minus the handle into plan word `cv_word`, the word the member's
    # own split path reads (x_linear/xlinear_member.mojo `_cv_sides`). `meta_admit_plan` hands the handle to the META's
    # plan store entry, which releases it with itself (ensemble/ensemble_member.mojo `MetaPlanSlot.specs`).
    var cv_spec: Int
    var cv_word: Int

    def __init__(out self, var plan: MemberPlan, mask: Int):
        self.plan = plan^
        self.mask = mask
        self.type_classifier = (mask & MEMBER_CAN_CLASSIFIER) != 0
        self.index = -1
        self.name = String("")
        self.keys = List[String]()
        self.values = List[SchemaValue]()
        self.owned = List[Int]()
        self.settings_only = False
        self.aux = List[Float32]()
        self.source = 0
        self.cv_spec = 0
        self.cv_word = -1

    def carried(self, with_owned: Bool) -> Self:
        """THE ONE COPY of a clone for another holder (lane w32-meta): every field it was admitted with (its plan, its
        lent array words `aux` with the plan's lent shape and slot, its class index, name and named values, its type,
        its source), its plan store entries `owned` and its minted cv splitter spec `cv_spec` only when `with_owned` (one holder
        releases or adopts them; a copy without keeps the plan's word naming the owner's spec). Was
        `MetaNested(plan.copy(), mask)` at a search's candidate slots (model_selection/meta_admit_search.mojo), which
        dropped `aux` and the name: a candidate with a lent array (UMAP's init array) was then refused by
        `meta_admit_plan` "the nested 's lent array words were not carried with its plan" (parity_a members row 5).
        Once per slot per fit: metadata and the candidate's own lent words."""
        var out = self.copy()
        if not with_owned:
            out.owned = List[Int]()
            out.cv_spec = 0
        return out^

    def classifier(self) -> Bool:
        """The nested estimator's CLASS is a classifier (`type_classifier`: the door's `plan["classifier"]`)."""
        return self.type_classifier

    def kind_classifier(self) -> Bool:
        """The nested estimator's KIND reads y as class codes (its kind-exact mask's MEMBER_CAN_CLASSIFIER bit)."""
        return (self.mask & MEMBER_CAN_CLASSIFIER) != 0

    def has(self, needs: Int) -> Bool:
        """Its kind answers every bit of `needs`."""
        return (self.mask & needs) == needs


# ---- the label -1 as "no label" (ensemble/meta_unlabelled.mojo's module note)


def meta_unlabelled_class(labels: MemberLabels) -> Int:
    """The class code of the number -1 among a fit's labels, else -1 (a text never is it). Once per fit."""
    if labels.is_text():
        return -1
    for c in range(labels.count()):  # small-loop(the fit's classes, once per fit)
        if labels.dtype == MEMBER_I64:
            if bitcast[DType.int64](labels.words[c]) == Int64(-1):
                return c
        elif bitcast[DType.float64](labels.words[c]) == -1.0:
            return c
    return -1


def meta_labels_without(labels: MemberLabels, u: Int) -> MemberLabels:
    """These numeric classes without class `u`."""
    var words = List[UInt64](capacity=labels.count())
    for c in range(labels.count()):  # small-loop(the classes)
        if c != u:
            words.append(labels.words[c])
    return MemberLabels(labels.dtype, words^)


def meta_unlabelled_kept(labels: MemberLabels) -> List[Int]:
    """[how many classes y holds, the place among them of each one but -1]: what the RUN of a search and a calibration read
    beside codes that leave -1 out. Empty when y holds no -1."""
    var kept = List[Int]()
    var u = meta_unlabelled_class(labels)
    if u < 0:
        return kept^
    kept.append(labels.count())
    for c in range(labels.count()):  # small-loop(the classes)
        if c != u:
            kept.append(c)
    return kept^


def meta_unlabelled_places(count: Int, u: Int) -> List[Int32]:
    """The code of each of `count` classes once class `u`, the label -1, is none: -1 for it, the others numbered without
    it."""
    var place = List[Int32](capacity=count)
    for c in range(count):  # small-loop(the classes)
        place.append(Int32(-1) if c == u else Int32(c if c < u else c - 1))
    return place^


# WHERE THE LABEL -1 STANDS AMONG THE CLASSES OF ONE FIT. An admission knows it for the whole y; a fold may lack one of its
# classes, or hold no -1, and each output of a multi-output y has its own. So whoever makes the fit says it with the fit:
# the nested meta-estimator's fit option words begin with [META_KEPT_MARK, how many words follow this one, one list an
# output: its length, then its words], each list `meta_unlabelled_kept`'s, or [0] for a y that holds no -1. The fit takes
# them off its call before it reads any other word (ensemble/ensemble_member.mojo `_fit_begun`), so the plan store entry,
# which every fold's fit shares, is never written by a fit.
comptime META_KEPT_MARK: Float64 = -9.0e300
#
# THE CLASSES OF ONE FIT AMONG ITS ADMISSION'S. A search's scorers were given the labels of the whole y (their values, the
# code of the label 1, their words); a fold that lacks a class hands it codes of the classes the fold holds. So that fit is
# told, in a second group of words of the same form, [META_HELD_MARK, how many follow, how many classes the admission knew,
# the place of the label -1 among them (-1: not said), the place of each class of the fit's codes]. Where y has several
# outputs, whose classes are each output's own, the words after the count are [0, the outputs, then per output how many
# classes the fit's codes have and the place of each among the admission's] (`meta_output_places`, `meta_told_places`): a
# search below reads them.
comptime META_HELD_MARK: Float64 = -9.5e300


def meta_output_places(places: List[List[Int32]]) -> List[Int32]:
    """`places`, one list an output of y, as the words `meta_held_tell` puts after [0, the outputs]. A few words, once per
    fold of a search over a search on several outputs where a fold lacks a class."""
    var flat = List[Int32]()
    for j in range(len(places)):  # small-loop(the outputs)
        flat.append(Int32(len(places[j])))
        for c in range(len(places[j])):  # small-loop(one output's classes)
            flat.append(places[j][c])
    return flat^


def meta_told_places(held: List[Int]) raises -> List[List[Int32]]:
    """The lists of `meta_output_places` out of the words that `meta_told_given` took ([0, the outputs, ..]). Once per fit
    that was told them."""
    var places = List[List[Int32]]()
    var at = 2
    for _ in range(held[1]):  # small-loop(the outputs)
        if at >= len(held) or at + 1 + held[at] > len(held):
            raise Error("mojolearn: internal error (please report it): the classes that a fit was told each output of y holds are cut short")
        var own = List[Int32](capacity=held[at])
        for c in range(held[at]):  # small-loop(one output's classes)
            own.append(Int32(held[at + 1 + c]))
        at += 1 + len(own)
        places.append(own^)
    return places^


# THE NUMBERS THE CLASSES OF ONE FIT STAND FOR (lane w983). A classifier Pipeline with a step that reads y as numbers
# (META_PARAM_RENEW_LABELS) hands it the labels' values, which its own fit's admission writes; below another
# meta-estimator it is handed codes, so whoever fits it says the numbers in a third group of words of the same form,
# [META_VALUES_MARK, how many follow, the number of each class (of several outputs, one output's after another)]; none:
# the codes are the numbers, as scikit-learn's label encoders hand them. The words are put on each fit's own copy of the
# plan, after its seeds (ensemble/ensemble_member.mojo `_add_plan`, model_selection/msel_search_run.mojo). An estimator that
# is handed codes and reads which labels they are (UMAP: core/member_label_texts.mojo `member_label_reads`) is told in the
# same words, the labels' texts where they are texts (core/label_values.mojo has the two forms and META_VALUES_MARK). So is
# a meta-estimator that hands its y on to a classifier with a class_weight dict, whose keys are labels: it matches them to
# its codes itself (core/member_plan_cw.mojo `member_plan_cw_rekey`) and the classifier is told its class weights alone.


# THE ROW WEIGHTS OF A PIPELINE'S STEPS (lane w1001): scikit-learn's `step__sample_weight` fit keyword, which a
# cross-validation tool hands every fold's fit (its `params`) and a search hands on to its candidates. A fit has one weight
# column of its own (`MemberCall.weights`), a Pipeline's fit takes none, and each of its steps may have one: whoever fits
# it says them in a fourth group of words of the same form, [META_STEPS_MARK, how many follow, then per keyword how long
# its path is, the path (a step's place in its Pipeline, then the place in the Pipeline that step is, ..; a search on the
# way takes no place), STEP_TAKES_WEIGHTS and three words: where the float32 weights are and how many] (two words more
# stood after the count until the merge with lane w1087, the keywords and the rows of the fit, which nothing read).
# THE WEIGHTS GO BY VIEW (lane w1086a2): the words name the column that whoever makes the fit keeps until it has
# returned (the door's keywords, a Pipeline's own, a search's cut to one fold), as every other array of a member call is a
# view; the address is two words of 32 bits each, exact in a float64 whatever its high bits. Before, the words were the
# weights themselves: float32 widened to float64 a row, copied with each candidate's plan, narrowed again by the fit that
# read them and copied once more for each step below. Lane w1034a: the other keywords of a step's fit
# (`Pipeline.fit(X, y, sgd__coef_init=...)`) go the same way: after the path what the step takes, then how many words and
# the words.
#
# THE WORDS OF ONE KEYWORD, AFTER ITS PATH (the merge of lanes w1086a and w1087; `meta_steps_words_fold` writes them,
# `meta_told_given` and `meta_steps_wide` walk them, and nothing else reads a keyword's words):
#   STEP_TAKES_WEIGHTS  [takes, address high, address low, rows]     float32 weights, by view
#   STEP_TAKES_GROUPS   [takes, address high, address low, rows]     float64 group ids, by view
#   STEP_TAKES_ARRAY    [takes, address high, address low, words]    AN ARRAY'S WORDS (core/member_fit_handed.mojo), by view
#   STEP_TAKES_OPTIONS  [takes, how many, the words]                 by value: a few option words
#   STEP_TAKES_VIEWS    [takes, how many (0, 1 or VIEWS_WORDS), the words]   by value; of VIEWS_WORDS, each view's address
#                                                                    is two of them (`MemberFitViews.words`)
# Every address is of memory that whoever makes the fit keeps until it has returned; a fit holds what it read of them in
# its state only while it runs (ensemble/ensemble_member.mojo `_fit_begun` clears it on every way out), takes the words off
# its call before any other reader of its option words (`_kept_take`), and hands them on in copies of plans that die with
# it. No word of them is saved, digested, printed or compared.
comptime META_STEPS_MARK: Float64 = -9.7e300

#: What a step's fit is given (`MetaStepWeights.takes`).
comptime STEP_TAKES_WEIGHTS = 0  # its row weights, `columns[j]`
comptime STEP_TAKES_OPTIONS = 1  # the option words of its fit keywords, `words[j]`: each that is not 0 over its own
comptime STEP_TAKES_ARRAY = 2    # one of the arrays its fit declares: core/member_fit_handed.mojo AN ARRAY'S WORDS, `words[j]`
#                                  where this value was given the keyword, else viewed (`words_at`, `words_rows`)
comptime STEP_TAKES_VIEWS = 3    # the held-out set, the group ids and the pairs of this fit's own call; no words, or one where
#                                  the held-out rows were given as keywords of their own (X_val, y_val, sample_weight_val); or
#                                  a set of the step's own, which another step's in the call is not: `MemberFitViews.words`
comptime STEP_TAKES_GROUPS = 4   # `words[j]`: a group id a row, for the splitter of the search at the path (lane w1052; an
#                                  empty path: the search that is told of them, by a tool or by the Pipeline it is a step of)


struct MetaStepWeights(Copyable, Movable, Defaultable):
    """What the fits of a Pipeline's steps are given: `paths[j]` where keyword j's step stands, `takes[j]` a STEP_TAKES_*,
    its float32 weight a row and `words[j]` its words (each empty where the keyword has none). The weights are
    `columns[j]` where this value owns them (whoever was given the keyword: the door, a cross-validation tool), else the
    `view_rows[j]` words at `view_at[j]` that the maker of this fit keeps until the fit has returned (a fit told of them:
    `meta_told_given`); read both ways by `column_at` and `column_rows`. A search's group ids and an array's words, a
    float64 each, are `words[j]` or viewed the same way (`words_at`, `words_rows`)."""
    var paths: List[List[Int]]
    var takes: List[Int]
    var columns: List[List[Float32]]
    var words: List[List[Float64]]
    var view_at: List[Int]
    var view_rows: List[Int]

    def __init__(out self):
        self.paths = List[List[Int]]()
        self.takes = List[Int]()
        self.columns = List[List[Float32]]()
        self.words = List[List[Float64]]()
        self.view_at = List[Int]()
        self.view_rows = List[Int]()

    def count(self) -> Int:
        return len(self.paths)

    def weigh(mut self, var path: List[Int], var column: List[Float32]):
        """The step at `path` takes the weights `column`, kept here."""
        self.paths.append(path^)
        self.takes.append(STEP_TAKES_WEIGHTS)
        self.columns.append(column^)
        self.words.append(List[Float64]())
        self.view_at.append(0)
        self.view_rows.append(0)

    def weigh_view(mut self, var path: List[Int], at: Int, rows: Int):
        """The step at `path` takes the `rows` float32 weights at `at`, which another keeps past this fit."""
        self.paths.append(path^)
        self.takes.append(STEP_TAKES_WEIGHTS)
        self.columns.append(List[Float32]())
        self.words.append(List[Float64]())
        self.view_at.append(at if rows > 0 else 0)
        self.view_rows.append(rows if at != 0 else 0)

    def give(mut self, var path: List[Int], takes: Int, var words: List[Float64]):
        """The step at `path` takes `words` as `takes` says."""
        self.paths.append(path^)
        self.takes.append(takes)
        self.columns.append(List[Float32]())
        self.words.append(words^)
        self.view_at.append(0)
        self.view_rows.append(0)

    @always_inline
    def column_rows(self, j: Int) -> Int:
        """How many weights keyword j has."""
        return self.view_rows[j] if self.view_at[j] != 0 else len(self.columns[j])

    @always_inline
    def column_at(self, j: Int) -> Int:
        """Where keyword j's float32 weights are (0: it has none). Good while this value, or the keeper of the view, is."""
        if self.view_at[j] != 0:
            return self.view_at[j]
        return Int(self.columns[j].unsafe_ptr()) if len(self.columns[j]) > 0 else 0

    def column_copy(self, j: Int) -> List[Float32]:
        """Keyword j's weights as a column of its own (one copy of them: what a step's fit is handed and its state may read
        after it)."""
        if self.view_at[j] == 0:
            return self.columns[j].copy()
        return list_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.view_at[j]), self.view_rows[j])

    def weights_cut(self, rows: List[Int32]) -> List[List[Float32]]:
        """Each weights keyword's column at `rows` (a fold's train rows), one list a keyword in their order and an empty one
        for a keyword of another kind: what `meta_steps_words_fold` names for that fold's fits, kept by its caller until
        they have returned. One gather a weights keyword, inside the fold's own host task."""
        var cut = List[List[Float32]](capacity=len(self.paths))
        for j in range(len(self.paths)):  # small-loop(the keywords)
            var column = List[Float32]()
            var at = self.column_at(j) if self.takes[j] == STEP_TAKES_WEIGHTS else 0
            if at != 0 and len(rows) > 0:
                var src = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=at)
                column = List[Float32](length=len(rows), fill=Float32(0.0))
                for i in range(len(rows)):  # driver-loop: over one fold's rows (their weights; only for a fit given step weights)
                    column[i] = src[unsafe_offset=Int(rows[i])]
            cut.append(column^)
        return cut^

    def give_view(mut self, var path: List[Int], takes: Int, at: Int, rows: Int):
        """The step at `path` takes, as `takes` says, the `rows` float64 words at `at`, which another keeps past this fit:
        the group ids of a search (STEP_TAKES_GROUPS) and the words of an array a step's fit declares (STEP_TAKES_ARRAY),
        which go by view as the row weights do."""
        self.paths.append(path^)
        self.takes.append(takes)
        self.columns.append(List[Float32]())
        self.words.append(List[Float64]())
        self.view_at.append(at if rows > 0 else 0)
        self.view_rows.append(rows if at != 0 else 0)

    @always_inline
    def words_rows(self, j: Int) -> Int:
        """How many float64 words keyword j has (a search's group ids; an array's words)."""
        return self.view_rows[j] if self.view_at[j] != 0 else len(self.words[j])

    @always_inline
    def words_at(self, j: Int) -> Int:
        """Where keyword j's float64 words are, its own or those it views (0: it has none). Good as `column_at` is."""
        if self.view_at[j] != 0:
            return self.view_at[j]
        return Int(self.words[j].unsafe_ptr()) if len(self.words[j]) > 0 else 0

    def words_cut(self, rows: List[Int32], of: Int) -> List[List[Float64]]:
        """`weights_cut` for the keywords whose float64 words go by view: each groups keyword's ids at `rows`, for the
        searches below, and each array keyword's words cut to `rows` of the `of` they are taken from
        (core/member_fit_handed.mojo `step_array_rows`: an empty list for an array that every fit is handed whole, which
        is then named where this value has it)."""
        var cut = List[List[Float64]](capacity=len(self.paths))
        for j in range(len(self.paths)):  # small-loop(the keywords)
            if self.takes[j] == STEP_TAKES_ARRAY:
                cut.append(step_array_rows(self.words_at(j), rows, of))
                continue
            var column = List[Float64]()
            var at = self.words_at(j) if self.takes[j] == STEP_TAKES_GROUPS else 0
            if at != 0 and len(rows) > 0:
                var src = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=at)
                column = List[Float64](length=len(rows), fill=0.0)
                for i in range(len(rows)):  # driver-loop: over one fit's rows (their group ids; only for a search given groups)
                    column[i] = src[unsafe_offset=Int(rows[i])]
            cut.append(column^)
        return cut^

    def take_groups(mut self) -> List[Float64]:
        """The group ids for the search that reads the keywords, taken out of them: it hands them to its splitter and to
        nothing below it, and those of a search further down stay (empty: none). One length test for a fit given no
        keyword; ids told by view are copied once, for the splitter that keeps them."""
        for j in range(len(self.paths)):  # small-loop(the keywords)
            if self.takes[j] == STEP_TAKES_GROUPS and len(self.paths[j]) == 0:
                var ids = self.words.pop(j)
                _ = self.paths.pop(j)
                _ = self.takes.pop(j)
                _ = self.columns.pop(j)
                var at = self.view_at.pop(j)
                var rows = self.view_rows.pop(j)
                if at != 0:
                    return list_f64(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=at), rows)
                return ids^
        return List[Float64]()

    def take_own(mut self, takes: Int) -> List[List[Float64]]:
        """The words of the keywords of `takes` that a search's fit was given for the estimator it searches (an empty path),
        taken out of the keywords in their order. One pass over a fit's keywords."""
        var own = List[List[Float64]]()
        var j = 0
        while j < len(self.paths):  # small-loop(the keywords)
            if self.takes[j] != takes or len(self.paths[j]) > 0:
                j += 1
                continue
            own.append(self.words.pop(j))
            _ = self.paths.pop(j)
            _ = self.takes.pop(j)
            _ = self.columns.pop(j)
            _ = self.view_at.pop(j)
            _ = self.view_rows.pop(j)
        return own^

    def take_arrays(mut self, mut kept: List[List[Float64]]) -> List[Int]:
        """Where the words of each array are (core/member_fit_handed.mojo AN ARRAY'S WORDS) that a search's fit was given
        for the estimator it searches (an empty path), taken out of the keywords in their order. Words that another keeps
        (a fit told of them: every fit's) stay where they are; words this value owns are moved into `kept`, which the
        caller keeps as long as it reads the addresses. One pass over a fit's keywords; no copy."""
        var found = List[Int]()
        var j = 0
        while j < len(self.paths):  # small-loop(the keywords)
            if self.takes[j] != STEP_TAKES_ARRAY or len(self.paths[j]) > 0:
                j += 1
                continue
            var own = self.words.pop(j)
            _ = self.paths.pop(j)
            _ = self.takes.pop(j)
            _ = self.columns.pop(j)
            var at = self.view_at.pop(j)
            _ = self.view_rows.pop(j)
            if at == 0 and len(own) > 0:
                at = Int(own.unsafe_ptr())
                kept.append(own^)  # (its words do not move with it)
            if at != 0:
                found.append(at)
        return found^

    def views(self) -> Int:
        """Whether some fit below takes this fit's own held-out set, group ids and pairs: 0 no, 1 yes, 2 with held-out rows
        given as keywords of their own (core/member_fit_handed.mojo `MemberFitViews.apart`)."""
        for j in range(len(self.takes)):  # small-loop(the keywords)
            if self.takes[j] == STEP_TAKES_VIEWS and len(self.words[j]) < 2:
                return 2 if len(self.words[j]) > 0 else 1
        return 0

    def views_apart(self) -> Bool:
        """Whether some fit below takes a set of its own, told in words."""
        for j in range(len(self.takes)):  # small-loop(the keywords)
            if self.takes[j] == STEP_TAKES_VIEWS and len(self.words[j]) > 1:
                return True
        return False

    def below(self, place: Int, searches: Bool = False) -> Self:
        """The keywords that go below the step at `place`, which is a Pipeline or a search, as that one reads them; and those
        of a search that is that step (`searches`), which its fit reads as they are read here: its group ids, and every
        keyword but its own row weights, which are its candidates' fits'. The weights, the group ids and the arrays' words
        go as views of this value's (lane w1086a2, and the merge with lane w1087; they were copied a step): this one, or the
        keeper of what it views, outlives the fits below it. The few words of the other kinds are copied."""
        var rest = Self()
        for j in range(len(self.paths)):  # small-loop(the keywords)
            var its = self.takes[j] == STEP_TAKES_GROUPS or (searches and self.takes[j] != STEP_TAKES_WEIGHTS)
            var deep = len(self.paths[j]) > (0 if its else 1)
            if deep and self.paths[j][0] == place:
                var path = List[Int]()
                for i in range(1, len(self.paths[j])):  # small-loop(one path)
                    path.append(self.paths[j][i])
                rest.paths.append(path^)
                rest.takes.append(self.takes[j])
                rest.columns.append(List[Float32]())
                var viewed = self.takes[j] == STEP_TAKES_GROUPS or self.takes[j] == STEP_TAKES_ARRAY
                var at = 0
                var count = 0
                if self.takes[j] == STEP_TAKES_WEIGHTS:
                    at = self.column_at(j)
                    count = self.column_rows(j)
                elif viewed:
                    at = self.words_at(j)
                    count = self.words_rows(j)
                rest.view_at.append(at)
                rest.view_rows.append(count if at != 0 else 0)
                rest.words.append(List[Float64]() if viewed else self.words[j].copy())
        return rest^

    def at_step(self, j: Int, place: Int) -> Bool:
        """Whether keyword j is the step's at `place` itself."""
        return len(self.paths[j]) == 1 and self.paths[j][0] == place

    def of_step(self, place: Int) -> Int:
        """The weights' keyword of the step at `place` itself, -1 none."""
        for j in range(len(self.paths)):  # small-loop(the keywords)
            if self.takes[j] == STEP_TAKES_WEIGHTS and self.at_step(j, place):
                return j
        return -1


def meta_steps_tell(mut plan: MemberPlan, given: MetaStepWeights):
    """`plan`, the copy one fit on every row is made with, told what `given` its steps' fits are, before any seeds it was
    given. Once per such fit: a few words a keyword; the row weights stay where `given` has them, which outlives the fit."""
    meta_steps_put(plan, meta_steps_words(given))


def meta_steps_put(mut plan: MemberPlan, words: List[Float64]):
    """`meta_steps_tell` of words made already (`meta_steps_words`): a search makes a fold's once, for every candidate."""
    _told_drop(plan, False, False, stepped=True)
    var told = words.copy()
    told.extend(plan.fit_options.copy())  # (the plan's other option words)
    plan.fit_options = told^


def meta_steps_words(given: MetaStepWeights) -> List[Float64]:
    """The words `meta_steps_tell` puts before a fit's option words, which that fit takes off again (`meta_told_given`),
    for a fit on every row: the row weights, the group ids and the arrays' words are named where `given` has them:
    `given`, or the keeper of what it views, outlives the fit. A fit on some of the rows is told through
    `meta_steps_words_fold` (it took `rows` here, and a caller that kept no cut told a fold of every row's)."""
    return meta_steps_words_fold(given, List[Int32](), 0, List[List[Float32]](), List[List[Float64]]())


@always_inline
def _step_viewed(takes: Int) -> Bool:
    """Whether a keyword of `takes` is told by view: an address in two words and a count (THE WORDS OF ONE KEYWORD). The
    ONE test that the writer and both walkers of the words share."""
    return takes == STEP_TAKES_WEIGHTS or takes == STEP_TAKES_GROUPS or takes == STEP_TAKES_ARRAY


def meta_steps_words_fold(given: MetaStepWeights, rows: List[Int32], of: Int, folded: List[List[Float32]],
                          folded_words: List[List[Float64]]) -> List[Float64]:
    """`meta_steps_words` for the fits on `rows` of `of`, whose row weights are `folded` (`given.weights_cut(rows)`) and
    whose group ids, for the searches below, and arrays of one value a row are `folded_words`
    (`given.words_cut(rows, of)`), both kept by the caller until those fits have returned (none: every row's, where
    `given` has them). An array with as many rows as the `of` that `rows` are taken from is one value a sample and is cut
    to them, any other reaches each fit whole, where `given` has it: scikit-learn 1.9.1 utils/validation.py
    `_check_method_params`. Three words a keyword told by view; no pass over its rows."""
    # (the group is [mark, how many words follow, each keyword's words]: it also said how many keywords and how many rows,
    # two words that no walker read once the weights went by view, each keyword saying its own count; they went at the
    # merge with lane w1087, with the pass over the keywords that made the second)
    var words: List[Float64] = [META_STEPS_MARK, Float64(0.0)]
    for j in range(given.count()):  # small-loop(the keywords)
        words.append(Float64(len(given.paths[j])))
        for i in range(len(given.paths[j])):  # small-loop(one path)
            words.append(Float64(given.paths[j][i]))
        var takes = given.takes[j]
        words.append(Float64(takes))
        if not _step_viewed(takes):
            words.append(Float64(len(given.words[j])))
            words.extend(given.words[j].copy())
            continue
        # (lane w1086a2: the weights, and a search's group ids, by view, the address in two words of 32 bits each; before,
        # one word a row. The merge with lane w1087: an array's words too; they were copied into these words)
        var at = 0
        var count = 0
        if takes == STEP_TAKES_WEIGHTS:
            at = given.column_at(j)
            count = given.column_rows(j)
            if j < len(folded) and len(rows) > 0:
                at = Int(folded[j].unsafe_ptr()) if len(folded[j]) > 0 else 0
                count = len(folded[j])
        else:
            at = given.words_at(j)
            count = given.words_rows(j)
            # (a fold's group ids are always its cut; an array's only where it was cut: an empty cut is the whole array)
            if j < len(folded_words) and len(rows) > 0 and (takes == STEP_TAKES_GROUPS or len(folded_words[j]) > 0):
                at = Int(folded_words[j].unsafe_ptr()) if len(folded_words[j]) > 0 else 0
                count = len(folded_words[j])
        address_words(words, at)
        words.append(Float64(count if at != 0 else 0))
    words[1] = Float64(len(words) - 2)
    return words^


def meta_steps_wide(words: List[Float64]) -> List[Int]:
    """Where among `words`, the answers of `meta_steps_words` one after another, the words of each set of held-out rows,
    group ids and pairs told so stand (STEP_TAKES_VIEWS). A few reads a keyword. It walks THE WORDS OF ONE KEYWORD as
    `meta_told_given` does (lane w1087 skipped a weights keyword as one word a row, the form before lane w1086a2: with
    weights or group ids beside a step's own held-out set it took an address for a length and wrote over other words)."""
    var found = List[Int]()
    var at = 0
    while at + 1 < len(words) and words[at] == META_STEPS_MARK:  # small-loop(the groups: one or two)
        var end = at + 2 + Int(words[at + 1])
        var i = at + 2
        while i < end:  # small-loop(the keywords)
            i += 1 + Int(words[i])  # (its path)
            var takes = Int(words[i])
            if _step_viewed(takes):
                i += 4  # (takes, the address's two words, the count)
                continue
            if takes == STEP_TAKES_VIEWS and Int(words[i + 1]) > 1:
                found.append(i + 2)
            i += 2 + Int(words[i + 1])
        at = end
    return found^


@always_inline
def _told_mark(word: Float64) -> Bool:
    """Whether a word opens a group that a fit is told."""
    return word == META_KEPT_MARK or word == META_HELD_MARK or word == META_VALUES_MARK or word == META_STEPS_MARK


def meta_pipe_keyword_words(name: String) -> String:
    """scikit-learn's refusal of a fit keyword that names no step of a Pipeline."""
    return ("ValueError: Pipeline.fit does not accept the " + name + " parameter. You can pass parameters to specific "
            + "steps of your pipeline using the stepname__parameter format, e.g. "
            + "`Pipeline.fit(X, y, logisticregression__sample_weight=sample_weight)`.")


def meta_searches(plan: MemberPlan) -> Bool:
    """Whether `plan` is a search, whose fit hands the row weights it is given to its candidates' fits and to its scorers.
    Two compares for a leaf."""
    return plan.family == MEMBER_FAMILY_ENSEMBLE and len(plan.params) == META_PARAM_COUNT and (
        Int(plan.params[0]) == META_SEARCH_CLASSIFIER or Int(plan.params[0]) == META_SEARCH_REGRESSOR)


def meta_values_asked(plan: MemberPlan) -> Bool:
    """Whether the fits of the nested `plan` ask `meta_values_tell` themselves: a classifier Pipeline with a step that reads
    y as numbers (one that ends in a frozen classifier too, on that one's classes: ensemble/ensemble_member.mojo
    `_fit_pipe`). A compare for a leaf (whether one below `plan` asks: ensemble/ensemble_member.mojo `values_form`)."""
    return _kind_renew(plan, META_PIPE_CLASSIFIER, META_PARAM_RENEW_LABELS)


def meta_labels_read(plan: MemberPlan) -> Bool:
    """Whether `plan` is a Pipeline, a FeatureUnion or a ColumnTransformer that holds, at any depth, an estimator that reads
    the labels its codes stand for (META_PARAM_LABELS_READ), so its fits ask `meta_values_tell` too. Once per nested
    meta-estimator: a few compares."""
    if plan.family != MEMBER_FAMILY_ENSEMBLE or len(plan.params) != META_PARAM_COUNT:
        return False
    var kind = Int(plan.params[0])
    return ((kind == META_PIPE_CLASSIFIER or kind == META_PIPE_REGRESSOR or kind == META_UNION or kind == META_COLUMNS)
            and (Int(plan.params[META_PARAM_KIND_RENEW]) & META_PARAM_LABELS_READ) != 0)


def meta_dicts_read(plan: MemberPlan) -> Bool:
    """`meta_labels_read` of a class_weight dict (or a DummyClassifier's constant) that a step or an entry of `plan` is
    given, itself or below it (META_PARAM_DICTS_READ). A few compares, once per nested meta-estimator."""
    if plan.family != MEMBER_FAMILY_ENSEMBLE or len(plan.params) != META_PARAM_COUNT:
        return False
    var kind = Int(plan.params[0])
    return ((kind == META_PIPE_CLASSIFIER or kind == META_PIPE_REGRESSOR or kind == META_UNION or kind == META_COLUMNS)
            and (Int(plan.params[META_PARAM_KIND_RENEW]) & META_PARAM_DICTS_READ) != 0)


def meta_values_tell(mut plan: MemberPlan, values: List[Float64]):
    """`plan`, the copy one fit is made with, told the numbers of its codes 0, 1, .. (none: the codes themselves), before
    any seeds it was given. Once per such fit: a few words."""
    _told_drop(plan, False, False, True)
    var words = label_values_group(values)
    for i in range(len(plan.fit_options)):  # small-loop(the plan's other option words)
        words.append(plan.fit_options[i])
    plan.fit_options = words^


def meta_values_narrow(mut plan: MemberPlan, held: List[Int32]):
    """The numbers `plan` was told, for a fit on rows that hold the classes `held` of them alone (ascending). One length
    test for a plan told none, once per fit on rows that lack a class."""
    var at = 0
    while at + 1 < len(plan.fit_options):  # small-loop(the groups)
        var mark = plan.fit_options[at]
        if not _told_mark(mark):
            return
        if mark == META_VALUES_MARK:
            break
        at += 2 + Int(plan.fit_options[at + 1])
    if at + 1 >= len(plan.fit_options):
        return
    var count = Int(plan.fit_options[at + 1])
    var words = List[Float64]()
    for i in range(at):  # small-loop(the groups before it)
        words.append(plan.fit_options[i])
    words.append(META_VALUES_MARK)
    if count > 1 and plan.fit_options[at + 2] != plan.fit_options[at + 2]:  # (texts: core/label_values.mojo)
        var told = List[Float64](capacity=count)
        for i in range(count):  # small-loop(the texts' words)
            told.append(plan.fit_options[at + 2 + i])
        var texts = label_values_pick(told, held)
        words.append(Float64(len(texts)))
        for i in range(len(texts)):  # small-loop(those of the classes the rows hold)
            words.append(texts[i])
    else:
        words.append(Float64(len(held)))
        for c in range(len(held)):  # small-loop(the classes the rows hold)
            words.append(plan.fit_options[at + 2 + Int(held[c])] if Int(held[c]) < count else Float64(Int(held[c])))
    for i in range(at + 2 + count, len(plan.fit_options)):  # small-loop(the words after it)
        words.append(plan.fit_options[i])
    plan.fit_options = words^


def _told_drop(mut plan: MemberPlan, kept: Bool, held: Bool, valued: Bool = False, stepped: Bool = False):
    """`plan`'s fit option words without the group of `meta_kept_tell` (`kept`), that of `meta_held_tell` (`held`), that of
    `meta_values_tell` (`valued`) and that of `meta_steps_tell` (`stepped`)."""
    var rest = List[Float64]()
    var dropped = False
    var at = 0
    while at + 1 < len(plan.fit_options):  # small-loop(the groups)
        var mark = plan.fit_options[at]
        if not _told_mark(mark):
            break
        var end = at + 2 + Int(plan.fit_options[at + 1])
        if ((kept and mark == META_KEPT_MARK) or (held and mark == META_HELD_MARK)
                or (valued and mark == META_VALUES_MARK) or (stepped and mark == META_STEPS_MARK)):
            dropped = True
        else:
            for i in range(at, end):  # small-loop(the other group's words)
                rest.append(plan.fit_options[i])
        at = end
    if not dropped:
        return
    for i in range(at, len(plan.fit_options)):  # small-loop(the plan's own option words)
        rest.append(plan.fit_options[i])
    plan.fit_options = rest^


def meta_kept_untell(mut plan: MemberPlan):
    """`plan`'s fit option words without the ones `meta_kept_tell` and `meta_held_tell` put before them. One length test for
    a plan without."""
    _told_drop(plan, True, True)


def meta_held_tell(mut plan: MemberPlan, whole: Int, mark: Int, places: List[Int32]):
    """`plan`, the copy one fit is made with, told that its codes 0, 1, .. are the classes `places` of the `whole` that its
    admission knew, where the label -1 is class `mark` (-1: not said), before any seeds it was given. Once per fit of a
    search, or of what hands its y on to one, on rows that lack a class: a few words."""
    _told_drop(plan, False, True)
    var words: List[Float64] = [META_HELD_MARK, Float64(2 + len(places)), Float64(whole), Float64(mark)]
    for c in range(len(places)):  # small-loop(the fit's classes)
        words.append(Float64(Int(places[c])))
    for i in range(len(plan.fit_options)):  # small-loop(the plan's other option words)
        words.append(plan.fit_options[i])
    plan.fit_options = words^


def meta_kept_tell(mut plan: MemberPlan, kepts: List[List[Int]]):
    """`plan`, the copy one fit is made with, told where the label -1 stands (`kepts`, one list an output of its y), before
    any seeds it was given (core/seed_fit_words.mojo). Once per such fit: a few words."""
    _told_drop(plan, True, False)
    var words = List[Float64]()
    for j in range(len(kepts)):  # small-loop(the outputs)
        words.append(Float64(len(kepts[j])))
        for i in range(len(kepts[j])):  # small-loop(one output's words)
            words.append(Float64(kepts[j][i]))
    words.insert(0, Float64(len(words)))
    words.insert(0, META_KEPT_MARK)
    for i in range(len(plan.fit_options)):  # small-loop(the plan's own option words)
        words.append(plan.fit_options[i])
    plan.fit_options = words^


def meta_told_given(params: Int, count: Int, mut kepts: List[List[Int]], mut held: List[Int],
                    mut values: List[Float64], mut valued: Bool, mut steps: MetaStepWeights) -> Int:
    """What `meta_kept_tell` (`kepts`), `meta_held_tell` (`held`: the admission's class count, the place of -1, then the
    places), `meta_values_tell` (`values`; `valued`: said, with none where the codes are the numbers) and
    `meta_steps_tell` (`steps`) put before a fit's option words (`params` their address, `count` their number), each left
    as it is when not said; answers how many words they are. Five compares for every other fit with option words."""
    if params == 0 or count < 2:
        return 0
    var words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=params)
    var at = 0
    while at + 1 < count and _told_mark(words[unsafe_offset=at]):  # small-loop(the four groups)
        var end = at + 2 + Int(words[unsafe_offset=at + 1])
        var i = at + 2
        if words[unsafe_offset=at] == META_STEPS_MARK:
            # (a fit given some keywords as values and some as arrays is told of them in two groups)
            while i < end:  # small-loop(the keywords)
                var path = List[Int]()
                for w in range(Int(words[unsafe_offset=i])):  # small-loop(one path)
                    path.append(Int(words[unsafe_offset=i + 1 + w]))
                i += 2 + len(path)
                var takes = Int(words[unsafe_offset=i - 1])
                if not _step_viewed(takes):
                    # (the few words of a step's option words, or of a set of views: by value)
                    var own = List[Float64]()
                    for w in range(Int(words[unsafe_offset=i])):  # small-loop(one keyword's words)
                        own.append(words[unsafe_offset=i + 1 + w])
                    i += 1 + len(own)
                    steps.give(path^, takes, own^)
                    continue
                # (lane w1086a2: the column where its keeper has it; before, one float32 a row read back from the words. A
                # search's group ids the same way, and, the merge with lane w1087, the words of an array)
                var told_at = address_of_words(words[unsafe_offset=i], words[unsafe_offset=i + 1])
                var told_count = Int(words[unsafe_offset=i + 2])
                i += 3
                if takes == STEP_TAKES_WEIGHTS:
                    steps.weigh_view(path^, told_at, told_count)
                else:
                    steps.give_view(path^, takes, told_at, told_count)
        elif words[unsafe_offset=at] == META_VALUES_MARK:
            valued = True
            values = List[Float64]()
            while i < end:  # small-loop(the classes)
                values.append(words[unsafe_offset=i])
                i += 1
        elif words[unsafe_offset=at] == META_HELD_MARK:
            held = List[Int]()
            while i < end:  # small-loop(the places)
                held.append(Int(words[unsafe_offset=i]))
                i += 1
        else:
            kepts = List[List[Int]]()
            while i < end:  # small-loop(the outputs)
                var one = List[Int]()
                for w in range(Int(words[unsafe_offset=i])):  # small-loop(one output's words)
                    one.append(Int(words[unsafe_offset=i + 1 + w]))
                i += 1 + len(one)
                kepts.append(one^)
        at = end
    return at


def meta_kept_place(kept: List[Int]) -> Int:
    """The place of the label -1 in `kept` (`meta_unlabelled_kept`'s): the one that no labelled class has."""
    var u = 0
    for i in range(1, len(kept)):  # small-loop(the labelled classes, ascending)
        if kept[i] == u:
            u += 1
    return u


def meta_kept_narrow(kept: List[Int], held: List[Int32], ends: Bool, unlabelled: Bool) -> List[Int]:
    """`kept` (`meta_unlabelled_kept`'s) for a fit on some of the rows: `held` the class codes they hold, ascending (empty:
    all of them), [0] when they hold no -1. `ends`: the codes are of the labelled classes alone, and `unlabelled` says
    whether a row has none; otherwise they are of every class, -1's among them. A few words, once per fold's fit."""
    if len(kept) == 0 or kept[0] == 0:
        return [0]
    var u = meta_kept_place(kept)
    var marked = unlabelled if ends else len(held) == 0
    var places = List[Int]()
    if len(held) == 0:
        for i in range(1, len(kept)):  # small-loop(the labelled classes)
            places.append(kept[i])
    for c in range(len(held)):  # small-loop(the classes the rows hold)
        var place = kept[1 + Int(held[c])] if ends else Int(held[c])
        if place == u:
            marked = True
        else:
            places.append(place)
    if not marked:
        return [0]
    var out: List[Int] = [len(places) + 1]
    for i in range(len(places)):  # small-loop(those classes, numbered with -1 among them)
        out.append(i + (1 if places[i] > u else 0))
    return out^


def meta_semi_binary_refusal(count: Int) -> String:
    """A threshold classifier over an estimator that knows one class fewer than y's `count`, -1 among them: scikit-learn
    refuses more than two at the fit (`type_of_target`) and an estimator of one at every predict
    (`_get_response_values_binary`): both at the fit here."""
    if count > 2:
        return String("ValueError: Only binary classification is supported. Unknown label type: multiclass")
    return "ValueError: Expected 'estimator' to be a binary classifier. Got " + String(count - 1) + " classes instead."


# ---- the fit-time admission's answer (core/meta_admit.mojo, moved unchanged)


struct MetaAdmitFit(Movable):
    """WHAT THE FIT-TIME ADMISSION HANDS THE C OWNER'S FIT (core/meta_admit_named.mojo `meta_admit_renew`; was lane
    E1c's MetaSearchFit, one struct for every kind). The labels of a classifier fit on the caller's numeric or TEXT
    labels, ENCODED ONCE (core/member_labels.mojo `member_labels_encode`, the encoder the member fit would run):
    `codes` the rows' int32 class codes (rows x `outputs`, row-major), `labels` the classes (one item per output;
    empty when nothing was encoded: class codes given, a regressor, no y), `counts` each output's class count (a
    multi-output fit's `MemberCall.class_counts`; empty for one output). The C owner hands the codes to the member fit
    as y with `classes()` (its own encode then does not run) and keeps `labels` as the fit's. `groups`: the fit's
    `groups` keyword as int64 ids for a splitter that reads groups (empty: none), `MemberCall.groups`. Owned by the
    caller's frame for the whole fit: the views point into it (AGENTS.md part 6: name it again after the fit)."""
    var codes: List[Int32]
    var labels: List[MemberLabels]
    var counts: List[Int]
    var groups: List[Int64]
    var rows: Int
    var outputs: Int
    # Lane w1001: a search over a frozen classifier of other classes than y's: the classes of both, which its codes are of,
    # where `labels` are the classifier's own (empty: the codes are of `labels`). Audit w1087a: of a Pipeline that ends in
    # such a classifier, y's own classes, which its other steps are fitted on
    var scored: List[MemberLabels]
    # audit w1087a: the label -1 is among y's and is no class of `labels`: its rows, and held-out ones, have the code -1
    var unlabelled: Bool
    # audit w1090g, THE CODES IN A HAND-OFF SLOT: the labels of a y lent from a device slot, coded where they lie
    # (core/member_handed_y.mojo `handed_labels`; model_selection/meta_admit_search.mojo `_fit_labels_there`): `there` the
    # hand-off view of their int32 codes (rows x 1), in the slot `left` owns and frees with this value, returned or
    # raised; `codes` is then empty and `y_codes()` answers `there`. Empty (no slot) for every host y
    # WHO RELEASES IT (lane w1090h, by reading): this value is made in the admission's frame and MOVED to the C owner's
    # fit, in a split library through the address of that frame's own empty value (capi/split/unit_meta.mojo
    # SEAM_META_ADMIT_RENEW assigns the answer over it; capi/split/front/core/seam_meta.mojo returns it), as `codes` and
    # `labels` cross. From then on one frame owns it: core/member_state_ops.mojo `member_state_fit`, or a tool's
    # model_selection/msel_cv_entry.mojo `_carrier_fit_sized`, which names it after the member fit, so the slot is freed
    # when that frame ends, after the fit returned OR raised (the value is a local of the frame: unwinding destroys it).
    # An admission that raises never assigns: its own frame destroys what it made, and the owner's value stays empty.
    # The slot's store entry is the process's (core/store_entry_table.mojo), so the frame of either library frees it
    var left: List[MemberLeft]
    var there: MemberMatrix
    # the route of the store that slot lies in (lane w1143: `codes_there` of one output of several)
    var there_route: DeviceRoute

    def __init__(out self):
        self.there_route = DeviceRoute(DEVICE_CPU)
        self.unlabelled = False
        self.left = List[MemberLeft]()
        self.there = MemberMatrix()
        self.scored = List[MemberLabels]()
        self.codes = List[Int32]()
        self.labels = List[MemberLabels]()
        self.counts = List[Int]()
        self.groups = List[Int64]()
        self.rows = 0
        self.outputs = 1

    def codes_there(mut self, place: List[Int32], column: Int = 0) raises:
        """THE CODES IN A HAND-OFF SLOT written over other classes where they lie (lane w1090i: they came home for it):
        `place[c]` for class c (core/member_device_io.mojo `member_handoff_recoded`), of the output `column` alone where there
        are several (lane w1143: taken out of the slot and laid in its place, a launch each). Only with a slot (`left`)."""
        if self.outputs > 1:
            var part = MemberLeft(member_handoff_new(self.there_route, self.rows, 1))
            var which: List[Int32] = [Int32(column)]
            member_handoff_columns(self.there_route, self.there, which, part.slot.view(), 0, 1.0)
            member_handoff_recoded(part.slot, place)
            var first: List[Int32] = [Int32(0)]
            member_handoff_columns(self.there_route, part.slot.view(), first, self.there, column, 1.0)
            _ = part.slot.given()  # read by the launch above
            return
        member_handoff_recoded(self.left[0].slot, place)
        self.there = self.left[0].slot.view()
        self.there.dtype = MEMBER_I32

    def encoded(self) -> Bool:
        """The labels were encoded here: the fit takes `y_codes()` with `classes()` (and `counts_address()`)."""
        return len(self.labels) > 0

    def classes(self) -> Int:
        """The class count the fit takes: the one output's, or the first output's (a multi-output fit reads
        `counts_address()`)."""
        return self.labels[0].count() if len(self.labels) > 0 else 0

    def y_codes(self) -> MemberMatrix:
        """The rows' class codes as the member fit's y (int32, rows x outputs), a view into `codes`; or (THE CODES IN A
        HAND-OFF SLOT) the hand-off view of the slot they were coded into. One length test more for host codes."""
        if len(self.left) > 0:
            return self.there
        return MemberMatrix(Int(self.codes.unsafe_ptr()), self.rows, self.outputs, MEMBER_I32)

    def counts_address(self) -> Int:
        """`MemberCall.class_counts` of a multi-output fit (0: one output)."""
        if len(self.counts) == 0:
            return 0
        return Int(self.counts.unsafe_ptr())

    def groups_view(self) -> MemberMatrix:
        """The groups as `MemberCall.groups` (int64, rows x 1; rows 0: none), a view into `groups`."""
        if len(self.groups) == 0:
            return MemberMatrix()
        return MemberMatrix(Int(self.groups.unsafe_ptr()), len(self.groups), 1, MEMBER_I64)


# ---- a fitted META's view (core/ensemble_member.mojo, moved unchanged)


struct MetaStateView(Movable):
    """A FITTED META state's nested members as the C attributes read them (lane p3-e0b; core/meta_admit_result.mojo
    `meta_nested_result`): its kind, each nested member's plan and state (the state still OWNS them: a reader clones,
    never keeps), each unit's held class codes (empty: every class), a stack's base count, a Bagging's batched flag,
    the class count and the seed word the units' `_sub_seed` reads (a Bagging's / an AdaBoost's random_state; -1:
    none). Copied once per read under no lock (as `meta_state_plans`)."""
    var kind: Int
    var plans: List[MemberPlan]
    var states: List[Int]
    var held: List[List[Int32]]
    var bases: Int
    var batched: Bool
    var classes: Int
    var seed: Int
    var pair_first: List[Int]
    var pair_count: List[Int]

    def __init__(out self):
        self.kind = 0
        self.plans = List[MemberPlan]()
        self.states = List[Int]()
        self.held = List[List[Int32]]()
        self.bases = 0
        self.batched = False
        self.classes = 0
        self.seed = -1
        self.pair_first = List[Int]()
        self.pair_count = List[Int]()


# ---- the one-compare questions (moved unchanged)


@always_inline
def meta_admit_handle(plan: MemberPlan) -> Int:
    """The plan store handle a META plan names (NEW word 1); 0 for a plan that names none (a plan of another family,
    an IterativeImputer over its built-in ridge or a leaf that owns nothing: its word 1, II_OWNER_STORE, is 0). An
    IterativeImputer whose estimator owns something (a meta-estimator's copy, a CV leaf's cv splitter spec, another
    library's clone, a search's source) names ITS OWN entry in word 1 (core/meta_iterimp_words.mojo II_OWNER_STORE),
    answered here so every release path frees it with the imputer, and its foreign pairs are the imputer's own (the
    save's). (core/meta_admit.mojo)"""
    if plan.family != MEMBER_FAMILY_ENSEMBLE or len(plan.params) < 2:
        return 0
    return Int(plan.params[1])


@always_inline
def meta_iterimp_renews(plan: MemberPlan) -> Bool:
    """Whether a state on `plan` is an IterativeImputer whose estimator is admitted again at every imputation step (a
    search, or a carrier of a search: core/meta_iterimp_words.mojo II_OWNER_RENEW): it HOLDS the caller's estimator
    (core/member_state_ops.mojo `member_state_hold_callers`), whose state each step's admission reads. Three compares,
    once per construction or set_params."""
    if plan.family != MEMBER_FAMILY_ENSEMBLE or len(plan.params) <= II_OWNER_RENEW:
        return False
    return Int(plan.params[0]) == META_ITERIMP and plan.params[II_OWNER_RENEW] != 0.0


def meta_names_serves(plan: MemberPlan) -> Bool:
    """A Pipeline, FeatureUnion or ColumnTransformer state (its plan's kind word): its get_feature_names_out is the
    composition's (ensemble/meta_names_run.mojo; lane w28-compose). Model-free, both forms of core/seam_meta.mojo ask it.
    Two compares."""
    if plan.family != MEMBER_FAMILY_ENSEMBLE or len(plan.params) == 0:
        return False
    var kind = Int(plan.params[0])
    return kind == META_PIPE_CLASSIFIER or kind == META_PIPE_REGRESSOR or kind == META_UNION or kind == META_COLUMNS


def meta_admit_search_serves(e: SchemaEstimator) -> Bool:
    """GridSearchCV and RandomizedSearchCV: the ENSEMBLE search kinds (META_SEARCH_CLASSIFIER /
    META_SEARCH_REGRESSOR; the schema names kind 10, the admission picks 10 or 11 from the base, as the Python
    admission does). One compare, no state. (core/meta_admit_search.mojo)"""
    return e.family == MEMBER_FAMILY_ENSEMBLE and (e.kind == META_SEARCH_CLASSIFIER or e.kind == META_SEARCH_REGRESSOR)


def meta_search_renews(plan: MemberPlan) -> Bool:
    """Whether a state on `plan` is a search core/meta_admit_search.mojo admits at each fit (`meta_search_renew`): an
    ENSEMBLE plan whose kind word is a search kind and which is not a serving plan. Two compares; the C owner's fit
    asks it once per fit of an ENSEMBLE state (every other family pays one compare of its family)."""
    if plan.family != MEMBER_FAMILY_ENSEMBLE or len(plan.params) != META_PARAM_COUNT:
        return False
    var kind = Int(plan.params[0])
    return (kind == META_SEARCH_CLASSIFIER or kind == META_SEARCH_REGRESSOR) and plan.params[META_PARAM_SERVING] == 0.0


def meta_vote_renews(plan: MemberPlan) -> Bool:
    """Whether a state on `plan` reads something only its fit knows (`meta_admit_renews`): a Stacking or a
    CalibratedClassifierCV (folds given after construction, a SPLIT cv read again, a calibrated LabelPropagation's
    unlabeled marker) and a MultiOutputClassifier (each output's labels). Two compares. (core/meta_admit_vote.mojo)"""
    if plan.family != MEMBER_FAMILY_ENSEMBLE or len(plan.params) != META_PARAM_COUNT:
        return False
    var kind = Int(plan.params[0])
    return (kind == META_STACK_CLASSIFIER or kind == META_STACK_REGRESSOR or kind == META_CALIBRATED
            or kind == META_MULTI_CLASSIFIER)


def meta_is_rfe(plan: MemberPlan) -> Bool:
    """Whether a state on `plan` is an RFE (over any estimator). Two compares (w7-audit: the hold of an RFE's search,
    core/member_state_ops.mojo `member_state_hold_callers`, lets the search go when set_params gives another)."""
    if plan.family != MEMBER_FAMILY_ENSEMBLE or len(plan.params) != META_PARAM_COUNT:
        return False
    var kind = Int(plan.params[0])
    return kind == META_RFE_CLASSIFIER or kind == META_RFE_REGRESSOR


def meta_rfe_renews(plan: MemberPlan) -> Bool:
    """Whether a state on `plan` is an RFE over a SEARCH (lane w4-core-owed): its admission marks NEW word 2
    (model_selection/meta_admit_select.mojo `_admit_rfe_with`), and each fit admits the search again for that fit
    (ensemble/meta_admit_named.mojo `meta_rfe_renew`). Three compares."""
    return meta_is_rfe(plan) and plan.params[2] != 0.0


#: What NEW word 2 of an RFE-kind plan says of its fits (lane w931a; 0: nothing is admitted at a fit), written once by the
#: admission and read by ensemble/meta_admit_named.mojo `meta_rfe_renew`: RFE or SelectFromModel over a search; RFECV and
#: SequentialFeatureSelector (their cross-validation carrier); SelectFromModel(prefit=True), whose fit fits nothing and
#: takes the classes its adopted estimator knows.
comptime META_RFE_RENEW_SEARCH = 1.0
comptime META_RFE_RENEW_CARRIER = 2.0
comptime META_RFE_PREFIT_FIT = 3.0


#: NEW parameter [5] of a META plan that is no search (lane w22-meta, THE NESTED SEARCH RENEW): a carrier (a Voting,
#: Stacking, Bagging, OneVsRest, MultiOutput, CalibratedClassifierCV, a selector) one of whose nested estimators is a
#: search: its fit-time admission admits each such search again for that fit (ensemble/meta_admit_named.mojo
#: `meta_carrier_renew`), as scikit-learn fits a clone of the search inside the carrier. Written by
#: ensemble/meta_admit_named.mojo `meta_admit_named` after the kind's admission; NEW does not read word 5.
comptime META_PARAM_RENEW_NESTED = 2.0
#: The same word of a carrier over no such search one of whose nested estimators, at any depth, is a frozen classifier: each
#: of its fits compares that classifier's classes with those of the y it hands it (ensemble/meta_frozen_admit.mojo), and
#: nothing is admitted again (lane w971a).
comptime META_PARAM_RENEW_COMPARED = 3.0


def meta_carrier_renews(plan: MemberPlan) -> Bool:
    """Whether a state on `plan` is a carrier of a nested search (`META_PARAM_RENEW_NESTED`; never a search, whose own
    renew admits its base). An RFE or a SelectFromModel over a search is one to the meta-estimator around it (lane w983);
    its own fit asks `meta_rfe_renews` first. Three compares."""
    if plan.family != MEMBER_FAMILY_ENSEMBLE or len(plan.params) != META_PARAM_COUNT:
        return False
    var kind = Int(plan.params[0])
    if kind == META_SEARCH_CLASSIFIER or kind == META_SEARCH_REGRESSOR:
        return False
    return plan.params[META_PARAM_SERVING] == META_PARAM_RENEW_NESTED


def meta_carrier_compares(plan: MemberPlan) -> Bool:
    """Whether a state on `plan` is a carrier of a frozen classifier and of no nested search
    (`META_PARAM_RENEW_COMPARED`). Three compares."""
    return (plan.family == MEMBER_FAMILY_ENSEMBLE and len(plan.params) == META_PARAM_COUNT
            and plan.params[META_PARAM_SERVING] == META_PARAM_RENEW_COMPARED)


#: The same word of a meta-estimator that hands its own y on to a classifier Pipeline with a step that reads y as numbers
#: (`meta_values_asked`, at any depth), and holds neither a nested search nor a frozen classifier: each of its fits encodes
#: y's labels and keeps their numbers for the fits below (ensemble/meta_admit_named.mojo `_values_given`).
comptime META_PARAM_RENEW_VALUES = 4.0


def meta_values_renews(plan: MemberPlan) -> Bool:
    """Whether a state on `plan` is marked META_PARAM_RENEW_VALUES (never a search, whose own renew does it). Three
    compares."""
    return (plan.family == MEMBER_FAMILY_ENSEMBLE and len(plan.params) == META_PARAM_COUNT
            and plan.params[META_PARAM_SERVING] == META_PARAM_RENEW_VALUES)


def meta_carrier_alone(plan: MemberPlan) -> Bool:
    """Whether what a fit of a state on `plan` admits is all below it, a nested search (`meta_carrier_renews`) or a frozen
    classifier's classes (`meta_carrier_compares`), and nothing of its own kind's: a Voting, a Bagging, a OneVsRest, a
    Pipeline that ends in an estimator that reads -1 as no label: its column-vector y is raveled, with the warning, as that
    of the same estimator over any other is. Asked only of a fit given an (n, 1) y."""
    return ((meta_carrier_renews(plan) or meta_carrier_compares(plan) or meta_values_renews(plan)
             or _kind_renew(plan, META_PIPE_CLASSIFIER, META_PARAM_RENEW_SEMI | META_PARAM_DICTS_READ)) and not (
        meta_vote_renews(plan) or meta_columns_renews(plan) or meta_nested_names_renews(plan) or meta_more_renews(plan)
        or meta_rfe_renews(plan)  # (an RFE over a search: scikit-learn's leaves a column y as it is)
        or _kind_renew(plan, META_PIPE_CLASSIFIER, META_PARAM_RENEW_LABELS | META_PARAM_RENEW_FROZEN
                       | META_PARAM_LABELS_READ)))


#: NEW parameter [3] of a Pipeline / ColumnTransformer plan (lane w28-compose; its OWN word, never word 5, which a
#: carrier of a nested search takes, META_PARAM_RENEW_NESTED: the two marks live together): the fold count word, which
#: these kinds do not read (only Stacking, CalibratedClassifierCV and the searches do). For a ColumnTransformer:
#: META_PARAM_RENEW_COLUMNS, its columns given by NAME, resolved from each fit's feature names
#: (ensemble/meta_admit_union.mojo `meta_columns_renew`); for a classifier Pipeline: META_PARAM_RENEW_LABELS, a step
#: that reads y as numbers, fitted on the labels' values (ensemble/meta_admit_pipeline.mojo `meta_pipe_renew`). Written by
#: those admissions. The word is a set of bits: RENEW_COLUMNS 1, RENEW_LABELS 2, and RENEW_NESTED_NAMES 4 (a Pipeline,
#: FeatureUnion or ColumnTransformer one of whose nested estimators is a ColumnTransformer by name that reads the
#: carrier's own X: a Pipeline's first fitted step, a FeatureUnion's entry; its columns are resolved into that nested
#: plan from the carrier fit's feature names, ensemble/meta_admit_union.mojo `meta_nested_columns_renew`).
comptime META_PARAM_KIND_RENEW = 3
comptime META_PARAM_RENEW_COLUMNS = 1
#: The same word of a OneVsOneClassifier over an estimator that reads a precomputed matrix (lane w983): what its
#: pairwise_indices_ is read by (core/schema/meta_more.json "none_unless_word"); nothing is admitted at its fits for it
comptime META_PARAM_PAIRWISE = 1
comptime META_PARAM_RENEW_LABELS = 2
comptime META_PARAM_RENEW_NESTED_NAMES = 4
#: Lane w931a: a classifier Pipeline whose last step is a FrozenEstimator (its classes are that estimator's, compared with
#: the fit's: ensemble/meta_admit_pipeline.mojo `meta_pipe_renew`), and one of whose other steps reads y.
comptime META_PARAM_RENEW_FROZEN = 8
comptime META_PARAM_RENEW_FROZEN_Y = 16
#: Lane w965a: a classifier Pipeline whose last step is another meta-estimator (never a FrozenEstimator itself) and alone
#: reads y: the pipeline's classes are whatever that step answers, so a search in it over a frozen classifier is fitted as
#: on its own (model_selection/meta_admit_search.mojo `_leaves_classes`). It asks for no admission of its own.
comptime META_PARAM_RENEW_ALONE = 32
#: A classifier Pipeline that ends in an estimator that reads the label -1 as "no label" (a SelfTrainingClassifier, a
#: LabelPropagation, a LabelSpreading, at any depth: ensemble/ensemble_member.mojo `meta_plan_semi`): its fit-time admission
#: hands that estimator the mark (ensemble/meta_unlabelled.mojo), as scikit-learn hands every step y as given.
comptime META_PARAM_RENEW_SEMI = 64
#: A Pipeline that ends in no classifier, whose every step that reads y reads it as classes (SelectKBest(f_classif) before a
#: PCA): a y of texts has no number to hand such a Pipeline, so its fit-time admission codes it
#: (ensemble/meta_admit_pipeline.mojo `meta_pipe_renew`); a y of numbers it is given as any other.
comptime META_PARAM_RENEW_TEXTS = 128
#: Audit w1055a: a Pipeline, a FeatureUnion or a ColumnTransformer that holds, at any depth, an estimator that is handed class
#: codes and reads which labels they are (UMAP's target_metric 'categorical' and 'string'): its fit-time admission keeps what
#: the labels are, numbers or texts, and each fit below is told (`meta_labels_read`, `meta_values_tell`).
comptime META_PARAM_LABELS_READ = 256
#: The same of a classifier in it, at any depth, that is given a class_weight dict (or is a DummyClassifier with a constant):
#: the dict is keyed by the labels of the y it is fitted on, so what its codes stand for is kept and told likewise
#: (`meta_dicts_read`); a column-vector y is raveled as without the dict (`meta_carrier_alone`).
comptime META_PARAM_DICTS_READ = 512


@always_inline
def _kind_renew(plan: MemberPlan, kind: Int, bit: Int) -> Bool:
    if plan.family != MEMBER_FAMILY_ENSEMBLE or len(plan.params) != META_PARAM_COUNT or Int(plan.params[0]) != kind:
        return False
    return (Int(plan.params[META_PARAM_KIND_RENEW]) & bit) != 0


def meta_columns_renews(plan: MemberPlan) -> Bool:
    """Whether a state on `plan` is a ColumnTransformer whose columns are given by name (`META_PARAM_RENEW_COLUMNS` in
    its own word). Three compares."""
    return _kind_renew(plan, META_COLUMNS, META_PARAM_RENEW_COLUMNS)


def meta_pipe_renews(plan: MemberPlan) -> Bool:
    """Whether a state on `plan` is a classifier Pipeline with a step that reads y as numbers, or whose last step is a
    FrozenEstimator or reads -1 as no label (`META_PARAM_RENEW_LABELS`, `META_PARAM_RENEW_FROZEN`, `META_PARAM_RENEW_SEMI`
    in its own word) or that holds an estimator that reads which labels its codes are (`META_PARAM_LABELS_READ`) or is
    given a dict keyed by them (`META_PARAM_DICTS_READ`); or a Pipeline that ends in no classifier and reads y as classes alone (`META_PARAM_RENEW_TEXTS`). Three compares."""
    return (_kind_renew(plan, META_PIPE_CLASSIFIER,
                        META_PARAM_RENEW_LABELS | META_PARAM_RENEW_FROZEN | META_PARAM_RENEW_SEMI
                        | META_PARAM_LABELS_READ | META_PARAM_DICTS_READ)
            or _kind_renew(plan, META_PIPE_REGRESSOR, META_PARAM_RENEW_TEXTS))


def meta_nested_names_renews(plan: MemberPlan) -> Bool:
    """Whether a state on `plan` is a composition one of whose nested estimators is a ColumnTransformer by name on the
    carrier's own X (`META_PARAM_RENEW_NESTED_NAMES`). A few compares."""
    if plan.family != MEMBER_FAMILY_ENSEMBLE or len(plan.params) != META_PARAM_COUNT:
        return False
    var kind = Int(plan.params[0])
    if kind != META_PIPE_CLASSIFIER and kind != META_PIPE_REGRESSOR and kind != META_UNION and kind != META_COLUMNS:
        return False
    return (Int(plan.params[META_PARAM_KIND_RENEW]) & META_PARAM_RENEW_NESTED_NAMES) != 0


def meta_names_at_fit(plan: MemberPlan) -> Bool:
    """Whether a fit of a state on `plan` reads its feature names in its fit-time admission (a ColumnTransformer by
    name, or a composition holding one): the C entry keeps them before the fit. A few compares."""
    return meta_columns_renews(plan) or meta_nested_names_renews(plan)


@always_inline
def meta_more_kind(kind: Int) -> Bool:
    """THE MORE KINDS (lane w550-a7): OneVsOneClassifier .. FrozenEstimator, and a classifier in a regressor's place
    (META_OVO .. META_NUMBERED). Two compares."""
    return kind >= META_OVO and kind <= META_NUMBERED


def meta_numbered_plan(plan: MemberPlan) -> Bool:
    """Whether `plan` is a classifier in a regressor's place (META_NUMBERED). Two or three compares."""
    return plan.family == MEMBER_FAMILY_ENSEMBLE and len(plan.params) > 0 and Int(plan.params[0]) == META_NUMBERED


def meta_more_renews(plan: MemberPlan) -> Bool:
    """Whether a state on `plan` is a FixedThresholdClassifier or a TunedThresholdClassifierCV (lane w550-a7): its fit
    reads the labels' values (pos_label's class, a scorer's positive label 1), so the fit-time admission encodes them
    once and writes the codes it needs into the state (ensemble/meta_admit_more.mojo `meta_more_renew`). Three
    compares."""
    if plan.family != MEMBER_FAMILY_ENSEMBLE or len(plan.params) != META_PARAM_COUNT:
        return False
    var kind = Int(plan.params[0])
    return kind == META_FIXED_THRESHOLD or kind == META_TUNED_THRESHOLD


def meta_admit_renews(plan: MemberPlan) -> Bool:
    """Whether a META state on `plan` is admitted again at each fit (core/meta_admit_named.mojo `meta_admit_renew`): a
    search (`meta_search_renews`), a Stacking, a CalibratedClassifierCV or a MultiOutputClassifier
    (`meta_vote_renews`), an RFE over a search (`meta_rfe_renews`), a carrier of a nested search
    (`meta_carrier_renews`, lane w22-meta), a ColumnTransformer with columns by name (`meta_columns_renews`, lane
    w28-compose), a classifier Pipeline with a step that reads y as numbers (`meta_pipe_renews`, lane w28-compose), a
    threshold classifier that reads its labels' values (`meta_more_renews`, lane w550-a7), a carrier of a frozen
    classifier (`meta_carrier_compares`, lane w971), a ClassifierChain or a RegressorChain, which reads the folds given
    after construction (`meta_chain_kind`, lane w983), a meta-estimator that hands its y on to a Pipeline with a step that
    reads it as numbers (`meta_values_renews`, lane w983). The C owner's fit asks it once per fit: a state of any other family
    pays one family compare (inside each test). ONE question for every kind."""
    return (meta_search_renews(plan) or meta_vote_renews(plan) or meta_rfe_renews(plan) or meta_carrier_renews(plan)
            or meta_columns_renews(plan) or meta_pipe_renews(plan) or meta_nested_names_renews(plan)
            or meta_more_renews(plan) or meta_carrier_compares(plan) or meta_chain_kind(plan) or meta_values_renews(plan))


def meta_outputs_kind(plan: MemberPlan) -> Bool:
    """Whether the fit of a META state on `plan` takes targets or labels of several outputs, a column each, and reads them in
    a hand-off slot (lane w1143): a MultiOutput's and a chain's, and (lane w1177) a search's, whose own fit brings home a y
    that its candidates read on the host (ensemble/ensemble_member.mojo `_fit_search`). A few compares, once per fit given
    a y in a slot."""
    if len(plan.params) < 1:
        return False
    var kind = Int(plan.params[0])
    return kind == META_MULTI_CLASSIFIER or kind == META_MULTI_REGRESSOR or meta_chain_kind(plan) or meta_searches(plan)


def meta_y_there(plan: MemberPlan) -> Bool:
    """Whether a state on `plan` that is admitted again at each fit (`meta_admit_renews`; no search, no threshold classifier)
    may be handed its y in a hand-off slot all the same (lane w1143): its admission reads folds alone, or codes the labels
    where they lie (ensemble/meta_admit.mojo `meta_admit_encode_there`): a Stacking, a CalibratedClassifierCV, a
    MultiOutputClassifier and a chain, over no search and no frozen classifier, whose admissions read y's words; and (lane
    w1177) an RFECV and a SequentialFeatureSelector, whose cross-validation is admitted as a search is, its labels coded
    where they lie (model_selection/meta_admit_search.mojo `_fit_labels_there`). A few compares, once per question of a
    Session."""
    if not (meta_vote_renews(plan) or meta_chain_kind(plan)
            or (meta_is_rfe(plan) and plan.params[2] == META_RFE_RENEW_CARRIER)):
        return False
    return not (meta_carrier_renews(plan) or meta_carrier_compares(plan))


def meta_chain_kind(plan: MemberPlan) -> Bool:
    """A ClassifierChain's or a RegressorChain's plan (lane w983). Three compares."""
    if plan.family != MEMBER_FAMILY_ENSEMBLE or len(plan.params) != META_PARAM_COUNT:
        return False
    var kind = Int(plan.params[0])
    return kind == META_CHAIN_CLASSIFIER or kind == META_CHAIN_REGRESSOR
