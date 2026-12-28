# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FITTED NESTED ESTIMATORS AS C STATES (lane p3-e0b, pass 3, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 3.3):
the handle-valued attributes of the meta-estimators, in the ONE form lane E1c's audit gave best_estimator_ (a RESULT
of the C entry `mojolearn_estimator_result`: an int64 field of NEW state handles the CALLER OWNS, freed with
mojolearn_member_free, and an int64 `family` field beside it). Every attribute below is that form:

  estimators_               VotingClassifier / VotingRegressor (the fitted clones in order, 'drop' left out),
                            StackingClassifier / StackingRegressor (the bases fitted on every row), OneVsRestClassifier
                            (the units), MultiOutputClassifier / MultiOutputRegressor (one per output), BaggingClassifier
                            / BaggingRegressor (the members), AdaBoostClassifier / AdaBoostRegressor (the kept rounds)
  named_estimators_         Voting* / Stacking*: one handle per entry of the `estimators` the state was made with, in
                            their order (0 for an entry 'drop': scikit-learn's Bunch holds 'drop' there); the names are
                            the caller's (get_param('estimators'))
  final_estimator_          Stacking*: the final estimator (a one-element field)
  calibrated_classifiers_   CalibratedClassifierCV: each kept pair's fitted base (its calibrators stay in the state:
                            predict_proba reads them; RESULT p3-e0b "C FORM")
  estimator_                RFE: the final estimator fitted on the selected columns
  imputation_sequence_      IterativeImputer over a supplied estimator: each step's fitted estimator, with
                            `feat_idx` (int64 [steps]), `neighbor_feat_idx` (int64, every step's neighbours one after
                            the other) and `neighbor_counts` (int64 [steps]); the built-in estimator is refused in words
  (best_estimator_ of a search: core/meta_admit_search.mojo `_best_estimator`, through `meta_fitted_clone` below)

THE CLONE (`meta_fitted_clone`): a NEW C state of the nested estimator's class made by name with the values it was
made with (core/member_host_door.mojo `member_host_new_named`, the one construction every C state takes; a Bagging's
or an AdaBoost's member with its `_sub_seed(seed, u)` random_state, as the Python PACK's clones), the fitted nested
state's blocks copied in (`meta_fitted_copy`: the save / restore walk of capi/mojolearn_core.h
`mojolearn_member_export` / `_import`), its labels kept as the Python PACK labels that member (the class CODES a
vote, a stack, a Bagging, an AdaBoost and a OneVsRest fit their members on: scikit-learn's encoded fits; the
meta-estimator's own labels for an RFE's estimator_, a calibrated pair's base and a MultiOutputClassifier's output),
minted in the state table. It is INDEPENDENT of the meta-estimator: a later fit or free of the meta-estimator does
not touch it, and freeing it does not touch the meta-estimator. Each read makes new states: read once, keep the
handles.

ONE CLONE PER READ, NOT A CACHE (audit-p3-e0b, decided from what Python does). Python's `estimators_` is a list of
references to the fitted objects: a user looping over it pays nothing per item, and a reference taken before a refit
keeps the OLD fitted estimator alive (scikit-learn's fit makes new clones; the old objects live while referenced). The
C form keeps both properties at one cost per READ, never per item: one read answers every handle of the attribute in
one RESULT (a loop over the RESULT's field reads no state), and each handle is the caller's own state, which survives
the meta-estimator's refit and free as a Python reference does. A cache of clones inside the META state was rejected:
(1) the handles are the CALLER's to free (mojolearn_member_free), so a cached handle handed out twice is freed twice
or held by a freed owner; reference-counted holders (core/member_state_table.mojo `member_state_hold`) defer a FREE
but never survive a REFIT of the holder, whose nested states `_drop_states` frees; (2) invalidating at refit would
leave a caller's earlier handles dangling, which Python never does. Adapters that expose the attribute as a property
read it once per access of the whole list (the generated runtimes cache nothing: a user who wants the list twice keeps
the handles).

THE TRAINING ROWS OF A CLONE (kNN, a kernel estimator, GP: MEMBER_BORROWS_FIT kinds). The clone's IMPORT copies every
block, so a clone of a neighbors member holds its own copy of the training set: O(rows x features) per clone per read.
Shared read-only storage was weighed and rejected: the one lent form the ABI has (MEMBER_REFS_LENT on IMPORT) is read
by three members only (hierarchy, Spectral, Gp) and pins words of the META's nested state, which the META's next fit or
FREE releases while the caller's handle must outlive both (a Python reference to an old fitted KNeighborsClassifier
keeps its own `_fit_X`). The copy is therefore the contract, bounded by the read: it is paid once per read of a handle
attribute, never by a fit, a predict or any other operation, and only by the caller who asks for the handles.

IS A FITTED CLONE SAFE FOR AN ESTIMATOR THAT KEEPS READING ITS TRAINING ARRAYS (MEMBER_BORROWS_FIT: neighbors, GP,
kernel ridge ...)? Yes, by THE LIFETIME RULE (core/member_abi.mojo): the C owner's fit sends MEMBER_EXPORT_OWN to the
meta-estimator after its fit (core/member_host_door.mojo, a kind with MEMBER_BORROWS_FIT, which every META kind
answers), and the META member forwards it to every nested state (core/ensemble_member.mojo `_export`), so a nested
state reads only words it owns; its exported block VIEWS point into those words, and IMPORT without
MEMBER_REFS_LENT (flags 0 here) COPIES every block into the new state. The clone therefore holds its own copy of the
training rows and outlives the meta-estimator. (Lane E1c's doubt, answered by reading those three places; RUN OWED:
the smoke case "a clone predicts after the meta-estimator is freed".)

THE PUBLICATION BLOCKS. A member's walk by index may hand out derived PUBLICATION views (coef_ / intercept_ computed
from its own weight words) that its IMPORT refuses (glm/logistic_member.mojo `_import`: "imports its scalars and weight
blocks, not block 1"; lane E0's DEVIATION 2). The walk imports every block in order; a refusal of a non-final block
named MEMBER_BLOCK_COEF, MEMBER_BLOCK_INTERCEPT or MEMBER_BLOCK_FEATURE_IMPORTANCES (the shared names a member derives
from what it imports) is passed over, and the final block's MEMBER_IMPORT_DONE check still refuses an incomplete
state in the member's words (RESULT p3-e0b SHARED NEEDS: the member owners make IMPORT pass over their own derived
blocks, as the ABI's RESTORE contract says; then this tolerance goes).

SERVED SINCE nested-meta AUDIT I (2026-12-09): a nested META member as a clone (`meta_fitted_clone` hands it to
core/member_meta_archive.mojo `meta_fitted_meta_clone`, the body a search's META best_estimator_ takes: made by name,
the fitted walk saved and loaded into a new state with its own plan store entry; its nested estimators' handles must
still be live, as for that best_estimator_) and initial_imputer_ (the schema's state attribute through
core/member_host_door.mojo `member_host_attribute_state`). SERVED SINCE lane w4-core-owed: estimators_ of THE BATCHED
ROUTE of a Bagging, its one forest's trees sliced into tree states (`_batched_trees`). C_PENDING (refused in words):
IterativeImputer's built-in estimator's steps (BayesianRidge states made from the ridge's run words).

SECOND BINARY: compiled into the C library only (it reads the C state table); no state of its own. Cost: once per
attribute read: one construction, one walk of the nested state's blocks (one copy each) and one mint per handle;
nothing per call, fit or row of any other operation. Serial by nature: a handful of nested members, each a metadata
construction and a block copy (the member's IMPORT copies over its own row tasks).
"""
from std.memory import bitcast
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call,
    MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE,
    MEMBER_BLOCK_COEF, MEMBER_BLOCK_INTERCEPT, MEMBER_BLOCK_FEATURE_IMPORTANCES, MEMBER_F64, MEMBER_I64,
    MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_SCALARS, MEMBER_F32, MEMBER_I32,
    MEMBER_BOOL,  # lane w550-a2a: RFECV's split<i>_support
    MEMBER_CAN_CLASSIFIER,  # audit w934a: the class count of a fitted copy
)
from core.member_families import MEMBER_FAMILY_ENSEMBLE
from core.member_host_door import member_host_new_named
from core.member_host_params import member_host_named_state  # (lane w695) a META made by name (`meta_named_state`)
# lane w80-shapes: a from-fit leaf copy keeps the given shape where it reads none (`meta_fitted_clone_shaped`)
from core.member_host_surface import member_host_shape, member_host_shape_from_fit
from core.member_host_door import member_host_attribute_state  # nested-meta AUDIT I: initial_imputer_
from core.member_schema_run import schema_attribute_find  # nested-meta AUDIT I
from core.member_meta_archive import meta_fitted_meta_clone  # nested-meta AUDIT I: a fitted nested META as a state
# lane meta-rest: a fitted nested META the other library made, handed out by that library
from core.member_meta_archive import MetaForeignNested, meta_foreign_fitted_handle
from core.member_labels import MemberLabels, MEMBER_LABELS_TEXT
from core.member_schema_cache import schema_estimator_ref
from core.member_schema import schema_find  # w520-s2-audit: OneVsRestClassifier.label_binarizer_
from core.member_abi import MEMBER_OP_FIT, MEMBER_FIT_OPTIONS  # w520-s2-audit: label_binarizer_'s fit
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_ESTIMATOR_LIST, SCHEMA_HANDLE_DROP,
)
from core.member_schema_types import SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL  # lane w62-nested-export: `_unit_shape`
from core.member_state_table import MemberStatePtr, member_state_mint
from core.member_state_drop import member_state_free_made, member_state_mint_or_free, member_state_unmade  # lane w904
from core.result_store import ResultArray
from ensemble.ensemble_member import (
    MetaStateView, meta_state_view, META_VOTE_CLASSIFIER, META_VOTE_REGRESSOR, META_STACK_CLASSIFIER,
    META_STACK_REGRESSOR, META_OVR, META_CALIBRATED, META_BAG_CLASSIFIER, META_BAG_REGRESSOR, META_ADA_CLASSIFIER,
    META_ADA_REGRESSOR, META_MULTI_CLASSIFIER, META_MULTI_REGRESSOR, META_RFE_CLASSIFIER, META_RFE_REGRESSOR,
    META_ITERIMP,
    meta_columns_output_bounds,  # lane w520-s5: ColumnTransformer.output_indices_
    META_BLOCK_RFE_TAIL, dense_block_view,  # lane w550-a2: RFECV's cv_results_; lane w904a: one body, its copy deleted
)
from core.meta_words import META_PIPE_CLASSIFIER, META_PIPE_REGRESSOR  # lane w25-pipeline: named_steps
from core.meta_words import META_UNION, META_COLUMNS  # lane w25-pipeline: named_transformers(_), transformers_
from core.meta_words import META_TTR  # lane w25-pipeline: regressor_, transformer_
# lane w550-a7: THE MORE KINDS' estimators_, estimator_, classes_ and cv_results_
from core.meta_words import (
    META_OVO, META_ECOC, META_CHAIN_CLASSIFIER, META_CHAIN_REGRESSOR, META_SELF_TRAINING, META_FIXED_THRESHOLD,
    META_TUNED_THRESHOLD,
)
from ensemble.ensemble_member import meta_state_prefit_labels  # lane w931: a prefit stack's bases' classes
from ensemble.ensemble_member import meta_plan_frozen_answers  # lane w971a: a frozen classifier's own classes
from ensemble.ensemble_member import meta_state_more_words
from core.member_schema_types import SCHEMA_HANDLE_PASSTHROUGH  # lane w25-pipeline: a 'passthrough' step
# lane seams (2026-12-10): the owner's steps through the digest's seam (core/seam_verify.mojo: the direct call in the
# single library, the prep unit in a split build), not the owner's module (rule b)
from core.seam_verify import seam_meta_iterimp_steps
from core.meta_iterimp_words import MetaIterImpSteps  # audit verify-parts: the type moved to core words
from xtrees.trees_boost_run import _sub_seed
from core.state_copy_words import state_copy_refusal  # audit w934a: a refused copy in the user's words
from core.meta_fitted_copy import meta_fitted_copy  # lane untangle2-meta: the walk's one body, moved unchanged
from ensemble.forest_member_flags import FM_BLOCK_TREE_IMPORTANCES  # a batched Bagging's per-tree importances
from ensemble.forest_member_flags import FM_BLOCK_NODE_COUNTS  # each tree's slice of the forest's node counts

comptime _PENDING = "NotImplementedError: mojolearn core C API: "


# ------------------------------------------------------------ the walk and the clone (ONE body: every handle attribute)
# lane untangle2-meta (2026-12-09): `_derived` and `meta_fitted_copy` moved unchanged to core/meta_fitted_copy.mojo
# (model-free; Parallel's twin names it there too) and imported back above: every caller here calls the same body.


def meta_named_state(index: Int, keys: List[String], values: List[SchemaValue]) raises -> Int:
    """(lane lack-a3) A NEW C state of schema estimator `index` made by name with `keys` / `values` and minted (no fit:
    a specification such as a search's scorer_, a make_scorer state); its handle, which the CALLER OWNS. On a refused
    mint the state is freed. Once per handle read.
    (lane w695) A META class (RFECV's and SequentialFeatureSelector's carrier GridSearchCV, model_selection/
    meta_admit_select.mojo `_construction_carrier`, ensemble/meta_admit_named.mojo `_selector_renew`) through the ONE
    construction dispatch (core/member_host_params.mojo `member_host_named_state`: its kind's admission, the form
    model_selection/msel_cv_entry.mojo `_carrier` and meta_admit_search.mojo `_named_lent` take): `member_host_new_named`
    refuses every META ("is a meta-estimator: it is made with its nested estimators' state handles ..."), so every
    RFECV / SequentialFeatureSelector construction and fit was refused (the first verify run, local-units-r9: RFECV,
    SequentialFeatureSelector, identity.fs-rfecv). One family compare per such construction."""
    var meta = schema_estimator_ref(index)[].family == MEMBER_FAMILY_ENSEMBLE
    var made = member_host_named_state(index, keys, values) if meta else member_host_new_named(index, keys, values)
    var kept = MemberSchemaRecord()
    swap(kept, made.record)
    return member_state_mint_or_free(made.plan, made.state, kept^)


# lane w80-shapes (2026-12-14): `meta_fitted_clone`, the form with no fitted shape, is deleted: its two last callers
# (a search's best_estimator_ of a leaf base, cross_validate's kept fold estimators) now hand the search's / the
# carrier's shape, so every clone is `meta_fitted_clone_shaped`; "meta_fitted_clone" in a note elsewhere names it.


def meta_fitted_clone_shaped(index: Int, keys: List[String], values: List[SchemaValue], src: MemberPlan, src_state: Int,
                             labels: List[MemberLabels], fitted_shape: List[Int], y_dtype: Int) raises -> Int:
    """A NEW C state of schema estimator `index` made by name with `keys` / `values`, the fitted nested state
    `src_state` (on `src`) copied into it (`meta_fitted_copy`), `labels` kept as its fit's classes (none: a regressor,
    or a classifier answering class codes), minted in the state table: its handle, which the CALLER OWNS (module note).
    `y_dtype` the fit's y word those labels came with (MemberSchemaRecord.y_dtype of the state that kept them; -1
    unknown): kept beside TEXT labels so the clone answers them in the fit's form (core/member_present.mojo
    `member_present_text_form`; lane w15-audit item 2: a best_estimator_ / RFE / calibrated copy dropped it). On a
    refusal the new state is freed and nothing is minted. Once per handle read.
    `fitted_shape` (lane w62-nested-export): [features, outputs, classes] of the input the nested state was fitted on
    (`_unit_shape`; empty: not known), kept by a nested META clone's record: an ENSEMBLE state has no shape reading of
    its own (core/member_host_surface.mojo `member_host_shape_from_fit`), so without it the clone refused
    n_features_in_ "no fitted-shape reading for the Ensemble member family". A leaf clone keeps it only when its
    family has no block reading of its own (lane w80-shapes: SVM, NaiveBayes, GP, ...); a family that reads its blocks
    answers from them (a kept shape would override that reading)."""
    if index < 0:
        raise Error("RuntimeError: mojolearn core C API: a fitted nested estimator was not made by name (no schema "
            + "estimator to clone it from)")
    if schema_estimator_ref(index)[].family == MEMBER_FAMILY_ENSEMBLE:
        # nested-meta AUDIT I (was refused here): a fitted nested META as a NEW state, by the one body a search's META
        # best_estimator_ takes (core/member_meta_archive.mojo `meta_fitted_meta_clone`: the class made by name with
        # its nested settings, THE MODEL FILE'S ONE WALK of the fitted state saved and loaded into a new state with
        # its OWN plan store entry, nested states and lent words, minted; the caller owns it, and freeing or refitting
        # this meta-estimator never reaches it). Once per read. Lane w62-nested-export: its fitted shape is the caller's
        # `fitted_shape` (was always empty, so the clone refused n_features_in_: native check nested_meta_exports case
        # 0, box job cpc1-0004)
        return meta_fitted_meta_clone(index, keys, values, src, src_state, labels, fitted_shape, y_dtype)
    var made = member_host_new_named(index, keys, values)
    var handle = 0
    try:
        # audit w934a: a caller that hands an estimator's own state (a conformal class's or an explainer's fitted one, a
        # search base's) hands its plan, which keeps no class count: the copy of a fitted LinearSVC was refused as lacking
        # it. The labels say it, else the fitted shape of a fit on class codes. One plan copied, once per handle read
        var source = src.copy()
        if source.classes == 0 and len(labels) == 1:
            source.classes = labels[0].count()
        elif (source.classes == 0 and len(labels) == 0 and len(fitted_shape) == 3
              and (made.record.mask & MEMBER_CAN_CLASSIFIER) != 0):
            source.classes = fitted_shape[2]
        try:
            meta_fitted_copy(source, src_state, made.plan, made.state)
        except refused:
            raise Error(state_copy_refusal(String("a class that keeps its own fitted estimator"),
                                           schema_estimator_ref(index)[].name, String(refused)))
        if len(labels) > 1:
            # lane owed-core: a MULTI-OUTPUT fit's classes, one table per output (a prefit copy of a k-NN / tree /
            # forest classifier fitted on a 2-D y, core/member_host_params.mojo, hands its record's whole list): all
            # kept, so classes_ answers one list per output as the source does. It kept output 0's table only, and
            # classes_ answered that one list
            made.record.keep_labels_outputs(labels.copy())
        elif len(labels) > 0:
            made.record.keep_labels(labels[0].copy())
        if len(labels) > 0 and labels[0].dtype == MEMBER_LABELS_TEXT:
            made.record.y_dtype = y_dtype  # (lane w15-audit item 2: the TEXT labels' form, one word)
        # lane w62-compose-names: the copy HOLDS the fit (meta_fitted_copy imported it), so its record says so, as
        # `meta_fitted_meta_clone` (core/member_meta_archive.mojo) and the state-attribute read
        # (core/member_host_door.mojo) mark theirs. It was left False, and every record-checked read of the copy
        # (get_feature_names_out of a Pipeline / FeatureUnion / ColumnTransformer entry, core/member_names.mojo and
        # core/member_names_rules.mojo) raised NotFittedError on a fitted member. One Bool store per handle read
        made.record.fitted = True
        if len(fitted_shape) == 3 and member_host_shape_from_fit(made.plan.family):
            # lane w80-shapes: a LEAF copy of a family whose shape is the one its last fit saw (SVM, NaiveBayes, GP,
            # the k-NN family, ...: core/member_host_surface.mojo `member_host_shape_from_fit`) had none: the copy
            # was never fitted through the door, so its record kept no shape, and n_features_in_ / n_classes_ of a
            # best_estimator_, calibrated_classifiers_ / estimators_ entry, set_params or conformal copy of a fitted
            # SVC were refused "no fitted-shape reading for the ... member family". It keeps the caller's
            # `fitted_shape` (the source's own record shape, or the META's `_unit_shape`) only where the copy has no
            # reading of its own: a family that reads its blocks (Logistic, the trees, XLinear, ...) answers from
            # them as before, so no kept shape ever overrides a block reading. One shape read (an export view, or
            # the refusal's words) once per handle read of a from-fit leaf; nothing for any other copy
            var reads_own = True
            try:
                _ = member_host_shape(made.plan, made.state, made.record.mask, made.record.kind, List[Int]())
            except:
                reads_own = False
            if not reads_own:
                made.record.fitted_shape = fitted_shape.copy()
                # lane w97-shapes-check (2026-12-14): the fingerprint-GP width branch of audit w80a-state (1731864cc3:
                # SCALARS word 2 over a META's packed column count) is removed: it changed no answer. A META's shape
                # reaches here only from a fit of a META on X (`_unit_shape`, a search's best_estimator_, cross_validate's
                # kept units, the IterativeImputer's steps), and every META fit refuses packed words before its members
                # see them (ensemble/ensemble_member.mojo `_fit_check`, ensemble/meta_pipeline_run.mojo, the search
                # folds' core/member_fold_x.mojo: "reads X as a dense host float32 view"; box job cpc1-0020). Every
                # other caller (a conformal estimator_, a prefit parameter, a search's base copy) hands the source's
                # OWN record shape, which the door already keeps in bits for a Tanimoto GP on unsigned words
                # (core/member_host_door.mojo, w31-pa), the value word 2 held. Recoverable at 1731864cc3.
        var kept = MemberSchemaRecord()
        swap(kept, made.record)
        handle = member_state_mint(made.plan.copy(), made.state, kept^)
    except error:
        member_state_unmade(made.plan, made.state)
        raise error^
    return handle


# ------------------------------------------------------------ RESULT arrays


def _i64_field(var name: String, values: List[Int]) -> ResultArray:
    var data = List[UInt8](capacity=8 * len(values))
    for i in range(len(values)):  # driver-loop: over one field's values (once per read)
        var bits = UInt64(values[i]) if values[i] >= 0 else ~UInt64(-values[i] - 1)
        for b in range(8):  # small-loop(one int64's bytes, little-endian)
            data.append(UInt8((bits >> UInt64(8 * b)) & 255))
    return ResultArray(name^, MEMBER_I64, 1, len(values), 0, data^)


def _f64_row(var name: String, src: MutPointer[Float64, MutUntrackedOrigin], count: Int) -> ResultArray:
    """One float64 field of `count` words read from `src` (little-endian bytes, as `_i64_field`)."""
    var data = List[UInt8](capacity=8 * count)
    for i in range(count):  # driver-loop: over one field's values (once per read)
        var bits = bitcast[DType.uint64](src[unsafe_offset=i])
        for b in range(8):  # small-loop(one float64's bytes, little-endian)
            data.append(UInt8((bits >> UInt64(8 * b)) & 255))
    return ResultArray(name^, MEMBER_F64, 1, count, 0, data^)


def _rfecv_results(view: MemberMatrix) raises -> List[ResultArray]:
    """RFECV's cv_results_ (scikit-learn's dict, lane w550-a2) from the tail [F, P, P counts, F x P scores, P means,
    P deviations]: mean_test_score, std_test_score, split<i>_test_score for each fold, n_features (int64), each over
    the P feature counts in ascending order. Once per read."""
    var count = view.rows * view.cols
    if count < 2 or view.dtype != MEMBER_F64:
        raise Error("AttributeError: this estimator has no attribute 'cv_results_' (it is an RFECV's)")
    var w = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=view.data)
    var folds = Int(w[unsafe_offset=0])
    var points = Int(w[unsafe_offset=1])
    var head = 2 + points * (folds + 3)
    if folds < 0 or points < 0 or count < head + 1:
        raise Error("RuntimeError: mojolearn core: an RFECV's cross-validation table is malformed")
    var d = Int(w[unsafe_offset=head])
    if d < 0 or count != head + 1 + folds * points * d:
        raise Error("RuntimeError: mojolearn core: an RFECV's cross-validation table is malformed")
    var fields = List[ResultArray]()
    fields.append(_f64_row(String("mean_test_score"), w.unsafe_offset(2).unsafe_offset(points).unsafe_offset(folds * points), points))
    fields.append(_f64_row(String("std_test_score"), w.unsafe_offset(2).unsafe_offset(points).unsafe_offset(folds * points).unsafe_offset(points), points))
    for f in range(folds):  # driver-loop: over the folds (one field each)
        fields.append(_f64_row("split" + String(f) + "_test_score", w.unsafe_offset(2).unsafe_offset(points).unsafe_offset(f * points), points))
    # split<i>_ranking (int64, points x d, ascending counts): scikit-learn's step_ranking_, which RFE's loop raises by
    # one for every eliminated feature after each round, so at original step t (most columns first, t = P - 1 - q) a
    # feature first absent at step a has rank t - a + 2 and a kept one rank 1
    var supports_at = head + 1
    for f in range(folds):  # driver-loop: over the folds (one field each)
        var ranks = List[UInt8](capacity=8 * points * d)
        for q in range(points):  # small-loop(the points, ascending counts)
            var t = points - 1 - q
            for j in range(d):  # small-loop(the features of one point)
                var rank = 1
                if w[unsafe_offset=supports_at + (f * points + q) * d + j] == 0.0:
                    var a = t
                    while a > 0 and w[unsafe_offset=supports_at + (f * points + (points - a)) * d + j] == 0.0:  # small-loop(steps)
                        a -= 1
                    rank = t - a + 2
                var bits = UInt64(rank)
                for b in range(8):  # small-loop(one int64's bytes, little-endian)
                    ranks.append(UInt8((bits >> UInt64(8 * b)) & 255))
        fields.append(ResultArray("split" + String(f) + "_ranking", MEMBER_I64, 2, points, d, ranks^))
    for f in range(folds):  # driver-loop: over the folds (one field each)
        var mask = List[UInt8](capacity=points * d)
        for i in range(points * d):  # small-loop(one fold's support words)
            mask.append(UInt8(1) if w[unsafe_offset=supports_at + f * points * d + i] != 0.0 else UInt8(0))
        fields.append(ResultArray("split" + String(f) + "_support", MEMBER_BOOL, 2, points, d, mask^))
    var counts = List[Int](capacity=points)
    for q in range(points):  # driver-loop: over the feature counts
        counts.append(Int(w[unsafe_offset=2 + q]))
    fields.append(_i64_field(String("n_features"), counts))
    return fields^


def _handles_result(var name: String, handles: List[Int], families: List[Int]) -> List[ResultArray]:
    """The one form (module note): `name` int64 [n] handles the caller owns, `family` int64 [n]."""
    var out = List[ResultArray]()
    out.append(_i64_field(name^, handles))
    out.append(_i64_field(String("family"), families))
    return out^


def _release_all(handles: List[Int]):
    """A read that refuses after some clones were minted frees them (nothing is handed out half), each whole
    (core/member_state_drop.mojo `member_state_free_made`; lane w904: a clone of a nested meta-estimator left its plan
    store entry behind, once a read and, through ensemble/meta_names_run.mojo, once a get_feature_names_out call)."""
    for i in range(len(handles)):  # small-loop(the clones minted so far)
        member_state_free_made(handles[i])


# ------------------------------------------------------------ labels of a clone


def _code_labels(held: List[Int32], k: Int) -> List[MemberLabels]:
    """The labels a member fitted on class CODES holds (the Python PACK's `_codes_list(held, k)`): its held codes,
    or 0 .. k-1; none for a regressor (k 0)."""
    var out = List[MemberLabels]()
    if k < 1:
        return out^
    var words = List[UInt64]()
    if len(held) > 0:
        for c in range(len(held)):  # small-loop(a unit's held classes)
            words.append(bitcast[DType.uint64](Int64(Int(held[c]))))
    else:
        for c in range(k):  # small-loop(the classes)
            words.append(bitcast[DType.uint64](Int64(c)))
    out.append(MemberLabels(MEMBER_I64, words^))
    return out^


def _own_labels(record: MemberSchemaRecord, output: Int, held: List[Int32], k: Int) -> List[MemberLabels]:
    """The labels of a member fitted on the meta-estimator's own classes (an RFE's estimator_, a calibrated pair's
    base, a MultiOutputClassifier's output `output`): the meta-estimator's labels of that output, numbers or TEXT, at
    the held codes; class codes when the fit was given codes (no labels kept)."""
    var out = List[MemberLabels]()
    if k < 1:
        return out^
    if output >= len(record.labels):
        return _code_labels(held, k)
    ref labels = record.labels[output]
    if len(held) == 0:
        out.append(labels.copy())
        return out^
    if labels.is_text():
        var offsets = List[UInt64]()
        var text = List[UInt8]()
        for c in range(len(held)):  # small-loop(a unit's held classes)
            offsets.append(UInt64(len(text)))
            text.extend(labels.text_item(Int(held[c])))
        out.append(MemberLabels(offsets^, text^))
        return out^
    var words = List[UInt64]()
    for c in range(len(held)):  # small-loop(a unit's held classes)
        words.append(labels.words[Int(held[c])])
    out.append(MemberLabels(labels.dtype, words^))
    return out^


def _held(view: MetaStateView, u: Int) -> List[Int32]:
    return view.held[u].copy() if u < len(view.held) else List[Int32]()


def _seeded(index: Int, keys: List[String], values: List[SchemaValue], seed: Int, mut out_keys: List[String],
            mut out_values: List[SchemaValue]) raises:
    """The nested values with random_state = `seed` (a Bagging's / an AdaBoost's member: the Python PACK's
    `_pack_member(..., _sub_seed(seed, u))`). Lane w22-meta (THE GENERAL BAGGING ROUTE): a base whose schema
    `index` has no random_state (a LinearRegression under a Bagging) keeps its values as given (scikit-learn's
    `_set_random_states` sets only the random_state parameters an estimator has; appending one made the member's
    construction refuse an unknown keyword)."""
    out_keys = keys.copy()
    out_values = values.copy()
    var value = SchemaValue(SCHEMA_VALUE_INT, Float64(seed), Int64(seed), String(""))
    for i in range(len(out_keys)):  # small-loop(the nested estimator's named values)
        if out_keys[i] == "random_state":
            out_values[i] = value.copy()
            return
    if index < 0:
        return
    ref e = schema_estimator_ref(index)[]
    for p in range(len(e.params)):  # small-loop(the nested estimator's parameters, once per member read)
        if e.params[p].name == "random_state":
            out_keys.append(String("random_state"))
            out_values.append(value^)
            return


def _member_keys(record: MemberSchemaRecord, view: MetaStateView, n: Int, u: Int, mut keys: List[String],
                 mut values: List[SchemaValue]) raises:
    """The named values of a Bagging's / an AdaBoost's fitted member `u` (nested estimator `n`): the nested values with
    the member's sub-seed (`_seeded`, when the ensemble is seeded) and THE MEMBER DEVICE RULE's hand-out (the old
    package's test_trees_boost_device_boundary.py: every estimators_ member reads the ensemble's device): a member
    whose estimator named no device carries the ensemble's own named device. A member naming another device was
    refused at construction (ensemble/meta_admit_boost.mojo `_device_check`, core/meta_nested_device.mojo); a nested
    estimator with no `device` parameter is left as made. Once per member handed out."""
    if view.seed >= 0:
        _seeded(record.nested_index[n], record.nested_keys[n], record.nested_values[n], _sub_seed(view.seed, u), keys,
                values)
    else:
        keys = record.nested_keys[n].copy()
        values = record.nested_values[n].copy()
    var device = _record_value(record, "device")
    if device.kind != SCHEMA_VALUE_TEXT:
        return
    ref e = schema_estimator_ref(record.nested_index[n])[]
    var has_device = False
    for p in range(len(e.params)):  # small-loop(the nested estimator's parameters, once per member read)
        if e.params[p].name == "device":
            has_device = True
            break
    if not has_device:
        return
    for i in range(len(keys)):  # small-loop(the nested estimator's named values)
        if keys[i] == "device":
            if values[i].kind != SCHEMA_VALUE_TEXT:
                values[i] = device.copy()
            return
    keys.append(String("device"))
    values.append(device^)


# ------------------------------------------------------------ THE ATTRIBUTES


def _ovr_label_binarizer(record: MemberSchemaRecord, view: MetaStateView, mut family: Int) raises -> Int:
    """OneVsRestClassifier.label_binarizer_ (w520-s2-audit, the orchestrator's decision; scikit-learn's
    `LabelBinarizer(sparse_output=True).fit(y)` of OneVsRestClassifier.fit): a NEW fitted LabelBinarizer state built
    from the meta-estimator's classes. Made by name with its defaults (neg_label 0, pos_label 1; sparse_output False,
    the dense form this library's LabelBinarizer has), fitted on the K class codes with the class count (its C form,
    x_prep/prep_member.mojo `_fit_label_c`: y_type_ 'binary' for two classes, else 'multiclass'), the
    OneVsRestClassifier's labels kept as its classes_ (`_own_labels`; class codes when the fit was given codes).
    `family` receives its family. The caller owns the handle; on a refusal nothing is minted. Once per read: K codes,
    one fit of a K-row label vector, one mint."""
    var index = schema_find(String("LabelBinarizer"))
    if index < 0:
        raise Error("AttributeError: '" + record.name + "' object has no attribute 'label_binarizer_'")
    var k = view.classes
    if k < 1:
        raise Error("AttributeError: '" + record.name + "' object has no attribute 'label_binarizer_'")
    var keys = List[String]()
    var values = List[SchemaValue]()
    var made = member_host_new_named(index, keys, values)
    var handle = 0
    try:
        var codes = List[Int32](capacity=k)
        for c in range(k):  # small-loop(the classes, once per read)
            codes.append(Int32(c))
        var words: List[Float64] = [0.0, 1.0]  # [neg_label, pos_label], the defaults it was made with
        var fit = MemberCall(made.plan.route, made.state)
        fit.y = MemberMatrix(Int(codes.unsafe_ptr()), k, 1, MEMBER_I32)
        fit.classes = k
        fit.params = Int(words.unsafe_ptr())
        fit.param_count = len(words)
        fit.flags = MEMBER_FIT_OPTIONS
        _ = member_call(made.plan.member, MEMBER_OP_FIT, fit)
        _ = len(codes) + len(words)  # read by the fit through the addresses above
        var labels = _own_labels(record, 0, List[Int32](), k)
        if len(labels) > 0:
            if labels[0].dtype == MEMBER_LABELS_TEXT:
                made.record.y_dtype = record.y_dtype  # the TEXT labels' form, as `meta_fitted_clone_shaped` keeps it
            made.record.keep_labels(labels[0].copy())
        made.record.fitted = True
        family = made.plan.family
        var kept = MemberSchemaRecord()
        swap(kept, made.record)
        handle = member_state_mint(made.plan.copy(), made.state, kept^)
    except error:
        member_state_unmade(made.plan, made.state)
        raise error^
    return handle


def meta_nested_result(entry: MemberStatePtr, name: String) raises -> List[ResultArray]:
    """The handle-valued attribute `name` of the fitted META state `entry` (module note) as RESULT arrays; refused in
    Python's AttributeError words for an attribute the class does not have (core/meta_admit_named.mojo
    `meta_admit_result` hands a search's to core/meta_admit_search.mojo). Once per read."""
    ref record = entry[].record
    if len(entry[].plan.params) > 0 and Int(entry[].plan.params[0]) == META_ITERIMP:
        return _iterimp_result(entry, name)
    var view = meta_state_view(entry[].state)
    # lane meta-rest: the nested META the other library made (their pairs read once per read; none: no lock beyond one
    # plan store read), each handed out by that library (`_clone_unit`)
    var foreign = MetaForeignNested(entry[].plan)
    var kind = view.kind
    var vote = kind == META_VOTE_CLASSIFIER or kind == META_VOTE_REGRESSOR
    var stack = kind == META_STACK_CLASSIFIER or kind == META_STACK_REGRESSOR
    var handles = List[Int]()
    var families = List[Int]()
    try:
        if name == "estimators_" and (vote or stack or kind == META_OVR or kind == META_MULTI_CLASSIFIER
                                      or kind == META_MULTI_REGRESSOR or kind == META_BAG_CLASSIFIER
                                      or kind == META_BAG_REGRESSOR or kind == META_ADA_CLASSIFIER
                                      or kind == META_ADA_REGRESSOR or kind == META_OVO or kind == META_ECOC
                                      or kind == META_CHAIN_CLASSIFIER or kind == META_CHAIN_REGRESSOR):
            # (lane w550-a7: a one-vs-one pair, a code column's unit, a chain member, in unit order)
            var count = view.bases if stack else len(view.states)
            if (kind == META_BAG_CLASSIFIER or kind == META_BAG_REGRESSOR) and view.batched:
                _batched_trees(record, view, handles, families)
                return _handles_result(String("estimators_"), handles, families)
            if kind == META_ECOC:
                # audit w550-a7a: one entry per code column, in column order, as scikit-learn's list (code_size_
                # entries); a column with one bit for every class is scikit-learn's private `_ConstantPredictor`,
                # which no public class of this library is: its entry is None (handle 0, family -1, the form
                # named_estimators_' 'drop' takes), its bit answered by the code book (`_predict_ecoc`)
                var more = meta_state_more_words(entry[].state)
                var k_e = Int(more[0])
                var m_e = Int(more[1])
                # a unit's classes_ are scikit-learn's code values: [-1, 1] for a base with decision_function (a
                # code book of -1 / 1), else [0, 1] (the unit was fitted on the codes 0 / 1 of those values)
                var low = Int64(0)
                for i in range(k_e * m_e):  # small-loop(the book's words: is -1 the low code)
                    if more[2 + i] < 0.0:
                        low = Int64(-1)
                var code_words: List[UInt64] = [bitcast[DType.uint64](low), bitcast[DType.uint64](Int64(1))]
                var code_labels = List[MemberLabels]()
                code_labels.append(MemberLabels(MEMBER_I64, code_words^))
                for c in range(m_e):  # driver-loop: over the code columns (one clone, or None, each)
                    var u = Int(more[2 + k_e * m_e + c])
                    if u < 0:
                        handles.append(0)
                        families.append(-1)
                    else:
                        handles.append(_clone_unit_labeled(record, view, u, foreign, code_labels))
                        families.append(view.plans[u].family)
                return _handles_result(String("estimators_"), handles, families)
            if kind == META_CHAIN_CLASSIFIER:
                # audit w550-a7a: a chain member's classes_ are its output's LABEL values (scikit-learn's
                # `estimator.classes_` of the member fitted on Y[:, order_[j]]), as every other meta-estimator's
                # members report labels, not the codes 0 .. k-1 it was fitted on; float64, as the chain's Y
                var more = meta_state_more_words(entry[].state)
                var t = Int(more[0])
                var starts = List[Int](capacity=t)
                var at = 1 + 2 * t
                for o in range(t):  # small-loop(the outputs: their first label word)
                    starts.append(at)
                    at += Int(more[1 + t + o])
                for u in range(count):  # driver-loop: over the chain members (one clone each)
                    var o = Int(more[1 + u])
                    var words = List[UInt64](capacity=Int(more[1 + t + o]))
                    for c in range(Int(more[1 + t + o])):  # small-loop(one output's labels)
                        words.append(bitcast[DType.uint64](more[starts[o] + c]))
                    var own = List[MemberLabels]()
                    own.append(MemberLabels(MEMBER_F64, words^))
                    handles.append(_clone_unit_labeled(record, view, u, foreign, own))
                    families.append(view.plans[u].family)
                return _handles_result(String("estimators_"), handles, families)
            # (lane w931: the bases of a StackingClassifier(cv='prefit') know the labels they were fitted on)
            # (lane w971: and a frozen classifier of a vote or a stack that is read by its own labels)
            var known = (meta_state_prefit_labels(entry[].state) if kind == META_STACK_CLASSIFIER
                         or kind == META_VOTE_CLASSIFIER else List[List[MemberLabels]]())
            for u in range(count):  # driver-loop: over the fitted nested members (one clone each)
                handles.append(_clone_unit_labeled(record, view, u, foreign, known[u].copy() if u < len(known)
                                                   else List[MemberLabels]()))
                families.append(view.plans[u].family)
            return _handles_result(String("estimators_"), handles, families)
        if name == "named_estimators_" and (vote or stack):
            # (lane w971: and a frozen classifier of a vote or a stack that is read by its own labels)
            var known = (meta_state_prefit_labels(entry[].state) if kind == META_STACK_CLASSIFIER
                         or kind == META_VOTE_CLASSIFIER else List[List[MemberLabels]]())
            var listed = _record_value(record, "estimators")
            var u = 0
            for j in range(len(listed.handles)):  # small-loop(the estimators the state was made with)
                if Int(listed.handles[j]) == SCHEMA_HANDLE_DROP:
                    handles.append(0)
                    families.append(-1)
                    continue
                handles.append(_clone_unit_labeled(record, view, u, foreign, known[u].copy() if u < len(known)
                                                   else List[MemberLabels]()))
                families.append(view.plans[u].family)
                u += 1
            return _handles_result(String("named_estimators_"), handles, families)
        if name == "final_estimator_" and stack:
            # (lane w971a: a frozen one of fewer classes than y knows its own, a loaded state's too)
            var known = (meta_state_prefit_labels(entry[].state) if kind == META_STACK_CLASSIFIER
                         else List[List[MemberLabels]]())
            handles.append(_clone_unit_labeled(record, view, view.bases, foreign, known[view.bases].copy()
                                               if view.bases < len(known) else List[MemberLabels]()))
            families.append(view.plans[view.bases].family)
            return _handles_result(String("final_estimator_"), handles, families)
        if name == "calibrated_classifiers_" and kind == META_CALIBRATED:
            for u in range(len(view.states)):  # driver-loop: over the kept pairs (one clone of each base)
                handles.append(_clone_unit(record, view, u, foreign))
                families.append(view.plans[u].family)
            return _handles_result(String("calibrated_classifiers_"), handles, families)
        if name == "classes_" and kind == META_MULTI_CLASSIFIER:
            return _multi_classes(record, view)
        if name == "estimator_" and (kind == META_BAG_CLASSIFIER or kind == META_BAG_REGRESSOR
                                     or kind == META_ADA_CLASSIFIER or kind == META_ADA_REGRESSOR):
            # scikit-learn's estimator_ of a Bagging or AdaBoost (lane w520-s4): the base estimator the members are
            # cloned from, unfitted: a NEW state of the nested estimator made by name with its settings (the members'
            # template, `_member_keys` without a member's sub-seed), the caller owns it. Once per read
            if len(record.nested_index) < 1:
                raise Error("RuntimeError: mojolearn core C API: the " + record.name + " holds no base estimator")
            handles.append(meta_named_state(record.nested_index[0], record.nested_keys[0], record.nested_values[0]))
            families.append(schema_estimator_ref(record.nested_index[0])[].family)
            return _handles_result(String("estimator_"), handles, families)
        if name == "label_binarizer_" and kind == META_OVR:
            # w520-s2-audit: a NEW fitted LabelBinarizer built from the classes (`_ovr_label_binarizer`)
            var lb_family = -1
            handles.append(_ovr_label_binarizer(record, view, lb_family))
            families.append(lb_family)
            return _handles_result(String("label_binarizer_"), handles, families)
        if name == "estimator_" and (kind == META_RFE_CLASSIFIER or kind == META_RFE_REGRESSOR
                                     or kind == META_SELF_TRAINING or kind == META_FIXED_THRESHOLD
                                     or kind == META_TUNED_THRESHOLD):
            # (lane w550-a7: SelfTraining's and the threshold classifiers' fitted estimator_, unit 0)
            handles.append(_clone_unit(record, view, 0, foreign))
            families.append(view.plans[0].family)
            return _handles_result(String("estimator_"), handles, families)
        if name == "classes_" and kind == META_CHAIN_CLASSIFIER:
            return _chain_classes(entry[].state)  # lane w550-a7: each output's labels, by output
        if name == "cv_results_" and kind == META_TUNED_THRESHOLD:
            return _tuned_cv_results(entry[].state, record.name)  # lane w550-a7
        if name == "cv_results_" and (kind == META_RFE_CLASSIFIER or kind == META_RFE_REGRESSOR):
            # lane w550-a2: RFECV's cv_results_ from the state's tail (ensemble/ensemble_member.mojo `_rfecv_tail`)
            return _rfecv_results(dense_block_view(entry[].plan, entry[].state, META_BLOCK_RFE_TAIL))
        if kind == META_TTR and (name == "regressor_" or (name == "transformer_" and len(view.states) > 1)):
            # lane w25-pipeline: TransformedTargetRegressor's fitted regressor (plan 0) and transformer (plan 1)
            var at = 0 if name == "regressor_" else 1
            handles.append(_clone_unit(record, view, at, foreign))
            families.append(view.plans[at].family)
            return _handles_result(name.copy(), handles, families)
        if name == "output_indices_" and kind == META_COLUMNS:
            # lane w520-s5: scikit-learn's ColumnTransformer.output_indices_ (a dict of slices): one int64 field
            # [start, stop] per entry, named as the entry (the remainder 'remainder'), in entry order
            var bounds = meta_columns_output_bounds(entry[].state)
            var listed = _record_value(record, String("transformers"))
            var fields = List[ResultArray]()
            for j in range(len(bounds) // 2):  # small-loop(the entries)
                var entry_name = listed.keys[j].copy() if j < len(listed.keys) else String("remainder")
                var pair: List[Int] = [bounds[2 * j], bounds[2 * j + 1]]
                fields.append(_i64_field(entry_name^, pair))
            return fields^
        var list_name = String("")
        if name == "named_steps" and (kind == META_PIPE_CLASSIFIER or kind == META_PIPE_REGRESSOR):
            list_name = String("steps")
        elif name == "named_transformers" and kind == META_UNION:
            list_name = String("transformer_list")
        elif (name == "named_transformers_" or name == "transformers_") and kind == META_COLUMNS:
            list_name = String("transformers")
        if list_name.byte_length() > 0:
            # lane w25-pipeline: Pipeline.named_steps, FeatureUnion.named_transformers, ColumnTransformer
            # .named_transformers_ / transformers_ (the fitted entries; a ColumnTransformer's fitted remainder estimator
            # is not listed here: exact gap), one NEW handle per entry in entry order, 0 with family -1 for 'drop' /
            # 'passthrough' / None (scikit-learn keeps the string or None there)
            var listed = _record_value(record, list_name)
            var u = 0
            for j in range(len(listed.handles)):  # small-loop(the steps the state was made with)
                var h = Int(listed.handles[j])
                if h == SCHEMA_HANDLE_DROP or h == SCHEMA_HANDLE_PASSTHROUGH:
                    handles.append(0)
                    families.append(-1)
                    continue
                if ((kind == META_UNION or kind == META_COLUMNS) and u < len(view.states) and view.states[u] == 0
                        and u < len(record.nested_index)):
                    # lane w35-core: AN EMPTY SELECTION's entry (ensemble/ensemble_member.mojo `_fit_union`) was left
                    # unfitted, as scikit-learn leaves it: its named_transformers_ value is that unfitted estimator, a
                    # NEW state made by name from the entry's settings
                    handles.append(meta_named_state(record.nested_index[u], record.nested_keys[u],
                                                    record.nested_values[u]))
                else:
                    handles.append(_clone_unit(record, view, u, foreign))
                families.append(view.plans[u].family)
                u += 1
            return _handles_result(name.copy(), handles, families)
    except error:
        _release_all(handles)
        raise error^
    raise Error("AttributeError: '" + record.name + "' object has no attribute '" + name + "'")


def _batched_trees(record: MemberSchemaRecord, view: MetaStateView, mut handles: List[Int],
                   mut families: List[Int]) raises:
    """estimators_ of THE BATCHED ROUTE of a Bagging (lane w4-core-owed, parity_a meta2 rows 0-1; was refused as owed):
    its ONE forest (`view.states[0]`, the RandomForest image's RF layout, every member tree fitted on its draw over
    every feature) handed out tree by tree, each a NEW state of the nested decision tree (made by name with its
    member's sub-seed, as `_clone_unit` makes a member fitted one by one) holding THAT tree's slice of the forest's five
    model arrays: the nodes offsets[u] .. offsets[u + 1] of colid / quesval / left_child (tree-local child numbers, as
    every walk reads them from the tree's base) and of the leaves (nodes x outputs), with the forest's scalars for one
    tree (trees 1, nodes the tree's, the RF metadata's tree count 1). The tree member is the same forest member body
    (xtrees/tree_member.mojo `fm_member`, RF layout), so its IMPORT takes these blocks as a fitted tree's own; every
    class is held (the batched fit reads the whole y), so its classes_ are the codes 0 .. k-1 as for a unit that held
    every class. Each tree's feature_importances_ is its own vector, kept by the batched fit from the forest's importance
body (FM_FLAG_TREE_IMPORTANCE: the decision tree's own normalization, written once). Once per read: one
    export of the forest's six views, then per tree one construction, one copy of its slice (the IMPORT's) and one
    mint; serial by nature (a handful of metadata constructions, as the one-by-one clones)."""
    if len(view.states) < 1 or view.states[0] == 0 or len(view.plans) < 1 or len(record.nested_index) < 1:
        raise Error("RuntimeError: mojolearn core C API: the Bagging holds no fitted batched forest")
    ref src = view.plans[0]
    var forest = view.states[0]
    var scalars = dense_block_view(src, forest, MEMBER_BLOCK_SCALARS)
    var model = List[MemberMatrix](capacity=5)
    for i in range(5):  # small-loop(the five model arrays: offsets, colid, quesval, left_child, leaves)
        model.append(dense_block_view(src, forest, MEMBER_BLOCK_FAMILY + i))
    var sc = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scalars.data)
    var n_scalars = scalars.rows * scalars.cols
    if n_scalars < 6:
        raise Error("RuntimeError: mojolearn core C API: the batched forest's scalars block is short")
    var trees = Int(sc[unsafe_offset=1])
    var outputs = Int(sc[unsafe_offset=3])
    var offsets = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=model[0].data)
    if model[0].rows * model[0].cols != trees + 1:
        raise Error("RuntimeError: mojolearn core C API: the batched forest's offsets do not match its trees")
    # each tree's own feature importances, kept by the batched fit (FM_FLAG_TREE_IMPORTANCE: the forest's importance
    # body's per-tree vectors, ensemble/randomforest.mojo / ensemble/host/importance.mojo). Lane w6-core: the block is
    # in the forest's index walk (ensemble/forest_member_run.mojo `_block_of`), so a saved and reloaded Bagging keeps
    # it; a forest that holds none (a file written before that) hands trees without feature_importances_
    var features = Int(sc[unsafe_offset=0])
    var tree_imp = MemberMatrix()
    try:
        tree_imp = dense_block_view(src, forest, FM_BLOCK_TREE_IMPORTANCES)
    except:
        tree_imp = MemberMatrix()
    var with_imp = tree_imp.data != 0 and tree_imp.rows == trees and tree_imp.cols == features and features > 0
    # THE NODE COUNTS (ensemble/forest_member_flags.mojo): the forest's per-node training row counts, sliced per tree
    # as the model arrays are, so a tree handed out answers TreeExplainer without data; a forest that holds none (a
    # file written before they were kept) hands trees without them
    var node_counts = MemberMatrix()
    try:
        node_counts = dense_block_view(src, forest, FM_BLOCK_NODE_COUNTS)
    except:
        node_counts = MemberMatrix()
    var with_counts = node_counts.data != 0 and node_counts.rows * node_counts.cols == model[1].rows * model[1].cols
    var labels = _code_labels(List[Int32](), view.classes)
    var n = 0  # the unit kinds' one nested estimator (`_nested_of`)
    for u in range(trees):  # driver-loop: over the member trees (one construction, slice and mint each)
        var lo = Int(offsets[unsafe_offset=u])
        var nodes = Int(offsets[unsafe_offset=u + 1]) - lo
        var own_scalars = List[Float64](capacity=n_scalars)
        for k in range(n_scalars):  # small-loop(the forest's scalars and metadata words)
            own_scalars.append(sc[unsafe_offset=k])
        own_scalars[1] = 1.0
        own_scalars[2] = Float64(nodes)
        if Int(sc[unsafe_offset=5]) >= 1 and n_scalars > 6:  # (w7-audit: word 6 read only when the block holds it)
            own_scalars[6] = 1.0  # the RF metadata's tree count (ensemble/forest_member_run.mojo `_scalars`)
        var own_offsets: List[Int32] = [Int32(0), Int32(nodes)]
        var keys = List[String]()
        var values = List[SchemaValue]()
        _member_keys(record, view, n, u, keys, values)
        var made = member_host_new_named(record.nested_index[n], keys, values)
        var family = made.plan.family
        try:
            var parts = List[MemberMatrix](capacity=6)
            parts.append(MemberMatrix(Int(own_offsets.unsafe_ptr()), 1, 2, MEMBER_I32))
            parts.append(MemberMatrix(model[1].data + 4 * lo, 1, nodes, MEMBER_I32))
            parts.append(MemberMatrix(model[2].data + 4 * lo, 1, nodes, MEMBER_F32))
            parts.append(MemberMatrix(model[3].data + 4 * lo, 1, nodes, MEMBER_I32))
            parts.append(MemberMatrix(model[4].data + 4 * lo * outputs, nodes, outputs, MEMBER_F32))
            var names: List[Int] = [MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_FAMILY + 1, MEMBER_BLOCK_FAMILY + 2,
                                    MEMBER_BLOCK_FAMILY + 3, MEMBER_BLOCK_FAMILY + 4]
            if with_imp:
                # its row of the per-tree importances: the tree's feature_importances_ (after block 0, which clears them)
                parts.append(MemberMatrix(tree_imp.data + 4 * u * features, 1, features, MEMBER_F32))
                names.append(MEMBER_BLOCK_FEATURE_IMPORTANCES)
            if with_counts:
                # its slice of the node counts (after block 0, which clears them)
                parts.append(MemberMatrix(node_counts.data + 4 * lo, 1, nodes, MEMBER_I32))
                names.append(FM_BLOCK_NODE_COUNTS)
            parts.append(MemberMatrix(Int(own_scalars.unsafe_ptr()), 1, len(own_scalars), MEMBER_F64))
            names.append(MEMBER_BLOCK_SCALARS)
            for b in range(len(parts)):  # small-loop(the tree's blocks: the model arrays, its importances, the scalars)
                var into = MemberCall(made.plan.route, made.state)
                into.block = names[b]
                into.flags = MEMBER_IMPORT_DONE if b == len(parts) - 1 else 0
                into.classes = view.classes
                into.x = parts[b]
                _ = member_call(made.plan.member, MEMBER_OP_IMPORT, into)
            _ = len(own_offsets)  # read by the IMPORT through `parts[0]`: alive past it
            _ = len(own_scalars)
            if len(labels) > 0:
                made.record.keep_labels(labels[0].copy())
            var kept = MemberSchemaRecord()
            swap(kept, made.record)
            handles.append(member_state_mint(made.plan.copy(), made.state, kept^))
            families.append(family)
        except error:
            member_state_unmade(made.plan, made.state)  # (the caller releases the trees minted before)
            raise error^
    _ = scalars.rows  # the forest's views are read above (its words are the forest state's own)


def _multi_classes(record: MemberSchemaRecord, view: MetaStateView) raises -> List[ResultArray]:
    """MultiOutputClassifier.classes_ (a list of each output's sorted labels, `_trees_multioutput.py`): `classes_`
    float64 (TEXT labels: their values), every output's labels one output after the other, and `class_counts` int64
    [t]. A fit given class codes (no labels kept) answers each output's codes 0 .. count-1."""
    var values = List[Float64]()
    var counts = List[Int]()
    var outputs = len(view.states)
    if len(record.labels) > 0 and record.labels[0].is_text():
        var text = List[UInt8]()
        var total = 0
        for j in range(len(record.labels)):  # small-loop(the outputs)
            counts.append(record.labels[j].count())
            total += record.labels[j].count()
            text.extend(record.labels[j].text_bytes())
        var fields = List[ResultArray]()
        fields.append(ResultArray(String("classes_"), MEMBER_LABELS_TEXT, 1, total, 0, text^))
        fields.append(_i64_field(String("class_counts"), counts))
        return fields^
    for j in range(outputs):  # small-loop(the outputs)
        var count = view.plans[j].classes if j < len(view.plans) else 0
        if j < len(record.labels) and not record.labels[j].is_text():
            ref labels = record.labels[j]
            count = labels.count()
            for c in range(count):  # small-loop(one output's classes)
                if labels.dtype == MEMBER_I64:
                    values.append(Float64(Int(bitcast[DType.int64](labels.words[c]))))
                else:
                    values.append(bitcast[DType.float64](labels.words[c]))
        else:
            for c in range(count):  # small-loop(one output's class codes)
                values.append(Float64(c))
        counts.append(count)
    var data = List[UInt8](capacity=8 * len(values))
    for i in range(len(values)):  # driver-loop: over the labels (once per read)
        var bits = bitcast[DType.uint64](values[i])
        for b in range(8):  # small-loop(one float64's bytes, little-endian)
            data.append(UInt8((bits >> UInt64(8 * b)) & 255))
    var out = List[ResultArray]()
    out.append(ResultArray(String("classes_"), MEMBER_F64, 1, len(values), 0, data^))
    out.append(_i64_field(String("class_counts"), counts))
    return out^


def _f64_field(var name: String, values: List[Float64]) -> ResultArray:
    """One float64 RESULT field (little-endian words)."""
    var data = List[UInt8](capacity=8 * len(values))
    for i in range(len(values)):  # driver-loop: over one field's values (once per read)
        var bits = bitcast[DType.uint64](values[i])
        for b in range(8):  # small-loop(one float64's bytes, little-endian)
            data.append(UInt8((bits >> UInt64(8 * b)) & 255))
    return ResultArray(name^, MEMBER_F64, 1, len(values), 0, data^)


def _chain_classes(state: Int) raises -> List[ResultArray]:
    """ClassifierChain.classes_ (lane w550-a7; scikit-learn's list of each chain member's classes, `[estimator.classes_
    for estimator in self.estimators_]`, in CHAIN order): `classes_` float64, each member's labels one after the other
    (its output's values, from the chain's fitted words [t, order, counts by output, values by output]), and
    `class_counts` int64 [t], the form MultiOutputClassifier's classes_ takes (the core cuts them by `split_fields`)."""
    var more = meta_state_more_words(state)
    var t = Int(more[0])
    var starts = List[Int](capacity=t)
    var at = 1 + 2 * t
    for o in range(t):  # small-loop(the outputs: their first label word)
        starts.append(at)
        at += Int(more[1 + t + o])
    var values = List[Float64]()
    var counts = List[Int]()
    for j in range(t):  # small-loop(the chain members, in chain order)
        var o = Int(more[1 + j])
        var count = Int(more[1 + t + o])
        for c in range(count):  # small-loop(one output's labels)
            values.append(more[starts[o] + c])
        counts.append(count)
    var out = List[ResultArray]()
    out.append(_f64_field(String("classes_"), values))
    out.append(_i64_field(String("class_counts"), counts))
    return out^


def _tuned_cv_results(state: Int, name: String) raises -> List[ResultArray]:
    """TunedThresholdClassifierCV.cv_results_ (lane w550-a7): the dict {'thresholds', 'scores'} of a fit with
    store_cv_results=True, two float64 fields; scikit-learn's AttributeError otherwise (the attribute is not set)."""
    var more = meta_state_more_words(state)
    var m = Int(more[2]) if len(more) > 2 else 0
    if m == 0:
        raise Error("AttributeError: '" + name + "' object has no attribute 'cv_results_'")
    var thresholds = List[Float64](capacity=m)
    var scores = List[Float64](capacity=m)
    for i in range(m):  # small-loop(the decision thresholds)
        thresholds.append(more[3 + i])
        scores.append(more[3 + m + i])
    var out = List[ResultArray]()
    out.append(_f64_field(String("thresholds"), thresholds))
    out.append(_f64_field(String("scores"), scores))
    return out^


def _nested_of(view: MetaStateView, u: Int) -> Int:
    """The record's nested estimator (its schema index, keys, values) nested member `u` was cloned from: a vote's
    and a stack's members in order (the final last), every unit kind's one base."""
    var kind = view.kind
    if (kind == META_VOTE_CLASSIFIER or kind == META_VOTE_REGRESSOR or kind == META_STACK_CLASSIFIER
            or kind == META_STACK_REGRESSOR or kind == META_PIPE_CLASSIFIER or kind == META_PIPE_REGRESSOR
            or kind == META_UNION or kind == META_COLUMNS or kind == META_TTR):
        return u  # (lane w25-pipeline: a Pipeline's fitted steps in order, as its clones were made)
    return 0


def _clone_unit(record: MemberSchemaRecord, view: MetaStateView, u: Int, foreign: MetaForeignNested) raises -> Int:
    """Nested member `u` of `view` cloned (`meta_fitted_clone`) from the nested estimator it was made from, with the
    labels the Python PACK gives that member (module note) and a Bagging's / an AdaBoost's sub-seed. Lane meta-rest: a
    nested META the other library made (`foreign`, its plan made from a foreign pair's copy) is handed out BY THAT
    LIBRARY (core/member_meta_archive.mojo `meta_foreign_fitted_handle`; was refused in META_STATE_OTHER_LIBRARY's
    words by this library's walk of its state)."""
    return _clone_unit_labeled(record, view, u, foreign, List[MemberLabels]())


def _clone_unit_labeled(record: MemberSchemaRecord, view: MetaStateView, u: Int, foreign: MetaForeignNested,
                        given: List[MemberLabels]) raises -> Int:
    """`_clone_unit` with the labels `given` (audit w550-a7a: an OutputCodeClassifier unit's code values, a
    ClassifierChain member's output labels, read from the META's fitted words by the caller), or the kind's own labels
    when `given` is empty."""
    if u < 0 or u >= len(view.states) or view.states[u] == 0:
        raise Error("RuntimeError: mojolearn core C API: the meta-estimator holds no fitted nested member " + String(u))
    var n = _nested_of(view, u)
    if n >= len(record.nested_index):
        raise Error("RuntimeError: mojolearn core C API: the meta-estimator's record holds no nested estimator " + String(n))
    var kind = view.kind
    var k = view.classes
    var labels = List[MemberLabels]()
    # lane w971a: a nested estimator that answers a frozen classifier's classes (scikit-learn's estimators_ are that
    # classifier) names its own, not the codes or classes this kind fits every other on. One compare for a leaf
    var frozen = List[MemberLabels]()
    if len(given) == 0 and foreign.of(view.plans[u]) == 0:
        frozen = meta_plan_frozen_answers(view.plans[u])
    if len(given) > 0:
        labels = given.copy()
    elif len(frozen) == 1:
        labels = frozen.copy()
    elif kind == META_OVR or kind == META_OVO or kind == META_ECOC:
        # (lane w550-a7: a one-vs-one pair is fitted on the codes 0 / 1 too, scikit-learn's pair classes_ [0, 1])
        var two: List[Int32] = [Int32(0), Int32(1)]
        labels = _code_labels(two, 2)
    elif kind == META_SELF_TRAINING or kind == META_FIXED_THRESHOLD or kind == META_TUNED_THRESHOLD:
        labels = _own_labels(record, 0, _held(view, u), k)  # lane w550-a7: estimator_ on the meta's own classes
    elif kind == META_RFE_CLASSIFIER or kind == META_CALIBRATED:
        labels = _own_labels(record, 0, _held(view, u), k)
    elif kind == META_PIPE_CLASSIFIER and view.plans[u].classes > 0:
        # lane w25-pipeline: a classifier step of a classifier Pipeline was fitted on its codes; its classes_ are the
        # pipeline's labels (scikit-learn's Pipeline.classes_ is its final step's)
        labels = _own_labels(record, 0, _held(view, u), k)
    elif kind == META_MULTI_CLASSIFIER:
        var outputs_k = view.plans[u].classes
        labels = _own_labels(record, u, _held(view, u), outputs_k)
    elif (kind == META_VOTE_CLASSIFIER or kind == META_STACK_CLASSIFIER or kind == META_BAG_CLASSIFIER
          or kind == META_ADA_CLASSIFIER):
        labels = _code_labels(_held(view, u), k)
    # lane w62-nested-export: the unit's fitted input shape, kept by a nested META clone (`meta_fitted_clone_shaped`)
    var shape = _unit_shape(record, view, u)
    if (kind == META_BAG_CLASSIFIER or kind == META_BAG_REGRESSOR or kind == META_ADA_CLASSIFIER
            or kind == META_ADA_REGRESSOR):
        var keys = List[String]()
        var values = List[SchemaValue]()
        _member_keys(record, view, n, u, keys, values)
        var held_seeded = foreign.of(view.plans[u])
        if held_seeded != 0:
            return meta_foreign_fitted_handle(held_seeded, view.plans[u], view.states[u], keys, values, labels,
                                              shape, record.y_dtype)
        return meta_fitted_clone_shaped(record.nested_index[n], keys, values, view.plans[u], view.states[u], labels,
                                        shape, record.y_dtype)
    var held = foreign.of(view.plans[u])
    if held != 0:
        return meta_foreign_fitted_handle(held, view.plans[u], view.states[u], record.nested_keys[n],
                                          record.nested_values[n], labels, shape, record.y_dtype)
    return meta_fitted_clone_shaped(record.nested_index[n], record.nested_keys[n], record.nested_values[n],
                                    view.plans[u], view.states[u], labels, shape, record.y_dtype)


def _unit_shape(record: MemberSchemaRecord, view: MetaStateView, u: Int) -> List[Int]:
    """(lane w62-nested-export) [features, outputs, classes] of the input nested member `u` of the fitted META `view`
    was fitted on, from the META's own fitted shape (`record.fitted_shape`, kept by its fit; empty when it has none):
    the units that see the META's X as given: a OneVsRest unit (one binary column: 2 classes), a vote's or a stack's
    base (not the stack's final estimator: it sees the meta-features), a calibrated pair's base, an AdaBoost's round,
    a MultiOutput unit (one output; its own class count), a TransformedTargetRegressor's regressor_, and a Bagging's
    member over its `max_features` columns (scikit-learn's `_BaggingBase` count, as ensemble/ensemble_member.mojo
    `_bag_count` resolves it: an int as it is, a fraction of the features truncated); a unit holding some classes
    answers their count; lane w62a-audit: a FeatureUnion's entries and a Pipeline's first fitted step (X as given), an
    OvR unit with one output. Empty for every unit whose input the META transformed (a Pipeline's later steps, a
    ColumnTransformer's entries, an RFE's estimator_, the stack's final, the TTR's transformer_): not known here.
    Only a nested META clone keeps it (`meta_fitted_clone_shaped`). A few compares and one small list, once per
    handle read."""
    var out = List[Int]()
    if len(record.fitted_shape) != 3:
        return out^
    var features = record.fitted_shape[0]
    var outputs = record.fitted_shape[1]
    var classes = record.fitted_shape[2]
    var held_count = len(view.held[u]) if u < len(view.held) else 0
    var kind = view.kind
    if kind == META_OVR:
        # lane w62a-audit: scikit-learn fits each binary unit on ONE label column (`_fit_binary` on `column`), so one
        # output whatever the OvR's y (the OvR's own output count was kept here)
        outputs = 1 if outputs > 0 else 0
        classes = 2
    elif kind == META_UNION or ((kind == META_PIPE_CLASSIFIER or kind == META_PIPE_REGRESSOR) and u == 0):
        # lane w62a-audit: a FeatureUnion fits every entry on X as given (`_fit_one(transformer, X, y)`), and a
        # Pipeline's first fitted step sees X as given (a 'passthrough' before it changes nothing; it is no unit), so a
        # nested meta-estimator there (a Pipeline in a FeatureUnion) answers n_features_in_ as scikit-learn's does
        pass
    elif kind == META_MULTI_CLASSIFIER or kind == META_MULTI_REGRESSOR:
        outputs = 1 if outputs > 0 else 0
        classes = view.plans[u].classes if (kind == META_MULTI_CLASSIFIER and u < len(view.plans)) else 0
    elif (kind == META_VOTE_CLASSIFIER or kind == META_VOTE_REGRESSOR or kind == META_CALIBRATED
          or kind == META_ADA_CLASSIFIER or kind == META_ADA_REGRESSOR
          or ((kind == META_STACK_CLASSIFIER or kind == META_STACK_REGRESSOR) and u < view.bases)):
        if held_count > 0:
            classes = held_count
    elif kind == META_BAG_CLASSIFIER or kind == META_BAG_REGRESSOR:
        var given = _record_value(record, "max_features")
        if given.kind == SCHEMA_VALUE_INT:
            features = Int(given.integer)
        elif given.kind == SCHEMA_VALUE_FLOAT or given.kind == SCHEMA_VALUE_BOOL:
            features = Int(given.number * Float64(features))
        # (absent: the default 1.0, every feature)
        if held_count > 0:
            classes = held_count
    elif kind == META_TTR and u == 0:
        pass  # the regressor sees X as given
    elif kind == META_OVO or kind == META_ECOC:
        # lane w550-a7: a pair or a code column's unit sees X as given, one binary output
        outputs = 1 if outputs > 0 else 0
        classes = 2
    elif kind == META_SELF_TRAINING or kind == META_FIXED_THRESHOLD or kind == META_TUNED_THRESHOLD:
        pass  # lane w550-a7: estimator_ sees X as given, the meta's classes
    elif kind == META_CHAIN_CLASSIFIER or kind == META_CHAIN_REGRESSOR:
        # audit w550-a7a: chain member u sees X and the u columns the earlier members added (scikit-learn's
        # `X_aug[:, : (X.shape[1] + chain_idx)]`), one output: its own class count (a classifier), none (a regressor)
        features += u
        outputs = 1 if outputs > 0 else 0
        classes = view.plans[u].classes if (kind == META_CHAIN_CLASSIFIER and u < len(view.plans)) else 0
    else:
        return out^
    out.append(features)
    out.append(outputs)
    out.append(classes)
    return out^


def _record_value(record: MemberSchemaRecord, name: String) -> SchemaValue:
    """The state's named value `name` (an ESTIMATOR_LIST's handles and names), else an empty list."""
    for i in range(len(record.keys)):  # small-loop(the state's named values)
        if record.keys[i] == name:
            return record.values[i].copy()
    return SchemaValue(SCHEMA_VALUE_ESTIMATOR_LIST, 0.0, String(""))


def _iterimp_result(entry: MemberStatePtr, name: String) raises -> List[ResultArray]:
    """IterativeImputer's handle attributes: `imputation_sequence_` over a supplied estimator (each step's fitted
    estimator cloned, a classifier step with its classes; `feat_idx`, `neighbor_feat_idx`, `neighbor_counts`);
    the built-in estimator's steps and `initial_imputer_` refused in words (module note C_PENDING)."""
    ref record = entry[].record
    if name == "initial_imputer_":
        # nested-meta AUDIT I (was refused here): the schema's state attribute (core/schema/ensemble_select.json
        # "initial_imputer_": state_fitted 5) made by its one reader, core/member_host_door.mojo
        # `member_host_attribute_state`: a NEW fitted SimpleImputer state from the owner's spec words, its five blocks
        # IMPORTED (copied: it owns its statistics, so the IterativeImputer may be refitted or freed while it lives),
        # minted here as every other handle of this file; the caller owns it
        ref e = schema_estimator_ref(record.index)[]
        var which = schema_attribute_find(e, name)
        if which < 0:
            raise Error("AttributeError: 'IterativeImputer' object has no attribute '" + name + "'")
        var made = member_host_attribute_state(entry[].plan, record, entry[].state, e, which, -1)
        var family = made.plan.family
        var kept = MemberSchemaRecord()
        swap(kept, made.record)
        var handle = member_state_mint_or_free(made.plan, made.state, kept^)
        var one: List[Int] = [handle]
        var fam: List[Int] = [family]
        return _handles_result(String("initial_imputer_"), one, fam)
    if name != "imputation_sequence_":
        raise Error("AttributeError: 'IterativeImputer' object has no attribute '" + name + "'")
    var steps = seam_meta_iterimp_steps(entry[].state)  # once per attribute read
    if not steps.member:
        raise Error(_PENDING + "IterativeImputer.imputation_sequence_ of the built-in estimator is not available "
            + "through the C functions; give estimator=BayesianRidge() to read the steps")
    if len(record.nested_index) < 1:
        raise Error("RuntimeError: mojolearn core C API: the IterativeImputer's record holds no nested estimator")
    var handles = List[Int]()
    var families = List[Int]()
    var feats = List[Int]()
    var neighbors = List[Int]()
    var counts = List[Int]()
    try:
        for s in range(len(steps.states)):  # driver-loop: over the fitted imputation steps (one clone each)
            var plan = steps.plan.copy()
            var labels = List[MemberLabels]()
            if s < len(steps.classes) and len(steps.classes[s]) > 0:
                plan.classes = len(steps.classes[s])
                var words = List[UInt64]()
                for c in range(len(steps.classes[s])):  # small-loop(a classifier step's class values)
                    words.append(bitcast[DType.uint64](Float64(steps.classes[s][c])))
                labels.append(MemberLabels(MEMBER_F64, words^))
            # lane w62-nested-export: the step's fitted input shape (its neighbour features, one target column, its
            # classes), kept by a meta-estimator step's clone as `_unit_shape` gives a unit's (a leaf ignores it)
            var shape: List[Int] = [len(steps.neighbors[s]), 1, plan.classes]
            handles.append(meta_fitted_clone_shaped(record.nested_index[0], record.nested_keys[0],
                                                    record.nested_values[0], plan, steps.states[s], labels, shape,
                                                    -1))  # (float classes: no TEXT form)
            families.append(plan.family)
            feats.append(steps.features[s])
            counts.append(len(steps.neighbors[s]))
            for q in range(len(steps.neighbors[s])):  # small-loop(one step's neighbour features)
                neighbors.append(steps.neighbors[s][q])
    except error:
        _release_all(handles)
        raise error^
    var out = _handles_result(String("imputation_sequence_"), handles, families)
    out.append(_i64_field(String("feat_idx"), feats))
    out.append(_i64_field(String("neighbor_feat_idx"), neighbors))
    out.append(_i64_field(String("neighbor_counts"), counts))
    return out^
