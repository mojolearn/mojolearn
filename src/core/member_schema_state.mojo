# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT THE CORE KEEPS FOR A STATE, HELD BY THE STATE'S OWNER (lane SCHEMA-READER, 2026-12-06; docs/plans/
SCHEMA_READER_SPEC.md C11, C19, C21, C22, C25, C30; moved into the owner by lane CAPI-STATE, 2026-12-06): the record
every later call of a state reads, made ONCE at the state's construction and kept beside its plan by whoever owns
the state, so no call looks it up:

  the C library   core/member_state_table.mojo `MemberStateEntry.record` (the entry the caller's handle names: the
                  one state-table read every C call already makes)
  the Mojo API    mojo_api/member.mojo `Member.record`

  index, kind        the schema estimator (core/member_schema_table.mojo) and its kind word (-1, -1: a state not
                     made by name): the admission by kind and class name (core/member_host_surface.mojo)
  mask, name         the state's kind-exact capability mask (MEMBER_OP_CAPABILITIES, fixed at NEW: core/member_abi.mojo)
                     and its public class name (the schema estimator's, else the mask's rule), the refusal texts'
  keys, values       the named values the state was made from (the fit stages read them; was the C library's own
                     named store, capi/capi_named.mojo, deleted)
  words              the NEW words the construction packed (a family's admission reads a setting from them:
                     the forest criterion of the deviance targets, PCA's whiten and solver words)
  fit_words          the constructor's fit_option words (C21), merged into every fit's option words
  fit_flags          the estimator's fit flag and a union form's (C19)
  call_words         the call-stage params' option words (C22), handed to every non-fit call
  call_refusal       the CALL stage's refusal, set after each fit: the state's next non-fit call raises it
  score              the SCORE method's composition (SCHEMA_SCORE_*: C25)
  y_labels           the fit takes y as labels (a transformer's, C32; or by a parameter's spelling, C41)
  precomputed        the affinity / metric / kernel is 'precomputed' (spec C30's square-X rows)
  pending_*          the methods the C path does not serve yet (spec C27: a method's c_pending): their operation,
                     query (-1 none) and refusal text, raised by a call of that operation and query
  fitted_shape       [features, outputs, classes] the last fit saw (empty: none, or an import replaced it): the
                     fitted shape of a family whose member has no shape reading of its own (lane PASS2-WIRE)
  labels             the classes of a fit on numeric labels (core/member_labels.mojo; empty: a fit on codes, or no
                     fit): was the process-wide labels store, deleted with this move
  (lane R1 READER-3, docs/plans/C_LIBRARY_PASS3_SPEC.md 2.5, 2.6, 3.3; ABI 9:)
  role               the schema estimator's role (SCHEMA_ESTIMATOR_*; -1 not made by name): what a META reads of a
                     nested handle (core/member_host_door.mojo `member_host_nested`)
  aux, aux_*         the array parameters lent to every fit as the member's auxiliary words (spec 2.5): the state's
                     OWN float32 copy of each, made once at construction, end to end in aux-index order
                     (`aux_parts`: per array its aux index, first word, rows, cols); `member_host_fit` lends them
  no_x_*             the (operation, query) of the methods that take no X (a forecaster's predict(h), sample,
                     log_marginal_likelihood: spec 2.6), so their calls skip X's cast and admission
  result_*           the (operation, query) of the methods whose outputs are data-sized (a RESULT the core keeps)
  grid_*             param_grid / param_distributions entries given through mojolearn_estimator_grid (spec 3.3): the
                     dict index, the key and its candidate values (`grid_counts` per entry, the values end to end)
  fold_*             explicit folds given through mojolearn_estimator_folds (spec 3.3 "cv"): each fold's train and test
                     row numbers end to end (`fold_*_ends`: where each fold's rows end)
  nested_*           a META's nested estimators (lane RECONCILE): each one's schema index, the fit stages its params
                     use, its named values, copied once at the META's construction (the caller may free the nested
                     handle at once), read by the META's fit to run the nested fit-stage checks
  (lane W1C-CORE, pass 3 wave 1 wiring:)
  fitted, copied     the state holds a fit; that fit's input was copied by the core's cast (input_copied_)
  absent_attributes  the attributes a loaded model file does not hold; save_bytes a built file between save's calls
  keyword_*          the non-fit methods with keywords (their defaults packed on a call given none)
  call_scoped_*      the CALL-stage refusals of params scoped to some methods (SchemaParam.call_ops)
  aux_eval_x         the aux words are lent in `call.eval_x` (UMAP's init array)
  shape_imported     (lane SFIX-CORE) fitted_shape came in by the C import of MEMBER_BLOCK_FITTED_SHAPE: the RESTORE's
                     member blocks keep it
  `carry_given`      set_params keeps the grid and folds (they are not named values)

THE CHANGE (lane CAPI-STATE): until now the record, the named values and the labels each lived in a process-wide
named slot under a lock word, and EVERY public call took the lock and scanned all live states' records to find
its own (`member_schema_state_peek`, `member_labels_get`, `capi_named_get`, `member_schema_state_shape`). The owner
now holds them, so a call reads its record through the reference it already has: no lock, no scan, no string
compare, no copy. A fit returns what it changed (`MemberFitKept`) and the owner keeps it (`keep_fit`): no core
function writes another's record. Serial by nature (one state per call).
"""
from std.memory import ArcPointer
from core.member_labels_types import MemberLabels
from core.member_schema_types import SchemaValue
from core.msel_split_words import MselSplitSpec  # lane untangle-front: the spec's words moved to core/ unchanged

#: decision (p), where a refit of the class forgets its previous fit in the old package (lane AUDIT-W2-CORE; evidence
#: in audit-w2-core-RESULT.md): never (scikit-learn: attributes set at the end of fit), at the fit's start (before its
#: parameter checks: MinMaxScaler, bindings/scaler_minmax_public_door.mojo:208-209), after the FIT-stage parameter
#: checks before X is read (StandardScaler, bindings/scaler_standard_public_door.mojo:277), after X's shape and the
#: FIT_X stage, before the finite scan and the targets (the forests, extra-trees and decision trees:
#: bindings/trees_public_forest_door.mojo:531; GradientBoosting: bindings/trees_public_gbdt_fit_door.mojo:2559 / 2654)
comptime MEMBER_FORGET_NEVER = 0
comptime MEMBER_FORGET_AT_START = 1
comptime MEMBER_FORGET_AFTER_PARAMS = 2
comptime MEMBER_FORGET_AFTER_X_SHAPE = 3


def member_forget_point(name: String) -> Int:
    """The MEMBER_FORGET_* point of Python class `name` (module constants above). Once per construction."""
    if name == "MinMaxScaler":
        return MEMBER_FORGET_AT_START
    if name == "StandardScaler":
        return MEMBER_FORGET_AFTER_PARAMS
    if (name == "RandomForestClassifier" or name == "RandomForestRegressor" or name == "ExtraTreesClassifier"
            or name == "ExtraTreesRegressor" or name == "DecisionTreeClassifier" or name == "DecisionTreeRegressor"
            or name == "GradientBoostingClassifier" or name == "GradientBoostingRegressor"):
        return MEMBER_FORGET_AFTER_X_SHAPE
    return MEMBER_FORGET_NEVER


struct MemberSchemaRecord(Copyable, Movable, Defaultable):
    var index: Int
    var kind: Int
    var mask: Int
    var name: String
    var keys: List[String]
    var values: List[SchemaValue]
    var words: List[Float64]
    var fit_words: List[Float64]
    var fit_flags: Int
    var call_words: List[Float64]
    var call_refusal: String
    var score: Int
    var y_labels: Bool
    var precomputed: Bool
    var pending_ops: List[Int]
    var pending_queries: List[Int]
    var pending_texts: List[String]
    var fitted_shape: List[Int]
    var labels: List[MemberLabels]
    var role: Int
    var aux: List[Float32]
    var aux_parts: List[Int]
    var no_x_ops: List[Int]
    var no_x_queries: List[Int]
    var result_ops: List[Int]
    var result_queries: List[Int]
    # interface version 13 (lane wire-core; grammar C54, C55, C59): the methods of the state that are ADMIT methods
    # (`admit_all`: every method is, the neural session's), that take an ARRAY BLOCK, that make a new STATE; filled
    # once at construction from the schema (core/member_host_door.mojo `_made_record`). A state with none pays one
    # length test per call
    var admit_all: Bool
    var admit_ops: List[Int]
    var admit_queries: List[Int]
    var array_ops: List[Int]
    var array_queries: List[Int]
    var state_ops: List[Int]
    var state_queries: List[Int]
    var grid_dicts: List[Int]
    var grid_keys: List[String]
    var grid_counts: List[Int]
    var grid_values: List[SchemaValue]
    var fold_train: List[Int64]
    var fold_train_ends: List[Int]
    var fold_test: List[Int64]
    var fold_test_ends: List[Int]
    # lane parity-large-a round 2: a `cv` given as a SPLITTER handle (TargetEncoder), its spec copied at construction
    # (core/prep_target_splits.mojo `prep_target_cv_capture`), as origin/main's door kept the splitter object: a handle
    # freed after construction never refuses the fit. Empty (no allocation) for every other state
    var cv_spec: List[MselSplitSpec]
    # lane RECONCILE (E0 SHARED NEED 2 to R1): a META's nested estimators, kept at the META's construction so its
    # fit runs each nested estimator's fit-stage checks (`member_host_nested_fit`, `_fit_steps`): the schema index,
    # the stages its params are checked at (bits 1 << SCHEMA_STAGE_*), its named values. Empty for every other state
    var nested_index: List[Int]
    var nested_stages: List[Int]
    var nested_keys: List[List[String]]
    var nested_values: List[List[SchemaValue]]
    # ---- pass 3 wave 1 wiring (lane W1C-CORE)
    # a fit (or a partial step, or an import ending with MEMBER_IMPORT_DONE) reached the member (audit-p3-m-xcl X1: a
    # later partial_fit step checks no rows_text; set by `keep_fit`, cleared by `forget_fit`, set by the C import)
    var fitted: Bool
    # the fit's input was copied by the core's cast (input_copied_ / fortran_copied_: SCHEMA_ATTR_FIT_COPIED)
    var copied: Bool
    # audit-p3-s1 SN1: the public attributes a loaded model file does not hold (refused in Python's words by
    # core/member_schema_run.mojo `schema_attribute_read`; empty for every state not loaded from a file), and the
    # model file's bytes kept between mojolearn_model_save's sizing call and its copy (core/archive_member_entry.mojo
    # `archive_model_save_into`; empty otherwise)
    var absent_attributes: List[String]
    var save_bytes: List[UInt8]
    # audit-p3-m-gp S1: the non-fit methods with keyword params: a call of one given no keyword still packs the
    # keywords' DEFAULT option words from the schema and checks their required ones (`member_host_call`), so no
    # member restates a default (and a required keyword given none is Python's TypeError: audit-p3-m-xdec S4)
    var keyword_ops: List[Int]
    var keyword_queries: List[Int]
    # M-NBR SN5: the CALL-stage refusals of params scoped to some methods (SchemaParam.call_ops), one text per param
    # ("" none) and its (op, query) pairs; set after each fit beside `call_refusal` (every non-fit call's)
    var call_scoped_texts: List[String]
    var call_scoped_ops: List[List[Int]]
    # M-MANI SN3: the aux words are lent in `call.eval_x` (the estimator's "aux_slot": "eval_x")
    var aux_eval_x: Bool
    # TOMBSTONE (lane W2-CORE, audit-p3-n-rand R1-7 = audit-p3-n-seqss SN3, which REPLACE audit-p3-n-split R1-7's
    # per-call recheck): `call_stage_unfitted` is gone; a state with no fit checks its CALL stage ONCE at construction
    # into `call_refusal` (core/member_host_door.mojo `_new_made`), set_params remakes the record. Recoverable at
    # a506095879.
    # audit-p3-n-seqss SN2: the class of the state that COPIED this specification when it was made (a ParticleFilter
    # given this model): set_params of this specification is refused in words naming it ("" none)
    var lent_to: String
    # decision (p) (audit-a3-cpp SN2): a REFUSED refit of an estimator whose Python class forgets its fit then (the
    # forests and extra-trees: bindings/mojolearn/tests/test_forest_protocol.py:106-118) leaves the state unfitted:
    # every non-fit call and fitted attribute refused in scikit-learn's NotFittedError words until a fit succeeds.
    # Every other estimator keeps its previous fit (scikit-learn's fit raises before it sets attributes)
    var cleared: Bool
    # decision (p) as the old package does it (lane AUDIT-W2-CORE; the inventory in audit-w2-core-RESULT.md): WHERE in
    # a refit the class forgets its fit (MEMBER_FORGET_*; 0 never: scikit-learn's behaviour). Set once at construction
    # from the class name; a refit pays one Int compare at each of the three points
    var forget_at: Int
    # the schema's fit takes no X (inputs [] or y only: a forecaster, a state-space model, a mixed model, MCMC, a
    # kriging fit on its constructor's data): a fit given no X skips the X-shape admission (lane W2-CORE)
    var fit_no_x: Bool
    # audit-p3-m-xcl X3: the fit hands y to the member AS GIVEN (its fit method's input "y:batch[n,c]",
    # SCHEMA_INPUT_Y_RAW): no float32 cast, no label encoding
    var y_raw: Bool
    # lane audit-move-c (CARE for MOJOLEARN_CLASSES_GIVEN): the schema inputs of the FIT method of each fit_output
    # (`fit_inputs[fit_output]`, -1 none) and of the PARTIAL_FIT method (`partial_inputs`), read once at construction
    # (core/member_host_door.mojo `_made_record`), so a fit or a partial step given y as held is routed by bit tests
    # (core/member_state_ops.mojo `_y_role_known`) instead of a schema lookup and a method scan per call; empty / -1
    # when unknown (a raw construction, a twin): the full routing then decides
    var fit_inputs: List[Int]
    var partial_inputs: Int
    # lane SFIX-CORE: the fitted shape came in by the C import of block MEMBER_BLOCK_FITTED_SHAPE (index 0 of the SAVE
    # walk): the member blocks' imports that follow keep it (`forget_fit`) until the block that ends the RESTORE
    # (MEMBER_IMPORT_DONE) or a fit
    var shape_imported: Bool
    # lane p1b2 (W8; applied by lane wire-core2): the state's FIT EPOCH, bumped by every fit (`keep_fit`), every import
    # (`forget_fit`) and a set_params (`carry_given`: the new record continues the old one's count), so a device copy
    # of the fitted state keyed by (handle, epoch) is never reused across fits (core/parallel_drive.mojo `par_epoch`)
    var fit_epoch: Int
    # lane wire-core3 (wire-core2's left item; contract A10.4): a param marked "keep": false given as a COPIED array
    # (the C entry's own copy, not a LENT view) is kept as ONE owned copy shared by reference: `values` holds a view
    # of it (core/member_lent.mojo `lent_view`) and this list its owners, so set_params / clone rebuild the state from
    # the same words (`keep_arrays_of`) and a copy of the record (a clone's) adds a reference, never a second copy.
    # Empty for every state without such a param
    var kept_arrays: List[ArcPointer[List[Float64]]]
    # lane core-labels-out (NOT_IN_CORE row 7): the last fit's y was a MATRIX (rank 2), even of one column (the caller
    # or-ed MEMBER_Y_MATRIX into y's dtype word, core/member_present.mojo): a "[n,t]" output of one column is then
    # answered as a matrix, else as a vector (scikit-learn's predict keeps y's rank). Was every adapter's `_y_matrix`.
    # Set by `keep_fit` (a fit, or a partial step given y); False after an import (a save carries it: lane core-state)
    var y_matrix: Bool
    # lane core-labels-out (NOT_IN_CORE rows 5, 7): the dtype part of the last fit's y word (-1 none): a class-coded
    # output of a fit on NUMERIC labels is presented in it (core/member_present.mojo `member_present_label_dtype`; was
    # every adapter's `_labels`), TEXT for a fit on TEXT labels. Set with `y_matrix`
    var y_dtype: Int
    # lane core-params W2 (applied by lane wire5-core, row 16): a set_params whose fit could not be carried made a new
    # state that WAITS for the next fit (core/member_host_params.mojo `_wait`): its state table handle (0 none) and the
    # carry's refusal words. A record COPY never shares it: the clone paths build new records (pending 0)
    var pending: Int
    var pending_text: String
    # lane w66-py99 (R adapter, box job cpc1-0010, conv_c.py99_{random_forest,extra_trees}_{classifier,regressor}
    # _refused_settings_keep_the_fit, the last fit "was not refused"): the named values a set_params CHANGED on this
    # FITTED state and carried with its fit (core/member_host_params.mojo `_set_plain`), since its last fit. The
    # carried fit's model file may not give them back (a sequential forest's file holds no numeric_mode), so the state
    # blob's OWN tail names them and its load sends them whether the file gave the key back or not
    # (core/member_meta_archive.mojo `_saved_values_apply`). Cleared by a fit (`keep_fit`). Empty for every state no
    # set_params changed after a fit: one length test per save
    var set_keys: List[String]
    # lane core-admission W-ADM8 (applied by lane wire5-core, row 32): the caller's column names given at the last fit
    # (reserved keyword "feature_names_in", core/admission_feature_names.mojo `feature_names_kept`); empty: none given.
    # Attribute "feature_names_in_"; a later call's names reorder X by name. Carried by the state blob
    var feature_names: List[String]
    # lane wire6 (audit-move-a W1): the caller's convention for those names, fixed at the fit that kept them
    # (core/admission_feature_names.mojo FEATURE_NAMES_EXACT 0, the old Python package's; FEATURE_NAMES_BY_NAME 1, R's:
    # the reserved keyword "feature_names_by_name" in place of "feature_names_in"). Carried by the state blob
    var feature_names_mode: Int
    # lane wire6 (audit-move-a W3, core-params doubt (c)): the whole grid was given as a LIST of dicts (even of one), so
    # get_params answers a list (core/member_param_tree.mojo `tree_grid_listed`); moves with grid_dicts
    var grid_listed: Bool
    # lane wire6 (the per-call notice channel): the warnings the LAST non-fit call raised (Python's two feature-name
    # UserWarnings at predict: core/admission_feature_names.mojo `feature_names_call_notice`), in order, with their
    # MEMBER_NOTICE_CATEGORY_*; answered by mojolearn_estimator_notice before the fit's notices; cleared by the next call
    # that raises none (one length test) and by every fit. Empty for every state that never raised one
    var call_notice_texts: List[String]
    var call_notice_categories: List[Int]
    # lane wire5-core (interface version 14; CARE for the move lanes' call forms): the methods (op, query; a FIT by its
    # fit_output) with a CALL FORM the C call decides before the member call (core-state's settings param, core-params'
    # block keywords / param groups / input alias, core-admission's session-tensor sibling), listed once at
    # construction (core/member_host_door.mojo `_made_record`). Empty for every state without one: one length test
    var forms_ops: List[Int]
    var forms_queries: List[Int]
    # lane thin5-core (D4; THE EMPTY RAGGED X): the non-fit methods (op, query) whose X is RAGGED (SchemaMethod.ragged_x:
    # an array list of items the core joins, core/member_call_forms.mojo `member_call_ragged`), listed once at
    # construction (core/member_host_door.mojo `_made_record`), so a call of one given NO X and no array list (the
    # language's EMPTY item list) is the X of zero items, as before thin3-core, without a method scan. Empty for every
    # state without one: one length test per call that has neither
    var ragged_ops: List[Int]
    var ragged_queries: List[Int]
    var ragged_dtypes: List[Int]
    # lane core10 (item 4; thin8-g2 FOR core): the methods (op, query) whose X is int64 ids given whole (SchemaMethod.x_ids:
    # "x_dtype" I64, not ragged: a tokenizer's decode), listed once at construction, so a call given float64 / float32 /
    # int32 ids is cast once by the core (core/member_call_forms.mojo `member_call_ids_x`) with no method scan for any
    # other state: one length test per call
    var ids_ops: List[Int]
    var ids_queries: List[Int]
    # lane core12 (last-py N1): the methods (op, query) with a PER-OUTPUT output (one RESULT field per program output,
    # the member's "output<k>"), listed once at construction with that output's name, so the core answers them as the
    # LIST "<name>" of "<name>.<k>" (`member_result_per_output_list`) with no method scan for any other state
    var per_output_ops: List[Int]
    var per_output_queries: List[Int]
    var per_output_names: List[String]
    # lane audit-move-a (audit-move-c item 5; CARE: the Python runtime asks the presented form on EVERY predict): the
    # methods (op, query; a FIT by its fit_output) whose output is presented other than plainly (role class codes, or a
    # shape form), resolved once at construction (core/member_host_door.mojo `_made_record`) as one word each,
    # (role + 1) | (shape_form << 8) | (stages_count << 16) | ((stages_param + 1) << 32) (`present_word`; the stage
    # fields only for SCHEMA_SHAPE_FORM_STAGES); core/member_present_entry.mojo reads it with no schema lookup,
    # method scan or allocation. Empty: every output plain (role -1, SCHEMA_SHAPE_FORM_UNSET)
    var present_ops: List[Int]
    var present_queries: List[Int]
    var present_words: List[Int]
    # lane design-choices (decision 1, care-members: a search's warnings were rendered again at EVERY
    # mojolearn_estimator_notice call, the count and each index: O(N^2) in the notice count): a search state's warnings
    # rendered ONCE per fit (core/meta_admit_search.mojo `meta_search_notices_keep`, at the first read after the fit)
    # and kept here, each read one index. `notice_epoch` is the `fit_epoch` they were rendered at (-1 none): every fit,
    # import and set_params moves the epoch, so a kept rendering is never read for another fit. Empty for every other
    # state (a state never read pays nothing)
    var notice_epoch: Int
    var notice_categories: List[Int]
    var notice_texts: List[String]
    # (`made_as`, the class whose construction made ANOTHER class's state, HostForest's, was deleted 2026-12-17 with
    # HostForest: a forest's from_arrays makes its own class's state)
    # whether a call of this state may draw seeds from a RandomStream (core/seed_stream.mojo SEED_OWN | SEED_NESTED, its
    # `seed_handles`): set at the mint and after every set_params, 0 for every state given none (one integer compare per
    # fit and call)
    var seeds: Int
    # a search's runs per fit (model_selection/meta_admit_search.mojo `_seeded_fits`: 1; permutation_test_score's carrier
    # the base target and each permutation, model_selection/msel_cv_entry.mojo): the seeds it draws for each fit of an
    # estimator given a RandomStream cover every run. Read once per search fit given a stream
    var seed_runs: Int
    # lane w520-d2a (audit of w520-d2, item 1; AGENTS.md "No refactor adds cost on a hot path": no name lookup per call
    # that construction can resolve): the estimator's `devices`, RESOLVED ONCE at the mint and at each set_params
    # (core/member_devices.mojo `member_devices_resolve`) from its named values: the device indices as float64 words,
    # EMPTY when not given, given None, the class has no multi-device `devices`, or this is the CPU library. Every fit
    # and method call of the C library's named call reads `len(record.devices)`: one length load and compare, no scan
    # and no string compare. `devices_nested`: the words came from the estimators NESTED in this one (a Pipeline step,
    # a search's or a meta-estimator's base estimator, a calibrator's estimator), so this state's own fit and calls run
    # with that device plan bound (parallel/parallel_devices_entry.mojo THE NESTED PLAN); False for its own `devices`
    var devices: List[Float64]
    var devices_nested: Bool

    def is_class(self, name: String) -> Bool:
        """The state answers attribute reads as public class `name`: its own class. One text compare, once per
        attribute read."""
        return self.name == name

    def user_class(self) -> String:
        """The public class the caller made: the state's own class. THE ONE ANSWER of the class a state names to its
        caller: read by core/member_host_params.mojo `member_host_class` (mojolearn_estimator_class, the state blob) and
        by the refusal of a method the state does not have (core/member_host_door.mojo `member_host_no_method`). One
        copy, once per read; never on a call the state serves."""
        return self.name.copy()

    def present_word(self, operation: Int, query: Int) -> Int:
        """The presented-form word of (`operation`, `query`), -1 none (a plain output). A scan of a handful of ints."""
        for k in range(len(self.present_ops)):  # small-loop(the methods with a presented form: a handful)
            if self.present_ops[k] == operation and self.present_queries[k] == query:
                return self.present_words[k]
        return -1

    def __init__(out self):
        """The record of no state (a released table entry): empty lists allocate nothing."""
        self.index = -1
        self.kind = -1
        self.mask = 0
        self.name = String("")
        self.keys = List[String]()
        self.values = List[SchemaValue]()
        self.words = List[Float64]()
        self.fit_words = List[Float64]()
        self.fit_flags = 0
        self.call_words = List[Float64]()
        self.call_refusal = String("")
        self.score = 0
        self.y_labels = False
        self.precomputed = False
        self.pending_ops = List[Int]()
        self.pending_queries = List[Int]()
        self.pending_texts = List[String]()
        self.fitted_shape = List[Int]()
        self.labels = List[MemberLabels]()
        self.role = -1
        self.aux = List[Float32]()
        self.aux_parts = List[Int]()
        self.no_x_ops = List[Int]()
        self.no_x_queries = List[Int]()
        self.result_ops = List[Int]()
        self.result_queries = List[Int]()
        self.admit_all = False
        self.admit_ops = List[Int]()
        self.admit_queries = List[Int]()
        self.array_ops = List[Int]()
        self.array_queries = List[Int]()
        self.state_ops = List[Int]()
        self.state_queries = List[Int]()
        self.grid_dicts = List[Int]()
        self.grid_keys = List[String]()
        self.grid_counts = List[Int]()
        self.grid_values = List[SchemaValue]()
        self.fold_train = List[Int64]()
        self.fold_train_ends = List[Int]()
        self.fold_test = List[Int64]()
        self.fold_test_ends = List[Int]()
        self.cv_spec = List[MselSplitSpec]()
        self.nested_index = List[Int]()
        self.nested_stages = List[Int]()
        self.nested_keys = List[List[String]]()
        self.nested_values = List[List[SchemaValue]]()
        self.fitted = False
        self.copied = False
        self.absent_attributes = List[String]()
        self.save_bytes = List[UInt8]()
        self.keyword_ops = List[Int]()
        self.keyword_queries = List[Int]()
        self.call_scoped_texts = List[String]()
        self.call_scoped_ops = List[List[Int]]()
        self.aux_eval_x = False
        self.lent_to = String("")
        self.cleared = False
        self.fit_no_x = False
        self.fit_inputs = List[Int]()
        self.partial_inputs = -1
        self.forget_at = MEMBER_FORGET_NEVER
        self.y_raw = False
        self.shape_imported = False
        self.fit_epoch = 0
        self.kept_arrays = List[ArcPointer[List[Float64]]]()
        self.y_matrix = False
        self.y_dtype = -1
        self.pending = 0
        self.pending_text = String("")
        self.set_keys = List[String]()
        self.feature_names = List[String]()
        self.feature_names_mode = 0
        self.grid_listed = False
        self.call_notice_texts = List[String]()
        self.call_notice_categories = List[Int]()
        self.forms_ops = List[Int]()
        self.forms_queries = List[Int]()
        self.ragged_ops = List[Int]()
        self.ragged_queries = List[Int]()
        self.ragged_dtypes = List[Int]()
        self.ids_ops = List[Int]()
        self.ids_queries = List[Int]()
        self.per_output_ops = List[Int]()
        self.per_output_queries = List[Int]()
        self.per_output_names = List[String]()
        self.present_ops = List[Int]()
        self.present_queries = List[Int]()
        self.present_words = List[Int]()
        self.notice_epoch = -1
        self.notice_categories = List[Int]()
        self.notice_texts = List[String]()
        self.seeds = 0
        self.seed_runs = 1
        self.devices = List[Float64]()
        self.devices_nested = False

    def clear_call_notices(mut self):
        """The last call's warnings forgotten (lane wire6). The caller tests the length first."""
        self.call_notice_texts = List[String]()
        self.call_notice_categories = List[Int]()

    def add_call_notice(mut self, category: Int, var text: String):
        """One warning of this call (lane wire6), after those it already raised."""
        self.call_notice_categories.append(category)
        self.call_notice_texts.append(text^)

    def has_forms(self, operation: Int, query: Int) -> Bool:
        """The method of `operation` and `query` has a call form (interface version 14). The caller tests the list's
        length first."""
        for k in range(len(self.forms_ops)):  # small-loop(the methods with call forms of one estimator: a handful)
            if self.forms_ops[k] == operation and self.forms_queries[k] == query:
                return True
        return False

    def ragged_dtype(self, operation: Int, query: Int) -> Int:
        """The item dtype (MEMBER_U8 / MEMBER_I64) of the method of `operation` and `query` when its X is ragged, else
        0 (lane thin5-core, D4). The caller tests `ragged_ops`' length first."""
        for k in range(len(self.ragged_ops)):  # small-loop(the ragged methods of one estimator: one or two)
            if self.ragged_ops[k] == operation and self.ragged_queries[k] == query:
                return self.ragged_dtypes[k]
        return 0

    def per_output_name(self, operation: Int, query: Int) -> String:
        """The PER-OUTPUT output's name of the method of `operation` and `query` ("" none; lane core12, last-py N1).
        The caller tests `per_output_ops`' length first."""
        for k in range(len(self.per_output_ops)):  # small-loop(the per-output methods of one estimator: a handful)
            if self.per_output_ops[k] == operation and self.per_output_queries[k] == query:
                return self.per_output_names[k].copy()
        return String("")

    def takes_ids(self, operation: Int, query: Int) -> Bool:
        """The method of `operation` and `query` takes int64 ids as X (lane core10, item 4). The caller tests
        `ids_ops`' length first."""
        for k in range(len(self.ids_ops)):  # small-loop(the id methods of one estimator: a handful)
            if self.ids_ops[k] == operation and self.ids_queries[k] == query:
                return True
        return False

    def keep_arrays_of(mut self, old: MemberSchemaRecord):
        """A record made again from `old`'s values (set_params, clone): each of `old`'s kept arrays that a value of this
        record still views is held here too (one reference more, no copy), so the words outlive `old`. Once per such
        rebuild; nothing when `old` keeps none."""
        for a in range(len(old.kept_arrays)):  # small-loop(the kept arrays of one state: one)
            var at = Int(old.kept_arrays[a][].unsafe_ptr())
            for k in range(len(self.values)):  # small-loop(the state's named values)
                if self.values[k].lent_data == at:
                    self.kept_arrays.append(old.kept_arrays[a].copy())
                    break

    def named(self) -> Bool:
        """The state was made by name (it has a schema estimator)."""
        return self.index >= 0

    def keep_fit(mut self, mut kept: MemberFitKept):
        """What a successful fit changed (core/member_host_door.mojo `_fit_steps`): its labels (kept, or dropped
        by a fit on codes), its fitted shape, its CALL-stage refusal. Each part is SWAPPED in (AGENTS.md part 6:
        never a nested field moved out with ^); `kept` is left with the old values. Once per fit."""
        self.fit_epoch += 1  # lane p1b2 W8: one add per fit
        if len(self.call_notice_texts) > 0:
            self.clear_call_notices()  # lane wire6: a fit's warnings are the fit's own (one length test)
        if kept.labels_set:
            swap(self.labels, kept.labels)
        if kept.shape_set:
            swap(self.fitted_shape, kept.shape)
            self.shape_imported = False
        if kept.refusal_set:
            swap(self.call_refusal, kept.refusal)
            swap(self.call_scoped_texts, kept.scoped_texts)
            swap(self.call_scoped_ops, kept.scoped_ops)
            # refusal_set is set exactly when the member's own FIT returned (core/member_host_door.mojo `_fit_steps`):
            # the state holds a fit (audit-p3-m-xcl X1)
            self.fitted = True
            self.absent_attributes = List[String]()  # a fit makes every attribute the state's own (audit-p3-s1)
            self.save_bytes = List[UInt8]()  # a kept model file is of the old fit
            if len(self.set_keys) > 0:
                self.set_keys = List[String]()  # lane w66-py99: the new fit's file holds the values it ran with
        if kept.copied_set:
            self.copied = kept.copied
        if kept.y_matrix_set:
            self.y_matrix = kept.y_matrix  # lane core-labels-out: the fit's y rank and dtype (two words)
            self.y_dtype = kept.y_dtype
        if kept.cleared:
            # decision (p): a refused refit of a class that forgets its fit (the forests): the record forgets it too and
            # every later non-fit call raises scikit-learn's NotFittedError until a fit succeeds
            self.forget_fit()
            self.cleared = True
            self.call_refusal = kept.cleared_text.copy()
        elif kept.refusal_set:
            self.cleared = False

    def keep_labels(mut self, var labels: MemberLabels):
        """The classes of a fit on numeric labels, given back after an import (lane AUDIT-ADMIT). Once per restore."""
        var held = List[MemberLabels]()
        held.append(labels^)
        self.labels = held^
        self.save_bytes = List[UInt8]()  # a kept model file holds the old class table (audit-p3-s1)

    def keep_labels_outputs(mut self, var labels: List[MemberLabels]):
        """The classes of a MULTI-OUTPUT fit on numeric labels, one table per output, given back by a load (lane
        labels-2d: the k-NN file of several outputs); the fit's y was a matrix. Once per load."""
        self.labels = labels^
        self.y_matrix = True
        self.save_bytes = List[UInt8]()

    def carry_given(mut self, mut old: MemberSchemaRecord):
        """After set_params swapped a new record in (`old` is the state's previous record): the param_grid entries
        and the explicit folds given AFTER construction (mojolearn_estimator_grid / _folds) are the state's, not its
        named values', so they stay (audit-p3-e1c A5: a search lost its grid here and searched ParameterGrid({}) at
        its next fit). Swaps, no copy. Once per set_params."""
        swap(self.grid_dicts, old.grid_dicts)
        swap(self.grid_keys, old.grid_keys)
        swap(self.grid_counts, old.grid_counts)
        swap(self.grid_values, old.grid_values)
        swap(self.fold_train, old.fold_train)
        swap(self.fold_train_ends, old.fold_train_ends)
        swap(self.fold_test, old.fold_test)
        swap(self.fold_test_ends, old.fold_test_ends)
        self.grid_listed = old.grid_listed  # lane wire6 (audit-move-a W3): moves with the grid
        self.fit_epoch = old.fit_epoch + 1  # lane p1b2 W8: a cached device copy of the old record's fit is never reused
        # lane wire5-core (interface version 14): the carried fit's y rank / dtype (core-labels-out) and its kept feature
        # names (core-admission row 32) stay with it, as the fitted blocks do (two words and a swap)
        self.y_matrix = old.y_matrix
        self.y_dtype = old.y_dtype
        self.copied = old.copied  # and whether the fit's input was copied (input_copied_ answered False after)
        swap(self.feature_names, old.feature_names)
        self.feature_names_mode = old.feature_names_mode  # lane wire6 (audit-move-a W1): the names' convention
        if len(old.kept_arrays) > 0:
            self.keep_arrays_of(old)  # lane wire-core3: the kept copied arrays the new values still view

    def takes_keywords(self, operation: Int, query: Int) -> Bool:
        """The method of `operation` and `query` has keyword params (audit-p3-m-gp S1: their defaults are packed on
        every call). A state with no such method pays one length test."""
        for k in range(len(self.keyword_ops)):  # small-loop(the keyword methods of one estimator: none to three)
            if self.keyword_ops[k] == operation and self.keyword_queries[k] == query:
                return True
        return False

    def call_scoped_refusal(self, operation: Int, query: Int) -> String:
        """The kept CALL-stage refusal of a param scoped to (operation, query) (M-NBR SN5), "" none. Called only when
        `call_scoped_texts` is not empty (one length test for every other state)."""
        for k in range(len(self.call_scoped_texts)):  # small-loop(the scoped call-stage params: one to three)
            if self.call_scoped_texts[k].byte_length() == 0:
                continue
            ref ops = self.call_scoped_ops[k]
            for i in range(0, len(ops) - 1, 2):  # small-loop(the (op, query) pairs of one param)
                if ops[i] == operation and ops[i + 1] == query:
                    return self.call_scoped_texts[k].copy()
        return String("")

    def no_x(self, operation: Int, query: Int) -> Bool:
        """The method of `operation` and `query` (-1 none) takes no X (spec 2.6: x NULL, its rows from the
        keywords). A state with no such method pays one length test."""
        for k in range(len(self.no_x_ops)):  # small-loop(the X-less methods of one estimator: none to three)
            if self.no_x_ops[k] == operation and self.no_x_queries[k] == query:
                return True
        return False

    def admits(self, operation: Int, query: Int) -> Bool:
        """The method of `operation` and `query` is an ADMIT method (C59; interface version 13). One length test for a
        state with none; `admit_all` (every method: the neural session) one compare."""
        if self.admit_all:
            return True
        for k in range(len(self.admit_ops)):  # small-loop(the admit methods of a mixed estimator: a handful)
            if self.admit_ops[k] == operation and self.admit_queries[k] == query:
                return True
        return False

    def takes_arrays(self, operation: Int, query: Int) -> Bool:
        """The method of `operation` and `query` declares an ARRAY BLOCK (C54; interface version 13)."""
        for k in range(len(self.array_ops)):  # small-loop(the methods with arrays of one estimator)
            if self.array_ops[k] == operation and self.array_queries[k] == query:
                return True
        return False

    def makes_state(self, operation: Int, query: Int) -> Bool:
        """The method of `operation` and `query` has a "state" output (C55; interface version 13)."""
        for k in range(len(self.state_ops)):  # small-loop(the methods with state outputs of one estimator)
            if self.state_ops[k] == operation and self.state_queries[k] == query:
                return True
        return False

    def returns_result(self, operation: Int, query: Int) -> Bool:
        """The method of `operation` and `query` returns a RESULT (spec 2.6: data-sized outputs the core keeps)."""
        for k in range(len(self.result_ops)):  # small-loop(the RESULT methods of one estimator: none to three)
            if self.result_ops[k] == operation and self.result_queries[k] == query:
                return True
        return False

    def forget_fit(mut self):
        """At an IMPORT (the imported blocks replace the fit): the fit's labels, its call-stage refusal and its
        fitted shape go (but a shape the same RESTORE brought in as its block MEMBER_BLOCK_FITTED_SHAPE: lane SFIX-CORE,
        `shape_imported`); what the construction kept stays. Once per import."""
        self.fit_epoch += 1  # lane p1b2 W8: an import replaces the fit
        self.labels = List[MemberLabels]()
        self.call_refusal = String("")
        if not self.shape_imported:
            self.fitted_shape = List[Int]()
        self.call_scoped_texts = List[String]()
        self.call_scoped_ops = List[List[Int]]()
        self.fitted = False  # the C import sets it again when its last block carries MEMBER_IMPORT_DONE
        self.copied = False
        self.y_matrix = False  # lane core-labels-out: an import's y rank is the save's (lane core-state carries it)
        self.y_dtype = -1
        self.feature_names = List[String]()  # lane wire5-core: the state blob restores them after the import
        self.feature_names_mode = 0
        self.cleared = False  # an import brings a fit of its own (decision (p))
        self.absent_attributes = List[String]()
        self.save_bytes = List[UInt8]()


struct MemberFitKept(Movable):
    """What one fit changed in its state's record (`MemberSchemaRecord.keep_fit`): each part with its `*_set` flag
    (False: the record keeps what it had)."""
    var labels_set: Bool
    var labels: List[MemberLabels]
    var shape_set: Bool
    var shape: List[Int]
    var refusal_set: Bool
    var refusal: String
    # M-NBR SN5: the scoped CALL-stage refusals (kept with `refusal`, under `refusal_set`)
    var scoped_texts: List[String]
    var scoped_ops: List[List[Int]]
    # whether the core's cast copied the fit's input (SCHEMA_ATTR_FIT_COPIED)
    var copied_set: Bool
    var copied: Bool
    # decision (p): set at the start of a refit of a class that forgets its fit when the refit is refused, cleared the
    # moment the member's FIT returns (core/member_host_door.mojo `_fit_steps`); `cleared_text` the NotFittedError words
    var cleared: Bool
    var cleared_text: String
    # lane core-labels-out: the fit's y was a matrix (MEMBER_Y_MATRIX), kept by a successful fit given y
    var y_matrix_set: Bool
    var y_matrix: Bool
    var y_dtype: Int

    def __init__(out self):
        self.y_matrix_set = False
        self.y_matrix = False
        self.y_dtype = -1
        self.labels_set = False
        self.labels = List[MemberLabels]()
        self.shape_set = False
        self.shape = List[Int]()
        self.refusal_set = False
        self.refusal = String("")
        self.scoped_texts = List[String]()
        self.scoped_ops = List[List[Int]]()
        self.copied_set = False
        self.copied = False
        self.cleared = False
        self.cleared_text = String("")
