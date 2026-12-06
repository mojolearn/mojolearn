# SPDX-License-Identifier: Apache-2.0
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

THE CHANGE (lane CAPI-STATE): until now the record, the named values and the labels each lived in a process-wide
named slot under a lock word, and EVERY public call took the lock and scanned all live states' records to find
its own (`member_schema_state_peek`, `member_labels_get`, `capi_named_get`, `member_schema_state_shape`). The owner
now holds them, so a call reads its record through the reference it already has: no lock, no scan, no string
compare, no copy. A fit returns what it changed (`MemberFitKept`) and the owner keeps it (`keep_fit`): no core
function writes another's record. Serial by nature (one state per call).
"""
from core.member_labels import MemberLabels
from core.member_schema_types import SchemaValue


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
    var grid_dicts: List[Int]
    var grid_keys: List[String]
    var grid_counts: List[Int]
    var grid_values: List[SchemaValue]
    var fold_train: List[Int64]
    var fold_train_ends: List[Int]
    var fold_test: List[Int64]
    var fold_test_ends: List[Int]
    # lane RECONCILE (E0 SHARED NEED 2 to R1): a META's nested estimators, kept at the META's construction so its
    # fit runs each nested estimator's fit-stage checks (`member_host_nested_fit`, `_fit_steps`): the schema index,
    # the stages its params are checked at (bits 1 << SCHEMA_STAGE_*), its named values. Empty for every other state
    var nested_index: List[Int]
    var nested_stages: List[Int]
    var nested_keys: List[List[String]]
    var nested_values: List[List[SchemaValue]]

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
        self.grid_dicts = List[Int]()
        self.grid_keys = List[String]()
        self.grid_counts = List[Int]()
        self.grid_values = List[SchemaValue]()
        self.fold_train = List[Int64]()
        self.fold_train_ends = List[Int]()
        self.fold_test = List[Int64]()
        self.fold_test_ends = List[Int]()
        self.nested_index = List[Int]()
        self.nested_stages = List[Int]()
        self.nested_keys = List[List[String]]()
        self.nested_values = List[List[SchemaValue]]()

    def named(self) -> Bool:
        """The state was made by name (it has a schema estimator)."""
        return self.index >= 0

    def keep_fit(mut self, mut kept: MemberFitKept):
        """What a successful fit changed (core/member_host_door.mojo `_fit_steps`): its labels (kept, or dropped
        by a fit on codes), its fitted shape, its CALL-stage refusal. Each part is SWAPPED in (AGENTS.md part 6:
        never a nested field moved out with ^); `kept` is left with the old values. Once per fit."""
        if kept.labels_set:
            swap(self.labels, kept.labels)
        if kept.shape_set:
            swap(self.fitted_shape, kept.shape)
        if kept.refusal_set:
            swap(self.call_refusal, kept.refusal)

    def keep_labels(mut self, var labels: MemberLabels):
        """The classes of a fit on numeric labels, given back after an import (lane AUDIT-ADMIT). Once per restore."""
        var held = List[MemberLabels]()
        held.append(labels^)
        self.labels = held^

    def no_x(self, operation: Int, query: Int) -> Bool:
        """The method of `operation` and `query` (-1 none) takes no X (spec 2.6: x NULL, its rows from the
        keywords). A state with no such method pays one length test."""
        for k in range(len(self.no_x_ops)):  # small-loop(the X-less methods of one estimator: none to three)
            if self.no_x_ops[k] == operation and self.no_x_queries[k] == query:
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
        fitted shape go; what the construction kept stays. Once per import."""
        self.labels = List[MemberLabels]()
        self.call_refusal = String("")
        self.fitted_shape = List[Int]()


struct MemberFitKept(Movable):
    """What one fit changed in its state's record (`MemberSchemaRecord.keep_fit`): each part with its `*_set` flag
    (False: the record keeps what it had)."""
    var labels_set: Bool
    var labels: List[MemberLabels]
    var shape_set: Bool
    var shape: List[Int]
    var refusal_set: Bool
    var refusal: String

    def __init__(out self):
        self.labels_set = False
        self.labels = List[MemberLabels]()
        self.shape_set = False
        self.shape = List[Int]()
        self.refusal_set = False
        self.refusal = String("")
