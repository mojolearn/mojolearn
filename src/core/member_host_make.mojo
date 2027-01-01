# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CONSTRUCTION HALF OF THE HOST DOOR (2026-12-27; AGENTS.md part 5 "Compilation and verification are untangled"):
how a member state is MADE and what its record holds, moved unchanged out of core/member_host_door.mojo, which keeps
the fit and the calls and imports this module (this module never imports it).

WHY. core/member_host_door.mojo was one file of 5,953 lines in 11 libraries, edited by most changes of a fit or a call.
Three of those libraries need only a construction: the tokenizer's (`member_host_adopt`), the trees' (`MemberNamed`,
the load tail's `member_host_new_named`, `member_host_labels_restore`, `member_host_labels_table`,
`member_host_nested`, `member_host_new_words`) and the statistics' (core/member_host_params.mojo: construction by
name, set_params, a grid's stage, a nested estimator's record). They import this module and no longer compile the fit
and call half.

WHAT IS HERE: `MemberNamed`; the mask read (`member_host_mask`); a construction by name (`member_host_new_named`,
`member_host_new_admitted`, `member_host_new_words`, `member_host_adopt`, their one tail `_new_made` and the record
`_made_record`); what a record keeps of a META's nested estimator and of a search's grid (`member_host_nested_fit`,
`member_host_nested`, `member_host_grid`); the labels given back to a loaded state (`member_host_labels_restore`,
`member_host_labels_table`); the refusals read before a construction or a set_params (`member_host_named_refusal`,
`member_host_set_params_refusal`, `member_host_names`); a loaded model's settings (`member_host_record_settings`); and
the helpers both halves read (`_fit_takes_labels`, `_has_stage`, `_no_fit`, `_warm_start_given`, `_precomputed`,
`_aux_copy`, `_aux_view`, `_exported_words`), which the fit and call half imports from here.

COST. Every body is the one that stood in core/member_host_door.mojo, byte for byte; each runs once per construction,
per set_params, per grid entry or per restore, as before, and none is on a fit's or a call's loop. No call, lookup,
copy or branch is added: a caller reaches the same function by another import line. No state: two libraries that
compile this module each hold its code and nothing else.
"""
from core.host_door_ref import host_door_ref
from std.memory import ArcPointer, bitcast
from core.admitted_input import admitted_f64_overflow_refuse
from core.device_route import DEVICE_INSTALL
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MemberPlan, member_call, MEMBER_BLOCK_FAMILY, MEMBER_CAN_CLASSIFIER,
    MEMBER_OP_CAPABILITIES, MEMBER_OP_EXPORT, MEMBER_OP_FIT, MEMBER_OP_FREE, MEMBER_OP_NEW, MEMBER_OP_PARTIAL_FIT,
    MEMBER_OP_SCORE,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I64, MEMBER_U8
from core.abi.abi_given import MEMBER_LABEL_TRANSFORMER
from core.abi.abi_archive import MEMBER_NEW_LOADED
from core.abi.abi_nested import MEMBER_SEEDS_LENT
from core.member_families import (
    MEMBER_FAMILY_COVARIANCE, MEMBER_FAMILY_CROSS_VENDOR, MEMBER_FAMILY_ENSEMBLE, MEMBER_FAMILY_EXPLAIN,
    MEMBER_FAMILY_GP, MEMBER_FAMILY_LM_CAUSAL, MEMBER_FAMILY_NN_LAYER,
    MEMBER_FAMILY_XDECOMP, member_family_name, member_family_reads_splits,
)
from core.member_forget_point import member_forget_point
from core.member_host_surface import member_host_estimator, member_host_shape
from core.member_labels import MemberLabels, MEMBER_LABELS_TEXT, member_labels_text_restore
from core.member_lent import lent_len, lent_f64_ptr, lent_view
from core.member_param_aliases import schema_param_names
from core.member_partial_classes import member_labels_in_order
from core.member_route_resolve import member_route, member_route_words, member_route_refusal, member_route_serves
from core.member_route_rule import MEMBER_ROUTE_MODE_DEFAULT, MEMBER_ROUTE_COLUMN_HOST, member_route_device_refusal
from core.member_schema import (
    SchemaAt, SchemaGiven, SchemaPacked, schema_check_given, schema_check_on, schema_cond_holds, schema_given,
    schema_words_staged_on,
)
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_run import schema_attribute_read, SchemaAttributeRead
from core.member_schema_state import MemberSchemaRecord, MEMBER_FORGET_NEVER
from core.member_schema_text import schema_class_named, schema_param_index, schema_repr_text
from core.member_schema_types import (
    SchemaEstimator, SchemaMethod, SchemaNested, SchemaValue,
    SCHEMA_ESTIMATOR, SCHEMA_ESTIMATOR_CLASSIFIER, SCHEMA_ESTIMATOR_CLUSTERER, SCHEMA_ESTIMATOR_REGRESSOR,
    SCHEMA_ESTIMATOR_SPEC, SCHEMA_INPUT_NO_X, SCHEMA_INPUT_Y_LABELS, SCHEMA_INPUT_Y_RAW, SCHEMA_OUTPUT_RESULT,
    SCHEMA_PARAM_GRID, SCHEMA_ROLE_CLASS_CODES, SCHEMA_STAGE_CALL, SCHEMA_STAGE_CONSTRUCT, SCHEMA_STAGE_UNFITTED_CALL,
    SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_INT, SCHEMA_VALUE_NONE, SCHEMA_VALUE_NUMBERS,
    SCHEMA_VALUE_TEXT, method_x_field_axes, PRESENT_WORD_FIELD_SHIFT,
)
from core.member_untyped import untyped_resolve_given
from core.seam_door_family import seam_prep_target_cv_capture
from core.settings_path_words import SETTINGS_IMPORT_SOURCE_BLOCK

#: MinCovDet's and EllipticEnvelope's kind (decomposition/xdecomp_member.mojo XDECOMP_KIND_ENVELOPE, which this library-wide
#: file does not import)
comptime _XDECOMP_KIND_ENVELOPE = 14


struct MemberNamed(Movable):
    """A member state made from named values: its host plan, state handle and record (the owner keeps all three)."""
    var plan: MemberPlan
    var state: Int
    var record: MemberSchemaRecord

    def __init__(out self, var plan: MemberPlan, state: Int, var record: MemberSchemaRecord):
        self.plan = plan^
        self.state = state
        self.record = record^


def member_host_mask(plan: MemberPlan, state: Int) raises -> Int:
    """The capability mask of `state`'s kind (one metadata call)."""
    var probe = MemberCall(plan.route, state)
    return member_call(plan.member, MEMBER_OP_CAPABILITIES, probe)


def member_host_said(plan: MemberPlan, state: Int, mut reads: Int) raises -> Int:
    """`member_host_mask`, and into `reads` what the kind says beside it of what it reads from slots
    (core/abi/abi_reads.mojo): the same one call."""
    var probe = MemberCall(plan.route, state)
    var mask = member_call(plan.member, MEMBER_OP_CAPABILITIES, probe)
    reads = probe.reads
    return mask


def _fit_takes_labels(e: SchemaEstimator, keys: List[String], values: List[SchemaValue]) -> Bool:
    """The estimator's fit takes y as labels (SCHEMA_INPUT_Y_LABELS on its "fit" method; spec C32: a transformer
    whose y is labels has them encoded by the core as a classifier's). With `y_by_param` (spec C41: SelectKBest's
    score_func) the parameter's final spelling decides: one of `y_labels_spellings` takes labels, any other value
    float32 targets."""
    if e.y_by_param >= 0 and e.y_by_param < len(e.params):
        var chosen = e.params[e.y_by_param].default_value.copy()
        for k in range(len(keys)):  # small-loop(the caller's named values, once per labelled fit)
            if keys[k] == e.params[e.y_by_param].name:
                chosen = values[k].copy()
        if chosen.kind != SCHEMA_VALUE_TEXT:
            return False
        for s in range(len(e.y_labels_spellings)):  # small-loop(the spellings that take labels)
            if e.y_labels_spellings[s] == chosen.text:
                return True
        return False
    for i in range(len(e.methods)):  # small-loop(the estimator's methods, once per labelled fit)
        if e.methods[i].name == "fit":
            return (e.methods[i].inputs & SCHEMA_INPUT_Y_LABELS) != 0
    return False


def _has_stage(e: SchemaEstimator, stage: Int) -> Bool:
    """Some parameter of `e` is checked at `stage` (its kind or its value stage, or its second stage: audit-p3-n-geo
    S-A's `also_stage`)."""
    for j in range(len(e.params)):  # small-loop(the estimator's parameters, once per fit)
        if e.params[j].stage == stage or e.params[j].value_stage == stage or e.params[j].also_stage == stage:
            return True
    return False


def _no_fit(e: SchemaEstimator) -> Bool:
    """`e` has no fit method (op FIT / PARTIAL_FIT: a copula, a splitter, a Kalman filter): its CALL stage is checked
    at construction (audit-p3-n-rand R1-7). Once per construction."""
    for m in range(len(e.methods)):  # small-loop(the estimator's methods, once per construction)
        if e.methods[m].op == MEMBER_OP_FIT or e.methods[m].op == MEMBER_OP_PARTIAL_FIT:
            return False
    return True


def member_host_nested_fit(mut record: MemberSchemaRecord, index: Int, keys: List[String], values: List[SchemaValue]) raises:
    """A META's nested estimator, kept in the META's `record` at its construction (lane RECONCILE; E0 SHARED NEED 2,
    spec 3.5): its schema `index` (core/member_schema_table.mojo; -1, a state not made by name, keeps nothing), the
    fit stages its params are checked at (read once here, so a fit builds the nested schema only for a stage it
    uses) and a COPY of its named values (the caller may free the nested handle at once). The META's fit then runs
    the nested fit-stage checks (`_nested_stage`), as the Python door admits each nested estimator at the META's
    fit. Called by the C owner of a META state (the E1 kind lanes' admission, W1) once per nested estimator per
    construction, with core/meta_admit.mojo `MetaNested.index` / `.keys` / `.values`."""
    if index < 0:
        return
    ref e = schema_estimator_ref(index)[]  # read in place (lane LOOP-SPINE: was built per nested estimator)
    var stages = 0
    for j in range(len(e.params)):  # small-loop(the nested estimator's parameters, once per construction)
        ref p = e.params[j]
        if p.stage >= 0:
            stages |= 1 << p.stage
        if p.value_stage >= 0:
            stages |= 1 << p.value_stage
        if p.truncate_stage >= 0:
            stages |= 1 << p.truncate_stage
    record.nested_index.append(index)
    record.nested_stages.append(stages)
    record.nested_keys.append(keys.copy())
    record.nested_values.append(values.copy())


def _warm_start_given(keys: List[String], values: List[SchemaValue]) -> Bool:
    """The named values set warm_start=True (lane w694: decision (p)'s forget point of a warm refit). The default,
    False, is never a named value that is True."""
    for k in range(len(keys)):  # small-loop(the caller's named values, once per construction)
        if keys[k] == "warm_start" and (values[k].kind == SCHEMA_VALUE_BOOL or values[k].kind == SCHEMA_VALUE_INT):
            return values[k].integer != 0
    return False


def _precomputed(e: SchemaEstimator, keys: List[String], values: List[SchemaValue]) -> Bool:
    """The estimator's affinity / metric / kernel is 'precomputed' (given; spec C30's Spectral and OneClassSVM
    rows: X is then a square matrix). A default of 'precomputed' is read too."""
    for j in range(len(e.params)):  # small-loop(the estimator's parameters, once per fit)
        ref p = e.params[j]
        if p.name != "affinity" and p.name != "metric" and p.name != "kernel":
            continue
        var text = p.default_value.text.copy() if p.default_value.kind == SCHEMA_VALUE_TEXT else String("")
        for k in range(len(keys)):  # small-loop(the caller's named values)
            if keys[k] == p.name:
                text = values[k].text.copy() if values[k].kind == SCHEMA_VALUE_TEXT else String("")
        if text == "precomputed":
            return True
    return False


def member_host_nested(plan: MemberPlan, state: Int, record: MemberSchemaRecord, handle: Int) -> SchemaNested:
    """What the C state `handle` (whose entry holds `plan`, the member's `state` word and `record`) is, for a META or
    a function that takes it as an ESTIMATOR value (C_LIBRARY_PASS3_SPEC.md 3.3; lane R1 READER-3): its family,
    kind, schema estimator, role, capability mask, class name, and whether it holds a fit (its fitted shape reads:
    one shape read, which refuses an unfitted state). The adapter that resolves the handle (the C library, through
    its state table) calls this once per nested handle per construction, BEFORE the reader checks the value."""
    var fitted = False
    try:
        _ = member_host_shape(plan, state, record.mask, record.kind, record.fitted_shape)
        fitted = True
    except:
        fitted = False
    var nested = SchemaNested(Int64(handle), plan.family, record.kind, record.index, record.role, record.mask, fitted,
                              record.name.copy())
    nested.state = state  # lane wire-core: the member's word, for a {"state_words": k} pack (one word copied)
    if (record.role == SCHEMA_ESTIMATOR_SPEC or plan.family == MEMBER_FAMILY_NN_LAYER
            or record.role == SCHEMA_ESTIMATOR_CLUSTERER or plan.family == MEMBER_FAMILY_COVARIANCE
            or (plan.family == MEMBER_FAMILY_XDECOMP and record.kind == _XDECOMP_KIND_ENVELOPE)):
        # (lane w993: a covariance estimator too: the discriminant analyses' covariance_estimator, copied at their own
        # construction, naive_bayes/discriminant_schema.mojo. Two compares more per nested handle per construction.)
        # (audit w735a: a clusterer too: Birch(n_clusters=<a clusterer>) copies its construction words at its own,
        # hierarchy/birch_schema.mojo. One compare more per nested handle per construction, and for a clusterer one copy
        # of its words.)
        # a specification's value IS its words (lane M-GP R1-2: the GP kernels); lane w640b (S4): a standalone layer's
        # (nn.Conv2d, the pools, the batch norms, nn.Embedding, nn.LayerNorm) too, which Sequential(*layers) and
        # append read as its declaration (autograd/sequential_admit.mojo `seq_standalone_decl_words`). One copy of a
        # few words per nested handle per construction, never in a fit.
        nested.words = record.words.copy()
    return nested^


def member_host_grid(mut record: MemberSchemaRecord, grid: Int, key: String, values: List[SchemaValue]) raises:
    """One entry of a search's param_grid / param_distributions (C_LIBRARY_PASS3_SPEC.md 3.3
    `mojolearn_estimator_grid`; lane R1 READER-3): dict `grid` (its index in a list of dicts), key `key`, its
    candidate values, checked once here: the search takes a grid (a SCHEMA_PARAM_GRID parameter), the list is not
    empty (Python's words, bindings/msel_parameter_grid_door.mojo:37), and each candidate is a value the nested
    estimator's parameter `key` takes at its construction (the nested estimator's own refusal words). A key
    `a__b` (a parameter of an estimator nested in the nested one) is kept as given: its candidates are checked
    when the search's run sets them (core/msel_search_run.mojo). Kept in the record for the fit (lane E1c expands
    the candidates in ParameterGrid order). Once per entry, before the fit.
    Lane core-params (rows 18, 35): a WHOLE grid (one TREE value, at construction, set_params or the grid entry) is
    read by core/member_host_params.mojo `member_host_grid_value` (its shape and candidates: core/member_param_tree.mojo
    `tree_grid_entries`), which calls this stage once per (dict, key) entry: one grid stage."""
    if not record.named():
        raise Error("ValueError: mojolearn core: a parameter grid is read by the schema: make the search by name")
    ref e = schema_estimator_ref(record.index)[]  # read in place (lane LOOP-SPINE)
    var takes = False
    var nested_index = -1
    for j in range(len(e.params)):  # small-loop(the search's parameters, once per grid entry)
        if e.params[j].reads == SCHEMA_PARAM_GRID:
            takes = True
        if e.params[j].reads == SCHEMA_ESTIMATOR and nested_index < 0:
            for k in range(len(record.keys)):  # small-loop(the search's named values)
                if record.keys[k] == e.params[j].name and len(record.values[k].nested) > 0:
                    nested_index = record.values[k].nested[0].index
    if not takes:
        raise Error("TypeError: mojolearn core C API: " + e.name + " takes no parameter grid")
    if grid < 0:
        raise Error("ValueError: mojolearn core C API: grid " + String(grid) + " is not the index of a dict in a list")
    if len(values) == 0:
        # the Python door's words with Python's repr of the key (bindings/msel_parameter_grid_door.mojo:37) and the
        # class scikit-learn's ParameterGrid raises, as every C refusal names its class (lane P3-R1-AUDIT: the
        # prefix was missing and the key was quoted by hand)
        raise Error("ValueError: Parameter grid for parameter " + schema_repr_text(key)
            + " need to be a non-empty sequence.")
    # a ParameterGrid / ParameterSampler (role spec) has no nested estimator: its keys and values are any, as Python's
    # ParameterGrid checks neither (lane N-SPLIT R1-2)
    if key.find("__") < 0 and e.role != SCHEMA_ESTIMATOR_SPEC:
        if nested_index < 0:
            raise Error("ValueError: mojolearn core C API: " + e.name + "'s grid keys are checked by the nested "
                + "estimator's schema: make its estimator by name and give it before the grid")
        ref nested = schema_estimator_ref(nested_index)[]  # read in place (lane LOOP-SPINE)
        # lane w31-bc (parity_b_meta test_search_hands_device, cpc1-0098): each candidate is checked as Python's
        # clone(estimator).set_params(key=v) is, ON the nested estimator's own settings (kept in the record at the
        # search's construction, `member_host_nested_fit`), with the key set; the key alone was checked, so a nested
        # class with a required parameter (VotingClassifier's estimators) refused every grid "missing 1 required
        # positional argument". One copy of the nested settings per grid entry
        var base_keys = List[String]()
        var base_values = List[SchemaValue]()
        if len(record.nested_index) > 0 and record.nested_index[0] == nested_index:
            base_keys = record.nested_keys[0].copy()
            base_values = record.nested_values[0].copy()
        var at = -1
        for k in range(len(base_keys)):  # small-loop(the nested estimator's named values)
            if base_keys[k] == key:
                at = k
        if at < 0:
            at = len(base_keys)
            base_keys.append(key.copy())
            base_values.append(values[0].copy())
        for k in range(len(values)):  # small-loop(the candidates of one grid entry, once per entry)
            base_values[at] = values[k].copy()
            schema_check_on(nested, base_keys, base_values, SCHEMA_STAGE_CONSTRUCT, True)
    record.grid_dicts.append(grid)
    record.grid_keys.append(key.copy())
    record.grid_counts.append(len(values))
    for k in range(len(values)):  # small-loop(the candidates of one grid entry)
        record.grid_values.append(values[k].copy())


def _aux_copy(packed: SchemaPacked, mut aux: List[Float32], mut parts: List[Int]) raises:
    """THE AUX COPY (C_LIBRARY_PASS3_SPEC.md 2.5; lane R1 READER-3): every array parameter the schema packs as an
    auxiliary buffer (`"pack": {"aux": k}`), rounded to float32 (the member's dtype, as the Python door hands it),
    end to end in ascending aux index into the state's own `aux` words; `parts` per array [aux index, first word,
    rows, cols] (a vector is 1 x n). Once per construction of such a state."""
    var top = -1
    for j in range(len(packed.aux_index)):  # small-loop(the aux arrays of one estimator: one to three)
        if packed.aux_index[j] > top:
            top = packed.aux_index[j]
    for want in range(top + 1):  # small-loop(the aux indexes, in order)
        for j in range(len(packed.aux_index)):  # small-loop(the aux arrays of one estimator)
            if packed.aux_index[j] != want:
                continue
            ref value = packed.aux[j]
            # lane LENT: a LENT view is read in the caller's memory: this float32 conversion is its one copy
            var count = lent_len(value)
            var src = lent_f64_ptr(value)
            var cols = value.cols if value.cols > 0 else count
            var rows = count // cols if cols > 0 else 0
            parts.append(want)
            parts.append(len(aux))
            parts.append(rows)
            parts.append(cols)
            for k in range(count):  # small-loop(the elements of one parameter array, once per construction)
                var v = src[unsafe_offset=k]
                var w = Float32(v)
                if (w - w) != (w - w) and (v - v) == (v - v):
                    # lane AUDIT-P3-N-FCST (SHARED NEED D): a finite float64 that rounds to infinity is refused by its
                    # column, as the Python doors' cast (core/admitted_input_nd.mojo `admitted_cast_nd_f32`; 0 for a vector)
                    admitted_f64_overflow_refuse(k % cols if value.cols > 0 else 0)
                aux.append(w)


def _aux_view(aux: List[Float32], parts: List[Int], role: Int, eval_x: Bool, mut call: MemberCall):
    """The aux words as one dense host view in `call` (MEMBER_SEEDS_LENT; `call.eval_x` for a regressor or classifier
    or an estimator whose aux slot is eval_x, else `call.y`): ONE array in its own shape (rows x cols; a vector 1 x n),
    several end to end as 1 x total. At NEW and at every fit (lane AUDIT-P3-N-FCST split it out of `_aux_lend`,
    unchanged)."""
    var rows = 1
    var cols = len(aux)
    if len(parts) == 4:
        rows = parts[2]
        cols = parts[3]
    var view = MemberMatrix(Int(aux.unsafe_ptr()), rows, cols, MEMBER_F32)
    call.flags |= MEMBER_SEEDS_LENT
    # an estimator whose member reads y as its own target but its aux in eval_x (UMAP's init array: M-MANI SN3,
    # "aux_slot": "eval_x") is lent there too
    if role == SCHEMA_ESTIMATOR_REGRESSOR or role == SCHEMA_ESTIMATOR_CLASSIFIER or eval_x:
        call.eval_x = view
    else:
        call.y = view  # an unsupervised fit's y (ignored, as scikit-learn ignores it) gives way to the aux words


def _exported_words(plan: MemberPlan, state: Int, block: Int, first: Int, owner: String, what: String,
                    mut lead: Float64) raises -> List[Float64]:
    """The words of the dense float64 block `block` a member exports, from word `first` on, owned: a specification's
    (`member_host_attribute_state`, whose word 0, the kind, goes to `lead`; `member_host_adopt`). The one place the two
    read a member's view. One export and one copy of a few words; once per state made from words."""
    var export = MemberCall(plan.route, state)
    export.block = block
    _ = member_call(plan.member, MEMBER_OP_EXPORT, export)
    var view = export.dst
    var count = view.rows * view.cols
    if view.dtype != MEMBER_F64 or count < 1 or (view.rows > 1 and view.stride != view.cols):
        raise Error("RuntimeError: mojolearn core: " + owner + "." + what + " exports no dense float64 spec words")
    var src = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=view.data + view.offset * view.stride * 8)
    lead = src[unsafe_offset=0]
    var words = List[Float64](capacity=count - first)
    for k in range(first, count):  # small-loop(the spec words of one state, once per read)
        words.append(src[unsafe_offset=k])
    return words^


def member_host_new_words(index: Int, var words: List[Float64]) raises -> MemberNamed:
    """A state of schema estimator `index` made from its NEW words as they are, with no named values (lane lack-a2:
    a model file's saved kernel as a GP kernel SPECIFICATION state, core/archive_member_gp.mojo, the form
    `member_host_attribute_state` makes kernel_ in): this library's route for the estimator's family and kind, NEW,
    the record. Once per load."""
    ref made_e = schema_estimator_ref(index)[]
    var new_plan = member_route(made_e.family, made_e.kind, DEVICE_INSTALL, MEMBER_ROUTE_MODE_DEFAULT, -1)
    var packed = SchemaPacked(List[Float64](), DEVICE_INSTALL)
    return _new_made(index, made_e, List[String](), List[SchemaValue](), new_plan^, words^, packed)


# lane CAPI-STATE: `member_host_release` (forget a state's fit at an IMPORT) and `member_host_free` (forget its labels
# and schema record at FREE) are gone with the stores they wrote: the owner's record forgets its fit
# (`MemberSchemaRecord.forget_fit`) and goes with the state (the table entry's release, the Mojo value's end).


def member_host_labels_restore(plan: MemberPlan, record: MemberSchemaRecord, state: Int, dtype: Int, words: Int,
                               count: Int) raises -> MemberLabels:
    """The classes of a fit on numeric labels given back to a fitted CLASSIFIER `state` (lane AUDIT-ADMIT), checked
    and returned for its owner to keep (`MemberSchemaRecord.keep_labels`): an adapter that saved a state (its
    exported blocks, which hold class codes only) saves its `classes_` beside them and, after importing the blocks
    into a new state, hands them back here, so the restored state predicts, scores and serves `classes_` in labels as
    the saved one did. `words`: `count` 8-byte words of `dtype` (MEMBER_F64 or MEMBER_I64: the dtype `classes_`
    answered), strictly increasing (the encoder's order), as many as the state's classes. Refused in words
    otherwise, nothing kept. Once per restore; nothing here runs on a fit or a call."""
    var mask = record.mask
    var est = member_host_estimator(plan.family, mask)
    if (mask & MEMBER_LABEL_TRANSFORMER) != 0:
        # lane parity-large-a round 2: a LABEL TRANSFORMER's classes_ as it answered them, IN THAT ORDER (a
        # MultiLabelBinarizer fitted with classes= keeps the caller's order, duplicates included: the saved classes_
        # carries it), taken back as given (`member_labels_in_order`); its member keeps the class count in its walk
        if (dtype != MEMBER_F64 and dtype != MEMBER_I64 and dtype != MEMBER_LABELS_TEXT) or words == 0 or count < 1:
            raise Error("TypeError: mojolearn core: the classes of a label transformer are float64 or int64 words or "
                + "TEXT values, at least one")
        return member_labels_in_order(MemberMatrix(words, count, 1, dtype), est)
    if (mask & MEMBER_CAN_CLASSIFIER) == 0:
        raise Error("ValueError: mojolearn core: " + est + " is not a classifier: it keeps no class labels")
    # an unfitted state is refused here, in the member's words
    var shape = member_host_shape(plan, state, mask, record.fitted_shape)
    if dtype != MEMBER_F64 and dtype != MEMBER_I64 and dtype != MEMBER_LABELS_TEXT:
        raise Error("TypeError: mojolearn core: the classes of a labelled fit are float64 or int64 words or TEXT "
            + "values, not dtype " + String(dtype))
    if words == 0 or count != shape[2]:
        raise Error("ValueError: mojolearn core: " + est + " was fitted on " + String(shape[2]) + " classes; "
            + String(count) + " labels were given back")
    return member_host_labels_table(est, dtype, words, count)


def member_host_labels_table(est: String, dtype: Int, words: Int, count: Int) raises -> MemberLabels:
    """One output's class table given back (`member_host_labels_restore`; a model file of several outputs calls it once an
    output, core/archive_load_state.mojo): `count` words of `dtype` (MEMBER_F64 or MEMBER_I64) or NUL-ended text values
    at `words`, strictly increasing and no NaN, else refused in words. Once per restore and output."""
    if dtype == MEMBER_LABELS_TEXT:
        # TEXT classes (lane P3-W1B): `count` NUL-ended UTF-8 values packed at `words`, as classes_ answered them
        return member_labels_text_restore(words, count, est)
    var held = List[UInt64](capacity=count)
    var src = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=words)
    for i in range(count):  # small-loop(the fit's classes, once per restore)
        held.append(src[unsafe_offset=i])
    var whole = True
    if dtype == MEMBER_F64 and count > 0:
        var first = bitcast[DType.float64](held[0])
        whole = Bool(first == first)
    for i in range(1, count):  # small-loop(the fit's classes: the encoder's strictly increasing order)
        var rising: Bool
        if dtype == MEMBER_F64:
            rising = Bool(bitcast[DType.float64](held[i - 1]) < bitcast[DType.float64](held[i]))  # False for a NaN
        else:
            rising = Bool(bitcast[DType.int64](held[i - 1]) < bitcast[DType.int64](held[i]))
        whole = whole and rising
    if not whole:
        raise Error("ValueError: mojolearn core: the labels given back to " + est + " are not the strictly "
            + "increasing classes_ of a fit")
    return MemberLabels(dtype, held^)


# ---- the fitted digest: core/member_digest.mojo `member_digest_hex` (lane CAPI-STATE). The block digest that was
# here (`member_host_digest`, lane CAPI-DEVICES: the member's exported blocks under `blockNNNNNN` names) hashed other
# fields than `model.digest_` under the same name; it is replaced by the digest built from the schema's description of
# digest_'s own members (spec C44). Code recoverable at 1f1614bf97.


def member_host_named_refusal(e: SchemaEstimator) -> String:
    """What the C path refuses of schema estimator `e` FIRST, before any argument or parameter is read (spec C27,
    C31): an estimator the C path does not serve yet, in its own words (`c_pending`), then a family this library has
    no route row for, in the route's words (core/member_route_resolve.mojo `member_route_refusal`). "" when it is
    served. Two compares on the success path; once per construction."""
    if e.c_pending.byte_length() > 0:
        return e.c_pending.copy()
    if not e.routed or not member_route_serves(e.family):
        var refusal = member_route_refusal(e.family, e.kind, -1, -1, -1)
        if refusal.byte_length() == 0:
            refusal = ("NotImplementedError: mojolearn core: the " + member_family_name(e.family) + " member family ("
                + String(e.family) + ") has no route in this library")
        return refusal^
    return String("")


def member_host_new_named(index: Int, keys: List[String], values: List[SchemaValue],
                          loads: Bool = False) raises -> MemberNamed:
    """A state of schema estimator `index` from named values (`loads`: made by a model file's load, whose blocks follow,
    core/archive_load_state.mojo; MEMBER_NEW_LOADED) (moved here from the C library root, lane
    ADAPTER-GEN, so the C and Mojo adapters run one copy). Refuses only what the Python constructor refuses: an
    unknown or repeated name and the construct-stage checks; the packed words never refuse (a value a later stage
    refuses packs its default; core/member_schema.mojo `schema_words_staged`). The plan is this library's route
    (core/member_route_resolve.mojo `member_route`) for the device the values name (None: the library's column; a
    device of another column is refused in words, at construction: the `device` parameter's stage), in the
    library's numeric mode (`numeric_mode` is checked at its own stage, the fit). Once per construction."""
    ref e = schema_estimator_ref(index)[]  # read in place (lane LOOP-SPINE)
    var refusal = member_host_named_refusal(e)
    if refusal.byte_length() > 0:
        raise Error(refusal)
    if e.family == MEMBER_FAMILY_ENSEMBLE:
        # a META's NEW words come only from its kind's admission (lane P3-W1): the C library makes it with
        # `member_host_new_admitted`; an adapter without the C state table (the Mojo API) cannot name nested states
        raise Error("NotImplementedError: mojolearn core: " + e.name + " is a meta-estimator: it is made with its "
            + "nested estimators' state handles through the C library (mojolearn_estimator_new_with_handles)")
    # a parameter's other names onto the class's own (core/member_param_aliases.mojo); nothing copied when every key is
    # the class's own, two length tests for a class without aliases
    var names = schema_param_names(e, keys, values, True)
    if names.changed:
        return _new_named_checked(index, e, names.keys, names.values, loads)
    return _new_named_checked(index, e, keys, values, loads)


def member_host_names(e: SchemaEstimator, mut keys: List[String], mut values: List[SchemaValue]) raises:
    """A parameter's other names onto the class's own (core/member_param_aliases.mojo), as a construction takes them:
    keys and values replaced in place when a name changed; two length tests for a class without aliases. The C
    library's mojolearn_estimator_set_params calls it on the given values before its checks. Once per set_params."""
    var names = schema_param_names(e, keys, values, False)
    if names.changed:
        swap(keys, names.keys)  # swapped, never a nested field moved out (AGENTS.md part 6)
        swap(values, names.values)


def member_host_set_params_refusal(record: MemberSchemaRecord) -> String:
    """What set_params refuses of a state before anything is read (audit-p3-m-gp S2), "" none: a SPECIFICATION state
    whose class has no set_params in its reference, or one its holder copied when it was made, where a change would be
    silently ignored. Lane w824: never a Gaussian process kernel, which has scikit-learn's
    (sklearn.gaussian_process.kernels.Kernel.set_params: hyperparameters by name, `k1__length_scale` below); every
    state made with it takes the kernel again (core/member_state_ops.mojo `member_state_shared_written`). One compare
    for a state that is no specification."""
    if record.role != SCHEMA_ESTIMATOR_SPEC:
        return String("")
    try:
        if record.index >= 0 and schema_estimator_ref(record.index)[].family == MEMBER_FAMILY_GP:
            return String("")
    except:
        pass  # (a record that names no class of the schema: the rules below)
    if record.lent_to.byte_length() > 0:
        # a specification another state copied when it was made (a ParticleFilter's model): Python's holder reads it at
        # each call, so a change here would be silently ignored on the C path (audit-p3-n-seqss SN2)
        return ("ValueError: mojolearn core C API: this " + record.name + " was given to a " + record.lent_to
                + ", which copied it when it was made (Python's " + record.lent_to + " reads it at each call): set it "
                + "on the holder (set_params(model=...) with a new " + record.name + ") instead")
    var name = record.name
    if (name == "KalmanFilter" or name == "ExtendedKalmanFilter" or name == "UnscentedKalmanFilter"
            or name == "LinearGauss" or name == "MVLinearGauss" or name == "StochVol" or name == "BearingsOnly"
            or name == "UserStateSpace" or name == "ParticleFilter"
            # lane nf-pa: the learning-rate schedules' parameters are plain attributes the old package let a caller
            # edit (bindings/mojolearn/_training_impl.py class _Schedule :893, read again at each lr_at through
            # `_lr_spec`); set_params is that edit on the C path (box run 0083, parity_a tail4 row 19). A schedule an
            # optimizer copied is refused above (`lent_to`)
            or name == "StepLR" or name == "ExponentialLR" or name == "OneCycleLR" or name == "ConstantLR"
            # (lane w720: ConstantWithWarmupLR is the old package's ConstantLR; its rename by lane w655 left it out)
            or name == "ConstantWithWarmupLR" or name == "WarmupLinearLR" or name == "WarmupCosineLR"
            # lane w800: PyTorch's later schedules, whose settings are plain attributes too (`scheduler.factor = 0.5`):
            # refused before as classes the old package never had. The compositions have no public setting in PyTorch
            or name == "MultiStepLR" or name == "CosineAnnealingLR" or name == "CosineAnnealingWarmRestarts"
            or name == "ReduceLROnPlateau" or name == "LinearLR" or name == "PolynomialLR" or name == "CyclicLR"):
        # lane AUDIT-W2-CORE (SN2 as Python has it, class by class): only these specification classes HAVE set_params in
        # the old package (bindings/mojolearn/statespace.py ParamsMixin; _seqmc_pf.py class _Model :25 and
        # ParticleFilter :302). Every other one has none and Python raises AttributeError: the SHT plans (fft.py),
        # RandomStream / Sobol / Halton (randstreams.py), the bayes models and samplers (bayes.py,
        # _bayes_usermodel.py), the mixed-model families and covariance structures (mixedmodels.py), the copulas
        # (mcrisk.py _Copula: CheckMixin only), MonteCarloMethod / PermutationMethod (_stats.py), ParameterGrid /
        # ParameterSampler (model_selection.py) and make_scorer's _Scorer
        return String("")
    var shown = String("_Scorer") if record.name == "make_scorer" else record.name.copy()
    return "AttributeError: '" + shown + "' object has no attribute 'set_params'"


def _new_named_checked(index: Int, e: SchemaEstimator, keys: List[String], values: List[SchemaValue],
                       loads: Bool = False) raises -> MemberNamed:
    """`member_host_new_named` after its refusals (and the GBDT names): the construct stage, the words, the route, NEW
    (moved unchanged; lane M-GBDT S-B: no self-recursion, AGENTS.md part 6)."""
    schema_check_on(e, keys, values, SCHEMA_STAGE_CONSTRUCT, True)
    # lend=True (lane LENT, core/member_lent.mojo): a LENT view of a family whose member reads lent words is packed as
    # its address (the member reads the caller's memory); every other value packs as before
    var packed = schema_words_staged_on(e, keys, values, lend=True)
    # the route of THIS estimator's kind, resolved once here and kept with the state by the caller (the C library's
    # state table, the Mojo API's `Member.plan`): no later call resolves it again
    var plan = member_route(e.family, e.kind, packed.device, MEMBER_ROUTE_MODE_DEFAULT, -1)
    # the NEW words the member reads from its image (spec C20), once, before NEW: they may grow the words, so the
    # address is taken after
    member_route_words(e.family, e.kind, plan, packed.words)
    var words = List[Float64]()
    swap(words, packed.words)  # moved, not copied (lane P3-W1: the shared tail below reads them)
    return _new_made(index, e, keys, values, plan^, words^, packed, loads)


def member_host_new_admitted(index: Int, keys: List[String], values: List[SchemaValue],
                             var plan: MemberPlan) raises -> MemberNamed:
    """A META state of schema estimator `index` (family ENSEMBLE) from its ADMITTED plan (ABI 9, lane P3-W1; lane
    E0's wiring W-3, docs/plans/C_LIBRARY_PASS3_SPEC.md 3.5): `plan` is core/meta_admit.mojo `meta_admit_plan`'s, its
    six NEW words in `plan.params` (kind, plan store handle, flag, folds, worker bound, serving), which NEW reads and
    the record keeps as its words (core/meta_admit.mojo `meta_nested_of_state` clones a nested META from them). The
    CALLER refused what `member_host_named_refusal` refuses and ran the construct stage before the admission (the C
    library's `mojolearn_estimator_new_with_handles`: the reader checks the nested values, then the kind's admission
    clones them); the rest is `member_host_new_named`'s one tail. Once per META construction; the caller releases
    the plan store entry (`meta_admit_release`) when this raises."""
    ref e = schema_estimator_ref(index)[]  # read in place (lane LOOP-SPINE)
    var packed = schema_words_staged_on(e, keys, values)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        # w49-native (job 0104 parity_a device row 2): a META's admission routes with the default device
        # (ensemble/meta_admit.mojo `meta_admit_plan`), so its own device word was never asked of this column and
        # GridSearchCV(device='gpu') was made on the CPU column. The words every other construction gets from
        # `member_route` (DEVICE_GPU_ABSENT_TEXT); the GPU column keeps serving device='cpu' (the search's host folds,
        # model_selection/meta_admit_search.mojo). One compare, once per META construction; the caller releases the plan
        var refusal = member_route_device_refusal(packed.device)
        if refusal.byte_length() > 0:
            raise Error(refusal^)
    var words = plan.params.copy()  # the six admitted words: what NEW reads (never the schema's packed words)
    return _new_made(index, e, keys, values, plan^, words^, packed)


# TOMBSTONE: `_optim_device_word` (old-python-core r2 F13: an optimizer's explicit device word kept in its slot and
# compared with its lr_schedule's device; not an experiment) deleted 2026-12-23 by lane w662 (task O) with the option
# and its seam (core/seam_nn_optim.mojo); code recoverable at 39dcd3ae75 (docs/TOMBSTONES.md "The optimizers'
# lr_schedule option").


def _new_made(index: Int, e: SchemaEstimator, keys: List[String], values: List[SchemaValue], var plan: MemberPlan,
              var words: List[Float64], packed: SchemaPacked, loads: Bool = False) raises -> MemberNamed:
    """The one tail of a construction by name (`member_host_new_named`, `member_host_new_admitted`; lane P3-W1 split
    it out unchanged): the aux copy, NEW with `words`, the mask, the record. Once per construction."""
    var call = MemberCall(plan.route)
    call.params = Int(words.unsafe_ptr())
    call.param_count = len(words)
    if loads and (e.family == MEMBER_FAMILY_NN_LAYER or e.family == MEMBER_FAMILY_CROSS_VENDOR):
        # lane w714: the file's blocks replace the layer's draws (one Bool test otherwise); lane w776: a Worker's saved
        # parts bring the trainer it owns
        call.flags = MEMBER_NEW_LOADED
    # an ARRAY lent to the member as an auxiliary buffer (spec C5, C_LIBRARY_PASS3_SPEC.md 2.5; lane R1 READER-3: was
    # refused here): the state's OWN float32 copy, made once now, which every fit lends (`_aux_lend`); none: nothing
    var aux = List[Float32]()
    var aux_parts = List[Int]()
    if len(packed.aux) > 0:
        if not e.aux_lent:
            # (no class: the generator refuses a schema with an array parameter of this form and no "aux_lent", which says
            # that the member reads the MEMBER_SEEDS_LENT words of this layout)
            raise Error("mojolearn: internal error (please report it): " + e.name + "'s member reads no array parameter")
        _aux_copy(packed, aux, aux_parts)
        # lane AUDIT-P3-N-FCST (SHARED NEED C): the aux arrays are lent to NEW too, in the view every fit gets, for a
        # member whose Python door checks them at construction (STL's endog n < 1, VAR's neqs); only aux_lent estimators
        # reach here. Borrowed by pointer: `aux` lives past the NEW call below (it is swapped into the record after)
        _aux_view(aux, aux_parts, e.role, e.aux_eval_x, call)
    # lm1b W-NEW (wired by lane integ2): an LM_CAUSAL constructor reads its finals at NEW (the C59 delivery: CausalLM,
    # HFConfig, models.Tokenizer(tokens, merges) as BYTES, CausalLMState): read once here. One compare otherwise
    var new_read = SchemaGiven()
    if e.family == MEMBER_FAMILY_LM_CAUSAL:
        new_read = schema_given(e, keys, values)
        call.values = Int(new_read.finals.unsafe_ptr())
        call.value_count = len(new_read.finals)
    _ = member_call(plan.member, MEMBER_OP_NEW, call)
    _ = len(new_read.finals)  # read by NEW through call.values: alive past it
    call.values = 0
    call.value_count = 0
    _ = len(words)  # the words are read by NEW through the address above: keep them alive past it
    # (lane w662: `_optim_device_word`, an optimizer's device word kept to refuse an lr_schedule of another device, is
    # removed with the option: a schedule holds its optimizer and has no device)
    var record: MemberSchemaRecord
    if e.constructs >= 0:
        # C56, A NAMED CONSTRUCTOR (lane wire-core2: nn2a W5 UNet / LanguageModel / Sequential.load,
        # lack-b3 W-NM NonlinearMixedEffects.from_nmtran): its own params were read and packed above (its hook wrote
        # the NEW words the member reads); the state IS the constructed class's (same family and kind, GEN checks):
        # its record is that class's as a construction with no values builds it (`member_host_adopt`'s form), so its
        # methods, attributes and name ("Sequential") resolve through the constructed entry; the packed words are kept.
        # One compare for every other construction
        ref made_e = schema_estimator_ref(e.constructs)[]
        var no_keys = List[String]()
        var no_values = List[SchemaValue]()
        var made_packed = schema_words_staged_on(made_e, no_keys, no_values)
        record = _made_record(e.constructs, made_e, no_keys, no_values, plan, call.state, words, made_packed)
        # (lane w662: the schedules' from_config, whose cfg['device'] went into the record here, is removed)
        _made_values(e, made_e, keys, values, plan, call.state, record)
    else:
        record = _made_record(index, e, keys, values, plan, call.state, words, packed)
    if e.family == MEMBER_FAMILY_EXPLAIN and e.name == "ImportedTreeModel":
        _imported_labels(plan, call.state, record)  # one compare for every other construction
        _imported_source(plan, call.state, record)
    swap(record.aux, aux)  # the lent words (lane R1 READER-3): moved in, no copy
    swap(record.aux_parts, aux_parts)
    return MemberNamed(plan^, call.state, record^)


def _made_values(e: SchemaEstimator, made_e: SchemaEstimator, keys: List[String], values: List[SchemaValue],
                 plan: MemberPlan, state: Int, mut record: MemberSchemaRecord) raises:
    """A NAMED CONSTRUCTOR's state answers get_params, and is made again by name (its state blob, pickle, clone), as
    the constructed class (lane w6-core, wave5 python: Embedding.from_pretrained's state was made again without
    num_embeddings, "Embedding.__init__() missing 1 required positional argument"):
      1. the constructor's own device word (LanguageModel(config, device='cpu') makes a Sequential on that device):
         kept as the made state's device, so its get_params answers it and its state blob carries it (as before);
      2. every REQUIRED parameter of the constructed class still absent that the made state answers as a scalar
         attribute of the same name (Embedding's num_embeddings and embedding_dim, from the table), as an int.
    The table itself is the state's fitted block, carried by the state blob's walk. Other same-named constructor values
    are not copied (a constructor's value may differ in meaning from the class's). Once per such construction: a scan of
    the few named values and parameters, and one scalar read per filled parameter."""
    for k in range(len(keys)):  # small-loop(the named constructor's named values)
        if (keys[k] == "device" and values[k].kind == SCHEMA_VALUE_TEXT
                and schema_param_index(made_e, String("device")) >= 0):
            record.keys.append(String("device"))
            record.values.append(values[k].copy())
            break
    # 1a (audit post091a, 2026-12-17). GradientBoosting.from_text's `loss_function` packs no word of its own (its text
    # hook, gbdt/gbdt_schema.mojo `gbdt_text_model_hook`, packs the admitted loss into the kind-6 words the booster
    # reads), so 1b below never carried it: the made GradientBoosting answered get_params() with the default 'RMSE',
    # and its save wrote loss 'RMSE' for a Logloss or MultiClass model (gbdt/archive_member_gbdt.mojo `_loss_text`
    # reads the record), whose load_model then refused predict_proba. The hook admitted the text as one of the class's
    # losses, so it is the constructed class's own `loss_function`. One name compare for every other named constructor.
    # A model text carries no feature importances: feature_importances_ is absent (AttributeError, as the deleted
    # HostGBDT refused it, and as a loaded file without them is), never an empty array; a later fit clears the mark.
    if e.name == "GradientBoosting.from_text":
        for k in range(len(keys)):  # small-loop(the named constructor's named values)
            if keys[k] == "loss_function" and values[k].kind == SCHEMA_VALUE_TEXT:
                record.keys.append(String("loss_function"))
                record.values.append(values[k].copy())
                break
        record.absent_attributes.append(String("feature_importances_"))
    # 1b. a constructor value that packs THE SAME NEW WORDS as a parameter of the constructed class (same pack form and
    # word: the member reads them as that parameter) is that parameter, under its name: from_pretrained's `embeddings`
    # (matrix words 6) is Embedding's `weight`, its padding_idx and plan Embedding's own
    for k in range(len(keys)):  # small-loop(the named constructor's named values)
        if values[k].kind == SCHEMA_VALUE_NONE:
            continue
        var at = schema_param_index(e, keys[k])
        if at < 0 or e.params[at].index < 0 or e.params[at].pack == 0:  # 0: SCHEMA_PACK_NONE (packs no word)
            continue
        for j in range(len(made_e.params)):  # small-loop(the constructed class's parameters)
            ref p = made_e.params[j]
            if p.pack != e.params[at].pack or p.index != e.params[at].index:
                continue
            var seen = False
            for q in range(len(record.keys)):  # small-loop(the made record's few keys)
                seen = seen or record.keys[q] == p.name
            if not seen:
                record.keys.append(p.name.copy())
                record.values.append(values[k].copy())
            break
    for j in range(len(made_e.params)):  # small-loop(the constructed class's parameters)
        ref p = made_e.params[j]
        if not p.required:
            continue
        var seen = False
        for q in range(len(record.keys)):  # small-loop(the made record's few keys)
            seen = seen or record.keys[q] == p.name
        if seen:
            continue
        for a in range(len(made_e.attributes)):  # small-loop(the constructed class's attributes)
            if made_e.attributes[a].name != p.name:
                continue
            var r: SchemaAttributeRead
            try:
                r = schema_attribute_read(plan, record, state, made_e, a)
            except:
                # a state that answers no such attribute yet (made unfitted): the parameter stays absent, as before
                # this lane; its construction again by name refuses in Python's words
                break
            var number = Int64(0)
            if r.held:
                number = r.value
            elif r.rows * max(r.cols, 1) == 1 and r.data == 0 and len(r.owned) == 1 and (
                    r.dtype == MEMBER_I64 or r.dtype == MEMBER_F64):
                # lane w24-audit, THE ROOT CAUSE of C5 (wave23 w23-python): an attribute declared with "as" (Embedding's
                # num_embeddings / embedding_dim: "as": "I64" over a SCALARS float64 word) is answered in words the read
                # OWNS (core/member_schema_run.mojo `_converted`: data 0, the word in `owned`); this read looked at
                # `data` only, so every such attribute answered nothing and the parameter stayed absent
                if r.dtype == MEMBER_I64:
                    number = bitcast[DType.int64](r.owned[0])
                else:
                    number = Int64(Int(bitcast[DType.float64](r.owned[0])))
            elif r.rows * max(r.cols, 1) == 1 and r.data != 0 and r.dtype == MEMBER_F64:
                number = Int64(Int(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=r.data)[unsafe_offset=0]))
            elif r.rows * max(r.cols, 1) == 1 and r.data != 0 and r.dtype == MEMBER_I64:
                number = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=r.data)[unsafe_offset=0]
            else:
                break  # not one number: left absent (its construction by name refuses in Python's words)
            record.keys.append(p.name.copy())
            record.values.append(SchemaValue(SCHEMA_VALUE_INT, Float64(Int(number)), number, String("")))
            break
    # lane w24-audit: step 3 `_made_table_extents` (lane w22-core: a required pair guessed from a 2-D table value's
    # rows and columns) is deleted; it papered over step 2 above not reading an owned-word attribute (`_converted`'s
    # "as" form). Recoverable at 07bda1f3c7.


def _imported_source(plan: MemberPlan, state: Int, mut record: MemberSchemaRecord) raises:
    """The text an ImportedTreeModel read from its `model_file`, kept beside the path in the record's value (its `keys`,
    where xtrees/import_schema.mojo `import_source_hook` reads it), so whatever makes the model again from the record's
    values (clone, set_params, an explainer's or a conformal class's copy, a save) has the model and never reads the
    path again. A value that already carries its text (a load, a clone) and a model_str are left as they are. Once per
    construction from a path: one export and one copy of the text."""
    for k in range(len(record.keys)):  # small-loop(its few named values)
        if record.keys[k] != "model_file" or record.values[k].kind != SCHEMA_VALUE_TEXT or len(record.values[k].keys) > 0:
            continue
        var ask = MemberCall(plan.route, state)
        ask.block = SETTINGS_IMPORT_SOURCE_BLOCK
        _ = member_call(plan.member, MEMBER_OP_EXPORT, ask)
        if not ask.dst.dense_host(MEMBER_U8) or ask.dst.cols < 1:
            raise Error("RuntimeError: mojolearn core: ImportedTreeModel holds no text of its model_file")
        var span = Span(unsafe_ptr=Pointer[UInt8, ImmUntrackedOrigin](unsafe_from_address=ask.dst.data),
                        length=ask.dst.rows * ask.dst.cols)
        record.values[k].keys.append(String(from_utf8=span))


def _imported_labels(plan: MemberPlan, state: Int, mut record: MemberSchemaRecord) raises:
    """core-owed-b (2026-12-11; core/schema/explain.json classes_): an ImportedTreeModel's classes_ is label-typed as a
    native classifier's: the model's OWN labels (xtrees/import_member.mojo IMPORT_BLOCK_CLASSES, MEMBER_BLOCK_FAMILY + 4,
    read by name: int64 words, or NUL-ended UTF-8 values as a U8 row once the import carries text labels) kept on the
    record as its labels, so classes_ answers them in their type through the one labels reader. A regressor objective
    answers no such block (the member's AttributeError): no labels, and classes_ stays absent. Once per construction
    (NEW read the model); one export and one copy of the few classes."""
    var ask = MemberCall(plan.route, state)
    ask.block = MEMBER_BLOCK_FAMILY + 4
    ask.flags = 0  # by name
    try:
        _ = member_call(plan.member, MEMBER_OP_EXPORT, ask)
    except error:
        # a regressor objective (no classes_: the member's AttributeError), as the door popped it; core-owed-d: any
        # other refusal is raised, never read as "no labels"
        var said = String(error)
        if said.startswith("AttributeError"):
            return
        raise error^
    var n = ask.dst.rows * ask.dst.cols
    if n <= 0:
        return  # no classes answered: no labels kept (classes_ stays the member's)
    if ask.dst.dtype == MEMBER_I64 or ask.dst.dtype == MEMBER_F64:
        # (float64: number labels of which one is not an integer)
        var src = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=ask.dst.data)
        var words = List[UInt64](capacity=n)
        for c in range(n):  # small-loop(the model's classes, once per construction)
            words.append(src[unsafe_offset=c])
        record.keep_labels(MemberLabels(ask.dst.dtype, words^))
    elif ask.dst.dtype == MEMBER_U8:
        # text labels: NUL-ended values back to back, in the model's class order
        var src8 = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=ask.dst.data)
        var offsets = List[UInt64]()
        var text = List[UInt8](capacity=n)
        var start = True
        for b in range(n):  # small-loop(the bytes of the model's class names, once per construction)
            if start:
                offsets.append(UInt64(len(text)))
            text.append(src8[unsafe_offset=b])
            start = src8[unsafe_offset=b] == 0
        if not start:
            text.append(UInt8(0))  # core-owed-d: the last value ends with its NUL even when the row's bytes did not
        record.keep_labels(MemberLabels(offsets^, text^))


def member_host_record_settings(mut record: MemberSchemaRecord, keys: List[String], values: List[SchemaValue]) raises:
    """A state made by a NAMED CONSTRUCTOR that reads its settings from a model file (C56: SCVI.load) takes the
    settings the file held as its record's named values (leftovers 2026-12-07, FOLLOWUPS nn-scvi D2): its digest's
    `~settings` words, get_params and a later fit's stage words are the saved model's, as the bytes form's load
    (`archive_load_state`) makes them; never the constructed class's defaults. The member's own state is untouched
    (NEW read the file). Packed once by the schema, as a construction by name packs them. Once per such load."""
    ref e = schema_estimator_ref(record.index)[]
    var packed = schema_words_staged_on(e, keys, values)
    record.keys = keys.copy()
    record.values = values.copy()
    record.fit_words = packed.fit_words.copy()
    record.fit_flags = packed.fit_flags
    record.call_words = packed.call_words.copy()
    record.y_labels = _fit_takes_labels(e, keys, values)
    record.precomputed = _precomputed(e, keys, values)


def member_host_adopt(index: Int, var plan: MemberPlan, state: Int) raises -> MemberNamed:
    """A state a MEMBER made itself (a "state" output, C55: `capture`'s Program, a decode session, a TensorInfo;
    interface version 13, lane wire-core) as a state of schema estimator `index`: no NEW (the member's state exists),
    its record built exactly as a construction by name with no values builds it (the defaults' words, the mask, the
    method tables: `_made_record`). `plan` is the calling state's plan with the new state's kind. A refusal (the mask
    read) frees the member's state. Once per state output.
    A GP KERNEL SPECIFICATION (clone_with_theta's answer) keeps the words of the kernel the member made, as `kernel_`'s
    state does: a nested kernel's value is its record's words (`member_host_nested`), so with the defaults' words a
    cloned kernel read as the default one inside a Sum or a regressor, and a Sum, which has no default operands, was
    refused (lane w771)."""
    ref e = schema_estimator_ref(index)[]
    var keys = List[String]()
    var values = List[SchemaValue]()
    var packed = SchemaPacked(List[Float64](), DEVICE_INSTALL)
    var words = List[Float64]()
    if plan.family == MEMBER_FAMILY_GP and e.role == SCHEMA_ESTIMATOR_SPEC:
        var lead = 0.0
        words = _exported_words(plan, state, MEMBER_BLOCK_FAMILY + 32,  # gaussian_process/gp_member.mojo _B_SPEC_WORDS
                                0, e.name, String("words"), lead)
    else:
        packed = schema_words_staged_on(e, keys, values)
        swap(words, packed.words)
    plan.kind = e.kind
    var record = _made_record(index, e, keys, values, plan, state, words, packed)
    return MemberNamed(plan^, state, record^)


def _tensor_bases(e: SchemaEstimator) -> List[String]:
    """The names X of the estimator's `X_tensor` methods (session-tensor forms, core/admission_words.mojo row 14): one
    suffix test per method, once per construction; empty for every estimator without one."""
    var bases = List[String]()
    for i in range(len(e.methods)):  # small-loop(the estimator's methods, once per construction)
        ref name = e.methods[i].name
        if name.endswith("_tensor") and name.byte_length() > 7:
            bases.append(String(name[byte=0:name.byte_length() - 7]))
    return bases^


def _has_call_form(method: SchemaMethod, tensor_bases: List[String], tree_params: Bool) -> Bool:
    """The method has a call form the C library decides before the member call (interface version 14; capi
    `_call_named_body`): a settings param (core-state row 31), block keywords or an input alias (core-params rows 26,
    27), a param that lifts param groups (row 12: its params scanned only for an estimator whose `tree_params` the
    generator left True), or a `<name>_tensor` sibling (core-admission row 14). Once per method per construction."""
    if method.settings_param >= 0 or len(method.block_items) > 0 or len(method.alias_names) > 0:
        return True
    for j in range(len(method.params) if tree_params else 0):  # small-loop(the method's parameters)
        if method.params[j].dict_lift.byte_length() > 0:
            return True
    if method.op == MEMBER_OP_FIT:
        return False
    for k in range(len(tensor_bases)):  # small-loop(the estimator's tensor forms: none to a few)
        if tensor_bases[k] == method.name:
            return True
    return False


def _made_record(index: Int, e: SchemaEstimator, keys: List[String], values: List[SchemaValue], plan: MemberPlan,
                 state: Int, words: List[Float64], packed: SchemaPacked) raises -> MemberSchemaRecord:
    """The record of a state of schema estimator `index` made from `keys` / `values` (the one tail of `_new_made`, and of
    `member_host_adopt`; lane wire-core split it out, unchanged): the mask (a refusal frees the state), the words, the
    stages' refusals, the method tables. Once per construction."""
    # what the state's later fits and calls read (core/member_schema_state.mojo), once per construction, for the
    # owner to keep beside the plan (lane CAPI-STATE: was put into a process-wide locked store)
    var call = MemberCall(plan.route, state)
    var record = MemberSchemaRecord()
    var reads = 0
    try:
        # the kind-exact capability mask, read once here (every later call read it again before); a refusal frees
        # the NEW state and raises the member's words
        record.mask = member_host_said(plan, call.state, reads)
        record.reads = reads
        record.door = host_door_ref()  # (core/host_door_words.mojo RESOLVED ONCE; nothing in the single library)
    except error:
        var free = MemberCall(plan.route, call.state)
        try:
            _ = member_call(plan.member, MEMBER_OP_FREE, free)
        except:
            pass  # best effort: the first refusal is raised
        raise error^
    record.index = index
    record.kind = e.kind
    record.name = e.name.copy()
    record.keys = keys.copy()  # the named values the fit stages read (was the C library's own named store)
    # lane LM2 (2) (c), applied by lane wire-core: a param marked "keep": false (`keep_value`) is not kept once packed
    # (its words are the state's; the byte LM's parameters array would otherwise live in the record for the state's
    # life, and be copied here): the record holds None for it, never a copy. One compare per param per construction
    var dropped = List[String]()
    # leftovers3 (audit-wire): the generator's precomputed flag skips the scan for an estimator with no such param
    for j in range(len(e.params) if e.drops_values else 0):  # small-loop(the estimator's parameters, once per construction)
        if not e.params[j].keep_value:
            dropped.append(e.params[j].name.copy())
    if len(dropped) == 0:
        record.values = values.copy()
    else:
        record.values = List[SchemaValue](capacity=len(values))
        for k in range(len(values)):  # small-loop(the given values, once per construction)
            var drop = False
            for d in range(len(dropped)):  # small-loop(the dropped params: one)
                if keys[k] == dropped[d]:
                    drop = True
            if drop and values[k].lent_data != 0:
                # lane wire-core2 (wire-core's doubt 1): a LENT value is a view of the caller's words (three words, the
                # caller keeps them alive for the state's life: core/member_lent.mojo), so the record keeps it: a
                # set_params / clone rebuild reads the same parameters, nothing big held or copied
                record.values.append(values[k].copy())
            elif drop and (values[k].kind == SCHEMA_VALUE_ARRAY or values[k].kind == SCHEMA_VALUE_NUMBERS) and (
                    len(values[k].numbers) > 0):
                # lane wire-core3 (wire-core2's left item): a COPIED array (the C entry's own copy) is kept ONCE, owned
                # by reference (`record.kept_arrays`), the record's value a view of it: set_params / clone rebuild from
                # the same words (`keep_arrays_of`) and a copy of the record adds a reference, never a second copy.
                # One copy of the array per construction (what the record held before keep:false: no more)
                var owned = ArcPointer(values[k].numbers.copy())
                var view = lent_view(Int(owned[].unsafe_ptr()), len(owned[]), values[k].cols)
                view.kind = values[k].kind
                record.values.append(view^)
                record.kept_arrays.append(owned^)
            elif drop:
                record.values.append(SchemaValue(SCHEMA_VALUE_NONE, 0.0, String("")))
            else:
                record.values.append(values[k].copy())
    # thin-core audit (MOJOLEARN_VALUE_UNTYPED): R's / MATLAB's marked doubles kept RESOLVED, so the save, get_params,
    # clone and set_params read the parameter's INT / FLOAT (one compare per value)
    untyped_resolve_given(e, record.keys, record.values)
    record.words = words.copy()
    record.fit_words = packed.fit_words.copy()
    record.fit_flags = packed.fit_flags
    record.call_words = packed.call_words.copy()
    record.y_labels = _fit_takes_labels(e, keys, values)
    record.precomputed = _precomputed(e, keys, values)
    if member_family_reads_splits(plan.family):
        # (lane w734: GraphicalLassoCV's cv splitter, the same copy)
        # (lane w550-a4: the LinearExt CV classes' cv splitter, the same copy) TargetEncoder's cv splitter, its spec copied now (lane parity-large-a round 2; once per construction or
        # set_params, a scan of the few named values; one family compare for every other state). Lane doors-meta P4:
        # the x_linear CV classes' cv splitter too (the same "cv" key, the same copy)
        seam_prep_target_cv_capture(record)
    record.role = e.role
    record.aux_eval_x = e.aux_eval_x  # UMAP's init array lent in eval_x (M-MANI SN3)
    record.forget_at = member_forget_point(e.name)  # decision (p): where a refit of this class forgets (once)
    if record.forget_at != MEMBER_FORGET_NEVER and _warm_start_given(keys, values):
        # lane w694: warm_start=True (the forests' warm start, lane w665): scikit-learn's BaseForest.fit keeps
        # estimators_ and refuses a smaller n_estimators before anything changes, so a refused warm refit keeps the
        # fit (it forgot it: member case w665.w665_rf_warm_start_fewer_refused, NotFittedError after the refusal).
        # Once per construction or set_params, a scan of the few named values; no fit pays for it
        record.forget_at = MEMBER_FORGET_NEVER
    if _has_stage(e, SCHEMA_STAGE_CALL) and _no_fit(e):
        # a state with no fit (a copula, a splitter, a Kalman filter: role spec / splitter) checks its CALL-stage
        # parameters ONCE here, as a fit would after it (spec C11): the refusal is kept and every call raises it
        # (`_apply`, `{method}` filled there), as the Python door converts them at each call; values change only by
        # set_params, which remakes the record (audit-p3-n-rand R1-7 = audit-p3-n-seqss SN3, which replace
        # audit-p3-n-split R1-7's per-call recheck)
        try:
            schema_check_given(e, schema_given(e, keys, values), SCHEMA_STAGE_CALL, True, SchemaAt())
        except error:
            record.call_refusal = String(error)
    elif _has_stage(e, SCHEMA_STAGE_UNFITTED_CALL):
        # the checks Python makes at a state's first non-fit call before any fit (VariogramModel's unfitted variogram /
        # covariance): its refusal is the call refusal until a fit replaces it (audit-p3-n-geo S-A)
        try:
            schema_check_given(e, schema_given(e, keys, values), SCHEMA_STAGE_UNFITTED_CALL, True, SchemaAt())
        except error:
            record.call_refusal = String(error)
    var tensor_bases = _tensor_bases(e)  # interface version 14: the session-tensor forms' names (row 14)
    for m in range(len(e.methods)):  # small-loop(the estimator's methods: its SCORE composition, its pending ones)
        ref method = e.methods[m]
        var unavailable = String("")
        if method.c_pending.byte_length() > 0:
            # a method the C path does not serve yet (spec C27): refused in its words by a call of its op and query
            # (a FIT method is told apart by its fit_output: fit / fit_predict / fit_transform)
            unavailable = method.c_pending.copy()
        elif method.available_when >= 0 and not schema_cond_holds(e, method.available_when, keys, values):
            # a method that exists only under a setting (C_LIBRARY_PASS3_SPEC.md 2.2 `available_when`: Local-
            # OutlierFactor's predict / decision_function only with novelty=True, its fit_predict only without; lane
            # R1 READER-3), decided ONCE here from the named values and refused by a call of it in Python's words
            # (lane w754: the class's name put in here: SVC's row, which NuSVC shares, writes `{estimator}`, and the
            # refusal read "This '{estimator}' has no attribute 'predict_proba'")
            unavailable = schema_class_named(method.available_text, e.name)
            if unavailable.byte_length() == 0:
                unavailable = ("AttributeError: '" + e.name + "' object has no attribute '" + method.name + "'")
        if unavailable.byte_length() > 0:
            record.pending_ops.append(method.op)
            record.pending_queries.append(method.fit_output if method.op == MEMBER_OP_FIT else method.query)
            record.pending_texts.append(unavailable^)
        elif method.op == MEMBER_OP_SCORE and method.query < 0:
            # lane w694: the estimator's `score` (query -1) decides the SCORE composition; a query of op SCORE
            # (error_norm, lane w520-s3a: MinCovDet's and EllipticEnvelope's, listed after score) never does: it set
            # SCHEMA_SCORE_MEMBER over EllipticEnvelope's accuracy, so its score(X, y) reached the member ("has no
            # score"). One more compare per method, once per state construction
            record.score = method.score
        if method.op == MEMBER_OP_FIT and (method.inputs & SCHEMA_INPUT_Y_RAW) != 0:
            record.y_raw = True  # y handed as given (audit-p3-m-xcl X3: Harmony's batch)
        if method.op == MEMBER_OP_FIT and method.fit_output == 0 and (method.inputs & SCHEMA_INPUT_NO_X) != 0:
            record.fit_no_x = True  # an X-less fit: no X shape admission when none is given (lane W2-CORE)
        if method.op == MEMBER_OP_FIT and method.fit_output >= 0:
            # lane audit-move-c: each fit_output's fit inputs (the first such method, as `member_present_y_role` picks
            # it), so a fit given y as held is routed by bit tests (core/member_state_ops.mojo `member_state_fit`)
            while len(record.fit_inputs) <= method.fit_output:  # small-loop(the op codes up to this fit_output)
                record.fit_inputs.append(-1)
            if record.fit_inputs[method.fit_output] < 0:
                record.fit_inputs[method.fit_output] = method.inputs
        elif method.op == MEMBER_OP_PARTIAL_FIT and record.partial_inputs < 0:
            record.partial_inputs = method.inputs  # lane audit-move-c: a partial step's y routed as the fit's
        if (method.inputs & SCHEMA_INPUT_NO_X) != 0 and method.op != MEMBER_OP_FIT:
            # a method without X (spec 2.6: sample, log_marginal_likelihood, a forecaster's predict(h)): its call
            # skips X's cast and admission (`member_host_call`)
            record.no_x_ops.append(method.op)
            record.no_x_queries.append(method.query)
        if method.output == SCHEMA_OUTPUT_RESULT:
            # data-sized outputs (spec 2.6): the call copies them into a RESULT (`member_host_call`); a FIT method's by
            # its fit_output (audit-p3-m-trees SN2: RandomTreesEmbedding.fit_transform, `member_host_fit_result`)
            record.result_ops.append(method.op)
            record.result_queries.append(method.fit_output if method.op == MEMBER_OP_FIT else method.query)
        if len(method.params) > 0 and method.op != MEMBER_OP_FIT and method.op != MEMBER_OP_PARTIAL_FIT:
            # a non-fit method with keywords: a call given none packs their defaults (audit-p3-m-gp S1)
            record.keyword_ops.append(method.op)
            record.keyword_queries.append(method.query)
        # interface version 13 (lane wire-core; C54, C55, C59): the admit methods, the methods with an array block and
        # the methods that make a new state, kept once here (a FIT method by its fit_output); nothing for a method
        # with none of them (three tests)
        var q = method.fit_output if method.op == MEMBER_OP_FIT else method.query
        if method.admit:
            record.admit_ops.append(method.op)
            record.admit_queries.append(q)
        if len(method.arrays) > 0 or method.arrays_named:
            # rt-cnn (C smoke cfcc7709c5 p3nn1b): a NAMED block with no declared arrays ("arrays": [], "named": true:
            # Session.load_weights' mapping, a state_dict load) takes an array block too; it was refused "takes no array
            # block" because only declared arrays registered the method
            record.array_ops.append(method.op)
            record.array_queries.append(q)
        if method.has_state_output():
            record.state_ops.append(method.op)
            record.state_queries.append(q)
        if _has_call_form(method, tensor_bases, e.tree_params):
            # interface version 14 (lane wire5-core): a method whose call the C library shapes first (a settings param,
            # block keywords, lifted param groups, an input alias, a session-tensor sibling); one length test per call
            # for every other state
            record.forms_ops.append(method.op)
            record.forms_queries.append(q)
        if method.ragged_x != 0 and method.ragged_x < 256 and method.op != MEMBER_OP_FIT:
            # (lane core8: a ragged X's word is its items' MEMBER_* dtype code, below 256; a LABEL SETS method's word,
            # core/member_call_forms.mojo RAGGED_LABEL_SETS, has no empty-list form: its empty y is the member's)
            # lane thin5-core (D4): a ragged method, so a call of it given no X and no array list is the EMPTY item
            # list (capi `_call_named_body`), with no method scan per call
            record.ragged_ops.append(method.op)
            record.ragged_queries.append(q)
            record.ragged_dtypes.append(method.ragged_x)
        if method.x_ids or (method.ragged_x == MEMBER_I64 and method.op != MEMBER_OP_FIT):
            # lane core10 (item 4): int64 ids as X, cast once by the core from float64 / float32 / int32 (capi calls);
            # lane w712: a ragged method's ids given joined (their lengths as y) too, one rule for both
            record.ids_ops.append(method.op)
            record.ids_queries.append(q)
        if method.per_output.byte_length() > 0:
            # lane core12 (last-py N1): a per-output output, answered as the LIST of its fields (capi admit calls)
            record.per_output_ops.append(method.op)
            record.per_output_queries.append(q)
            record.per_output_names.append(method.per_output.copy())
        # lane fix-round2b (fix-convc audit OWED): a FIELD-FORM method (the spherical transforms' "x_field_axes") is
        # presented as a RESULT (bit 60 of its word, `member_present_output_into`): its output dtype follows its
        # keywords (pairs=True: float32 pairs, not complex64) and its shape X's leading axes plus one field's extents,
        # which the keyword-free sizing entries (mojolearn_member_output_form[_x]) cannot answer; the RESULT call sizes
        # with the call's keywords and lays the answer out in X's terms (capi `_x_answer_result`)
        # (w10-python: a "keyword_sized" method, ImportedTreeModel.predict's pred_leaf, takes the same RESULT-for-keywords
        # bit; ImportedTreeModel.predict(pred_leaf=True) was handed a float32 rows x outputs dst and refused it)
        var field_form = method_x_field_axes(method.x_vector, False) > 0 or method.keyword_sized
        if (method.role == SCHEMA_ROLE_CLASS_CODES or method.shape_form != 0 or method.list_attribute >= 0
                or field_form) and record.present_word(method.op, q) < 0:
            # lane audit-move-a (audit-move-c item 5): the presented form of this method's output (role class codes,
            # shape form; the first method of each (op, query), as the sizing call's scan picked it), resolved once
            # here so core/member_present_entry.mojo reads one word per sizing call (SCHEMA_SHAPE_FORM_UNSET is 0)
            record.present_ops.append(method.op)
            record.present_queries.append(q)
            # lane runtime-decisions: a STAGES form carries its stage source in the same word (bits 16 .. 31 the fixed
            # count, bits 32 .. 47 the construction param's index + 1), so the sizing call reads no schema
            # lane adapters-thin (row 1): bits 48 .. 59 the LIST FORM's counts attribute index + 1 (0 none), so the sizing
            # call and the dst call find it in the same word (`member_host_list_attribute`)
            record.present_words.append((method.role + 1) | (method.shape_form << 8) | (method.stages_count << 16)
                                        | ((method.stages_param + 1) << 32) | ((method.list_attribute + 1) << 48)
                                        | ((1 if field_form else 0) << PRESENT_WORD_FIELD_SHIFT))
    if len(record.admit_ops) > 0 and len(record.admit_ops) == len(e.methods):
        # every method is an admit method (the neural session's 270): one compare per call, not a list scan
        record.admit_all = True
        record.admit_ops = List[Int]()
        record.admit_queries = List[Int]()
    return record^
