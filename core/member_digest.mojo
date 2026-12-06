# SPDX-License-Identifier: Apache-2.0
"""THE CORE'S FITTED DIGESTS (lane M-DIGEST, 2026-12-06): `member_digest_hex` (`digest_`) and
`member_training_digest_hex` (`training_digest_`) of a member state made by name, defined ONCE here from the
estimator's schema, served through the C library (`mojolearn_member_digest`, `mojolearn_member_training_digest`)
and the Mojo API (`Member.digest`, `Member.training_digest`), and through them every generated adapter.

Andrew, 2026-12-06: the digest is the core's. It is defined from the schema's fitted attributes and need not equal
the value the existing Python package's `digest_` gives today (bindings/fitted_digest_door.mojo); the Python
`digest_` switches to this one in the Python pass. Bits of a digest may change between versions; within one
version the same fit gives the same digest on the CPU column and on every GPU (nothing of the device, the vendor,
the route or the binary is hashed).

THE RULE (one for every estimator; no per-class tables). Hashed with core/fitted_digest.mojo `fitted_digest_hex`
(the format `mojolearn.digest.v1`):

  digest_            under the class name (the schema estimator's name), these members in this order:
                     1. every fitted attribute of the schema (`SchemaEstimator.attributes`) the state HAS, in name
                        order (byte order), less the training records (`_training_names`) and the run records
                        (`_run_names`); each by the reader every adapter reads it with (core/member_schema_run.mojo
                        `schema_attribute_read`: the same dtype, shape and bytes a C caller gets), a LIST attribute
                        item by item as `name[i]` (`schema_attribute_items` / `_item`);
                     2. the state's settings, as the core packed them at construction (so two models whose answers
                        are decided by a setting no fitted array carries, Normalizer(norm='l1') and norm='l2', never
                        share a digest): `~settings.words` (the NEW words, less the words the run fills: the mode word
                        and the route words), `~settings.fit_options`, `~settings.call_options` (C21 / C22 option
                        words), `~settings.aux` (the lent array parameters, spec 2.5), each present when not empty.
  training_digest_   under the class name followed by "#training" (a class name has no "#", so the two digests of one
                     model never coincide): the fitted attributes of the schema whose names are training records
                     (`_training_names`) the state has, in name order. A state with none hashes no member.

A state HAS an attribute when the schema serves it (not SCHEMA_ATTR_PENDING: an attribute served later joins the
digest, bits change) and its read does not answer AttributeError (the attribute does not exist for this fit:
a `when_word` value, classes_ of a fit on class codes, a fitted-shape entry an import forgot). Any other refusal of a
read (a failed fit, a stored dtype the schema does not say) refuses the digest in that read's words: never a digest
that silently skips a field it should hold.

THE NAMES (the meaning of `bindings/mojolearn/_digest_fields.py` TRAINING and NOT_STATE, which the existing Python
`digest_` uses; written here once for the core, plus the member schemas' own training records that list lacks:
elbo_, sweeps_, test_loss_curve_, validation_loss_, reconstruction_error_, and the run records numeric_mode_ /
numerical_profile_): a TRAINING name records how the model was trained (counters, losses, histories, convergence,
optimizer state); a RUN name records how a call ran (whether the input was copied, the fit loop's time, the route's
round count). Neither decides an answer, so `digest_` hashes neither; `training_digest_` hashes the first.

REFUSED IN WORDS, never another digest: a state of a FAST library (fast promises no identical bits); a state not
made by name (no schema estimator, `MEMBER_DIGEST_REFUSED`); an unfitted state, by its export, in the member's words.
A fit on TEXT labels has a digest now (classes_ is hashed as its UTF-8 values, dtype word "utf-8").

Replaces the per-estimator digest members (spec C45, lane CAPI-STATE: the schema's "digest" tables that copied
Python's save-schema members for 12 of the served estimators and refused the other 133). Python's digest_, its doors
and everything `python -m mojolearn verify` records are unchanged: nothing under bindings/ imports this file.

Cost: once per digest read; never on a fit or a call. One export per attribute (the views are the state's own
words, hashed in place: no copy of a fitted array), one small copy of a converted attribute (as / negate / labels),
the settings words copied once (a few hundred bytes). The member walk is serial by nature (tens of attributes); the
hash is split over the host's cores inside `fitted_digest_hex`.
"""
from std.memory import bitcast
from core.member_abi import (
    MemberCall, MemberPlan, member_call, MEMBER_OP_EXPORT, MEMBER_BLOCK_BY_INDEX, MEMBER_F32,
    MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8,
)
from core.fitted_digest import fitted_digest_hex
from core.native_archive_write import NativeArchiveMember, archive_owned, archive_uint
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import SchemaEstimator, SCHEMA_ATTR_PENDING, SCHEMA_ATTR_LIST
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_run import (
    schema_attribute_read, schema_attribute_items, schema_attribute_item, SchemaAttributeRead,
)

#: The words every C digest refusal of an estimator carries after its name (tools/ops/gen_member_schema.py reads
#: this one-line constant; capi/tests/capi_smoke.c DIGEST_REFUSED_WORDS).
comptime MEMBER_DIGEST_REFUSED: StaticString = " has no digest_ through the C library yet"

comptime _ANSWER = 0     # hashed by digest_
comptime _TRAINING = 1   # hashed by training_digest_
comptime _RUN = 2        # hashed by neither


def _training_names() -> String:
    """Training records: `training_digest_` hashes them, `digest_` never does. Each name between two "|". Built once
    per digest read (`_name_order`)."""
    return (String("|n_iter_|t_|n_steps_|n_batch_iter_|epochs_run_|best_epoch_|best_iteration_|num_batches_tracked_")
        + "|iterations_|n_evaluations_|score_|log_likelihood_|log_likelihood_null_|AIC_|BIC_|AIC_partial_"
        + "|concordance_index_|loss_|loss_curve_|losses_|validation_loss_curve_|validation_scores_|best_loss_"
        + "|best_validation_score_|training_loss_|error_|reconstruction_err_|objective_|dual_gap_|kl_divergence_"
        + "|stress_|lower_bound_|converged_|stopped_early_|retcode_|info_|sse_|criterion_"
        + "|log_marginal_likelihood_value_|validation_curve_|n_epochs_|history_|optimizer_m_|optimizer_v_"
        + "|optimizer_runs_|optimizer_w_|cv_results_|best_score_|scores_|coefs_paths_|mse_path_"
        + "|elbo_|sweeps_|test_loss_curve_|validation_loss_|reconstruction_error_|")


def _run_names() -> String:
    """Run records: how a call ran, not what the model answers; neither digest hashes them. Built once per digest
    read (`_name_order`)."""
    return (String("|input_copied_|fortran_copied_|last_shards_|used_query_tile_|n_candidate_distances_")
        + "|grad_weight_|grad_bias_|grad_weight_r_|scorer_|fit_loop_|h_last_|k_last_|v_last_|theta_last_"
        + "|n_boruvka_rounds_|numeric_mode_|numerical_profile_|")


def _refused(est: String, why: String) -> Error:
    return Error("AttributeError: " + est + String(MEMBER_DIGEST_REFUSED) + ": " + why)


def _class_of(name: String, training: String, run: String) -> Int:
    """_ANSWER, _TRAINING or _RUN for the attribute named `name` (one search of each short name text)."""
    var bounded = "|" + name + "|"
    if run.find(bounded) >= 0:
        return _RUN
    if training.find(bounded) >= 0:
        return _TRAINING
    return _ANSWER


def _dtype_word(dtype: Int) raises -> String:
    """The format's dtype word of a member dtype (the archive writer's words, core/native_archive_write.mojo)."""
    if dtype == MEMBER_F32:
        return String("<f4")
    if dtype == MEMBER_F64:
        return String("<f8")
    if dtype == MEMBER_I32:
        return String("<i4")
    if dtype == MEMBER_I64:
        return String("<i8")
    if dtype == MEMBER_U8:
        return String("|u1")
    raise Error("RuntimeError: mojolearn core: a fitted value of dtype " + String(dtype) + " has no digest word")


def _layout(rank: Int, rows: Int, cols: Int, stride: Int, width: Int, name: String,
            est: String) raises -> List[List[Int]]:
    """[shape, byte strides] of a rows x cols read (row stride `stride` elements) as the attribute's rank says:
    0 a scalar (shape []), 1 a vector ([n]: one row, one column, or a dense block flattened), else [rows, cols]."""
    var shape = List[Int]()
    var strides = List[Int]()
    if rank == 0 and rows * cols == 1:
        pass
    elif rank == 1 or rank == 0:
        if rows <= 1:
            shape.append(cols if rows == 1 else 0)
            strides.append(width)
        elif cols == 1:
            shape.append(rows)
            strides.append(stride * width)
        elif stride == cols:
            shape.append(rows * cols)
            strides.append(width)
        else:
            raise Error("RuntimeError: mojolearn core: " + est + "." + name + " is a vector read as a strided "
                + String(rows) + " x " + String(cols) + " view")
    else:
        shape.append(rows)
        shape.append(cols)
        strides.append(stride * width)
        strides.append(width)
    var both = List[List[Int]]()
    both.append(shape^)
    both.append(strides^)
    return both^


def _member(name: String, rank: Int, attr: SchemaAttributeRead, est: String) raises -> NativeArchiveMember:
    """A digest member of an attribute read: a view of the state's words in place (no copy), or the words the read
    holds (a fitted-shape int64, a converted or label vector, a TEXT value) copied into the member."""
    if attr.held:
        var bytes = List[UInt8]()
        archive_uint(bytes, bitcast[DType.uint64](attr.value), 8)
        return NativeArchiveMember(name.copy(), String("<i8"), List[Int](), List[Int](), 0, 8, 8, bytes^)
    var width = attr.element_bytes()
    var n = attr.rows * attr.cols
    if attr.text:
        # NUL-ended UTF-8 values (classes_ of a TEXT fit, Theta's model_): their bytes, one vector
        var text = List[UInt8](length=n, fill=0)
        var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(attr.owned.unsafe_ptr()))
        for b in range(n):  # small-loop(the bytes of one text attribute, once per digest)
            text[b] = src[b]
        return archive_owned(name, String("utf-8"), List[Int](length=1, fill=n), 1, text^)
    if len(attr.owned) > 0 or attr.data == 0:
        # dense row-major words the read owns (`owned`)
        var bytes = List[UInt8](length=n * width, fill=0)
        if n > 0:
            var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(attr.owned.unsafe_ptr()))
            for b in range(n * width):  # small-loop(the bytes of one small converted attribute, once per digest)
                bytes[b] = src[b]
        var dense = _layout(rank, attr.rows, attr.cols, attr.cols, width, name, est)
        return NativeArchiveMember(name.copy(), _dtype_word(attr.dtype), dense[0].copy(), dense[1].copy(), 0,
                                   n * width, width, bytes^)
    var view = _layout(rank, attr.rows, attr.cols, attr.stride, width, name, est)
    return NativeArchiveMember(name.copy(), _dtype_word(attr.dtype), view[0].copy(), view[1].copy(), attr.data,
                               n * width, width, List[UInt8]())


def _f64_member(name: String, words: List[Float64]) -> NativeArchiveMember:
    var bytes = List[UInt8]()
    for k in range(len(words)):  # small-loop(the settings words of one state, once per digest)
        archive_uint(bytes, bitcast[DType.uint64](words[k]), 8)
    return archive_owned(name, String("<f8"), List[Int](length=1, fill=len(words)), 8, bytes^)


def _settings(e: SchemaEstimator, record: MemberSchemaRecord, mut members: List[NativeArchiveMember]):
    """Rule 2 (module note): the state's packed settings, less the words the run fills (the mode word, the route
    words: an image handle or a column's word, never a setting)."""
    var words = List[Float64]()
    for k in range(len(record.words)):  # small-loop(the NEW words of one state, once per digest)
        var filled = k == e.mode_word
        for r in range(len(e.route_words)):  # small-loop(the estimator's route words: none to six)
            if e.route_words[r] == k:
                filled = True
        if not filled:
            words.append(record.words[k])
    if len(words) > 0:
        members.append(_f64_member(String("~settings.words"), words))
    if len(record.fit_words) > 0:
        members.append(_f64_member(String("~settings.fit_options"), record.fit_words))
    if len(record.call_words) > 0:
        members.append(_f64_member(String("~settings.call_options"), record.call_words))
    if len(record.aux) > 0:
        var bytes = List[UInt8]()
        for k in range(len(record.aux)):  # small-loop(the lent array parameters' words, once per digest)
            archive_uint(bytes, bitcast[DType.uint32](record.aux[k]).cast[DType.uint64](), 4)
        members.append(archive_owned(String("~settings.aux"), String("<f4"), List[Int](length=1, fill=len(record.aux)),
                                     4, bytes^))


def _name_order(e: SchemaEstimator, wanted: Int) -> List[Int]:
    """The indexes of `e.attributes` of class `wanted` that the schema serves, in name order (insertion sort: tens of
    names, once per digest)."""
    var order = List[Int]()
    var training = _training_names()
    var run = _run_names()
    for i in range(len(e.attributes)):  # small-loop(the estimator's attributes, once per digest)
        ref a = e.attributes[i]
        if a.source == SCHEMA_ATTR_PENDING or _class_of(a.name, training, run) != wanted:
            continue
        var at = len(order)
        order.append(i)
        while at > 0 and e.attributes[i].name < e.attributes[order[at - 1]].name:  # small-loop(one insertion)
            order[at] = order[at - 1]
            at -= 1
        order[at] = i
    return order^


def _absent(error: Error) -> Bool:
    """The read answered AttributeError: the attribute does not exist for this fit (module note)."""
    return String(error).startswith("AttributeError:")


def _attributes(plan: MemberPlan, record: MemberSchemaRecord, state: Int, e: SchemaEstimator, wanted: Int,
                mut members: List[NativeArchiveMember]) raises:
    """Rule 1 (module note): the attributes of class `wanted` the state has, in name order, a list item by item."""
    var order = _name_order(e, wanted)
    for k in range(len(order)):  # driver-loop: over the estimator's fitted attributes (tens), in name order
        var which = order[k]
        ref a = e.attributes[which]
        if a.source == SCHEMA_ATTR_LIST:
            var items = 0
            try:
                items = schema_attribute_items(plan, record, state, e, which)
            except error:
                if _absent(error):
                    continue
                raise error^
            for i in range(items):  # driver-loop: over one list attribute's items (per layer / feature)
                var item = schema_attribute_item(plan, record, state, e, which, i)
                members.append(_member(a.name + "[" + String(i) + "]", 2, item, e.name))
            continue
        var attr = SchemaAttributeRead(0)
        try:
            attr = schema_attribute_read(plan, record, state, e, which)
        except error:
            if _absent(error):
                continue
            raise error^
        members.append(_member(a.name, a.rank, attr, e.name))


def _admit(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises:
    """The refusals every digest read makes first (module note): fast, not made by name, unfitted."""
    if plan.route.mode == 0:
        # digest_'s own words for a fast model (bindings/fitted_digest_door.mojo; lane AUDIT-CAPIDEV)
        raise Error("AttributeError: digest_ exists in identical mode only: fast mode promises no identical bits, "
            + "so a fast model has no digest")
    if not record.named():
        raise _refused(record.name, "a state made by mojolearn_member_new has no schema estimator, whose fitted "
            + "attributes the digest hashes; make it with mojolearn_estimator_new_named")
    # an unfitted state: refused by its export, in the member's words
    var probe = MemberCall(plan.route, state)
    probe.block = 0
    probe.flags = MEMBER_BLOCK_BY_INDEX
    _ = member_call(plan.member, MEMBER_OP_EXPORT, probe)


def member_digest_hex(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> String:
    """`digest_`: 64 lowercase hex digits over the fitted attributes that decide the state's answers and its packed
    settings (module note), or refused in words."""
    _admit(plan, record, state)
    ref e = schema_estimator_ref(record.index)[]  # read in place (lane LOOP-SPINE)
    var members = List[NativeArchiveMember]()
    _attributes(plan, record, state, e, _ANSWER, members)
    _settings(e, record, members)
    # the views read the state's own words, which no call changes before the hash (one call, the caller's state)
    var digest = fitted_digest_hex(e.name, members)
    return digest^


def member_training_digest_hex(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> String:
    """`training_digest_`: 64 lowercase hex digits over the fitted attributes that record how the state was trained
    (module note), under "<class>#training", or refused in words."""
    _admit(plan, record, state)
    ref e = schema_estimator_ref(record.index)[]
    var members = List[NativeArchiveMember]()
    _attributes(plan, record, state, e, _TRAINING, members)
    var digest = fitted_digest_hex(e.name + "#training", members)
    return digest^
