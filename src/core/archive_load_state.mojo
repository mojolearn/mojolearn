# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ONE TAIL OF EVERY MODEL-FILE LOAD (lane P3-S1 SAVE-LOAD, 2026-12-06; moved here by lane w55-layers, 2026-12-13):
`archive_load_state(load, device)` makes the state a format's load body described (core/archive_member_common.mojo
`ArchiveLoad`): the state by name (core/member_host_door.mojo `member_host_new_named`: the construct-stage checks, NEW,
the record), the blocks imported (the last with MEMBER_IMPORT_DONE), the labels restored
(`member_host_labels_restore`), the fitted shape kept in the record.

WHY ITS OWN MODULE. The tail is the only part of core/archive_member_common.mojo that calls the host door
(core/member_host_door.mojo, 5,064 lines, and what only it reaches). It lived in that module, which every format's
save and load BODY imports for the reader, the writer and `ArchiveLoad`; so each family unit of the split C library
that holds a format body compiled the door for a function it never calls (the bodies hand an `ArchiveLoad` back; the
tail is run by the callers below). tools/ops/core_reach.py hubs.tsv: the edge
core/archive_member_common.mojo:64 -> core/member_host_door.mojo held 249 (file, unit) pairs, 87,039 lines x units, in
7 units. The functions are the same text; only their module changed.

Imported by the modules that RUN a load: core/archive_member_entry.mojo (the C entry's load), core/archive_member_module.mojo
(a neural module's load) and ensemble/host_forest_admit.mojo (a forest's from_arrays). Once per load.
"""
from core.archive_member_common import (
    ArchiveLoad, archive_schema_has, archive_value_text,
    ARCHIVE_DEVICE_DEFAULT, ARCHIVE_DEVICE_GPU, ARCHIVE_DEVICE_CPU,
)
from core.member_abi import (
    MemberCall, MemberMatrix, member_call, MEMBER_OP_IMPORT, MEMBER_OP_FREE, MEMBER_IMPORT_DONE,
)
from core.member_host_door import (
    MemberNamed, member_host_new_named, member_host_labels_restore, member_host_labels_table, member_host_fit,
    member_host_new_words, member_host_nested,
)
from core.member_host_surface import member_host_shape_from_fit
from core.member_labels_types import MEMBER_LABELS_TEXT, MemberLabels
from core.member_present import MEMBER_TEXT_OBJECTS  # lane w22-core: the label form's mark (as core/member_meta_archive.mojo)
from core.member_route_rule import member_route_mode_refusal
from core.member_schema import schema_find
from core.member_schema_state import MemberSchemaRecord, MemberFitKept
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_NONE
from core.member_schema_types import SCHEMA_VALUE_ESTIMATOR  # lane lack-a2
from core.member_state_table import member_state_mint, member_state_find, member_state_release  # lane lack-a2


def _free_made(made: MemberNamed):
    var free = MemberCall(made.plan.route, made.state)
    try:
        _ = member_call(made.plan.member, MEMBER_OP_FREE, free)
    except:
        pass  # best effort: the first refusal is raised


def _spec_minted(index: Int, var words: List[Float64]) raises -> Int:
    """(lane lack-a2) A specification state of schema estimator `index` from its NEW words, minted (its C handle)."""
    var made = member_host_new_words(index, words^)
    var record = MemberSchemaRecord()
    swap(record, made.record)
    try:
        return member_state_mint(made.plan.copy(), made.state, record^)
    except error:
        _free_made(made)
        raise error^


def _spec_free(handle: Int):
    """(lane lack-a2) Free a minted specification state (its member state and its table entry). Never raises."""
    if handle <= 0:
        return
    try:
        var entry = member_state_find(handle)
        var free = MemberCall(entry[].plan.route, entry[].state)
        try:
            _ = member_call(entry[].plan.member, MEMBER_OP_FREE, free)
        except:
            pass
        member_state_release(handle)
    except:
        pass


def _named_freeing(index: Int, keys: List[String], values: List[SchemaValue], spec_handle: Int) raises -> MemberNamed:
    """`member_host_new_named`, the specification state (if any) freed after it on every path: the estimator packs
    the specification's words into its own at construction."""
    try:
        var made = member_host_new_named(index, keys, values, loads=True)
        _spec_free(spec_handle)
        return made^
    except error:
        _spec_free(spec_handle)
        raise error^


def _outputs_labels(load: ArchiveLoad) raises -> List[MemberLabels]:
    """The saved class labels of several outputs as one table an output, split by the file's class counts: 8-byte words, or
    NUL-ended text values. Each table is checked as one output's is (`member_host_labels_table`: strictly increasing, no
    NaN). Once per load of such a file."""
    var tables = List[MemberLabels](capacity=len(load.class_counts))
    var text = load.labels_dtype == MEMBER_LABELS_TEXT
    var first = Int(load.labels.unsafe_ptr())
    var taken = 0
    var start = 0  # the output's first byte in `load.labels`
    for j in range(len(load.class_counts)):  # small-loop(the saved outputs)
        var count = load.class_counts[j]
        if count < 0 or count > load.labels_count - taken:  # once an output
            raise Error("ValueError: mojolearn: the model bytes hold " + String(load.labels_count)
                + " labels, fewer than their saved classes")
        var stop = start + (0 if text else 8 * count)
        var left = count if text else 0
        while left > 0 and stop < len(load.labels):  # small-loop(the bytes of one output's class names)
            if load.labels[stop] == 0:
                left -= 1
            stop += 1
        if left > 0 or stop > len(load.labels):
            raise Error("ValueError: mojolearn: the model bytes hold " + String(load.labels_count)
                + " labels, fewer than their saved classes")
        tables.append(member_host_labels_table(load.estimator, load.labels_dtype, first + start, count))
        start = stop
        taken += count
    if taken != load.labels_count:
        raise Error("ValueError: mojolearn: the model bytes hold " + String(load.labels_count) + " labels for "
            + String(taken) + " saved classes")
    return tables^


def archive_load_state(var load: ArchiveLoad, device: Int) raises -> MemberNamed:
    """THE ONE TAIL of every format's load: the state of schema estimator `load.estimator` made by name from the
    saved hyperparameters (core/member_host_door.mojo `member_host_new_named`: the construct-stage checks, the NEW
    words, this library's route for `device`, NEW, the record), every block imported in order (the last with
    MEMBER_IMPORT_DONE and the class count: the member checks the state complete and marks it fitted), the class
    labels restored (`member_host_labels_restore`), the fitted shape kept in the record for a family whose member
    has no shape reading of its own (O3). `device`: MOJOLEARN_DEVICE_* as mojolearn_member_new takes it (DEFAULT: the
    library's own), given to the estimator as its `device` parameter. A file saved in a numeric mode this library
    does not run is refused in the library's words (core/member_route_rule.mojo `member_route_mode_refusal`: a fast
    file in an identical library runs its identical kernels, as a construction with numeric_mode='fast' does). On a
    refusal after NEW the state is freed. Once per load."""
    var index = schema_find(load.estimator)
    if index < 0:
        raise Error("NotImplementedError: mojolearn core C API: the model file holds a " + load.estimator
            + ", which this library does not describe")
    var refusal = member_route_mode_refusal(load.mode)
    if refusal.byte_length() > 0:
        raise Error(refusal)
    if device != ARCHIVE_DEVICE_DEFAULT:
        if device != ARCHIVE_DEVICE_GPU and device != ARCHIVE_DEVICE_CPU:
            raise Error("ValueError: mojolearn core C API: device is MOJOLEARN_DEVICE_GPU, _CPU or _DEFAULT, got "
                + String(device))
        if not archive_schema_has(index, "device"):
            raise Error("ValueError: mojolearn core C API: " + load.estimator + " takes no device; load it with "
                + "MOJOLEARN_DEVICE_DEFAULT")
        load.put("device", archive_value_text(String("gpu") if device == ARCHIVE_DEVICE_GPU else String("cpu")))
    if load.mode >= 0 and archive_schema_has(index, "numeric_mode") and not load.holds("numeric_mode"):
        # the saved mode is the loaded state's numeric_mode, both modes (was 'fast' only: an identical file loaded
        # with numeric_mode None, so GradientBoosting(numeric_mode='identical') came back as None; box run 0090,
        # parity_a tail2 row 2). Once only: a loader that names the mode itself (the old HostGBDT.from_file, the file's text
        # or None) keeps it; a second value was refused at the construction ("got multiple values for keyword
        # argument 'numeric_mode'", box job cpc1-0095, verify lane identity.cover2.host-gbdt.from-file)
        load.put("numeric_mode", archive_value_text(String("fast") if load.mode == 0 else String("identical")))
    var spec_handle = 0
    if load.spec_index >= 0:
        # (lane lack-a2) the saved nested specification (a GP's kernel) as a minted state, its ESTIMATOR value
        spec_handle = _spec_minted(load.spec_index, load.spec_words.copy())
        var entry = member_state_find(spec_handle)
        var handles: List[Int64] = [Int64(spec_handle)]
        var value = SchemaValue(SCHEMA_VALUE_ESTIMATOR, handles^, List[String]())
        value.nested.append(member_host_nested(entry[].plan, entry[].state, entry[].record, spec_handle))
        var spec_key = load.spec_key.copy()  # one small key, once per load: put mutates load
        load.put(spec_key, value^)
    var made = _named_freeing(index, load.keys, load.values, spec_handle)
    try:
        if len(load.fit_rows) > 0:
            # the training rows' fit (the member's own FIT: its admission, the saved settings, its seed)
            ref rows = load.fit_rows[0]
            var fit = MemberCall(made.plan.route, made.state)
            fit.x = MemberMatrix(rows.data, rows.rows, rows.cols, rows.dtype)
            var kept = MemberFitKept()
            var failed = String("")
            try:
                member_host_fit(made.plan, made.record, fit, List[String](), List[SchemaValue](), kept)
            except problem:
                failed = String(problem)
            made.record.keep_fit(kept)
            _ = load.fit_rows  # the rows are read by FIT through their address: kept alive past it
            if failed.byte_length() > 0:
                raise Error(failed)
        else:
            var count = len(load.blocks)
            # each output's class count and a closing 0: a member reads as many as ITS blocks say it has outputs and
            # refuses a count below 1, so a file whose blocks say more outputs than it has counts ends there
            var handed_counts = load.class_counts.copy()
            handed_counts.append(0)
            for i in range(count):  # driver-loop: over the format's fitted blocks (a handful), in import order
                ref item = load.blocks[i]
                var call = MemberCall(made.plan.route, made.state)
                call.block = item.block
                call.flags = (MEMBER_IMPORT_DONE | load.done_flags) if i == count - 1 else 0
                call.classes = load.classes if i == count - 1 else 0
                if i == count - 1 and len(load.class_counts) > 0:
                    call.class_counts = Int(handed_counts.unsafe_ptr())  # several outputs (labels-2d)
                call.x = MemberMatrix(item.data, item.rows, item.cols, item.dtype)
                _ = member_call(made.plan.member, MEMBER_OP_IMPORT, call)
            _ = len(handed_counts)  # read by the completing import through its address
            for i in range(len(load.after)):  # driver-loop: over the words imported after completion (none or one)
                ref item = load.after[i]
                var call = MemberCall(made.plan.route, made.state)
                call.block = item.block
                call.x = MemberMatrix(item.data, item.rows, item.cols, item.dtype)
                _ = member_call(made.plan.member, MEMBER_OP_IMPORT, call)
            _ = load.blocks  # the owned words are read by IMPORT through their addresses: kept alive past it
            _ = load.after
            made.record.forget_fit()
            # the loaded state holds a fit (its last block carried MEMBER_IMPORT_DONE): a later partial_fit step is
            # no first step (audit-p3-m-xcl X1, lane W1C-CORE)
            made.record.fitted = True
            if load.copied >= 0:
                made.record.copied = load.copied != 0  # the file's input_copied_ (ARIMA), as the Python loader sets it
            if len(load.shape) == 3 and member_host_shape_from_fit(made.plan.family):
                made.record.fitted_shape = load.shape.copy()
        if len(load.class_counts) > 0 and load.labels_dtype >= 0:
            made.record.keep_labels_outputs(_outputs_labels(load))  # several outputs: the fit's y was a matrix
        elif load.labels_dtype >= 0 and load.labels_count > 0:
            var restored = member_host_labels_restore(made.plan, made.record, made.state, load.labels_dtype,
                                                      Int(load.labels.unsafe_ptr()), load.labels_count)
            made.record.keep_labels(restored^)
        if load.text_objects and load.labels_dtype == MEMBER_LABELS_TEXT and len(made.record.labels) > 0:
            # lane w22-core: the fit's y word as a fit on object labels keeps it (as core/member_meta_archive.mojo's
            # load does), so classes_ and predict answer objects after a model-file load, its pickle and its clone
            made.record.y_dtype = MEMBER_LABELS_TEXT | MEMBER_TEXT_OBJECTS
        if load.y_dtype >= 0 and len(made.record.labels) > 0:
            # the dtype of the fit's numeric labels (the file's `classes_dtype` mark, checked by
            # core/archive_member_common.mojo `archive_load_class_codes`): classes_ and predict of the loaded state
            # answer in it as the fitted state did (int32 labels predict int32). Set once here; every predict reads the
            # record's word as for a fitted state (core/member_host_door.mojo, core/member_present_entry.mojo)
            made.record.y_dtype = load.y_dtype
        # what the fit left in the record (after every `forget_fit` of this load, which clears them)
        if load.y_matrix:
            made.record.y_matrix = True
        if len(load.feature_names) > 0:
            made.record.feature_names = load.feature_names.copy()
            made.record.feature_names_mode = load.feature_names_mode
        _ = load.labels
        # the attributes the file does not hold (lane AUDIT-P3-S1): refused in Python's words, never a placeholder
        # word (core/member_schema_state.mojo `absent_attributes`, read by core/member_schema_run.mojo
        # `schema_attribute_read`: SHARED NEEDS 1 and 2 of audit-p3-s1-RESULT.md); set last, after every record
        # change of this load (keep_fit and forget_fit clear it: a later fit or import makes them the state's own)
        made.record.absent_attributes = load.absent.copy()
        for k in range(len(load.none_after)):  # small-loop(leftovers3: none or one name)
            var found = False
            for j in range(len(made.record.keys)):  # small-loop(the record's named values)
                if made.record.keys[j] == load.none_after[k]:
                    made.record.values[j] = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
                    found = True
            if not found:
                made.record.keys.append(load.none_after[k].copy())
                made.record.values.append(SchemaValue(SCHEMA_VALUE_NONE, 0.0, String("")))
    except error:
        _free_made(made)
        raise error^
    return made^
