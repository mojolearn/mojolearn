# SPDX-License-Identifier: Apache-2.0
# Native owner of the shared arena program runner: `_Prog.run` of the x_prep
# family (_expansion_prep) and the x_metrics programs the native metrics owners build.
#
# Python builds a program (its arena layout, its input buffers and its stage
# words) and makes ONE call here. This file owns everything the run does:
# the binding entries of the requested numeric mode (connected at import by
# python/mojolearn/_native_arena_prog.py), the host arena and output stores,
# the input copies, the resident-store and device-gathered inputs
# (core/device_store.mojo through the family's *_dev_put / *_dev_take_rows;
# x_metrics on the same x_prep store through the x_prep transport entry,
# bindings/x_metrics_resident_door.mojo),
# the input/output range descriptors of the shared ranges runner
# (x_prep/arena_io.mojo), the stage word packing, the run itself and the
# release of every device slot it acquired. It replaces the Python bodies of
# `_expansion_prep._Prog.run` and `_expansion_metrics._execute` step for
# step: the same entries are called with the same words, so no bit moves.
from bindings.mode_answer_door import answer_mode_object
from core.mode_answer import MODE_FAMILY_PROGRAM
from bindings.native_array_storage_door import native_array_zeros
from std.memory import unsafe_memcpy
from core.metrics_program_plan import MetricProgramPlan
from std.time import perf_counter_ns
from std.python import Python, PythonObject
from std.python._cpython import PyObjectPtr
from std.python.bindings import ExceptionType, raise_python_exception
from bindings.py_balanced import py_call, py_type, py_get, py_fields, py_setitem
from bindings.py_typed_call import py_call_typed
from bindings.native_error_class import error_without_class
from bindings.optimizer_public_words_unpack import optimizer_python_error, stash_python_error, PYTHON_ERROR_PENDING
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.classical_arrays_door import classical_address
from bindings.metric_resident_source_door import metric_resident_owner
from bindings.x_prep_native_owner_run import xprep_r3
from bindings.x_prep_native_owner_door import xprep_address, XprepResident, xprep_resident_none, xprep_resident_of
from bindings.x_prep_native_inputs_door import _values, _rows_fields, _dense_values
from bindings.x_prep_native_owner_door import xprep_drop_resident
from bindings.native_loaded_module_door import native_loaded_module, native_namespace_string_keys
from bindings.py_cpython_table import cpython_table
from bindings.p3_array_arena_records_unpack import P3_DICT_NATIVE_STRING_KEYS, p3_dict_admitted, p3_dict_admit
from bindings.arena_prog_run import (
    _add_input, _merge_pairs, _pad, MetricArenaOwner, MetricRoute, metric_inputs_run, metric_slots_run,
    metric_input_temp, metric_input_source,
)
from bindings.x_metrics_resident_door import (
    metric_store_ref, metric_scope_word, metric_resident_of, metric_rows_gather, metric_store_release,
)
from core.entry_table import EntryRef, entry_ref_call
from core.native_descriptor_call import native_descriptor_call
from std.python._cpython import GILReleased
from providers.python.neural_descriptor_pyapi_door import NeuralDescriptorProvider, neural_descriptor_connect_factory_once
from x_metrics.descriptor_schema import METRICS_PROGRAM_ABI, MP_OPERATION_COUNT, MP_CAPABILITIES, MP_HAS_STORE
from core.env_switches import xprep_profile_on

comptime F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime INT32_MAX = 2147483647
# x_prep: a host block of at least this many words is an anonymous mapping
# (lane prep-apple3 `mapped`); _expansion_prep._MAP_MIN_WORDS.
comptime PREP_MAP_MIN_WORDS = 262144
# x_prep: an input of at least this many words goes up from its own buffer
# into a slot freed after the run;
# _expansion_prep._DIRECT_MIN_WORDS.
comptime PREP_DIRECT_MIN_WORDS = 1048576
# Words of one stage record: op, total and _PARAMS (14) parameters.
comptime STAGE_WORDS = 16


def _entry_call(entry: PythonObject, args: PythonObject) raises -> PythonObject:
    # Call a connected compiled entry and keep the exception class it raised
    # (ValueError, RuntimeError, ...) across this native boundary.
    ref cpy = Python().cpython()
    var result = cpy.PyObject_Call(entry._obj_ptr, args._obj_ptr, PyObjectPtr())
    if not result:
        var failure = stash_python_error()
        raise failure^
    return PythonObject(from_owned=result)


def _drop_pending(error: Error):
    # A cleanup failure replaces the run's own error (Python's `finally`):
    # discard a stashed caller exception so it never resurfaces later.
    if String(error) != PYTHON_ERROR_PENDING:
        return
    _ = optimizer_python_error(error)
    try:
        ref cpy = Python().cpython()
        cpython_table()[].PyErr_Clear()
    except ignored:
        _ = ignored^


def _family_dictionary(value: PythonObject, builtins: PythonObject) raises:
    # Exact dictionaries and native key iteration cannot enter __getitem__
    # or a colliding key's __eq__. The shared key helper caches unchanged maps.
    if py_type(value) is not builtins.dict:
        raise Error("TypeError: arena program metadata requires exact string-keyed dictionaries")
    if not p3_dict_admitted(P3_DICT_NATIVE_STRING_KEYS, value):
        if not native_namespace_string_keys(value._obj_ptr, builtins.str):
            raise Error("TypeError: arena program metadata requires exact string-keyed dictionaries")
        p3_dict_admit(P3_DICT_NATIVE_STRING_KEYS, value)


def _family_entries(mode: PythonObject, family: String, context: PythonObject) raises -> PythonObject:
    # Keep live context and mode selection, admitting each mapping before
    # its first keyed read. Unused modes retain their original error records.
    var b = native_loaded_module("builtins")
    _family_dictionary(context, b)
    var types = context["prog_types"]
    _family_dictionary(types, b)
    if types["str"] is not b.str:
        raise Error("TypeError: arena program string metadata requires the native str type")
    var selected = mode
    if selected is None:
        var backend = context["backend_fields"]
        _family_dictionary(backend, b)
        selected = backend["_DEFAULT_MODE"]
    if py_type(selected) is not b.str:
        var refusal = context["prog_mode_refusal"]
        if py_type(refusal) is not b.str:
            raise Error("TypeError: arena program mode refusal requires a native string")
        raise Error("ValueError: " + String(refusal))
    var word = String(py=selected)
    if word != "fast" and word != "identical":
        selected = py_call(py_call(selected.strip).lower)
        word = String(py=selected)
    if word != "fast" and word != "identical":
        var refusal = context["prog_mode_refusal"]
        if py_type(refusal) is not b.str:
            raise Error("TypeError: arena program mode refusal requires a native string")
        raise Error("ValueError: " + String(refusal))
    # The shared x_prep / x_metrics program runner: every classifier's accuracy
    # score hands it the estimator's raw word (family PROGRAM, not NEURAL: the
    # trial of 2026-11-19 showed KNeighborsClassifier.score refusing here).
    answer_mode_object(selected, word, MODE_FAMILY_PROGRAM)
    var bindings = context["prog_bindings"]
    _family_dictionary(bindings, b)
    var entries = bindings[selected]
    if py_type(entries) is b.str:
        raise Error(String(entries))
    _family_dictionary(entries, b)
    var connected_family = entries["prog_family"]
    if py_type(connected_family) is not b.str:
        raise Error("TypeError: arena program family metadata requires a native string")
    if String(connected_family) != family:
        raise Error("TypeError: arena program family does not match its connected binding")
    return entries



def _store(words: Int, code: String, mapped: Bool, context: PythonObject) raises -> PythonObject:
    # (store, address) of max(words, 1) zeroed 4-byte words of `code`; a
    # large block is a memoryview of an anonymous mapping when `mapped`.
    var n = max(words, 1)
    var types = context["prog_types"]
    var store = PythonObject(None)
    if mapped and n >= PREP_MAP_MIN_WORDS and xprep_r3("mapped"):
        var mapping = py_call(context["prog_mmap"], -1, 4 * n)
        store = py_call(py_call(types["memoryview"], mapping).cast, PythonObject(code))
    else:
        store = native_array_zeros(String(code), n)
    return Python.tuple(store, xprep_address(store))


def _int(value: PythonObject, context: PythonObject) raises -> Int:
    if py_type(value) is not context["prog_types"]["int"]:
        raise Error("TypeError: arena program layout words must be native integers")
    return Int(py=value)


def _is_rows(value: PythonObject, context: PythonObject) raises -> Bool:
    return py_type(value) is context["maxabs_rows_class"]


def _rows_gather(value: PythonObject, entries: PythonObject, prefix: String, mut owned: List[Int],
                 mut resident: XprepResident, context: PythonObject) raises -> Int:
    # The store slot of a DeviceRows' rows gathered on the device out of its
    # base, put once through the active resident() scope (any size) or
    # directly into a slot this run owns (`_arena_io.rows_slot`).
    var fold = _rows_fields(value, context)
    var base = _dense_values(fold.base, context)
    var indices = fold.indices
    var n = fold.rows
    if n < 1:
        return -1
    var d = fold.row_words
    var base_slot = -1
    if resident.active():
        # the run's resident scope keeps a DeviceRows base at any size
        base_slot = resident.slot(base, Int(py=classical_address(base)), Int(py=base.size))
    else:
        base_slot = Int(py=_entry_call(entries[PythonObject(prefix + "_dev_put")],
                                       Python.tuple(classical_address(base), base.size)))
        owned.append(base_slot)
    var slot = Int(py=_entry_call(entries[PythonObject(prefix + "_dev_take_rows")],
                                  Python.tuple(base_slot, d, classical_address(indices), n)))
    _ = indices^  # read by address inside the call above: named again so it outlives it (lane lastuse-addr-arg)
    owned.append(slot)
    _ = base^
    return slot


def _can_gather(entries: PythonObject, prefix: String) raises -> Bool:
    return (py_get(entries, PythonObject(prefix + "_dev_take_rows")) is not None
            and py_get(entries, PythonObject(prefix + "_dev_put")) is not None
            and py_get(entries, PythonObject(prefix + "_dev_free")) is not None)


def _release(owned: List[Int], entries: PythonObject, prefix: String) -> String:
    # Free every slot this run acquired, newest first, even when one fails.
    var failures = String()
    for i in range(len(owned)):  # driver-loop: over the device slots one program run acquired
        var slot = owned[len(owned) - 1 - i]
        try:
            _ = py_call_typed(entries[PythonObject(prefix + "_dev_free")], slot)
        except error:
            failures += ("" if failures.byte_length() == 0 else "; ") + "slot " + String(slot) + ": " + String(error)
    return failures


# ---------------------------------------------------------------- x_prep


def _prep_scratch(value: PythonObject, sbase: Int, obase: Int, context: PythonObject) raises -> Int:
    # A stage parameter: a plain int, or a `_Scratch` offset past the host
    # arena (kind "s": device scratch at sbase, kind "o": the output at obase).
    if py_type(value) is context["prog_types"]["int"]:
        return Int(py=value)
    if py_type(value) is not context["prog_scratch_class"]:
        raise Error("TypeError: x_prep stage parameters must be integers or scratch offsets")
    var off = _int(py_call(context["prog_scratch_off"], value), context)
    var kind = py_call(context["prog_scratch_kind"], value)
    return off + (sbase if String(kind) == "s" else obase)


def _prep_run(prog: PythonObject, mode: PythonObject, context: PythonObject) raises -> PythonObject:
    # The stage records come from the program's `_stages` list of lists.
    # TOMBSTONE: `prep_run_words` and the native-stage-word arm of this runner (the classifier owner's
    # path) deleted 2026-11-12 by lane entangled-programs: the classifier program runs typed
    # (bindings/prep_classify_prog_run.mojo `cls_prog_execute`); code recoverable at e561a66d6b.
    return _prep_run_impl(prog, mode, context)


def _prep_run_impl(prog: PythonObject, mode: PythonObject, context: PythonObject) raises -> PythonObject:
    # Classifier owners call this runner directly, bypassing arena_prog_c.
    # Connect already-loaded native NumPy metadata in this runner's own
    # context before a DeviceRows snapshot admits an ndarray-owned view.
    # This never imports NumPy and is a no-op in a NumPy-free process.
    classical_connect_numpy(context)
    var profile = xprep_profile_on()
    var t_run = Int(perf_counter_ns()) if profile else 0
    var types = context["prog_types"]
    var entries = _family_entries(mode, "x_prep", context)
    var fields = py_fields(prog)
    var H = _int(fields["size"], context)
    var sc = _int(fields["scratch_size"], context)
    var on = 0 if fields["out_size"] is None else _int(fields["out_size"], context)
    var out_code = String(fields["_out_code"])
    var has_out = py_get(entries, "x_prep_run_out") is not None
    # TOMBSTONE: MOJOLEARN_XPREP_FAST_OUT_OFF (NOISE: B kept large outputs as host words on a binding with an output region; A/B abn9 NVIDIA L40S, 48 cells 0.91-1.13 arm/base, median 1.00) deleted 2026-11-21 by lane/fx-verdicts7; code recoverable at 519388d23a.
    # Restore: git apply experiments/removed/MOJOLEARN_XPREP_FAST_OUT_OFF.patch; record in docs/TOMBSTONES.md.
    var dev_out = has_out and on > 0
    var has_scratch_entry = sc > 0 and not has_out and py_get(entries, "x_prep_run_scratch") is not None
    var dev_scratch = sc > 0 and (has_out or has_scratch_entry)
    if H + sc + on > INT32_MAX:
        raise Error("ValueError: x_prep: the program exceeds the native Int32 indexing bound")
    # layout: the host arena, then (host) the output unless the device keeps
    # it, then the scratch, then (device) the output
    var ha = H + (0 if dev_out else on)
    var sbase = ha
    var obase = ha + sc if dev_out else H
    var host_words = ha + (0 if dev_scratch else sc)
    var arena = _store(host_words, "f", True, context)
    var base = Int(py=arena[1])
    var t_alloc = Int(perf_counter_ns()) if profile else 0
    # `range_entry`: the image has the range runner, the only entry that reads a store slot; it runs every
    # program it can take (`ranges`).
    # TOMBSTONE: MOJOLEARN_ARENA_RANGES (unmeasured run-time arm; the ranges runner is the only route where the image has it) deleted 2026-12-02 by lane/owed-deletions; code recoverable at 91975fa5b4.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_ARENA_RANGES.patch
    var range_entry = (dev_scratch or sc == 0) and py_get(entries, "x_prep_run_ranges") is not None
    var ranges = range_entry
    # TOMBSTONE: MOJOLEARN_XPREP_FAST_DIRECT_OFF (B arm loses: host-arena staging of large inputs; A/B abn9 NVIDIA L40S, 48 cells 0.96-17.38 arm/base, median 1.75, 34 slower) deleted 2026-11-21 by lane/fx-verdicts7; code recoverable at 519388d23a.
    # Restore: git apply experiments/removed/MOJOLEARN_XPREP_FAST_DIRECT_OFF.patch; record in docs/TOMBSTONES.md.
    var direct_ok = py_get(entries, "x_prep_dev_put") is not None and py_get(entries, "x_prep_dev_free") is not None
    var inout_pairs = List[Int]()
    var inout = fields["_inout"]
    for k in range(len(inout)):  # driver-loop: over the program's in-out input ranges
        inout_pairs.append(_int(inout[k][0], context))
        inout_pairs.append(_int(inout[k][1], context))
    var inputs = fields["_inputs"]
    var ins = List[Int32]()
    var in_spans = Python.list()
    var owned = List[Int](capacity=2 * len(inputs))
    var stages = List[Int32]()
    var out = PythonObject(None)
    var nst = 0
    var t_in = 0
    # Per run, not per input: the thread's resident scope is resolved once,
    # at the first input that could be kept resident (the thread-local, one
    # slot read, the scope's floor); its cache on this image's store is
    # created and leased once, at the first input that is kept.
    var resident = xprep_resident_none()
    var resident_read = False
    # In-out inputs a stage rewrites on the host (p3-array-arena, hazard D):
    # after the run their resident device copies (taken by an earlier run in
    # the same scope) are stale and are dropped.
    var inout_values = List[PythonObject]()
    try:
        for k in range(len(inputs)):  # driver-loop: over the program's input buffers
            var record = inputs[k]
            var off = _int(record[0], context)
            var value = record[1]
            var size = Int(py=value.size)
            if size == 0:
                continue
            var is_inout = False
            for j in range(len(inout_pairs) // 2):  # driver-loop: over the program's in-out input ranges
                if inout_pairs[2 * j] == off and inout_pairs[2 * j + 1] == off + size:
                    is_inout = True
            if is_inout:
                inout_values.append(value)
            var src = -1
            if _is_rows(value, context):
                # device-rows input (lane cpu4-misc): the fold's rows gathered
                # on the device; a binding without the gather copies host rows
                if range_entry and _can_gather(entries, "x_prep"):
                    if not resident_read:
                        resident = xprep_resident_of(entries, context)
                        resident_read = True
                    src = _rows_gather(value, entries, "x_prep", owned, resident, context)
                if src < 0:
                    value = _values(value, context, True)
            if src < 0 and range_entry and not is_inout:
                if not resident_read:
                    resident = xprep_resident_of(entries, context)
                    resident_read = True
                if resident.keeps(False, size):
                    src = resident.slot(value, Int(py=classical_address(value)), size)
                elif ranges and direct_ok and size >= PREP_DIRECT_MIN_WORDS:
                    # TOMBSTONE: lane fg-knn-nb G3 (MOJOLEARN_XPREP_NO_SLOT_HOP, x_prep_run_ranges_host host spans) deleted 2026-10-09
                    # (lane postmerge-act-2): slower on the average, gaussian-nb istella NV 1.25x / AMD 1.00x, taxi 1.02x / 1.03x
                    # (nv n0668->n0630, amd a1066->a1090), accuracy SAME, same digests; code recoverable at main 5c137b55e.
                    src = Int(py=_entry_call(entries["x_prep_dev_put"], Python.tuple(classical_address(value), size)))
                    owned.append(src)
            if src < 0:
                unsafe_memcpy(dest=F32P(unsafe_from_address=base + 4 * off),
                       src=F32P(unsafe_from_address=Int(py=classical_address(value))), count=size)
                # the copy reads `value` by address (a converted DeviceRows' host values have no other owner):
                # named again so it outlives the copy (lane lastuse-addr-arg)
                _ = value
            _add_input(ins, off, off + size, src)
            if not is_inout:
                _ = py_call(in_spans.append, Python.tuple(off, off + size))
        py_setitem(fields, "_in_spans", in_spans)
        var stage_list = fields["_stages"]
        nst = len(stage_list)
        for i in range(nst):  # driver-loop: over the program's stage records
            var stage = stage_list[i]
            if len(stage) != STAGE_WORDS:
                raise Error("ValueError: x_prep: a stage record must hold 16 words")
            for j in range(STAGE_WORDS):  # driver-loop: over one stage record's fixed words
                stages.append(Int32(_prep_scratch(stage[j], sbase, obase, context)))
        if nst == 0:
            stages.append(0)
        var pa = Int(stages.unsafe_ptr())
        py_setitem(fields, "_out", PythonObject(None))
        py_setitem(fields, "_out_at", obase)
        t_in = Int(perf_counter_ns()) if profile else 0
        if ranges:
            # the shared ranges runner (x_prep/arena_io.mojo): the inputs go up,
            # the rest of the host arena starts zero on the device, and
            # everything but the inputs (and the in-out inputs) comes back
            var pairs = List[Int]()
            var at = 0
            for i in range(len(ins) // 3):  # driver-loop: complement of the input ranges over the host arena
                var lo = Int(ins[3 * i])
                if lo > at:
                    pairs.append(at)
                    pairs.append(lo)
                at = max(at, Int(ins[3 * i + 1]))
            if at < ha:
                pairs.append(at)
                pairs.append(ha)
            for j in range(len(inout_pairs)):  # driver-loop: the in-out input ranges come back too
                pairs.append(inout_pairs[j])
            var outs = _merge_pairs(pairs^)
            var n_in = len(ins) // 3
            var n_out = len(outs) // 4
            var ia = _pad(ins.copy(), [Int32(0), Int32(0), Int32(-1)])
            var oa = _pad(outs^, [Int32(0), Int32(0), Int32(-1), Int32(1)])
            var out_addr = 0
            if dev_out:
                var made = _store(on, out_code, True, context)
                out = made[0]
                out_addr = Int(py=made[1])
            _ = _entry_call(entries["x_prep_run_ranges"], Python.tuple(
                base, pa, out_addr, Python.tuple(ha, sc if dev_scratch else 0, on if dev_out else 0, nst),
                Python.tuple(Int(ia.unsafe_ptr()), n_in, Int(oa.unsafe_ptr()), n_out)))
            # The tuples hold raw addresses: keep both descriptor lists live
            # until the entry has returned.
            _ = ia^
            _ = oa^
            py_setitem(fields, "_out", out)
        elif dev_out:
            var made = _store(on, out_code, True, context)
            out = made[0]
            _ = _entry_call(entries["x_prep_run_out"], Python.tuple(
                base, pa, made[1], Python.tuple(ha, sc if dev_scratch else 0, on, nst)))
            py_setitem(fields, "_out", out)
        elif dev_scratch:
            if has_out:
                _ = _entry_call(entries["x_prep_run_out"], Python.tuple(base, pa, 0, Python.tuple(ha, sc, 0, nst)))
            else:
                _ = _entry_call(entries["x_prep_run_scratch"], Python.tuple(base, ha, sc, pa, nst))
        else:
            _ = _entry_call(entries["x_prep_run"], Python.tuple(base, host_words, pa, nst))
    except error:
        var cleanup = _release(owned, entries, "x_prep")
        var dropped = xprep_drop_resident(inout_values, entries, context)
        if dropped.byte_length() > 0:
            cleanup += ("" if cleanup.byte_length() == 0 else "; ") + dropped
        if cleanup.byte_length() > 0:
            _drop_pending(error)
            raise Error("RuntimeError: x_prep operation failed: " + String(error) + "; cleanup also failed: " + cleanup)
        raise error
    var cleanup = _release(owned, entries, "x_prep")
    var dropped = xprep_drop_resident(inout_values, entries, context)
    if dropped.byte_length() > 0:
        cleanup += ("" if cleanup.byte_length() == 0 else "; ") + dropped
    if cleanup.byte_length() > 0:
        raise Error("RuntimeError: x_prep slot cleanup failed: " + cleanup)
    py_setitem(fields, "arena", arena[0])
    if profile:
        # one line per program (the device's XPPHASE lines come in the same order)
        var names = context["prog_op_names"]
        var line = String("XPPROG ops=")
        for i in range(nst):  # driver-loop: stage names for the profiling line
            var name = py_get(names, Int(stages[i * STAGE_WORDS]))
            line += ("" if i == 0 else "+") + (String(name) if name is not None else String(Int(stages[i * STAGE_WORDS])))
        var done = Int(perf_counter_ns())
        print(line + " arena=" + String(ha) + " scratch=" + String(sc) + " out=" + String(on)
              + " dev_out=" + String(Int(dev_out)) + " ranges=" + String(Int(ranges))
              + " alloc_s=" + String(Float64(t_alloc - t_run) / 1.0e9)
              + " inputs_s=" + String(Float64(t_in - t_alloc) / 1.0e9)
              + " call_s=" + String(Float64(done - t_in) / 1.0e9))
    _ = stages^
    return prog


# ---------------------------------------------------------------- x_metrics


# TOMBSTONE: `_metrics_run`, `_metrics_run_fields`, `_metrics_download` and `_metrics_execute` (the Python-record
# metric runner and the Python `x_metrics_run*` entry calls; no caller since the "x_metrics_run" door arm was
# deleted by lane pyout-metrics-cnn) deleted 2026-11-12 by lane entangled-programs; the native plan run is the
# typed `metrics_plan_execute` (bindings/arena_prog_run.mojo); code recoverable at e561a66d6b.


# TOMBSTONE: `_metrics_run_plan` (the runner over the selected mode's x_metrics image; its last caller, the
# accuracy door bindings/classical_labels_door.mojo `_accuracy_run`, moved to the typed entry
# core/metrics_cls_entry.mojo METRICS_CLS_ACCURACY in a3baf8327b) deleted 2026-12-04 by audit ASC (wave 6); its
# body was `metrics_run_plan_entries(plan, inputs, metric_route_entries(mode, context), context)`; code
# recoverable at adb68c8299.


def metrics_run_plan_entries(plan: MetricProgramPlan, inputs: List[PythonObject], entries: PythonObject,
                             context: PythonObject) raises -> MetricArenaOwner:
    """`metrics_run_plan_slots` with no slot a door already holds (an empty
    List: no allocation) and no temporary marked."""
    return metrics_run_plan_slots(plan, inputs, List[Int](), UInt64(0), UInt64(0), PythonObject(None), entries,
                                  context)


def metric_reads_source(src: UInt64, args: PythonObject, i: Int, value: PythonObject) raises -> PythonObject:
    """The buffer a scope keeps resident for buffer input `i` (`value`,
    admitted): `value` when unmarked in `src` or reading the very buffer of
    the door call's argument it was admitted from (`args`); that ARGUMENT
    when admission copied it word for word (lane gd-resident-functions: a
    1-D admission copies even an exact-dtype buffer, so the copy's new
    address per call never hit; bindings/metric_resident_source_door.mojo);
    None for a converted copy, a per-call temporary (lane vdf-xm-wire2).
    Asked only inside a scope, at the floor: outside `resident()` nothing
    here runs."""
    var a = metric_input_source(src, i)
    if a < 0:
        return value
    return metric_resident_owner(args[a], value)


def metrics_run_plan_slots(plan: MetricProgramPlan, inputs: List[PythonObject], given: List[Int], temps: UInt64,
                           src: UInt64, args: PythonObject, entries: PythonObject,
                           context: PythonObject) raises -> MetricArenaOwner:
    """The run of a native metric plan (UNPACK: each input's address or
    resident store slot; RUN: `metric_slots_run`, typed, the GIL released,
    every input owner held across it) on the connected entries of one
    x_metrics image the caller already holds: the selected mode's
    (`metric_route_entries`), or the CPU image a
    `device="cpu"` estimator's route names beside a device set (lane
    dw-decomp, 2026-11-21: EllipticEnvelope.score). Same UNPACK and RUN.

    The x_metrics resident transport (lane vdf-xm-transport, 2026-11-24; the
    one x_prep store, lane vdf-xm-wire; bindings/x_metrics_resident_door.mojo):
    on an image with the store (`route.store`; an x_prep image of its tier
    and vendor not connected is refused in words, lane vdf-xm-wire2) a
    DeviceRows input is gathered on the device out of
    its once-put base, and a host input the active `resident()` scope keeps
    is read from its device copy; both reach the program as store slots,
    copied device to device (lane vdf-xm-wire4). Elsewhere (host column, CPU-only install) a DeviceRows
    input is its host base's rows, as before. The slots this run put or gathered are freed after it, newest
    first, even on error.

    `given` (empty, or one word per buffer input): -1 a host input, or a
    slot >= 0 the DOOR put or gathered on the one store and checked
    (bindings/metrics_program_door.mojo `MetricDoorProg.put_resident`); the
    door owns and frees it, the input object (its DeviceRows) is held here
    only as the pin. `temps` (bit i = input i, `metric_input_temp`): the
    door's per-call temporaries, copied and never kept resident (lane
    vdf-xm-wire2: a mask, so marking one allocates nothing; was the -2 word
    `METRIC_INPUT_TEMP` in a per-call `given` List). `src` and `args`: the
    door call's argument each admitted input came from
    (`metric_reads_source`); inside a scope an input that is a converted
    copy of it is a temporary too."""
    var pin = metric_route_of(entries)
    if len(inputs) != plan.buffer_inputs() or (len(given) > 0 and len(given) != len(inputs)):
        raise Error("ValueError: x_metrics: the program's inputs do not match its layout")
    var ins = metric_inputs_unpack(pin.route, inputs, given, temps, src, args, context)
    var arena = MetricArenaOwner(0)
    try:
        with GILReleased(Python()):
            arena = metric_slots_run(pin.route, plan, ins.addresses, ins.sizes, ins.slots)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = ins
        _ = pin
        var cleanup = metric_inputs_release(ins)
        if cleanup.byte_length() > 0:
            raise metric_inputs_cleanup_error(error, cleanup)
        raise error
    var cleanup = metric_inputs_release(ins)
    _ = ins^
    _ = pin^
    _ = entries
    if cleanup.byte_length() > 0:
        raise Error("RuntimeError: x_metrics slot cleanup failed: " + cleanup)
    return arena^


struct MetricInputsPin(Movable):
    """The UNPACK of a metric program's buffer inputs (lane typed-core-L8,
    moved whole out of `metrics_run_plan_slots`): each input's address and
    word count, or its resident store slot, the owners held across RUN, and
    the slots this UNPACK put or gathered (freed by `metric_inputs_release`
    after the run, newest first, even on error)."""

    var held: List[PythonObject]
    var addresses: List[Int]
    var sizes: List[Int]
    #: Empty (no allocation) unless an input is device-resident; then one
    #: word per buffer input, -1 for a host one.
    var slots: List[Int]
    var owned: List[Int]
    var store: Optional[EntryRef]

    def __init__(out self, count: Int):
        self.held = List[PythonObject](capacity=count)
        self.addresses = List[Int](capacity=count)
        self.sizes = List[Int](capacity=count)
        self.slots = List[Int]()
        self.owned = List[Int]()
        self.store = Optional[EntryRef]()


def metric_inputs_unpack(route: MetricRoute, inputs: List[PythonObject], given: List[Int], temps: UInt64,
                         src: UInt64, args: PythonObject, context: PythonObject) raises -> MetricInputsPin:
    """UNPACK of `metrics_run_plan_slots`' inputs (its words: `given`,
    `temps`, `src`, `args`), for that runner and for a family entry that runs
    the program itself (core/metrics_reg_entry.mojo). Same reads in the same
    order as before the split; on error the slots it took are released."""
    var ins = MetricInputsPin(len(inputs))
    # `any_slot` records that the slot list was started: a slot at input 0
    # starts it EMPTY (length 0), so its length cannot say so (lane gs-fix-2:
    # `len(slots) > 0` dropped input 0's slot, the run then read host address
    # 0, and every metric program whose first buffer input was resident
    # segfaulted on the GPU install).
    var any_slot = False
    var resident = xprep_resident_none()
    var resident_read = False
    var store_read = False
    try:
        for i in range(len(inputs)):  # driver-loop: over the program's buffer inputs
            var value = inputs[i]
            var size_i = Int(py=value.size)
            var slot = given[i] if len(given) > 0 else -1
            if slot >= 0 and not route.store:
                raise Error("RuntimeError: x_metrics: a door's resident input needs an image with a resident store")
            # a door temporary (`temps`) is copied, never kept resident
            if slot == -1 and size_i > 0 and route.store and not metric_input_temp(temps, i):
                var rows = _is_rows(value, context)
                # The store entry is resolved only inside a scope or for a
                # DeviceRows input (two entry calls and a table read), once
                # per run; outside both a host input costs one scope read.
                if not resident_read:
                    resident_read = True
                    var scope = metric_scope_word(context)
                    if scope >= 0:
                        # an x_prep image that is not connected raises in
                        # words here (lane vdf-xm-wire2), never the host route
                        ins.store = Optional[EntryRef](metric_store_ref(route.program))
                        store_read = True
                        resident = metric_resident_of(scope, ins.store.value())
                if rows and not store_read:
                    ins.store = Optional[EntryRef](metric_store_ref(route.program))
                    store_read = True
                if not ins.store:
                    pass  # outside resident() and not a DeviceRows: a host input, copied as before
                elif rows:
                    slot = metric_rows_gather(value, ins.store.value(), ins.owned, resident, context)
                elif resident.keeps(False, size_i):
                    var keep = metric_reads_source(src, args, i, value)
                    if keep is not None:
                        slot = resident.slot(keep, Int(py=classical_address(keep)), size_i)
            if slot >= 0 and not any_slot:
                ins.slots = List[Int](length=i, fill=-1)
                any_slot = True
            if any_slot:
                ins.slots.append(slot)
            if size_i == 0:
                ins.addresses.append(0)
                ins.sizes.append(0)
                continue
            if slot >= 0:
                ins.addresses.append(0)
            else:
                if _is_rows(value, context):
                    value = _values(value, context, True)
                ins.addresses.append(Int(py=classical_address(value)))
            ins.sizes.append(size_i)
            ins.held.append(value)
    except error:
        var cleanup = metric_inputs_release(ins)
        if cleanup.byte_length() > 0:
            raise metric_inputs_cleanup_error(error, cleanup)
        raise error
    return ins^


def metric_inputs_release(ins: MetricInputsPin) -> String:
    """Free the slots the UNPACK put or gathered (newest first); failure
    text, never raises."""
    return metric_store_release(ins.store.value(), ins.owned) if ins.store else String()


def metric_inputs_cleanup_error(error: Error, cleanup: String) -> Error:
    """The words of a failed UNPACK or RUN whose slot release also failed (a
    cleanup failure replaces the run's own error, Python's `finally`)."""
    _drop_pending(error)
    return Error("RuntimeError: x_metrics operation failed: " + String(error) + "; cleanup also failed: " + cleanup)


def metric_entry_run(ins: MetricInputsPin, entry: EntryRef, operation: Int, addresses: Int, address_count: Int,
                     ints: Int, int_count: Int, floats: Int, float_count: Int) raises -> Int:
    """RUN of a family entry over UNPACKed inputs (lane typed-core-L8): one
    `entry_ref_call` with the GIL released (as `metrics_run_plan_slots`
    released it around the program run), then the slots released. The
    caller holds `ins` and its request spans across the call."""
    var answer = 0
    try:
        with GILReleased(Python()):
            answer = entry_ref_call(entry, operation, addresses, address_count, ints, int_count, floats, float_count)
    except error:
        var cleanup = metric_inputs_release(ins)
        if cleanup.byte_length() > 0:
            raise metric_inputs_cleanup_error(error, cleanup)
        raise error
    var cleanup = metric_inputs_release(ins)
    if cleanup.byte_length() > 0:
        raise Error("RuntimeError: x_metrics slot cleanup failed: " + cleanup)
    return answer


struct MetricRoutePin(Movable):
    """A typed program route (bindings/arena_prog_run.mojo `MetricRoute`) and
    the Python owners of its connection, held by the UNPACK for the
    operation (lane bm-meta-3, 2026-11-23)."""

    var route: MetricRoute
    var provider: PythonObject
    var entries: PythonObject

    def __init__(out self, route: MetricRoute, provider: PythonObject, entries: PythonObject):
        self.route = route
        self.provider = provider
        self.entries = entries


def metric_route_of(entries: PythonObject) raises -> MetricRoutePin:
    """UNPACK of the program runner of one connected x_metrics image
    (`entries`): its program entry (connected once per factory) and the two
    range routes. The one place they are read for every runner."""
    var provider = neural_descriptor_connect_factory_once(entries["metrics_program_native_api_v1"],
        String(METRICS_PROGRAM_ABI), MP_OPERATION_COUNT)
    var entry = provider.downcast_value_ptr[NeuralDescriptorProvider]()[].record[0].entry
    # TOMBSTONE: MOJOLEARN_ARENA_RANGES (unmeasured run-time arm; the ranges runner is the only route where the image has it) deleted 2026-12-02 by lane/owed-deletions; code recoverable at 91975fa5b4.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_ARENA_RANGES.patch
    var ranges = py_get(entries, "x_metrics_run_ranges") is not None
    var output_ranges = py_get(entries, "x_metrics_run_out") is not None
    # The image's resident input store (lane vdf-xm-transport): read once
    # here, never per input.
    var store = ranges and (native_descriptor_call(entry, MP_CAPABILITIES, [], [], []) & MP_HAS_STORE) != 0
    return MetricRoutePin(MetricRoute(entry, ranges, output_ranges, store), provider, entries)


def metric_route_entries(mode: PythonObject, context: PythonObject) raises -> PythonObject:
    """The x_metrics image of `mode` (connected): the entries a metric plan
    of the selected mode runs on."""
    classical_connect_numpy(context)
    return _family_entries(mode, "x_metrics", context)


# ---------------------------------------------------------------- the door


def arena_prog_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    try:
        var call = PythonObject(from_borrowed=args_ptr)
        var prog = call[0]
        var operation = String(call[1])
        var args = call[2]
        var context = call[3]
        classical_connect_numpy(context)
        if py_type(prog) is not context["prog_class"]:
            raise Error("TypeError: arena program run requires its connected program class")
        var result = PythonObject(None)
        if operation == "x_prep_run":
            result = _prep_run(prog, args[0], context)
        # TOMBSTONE: the "x_metrics_run" arm (Python `_expansion_metrics._Prog` programs; every x_metrics program
        # is now built and run natively through `_metrics_run_plan`/`_metrics_run`, and x_metrics connects no
        # Python program class) deleted 2026-11-11 by lane pyout-metrics-cnn; code recoverable at 6f82d0255d.
        else:
            raise Error("ValueError: unknown native arena program operation")
        return result.steal_data()
    except error:
        var message = String(error)
        if message.startswith("ImportError:"):
            return raise_python_exception(error_without_class(error, "ImportError"), ExceptionType("PyExc_ImportError"))
        if message.startswith("AttributeError:"):
            return raise_python_exception(error_without_class(error, "AttributeError"), ExceptionType("PyExc_AttributeError"))
        if message.startswith("AssertionError:"):
            return raise_python_exception(error_without_class(error, "AssertionError"), ExceptionType("PyExc_AssertionError"))
        if message.startswith("IndexError:"):
            return raise_python_exception(error_without_class(error, "IndexError"), ExceptionType("PyExc_IndexError"))
        if (message == PYTHON_ERROR_PENDING or message.startswith("ValueError:") or message.startswith("TypeError:")
                or message.startswith("RuntimeError:") or message.startswith("NotImplementedError:")
                or message.startswith("OverflowError:")):
            return optimizer_python_error(error)
        return raise_python_exception(error_without_class(error, "RuntimeError"), ExceptionType("PyExc_RuntimeError"))
