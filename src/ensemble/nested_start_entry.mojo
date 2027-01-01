# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ESTIMATOR A BOOSTING STARTS FROM (lane w1072): the entry core/nested_start.mojo calls through the late-bound slot
(its module note says why, and who owns the fitted copy). Every operation is a body another holder of estimators runs:
the clone is scikit-learn's of a state (core/member_meta_archive.mojo `meta_clone`), its fit the one of a held state
(core/held_state_fit.mojo, the conformal classes'), its answer the one of a nested member (core/nested_answer.mojo,
RANSACRegressor's), its hold and release the state table's. The device's lock is held by the holder's call and nests
(core/device_work_lock.mojo).

The causal learners' models (causal/given_models.mojo) are fitted and asked by the same operations.

Once per fit, call, copy or free of an estimator that has one inside; nothing per tree or row here. No state."""
from core.device_route import DEVICE_CPU
from std.memory import bitcast
from core.held_state_fit import held_state_fit, state_fit_reads_y
from core.abi.abi_core import MemberCall, MemberMatrix, MEMBER_CAN_SAMPLE_WEIGHT
from core.member_dtypes import MEMBER_F32, MEMBER_I32
from core.abi.abi_core import MEMBER_GIL_FREE, MEMBER_STATE_LOCKED
from core.abi.abi_core import MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA
from core.abi.abi_finite import MEMBER_X_NONFINITE
from core.abi.abi_nested import member_call_staged
from core.member_codes_there import member_codes_leave, member_codes_there
from core.member_convert import member_convert
from core.io.io_core import (
    MemberHandoff, member_device_x, member_handoff_home, member_handoff_write_list, member_handoff_route,
    member_word_view, member_words_view,
)
from core.io.io_columns import member_handoff_columns
from core.io.io_answer import member_handoff_labelled
from core.abi.abi_residency import MEMBER_DEVICE_W_FIT
from core.member_host_make import member_host_mask
from core.member_label_one import member_label_class_number
from core.member_predict_dst import MemberLeft
from core.member_families import MEMBER_FAMILY_ENSEMBLE
from core.host_door_api import member_host_call_result
from core.member_host_params import member_host_caller_handles, member_host_named_state
from core.member_meta_archive import _mint_kept, meta_clone, meta_lend_grid, meta_renews_callers
from core.member_schema_index_names import SCHEMA_INDEX_LINEARREGRESSION, SCHEMA_INDEX_LOGISTICREGRESSION  # `_linear`
from core.member_schema_text import schema_float_repr
from core.member_schema_types import SchemaValue, SCHEMA_ESTIMATOR_CLASSIFIER
from core.member_schema_types import (
    SCHEMA_VALUE_BOOL, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_INT, SCHEMA_VALUE_NONE, SCHEMA_VALUE_TEXT,
)
from core.member_state_drop import member_state_free_made, member_state_let_go
from core.member_state_entry import MemberStatePtr, member_state_find, MEMBER_STATE_LIBRARY
from core.member_state_table import (
    member_state_find_held, member_state_hold_held, member_state_hold_more, member_state_mark_owned,
)
from core.meta_words import meta_admit_renews
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_entry
from core.nested_answer import nested_answer_into
from core.nested_start import (
    NESTED_ANSWER_MISSING, NESTED_ANSWER_PROBABILITIES,
    NESTED_LINEAR_LOGISTIC, NESTED_LINEAR_WORDS, NESTED_START_ANSWER, NESTED_START_APART, NESTED_START_COPY, NESTED_START_DROP,
    NESTED_START_FIT, NESTED_START_HOLD, NESTED_START_LINEAR, NESTED_START_MASK, NESTED_START_OPEN,
    NESTED_START_SLOTS, NESTED_SLOT_TARGETS, NESTED_SLOT_WEIGHTS,
)
# lane w1443: the fits of a set
from core.nested_start import NESTED_START_SET, NESTED_START_TOGETHER, NestedFitSetAt, nested_fit_set_run
from core.abi.abi_reads import MEMBER_READS_MEMBERS
from core.result_array import ResultArray
from ensemble.meta_admit_result import meta_fitted_clone_shaped


def _clone(handle: Int) raises -> Int:
    """An unfitted copy of the caller's estimator with its settings as they are now (a set_params that waits for a fit
    counts), a state of this file's caller. A meta-estimator that reads its search's own state at each fit is made by
    name over the very states it holds, which the copy holds too."""
    var src = member_state_find_held(handle)
    if src[].library != MEMBER_STATE_LIBRARY:
        raise Error("NotImplementedError: mojolearn: " + src[].record.name + " was made for another device or "
            + "numeric mode than the estimator that fits a copy of it; make both with the same device and numeric_mode")
    if not src[].record.named():
        raise Error("ValueError: mojolearn core C API: the estimator to fit a copy of is a state made by "
            + "mojolearn_member_new; make it by name")
    if src[].record.pending != 0:
        src = member_state_find(src[].record.pending)
    if src[].plan.family == MEMBER_FAMILY_ENSEMBLE and meta_renews_callers(src[].plan, src[].record):
        var made = member_host_named_state(src[].record.index, src[].record.keys, src[].record.values)
        meta_lend_grid(made.record, src[].record)
        var clone = _mint_kept(made^)
        member_state_hold_more(member_state_find(clone), member_host_caller_handles(src[].record))
        return clone
    # (the settings hand-over makes any other class's nested estimators anew, and they are the copy's own)
    return _mint_kept(meta_clone(src[].plan, src[].record, src[].state))


def _apart(handle: Int) raises -> Bool:
    """Whether copies of the estimator may be made, fitted, asked and freed on several host threads at once: a CPU
    estimator whose kind answers from several threads (MEMBER_GIL_FREE, no lock of its own) and is copied by its named
    values alone. Not a meta-estimator or a class with an estimator inside, whose copy or fit runs an admission under the
    process lock its caller's thread holds; not a state with listed folds or a grid, which a copy takes through the
    settings file; not one that draws from a RandomStream, whose draws follow the fits' order. Once per fit or interval."""
    var src = member_state_find_held(handle)
    if src[].library != MEMBER_STATE_LIBRARY:
        return False
    if src[].record.pending != 0:
        src = member_state_find(src[].record.pending)
    ref record = src[].record
    if (src[].plan.family == MEMBER_FAMILY_ENSEMBLE or src[].plan.route.device != DEVICE_CPU
            or (record.mask & MEMBER_GIL_FREE) == 0 or (record.mask & MEMBER_STATE_LOCKED) != 0 or record.seeds != 0
            or len(record.devices) > 0 or len(record.grid_keys) > 0 or len(record.fold_train_ends) > 0
            or len(record.fold_test_ends) > 0):
        return False
    for k in range(len(record.values)):  # small-loop(the state's named values)
        if len(record.values[k].handles) > 0:
            return False
    return True


def _slots(handle: Int) raises -> Int:
    """NESTED_START_SLOTS: by what the estimator answers of its fit and the rule of a y in a slot, on a route that has the
    hand-off store."""
    var src = member_state_find_held(handle)
    if src[].record.pending != 0:
        src = member_state_find(src[].record.pending)
    var mask = member_host_mask(src[].plan, src[].state)
    if (not member_handoff_route(src[].plan.route) or not member_device_x(mask, MEMBER_OP_FIT)
            or not state_fit_reads_y(src, mask)):
        return 0
    return NESTED_SLOT_TARGETS | (NESTED_SLOT_WEIGHTS if (mask & MEMBER_DEVICE_W_FIT) != 0 else 0)


def _together(handle: Int) raises -> Bool:
    """NESTED_START_TOGETHER: by what the kind said of itself when the state was made; not a meta-estimator, whose fits are
    its members', nor a CPU estimator, whose fits run a core each (`_apart`)."""
    var src = member_state_find_held(handle)
    if src[].record.pending != 0:
        src = member_state_find(src[].record.pending)
    return (src[].plan.family != MEMBER_FAMILY_ENSEMBLE and src[].plan.route.device != DEVICE_CPU
            and (src[].record.reads & MEMBER_READS_MEMBERS) != 0)


def _set(address: Int) raises:
    """NESTED_START_SET (core/nested_start.mojo THE FITS OF A SET): the set's next fit, made by `_fit`. Where it came to its
    member call, every fit behind it was made ready inside that call, and the members were asked there; where it did not, it
    is over, and the next follows. With none left to make ready, the members that stand at their calls are asked."""
    var fits = NestedFitSetAt(unsafe_from_address=address)
    while fits[].at < len(fits[].estimators):  # driver-loop: over the set's fits not made ready yet
        var i = fits[].at
        fits[].at += 1
        var ready = len(fits[].calls)
        try:
            var made = _fit[True](fits[].estimators[i], fits[].x[i], fits[].y[i], fits[].weights[i], fits[].rows[i], fits[].cols[i],
                            fits[].classes[i], address)
            fits[].fitted[i] = made
        except error:
            fits[].errors[i] = String(error)
        if len(fits[].calls) > ready:
            return
    if not fits[].ran:
        fits[].ran = True
        nested_fit_set_run(address)


def _fit[OF_SET: Bool = False](handle: Int, x: Int, y: Int, weights: Int, n: Int, d: Int, classes: Int,
                               fits: Int = 0) raises -> Int:
    """OF_SET: a fit that is one of the set at address `fits` (`_set`); else a fit of its own."""
    var clone = _clone(handle)
    try:
        var entry = member_state_find(clone)
        if weights != 0 and (entry[].record.mask & MEMBER_CAN_SAMPLE_WEIGHT) == 0:
            # scikit-learn's words (sklearn/ensemble/_gb.py `fit`)
            raise Error("ValueError: The initial estimator " + entry[].record.name + " does not support sample weights.")
        var rows = member_word_view(x, n, d)
        var home = List[Float32]()
        if x < 0 and not member_device_x(entry[].record.mask, MEMBER_OP_FIT):
            home = member_handoff_home(entry[].plan.route, rows)  # (counted: this estimator fits host rows only)
            rows = member_words_view(home, n, d)
        # (audit w1090da) y and the weights as the caller's fit has them, host words or a slot's: the host door keeps a
        # slot where this estimator reads one and brings it home, counted, where it does not (core/member_host_door.mojo
        # `_fit_steps`). A meta-estimator admitted again at each fit reads y before that door (core/held_state_fit.mojo):
        # (lane w1196) one whose admission reads y in a slot is given the slot, any other host words
        var targets = member_word_view(y, n, 1)
        targets.dtype = MEMBER_I32 if classes > 0 else MEMBER_F32
        var y_home = List[Float32]()
        if y < 0 and meta_admit_renews(entry[].plan) and (len(home) > 0 or not state_fit_reads_y(
                entry, entry[].record.mask)):
            y_home = member_handoff_home(entry[].plan.route, targets)
            targets = MemberMatrix(member_words_view(y_home, n, 1).data, n, 1, targets.dtype)
        var given = member_word_view(weights, n, 1) if weights != 0 else MemberMatrix()
        held_state_fit[OF_SET](entry, rows, targets, given, List[String](), List[SchemaValue](), fits)
        _ = len(home)  # read through its view by the fit above
        _ = len(y_home)
    except error:
        member_state_free_made(clone)
        raise error^
    return _held(clone)


def _held(clone: Int) raises -> Int:
    """The state `clone` this file made, held once: its last holder's release frees it."""
    if not member_state_hold_held(clone):
        member_state_free_made(clone)
        raise Error("RuntimeError: mojolearn core: the copy of a nested estimator could not be held")
    member_state_mark_owned(clone)
    return clone


def _linear(which: Int, f: List[Float64]) raises -> Int:
    """An unfitted linear model with these settings, every other one its default."""
    var intercept = f[3] if which == NESTED_LINEAR_LOGISTIC else f[0]
    var keys: List[String] = ["fit_intercept"]
    var values = List[SchemaValue]()
    values.append(SchemaValue(SCHEMA_VALUE_BOOL, intercept, String("True") if intercept != 0.0 else String("False")))
    if which == NESTED_LINEAR_LOGISTIC:
        keys.append("C")
        values.append(SchemaValue(SCHEMA_VALUE_FLOAT, f[0], schema_float_repr(f[0])))
        keys.append("tol")
        values.append(SchemaValue(SCHEMA_VALUE_FLOAT, f[1], schema_float_repr(f[1])))
        keys.append("max_iter")
        values.append(SchemaValue(SCHEMA_VALUE_INT, f[2], String(Int(f[2]))))
        keys.append("penalty")
        if f[4] == 0.0:
            values.append(SchemaValue(SCHEMA_VALUE_NONE, 0.0, String("None")))
        elif f[4] == 2.0:
            values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("l2")))
        else:
            values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("l1")))
            keys.append("solver")  # (the default one takes no l1 penalty; None is the library's choice, OWL-QN)
            values.append(SchemaValue(SCHEMA_VALUE_NONE, 0.0, String("None")))
        return _held(_mint_kept(member_host_named_state(SCHEMA_INDEX_LOGISTICREGRESSION, keys, values)))
    return _held(_mint_kept(member_host_named_state(SCHEMA_INDEX_LINEARREGRESSION, keys, values)))


def _labels_there(entry: MemberStatePtr, rows: MemberMatrix, dst: Int, mut crossed: Int) raises -> Bool:
    """`_labels_answer` of the rows of a slot's view into the slot `dst` names (lane w1196): the member's class codes left on
    the device, and each one's class read there, rounded once to float32 as the host's conversion rounds it. False, and
    nothing answered, for a classifier that leaves no codes in a slot, whose classes are texts, or that answers a label its
    fit did not hold (a radius classifier's outlier label): the host answers, or refuses."""
    var mask = member_host_mask(entry[].plan, entry[].state)
    if not member_device_x(mask, MEMBER_OP_PREDICT) or not member_codes_leave(mask) or len(entry[].record.labels) != 1:
        return False
    ref labels = entry[].record.labels[0]
    if labels.is_text():
        return False
    var table = List[Int32](capacity=labels.count())
    for c in range(labels.count()):  # small-loop(the classes)
        table.append(bitcast[DType.int32](Float32(member_label_class_number(labels, c))))
    var ask = member_call_staged(entry[].plan, entry[].state)
    ask.x = rows
    var codes = MemberLeft(member_codes_there(entry[].plan, ask, rows.rows, labels.count(), mask))
    var said = MemberLeft(MemberHandoff())
    try:
        said.slot = member_handoff_labelled(codes.slot, False, table, MEMBER_F32)
    except:
        return False
    _ = codes.slot.given()  # read by the launch above
    member_handoff_columns(entry[].plan.route, said.slot.view(), [Int32(0)], member_word_view(dst, rows.rows, 1), 0, 1.0)
    _ = said.slot.given()  # read by the copy above
    crossed = ask.crossed
    return True


def _labels_answer(entry: MemberStatePtr, x: Int, n: Int, d: Int, dst: Int, told: Int) raises -> Int:
    """The predictions of a CLASSIFIER a regressor starts from, whose member answers class codes: its classes themselves,
    as its public predict answers them, float32 at `dst`: read through the codes where X and the answer lie in slots
    (`_labels_there`), else on the host."""
    var route = entry[].plan.route
    var rows = member_word_view(x, n, d)
    var home = List[Float32]()
    var crossed = 0
    if x < 0 and dst < 0 and _labels_there(entry, rows, dst, crossed):
        return crossed
    if x < 0:
        home = member_handoff_home(route, rows)
        rows = member_words_view(home, n, d)
        crossed += 1
    var call = MemberCall(route, entry[].state)
    call.x = rows
    call.flags |= told
    var kept = List[ResultArray]()
    member_host_call_result(entry[].plan, entry[].record, MEMBER_OP_PREDICT, call, List[String](), List[SchemaValue](),
                            kept)
    if len(kept) == 0 or kept[0].rows != n or max(kept[0].cols, 1) != 1:
        raise Error("ValueError: " + entry[].record.name + " does not predict one value a row, which a boosting's init "
            + "must")
    # (the one address read of this file: a RESULT array's bytes and the caller's word are addresses to `member_convert`)
    var answer = List[Float32](length=n if dst < 0 else 0, fill=Float32(0.0))
    member_convert(Int(kept[0].data.unsafe_ptr()), kept[0].dtype, 1, Int(answer.unsafe_ptr()) if dst < 0 else dst,
                   MEMBER_F32, n, 1, False)
    _ = len(kept)  # read through its address above
    if dst < 0:
        member_handoff_write_list(route, member_word_view(dst, n, 1), answer)
        crossed += 1
    _ = len(home)
    return crossed + call.crossed


def _answer(fitted: Int, x: Int, n: Int, d: Int, cols: Int, how: Int, dst: Int) raises -> Int:
    """`how`: NESTED_ANSWER_*'s bits."""
    var entry = member_state_find_held(fitted)
    var probabilities = (how & NESTED_ANSWER_PROBABILITIES) != 0
    var told = MEMBER_X_NONFINITE if (how & NESTED_ANSWER_MISSING) != 0 else 0
    if not probabilities and entry[].record.role == SCHEMA_ESTIMATOR_CLASSIFIER:
        return _labels_answer(entry, x, n, d, dst, told)
    return nested_answer_into(entry[].plan, entry[].state, entry[].record.name,
                              MEMBER_OP_PREDICT_PROBA if probabilities else MEMBER_OP_PREDICT, x, n, d, cols, dst, told)


def _copy(fitted: Int) raises -> Int:
    var entry = member_state_find_held(fitted)
    ref record = entry[].record
    return meta_fitted_clone_shaped(record.index, record.keys, record.values, entry[].plan, entry[].state, record.labels,
                                    record.fitted_shape, record.y_dtype)


def _operation(op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    if op == NESTED_START_SET and len(a) == 1 and len(p) == 0 and len(f) == 0:  # (lane w1443)
        _set(a[0])
        return 0
    var addresses = 3 if op == NESTED_START_FIT else (2 if op == NESTED_START_ANSWER else 0)
    var ints = 4 if op == NESTED_START_FIT else (5 if op == NESTED_START_ANSWER else 1)
    var floats = 0
    if op == NESTED_START_LINEAR and len(p) == 1:
        floats = NESTED_LINEAR_WORDS if p[0] == NESTED_LINEAR_LOGISTIC else 1
    if len(a) != addresses or len(p) != ints or len(f) != floats:
        raise Error("mojolearn: internal error (please report it): a nested estimator's call names it and its words")
    if op == NESTED_START_FIT:
        return _fit(p[0], a[0], a[1], a[2], p[1], p[2], p[3])
    if op == NESTED_START_ANSWER:
        return _answer(p[0], a[0], p[1], p[2], p[3], p[4], a[1])
    if op == NESTED_START_COPY:
        return _copy(p[0])
    if op == NESTED_START_OPEN:
        return _held(_clone(p[0]))
    if op == NESTED_START_LINEAR:
        return _linear(p[0], f)
    if op == NESTED_START_MASK:
        return member_state_find_held(p[0])[].record.mask
    if op == NESTED_START_SLOTS:
        return _slots(p[0])
    if op == NESTED_START_APART:
        return 1 if _apart(p[0]) else 0
    if op == NESTED_START_TOGETHER:
        return 1 if _together(p[0]) else 0
    if op == NESTED_START_HOLD:
        if not member_state_hold_held(p[0]):
            raise Error("ValueError: mojolearn: the boosting state names a fitted init estimator that is gone")
        member_state_mark_owned(p[0])
        return 0
    if op == NESTED_START_DROP:
        var one: List[Int] = [p[0]]
        member_state_let_go(one^)
        return 0
    raise Error("mojolearn: internal error (please report it): a nested estimator has no operation " + String(op))


def nested_start_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The operations of core/nested_start.mojo (its words), by the entry body of core/nested_covariance.mojo's and
    core/nested_clusterer.mojo's entries."""
    return native_descriptor_entry(_operation, "boosting start", NESTED_LINEAR_WORDS, operation, aa, na, pp, np, ff, nf, result,
                                   context, sink)
