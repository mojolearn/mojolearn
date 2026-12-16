# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""state_dict / load_state_dict of the recurrent models (LSTM / GRU / RNN regressors and classifiers) IN CORE (lane
lack-b2, 2026-12-07). Python-free.

The old package answered them in its door (bindings/recurrent_state_pyapi_door.mojo, operations `rnn_state_dict` /
`rnn_load_state_dict`): PyTorch's names of the recurrent layers (`weight_ih_l<k>[_reverse]`, `weight_hh_l<k>...`,
`bias_ih_l<k>...`, `bias_hh_l<k>...`; no bias names with bias=False, their zero slots kept) and `head.weight` /
`head.bias`, in packing order, from the core's one layout function (sequence/recurrent_state_run.mojo
`recurrent_state_layout`). Here:

- `sequence_state_dict`: a RESULT whose fields are the named arrays, in that order, each with its own shape (the
  RESULT's field names are data: the layout's names), copied once from the state's params_ (export block FAMILY).
- `sequence_load_state_dict`: the call's keywords are the names, their values the arrays (C_LIBRARY_PASS3_SPEC.md
  dict-of-arrays: one keyword per entry); every named entry of the layout must be given with its shape (Python's
  KeyError / shape words), the extra names are ignored (as Python's dict lookups ignore them); the packed words go to
  the member in ONE call (sequence/sequence_member.mojo `_QUERY_LOAD_PARAMS`), after every array passed, so a bad one
  never partially replaces the model (the door's rule). The C path's values are numbers (no float64 refusal: the C
  value form has no dtype; each value is rounded to float32 as the door's admission rounds it).

THE C FORM (WIRING, core/member_host_door.mojo `member_host_call`): a SEQUENCE state's PREDICT query 3 (state_dict)
answers `sequence_state_dict`'s arrays into the call's RESULT; query 4 (load_state_dict) runs
`sequence_load_state_dict` with the call's keywords (the schema's "dict_keywords": any name), no member method view.

Cost: once per call: the layout (a handful of entries) and one copy of the P parameter words. Serial by nature (the
layout's entries; the copies are memcpy).
"""
from std.memory import unsafe_memcpy
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, MEMBER_OP_EXPORT, MEMBER_OP_PREDICT, MEMBER_FAMILY_QUERY,
    MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_F32, MEMBER_F64,
)
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_NUMBERS
from core.member_lent import lent_len, lent_f64_ptr
from core.result_array import ResultArray
from sequence.recurrent_state_run import recurrent_state_layout

# sequence/sequence_member.mojo's blocks and query (by number: that member is not on the host door's import path)
comptime _BLOCK_PARAMS = MEMBER_BLOCK_FAMILY
comptime _BLOCK_FORM = MEMBER_BLOCK_FAMILY + 8
comptime _QUERY_LOAD_PARAMS = 4
# the NEW words (core/schema/sequence.json): [1] cell (0 RNN tanh, 1 RNN relu, 2 LSTM, 3 GRU), [2] hidden_size,
# [3] num_layers; the constructor's fit option word 2: bias (1 / 0)
comptime _W_CELL = 1
comptime _W_HIDDEN = 2
comptime _W_LAYERS = 3
comptime _FIT_BIAS = 2


struct SequenceLayout(Movable):
    """The named layout of one fitted state (`recurrent_state_layout` with its directions and bias)."""
    var names: List[String]
    var dimensions: List[List[Int]]
    var counts: List[Int]
    var emitted: List[Bool]
    var total: Int

    def __init__(out self):
        self.names = List[String]()
        self.dimensions = List[List[Int]]()
        self.counts = List[Int]()
        self.emitted = List[Bool]()
        self.total = 0


def _export(plan: MemberPlan, state: Int, block: Int) raises -> MemberMatrix:
    var export = MemberCall(plan.route, state)
    export.block = block
    _ = member_call(plan.member, MEMBER_OP_EXPORT, export)
    return export.dst


def _layout(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> SequenceLayout:
    """The door's layout call (`recurrent_state_pyapi_door` :63-76): gates of the cell, hidden_size, num_layers,
    n_features_in_, n_outputs_ (the state's scalars [2] / [3]), its directions (the form block) and bias."""
    if not record.fitted:
        raise Error("NotFittedError: This " + record.name + " instance is not fitted yet. Call 'fit' with appropriate "
            + "arguments before using this estimator.")
    if len(record.words) <= _W_LAYERS:
        raise Error("RuntimeError: mojolearn core: " + record.name + " holds no recurrent NEW words")
    var cell = Int(record.words[_W_CELL])
    var gates = 4 if cell == 2 else (3 if cell == 3 else 1)
    var scalars = _export(plan, state, MEMBER_BLOCK_SCALARS)
    if not scalars.dense_host(MEMBER_F64) or scalars.rows * scalars.cols < 4:
        raise Error("RuntimeError: mojolearn core: a recurrent state's scalars are [n_iter, T, features, outputs, ...]")
    var s = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scalars.data)
    var features = Int(s[2])
    var outputs = Int(s[3])
    var form = _export(plan, state, _BLOCK_FORM)
    var dirs = 1
    if form.dense_host(MEMBER_F64) and form.rows * form.cols >= 1:
        dirs = 2 if Int(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=form.data)[0]) == 2 else 1
    var bias = not (len(record.fit_words) > _FIT_BIAS and record.fit_words[_FIT_BIAS] == 0.0 and _bias_given(record))
    var got = SequenceLayout()
    got.total = recurrent_state_layout(gates, Int(record.words[_W_HIDDEN]), Int(record.words[_W_LAYERS]), features,
                                       outputs, got.names, got.dimensions, got.counts, dirs, bias, got.emitted)
    return got^


def _bias_given(record: MemberSchemaRecord) -> Bool:
    """bias=False was given (its fit option word is 0 only then: the schema packs bias's truth, 1 by default; a state
    whose constructor packed no fit words has the default)."""
    for k in range(len(record.keys)):  # small-loop(the constructor's named values, once per call)
        if record.keys[k] == "bias":
            return True
    return False


def _bytes_of(at: Int, count: Int) -> List[UInt8]:
    var data = List[UInt8](length=4 * count, fill=UInt8(0))
    if count > 0:
        unsafe_memcpy(dest=data.unsafe_ptr(), src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=at),
                      count=4 * count)
    return data^


def sequence_state_dict(plan: MemberPlan, record: MemberSchemaRecord, state: Int,
                        mut result: List[ResultArray]) raises:
    """state_dict(): the named arrays of params_ in layout order, each a RESULT field of its own shape (module note)."""
    var layout = _layout(plan, record, state)
    var params = _export(plan, state, _BLOCK_PARAMS)
    if not params.dense_host(MEMBER_F32) or params.rows * params.cols != layout.total:
        raise Error("params_ size differs from the recurrent parameter layout")
    var offset = 0
    for i in range(len(layout.names)):  # driver-loop: over named parameter buffers
        if not layout.emitted[i]:
            offset += layout.counts[i]  # bias=False: an unnamed zero slot
            continue
        ref dims = layout.dimensions[i]
        var rows = dims[0]
        var cols = dims[1] if len(dims) > 1 else 0
        result.append(ResultArray(layout.names[i].copy(), MEMBER_F32, len(dims), rows, cols,
                                  _bytes_of(params.data + 4 * offset, layout.counts[i])))
        offset += layout.counts[i]


def sequence_load_state_dict(plan: MemberPlan, record: MemberSchemaRecord, state: Int, keys: List[String],
                             values: List[SchemaValue]) raises:
    """load_state_dict(state): every emitted layout entry from the keyword of its name (module note), checked first,
    then committed in one member call. Python's words: the missing name's KeyError, '<name>: shape differs from the
    recurrent parameter layout'."""
    var layout = _layout(plan, record, state)
    var packed = List[Float32](length=layout.total, fill=Float32(0))
    var offset = 0
    for i in range(len(layout.names)):  # driver-loop: over named parameter buffers
        if not layout.emitted[i]:
            offset += layout.counts[i]
            continue
        var at = -1
        for k in range(len(keys)):  # small-loop(the given names: a handful per layer)
            if keys[k] == layout.names[i]:
                at = k
                break
        if at < 0:
            raise Error("KeyError: '" + layout.names[i] + "'")
        ref value = values[at]
        if value.kind != SCHEMA_VALUE_ARRAY and value.kind != SCHEMA_VALUE_NUMBERS:
            raise Error("TypeError: recurrent state requires an exact dict or OrderedDict of native arrays")
        ref dims = layout.dimensions[i]
        var count = lent_len(value)
        # the given rank: a matrix (cols > 0) is rank 2, a vector rank 1 (the C value's form)
        var rank = 2 if (value.kind == SCHEMA_VALUE_ARRAY and value.cols > 0) else 1
        var same = rank == len(dims) and count == layout.counts[i]
        if same and rank == 2:
            same = value.cols == dims[1] and count // value.cols == dims[0]
        if not same:
            raise Error(layout.names[i] + ": shape differs from the recurrent parameter layout")
        var src = lent_f64_ptr(value)
        for j in range(count):  # small-loop(one named array's words: the door's float32 admission of them)
            packed[offset + j] = Float32(src[j])
        offset += layout.counts[i]
    var call = MemberCall(plan.route, state)
    call.flags = MEMBER_FAMILY_QUERY
    call.block = _QUERY_LOAD_PARAMS
    call.x = MemberMatrix(Int(packed.unsafe_ptr()), 1, layout.total)
    _ = member_call(plan.member, MEMBER_OP_PREDICT, call)
    _ = len(packed)  # read by the member through call.x above
