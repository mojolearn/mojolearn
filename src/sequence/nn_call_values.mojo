# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A MEMBER CALL'S VALUES AND OUTPUTS, THE FOUR SMALL HELPERS (lane w58-finish, 2026-12-13): `_value_handle`,
`_value_id`, `nn_put_id` and `nn_put_copy`, moved word for word out of sequence/nn_graph_layer_member.mojo, which
imports them back (sequence/nn_layer_member.mojo and every other importer of that module find them where they did).
They read a final value of a `MemberCall` (a Session handle, a tensor id) and write one output of it (a tensor id, a
copied float32 field); each is called a handful of times per public method call, never inside a row or element loop.
A leaf: it imports the member ABI, the schema value and the result field (the floor) and nothing of the graph layers,
so a member that only reads ids and writes ids (training/generator_member.mojo) does not compile the GCN, SAGE, MoE
and Embedding layer member beside them. Direct calls of plain functions, as before; no seam, no table, no state."""
from std.memory import unsafe_memcpy
from core.abi.abi_core import MemberCall
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I64, MEMBER_DTYPE_MASK
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_NONE, SCHEMA_VALUE_ESTIMATOR
from core.result_array import ResultArray

comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _IP = MutPointer[Int, MutUntrackedOrigin]
comptime _VP = MutPointer[SchemaValue, MutUntrackedOrigin]
comptime _RESULTS = MutPointer[List[ResultArray], MutUntrackedOrigin]
comptime _CSTR = MutPointer[UInt8, MutUntrackedOrigin]
comptime _CallP = MutPointer[MemberCall, MutUntrackedOrigin]


def nn_put_copy(call: _CallP, var name: String, src: List[Float32], rows: Int, cols: Int) raises:
    """A RESULT field holding a COPY of `src` (state_dict / parameters return copies, as the doors do)."""
    if call[].result_sink == 0:
        return
    var count = rows * (cols if cols > 0 else 1)
    var data = List[UInt8](length=count * 4, fill=0)
    if count > 0:
        unsafe_memcpy(dest=data.unsafe_ptr(), src=_CSTR(unsafe_from_address=Int(src.unsafe_ptr())), count=count * 4)
    var field = ResultArray(name^, MEMBER_F32, 2 if cols > 0 else 1, rows, cols, data^)
    _RESULTS(unsafe_from_address=call[].result_sink)[].append(field^)


def _value_handle(call: _CallP, k: Int) -> Int:
    """The state handle of final value k when it is an ESTIMATOR (a Session), else 0."""
    if call[].values == 0 or k >= call[].value_count:
        return 0
    ref v = _VP(unsafe_from_address=call[].values)[unsafe_offset=k]
    if v.kind != SCHEMA_VALUE_ESTIMATOR:
        return 0
    return Int(v.integer)


def _value_id(call: _CallP, k: Int) -> Int:
    """The tensor id of final value k (C52 "type": "tensor"), 0 when None or not given."""
    if call[].values == 0 or k >= call[].value_count:
        return 0
    ref v = _VP(unsafe_from_address=call[].values)[unsafe_offset=k]
    if v.kind == SCHEMA_VALUE_NONE:
        return 0
    return Int(v.integer)


def nn_put_id(call: _CallP, k: Int, var name: String, id: Int) raises:
    """A tensor id output (C55 kind "tensor"): into dst k (int64, or float64 as Python's int read as a double), else
    a rank-0 int64 RESULT field `name` (autograd/session_op_admit.mojo `SessionSink.put_int`'s form)."""
    if call[].dsts != 0 and k < call[].dst_count:
        var at = _IP(unsafe_from_address=call[].dsts)[unsafe_offset=k]
        if at != 0:
            var dtype = (Int(_I64P(unsafe_from_address=call[].dst_dtypes)[unsafe_offset=k]) & MEMBER_DTYPE_MASK
                         if call[].dst_dtypes != 0 else MEMBER_I64)
            if dtype == MEMBER_I64:
                _I64P(unsafe_from_address=at)[unsafe_offset=0] = Int64(id)
                return
            if dtype == MEMBER_F64:
                _F64P(unsafe_from_address=at)[unsafe_offset=0] = Float64(id)
                return
            raise Error("TypeError: mojolearn core: the output " + name + " is an int64 (a tensor id); its dst dtype "
                + "is MOJOLEARN_DTYPE_I64 or _F64")
    if call[].result_sink == 0:
        return
    var data = List[UInt8](length=8, fill=0)
    _I64P(unsafe_from_address=Int(data.unsafe_ptr()))[unsafe_offset=0] = Int64(id)
    var field = ResultArray(name^, MEMBER_I64, 0, 1, 0, data^)
    _RESULTS(unsafe_from_address=call[].result_sink)[].append(field^)
