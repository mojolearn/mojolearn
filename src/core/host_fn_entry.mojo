# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE HOST MODEL FUNCTIONS (lane misc-a, 2026-12-07; docs/plans/C_LIBRARY_PASS3_SPEC.md 1.6 HOST, section 6 decision
(k)): host_model, host_predict and host_predict_proba (bindings/mojolearn/_host_common.py:447, :478, :496) in core,
Python-free, through the ONE load of a saved model (core/member_meta_archive.mojo `meta_model_load`, the body of
mojolearn_model_load: every format this library serves, a META file included) and the ONE call of a state whose
outputs the core sizes (core/member_host_door.mojo `member_host_call_result`, the body of mojolearn_member_call_named
with a RESULT asked). Nothing here reads an archive member or predicts: it reads the file, loads, calls, frees.

  HOST_FN_MODEL (0)          host_model(path): the file's bytes loaded on the CPU (MOJOLEARN_DEVICE_CPU, the Python
                             loaders' "CPU model"), minted into the C state table; the RESULT the entry mints holds it
                             as "model" with its family "model_family", answered as one (family, handle) row that
                             every adapter wraps as its model object (`_model_result`)
  HOST_FN_PREDICT (1)        host_predict(path, X): the loaded state's predict over X, its outputs kept in the RESULT
                             the entry mints (field "value": the predictions in the state's own dtype: labels as the
                             model's labels, values as float32), the state freed on every path
  HOST_FN_PREDICT_PROBA (2)  host_predict_proba(path, X): the same with predict_proba (a regressor refuses it in its
                             member's words, as Python's host model has no predict_proba)

THE REQUEST (descriptor; every word borrowed for the call):
  addresses (HOST_FN_ADDRESSES): 0 the path's UTF-8 bytes (the layout's `texts`), 1 X (float32 n x k, cast once by
    the generic call), 2 unused (the entry mints its RESULT)
  ints (HOST_FN_INTS): 0 the path's byte count, 1 n, 2 k
THE RESULT WORD: the RESULT handle the entry minted (host_model's state row, the predicts' outputs).

The path is the caller's text (Python's os.fspath of a path-like); the core opens and reads the file (as the captured
programs' paths are read by usermodel/lower.mojo): a file that cannot be read is refused in Python's open() words.

CARE: once per call: one read of the file into one buffer, one load (its archive members decoded once), one call
(the member's own predict, parallel inside as its family is), one free. Nothing per row here. State: none (the loaded
state lives in the C state table until freed).
"""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_abi import MemberCall, MemberMatrix, MEMBER_F32, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA
from core.member_dtypes import MEMBER_I64
from core.member_meta_archive import meta_model_load
from core.member_state_ops import member_state_mint_made, member_state_free
from core.member_state_entry import member_state_find
from core.member_host_door import member_host_call_result
from core.member_schema_types import SchemaValue
from core.device_route import DEVICE_CPU
from core.result_store import ResultArray, result_mint
from core.fn_entry_kit import fn_text
from core.host_file_read import host_file_bytes

comptime HOST_FN_ABI = "mojolearn.host.functions.v1"
comptime HOST_FN_MODEL = 0
comptime HOST_FN_PREDICT = 1
comptime HOST_FN_PREDICT_PROBA = 2
comptime HOST_FN_OPERATION_COUNT = 3
comptime HOST_FN_ADDRESSES = 3
comptime HOST_FN_INTS = 3
comptime HOST_FN_FLOATS = 0
#: The operation list a later tool reads (code, public name, the float words' parameter).
comptime HOST_FN_OPERATIONS = "0 host_model -;1 host_predict -;2 host_predict_proba -"

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]



def host_model_handle(path: String) raises -> Int:
    """host_model(path): the saved model at `path` loaded on the CPU and minted into the C state table (the steps of
    mojolearn_model_load: `meta_model_load`, then the one mint). Its handle."""
    var bytes = host_file_bytes(path)
    var made = meta_model_load(Int(bytes.unsafe_ptr()), len(bytes), DEVICE_CPU)
    _ = len(bytes)  # read through its address by the load above
    return member_state_mint_made(made^)




def _i64_one(name: String, value: Int) -> ResultArray:
    var data = List[UInt8](length=8, fill=UInt8(0))
    MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(data.unsafe_ptr()))[] = Int64(value)
    return ResultArray(name.copy(), MEMBER_I64, 1, 1, 0, data^)


def _model_result(handle: Int) raises -> Int:
    """host_model's RESULT: the loaded state as the fields "model" (its handle) and "model_family" (its family), which
    the function call answers as the one (family, handle) row every adapter wraps as its model object
    (core/member_result.mojo `member_result_state_rows`). Was the bare handle as the RESULT word: no adapter but C knew
    its family, so Python and every other language answered an int no call takes and nothing freed. The state is freed
    when the RESULT cannot be made."""
    try:
        var family = member_state_find(handle)[].family
        var fields = List[ResultArray]()
        fields.append(_i64_one(String("model"), handle))
        fields.append(_i64_one(String("model_family"), family))
        return result_mint(-1, fields^)
    except error:
        _free(handle)
        raise error^


def _free(handle: Int):
    """Free a state this entry loaded (its family read from the table); its refusal is dropped (the call's own
    refusal, or none, is the one reported). 0: nothing."""
    if handle == 0:
        return
    try:
        member_state_free(member_state_find(handle)[].family, handle)
    except:
        pass


def _predict(path: String, x: Int, n: Int, k: Int, operation: Int) raises -> Int:
    """host_predict / host_predict_proba: load, the state's method over X with every output kept by the core
    (`member_host_call_result`), free on every path. The RESULT handle of the outputs (the first named "value")."""
    var handle = host_model_handle(path)
    var kept = List[ResultArray]()
    try:
        var entry = member_state_find(handle)
        var call = MemberCall(entry[].plan.route, entry[].state)
        call.x = MemberMatrix(x, n, k, MEMBER_F32)
        call.y = MemberMatrix()
        call.weights = MemberMatrix()
        call.dst = MemberMatrix()
        call.flags = 0
        member_host_call_result(entry[].plan, entry[].record, operation, call, List[String](), List[SchemaValue](),
                                kept)
    except error:
        _free(handle)
        raise error^
    _free(handle)
    if len(kept) > 0:
        kept[0].name = String("value")
    return result_mint(-1, kept^)


def host_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The host model functions' entry (module note)."""
    try:
        if na != HOST_FN_ADDRESSES or np != HOST_FN_INTS or nf != HOST_FN_FLOATS or not aa or not pp or not result:
            raise Error("RuntimeError: host model function entry: the request layout differs")
        if operation < 0 or operation >= HOST_FN_OPERATION_COUNT:
            raise Error("RuntimeError: unknown host model function " + String(operation))
        var a = _IntP(unsafe_from_address=aa)
        var q = _IntP(unsafe_from_address=pp)
        var path = fn_text(a[0], q[0])
        var word = 0
        if operation == HOST_FN_MODEL:
            word = _model_result(host_model_handle(path))
        elif operation == HOST_FN_PREDICT:
            word = _predict(path, a[1], q[1], q[2], MEMBER_OP_PREDICT)
        else:
            word = _predict(path, a[1], q[1], q[2], MEMBER_OP_PREDICT_PROBA)
        _IntP(unsafe_from_address=result)[] = word
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
