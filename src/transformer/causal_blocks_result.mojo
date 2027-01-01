# SPDX-License-Identifier: Apache-2.0
"""CausalLM.blocks AS ONE RESULT (lane core-state, 2026-12-07; docs/plans/NOT_IN_CORE_2026-12-07.md row 29): Python's
property `CausalLM.blocks` is the TUPLE of every layer's block. The generated Python adapter built it by calling the
hidden method `blocks(i)` n_layers times (template "python_tuple_property": a loop deciding the count and the
sequence in the adapter, Python only; the other adapters offered no tuple at all). The core now answers the whole
tuple in one call, through THE ONE FORM of a handle-valued attribute (capi `mojolearn_estimator_result`, decision (d)):

  causal_blocks_result(entry, handle) -> List[ResultArray]
      fields "blocks" (int64 [n_layers]: each a NEW NN_BLOCK state the caller owns, in layer order) and "family"
      (int64 [n_layers]: each handle's member family), as every handle-valued RESULT answers them

Each block is made by THE SAME BODY as `blocks(i)`: the member's query (transformer/causal_member.mojo LM_M_BLOCKS)
called through the admit call (core/member_host_door.mojo `member_host_admit_call`, the reader's finals: `index` = i)
and minted by THE ONE MINT of a state output (core/member_state_mint.mojo `member_state_outputs_plain`: the NN_BLOCK family's
route, the block HOLDS the model, "holds": "self"). So `result.blocks[i]` is what `blocks(i)` makes, bit for bit. A
refusal part-way frees the blocks already made.

The layer count is the member's own (its export block FAMILY+9, the attribute `n_layers` of core/schema/lm_causal.json),
read once.

Cost: once per read of the property; one member call and one mint per layer (the adapter's loop paid the same calls
plus one C crossing and one keyword packing each). Serial by nature: each block copies its layer's record in the
member's table (a lock per mint). Nothing per call of any other method.
"""
from core.abi.abi_core import MemberCall, member_call, MEMBER_OP_EXPORT, MEMBER_FAMILY_QUERY, MEMBER_BLOCK_FAMILY
from core.member_dtypes import MEMBER_I64
from core.host_door_api import member_host_admit_call
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_run import schema_method_find
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_INT
from core.member_state_mint import member_state_outputs_plain, member_state_free
from core.member_state_entry import MemberStatePtr
from core.result_store import ResultArray

# CAUSAL_BLOCKS_NAME (the RESULT attribute's name and the method whose body makes each item) moved unchanged to
# core/seam_front_words.mojo (lane untangle-front, 2026-12-09: the C root compares it before calling this module through
# core/seam_capi_results.mojo); imported back.
from core.seam_front_words import CAUSAL_BLOCKS_NAME
#: The member's export block of `n_layers` (transformer/causal_member.mojo `_export`: FAMILY+9).
comptime _N_LAYERS_BLOCK = MEMBER_BLOCK_FAMILY + 9


def causal_blocks_result(entry: MemberStatePtr, handle: Int) raises -> List[ResultArray]:
    """Every layer's block of the CausalLM state `handle` (whose table `entry` it is) as NEW states, in a RESULT's two
    fields (module note). Refused in Python's words for a state without the property."""
    if not entry[].record.named():
        raise Error("ValueError: mojolearn core C API: mojolearn_estimator_result reads the schema: the state was made "
            + "by mojolearn_member_new, not by name")
    ref e = schema_estimator_ref(entry[].record.index)[]
    var m = schema_method_find(e, String(CAUSAL_BLOCKS_NAME))
    if m < 0:
        raise Error("AttributeError: '" + e.name + "' object has no attribute 'blocks'")
    ref method = e.methods[m]
    var plan = entry[].plan.copy()
    var family = method.out_state_family[0] if len(method.out_state_family) > 0 else plan.family
    if family < 0:
        family = plan.family
    var ask = MemberCall(plan.route, entry[].state)
    ask.block = _N_LAYERS_BLOCK
    _ = member_call(plan.member, MEMBER_OP_EXPORT, ask)
    if not ask.dst.given():
        raise Error("RuntimeError: mojolearn core: " + e.name + " answered no layer count")
    var n = 0
    if ask.dst.dtype == MEMBER_I64:
        n = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=ask.dst.data)[unsafe_offset=0])
    else:
        n = Int(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=ask.dst.data)[unsafe_offset=0])
    var handles = List[Int](capacity=max(n, 0))
    var keys: List[String] = [String("index")]
    try:
        for i in range(n):  # driver-loop: over the model's layers (one block state each)
            var values = List[SchemaValue]()
            values.append(SchemaValue(SCHEMA_VALUE_INT, Float64(i), Int64(i), String("")))
            var call = MemberCall(plan.route, entry[].state)
            call.block = method.query
            call.flags = MEMBER_FAMILY_QUERY
            var kept = List[ResultArray]()
            member_host_admit_call(plan, entry[].record, method.op, call, keys, values, kept)
            var minted = member_state_outputs_plain(entry, handle, method, call, keys, values, 0, 0, kept)
            for k in range(len(minted)):  # small-loop(the one block a call makes)
                handles.append(minted[k])
            _ = values  # read by the member through call.values: alive past both calls
    except error:
        for k in range(len(handles)):  # small-loop(the blocks made before the refusal)
            try:
                member_state_free(family, handles[k])
            except:
                pass  # the refusal is the one reported
        raise error^
    var count = len(handles)
    var words = List[UInt8](length=count * 8, fill=UInt8(0))
    var fams = List[UInt8](length=count * 8, fill=UInt8(0))
    var w = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(words.unsafe_ptr()))
    var f = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(fams.unsafe_ptr()))
    for k in range(count):  # small-loop(the blocks: one word each)
        w[unsafe_offset=k] = Int64(handles[k])
        f[unsafe_offset=k] = Int64(family)
    var fields = List[ResultArray]()
    fields.append(ResultArray(String(CAUSAL_BLOCKS_NAME), MEMBER_I64, 1, count, 0, words^))
    fields.append(ResultArray(String("family"), MEMBER_I64, 1, count, 0, fams^))
    return fields^
