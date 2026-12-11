# SPDX-License-Identifier: Apache-2.0
"""The small helpers lane P3-F5 FN-SCI's typed function entries share (core/astro_fn_entry.mojo,
core/pde_fn_entry.mojo, core/portfolio_fn_entry.mojo, core/optimize_fn_entry.mojo, core/mcrisk_fn_entry.mojo,
core/pharmadev_fn_entry.mojo, core/pmx_fn_entry.mojo). Python-free; no state.

  f5_lent_text(address, length)  a TEXT param the generic call lends by address (core/function_call.mojo
                                 `FunctionTextSpec`: its UTF-8 bytes, alive for the call) as an owned String
  f5_shape_text(shape)           a shape as Python prints the tuple: "(0,)", "(0, 4)", "(2, 3, 3)" (refusals only)
  f5_companion(address)          the family table entry the route row lends by address (`FunctionRoute.companion`)
  f5_ints / f5_floats            the request's int and float spans as pointers
  f5_rank_shape(q, rank_slot, extents_slot)
                                 the caller's shape of an any-rank array (audit-p3-f5: the schema's "[...]" with
                                 "rank_pack" / "extents_pack", audit-p3-f3b SN1): its rank and extents as given,
                                 never inferred from a value or an extent of 1
  f5_field(name, dtype, shape, zeroed)
                                 one field of the RESULT an entry mints (audit-p3-f3b SN2 "entry_result"), of the
                                 shape Python returns for the caller's input ranks (rank 0: a Python float)
  f5_text_field(name, texts, rank)
                                 a TEXT field (W1C-CORE decision (a): NUL-ended UTF-8 values; rank 0 one str)
  f5_mint(fields, result)        the RESULT minted (core/result_store.mojo result_mint) and its handle written into
                                 the entry's result word

Cost: once per call each (a text of a few bytes, a shape of at most a few axes, the output buffers at their real
size, which the Python door allocates too). Nothing per element."""
from core.native_descriptor_abi import NativeDescriptorCall
from core.member_abi import MEMBER_F64, MEMBER_I64, MEMBER_U8
from core.result_store import ResultArray, result_mint

comptime F5IntPtr = MutPointer[Int, MutUntrackedOrigin]
comptime F5FloatPtr = MutPointer[Float64, MutUntrackedOrigin]
#: A TEXT result field's dtype (W1C-CORE decision (a): core/result_store.mojo RESULT_DTYPE_TEXT, capi
#: MOJOLEARN_DTYPE_TEXT), restated here so this file needs no schema module.
comptime F5_DTYPE_TEXT = 5
#: The most axes an array of the ABI 9 ranked form has (core/function_call.mojo FUNCTION_RANK_MAX): the extents an
#: "extents_pack" spans.
comptime F5_RANK_MAX = 8


def f5_lent_text(address: Int, length: Int) raises -> String:
    """The lent UTF-8 bytes as an owned String ("" for none)."""
    if address == 0 or length <= 0:
        return String("")
    var bytes = Span(unsafe_ptr=Pointer[UInt8, ImmUntrackedOrigin](unsafe_from_address=address), length=length)
    return String(from_utf8=bytes)


def f5_shape_text(shape: List[Int]) -> String:
    """`repr(tuple(shape))`. Refusals only."""
    if len(shape) == 0:
        return String("()")
    if len(shape) == 1:
        return "(" + String(shape[0]) + ",)"
    var text = String("(")
    for k in range(len(shape)):  # small-loop(an array's axes, refusal only)
        text += (", " if k > 0 else "") + String(shape[k])
    return text + ")"


def f5_companion(address: Int) raises -> NativeDescriptorCall:
    """The column's family table the route row names by address (its plan keeps the entry alive)."""
    if address == 0:
        raise Error("RuntimeError: mojolearn core: a function entry was called without its family table (the route "
                    + "row names it)")
    return MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=address)[0]


@always_inline
def f5_ints(address: Int) -> F5IntPtr:
    return F5IntPtr(unsafe_from_address=address)


@always_inline
def f5_floats(address: Int) -> F5FloatPtr:
    return F5FloatPtr(unsafe_from_address=address)


def f5_rank_shape(q: F5IntPtr, rank_slot: Int, extents_slot: Int) raises -> List[Int]:
    """The caller's shape of an any-rank array: rank int `rank_slot`, extents ints `extents_slot` .. (the generic
    call writes them from the caller's ABI 9 ranked array, audit-p3-f3b SN1). Rank 0 is Python's scalar."""
    var rank = q[rank_slot]
    if rank < 0 or rank > F5_RANK_MAX:
        raise Error("RuntimeError: mojolearn core: an array of rank " + String(rank) + " reached a function entry")
    var shape = List[Int](capacity=rank)
    for k in range(rank):  # small-loop(an array's axes, at most eight)
        shape.append(q[extents_slot + k])
    return shape^


def f5_count(shape: List[Int]) -> Int:
    """The element count of `shape` (1 for rank 0)."""
    var n = 1
    for k in range(len(shape)):  # small-loop(an array's axes)
        n *= shape[k]
    return n


def _item_bytes(dtype: Int) -> Int:
    if dtype == MEMBER_F64 or dtype == MEMBER_I64:
        return 8
    if dtype == MEMBER_U8:
        return 1  # a bool byte (Python's bool fields: OptimizeResult.success; result_item_bytes(MEMBER_U8) == 1)
    return 4


def f5_field(var name: String, dtype: Int, shape: List[Int], zeroed: Bool) -> ResultArray:
    """One numeric field of the RESULT an entry mints, of `shape` (row-major; rank 0 a scalar, rank > 2 keeps every
    extent: core/result_store.mojo ResultArray). `zeroed`: filled with zeros (the doors' `admitted_zeros`); else left
    for the kernel, which writes every word (the doors' `admitted_unfilled`)."""
    var count = f5_count(shape)
    var rank = len(shape)
    var rows = shape[0] if rank > 0 else 1
    var cols = 0
    if rank == 2:
        cols = shape[1]
    elif rank > 2:
        cols = 1
        for k in range(1, rank):  # small-loop(the field's axes)
            cols *= shape[k]
    var bytes = max(count * _item_bytes(dtype), 8)
    var data = List[UInt8](length=bytes, fill=UInt8(0)) if zeroed else List[UInt8](unsafe_uninit_length=bytes)
    var field = ResultArray(name^, dtype, rank, rows, cols, data^)
    if rank > 2:
        field.shape = shape.copy()
    # core-owed-b (NONDETERMINISM, linprog case 10: con / eqlin_marginals of a batch with no equality rows, (B, 0)): a
    # field of rank 2 or more with a zero trailing extent holds NO element and is marked so (core/result_store.mojo
    # `zero_width`, as core/member_result.mojo marks its own); unmarked, `cols` 0 read as a vector of `rows`, so every
    # read copied B elements from the 8-byte placeholder (uninitialised memory past it: other bits each call)
    field.zero_width = rank >= 2 and cols == 0
    return field^


def f5_text_field(var name: String, texts: List[String], rank: Int) -> ResultArray:
    """A TEXT field (W1C-CORE decision (a)): `texts` as NUL-ended UTF-8 values back to back; rank 0 is one Python
    str (one value), rank 1 a list of str."""
    var data = List[UInt8]()
    for k in range(len(texts)):  # small-loop(the field's values: one per problem / portfolio, PACK)
        var bytes = texts[k].as_bytes()
        for b in range(len(bytes)):  # small-loop(one value's bytes)
            data.append(bytes[b])
        data.append(UInt8(0))
    return ResultArray(name^, F5_DTYPE_TEXT, rank, len(texts), 0, data^)


@always_inline
def f5_addr(field: ResultArray) -> Int:
    """The address of a field's words (the kernel's output pointer; the field owns them)."""
    return Int(field.data.unsafe_ptr())


def f5_mint(var fields: List[ResultArray], result: Int) raises:
    """The RESULT of one call (audit-p3-f3b SN2 "entry_result": the generic call answers the handle the entry wrote
    into its result word)."""
    var handle = result_mint(-1, fields^)
    MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = handle
