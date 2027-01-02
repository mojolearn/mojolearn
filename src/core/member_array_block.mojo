# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A METHOD'S ARRAY BLOCK (lane capi-root2, 2026-12-09; moved out of capi/mojolearn_core_capi.mojo `_array_block` /
`_block_into` / `_ArrayBlock` and their helpers statement for statement, so the C root and a native check call ONE
body). Building the block a member reads is a decision (which declared array each given entry is, a refusal in the
method's words, a C-order copy of a column-major array declared float32 only; never a dtype cast of one: those
are weights and state, refused by name, lane w65-f32-weights), so it lives in the core; the C root's
`mojolearn_member_call_named` is a one-line call of it. Interface version 13 (lane wire-core;
docs/plans/WIRE_WAVE1_CONTRACT.md A3, C54).

  member_array_block(method, est, n, keys, arrays, ranks, shapes, dtypes, device_ok)   -> MemberArrayBlock
      the caller's n arrays (C words: data addresses, int64 ranks, shape addresses, int64 dtype words; `keys` NULL =
      the declared order, else a NUL-ended name each) matched to `method`'s declared arrays, each checked, a layout
      cast once where declared float32 only and given column-major. A block given in the declared order with no
      cast is the caller's own words (`through`: no copy, no list built).
  member_array_block_into(block, call, n, arrays, ranks, shapes, dtypes)
      the block's words into the member's call (the appended MemberCall words; contract A2).
  member_array_block_write_back(block)
      lane w682c (THE WRITE-BACK, core/admission_array.mojo module note): an INOUT array (an optimizer's params and
      grads) given float32 in another layout (column-major at any rank, strided, the other byte order) is the member's
      C-order copy; the caller calls this once the member call succeeded, and each copy is written back into the
      caller's memory in its layout. A block with none pays one length test.
  member_array_device_method(family, query)
      whether the method reads a caller's device array (MOJOLEARN_LAYOUT_DEVICE: a Program's run).

CARE: once per call given arrays; the common block (positional, declared order, no cast) is checked in place and passed
through with no list built (lane care-spine). No state; Python-free. The block's `held` casts live as long as the
block (the caller keeps it alive past the member call, `_ = len(block.ptrs)`).
"""
from core.abi.abi_core import MemberCall, MemberMatrix
from core.member_dtypes import MEMBER_F32
# (2026-12-16) `member_array_block_from_base`: a 1-based caller's positions taken to the core's 0 by the one body
from core.member_dtypes import MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8, MEMBER_BOOL, MEMBER_BOOL32
from core.index_base import index_base_take
from core.text_utf8 import text_admitted, text_utf8_first_invalid  # the text rule at admission: a block array's name
from core.member_schema_types import SchemaMethod, SchemaArray, SCHEMA_ARRAY_INOUT, SCHEMA_ARRAY_SPARSE_BIT
from core.member_host_cast import member_host_cast, MEMBER_LAYOUT_COLUMN_MAJOR, MEMBER_LAYOUT_DEVICE
from core.member_csr_input import MEMBER_LAYOUT_SPARSE
from core.admission_table import TABLE_X
# lane caps-behind-c: a declared array given as a table of Arrow number columns (was refused in words)
from core.arrow_table_plan import table_numeric_array
from core.member_families import MEMBER_FAMILY_NN_SESSION, MEMBER_FAMILY_NN_OPTIM
from core.device_array_rule import member_array_lent_method  # lane w1143: the arrays a session lends
# lane core11 (py-thin R3): a described entry admitted by the one admission
from core.admission_array import admission_array, ADMIT_LAYOUT_STRIDED, ADMIT_DTYPE_BOOL
from core.admission_array import admission_dtype_name  # a refusal names the dtype as numpy does
# lane w682c (THE WRITE-BACK of an INOUT array copied for its layout): the one admission's write-back and refusal, the
# one output converter's column-major destination (both core floor modules; neither imports this one)
from core.admission_array import admission_write_back, admission_writable_refusal
from core.member_convert import member_convert
from core.checked_size import checked_mul  # lane w461 (safe input): a block array's extents cannot wrap
from core.sparse_strided_parts import sparse_parts_described, sparse_strided_parts  # lane w484a: a keyword sparse array's described parts


struct MemberArrayBlock(Movable):
    """A method's array block in its declared order (C54): the pointers, ranks, shape addresses and dtype words the
    member reads through `call.arrays` ... (`through`: the caller's own words, no copy), and the float32 casts the core
    made (`held`: alive past the member call)."""
    var ptrs: List[Int]
    var ranks: List[Int64]
    var shapes: List[Int]
    var dtypes: List[Int64]
    var held: List[List[Float32]]
    #: lane core11 (py-thin R3): the core's converted copies of described entries (empty: nothing allocated)
    var admitted: List[List[UInt64]]
    var through: Bool
    var keys: Int
    #: lane w682c (THE WRITE-BACK, core/admission_array.mojo module note): an INOUT array the member writes that the core
    #: copied for its layout, five words each: the form (0 a described array: `admission_write_back`; 1 a dense
    #: column-major float32 one: member_convert's column-major destination), the copy's address, the descriptor's (form 0)
    #: or the caller's elements' (form 1) address, and the rows and columns of the copy (form 1; 0 0 for form 0).
    #: Written back by `member_array_block_write_back` after the member call succeeded; empty for every other block
    var back: List[Int]

    def __init__(out self):
        self.ptrs = List[Int]()
        self.ranks = List[Int64]()
        self.shapes = List[Int]()
        self.dtypes = List[Int64]()
        self.held = List[List[Float32]]()
        self.admitted = List[List[UInt64]]()
        self.through = False
        self.keys = 0
        self.back = List[Int]()


#: capi/mojolearn_core.h MOJOLEARN_DTYPE_BOOL (one byte a value, 0 false)
comptime _DTYPE_BOOL = 16

#: lane forms-c (ABI 15): the one method that reads a caller's device array (MOJOLEARN_LAYOUT_DEVICE): a Program's (and
#: an ImportedProgram's) run, query 2000 of the NN_SESSION member (autograd/session_member.mojo SESSION_Q_PROGRAM_RUN:
#: `run` and `run_torch`). WIRING: a schema key on the array (gen_member_schema) would make this data; until then it is
#: this one compare.
comptime _DEVICE_RUN_QUERY = 2000
#: lane w1252: a Program's vjp_if, query 2005 (SESSION_Q_PROGRAM_VJP_IF), takes arrays the LIBRARY lends where they lie
#: (core/device_array_rule.mojo DEVICE_ARRAY_OWN; autograd/program_slots.mojo). A caller's device tensor given to it is
#: refused by the method itself, in the words of a host array's reader (autograd/session_op_admit.mojo `input`)
comptime _DEVICE_VJP_QUERY = 2005
#: lanes w701b, w605, w703c: the optimizers' methods that take the caller's CUDA / ROCm tensors, a bit each: every method
#: whose arrays are the parameters or their gradients (training/optim_member.mojo's query words, restated: this file
#: imports no member; checks/native_tests/device_out_check.mojo holds the two together): Q_BIND 0, Q_STEP 1,
#: Q_STEP_ACCUMULATED 2, Q_ZERO_GRAD 3, Q_PARAMS_TO_DEVICE 7, Q_PARAMS_TO_HOST 8, Q_GRADS_TO_DEVICE 9, Q_GRADS_TO_HOST 10,
#: Q_STEP_DEVICE 11, Q_ADD_PARAM_GROUP 19, Q_STEP_ALL_REDUCE 31, Q_JOIN 32, and the GradScaler's Q_GS_UNSCALE 41 and
#: Q_GS_STEP 42. Read or written where they lie. The state's methods and GradScaler.scale read host arrays
comptime _OPTIM_DEVICE_QUERIES: Int = (
    (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 7) | (1 << 8) | (1 << 9) | (1 << 10) | (1 << 11) | (1 << 19)
    | (1 << 31) | (1 << 32) | (1 << 41) | (1 << 42)
)


def _array_word(at: Int, i: Int) -> Int64:
    return MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=at)[unsafe_offset=i] if at != 0 else Int64(0)


def _key_text(address: Int) -> String:
    """The NUL-terminated UTF-8 name at `address` (a caller's const char*), copied once ("" for NULL)."""
    var bytes = List[UInt8]()
    if address == 0:
        return String("")
    var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=address)
    var i = 0
    while src[unsafe_offset=i] != 0:  # small-loop(the bytes of one array name)
        bytes.append(src[unsafe_offset=i])
        i += 1
    return text_admitted(bytes^)  # (as capi `_c_text`: made valid UTF-8 where it enters, core/text_utf8.mojo)


def _what(est: String, method: String) -> String:
    """The method's display name in a refusal ("Class.method"), built on a refusal only (lane care-spine)."""
    return est + "." + method


@always_inline
def member_array_caller_method(family: Int, query: Int) -> Bool:
    """Whether the method takes a CALLER's own device tensors in its block itself (a Program's run, the optimizers'), so that
    the C entry hands them on as they are (lane w1452: any other method's are lent or brought home there,
    core/caller_arrays.mojo)."""
    if family == MEMBER_FAMILY_NN_OPTIM:
        return query >= 0 and query < 63 and ((_OPTIM_DEVICE_QUERIES >> query) & 1) != 0
    return family == MEMBER_FAMILY_NN_SESSION and query == _DEVICE_RUN_QUERY


@always_inline
def member_array_device_method(family: Int, query: Int) -> Bool:
    """Whether the method reads a device array, a caller's or a session's (one compare and one bit test, once per call that
    has an array block)."""
    return member_array_caller_method(family, query) or (
        family == MEMBER_FAMILY_NN_SESSION and query == _DEVICE_VJP_QUERY) or member_array_lent_method(family, query)


def _empty_word(spec: SchemaArray, rank: Int, shape_at: Int, word: Int) -> Int:
    """The dtype word of a vector of no values given as float64 or float32 where the declaration takes neither: the first
    integer dtype it takes (an empty list is float64 in most languages, and holds no value to convert:
    Tokenizer.decode([])), as core/admission_array.mojo reads a described one. -1 for every other array: one compare for
    a dtype the declaration takes."""
    var code = word & 255
    if (code != MEMBER_F64 and code != MEMBER_F32) or (spec.dtypes & (1 << code)) != 0:
        return -1
    if word != code or rank != 1 or shape_at == 0 or spec.role == SCHEMA_ARRAY_INOUT or _array_word(shape_at, 0) != 0:
        return -1
    if (spec.dtypes & (1 << MEMBER_I64)) != 0:
        return MEMBER_I64
    return MEMBER_I32 if (spec.dtypes & (1 << MEMBER_I32)) != 0 else -1


def _entry_name(name: String, index: Int) -> String:
    """A block entry's name in a refusal ("array <index>" for an entry the caller did not name). Refusals only."""
    if name.byte_length() > 0:
        return name.copy()
    return "array " + String(index)


def member_array_extents_check(data: Int, rank: Int, shape_at: Int, word: Int, name: String, index: Int) raises:
    """Lane w461 (safe input): the rank and extents a caller states for one block array (or an admit method's dst) as
    it gives them: rank 0 .. 8 (the core's array rank everywhere: core/admission_array.mojo, core/function_call.mojo
    `FunctionView.ranked`), a shape when the rank is not 0, no negative extent, and a product whose bytes (16 at most an
    element) cannot wrap, so a member's own sizes from these words cannot either. An absent array (data 0), a sparse
    descriptor (read by core/sparse_admit.mojo) and a described or table entry (admitted first: its words are the
    admission's) are not this rule's. Once per array per call, at most eight words read; the refusal names `name` (or
    "array <index>" when it is empty), built only when raising."""
    if data == 0 or (word & (MEMBER_LAYOUT_SPARSE | ADMIT_LAYOUT_STRIDED | TABLE_X)) != 0:
        return
    if rank < 0 or rank > 8:
        raise Error("ValueError: " + _entry_name(name, index)
            + ": an array of rank " + String(rank) + " (the core takes 0 .. 8)")
    if rank == 0:
        return
    if shape_at == 0:
        raise Error("ValueError: " + _entry_name(name, index)
            + ": an array of rank " + String(rank) + " needs its shape")
    var shape = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=shape_at)
    var count = 1
    for axis in range(rank):  # small-loop(one array's axes: at most 8, once per array per call)
        var extent = Int(shape[unsafe_offset=axis])
        if extent < 0:
            raise Error("ValueError: " + _entry_name(name, index)
                + ": extent " + String(axis) + " is " + String(extent))
        count = checked_mul(count, extent, "an array's extents")
    _ = checked_mul(count, 16, "an array's byte count")


def _dtypes_taken(dtypes: Int) -> String:
    """What a refused array may be given in: "; it takes float32, float16 or bfloat16", from the declaration's dtype bits
    (a sparse one's last, "or a sparse matrix"). On a refusal only."""
    var names = List[String]()
    for code in range(16):  # small-loop(the element types' bits)
        if (dtypes & (1 << code)) != 0:
            names.append(admission_dtype_name(code))
    if (dtypes & SCHEMA_ARRAY_SPARSE_BIT) != 0:
        names.append(String("a sparse matrix"))
    var text = String("")
    for k in range(len(names)):  # small-loop(the names)
        text += ("; it takes " if k == 0 else (" or " if k == len(names) - 1 else ", ")) + names[k]
    return text^


def _array_check(name: String, spec: SchemaArray, data: Int, rank: Int, word: Int, est: String,
                 method: String, device_ok: Bool) raises:
    """One given array against its declaration (C54): its dtype among the declared ones, its rank in range, an INOUT
    array float32 row-major. Python's words where the door has them. `device_ok`: the method reads a caller's device
    array (MOJOLEARN_LAYOUT_DEVICE: a Program's run, an optimizer's step, `member_array_device_method`); every other
    method refuses one."""
    if (word & MEMBER_LAYOUT_DEVICE) != 0:
        # lane forms-c: a device array only where the method reads it (its dtype and rank are checked below as any
        # array's). One bit test for every other array. (A table, MOJOLEARN_X_TABLE, never reaches here: lane
        # caps-behind-c admits it first, `_admit_table`.)
        if not device_ok:
            raise Error("TypeError: " + _what(est, method) + ": " + name + " is a device array "
                + "(a CUDA / ROCm DLPack tensor); this method reads host arrays only: copy it to the host first")
    var sparse = (word & MEMBER_LAYOUT_SPARSE) != 0
    var code = word & 255
    # (parity-wiring, parity-main G05 W6: MOJOLEARN_DTYPE_BOOL 16 is one byte a value, the schema's "BOOL" bit: the U8
    # bit 1 << 4, tools/ops/gen_member_schema.py ARRAY_DTYPE_BITS.)
    var bit = SCHEMA_ARRAY_SPARSE_BIT if sparse else (
        1 << 4 if code == _DTYPE_BOOL else (1 << code if code < 16 else 0))
    # lane w65-f32-weights (box job cpc1-0009 parity_c_transformer_check test_surface_refusals, "a float64
    # up_proj.weight: not refused"): an array declared float32 ONLY is never given another dtype's values rounded to
    # float32 here. Every such declaration in the schema is a model's weights or state (the blocks' load_state_dict
    # weights, Mamba3State.set_input_states, the optimizers' grads / replica_grads, GradScaler.scale's outputs): their
    # float32 bits are the model the caller gives, and rounding a float64 weight would change the model without
    # saying so (the old door's test_transformer_surface: "a float64 weight is refused by its own name"; the rule of
    # training/optim_member.mojo `_check_f32`, "MIXED PRECISION IS NOT COVERED"). A data input that takes doubles
    # declares F64 among its dtypes and is converted where its member reads it. Lane w64-r-misc-core (dc0b34ccac) had
    # let float64 / int32 / int64 reach the cast below; reverted to the refusal, by the array's name. Only the layout
    # cast stays (a column-major float32: the same values in C order). One compare per given array, once per call; the
    # text is built on a refusal only
    if (spec.dtypes & bit) == 0 and spec.role == SCHEMA_ARRAY_INOUT and spec.f32_only() and not sparse:
        # an array the core WRITES IN PLACE given in another dtype: the in-place words (a converted copy would lose
        # the update), the dtype by its name (was "has dtype 1, not one this method takes ... a weight or a state")
        # (lane w682c: any layout of float32 is served, `member_array_block_write_back`: "in C order" left the words)
        raise Error("TypeError: " + _what(est, method) + ": " + name + " is written in place, so it must be float32 "
            + "(the core writes it without a cast); it has dtype " + admission_dtype_name(code))
    if (spec.dtypes & bit) == 0:
        raise Error("TypeError: " + _what(est, method) + ": " + name + " has dtype " + admission_dtype_name(code)
            + (" (sparse)" if sparse else "") + ", not one this method takes"
            + (String("; it takes float32 only (the core does not round a weight or a state to float32)")
               if spec.f32_only() and not sparse else _dtypes_taken(spec.dtypes)))
    if not sparse and (rank < spec.rank_lo or rank > spec.rank_hi):
        if spec.rank_text.byte_length() > 0:
            raise Error(spec.rank_text)  # lane leftovers-a (rt-classical Q): the reference's own words
        raise Error("ValueError: " + _what(est, method) + ": " + name + " has rank " + String(rank) + "; it takes rank "
            + String(spec.rank_lo) + (" .. " + String(spec.rank_hi) if spec.rank_hi != spec.rank_lo else String("")))
    # lane w60-optim (box job cpc1-0003 parity_c_optim test_refusals): an INOUT array declared in more dtypes than
    # float32 is a "member_dtype_check" array (tools/ops/gen_member_schema.py refuses any other inout array listing
    # them, genfix 2026-12-07): its member refuses every dtype but float32 in the door's words before it writes
    # anything (training/optim_member.mojo `_check_f32`: float16 "MIXED PRECISION IS NOT COVERED", float64 "float32
    # only"), so only its layout is checked here. This clause refused the dtype first and the member's words were
    # never reached. One more compare per given array (spec.f32_only), once per call. (audit w60a-optim: the only such
    # arrays are nn_optim.json bind_params.params and step.grads; a sequence optimizer's step does not refuse an
    # int32 / int64 / uint8 gradient but casts it ONCE into its own scratch, read-only, as the door's seq_cast
    # (`_seq_step` / `_cast_f32_into`), so nothing is written as float32 into a buffer of another dtype either way.
    # The column-major clause stays for every dtype but float32: that cast reads C order, so a column-major gradient
    # would be read transposed; a column-major float16 array is therefore refused here, not in the member's words.)
    # Lane w682c (THE WRITE-BACK): a column-major FLOAT32 in-place array is served: `member_array_block` copies it once
    # into C order and writes it back into the caller's column order after the member call (`_cast_f32`,
    # `member_array_block_write_back`); it reaches this check as that C-order copy. Was refused here for every dtype
    if spec.role == SCHEMA_ARRAY_INOUT and code != MEMBER_F32 and (
            spec.f32_only() or (word & MEMBER_LAYOUT_COLUMN_MAJOR) != 0):
        raise Error("TypeError: " + _what(est, method) + ": " + name + " is written in place, so it must be float32 "
            + "(the core writes it without a cast)")
    _ = data


#: lane core11: the dtypes a named block's described array is taken in as it is (F32 F64 I32 I64 U8 F16 BF16 U32 I8 and
#: bool, bit 1 << MOJOLEARN_DTYPE_*); any other element type or layout converted once (core/admission_array.mojo)
comptime _NAMED_ACCEPT = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 6) | (1 << 7) | (1 << 9) | (
    1 << 10) | (1 << ADMIT_DTYPE_BOOL)


struct _Admitted(Copyable, Movable):
    """A described block entry as the member reads it: its address (the caller's words or the core's copy), rank, the
    address of its int64 extents (the descriptor's own words 6 .. 13: borrowed for the call, no copy), its dtype word
    and whether the core copied it."""
    var address: Int
    var rank: Int
    var shape: Int
    var word: Int
    var copied: Bool

    def __init__(out self, address: Int, rank: Int, shape: Int, word: Int, copied: Bool):
        self.address = address
        self.rank = rank
        self.shape = shape
        self.word = word
        self.copied = copied


def _any_described(n: Int, arrays: Int, dtypes: Int) -> Bool:
    """Some given entry is a `mojolearn_strided` descriptor (one bit test per array, once per call)."""
    if dtypes == 0 or arrays == 0:
        return False
    var data_words = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=arrays)
    for i in range(n):  # small-loop(the arrays of one call)
        if data_words[unsafe_offset=i] != 0 and (Int(_array_word(dtypes, i)) & (ADMIT_LAYOUT_STRIDED | TABLE_X)) != 0:
            return True  # (lane caps-behind-c: a table is admitted too, the same one bit test)
    return False


@always_inline
def _needs_f32_cast(word: Int) -> Bool:
    """A dense host entry the layout cast takes (`member_host_cast`): a column-major float32, the same values in C
    order (lane w64-r-misc-core, C7). Lane w65-f32-weights: a float64 / int32 / int64 entry is not one: a weight is
    never rounded to float32 (`_array_check`), so on the named path it reaches the member, which refuses it by name.
    A described, table, device or sparse entry is not one either."""
    if (word & (ADMIT_LAYOUT_STRIDED | TABLE_X | MEMBER_LAYOUT_DEVICE | MEMBER_LAYOUT_SPARSE)) != 0:
        return False
    return (word & 255) == MEMBER_F32 and (word & MEMBER_LAYOUT_COLUMN_MAJOR) != 0


def _any_cast(n: Int, arrays: Int, dtypes: Int) -> Bool:
    """Some given entry is one the layout cast takes (`_needs_f32_cast`; one test per array, once per call)."""
    if dtypes == 0 or arrays == 0:
        return False
    var data_words = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=arrays)
    for i in range(n):  # small-loop(the arrays of one call)
        if data_words[unsafe_offset=i] != 0 and _needs_f32_cast(Int(_array_word(dtypes, i))):
            return True
    return False


def _named_f32_only(declared: List[SchemaArray], key: Int) -> Bool:
    """The caller's name `key` (a NUL-ended text, 0 none) is a declared READ-ONLY array of float32 only (lane
    w64-r-misc-core, C7: a named block's weight, Mamba1Block.load_state_dict's "norm.weight", given column-major).
    Once per entry the layout cast takes, over the method's few declared arrays."""
    if key == 0:
        return False
    var name = _key_text(key)
    for j in range(len(declared)):  # small-loop(the method's declared arrays)
        if declared[j].name == name:
            return declared[j].f32_only() and declared[j].role != SCHEMA_ARRAY_INOUT
    return False


def _names_placed(mut block: MemberArrayBlock, method: SchemaMethod, est: String, n: Int, keys: Int, arrays: Int,
                  ranks: Int, shapes: Int, dtypes: Int) raises:
    """A named block of a method that declares each of its arrays by name (a neural block's load_state_dict: no list
    among them) laid out in the declared order, an array not given as no data (lane w824): the member reads such a block
    by place, and the caller's own order reached it, so a mapping in another order loaded one weight as another, and one
    without an optional tensor (the ungated feed-forward's gate) moved every tensor after it one place up. A name the
    method does not declare, or given twice, is refused. A block already in the declared order is left as it is (one
    name compare an array). Any other method's block keeps its names for its member. Once per load."""
    ref declared = method.arrays
    var count = len(declared)
    for j in range(count):  # small-loop(the method's declared arrays)
        if declared[j].variadic:
            return
    if count == 0:
        return
    var key_words = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=keys)
    var given = List[Int](length=count, fill=-1)
    var ordered = n == count
    for i in range(n):  # small-loop(the arrays of one call)
        var name = _key_text(key_words[unsafe_offset=i])
        var slot = -1
        if i < count and (declared[i].name == name or name.byte_length() == 0):
            slot = i  # (an entry given with no name is the declared one at its place, as in any other block)
        else:
            ordered = False
            for j in range(count):  # small-loop(the method's declared arrays)
                if declared[j].name == name:
                    slot = j
                    break
        if slot < 0:
            if method.arrays_unknown_text.byte_length() > 0:
                raise Error(method.arrays_unknown_text.replace("{name}", name))
            raise Error("TypeError: " + _what(est, method.name) + "() got an unexpected array '" + name + "'")
        if given[slot] >= 0:
            raise Error("TypeError: " + _what(est, method.name) + "() got multiple values for array '" + name + "'")
        given[slot] = i
    if ordered:
        return
    var placed_ptrs = List[Int](length=count, fill=0)
    var placed_ranks = List[Int64](length=count, fill=Int64(0))
    var placed_shapes = List[Int](length=count, fill=0)
    var placed_dtypes = List[Int64](length=count, fill=Int64(MEMBER_F32))
    for j in range(count):  # small-loop(the method's declared arrays)
        var i = given[j]
        if i < 0:
            continue
        placed_ptrs[j] = Int(_array_word(arrays, i)) if block.through else block.ptrs[i]
        placed_ranks[j] = _array_word(ranks, i) if block.through else block.ranks[i]
        placed_shapes[j] = Int(_array_word(shapes, i)) if block.through else block.shapes[i]
        placed_dtypes[j] = _array_word(dtypes, i) if block.through else block.dtypes[i]
    swap(block.ptrs, placed_ptrs)
    swap(block.ranks, placed_ranks)
    swap(block.shapes, placed_shapes)
    swap(block.dtypes, placed_dtypes)
    block.through = False
    block.keys = 0  # (in the declared order: the names say nothing more)


def _cast_f32(data: Int, rank: Int, shape_at: Int, word: Int, mut block: MemberArrayBlock) raises -> Int:
    """THE ONE LAYOUT CAST of a column-major float32 block entry declared float32 only (a 2-d view of the leading
    extents x the last; column-major only at rank 2, as a caller can state it) into the block's own C-order buffer
    (`held`), its address answered; the values are kept (lane w65-f32-weights: no other dtype reaches it). Once per
    such entry per call."""
    var lead = _lead_last(rank, shape_at)
    var held = List[Float32]()
    var view = member_host_cast(MemberMatrix(data, lead[0], lead[1], word & (MEMBER_LAYOUT_COLUMN_MAJOR * 2 - 1)),
                                True, held)
    var address = view.data
    block.held.append(held^)
    return address


def _lead_last(rank: Int, shape_at: Int) -> Tuple[Int, Int]:
    """A block entry's 2-d view (`_cast_f32`'s): the product of its leading extents x its last (1 x 1 for rank 0 or no
    shape). Once per such entry per call."""
    var r = 1
    var c = 1
    if rank > 0 and shape_at != 0:
        var shape = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=shape_at)
        for k in range(rank - 1):  # small-loop(the leading extents of one array)
            r *= Int(shape[unsafe_offset=k])
        c = Int(shape[unsafe_offset=rank - 1])
    return (r, c)


def member_array_block_write_back(block: MemberArrayBlock) raises:
    """Lane w682c (THE WRITE-BACK, core/admission_array.mojo module note): each INOUT array of the block the core copied
    for its layout (`block.back`) written back once into the caller's memory, after the member call SUCCEEDED (the
    caller calls this after the member returned; a refusal or an error raised before it, so the caller's array is as
    it was): a described one through its descriptor's byte strides and byte order (`admission_write_back`), a dense
    column-major float32 one into its column order (member_convert's column-major destination). Row tasks inside each;
    one length test for a block with none."""
    for k in range(0, len(block.back), 5):  # small-loop(the copied in-place arrays of one call)
        if block.back[k] == 0:
            admission_write_back(block.back[k + 2], block.back[k + 1])
        else:
            var rows = block.back[k + 3]
            var cols = block.back[k + 4]
            member_convert(block.back[k + 1], MEMBER_F32, cols, block.back[k + 2], MEMBER_F32, rows, cols, True)


def _admit_table(desc: Int, accept: Int, name: String, mut block: MemberArrayBlock) raises -> _Admitted:
    """An entry given as a table of Arrow number columns (lane caps-behind-c; MOJOLEARN_X_TABLE in its dtype word: the
    old door's pyarrow / Polars array read, was refused here): admitted ONCE by core/arrow_table_plan.mojo
    `table_numeric_array` into a C-order array (rank 1 for one column, else rank 2) of a dtype `accept` lists (bits
    1 << MEMBER_*; 0 any), kept alive by the block with its extents (two int64 words). Once per such entry per call."""
    var held = List[UInt64]()
    var t = table_numeric_array(name, desc, accept, held)
    var extents = List[UInt64](length=2, fill=UInt64(0))
    extents[0] = UInt64(t.rows)
    extents[1] = UInt64(t.cols)
    var shape = Int(extents.unsafe_ptr())
    block.admitted.append(held^)  # the buffers do not move with the lists that hold them
    block.admitted.append(extents^)
    return _Admitted(t.address, t.rank, shape, t.dtype, True)


def _admit_named(desc: Int, word: Int, name: String, mut block: MemberArrayBlock) raises -> _Admitted:
    """An entry of a named block (state_dict-like) given described or as a table: admitted in its own dtype where it
    is a standard one (`_admit_words`), a table in the dtype its columns promote to (`_admit_table`)."""
    if (word & TABLE_X) != 0:
        return _admit_table(desc, 0, name, block)
    return _admit_words(desc, _NAMED_ACCEPT, False, name, block)


def _admit_words(desc: Int, accept: Int, final_f32: Bool, name: String, mut block: MemberArrayBlock) raises -> _Admitted:
    """THE ONE ADMISSION of a described entry (lane core11, py-thin R3; core/admission_array.mojo `admission_array`, as
    every X and function array): any rank (the block's own rank words refuse after, `_array_check`), an accepted
    dtype dense in C order (or a Fortran-order matrix, answered with MEMBER_LAYOUT_COLUMN_MAJOR) BY POINTER, anything
    else converted ONCE in C order into a list the block keeps alive (`admitted`). Once per described array per call."""
    var held = List[UInt64]()
    var a = admission_array(desc, accept, 511, name, True, final_f32, held)
    block.admitted.append(held^)
    return _Admitted(a.address, a.rank, desc + 6 * 8, a.dtype, a.copied)


def _admit_entry(spec: SchemaArray, desc: Int, word: Int, mut block: MemberArrayBlock) raises -> _Admitted:
    """A described entry of a declared array: taken as it is in a dtype the declaration lists (its `dtypes` bits are
    1 << MOJOLEARN_DTYPE_*, the BOOL declaration sharing the U8 bit; TEXT and sparse are not element types here),
    else converted once (straight to float32 for a float32-only declaration, which then needs no second cast). Lane
    caps-behind-c: an entry given as a table (`word` carries TABLE_X) is admitted as Arrow number columns in a dtype
    the declaration lists (`_admit_table`). Lane w65-f32-weights: a READ-ONLY float32-only declaration (a weight or a
    state, `_array_check`) given described with values of another dtype is refused by its name, never rounded; a
    float32 one of another layout, stride or byte order is converted once, its values kept."""
    if (word & TABLE_X) != 0:
        return _admit_table(desc, spec.dtypes & ((1 << 16) - 1), spec.name, block)
    if spec.f32_only() and spec.role != SCHEMA_ARRAY_INOUT:
        # the descriptor's element dtype (word 1, MOJOLEARN_DTYPE_*): one load and one compare per described entry,
        # once per call. (An in-place one keeps its refusal after the admission: "written in place", below.)
        var source = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=desc)[unsafe_offset=1])
        if source != MEMBER_F32:
            raise Error("TypeError: " + spec.name + " has dtype " + admission_dtype_name(source)
                + ", not one this method takes; it "
                + "takes float32 only (the core does not round a weight or a state to float32)")
    var accept = spec.dtypes & ((1 << 16) - 1) & ~(1 << 5)
    if (spec.dtypes & (1 << 4)) != 0:
        accept |= 1 << ADMIT_DTYPE_BOOL  # one byte a value, read as the BOOL / U8 declaration reads it
    return _admit_words(desc, accept, spec.f32_only(), spec.name, block)


def _block_through(method: SchemaMethod, est: String, n: Int, arrays: Int, ranks: Int, shapes: Int, dtypes: Int,
                   device_ok: Bool) raises -> Int:
    """THE COMMON BLOCK (lane care-spine): positional (`keys` NULL), every fixed array given non-NULL in the declared
    order (any extra ones the variadic list's), each passing `_array_check` and needing no float32 cast: answered -1, and
    the caller passes the caller's own words through with no list built. Otherwise (nothing raised for a block
    that is merely not of this form) `member_array_block`'s general reading, which refuses in its words: answered the
    count of leading arrays whose rank and extents were checked here (lane w461a: the general reading does not check
    them again). Each array checked once."""
    ref declared = method.arrays
    var variadic = declared[len(declared) - 1].variadic
    var fixed = len(declared) - (1 if variadic else 0)
    if n < fixed or (n > fixed and not variadic):
        return 0
    var data_words = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=arrays)
    for i in range(n):  # small-loop(the arrays of one call)
        var data = data_words[unsafe_offset=i]
        if data == 0:
            if i < fixed:
                return i  # an absent fixed array: the general reading (optional or refused)
            continue
        ref spec = declared[i if i < fixed else fixed]
        var word = Int(_array_word(dtypes, i))
        if (word & (ADMIT_LAYOUT_STRIDED | TABLE_X)) != 0:
            return i  # lane core11: a described array (lane caps-behind-c: or a table) is admitted first: the
                      # general reading holds its words
        if (word & MEMBER_LAYOUT_SPARSE) != 0 and sparse_parts_described(data):
            return i  # lane w484a: a sparse array whose parts are described (Python's, Julia's): the general reading
                      # admits it into the plain descriptor
        if ((word & MEMBER_LAYOUT_COLUMN_MAJOR) != 0 and (spec.f32_only() or spec.role == SCHEMA_ARRAY_INOUT)) or (
                spec.f32_only() and (word & 255) != MEMBER_F32):
            # a cast: the general reading holds it (lane w682c: a column-major INOUT array of any declaration too, copied
            # into C order and written back after the call; the layout bit is tested first, so a C-order array pays the
            # same tests as before)
            return i
        if _empty_word(spec, Int(_array_word(ranks, i)), Int(_array_word(shapes, i)), word) >= 0:
            return i  # (no value of another dtype: the general reading holds its word)
        # lane w461 (safe input): its rank and extents as given (once per array, the general reading's same rule)
        member_array_extents_check(data, Int(_array_word(ranks, i)), Int(_array_word(shapes, i)), word, spec.name, i)
        _array_check(spec.name, spec, data, Int(_array_word(ranks, i)), word, est, method.name, device_ok)
    return -1


def member_array_block(method: SchemaMethod, est: String, n: Int, keys: Int, arrays: Int, ranks: Int, shapes: Int,
                       dtypes: Int, device_ok: Bool) raises -> MemberArrayBlock:
    """The caller's array block matched to the method's declared arrays (C54; module note): `keys` NULL = the declared
    order (a variadic list last), else each array's name (a variadic list's name repeated); an unknown name refused in
    the method's words; a required array not given refused in Python's words; each checked (`_array_check`: an array
    declared float32 only and given in another dtype refused by its name, never rounded); a float32-only array given
    column-major cast ONCE into the block's own C-order buffer, its values kept. A block given in the declared order
    with no cast is the caller's own words (`through`: no copy). A method whose arrays the caller names with no
    declared names (`arrays_named`, a state_dict) gets the words as given and the names in `keys` (an entry named as a
    declared float32-only read-only array given column-major cast once, as above; any other dtype reaches the member,
    which refuses it by name). Once per call given arrays."""
    var block = MemberArrayBlock()
    ref declared = method.arrays
    if len(declared) == 0 or (method.arrays_named and keys != 0):
        # names chosen by the caller (state_dict-like): passed through with their names. Lane wiring-core (rt-seq W1):
        # a method that declares arrays AND takes caller-named ones (`arrays_named`: CausalLM.resume_generation's
        # checkpoint, load_layers) given names takes this path too; the member reads them with `v.array_key(i)`
        if keys == 0:
            raise Error("TypeError: " + _what(est, method.name) + ": its arrays are named: array_keys must not be NULL")
        if not device_ok and dtypes != 0:
            # lane forms-c: a device array only where the method reads it (a named block is not `_array_check`ed:
            # state_dict-like loads, never a step's block)
            for i in range(n):  # small-loop(the arrays of one call)
                if (Int(_array_word(dtypes, i)) & MEMBER_LAYOUT_DEVICE) != 0:
                    raise Error("TypeError: " + _what(est, method.name) + ": array " + String(i) + " is a device "
                        + "array (a CUDA / ROCm DLPack tensor); this method reads host arrays only: copy it to the host "
                        + "first")
        # THE TEXT RULE (core/text_utf8.mojo): the names of a named block reach the member as the caller's own bytes
        # (`block.keys` below), and the member keeps them as keys and quotes them in its refusals
        # (autograd/session_weights_load.mojo `_array_name`, autograd/session_member.mojo's program inputs,
        # transformer/causal_member.mojo `array_key`, sequence/sequential_member_args.mojo `seq_array_key`,
        # training/optim_member.mojo `name`). Each name is checked as UTF-8 once, here, where it enters, and refused in
        # this admission's words, never replaced (two different tensor names must not become one). One read of each
        # name's few bytes per call given a named block; the members read the names as before
        var name_words = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=keys)
        for i in range(n):  # small-loop(the arrays of one call: each name's bytes read once)
            var name_at = name_words[unsafe_offset=i]
            if name_at != 0:
                var name_bytes = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=name_at)
                var name_length = 0
                while name_bytes[unsafe_offset=name_length] != 0:  # small-loop(the bytes of one array name)
                    name_length += 1
                if text_utf8_first_invalid(name_at, name_length) >= 0:
                    raise Error("TypeError: " + _what(est, method.name) + ": the name of array " + String(i)
                        + " is not valid UTF-8 text")
            # lane w461 (safe input): a named entry's rank and extents as given (its member sizes from them); a
            # described one is admitted below and skipped here. In this same pass over the call's arrays
            if arrays != 0:
                member_array_extents_check(MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=arrays)[unsafe_offset=i],
                                           Int(_array_word(ranks, i)), Int(_array_word(shapes, i)),
                                           Int(_array_word(dtypes, i)), String(), i)
        block.keys = keys
        # lane w64-r-misc-core (write-up C7; R box job cpc1-0006, the neural blocks' load_state_dict of R's doubles:
        # "norm.weight must be a C-contiguous float32 buffer"): an entry the caller names as one of the method's
        # DECLARED read-only float32-only arrays (Mamba1Block.load_state_dict's weights: "named": true, so every call
        # given keys took this path, where nothing was cast) given as column-major float32 is cast ONCE into the
        # block's own C-order float32 words (`_cast_f32`), as the declared path does. Lane w65-f32-weights: a float64 /
        # int32 / int64 weight is NOT cast (a weight's float32 bits are the model the caller gives: `_array_check`); it
        # passes through and the member refuses it by name (mamba/nn_block_member.mojo `_load_from`: "<name> must be a
        # C-contiguous float32 buffer"). A block of float32 C order words pays one test per array (`_any_cast`) and is
        # passed through as before; only an entry the cast takes pays the name scan of the few declared arrays
        var casts = len(declared) > 0 and _any_cast(n, arrays, dtypes)
        if casts or _any_described(n, arrays, dtypes):
            # lane core11 (py-thin R3): described arrays of a named block (state_dict-like) admitted once, in their own
            # dtype where it is a standard one (no spec names them: the member's own checks read them), with the
            # caller's names kept; one bit test per array for a block of dense pointers
            var data_words = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=arrays)
            var shape_words = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=shapes)
            var key_words = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=keys)
            for i in range(n):  # small-loop(the arrays of one call)
                var data = data_words[unsafe_offset=i]
                var word = Int(_array_word(dtypes, i))
                var rank = Int(_array_word(ranks, i))
                var shape_at = shape_words[unsafe_offset=i] if shapes != 0 else 0
                if data != 0 and (word & (ADMIT_LAYOUT_STRIDED | TABLE_X)) != 0:
                    var a = _admit_named(data, word, String("array ") + String(i), block)
                    data = a.address
                    rank = a.rank
                    shape_at = a.shape
                    word = a.word
                if (data != 0 and len(declared) > 0 and _needs_f32_cast(word)
                        and _named_f32_only(declared, key_words[unsafe_offset=i])):
                    data = _cast_f32(data, rank, shape_at, word, block)
                    word = MEMBER_F32
                block.ptrs.append(data)
                block.ranks.append(Int64(rank))
                block.shapes.append(shape_at)
                block.dtypes.append(Int64(word))
            _names_placed(block, method, est, n, keys, arrays, ranks, shapes, dtypes)
            return block^
        block.through = True
        _names_placed(block, method, est, n, keys, arrays, ranks, shapes, dtypes)
        return block^
    # lane w461a: the leading arrays whose rank and extents the through reading checked (0 for a named block)
    var extents_checked = 0
    if keys == 0:
        extents_checked = _block_through(method, est, n, arrays, ranks, shapes, dtypes, device_ok)
        if extents_checked < 0:
            # lane care-spine: the caller's own words in the declared order, checked, no cast: no list built
            block.through = True
            return block^
    var what = _what(est, method.name)  # the general reading's refusals (a named, reordered or cast block)
    var variadic = len(declared) > 0 and declared[len(declared) - 1].variadic
    var fixed = len(declared) - (1 if variadic else 0)
    # which declared array each given entry is (positional or by name), the entries of each fixed array
    # (an entry named by block keyword b is recorded as fixed + 1 + b: its slot is the variadic list's, `fixed`)
    var slot_of = List[Int](length=n, fill=-1)
    var given_at = List[Int](length=fixed, fill=-1)
    var key_words = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=keys)
    var positional = 0  # lane core-forms: the entries given with no name so far (keys given, an entry's key NULL or "")
    for i in range(n):  # small-loop(the arrays of one call)
        var slot = -1
        var item = -1  # the block keyword naming this entry (-1: a declared array's entry)
        # lane core-forms (FOR THE CORE LANE, call_admit's keyword arrays; was C++ `call_admit` / Rust
        # `call_admit_with` sending the declared arrays only and dropping the caller's own keyword arrays): with keys
        # given, an entry whose key is NULL or "" is POSITIONAL (the declared order, as with keys NULL), so an adapter
        # sends its generated method's positional arrays first and the caller's named keyword arrays after them in
        # one block. One empty-name test per entry of a named block
        var unnamed = keys == 0 or key_words[unsafe_offset=i] == 0 or _key_text(key_words[unsafe_offset=i]).byte_length() == 0
        if unnamed:
            slot = positional if positional < fixed else (fixed if variadic else -1)
            positional += 1
            if slot < 0:
                raise Error("TypeError: " + what + "() takes " + String(fixed) + " arrays but "
                    + (String(n) if keys == 0 else String(positional)) + " were given")
            if slot < fixed and given_at[slot] >= 0 and not declared[slot].variadic:
                raise Error("TypeError: " + what + "() got multiple values for array '" + declared[slot].name + "'")
        else:
            var name = _key_text(key_words[unsafe_offset=i])
            for j in range(len(declared)):  # small-loop(the method's declared arrays)
                if declared[j].name == name:
                    slot = j
                    break
            if slot < 0 and variadic:
                # lane audit-move-c (wire5-core doubt 2): a BLOCK KEYWORD's arrays (core/member_call_forms.mojo
                # `member_call_block_keywords`: Program.fit's targets / validation, vjp_if's seeds) travel named by the
                # keyword as entries of the variadic list; only a name no declared array has pays this scan
                for b in range(len(method.block_items)):  # small-loop(the method's block keywords: one to three)
                    if method.block_items[b] == name:
                        slot = fixed
                        item = b
                        break
            if slot < 0:
                if method.arrays_unknown_text.byte_length() > 0:
                    raise Error(method.arrays_unknown_text.replace("{name}", name))
                raise Error("TypeError: " + what + "() got an unexpected array '" + name + "'")
            if slot < fixed and given_at[slot] >= 0 and not declared[slot].variadic:
                raise Error("TypeError: " + what + "() got multiple values for array '" + name + "'")
        if slot < fixed and given_at[slot] < 0:
            given_at[slot] = i
        slot_of[i] = slot if item < 0 else fixed + 1 + item
    for j in range(fixed):  # small-loop(the method's declared arrays)
        var at = given_at[j]
        var absent = at < 0 or MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=arrays)[unsafe_offset=at] == 0
        if absent and not declared[j].optional and not declared[j].variadic:
            raise Error("TypeError: " + what + "() missing 1 required positional argument: '" + declared[j].name + "'")
    # the block in the declared order: the fixed arrays, then the variadic ones in the caller's order, then each block
    # keyword's entries in the method's block-keyword order (lane rt3: the member reads its block in that order).
    # 2026-12-15 (job 0008, SGD.step_accumulated: "got multiple values for array 'params'"): a declared array that is
    # variadic but not the last (step_accumulated's params before its microbatch_grads, both lists in the schema)
    # takes every entry named so, in the caller's order, at its own place, as the positional block lays them (the
    # member reads params then grads by count); none given, none laid. `spec_at` is each laid entry's declared array.
    # Only this general reading pays it: one bool read per named entry, one pass over the entries per such array
    var order = List[Int]()
    var spec_at = List[Int]()
    for j in range(fixed):  # small-loop(the method's declared arrays)
        if declared[j].variadic:
            for i in range(n):  # small-loop(the arrays of one call)
                if slot_of[i] == j:
                    order.append(i)
                    spec_at.append(j)
        else:
            order.append(given_at[j])
            spec_at.append(j)
    for i in range(n):  # small-loop(the arrays of one call)
        if slot_of[i] == fixed and variadic:
            order.append(i)
            spec_at.append(fixed)
    for b in range(len(method.block_items)):  # small-loop(the method's block keywords: one to three)
        for i in range(n):  # small-loop(the arrays of one call)
            if slot_of[i] == fixed + 1 + b:
                order.append(i)
                spec_at.append(fixed)
    var data_words = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=arrays)
    var shape_words = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=shapes)
    var same = keys == 0 and len(order) == n
    for p in range(len(order)):  # small-loop(the arrays of one call)
        var i = order[p]
        ref spec = declared[spec_at[p]]
        if i < 0:
            block.ptrs.append(0)  # an absent optional array
            block.ranks.append(0)
            block.shapes.append(0)
            block.dtypes.append(Int64(MEMBER_F32))
            same = False
            continue
        if i != p:
            same = False
        var data = data_words[unsafe_offset=i]
        var rank = Int(_array_word(ranks, i))
        var word = Int(_array_word(dtypes, i))
        var shape_at = shape_words[unsafe_offset=i] if shapes != 0 else 0
        # lane w461 (safe input): its rank and extents as given (a described or table entry: its admission's words);
        # lane w461a: not again for an array the through reading checked
        if i >= extents_checked:
            member_array_extents_check(data, rank, shape_at, word, spec.name, i)
        if data != 0 and (word & (ADMIT_LAYOUT_STRIDED | TABLE_X)) != 0:
            # lane core11 (py-thin R3): a DESCRIBED array (a `mojolearn_strided` descriptor) admitted once by the
            # core's one admission, as every X and function array is: its words from here on (one bit test otherwise).
            # Lane caps-behind-c: a TABLE of Arrow number columns admitted once in a dtype the declaration lists
            # (float32 for a float32-only array, so no second cast)
            var inout = spec.role == SCHEMA_ARRAY_INOUT
            if inout and (word & ADMIT_LAYOUT_STRIDED) != 0:
                # lane w682c: a broadcast view (or two planes, Rata Die ticks) cannot be written back: refused before
                # any element is read
                var why = admission_writable_refusal(data)
                if why.byte_length() > 0:
                    raise Error("ValueError: " + _what(est, method.name) + ": " + spec.name + " is written in place "
                        + why)
            var desc = data
            var a = _admit_entry(spec, data, word, block)
            if inout and a.copied:
                # lane w682c (THE WRITE-BACK; was refused for every copy): an INOUT array copied for its LAYOUT alone (a
                # strided view, the other byte order, a column-major array of rank 3 or more) in its own dtype is the
                # member's buffer, written back into the caller's memory after the member call
                # (`member_array_block_write_back`); a copy of ANOTHER dtype (a float64 weight rounded to float32, a
                # table) keeps the refusal: its values could not be written back as they were given
                if (word & ADMIT_LAYOUT_STRIDED) == 0 or (a.word & 255) != Int(
                        MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=desc)[unsafe_offset=1]):
                    raise Error("TypeError: " + _what(est, method.name) + ": " + spec.name + " is written in place, "
                        + "so it must be float32 (the core writes it without a cast)")
                block.back.append(0)
                block.back.append(a.address)
                block.back.append(desc)
                block.back.append(0)
                block.back.append(0)
            data = a.address
            rank = a.rank
            shape_at = a.shape
            word = a.word
            same = False
        elif data != 0 and (word & MEMBER_LAYOUT_SPARSE) != 0 and sparse_parts_described(data):
            # lane w484a (the Python adapter's UMAP.fit_transform(None, graph=G): "a sparse X's flags are ..."): a
            # SPARSE array whose parts are strided descriptors (MOJOLEARN_SPARSE_STRIDED_PARTS: Python's and Julia's
            # form; C, C++, Rust, Go, R, MATLAB, Lean send the plain one) admitted once into the plain counted
            # descriptor every sparse reader takes, as a sparse X (capi `_strided_in`) and a function's sparse array
            # (core/function_call.mojo `_strided_views`) are; kept in `admitted`, alive with the block. One load and one
            # AND for a plain descriptor
            data = sparse_strided_parts(data, spec.name, block.admitted)
            same = False
        if data != 0:
            var empty = _empty_word(spec, rank, shape_at, word)
            if empty >= 0:
                word = empty
                same = False
            _array_check(spec.name, spec, data, rank, word, est, method.name, device_ok)
        if data != 0 and ((spec.f32_only() and ((word & 255) != MEMBER_F32 or (word & MEMBER_LAYOUT_COLUMN_MAJOR) != 0))
                          or (spec.role == SCHEMA_ARRAY_INOUT and (word & MEMBER_LAYOUT_COLUMN_MAJOR) != 0)):
            # declared float32 only, given column-major (another dtype was refused by `_array_check` above, lane
            # w65-f32-weights): its C-order copy once (`_cast_f32`), the block's own buffer from here on. Lane w682c:
            # an INOUT one (float32: `_array_check` refused any other dtype given column-major) is written back into
            # the caller's column order after the member call (form 1 of `block.back`, member_convert's column-major
            # destination); was refused "must be float32 in C order"
            if rank > 2 and (word & MEMBER_LAYOUT_COLUMN_MAJOR) != 0:
                # audit w682d: a DENSE column-major word above rank 2 has no 2-d view: `_cast_f32` read it as (leading
                # extents) x last in column order, which puts the leading axes in Fortran order, not C order (a (2, 3, 4)
                # array's element (1, 0, k) read as row 1 where C order puts it at row 3), so a weight was read wrongly
                # and an INOUT array would be written back wrongly. Refused as the function call refuses it (core/
                # function_call.mojo `_admit_view`): every adapter describes such an array (a descriptor's strides
                # carry any layout, read and written back exactly). Refusal path only: the column-major bit was tested
                raise Error("TypeError: " + _what(est, method.name) + ": " + spec.name + " has rank " + String(rank)
                    + "; an array of rank above 2 is given row-major (C order), or described (mojolearn_strided) in "
                    + "another layout")
            var cast_at = _cast_f32(data, rank, shape_at, word, block)
            if spec.role == SCHEMA_ARRAY_INOUT:
                var lead = _lead_last(rank, shape_at)
                block.back.append(1)
                block.back.append(cast_at)
                block.back.append(data)
                block.back.append(lead[0])
                block.back.append(lead[1])
            block.ptrs.append(cast_at)
            word = MEMBER_F32
            same = False
        else:
            block.ptrs.append(data)
        block.ranks.append(Int64(rank))
        block.shapes.append(shape_at)
        block.dtypes.append(Int64(word))
    if same:
        # the caller's own words in the declared order with no cast: passed through (no copy per call)
        block.through = True
    return block^


def member_array_block_from_base(mut block: MemberArrayBlock, method: SchemaMethod, est: String, base: Int, n: Int,
                                 arrays: Int, ranks: Int, shapes: Int, dtypes: Int) raises:
    """(2026-12-16, Andrew: "Accept one-based gene positions in R ... Preserve zero-based native internals") The
    declared arrays the schema marks "positions" (SchemaArray.positions: SCVI's gene_list) of a block a caller of index
    base `base` gave (a state made with "__index_base__" 1: R, Julia, MATLAB), taken to the core's 0 ONCE before the
    member reads them: an int32 / int64 entry is copied into the block's own buffer (`admitted`, alive past the member
    call; core/index_base.mojo `index_base_take`, one pass split over the host's cores) and the block points at the
    copy; the caller's array is never written. A 0 / 1 mask the array also takes (U8, BOOL, where the schema says so:
    SchemaArray.positions_mask) passes as given; any other
    dtype from a 1-based caller is refused in words (a float position is not taken: give integers). A 0 or negative
    position is refused in words naming the item. Only a call with base 1 to a method with a marked array pays more
    than the one scan of its few declared arrays; base 0 returns at once. A block passed through (the caller's own
    words) is laid into the block's lists first, so the entry can point at the copy. Serial by nature: a few entries."""
    if base == 0 or method.arrays_named:
        return  # (a caller-named block, a state_dict, holds no declared positions: the generator marks none there)
    var marked = False
    for j in range(len(method.arrays)):  # small-loop(the method's declared arrays)
        marked = marked or method.arrays[j].positions
    if not marked:
        return
    if block.through:
        # the caller's words in the declared order (`member_array_block` checked them): laid into the lists once
        for i in range(n):  # small-loop(the arrays of one call)
            block.ptrs.append(Int(_array_word(arrays, i)))
            block.ranks.append(_array_word(ranks, i))
            block.shapes.append(Int(_array_word(shapes, i)))
            block.dtypes.append(_array_word(dtypes, i))
        block.through = False
    for j in range(len(method.arrays)):  # small-loop(the method's declared arrays)
        if method.arrays[j].variadic:
            break  # (an entry after a list is not at its declared place; the generator marks no array there)
        if not method.arrays[j].positions or j >= len(block.ptrs) or block.ptrs[j] == 0:
            continue
        var name = method.arrays[j].name.copy()
        var code = Int(block.dtypes[j]) & 0xFF
        var masked = method.arrays[j].positions_mask
        if masked and (code == MEMBER_U8 or code == MEMBER_BOOL or code == MEMBER_BOOL32):
            continue  # a mask of 0 / 1 entries the array also takes (SchemaArray.positions_mask): no positions
        if code != MEMBER_I32 and code != MEMBER_I64:
            # (w408a) any other dtype from a 1-based caller, uint8 included where the array takes no mask (a graph
            # layer's edge_index): refused, never passed on unshifted (was: every U8 passed as a mask, and int8 /
            # uint32 were told "give them as integers")
            raise Error("TypeError: " + _what(est, method.name) + ": " + name + " holds positions counted from "
                + String(base) + " in this language: give them as int32 or int64 integers"
                + (String(", or as a mask of 0 / 1 entries") if masked else String("")))
        var count = 1
        var rank = Int(block.ranks[j])
        if block.shapes[j] != 0:
            var extents = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=block.shapes[j])
            for k in range(rank):  # small-loop(one array's rank)
                count *= Int(extents[unsafe_offset=k])
        var width = 8 if code == MEMBER_I64 else 4
        var copy = List[UInt64](length=max((count * width + 7) // 8, 1), fill=UInt64(0))
        var dst = Int(copy.unsafe_ptr())
        var bad = index_base_take(block.ptrs[j], dst, count, code, base, False)
        if bad >= 0:
            var value = (Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=block.ptrs[j])[unsafe_offset=bad])
                         if code == MEMBER_I64
                         else Int(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=block.ptrs[j])[unsafe_offset=bad]))
            raise Error("ValueError: " + _what(est, method.name) + ": " + name + " holds positions counted from "
                + String(base) + " in this language; item number " + String(bad + 1) + " of " + name + " is "
                + String(value) + ", below " + String(base) + " (0 and negative values name no position here)")
        block.ptrs[j] = dst
        block.admitted.append(copy^)


def member_array_block_into(mut block: MemberArrayBlock, mut call: MemberCall, n: Int, arrays: Int, ranks: Int,
                            shapes: Int, dtypes: Int):
    """The block's words into the member's call (the appended MemberCall words; contract A2)."""
    if block.through:
        call.arrays = arrays
        call.array_count = n
        call.array_ranks = ranks
        call.array_shapes = shapes
        call.array_dtypes = dtypes
        call.array_keys = block.keys
        return
    call.arrays = Int(block.ptrs.unsafe_ptr())
    call.array_count = len(block.ptrs)
    call.array_ranks = Int(block.ranks.unsafe_ptr())
    call.array_shapes = Int(block.shapes.unsafe_ptr())
    call.array_dtypes = Int(block.dtypes.unsafe_ptr())
    call.array_keys = block.keys  # 0 for a declared block; a named block's keys (lane core11: admitted entries)
    # lane w27-core (THE LIFETIME RULE; SAGEConv kept a column-major x's admitted copy for its next backward and read
    # freed storage): which entries are the core's copies (`held` casts, `admitted` conversions), which die with this
    # call (MemberCall.array_copied). Once per call, over the block's entries and its few copies; nothing on the
    # pass-through path above
    var copied = 0
    for i in range(len(block.ptrs)):  # small-loop(the block's entries)
        var p = block.ptrs[i]
        var mine = False
        for h in range(len(block.held)):  # small-loop(the core's float32 casts of this call)
            mine = mine or p == Int(block.held[h].unsafe_ptr())
        for h in range(len(block.admitted)):  # small-loop(the core's converted copies of this call)
            mine = mine or p == Int(block.admitted[h].unsafe_ptr())
        if mine:
            copied |= 1 << min(i, 63)
    call.array_copied = copied
