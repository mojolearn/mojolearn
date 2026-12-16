# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE APPLE FAST BF16 FUNCTIONS' TYPED ENTRY (lane P3-F3a FN-LINALG, 2026-12-06): `mojolearn.linalg_fast.to_bf16`,
`from_bf16` and `matmul_bf16`, the doors of bindings/apple_fast_bf16_public_door.mojo (`fast_to_bf16_binding`,
`fast_from_bf16_binding`, `fast_matmul_bf16_binding`) moved into core, Python-free: the door's checks in its words
and order, then the door's own RUN (gemm/apple_fast_bf16_public_run.mojo `afn_to_bf16_run`, `afn_from_bf16_run`,
`afn_matmul_bf16_run`: the upload, the BF16 simdgroup kernel, the download, the wait; called, never copied). The
table `mojolearn.linalg_fast.functions.v1` exists on a GPU column only (its device process context): the route row
(core/function_rows_f3a.mojo) names this entry under `comptime if not MEMBER_ROUTE_COLUMN_HOST`, and the schema's
devices ["gpu"] refuse the CPU column before any row. A GPU build without the Apple fast candidate
(AFN_GEMM_BF16_MMA false: an identical build, a CUDA or HIP build) refuses every op in the door's words
(`_require_candidate`), as Python does: no identical fallback.

  op 0  to_bf16(x)                             x float32 of any rank -> the field `bits` (bfloat16, x's shape)
  op 1  from_bf16(bits)                        bits bfloat16 of any rank -> the field `values` (float32)
  op 2  matmul_bf16(a, b, *, transpose_a,      a float32 or bfloat16, b bfloat16, both 2-D; ints 0 transpose_a,
        transpose_b, out)                      1 transpose_b; output 0 the m x n float32 product (the caller's dst:
                                               Python's `out`)

THE REQUEST: core/function_call.mojo's descriptor words in gemm/linalg_fn_entry.mojo's layout (the same slots:
inputs at addresses 3 .., outputs at 9 ..; ints 8 .. 13 the inputs' dtypes, ints 16 + 9 j .. 24 + 9 j input j's
rank and extents (its rank_pack / extents_pack); addresses 13 and 15 .. 20 reserved). Lane GENFIX (the ONE spelling,
W2-GEN's conversion of linalg_fast.json: ints 71, "entry_result": true): this entry builds its OWN copy of the address
words with gemm/linalg_fn_entry.mojo `linalg_fn_own_words` (slot 13 its own RESULT field list, slots 15 + j the
address of input j's shape words) and mints its RESULT (`linalg_fn_mint`): to_bf16 / from_bf16 answer the handle
in the result word, matmul_bf16 0 (its product is the caller's dst at address 9). The door packs a C-contiguous host
copy of each operand; the generic call hands the caller's row-major buffer (or its one cast) directly, so this entry
reads the caller's words where the door read its copy: the same words, the same kernels.
Care: once per call (24 address words copied, six rank compares, one mint when a field was made); the device work is
the door's RUN (one context, a wait). State: none.
"""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_abi import MEMBER_F32
from gemm.contract import OP_NN, OP_NT, OP_TN
from gemm.apple_fast_bf16_public_run import _require_candidate, afn_to_bf16_run, afn_from_bf16_run, afn_matmul_bf16_run
from gemm.linalg_fn_entry import (
    LINALG_FN_ADDRESSES, LINALG_FN_INTS, LINALG_FN_FLOATS, LINALG_FN_IN0, LINALG_FN_OUT0, LINALG_FN_DTYPE0,
    LINALG_FN_DT_BF16, linalg_fn_shape, linalg_fn_field, linalg_fn_own_words, linalg_fn_mint,
)
from core.result_store import ResultArray

comptime LINALG_FAST_FN_ABI = "mojolearn.linalg_fast.functions.v1"
comptime LINALG_FAST_FN_OPERATION_COUNT = 3
#: gemm/linalg_fn_entry.mojo's request (the same slots; written as numbers for the generator's entry check)
comptime LINALG_FAST_FN_ADDRESSES = 24
comptime LINALG_FAST_FN_INTS = 71
comptime LINALG_FAST_FN_FLOATS = 8
#: The operation list a later tool reads (code, public name, the float words' parameter).
comptime LINALG_FAST_FN_OPERATIONS = "0 to_bf16 -;1 from_bf16 -;2 matmul_bf16 -"
comptime LINALG_FAST_FN_TO_BF16 = 0
comptime LINALG_FAST_FN_FROM_BF16 = 1
comptime LINALG_FAST_FN_MATMUL_BF16 = 2
#: `_shape_size`'s bound: the kernels' signed Int32 element counts and index products (not a benchmark-size cap)
comptime _INT32_MAX = 2147483647

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]


def _fast_input(a: _IntP, q: _IntP, which: Int, allow_f32: Bool, allow_bf16: Bool) raises -> Int:
    """`_Input(value, allow_f32, allow_bf16)` (bindings/apple_fast_bf16_public_door.mojo:84-121): float32 or bf16
    bits as allowed, every extent positive and the count within the kernels' Int32 indexing. The element count."""
    var dtype = q[LINALG_FN_DTYPE0 + which]
    var bf16 = dtype == LINALG_FN_DT_BF16
    var f32 = dtype == MEMBER_F32
    if (not bf16 and not f32) or (bf16 and not allow_bf16) or (f32 and not allow_f32):
        raise Error("fast BF16: expected float32 or uint16 BF16 bits with native byte order")
    var shape = linalg_fn_shape(a, which)
    var total = 1
    for axis in range(len(shape)):  # small-loop(shape: buffer rank metadata): one extent per axis
        var extent = shape[axis]
        if extent <= 0 or extent > _INT32_MAX // total:
            raise Error("fast BF16: shape must be nonempty and fit signed 32-bit kernel indexing")
        total *= extent
    return total


def _convert(a: _IntP, q: _IntP, narrow: Bool) raises:
    """`fast_to_bf16_binding` / `fast_from_bf16_binding` (:157-193): the refusals, then the door's RUN into a new
    field of the input's shape."""
    _require_candidate()
    var count = _fast_input(a, q, 0, narrow, not narrow)
    var shape = linalg_fn_shape(a, 0)
    var size = 2 if narrow else 4
    var data = List[UInt8](unsafe_uninit_length=max(count * size, 8))
    if narrow:
        afn_to_bf16_run(a[LINALG_FN_IN0], Int(data.unsafe_ptr()), count)
        linalg_fn_field(a, String("bits"), LINALG_FN_DT_BF16, shape, data^)
    else:
        afn_from_bf16_run(a[LINALG_FN_IN0], Int(data.unsafe_ptr()), count)
        linalg_fn_field(a, String("values"), MEMBER_F32, shape, data^)


def _matmul_bf16(a: _IntP, q: _IntP) raises:
    """`fast_matmul_bf16_binding` (:246-349): the candidate, the transposes, the operands (a float32 or bits, b
    bits, both 2-D), the contracted extents, then the door's RUN into output 0."""
    _require_candidate()
    var transpose_a = q[0] != 0
    var transpose_b = q[1] != 0
    if transpose_a and transpose_b:
        raise Error("fast matmul_bf16 supports NN, NT and TN, not both transposes")
    var a_count = _fast_input(a, q, 0, True, True)
    var b_count = _fast_input(a, q, 1, False, True)
    var left = linalg_fn_shape(a, 0)
    var right = linalg_fn_shape(a, 1)
    if len(left) != 2 or len(right) != 2:
        raise Error("fast matmul_bf16 requires two-dimensional operands")
    var m = left[1 if transpose_a else 0]
    var k = left[0 if transpose_a else 1]
    var n = right[0 if transpose_b else 1]
    var kb = right[1 if transpose_b else 0]
    if k != kb:
        raise Error("fast matmul_bf16: contracted extents differ")
    var op = OP_TN if transpose_a else (OP_NT if transpose_b else OP_NN)
    if not a[LINALG_FN_OUT0]:
        raise Error("RuntimeError: linalg function entry: the request layout differs")
    afn_matmul_bf16_run(a[LINALG_FN_IN0], a_count, q[LINALG_FN_DTYPE0] == LINALG_FN_DT_BF16, a[LINALG_FN_IN0 + 1],
                        b_count, a[LINALG_FN_OUT0], m, n, k, op)


def linalg_fast_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert (LINALG_FAST_FN_ADDRESSES == LINALG_FN_ADDRESSES and LINALG_FAST_FN_INTS == LINALG_FN_INTS
                     and LINALG_FAST_FN_FLOATS == LINALG_FN_FLOATS), "the linalg function entries share one request"
    try:
        if (na != LINALG_FAST_FN_ADDRESSES or np != LINALG_FAST_FN_INTS or nf != LINALG_FAST_FN_FLOATS
                or not aa or not pp or not result):
            raise Error("RuntimeError: linalg function entry: the request layout differs")
        if operation < 0 or operation >= LINALG_FAST_FN_OPERATION_COUNT:
            raise Error("RuntimeError: unknown linalg_fast function " + String(operation))
        # the entry's own address words (slot 13 its RESULT fields, 15 + j input j's shape words), as the linalg entry
        var own = List[Int](length=LINALG_FAST_FN_ADDRESSES, fill=0)
        var fields = List[ResultArray]()
        linalg_fn_own_words(aa, pp, own, fields)
        var a = _IntP(unsafe_from_address=Int(own.unsafe_ptr()))
        var q = _IntP(unsafe_from_address=pp)
        if operation == LINALG_FAST_FN_TO_BF16:
            _convert(a, q, True)
        elif operation == LINALG_FAST_FN_FROM_BF16:
            _convert(a, q, False)
        else:
            _matmul_bf16(a, q)
        var handle = linalg_fn_mint(fields)
        _ = len(fields)  # appended through `own[13]` by the ops above
        _ = len(own)  # read through `a` by every op above
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = handle
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
