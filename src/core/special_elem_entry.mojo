# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ENTRY OF THE ELEMENTWISE SPECIAL FUNCTIONS (lane w744, 2026-12-23): `mojolearn.special.elementwise.v1`, one
Python-free `NativeDescriptorCall` for the public functions of core/schema/functions/special_elementwise.json,
scipy.special's under their names: the gamma family and combinatorics, the error-function family, information and robust
losses, elementary functions, the exponential and trigonometric integrals, and the Bessel functions of a real order.

ONE TABLE, ONE KERNEL SHAPE. The operation word names a row (core/special_elem_eval.mojo `sx_row`: a kernel, and the
constant operands of a name that is another function at a fixed argument); the kernel is chosen once per call, each a
compile-time instance of the one element step `sx_element[OP]`. `special_elem_entry_v1[DEVICE]` is named at compile time
by the route row (signal/function_rows_special_elem.mojo): DEVICE False the host column (fixed chunks of elements across
the host's cores), True a GPU column (one upload of each operand, one launch of one thread per element, one download).

WHY A TABLE BESIDE `mojolearn.special.functions.v1` (core/special_fn_entry.mojo): that one's request holds two operands
and one result, and FunctionTransformer instantiates its whole range of codes. The admission's pieces are shared: the
plan, the broadcast, the operands and the uploads are the tails table's (core/special_tails_entry.mojo,
special_tails_eval.mojo, special_tails_device.mojo).

THE REQUEST (borrowed until return; SPECIAL_ELEM_ADDRESSES / _INTS / _FLOATS):
  addresses  0, 1, 2 the operands in SciPy's order, 3 out (0: not given; device memory when its dtype word carries
             core/device_write.mojo DEVICE_ARRAY_BIT, on a GPU column only)
  ints       operand k: its rank at 10 k, its extents at 10 k + 1 .. 10 k + 8, its dtype at 10 k + 9; out's at 30 .. 39;
             40 the function's flag (comb's repetition, the factorials' extend: 0 'zero', 1 'complex')
  floats     none
THE RESULT WORD: a RESULT of one field "result" (fresnel: "S", "C"; shichi and sici: "si", "ci") of the broadcast shape,
float32 when every operand of rank 1 or more is float32, else float64 (NumPy 2's promotion, the module's one rule:
core/special_tails_entry.mojo THE C FORM); wofz's is complex64. 0 when `out` was given.

Refusals: NumPy's words for operands that do not broadcast and an `out` of another shape; SciPy's for multigammaln's d
and a and for factorialk's k. A value outside a function's domain is not an error: its element is NaN, as SciPy answers.

CARE: everything but the elements is once per call (at most three operands of at most eight axes, the plan's 71 words, one
allocation a result). multigammaln alone reads its operand once more, for SciPy's refusal. No state: a second binary
compiling this file holds nothing.
"""
from core.core_devctx_slot import CORE_DEVCTX_SLOT
from core.d64_words import D64, D64_ONE, dv
from core.device_work_lock import DeviceWorkHold, device_work_entry
from core.device_write import DEVICE_ARRAY_BIT, land_words
from core.fn_entry_kit import FnIntPtr, FnResult, FN_C64, FN_F32, FN_F64, FN_I32, FN_I64, fn_array, fn_as_f32
from core.host_parallel import host_parallelize
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.neural_context import process_ctx
from core.cast_in import f32_to_f64_bits, f64_to_f32_bits
from core.special_elem_eval import (
    sx_element, sx_results, sx_row, SX_C64, SX_COMB, SX_END, SX_FACTORIALK, SX_FRESNEL, SX_KERNELS, SX_MULTIGAMMALN, SX_OPERANDS, SX_WOFZ,
)
from core.special_tails_device import _bytes_up
from core.special_tails_entry import _broadcast, _np_shape, _put_operand, _same
from core.special_tails_eval import (
    TailsP, TAILS_OPERANDS, TAILS_PLAN_WORDS, TAILS_RANK_MAX, TD_F32, TD_F64, TM_ABSENT, TP_COUNT, TP_DEFAULT, TP_DTYPE,
    TP_EXT, TP_MODE, TP_N, TP_OPS, TP_OP_WORDS, TP_OUT_F32, TP_RANK,
)
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext

comptime SPECIAL_ELEM_ABI = "mojolearn.special.elementwise.v1"
comptime SPECIAL_ELEM_OPERATION_COUNT = SX_END
#: the operations as text (tools/ops/gen_function_schema.py `entry_facts` reads the codes); 45, K itself, has no name of
#: its own here
comptime SPECIAL_ELEM_OPERATIONS = "1 gamma -;2 loggamma -;3 rgamma -;4 gammasgn -;5 beta -;6 betaln -;7 poch -;8 multigammaln -;9 binom -;10 comb -;11 perm -;12 factorialk -;13 erfinv -;14 erfcinv -;15 erfcx -;16 erfi -;17 dawsn -;18 wofz -;19 voigt_profile -;20 fresnel -;21 kl_div -;22 huber -;23 pseudo_huber -;24 cbrt -;25 exp2 -;26 exp10 -;27 cosm1 -;28 powm1 -;29 sinc -;30 exprel -;31 sindg -;32 cosdg -;33 tandg -;34 cotdg -;35 radian -;36 agm -;37 expi -;38 expn -;39 shichi -;40 sici -;41 spence -;42 jv -;43 yv -;44 iv -;45 kn -;46 factorial -;47 factorial2 -;48 exp1 -;49 j0 -;50 j1 -;51 y0 -;52 y1 -;53 ive -;54 i0e -;55 i1 -;56 i1e -;57 k0e -;58 k1e -"
comptime SPECIAL_ELEM_ADDRESSES = 4
comptime SPECIAL_ELEM_INTS = 41
comptime SPECIAL_ELEM_FLOATS = 0

comptime _A_OUT = 3
comptime _I_STRIDE = 10
comptime _I_OUT = 30
comptime _I_FLAG = 40

#: elements per host task: a FIXED split (the answer never depends on the core count)
comptime _HOST_CHUNK = 1024
#: the grain rule's scalar operations per element (a series or fraction of tens of terms)
comptime _WORK_PER_ELEMENT = 256
comptime _TPB = 128
#: the grid's block bound (the kernel strides over the rest)
comptime _MAX_BLOCKS = 65535


def _name(op: Int) -> String:
    """The public path of operation `op`, read from the table's own text (refusals only)."""
    var table = String(SPECIAL_ELEM_OPERATIONS)
    var rows = table.split(";")
    if op < 1 or op > len(rows):
        return "mojolearn.special function " + String(op)
    var row = String(rows[op - 1])
    var words = row.split(" ")
    return "mojolearn.special." + String(words[1])


def _number_text(x: Float64) -> String:
    """A whole number without its decimal point, as Python prints the int it was given."""
    if abs(x) < 1.0e15 and x == Float64(Int(x)):
        return String(Int(x))
    return String(x)


struct _Call(Movable):
    """One call after admission: the plan's words, the operands' addresses by slot, the result's shape, dtype and
    element count, and the float32 words of a wofz operand given as integers (kept until the elements are written)."""
    var kernel: Int
    var plan: List[UInt64]
    var addresses: List[Int]
    var shape: List[Int]
    var dtype: Int
    var count: Int
    var held: List[Float32]

    def __init__(out self, kernel: Int):
        self.kernel = kernel
        self.plan = List[UInt64](length=TAILS_PLAN_WORDS, fill=UInt64(0))
        self.addresses = List[Int](length=SX_OPERANDS, fill=0)
        self.shape = List[Int]()
        self.dtype = FN_F64
        self.count = 1
        self.held = List[Float32]()


def _constant(mut plan: List[UInt64], slot: Int, word: D64):
    """Slot `slot` holds one word for every element and reads no memory."""
    var at = TP_OPS + slot * TP_OP_WORDS
    plan[at + TP_MODE] = UInt64(TM_ABSENT)
    plan[at + TP_DTYPE] = UInt64(TD_F64)
    plan[at + TP_COUNT] = UInt64(1)
    plan[at + TP_DEFAULT] = word


def _word_of(address: Int, dtype: Int) -> D64:
    """The one word of a rank-0 operand, as binary64."""
    if dtype == FN_F32:
        return f32_to_f64_bits(UInt64(MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=address)[0]))
    return MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=address)[0]


def _admit(op: Int, a: FnIntPtr, q: FnIntPtr) raises -> _Call:
    """The operands' dtypes, NumPy's broadcast of their shapes, the result's dtype and the plan (module note)."""
    var row = sx_row(op)
    var call = _Call(row.kernel)
    _constant(call.plan, 0, row.word0)
    _constant(call.plan, 1, row.word1)
    var flagged = row.kernel == SX_COMB or row.kernel == SX_FACTORIALK
    _constant(call.plan, 2, D64_ONE if flagged and q[_I_FLAG] != 0 else row.word2)
    for slot in range(SX_OPERANDS, TAILS_OPERANDS):  # small-loop(the plan's slots this table leaves empty)
        _constant(call.plan, slot, UInt64(0))
    var shapes = List[List[Int]]()
    var dtypes = List[Int]()
    var arrays_f32 = True
    var any_array = False
    var scalars_f32 = True
    for k in range(row.given):  # driver-loop: over the function's operands
        var x = fn_array(a, q, k, _I_STRIDE * k, _I_STRIDE * k + 9)
        if not x.given():
            raise Error("RuntimeError: " + _name(op) + ": a required argument is not lent")
        var dtype = x.dtype
        var address = x.address
        if row.kernel == SX_WOFZ and (dtype == FN_I32 or dtype == FN_I64):
            var single = fn_as_f32(x)
            address = single.address
            dtype = FN_F32
            swap(call.held, single.held)
        elif dtype != FN_F32 and dtype != FN_F64 and not (row.kernel == SX_WOFZ and dtype == FN_C64):
            raise Error("TypeError: " + _name(op) + ": an argument of dtype code " + String(dtype)
                        + " is not supported")
        if x.rank() == 0:
            scalars_f32 = scalars_f32 and dtype == FN_F32
        else:
            any_array = True
            arrays_f32 = arrays_f32 and dtype == FN_F32
        call.addresses[row.first + k] = address
        shapes.append(x.dims.copy())
        dtypes.append(dtype)
    call.shape = _broadcast(shapes)
    if len(call.shape) > TAILS_RANK_MAX:
        raise Error("ValueError: " + _name(op) + ": the result has " + String(len(call.shape))
                    + " axes; the C interface holds arrays of at most " + String(TAILS_RANK_MAX))
    var single_loop = arrays_f32 if any_array else scalars_f32
    if row.kernel == SX_WOFZ:
        call.dtype = FN_C64
    elif single_loop:
        call.dtype = FN_F32
    for k in range(row.given):  # driver-loop: over the function's operands
        var slot = row.first + k
        if single_loop and row.kernel != SX_WOFZ and len(shapes[k]) == 0 and dtypes[k] == FN_F64:
            # a Python number in a float32 loop is cast to float32 first, as NumPy casts it (round to nearest even)
            _constant(call.plan, slot, f32_to_f64_bits(UInt64(f64_to_f32_bits(_word_of(call.addresses[slot], FN_F64)))))
            call.addresses[slot] = 0
            continue
        _put_operand(call.plan, slot, shapes[k], dtypes[k], call.shape)
        if dtypes[k] == FN_C64:
            call.plan[TP_OPS + slot * TP_OP_WORDS + TP_DTYPE] = UInt64(SX_C64)
    for d in range(len(call.shape)):  # driver-loop: over the result's axes
        call.count *= call.shape[d]
        call.plan[TP_EXT + d] = UInt64(call.shape[d])
    call.plan[TP_N] = UInt64(call.count)
    call.plan[TP_RANK] = UInt64(len(call.shape))
    call.plan[TP_OUT_F32] = UInt64(1 if call.dtype == FN_F32 else 0)
    if row.kernel == SX_MULTIGAMMALN:
        _check_multigammaln(a, q)
    if op == SX_FACTORIALK:
        _check_step(a, q)
    return call^


def _check_step(a: FnIntPtr, q: FnIntPtr) raises:
    """factorialk's k: one number; a positive whole one with extend='zero', a positive one with extend='complex'."""
    var k = fn_array(a, q, 1, _I_STRIDE, _I_STRIDE + 9)
    if k.rank() != 0:
        raise Error("ValueError: mojolearn.special.factorialk: k must be one number, got an array of shape "
                    + _np_shape(k.dims))
    var step = dv(_word_of(k.address, k.dtype))
    if q[_I_FLAG] == 0:
        if not (step >= 1.0) or not (step < 9.0e15) or step != Float64(Int(step)):
            raise Error("ValueError: For `extend='zero'`, k must be a positive integer, received: " + _number_text(step))
        return
    if step == 0.0:
        raise Error("ValueError: Parameter k cannot be zero!")
    if not (step > 0.0):
        raise Error("ValueError: mojolearn.special.factorialk: k must be positive, received: " + _number_text(step)
                    + " (a negative k gives complex values)")


def _check_multigammaln(a: FnIntPtr, q: FnIntPtr) raises:
    """SciPy's two refusals: d one positive whole number, and every a above (d - 1) / 2."""
    var d = fn_array(a, q, 1, _I_STRIDE, _I_STRIDE + 9)
    var dim = dv(_word_of(d.address, d.dtype)) if d.rank() == 0 else 0.0
    if not (dim >= 1.0) or not (dim <= 1.0e6) or dim != Float64(Int(dim)):
        raise Error("ValueError: d should be a positive integer (dimension)")
    var x = fn_array(a, q, 0, 0, 9)
    var bound = 0.5 * (dim - 1.0)
    var address = x.address
    var single = x.dtype == FN_F32
    var n = x.count()
    var chunks = (n + _HOST_CHUNK - 1) // _HOST_CHUNK
    var bad = List[Bool](length=max(chunks, 1), fill=False)
    var bad_at = MutPointer[Bool, MutUntrackedOrigin](unsafe_from_address=Int(bad.unsafe_ptr()))

    def one(c: Int) {imm address, imm single, imm bound, imm n, imm bad_at}:
        var found = False
        for i in range(c * _HOST_CHUNK, min((c + 1) * _HOST_CHUNK, n)):  # one chunk's elements
            var value: Float64
            if single:
                value = Float64(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address)[i])
            else:
                value = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=address)[i]
            found = found or value <= bound
        bad_at[c] = found

    host_parallelize(one, chunks, n)
    for c in range(chunks):  # small-loop(one flag per chunk)
        if bad[c]:
            raise Error("ValueError: condition a > 0.5 * (d-1) (" + String(bound) + ") not met")


def _item_bytes(dtype: Int) -> Int:
    return 4 if dtype == FN_F32 else 8


# ---------------------------------------------------------------- the host column


def _host_run[OP: Int](call: _Call, dst0: Int, dst1: Int):
    """Kernel OP over the plan's elements, in fixed chunks across the host's cores."""
    var plan = TailsP(unsafe_from_address=Int(call.plan.unsafe_ptr()))
    var o0 = TailsP(unsafe_from_address=call.addresses[0])
    var o1 = TailsP(unsafe_from_address=call.addresses[1])
    var o2 = TailsP(unsafe_from_address=call.addresses[2])
    var d0 = TailsP(unsafe_from_address=dst0)
    var d1 = TailsP(unsafe_from_address=dst1)
    var n = call.count
    var chunks = (n + _HOST_CHUNK - 1) // _HOST_CHUNK

    def one(c: Int) {imm plan, imm o0, imm o1, imm o2, imm d0, imm d1, imm n}:
        for i in range(c * _HOST_CHUNK, min((c + 1) * _HOST_CHUNK, n)):  # one chunk's elements, each independent
            sx_element[OP](plan, i, o0, o1, o2, d0, d1)

    host_parallelize(one, chunks, n * _WORK_PER_ELEMENT)
    _ = len(call.plan)  # read through its address by the tasks: named again past the split


# ---------------------------------------------------------------- the device column


def k_special_elem[OP: Int](plan: TailsP, o0: TailsP, o1: TailsP, o2: TailsP, dst: TailsP, second: Int64, n: Int64):
    """One element per thread, grid-stride: `sx_element[OP]`. A second result's elements start `second` words into
    `dst`."""
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while i < Int(n):
        sx_element[OP](plan, i, o0, o1, o2, dst, dst + Int(second))
        i += stride


def _operand_bytes(call: _Call, slot: Int) -> Int:
    """The lent bytes of the operand in `slot` (0 when it is a constant)."""
    if call.addresses[slot] == 0:
        return 0
    var at = TP_OPS + slot * TP_OP_WORDS
    return Int(call.plan[at + TP_COUNT]) * (4 if Int(call.plan[at + TP_DTYPE]) == TD_F32 else 8)


def _device_run[OP: Int](ctx: DeviceContext, call: _Call, dst0: Int, dst1: Int, out_word: Int) raises:
    """One upload of the plan and of each operand as lent, one launch, one download of each result (or, into a caller's
    device `out`, device to device), one wait."""
    var n = call.count
    var plan = _bytes_up(ctx, Int(call.plan.unsafe_ptr()), TAILS_PLAN_WORDS * 8)
    # driver work: the operand slots, each held in its own var for the launch (AGENTS.md part 6)
    var b0 = _bytes_up(ctx, call.addresses[0], _operand_bytes(call, 0))
    var b1 = _bytes_up(ctx, call.addresses[1], _operand_bytes(call, 1))
    var b2 = _bytes_up(ctx, call.addresses[2], _operand_bytes(call, 2))
    var out_bytes = n * _item_bytes(call.dtype)
    # each result in whole 64-bit words, the second after the first
    var words = (out_bytes + 7) // 8
    var dst = ctx.enqueue_create_buffer[DType.uint8](words * 8 * sx_results(OP))
    var blocks = max(1, min(_MAX_BLOCKS, (n + _TPB - 1) // _TPB))
    ctx.enqueue_function[k_special_elem[OP]](
        plan.unsafe_ptr().bitcast[UInt64](), b0.unsafe_ptr().bitcast[UInt64](), b1.unsafe_ptr().bitcast[UInt64](),
        b2.unsafe_ptr().bitcast[UInt64](), dst.unsafe_ptr().bitcast[UInt64](), Int64(words), Int64(n),
        grid_dim=blocks, block_dim=_TPB,
    )
    var view0 = dst.create_sub_buffer[DType.uint8](0, out_bytes)
    land_words[DType.uint8](ctx, view0, dst0, out_bytes, out_word)
    comptime if sx_results(OP) == 2:
        var view1 = dst.create_sub_buffer[DType.uint8](words * 8, out_bytes)
        land_words[DType.uint8](ctx, view1, dst1, out_bytes, 0)
        ctx.synchronize()
        _ = view1^
    else:
        ctx.synchronize()
    # the buffers the launch and the copies read, named past the wait (AGENTS.md part 6)
    _ = view0^
    _ = dst^
    _ = plan^
    _ = b0^
    _ = b1^
    _ = b2^
    _ = len(call.plan)


def _run[DEVICE: Bool](call: _Call, dst0: Int, dst1: Int, out_word: Int) raises:
    """The instance of the call's kernel on this column (one compare per kernel, once per call)."""
    comptime for k in range(1, SX_KERNELS):
        if call.kernel == k:
            comptime if DEVICE:
                _device_run[k](process_ctx[CORE_DEVCTX_SLOT](), call, dst0, dst1, out_word)
            else:
                _host_run[k](call, dst0, dst1)
            return
    raise Error("RuntimeError: mojolearn.special: unknown operation " + String(call.kernel))


def _call_entry[DEVICE: Bool](op: Int, a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """One call: admission, the destination (the caller's `out` or the RESULT's fields), the elements, the RESULT (0 with
    `out`)."""
    var call = _admit(op, a, q)
    if a[_A_OUT] != 0:
        var given = fn_array(a, q, _A_OUT, _I_OUT, _I_OUT + 9)
        if given.dtype & ~DEVICE_ARRAY_BIT != call.dtype:
            raise Error("TypeError: " + _name(op) + ": out has dtype code " + String(given.dtype & ~DEVICE_ARRAY_BIT)
                        + "; the result has dtype code " + String(call.dtype) + " and is written to an array of that dtype")
        if not _same(given.dims, call.shape):
            raise Error("ValueError: non-broadcastable output operand with shape " + _np_shape(given.dims)
                        + " doesn't match the broadcast shape " + _np_shape(call.shape))
        if call.count > 0:
            _run[DEVICE](call, a[_A_OUT], 0, given.dtype)
        _ = len(call.held)
        return 0
    var names = List[String]()
    if call.kernel == SX_FRESNEL:
        names.append("S")
        names.append("C")
    elif sx_results(call.kernel) == 2:
        names.append("si")
        names.append("ci")
    else:
        names.append("result")
    var dtypes = List[Int](length=len(names), fill=call.dtype)
    var r = FnResult(names^, dtypes^)
    var first = r.alloc(0, call.shape)
    var second = r.alloc(1, call.shape) if sx_results(call.kernel) == 2 else 0
    if call.count > 0:
        _run[DEVICE](call, first, second, 0)
    _ = len(call.held)  # a wofz operand's float32 words are read by the run: named again past it
    return r.mint()


def _entry_body[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, nf: Int, result: Int, context: Int,
                              sink: NativeDescriptorError) -> Int:
    try:
        if (na != SPECIAL_ELEM_ADDRESSES or np != SPECIAL_ELEM_INTS or nf != SPECIAL_ELEM_FLOATS or not aa or not pp
                or not result):
            raise Error("RuntimeError: mojolearn.special elementwise entry: the request layout differs")
        if operation < 1 or operation >= SX_END:
            raise Error("RuntimeError: mojolearn.special: unknown operation " + String(operation))
        var handle = _call_entry[DEVICE](operation, FnIntPtr(unsafe_from_address=aa), FnIntPtr(unsafe_from_address=pp))
        FnIntPtr(unsafe_from_address=result)[] = handle
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


def special_elem_entry_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                                        result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry on the column DEVICE names (module note); a GPU column holds the device-work lock around the body
    (core/device_work_lock.mojo, re-entrant)."""
    comptime if DEVICE:
        var hold = DeviceWorkHold(device_work_entry())
        var status = _entry_body[DEVICE](operation, aa, na, pp, np, nf, result, context, sink)
        hold.give()
        return status
    else:
        return _entry_body[DEVICE](operation, aa, na, pp, np, nf, result, context, sink)
