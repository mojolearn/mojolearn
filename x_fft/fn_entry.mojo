# SPDX-License-Identifier: Apache-2.0
"""THE FFT FUNCTIONS' ENTRY (lane P3-F3b, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 7.1 row F3b and section 4):
`mojolearn.fft.functions.v1`, one Python-free `NativeDescriptorCall` for the eighteen public functions of
`mojolearn.fft` (bindings/mojolearn/fft.py): the typed entry of the sequence their Python door holds today
(bindings/x_fft_door.mojo `_one_axis`, `_many_axes`, `_freq`, `_shift`, `_admit_input`, `_output`): the input's
logical shape, numpy's defaults and refusals, the program words planned by the door's own typed decisions
(x_fft/fft_door_plan.mojo `fft_plan_one_axis` / `fft_plan_many_axes` / `fft_freq_words` / `fft_shift_words`: CALLED,
never copied), then RUN of the program on this library's column through the column's FFT program entry (the
COMPANION the route row names: x_fft/host/native_entry.mojo `fft_host_native_v1` on the CPU column, x_fft/native_entry.mojo
`fft_native_v1` on a GPU column; the entries the door's `x_fft_run_elsewhere` calls), so the bits are the door's on the
same column. The Python door keeps its own UNPACK until the Python pass, which switches it to this entry (its
`_one_axis` / `_many_axes` / `_freq` / `_shift` keep only the Python object reads).

THE OPERATION WORD: the door's codes (x_fft/fft_door_plan.mojo FFT_DOOR_FFT 1 .. FFT_DOOR_IFFTSHIFT 18).
THE REQUEST (borrowed until return; FFT_FN_ADDRESSES / _INTS / _FLOATS):
  addresses 0 a (float32 words, row-major, as the call body hands them: taken as given or cast once; 0 for fftfreq),
            1 out (the caller's float32 buffer, written in place; 0 when not given), 2 the column's FFT program entry
            (the address of a `NativeDescriptorCall`), 3 s (float64 elements lent by the schema; 0 None),
            4 axes (float64 elements; 0 None or one int)
  ints      0 n (Int64; FFT_FN_NONE for None; fftfreq's n), 1 axis, 2 norm (FFT_NORM_*), 3 pairs (0 / 1),
            4 s's element count, 5 axes' element count,
            6 s's form word, 7 axes' form word, 8 fftshift's one int axis: these three are written by the schema's
              union forms as FLOAT64 words (0.0 None, 1.0 a sequence, 2.0 one int; the axis its float value), so they
              are read here as float64 bits (`_word_float`), never as Int64,
            9 a's rank, 10 .. 17 a's extents (the call body's rank words: SHARED NEED SN1 of
              ~/mojolearn-evidence/briefs-20261206/p3-f3b-RESULT.md), 18 out's rank, 19 .. 26 out's extents,
            27 a's dtype after the core's admission (MEMBER_F32; FFT_FN_DTYPE_C64 once the C interface has a complex64
              dtype: SHARED NEED SN4)
  floats    0 d (fftfreq / rfftfreq)
THE RESULT WORD: a RESULT handle this entry mints (core/result_store.mojo `result_mint`) holding one field "result",
float32 of the result's shape (a complex result: its logical shape and a last axis of 2, the (re, im) pairs, which are
the bytes of numpy's complex64), or 0 when `out` was given (the result is in the caller's buffer, as Python returns
`out`). SHARED NEED SN2: the call body returns this word as the call's RESULT.

COMPLEX VALUES IN C. The C interface has no complex dtype yet (SN4). A complex input is a float32 (or float64, cast once)
array whose last axis of 2 holds (re, im), given with pairs=True: Python's `pairs=True` form, the same refusals. A
complex result is always returned in that form (float32, last axis 2): the bytes Python's complex64 '<c8' Array holds
for pairs=False. When the dtype word says FFT_FN_DTYPE_C64 (SN4), the input is complex whatever `pairs` says, as
Python's complex64 input is.

Refusals: the Python door's words (bindings/x_fft_door.mojo, x_fft/fft_door_plan.mojo), with the class word its ladder
raises. The kinds of n / axis / norm / pairs / s / axes and the device are refused before this entry by the function's
schema (core/schema/functions/fft.json), in the door's words.

Care: everything here is once per public call (the shape words, the plan, at most eight axes); the transform's own
parallel work is the program entry's, unchanged. One allocation of the result's words when no `out` is given (the
door allocates the same Array). No state, no global: a second binary compiling this file holds nothing.
"""
from std.memory import bitcast
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report, native_descriptor_call
from core.result_store import ResultArray, result_mint
from core.member_abi import MEMBER_F32
from core.member_schema_text import schema_float_repr
from core.tensor_view import shape_text
from x_fft.native_abi import FFT_OP_RUN_WORDS
from x_fft.fft_door_plan import (
    FFT_DOOR_FFT, FFT_DOOR_IFFT, FFT_DOOR_RFFT, FFT_DOOR_IRFFT, FFT_DOOR_HFFT, FFT_DOOR_IHFFT, FFT_DOOR_FFTN,
    FFT_DOOR_IFFTN, FFT_DOOR_RFFTN, FFT_DOOR_IRFFTN, FFT_DOOR_FFT2, FFT_DOOR_IFFT2, FFT_DOOR_RFFT2, FFT_DOOR_IRFFT2,
    FFT_DOOR_FFTFREQ, FFT_DOOR_RFFTFREQ, FFT_DOOR_FFTSHIFT, FFT_DOOR_IFFTSHIFT, FftPlanWords, fft_op_name,
    fft_plan_one_axis, fft_plan_many_axes, fft_freq_words, fft_shift_words,
)

comptime FFT_FN_ABI = "mojolearn.fft.functions.v1"
comptime FFT_FN_OPERATIONS = "1 fft; 2 ifft; 3 rfft; 4 irfft; 5 hfft; 6 ihfft; 7 fftn; 8 ifftn; 9 rfftn; 10 irfftn; 11 fft2; 12 ifft2; 13 rfft2; 14 irfft2; 15 fftfreq; 16 rfftfreq; 17 fftshift; 18 ifftshift"
#: the operation codes are 1 .. 18: the count the route row's entry word admits is the highest code plus one
comptime FFT_FN_OPERATION_COUNT = 19
comptime FFT_FN_ADDRESSES = 5
comptime FFT_FN_INTS = 28
comptime FFT_FN_FLOATS = 1

#: n=None (the schema's "none" for n): -2**62, a word no given n reaches without its own refusal first (any n < 1 is
#: refused by `fft_points` in numpy's words; only exactly -2**62 would read as None: DOUBT 3 of the lane's RESULT)
comptime FFT_FN_NONE = -4611686018427387904
#: the complex64 dtype code the C interface does not have yet (SN4: MOJOLEARN_DTYPE_C64); never written today
comptime FFT_FN_DTYPE_C64 = 8
#: the largest rank of a C array or RESULT field (core/function_call.mojo FUNCTION_RANK_MAX)
comptime FFT_FN_RANK_MAX = 8

# the request's slots (module note)
comptime _A_A = 0
comptime _A_OUT = 1
comptime _A_PROGRAM = 2
comptime _A_S = 3
comptime _A_AXES = 4
comptime _I_N = 0
comptime _I_AXIS = 1
comptime _I_NORM = 2
comptime _I_PAIRS = 3
comptime _I_S_COUNT = 4
comptime _I_AXES_COUNT = 5
comptime _I_S_FORM = 6
comptime _I_AXES_FORM = 7
comptime _I_AXIS_ONE = 8
comptime _I_A_RANK = 9
comptime _I_OUT_RANK = 18
comptime _I_A_DTYPE = 27

# what an input may be (bindings/x_fft_door.mojo `_WANT_*`)
comptime _WANT_REAL = 0
comptime _WANT_COMPLEX = 1
comptime _WANT_ANY = 3

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


@always_inline
def _word_float(q: _IntP, slot: Int) -> Float64:
    """An int slot a union form wrote as a float64 word (module note: ints 6, 7, 8)."""
    return bitcast[DType.float64](Int64(q[slot]))


def _dims(q: _IntP, at: Int) -> List[Int]:
    """The rank and extents the call body wrote at int `at` (rank), `at + 1` .. (extents)."""
    var rank = q[at]
    var dims = List[Int]()
    for k in range(min(max(rank, 0), FFT_FN_RANK_MAX)):  # driver-loop: over the array's axes (at most 8)
        dims.append(q[at + 1 + k])
    return dims^


def _same(a: List[Int], b: List[Int]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # driver-loop: over the output's axes
        if a[i] != b[i]:
            return False
    return True


def _int_list(address: Int, count: Int, what: String) raises -> List[Int]:
    """`_int_list` of the door (bindings/x_fft_door.mojo:113-122) over the float64 elements the schema lent: each
    element `operator.index` would take (a whole number), refused in the door's words otherwise. (A C number list
    does not say whether an element was a bool: DOUBT 4.)"""
    var found = List[Int]()
    if address == 0 or count <= 0:
        return found^
    var values = _F64P(unsafe_from_address=address)
    for i in range(count):  # driver-loop: over the caller's axes / lengths (at most the array's rank)
        var v = values[i]
        if v != v or v - v != 0.0 or Float64(Int(v)) != v:
            raise Error("TypeError: mojolearn.fft: " + what + " must be an integer, got " + schema_float_repr(v))
        found.append(Int(v))
    return found^


struct _FftInput(Movable):
    """The admitted input (bindings/x_fft_door.mojo `_Input`): its address, its LOGICAL shape (a complex input
    without its pair axis) and whether its words are real or (re, im) pairs."""
    var address: Int
    var dims: List[Int]
    var real: Bool

    def __init__(out self, address: Int, var dims: List[Int], real: Bool):
        self.address = address
        self.dims = dims^
        self.real = real


def _admit(fname: String, a: _IntP, q: _IntP, want: Int, pairs: Bool) raises -> _FftInput:
    """`_admit_input` (bindings/x_fft_door.mojo:197-234) after the core's admission: the rank and emptiness refusals,
    then the complex forms, in the door's order and words."""
    var shape = _dims(q, _I_A_RANK)
    if len(shape) < 1:
        raise Error("ValueError: mojolearn.fft." + fname + ": a must have at least one axis")
    for i in range(len(shape)):  # driver-loop: over the array's axes
        if shape[i] < 1:
            raise Error("ValueError: mojolearn.fft." + fname + ": a has no elements, shape " + shape_text(shape))
    if q[_I_A_DTYPE] == FFT_FN_DTYPE_C64:
        if want == _WANT_REAL:
            raise Error("TypeError: mojolearn.fft." + fname + ": a is complex ('<c8'); this transform takes real "
                        + "input (numpy refuses it too); pass the real part")
        return _FftInput(a[_A_A], shape^, False)
    if pairs and want != _WANT_REAL:
        if len(shape) < 2 or shape[len(shape) - 1] != 2:
            raise Error("ValueError: mojolearn.fft." + fname + ": with pairs=True a complex input is a real array "
                        + "whose last axis holds the (real, imaginary) pair, shape (..., 2); got shape "
                        + shape_text(shape))
        var dims = List[Int]()
        for i in range(len(shape) - 1):  # driver-loop: over the array's axes
            dims.append(shape[i])
        return _FftInput(a[_A_A], dims^, False)
    return _FftInput(a[_A_A], shape^, True)


def _mint(shape: List[Int], var data: List[UInt8]) raises -> Int:
    """The RESULT of one call: the field "result", float32 of `shape` (row-major; rank > 2 keeps every extent)."""
    var rank = len(shape)
    var rows = shape[0] if rank >= 1 else 1
    var cols = 0
    if rank >= 2:
        cols = 1
        for k in range(1, rank):  # driver-loop: over the result's axes
            cols *= shape[k]
    var field = ResultArray(String("result"), MEMBER_F32, rank, rows, cols, data^)
    if rank > 2:
        field.shape = shape.copy()
    var fields = List[ResultArray]()
    fields.append(field^)
    return result_mint(-1, fields^)


def _run(fname: String, var words: List[Int64], dims: List[Int], complex_out: Bool, in_address: Int, a: _IntP,
         q: _IntP, program: NativeDescriptorCall) raises -> Int:
    """`_transform` / `_job` / `_output` of the door: the destination (the caller's `out` of the result's shape, or
    the result's own words), the program's addresses, ONE program call on this column, then the RESULT (0 with
    `out`)."""
    var shape = dims.copy()
    if complex_out:
        shape.append(2)
    if len(shape) > FFT_FN_RANK_MAX:
        raise Error("ValueError: mojolearn.fft." + fname + ": the result has " + String(len(shape))
                    + " axes with its (real, imaginary) pair axis; the C interface holds arrays of at most "
                    + String(FFT_FN_RANK_MAX))
    var count = 1
    for k in range(len(shape)):  # driver-loop: over the result's axes
        count *= shape[k]
    var dst = a[_A_OUT]
    var own = List[UInt8]()
    if dst != 0:
        var given = _dims(q, _I_OUT_RANK)
        if not _same(given, shape):
            raise Error("ValueError: mojolearn.fft." + fname + ": out has shape " + shape_text(given)
                        + ", the result has shape " + shape_text(shape))
    else:
        own = List[UInt8](unsafe_uninit_length=max(count * 4, 8))
        dst = Int(own.unsafe_ptr())
    words[1] = Int64(in_address)
    words[2] = Int64(dst)
    var addresses: List[Int] = [Int(words.unsafe_ptr())]
    var ints: List[Int] = [len(words)]
    _ = native_descriptor_call(program, FFT_OP_RUN_WORDS, addresses, ints, List[Float64]())
    _ = len(words)  # read by the program through its address: named again past the call
    if a[_A_OUT] != 0:
        return 0
    return _mint(shape, own^)


def _transform(op: Int, a: _IntP, q: _IntP, program: NativeDescriptorCall) raises -> Int:
    """fft .. ihfft (`_one_axis`) and fftn .. irfft2 (`_many_axes`): norm and pairs are the schema's (read before
    the input, as the door reads them), then the input, then axis and n (or axes, then s), then the plan."""
    var fname = fft_op_name(op)
    var real_in = op == FFT_DOOR_RFFT or op == FFT_DOOR_IHFFT or op == FFT_DOOR_RFFTN or op == FFT_DOOR_RFFT2
    var real_out = op == FFT_DOOR_IRFFT or op == FFT_DOOR_HFFT or op == FFT_DOOR_IRFFTN or op == FFT_DOOR_IRFFT2
    var norm = q[_I_NORM]
    var pairs = q[_I_PAIRS] != 0
    var input = _admit(fname, a, q, _WANT_REAL if real_in else _WANT_COMPLEX, pairs)
    var words = List[Int64]()
    var dims = List[Int]()
    if op <= FFT_DOOR_IHFFT:
        var has_n = q[_I_N] != FFT_FN_NONE
        var prog = fft_plan_one_axis(op, input.real, input.dims, q[_I_AXIS], has_n, q[_I_N] if has_n else 0, norm)
        swap(words, prog.words)  # the aggregate stays whole (AGENTS.md part 6)
        swap(dims, prog.dims)
    else:
        var has_s = _word_float(q, _I_S_FORM) != 0.0
        var has_axes = _word_float(q, _I_AXES_FORM) != 0.0
        # the door reads axes before s (bindings/x_fft_door.mojo:456-457)
        var axes = _int_list(a[_A_AXES], q[_I_AXES_COUNT], "axes") if has_axes else List[Int]()
        var s = _int_list(a[_A_S], q[_I_S_COUNT], "s") if has_s else List[Int]()
        var prog = fft_plan_many_axes(op, input.real, input.dims, has_s, s, has_axes, axes, norm)
        swap(words, prog.words)
        swap(dims, prog.dims)
    return _run(fname, words^, dims, not real_out, input.address, a, q, program)


def _freq(op: Int, a: _IntP, q: _IntP, f: _F64P, program: NativeDescriptorCall) raises -> Int:
    """fftfreq / rfftfreq (`_freq`): n and d are the schema's (int() / float() of the door), then the door's range
    refusals (`fft_freq_words`), then the float32 frequencies of length count."""
    var fname = fft_op_name(op)
    var words = fft_freq_words(op, q[_I_N], f[0])
    var count = Int(words[4])
    var dims: List[Int] = [count]
    return _run(fname, words^, dims, False, 0, a, q, program)


def _shift(op: Int, a: _IntP, q: _IntP, program: NativeDescriptorCall) raises -> Int:
    """fftshift / ifftshift (`_shift`): the input (pairs never: the door passes False), then axes (None, one int or
    a sequence), then `fft_shift_words`; a complex input rolls whole pairs and returns complex."""
    var fname = fft_op_name(op)
    var input = _admit(fname, a, q, _WANT_ANY, False)
    var form = _word_float(q, _I_AXES_FORM)
    var axes = List[Int]()
    if form == 1.0:
        axes = _int_list(a[_A_AXES], q[_I_AXES_COUNT], "axes")
    elif form == 2.0:
        axes.append(Int(_word_float(q, _I_AXIS_ONE)))
    var words = fft_shift_words(op, input.real, input.dims, form != 0.0, axes)
    return _run(fname, words^, input.dims, not input.real, input.address, a, q, program)


def fft_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != FFT_FN_ADDRESSES or np != FFT_FN_INTS or nf != FFT_FN_FLOATS or not aa or not pp or not ff
                or not result):
            raise Error("RuntimeError: fft functions entry: the request layout differs")
        var a = _IntP(unsafe_from_address=aa)
        var q = _IntP(unsafe_from_address=pp)
        var f = _F64P(unsafe_from_address=ff)
        if not a[_A_PROGRAM]:
            raise Error("RuntimeError: fft functions entry: no FFT program entry on this column")
        var program = MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=a[_A_PROGRAM])[0]
        var handle: Int
        if operation >= FFT_DOOR_FFT and operation <= FFT_DOOR_IRFFT2:
            if a[_A_A] == 0:
                raise Error("RuntimeError: fft functions entry: a is not lent")
            handle = _transform(operation, a, q, program)
        elif operation == FFT_DOOR_FFTFREQ or operation == FFT_DOOR_RFFTFREQ:
            handle = _freq(operation, a, q, f, program)
        elif operation == FFT_DOOR_FFTSHIFT or operation == FFT_DOOR_IFFTSHIFT:
            if a[_A_A] == 0:
                raise Error("RuntimeError: fft functions entry: x is not lent")
            handle = _shift(operation, a, q, program)
        else:
            raise Error("RuntimeError: mojolearn.fft: unknown operation " + String(operation))
        _IntP(unsafe_from_address=result)[] = handle
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
