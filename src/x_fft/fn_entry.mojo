# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
  addresses 0 a (float32 words, row-major, as the call body hands them: taken as given or cast once; 0 for fftfreq;
              device memory when int 27 carries core/device_write.mojo DEVICE_ARRAY_BIT, lane w880),
            1 out (the caller's buffer, written in place; 0 when not given; device memory when int 28 carries
              core/device_write.mojo DEVICE_ARRAY_BIT), 2 the column's FFT program entry
            (the address of a `NativeDescriptorCall`), 3 s (float64 elements lent by the schema; 0 None),
            4 axes (float64 elements; 0 None or one int)
  ints      0 n (Int64; fftfreq's n; 0 when None), 1 axis, 2 norm (FFT_NORM_*), 3 pairs (0 / 1),
            4 s's element count, 5 axes' element count,
            6 s's form word, 7 axes' form word, 8 fftshift's one int axis, or a transform's dtype (`_I_WORD`): these three
              are written by the schema's union forms (0 None, 1 a sequence, 2 one int; the axis its value); read by `_word_int`, which takes both
              forms the reader may write (the plain float64 of the value today, the Int64's bits after F1's S4),
            9 a's rank, 10 .. 17 a's extents (the call body's `rank_pack` / `extents_pack` words: SHARED NEED SN1 of
              ~/mojolearn-evidence/briefs-20261206/audit-p3-f3b-RESULT.md), 18 out's rank, 19 .. 26 out's extents,
            27 a's dtype after the core's admission (MEMBER_F32, MEMBER_F64, FFT_FN_DTYPE_C64 or MEMBER_C128), 28 out's
              dtype (one of the same four),
            29 n's absent-value flag (the schema's `none_flag_word`: nonzero when n was given, 0 for None; SHARED
              NEED SN5: the function surface's one None flag, never an in-band sentinel)
            fftfreq / rfftfreq, which have no arrays (lane w1327): address 0 and int 27 are d's when it is a tensor on the
              device (the schema's "device_value": float 0 then holds the schema's stand-in), and int 28 is 1 for a caller
              that keeps the frequencies on the device (the schema's "device_answers")
  floats    0 d (fftfreq / rfftfreq)
THE RESULT WORD: a RESULT handle this entry mints (core/result_store.mojo `result_mint`) holding one field "result" of
the dtype and shape Python returns (`_output` of bindings/x_fft_door.mojo): a complex result is complex64 of its logical
shape (the '<c8' Array of pairs=False), or, with pairs=True, float32 of its logical shape and a last axis of 2; a real
result float32; or 0 when `out` was given (the result is in the caller's buffer, as Python returns `out`). The field of an
input lent on the device is a DEVICE FIELD (`_lent_answer`). SHARED NEED
SN2: the call body returns this word as the call's RESULT.

COMPLEX VALUES IN C (audit P3-F3b: the orchestrator's decision, MOJOLEARN_DTYPE_C64 / _C128, SHARED NEED SN4). A
complex64 array (interleaved float32 pairs, its extents the LOGICAL shape) is complex whatever `pairs` says, as Python's
complex64 input is; so is a complex128 array, cast once to complex64 for a float32 transform; a real array
with pairs=True is Python's pairs form (a last axis of 2 holding (re, im)). Results and `out` follow Python's dtypes:
complex64 (pairs=False) or float32 pairs (pairs=True) for a complex result, float32 for a real one.

A FLOAT64 TRANSFORM (lane w1471, 2027-01-02; the word `_I_WORD`, dtype='float64'): the same program over float64 words
(x_fft/fft_body.mojo THE WORD W), its result and `out` complex128, float64 pairs, or float64. x comes as the caller holds it,
float32, float64, complex64 or complex128, and is turned to the transform's word once, where it lies (`_FftGiven`): the cast
that the core made of a float64 or complex128 array before. The frequencies are float32's.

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
from core.member_dtypes import MEMBER_F32, MEMBER_C64
from core.member_dtypes import MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U32, MEMBER_U64, MEMBER_C128  # lane w649: shift
# audit w649a: fftshift / ifftshift of the one- and two-byte dtypes, moved as their bits over the host's cores
from core.member_dtypes import MEMBER_BOOL, MEMBER_I8, MEMBER_U8, MEMBER_I16, MEMBER_U16, MEMBER_F16
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from std.sys.info import num_logical_cores  # audit w649a: SciPy's workers bound (os.cpu_count())
from core.member_schema_text import schema_float_repr
from core.same_ints import same_ints
from core.tensor_view import shape_text
from core.device_write import on_device, DEVICE_ARRAY_BIT
from max.gpu.host import DeviceBuffer
from core.admitted_input import admitted_cast_f32, admitted_cast_f64
from core.cast_in import CAST_KIND_FLOAT
from core.lent_operand import LENT_RECAST, words_up
from core.device_result import DeviceAnswer  # lane w880: the answer to a lent input
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.session_context import sequence_ctx
from x_fft.fft_plan import FFT_OUT_ON_DEVICE, FFT_IN_ON_DEVICE, FFT_WORDS_F64, FFT_WORDS_INT
from x_fft.native_abi import FFT_OP_RUN_WORDS
from x_fft.fft_door_plan import (
    FFT_DOOR_FFT, FFT_DOOR_IFFT, FFT_DOOR_RFFT, FFT_DOOR_IRFFT, FFT_DOOR_HFFT, FFT_DOOR_IHFFT, FFT_DOOR_FFTN,
    FFT_DOOR_IFFTN, FFT_DOOR_RFFTN, FFT_DOOR_IRFFTN, FFT_DOOR_FFT2, FFT_DOOR_IFFT2, FFT_DOOR_RFFT2, FFT_DOOR_IRFFT2,
    FFT_DOOR_FFTFREQ, FFT_DOOR_RFFTFREQ, FFT_DOOR_FFTSHIFT, FFT_DOOR_IFFTSHIFT, FFT_DOOR_HFFTN, FFT_DOOR_IHFFTN,
    FFT_DOOR_HFFT2, FFT_DOOR_IHFFT2, FftPlanWords, fft_op_name,
    fft_plan_one_axis, fft_plan_many_axes, fft_freq_words, fft_shift_words,
)

comptime FFT_FN_ABI = "mojolearn.fft.functions.v1"
comptime FFT_FN_OPERATIONS = "1 fft; 2 ifft; 3 rfft; 4 irfft; 5 hfft; 6 ihfft; 7 fftn; 8 ifftn; 9 rfftn; 10 irfftn; 11 fft2; 12 ifft2; 13 rfft2; 14 irfft2; 15 fftfreq; 16 rfftfreq; 17 fftshift; 18 ifftshift; 23 hfftn; 24 ihfftn; 25 hfft2; 26 ihfft2"
#: the operation codes are 1 .. 18 and (lane w752) 23 .. 26, 19 .. 22 being the spherical transforms' own: the count the
#: route row's entry word admits is the highest code plus one
comptime FFT_FN_OPERATION_COUNT = 27
comptime FFT_FN_ADDRESSES = 5
comptime FFT_FN_INTS = 32  # audit w649a: ints 30 / 31, the transforms' workers and its given flag
comptime FFT_FN_FLOATS = 1

# TOMBSTONE-NOTE (audit P3-F3b, 2026-12-06): FFT_FN_NONE (n=None packed as -2**62, so a caller giving exactly that n
# got None's meaning) is gone: n's absent-value flag is int 29 (SN5).
#: complex64 (interleaved float32 pairs): MOJOLEARN_DTYPE_C64 / core/member_abi.mojo MEMBER_C64 of SHARED NEED SN4
#: lane AUDIT-W2-CORE: was 9 (MEMBER_U32 in the ONE dtype table): the call writes MEMBER_C64 (11) in a's / out's
#: dtype_pack words, and a RESULT field of code 9 reads as uint32; now the table's own word
comptime FFT_FN_DTYPE_C64 = MEMBER_C64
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
#: a transform's dtype (lane w1471; 0 None, 1 float32, 2 float64), in the word of fftshift's one int axis, which no transform's request
#: takes. ZERO WHEN UNSET: the core packs every request from words it makes as zeros (core/member_schema.mojo `_layout`)
comptime _I_WORD = 8
comptime _FLOAT64 = 2
comptime _I_A_RANK = 9
comptime _I_OUT_RANK = 18
comptime _I_A_DTYPE = 27
comptime _I_OUT_DTYPE = 28
comptime _I_FREQ_KEEP = 28  # lane w1327: fftfreq / rfftfreq take no `out`
comptime _I_N_GIVEN = 29
comptime _I_WORKERS = 30  # audit w649a: SciPy's workers (an int), read only when given
comptime _I_WORKERS_GIVEN = 31

# what an input may be (bindings/x_fft_door.mojo `_WANT_*`)
comptime _WANT_REAL = 0
comptime _WANT_COMPLEX = 1
comptime _WANT_ANY = 3

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


@always_inline
def _word_int(q: _IntP, slot: Int) -> Int:
    """An int slot a union form wrote (module note: ints 6, 7, 8). The schema reader writes a form's word as the
    plain float64 of its value today (core/member_schema.mojo, the form words) and as the bits of its Int64 after F1's
    S4: an Int64 of magnitude below 2**52 is the integer itself (no normal float64's bits are; 0.0 is 0 either way),
    anything else is a float64's bits (audit P3-F3b: the lane read only the float form, so S4 would have turned axis
    -1 into NaN and the form word 2 into 1e-323)."""
    var raw = q[unsafe_offset=slot]
    if raw > -4503599627370496 and raw < 4503599627370496:
        return raw
    return Int(bitcast[DType.float64](Int64(raw)))


def _dtype_words(dtype: Int) -> String:
    """A C dtype as the door prints a buffer's ('<f4'); refusals only."""
    if dtype == MEMBER_F32:
        return String("'<f4'")
    if dtype == FFT_FN_DTYPE_C64:
        return String("'<c8'")
    return "dtype code " + String(dtype)


def _dims(q: _IntP, at: Int) -> List[Int]:
    """The rank and extents the call body wrote at int `at` (rank), `at + 1` .. (extents)."""
    var rank = q[unsafe_offset=at]
    var dims = List[Int]()
    for k in range(min(max(rank, 0), FFT_FN_RANK_MAX)):  # driver-loop: over the array's axes (at most 8)
        dims.append(q[unsafe_offset=at + 1 + k])
    return dims^


def _int_list(address: Int, count: Int, what: String) raises -> List[Int]:
    """`_int_list` of the door (bindings/x_fft_door.mojo:113-122) over the float64 elements the schema lent: each
    element `operator.index` would take (a whole number), refused in the door's words otherwise. (A C number list
    does not say whether an element was a bool: DOUBT 4.)"""
    var found = List[Int]()
    if address == 0 or count <= 0:
        return found^
    var values = _F64P(unsafe_from_address=address)
    for i in range(count):  # driver-loop: over the caller's axes / lengths (at most the array's rank)
        var v = values[unsafe_offset=i]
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
    var dtype = q[unsafe_offset=_I_A_DTYPE] & ~DEVICE_ARRAY_BIT
    if len(shape) < 1:
        # lane w649 (item 3, T5): the input is SciPy's `x` (was numpy's `a`); the words name it so
        raise Error("ValueError: mojolearn.fft." + fname + ": x must have at least one axis")
    for i in range(len(shape)):  # driver-loop: over the array's axes
        if shape[i] < 1:
            raise Error("ValueError: mojolearn.fft." + fname + ": x has no elements, shape " + shape_text(shape))
    if dtype == FFT_FN_DTYPE_C64 or dtype == MEMBER_C128:  # (lane w1471: a complex128 array comes as it is)
        if want == _WANT_REAL:
            raise Error("TypeError: mojolearn.fft." + fname + ": x is complex ('<c8'); this transform takes real "
                        + "input (numpy refuses it too); pass the real part")
        return _FftInput(a[unsafe_offset=_A_A], shape^, False)
    if pairs and want != _WANT_REAL:
        if len(shape) < 2 or shape[len(shape) - 1] != 2:
            raise Error("ValueError: mojolearn.fft." + fname + ": with pairs=True a complex input is a real array "
                        + "whose last axis holds the (real, imaginary) pair, shape (..., 2); got shape "
                        + shape_text(shape))
        var dims = List[Int]()
        for i in range(len(shape) - 1):  # driver-loop: over the array's axes
            dims.append(shape[i])
        return _FftInput(a[unsafe_offset=_A_A], dims^, False)
    return _FftInput(a[unsafe_offset=_A_A], shape^, True)


def _mint(shape: List[Int], dtype: Int, var data: List[UInt8]) raises -> Int:
    """The RESULT of one call: the field "result", `dtype` (float32, or complex64 of the logical shape) of `shape`
    (row-major; rank > 2 keeps every extent)."""
    var rank = len(shape)
    var rows = shape[0] if rank >= 1 else 1
    var cols = 0
    if rank >= 2:
        cols = 1
        for k in range(1, rank):  # driver-loop: over the result's axes
            cols *= shape[k]
    var field = ResultArray(String("result"), dtype, rank, rows, cols, data^)
    if rank > 2:
        field.shape = shape.copy()
    var fields = List[ResultArray]()
    fields.append(field^)
    return result_mint(-1, fields^)


def _lent_answer(var words: List[Int64], in_address: Int, shape: List[Int], dtype: Int, nbytes: Int,
                 program: NativeDescriptorCall, lent: Bool = True) raises -> Int:
    """The RESULT of a program over an array lent where it lies on the device (int 27's DEVICE_ARRAY_BIT; lane w880): the
    answer is made there too, on the session's context, written by the program's last launch: nothing crosses to the
    host. `lent` False: a program that reads no array, its answer kept there (`_freq`). A GPU column's code: the CPU
    library is never lent one."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: fft functions entry: a device array in the CPU library")
    else:
        var answer = DeviceAnswer(sequence_ctx(), nbytes)
        words[0] = words[0] | Int64((FFT_IN_ON_DEVICE | FFT_OUT_ON_DEVICE) if lent else FFT_OUT_ON_DEVICE)
        words[1] = Int64(in_address)
        words[2] = Int64(answer.address)
        var addresses: List[Int] = [Int(words.unsafe_ptr())]
        var ints: List[Int] = [len(words)]
        _ = native_descriptor_call(program, FFT_OP_RUN_WORDS, addresses, ints, List[Float64]())
        _ = len(words)  # read by the program through its address: named again past the call
        var fields = List[ResultArray]()
        fields.append(answer.field(String("result"), dtype, shape))
        return result_mint(-1, fields^)


struct _FftGiven(Movable):
    """The input's numbers in the transform's word (lane w1471): the array itself where it holds them, else a copy made once
    where it lies, the host's over its cores, the device's by one launch. Named again after the run, which reads it."""
    var address: Int
    var _home: List[UInt8]
    var _wide_there: List[DeviceBuffer[DType.uint64]]
    var _single_there: List[DeviceBuffer[DType.float32]]

    def __init__(out self, input: _FftInput, dtype_word: Int, wide: Bool) raises:
        """`dtype_word`: x's, with the device bit."""
        self.address = input.address
        self._home = List[UInt8]()
        self._wide_there = List[DeviceBuffer[DType.uint64]]()
        self._single_there = List[DeviceBuffer[DType.float32]]()
        var dtype = dtype_word & ~DEVICE_ARRAY_BIT
        if (dtype == MEMBER_F64 or dtype == MEMBER_C128) == wide:
            return
        var rows = input.dims[0]
        var cols = 1 if input.real else 2
        for k in range(1, len(input.dims)):  # driver-loop: over the array's axes
            cols *= input.dims[k]
        if on_device(dtype_word):
            comptime if MEMBER_ROUTE_COLUMN_HOST:
                raise Error("RuntimeError: fft functions entry: a device array in the CPU library")
            else:
                comptime other_width = 1 | (1 << LENT_RECAST)
                if wide:
                    self._wide_there.append(words_up[DType.uint64](sequence_ctx(), input.address, rows * cols, other_width, 0))
                    self.address = Int(self._wide_there[0].unsafe_ptr())
                else:
                    self._single_there.append(words_up[DType.float32](sequence_ctx(), input.address, rows * cols, other_width, 0))
                    self.address = Int(self._single_there[0].unsafe_ptr())
            return
        self._home = List[UInt8](unsafe_uninit_length=rows * cols * (8 if wide else 4))
        self.address = Int(self._home.unsafe_ptr())
        if wide:
            admitted_cast_f64(input.address, cols * 4, 4, rows, cols, 4, CAST_KIND_FLOAT, _F64P(unsafe_from_address=self.address))
        else:  # (a value beyond float32's range is refused, as the core refuses it of every array it casts)
            _ = admitted_cast_f32(input.address, cols * 8, 8, rows, cols, 8, CAST_KIND_FLOAT,
                                  MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.address))


def _out_refused(fname: String, dtype: Int, complex_out: Bool, as_c64: Bool, wide: Bool) -> String:
    """What is said of an `out` of a dtype the result is not written to. Error path only."""
    var where = "TypeError: mojolearn.fft." + fname + ": out has "
    if wide:
        return (where + "dtype code " + String(dtype) + "; with dtype='float64' "
                + ("a complex result is written to a complex128 array (float64 pairs with pairs=True)" if complex_out
                   else "it must be float64"))
    if dtype == MEMBER_F64 or dtype == MEMBER_C128:  # (the schema's words for a dtype a float32 transform does not write)
        return (where + "dtype code " + String(dtype) + "; "
                + ("a complex result is written to a complex64 array (float32 pairs with pairs=True), a real one to float32"
                   if complex_out else "it must be float32"))
    return (where + "buffer format " + _dtype_words(dtype)
            + ("; a complex result is written to a complex64 array" if as_c64 else "; it must be float32"))


def _run(fname: String, var words: List[Int64], dims: List[Int], complex_out: Bool, pairs: Bool, in_address: Int,
         a: _IntP, q: _IntP, program: NativeDescriptorCall, wide: Bool = False) raises -> Int:
    """`_transform` / `_job` / `_output` of the door: the destination (the caller's `out`, admitted in `_output`'s
    order and words: a complex result without pairs into a complex64 `out` of the LOGICAL shape, any other result
    into a float32 `out` of the result's words' shape, the pair axis included), the program's addresses, ONE program
    call on this column, then the RESULT (0 with `out`). `wide`: a float64 transform's program, its numbers and its result
    complex128 or float64 where a float32 one's are complex64 or float32."""
    var shape = dims.copy()  # the result's words: the logical shape, then the pair axis of a complex result
    if complex_out:
        shape.append(2)
    var as_c64 = complex_out and not pairs
    var field_shape = dims.copy() if as_c64 else shape.copy()
    if len(field_shape) > FFT_FN_RANK_MAX:
        raise Error("ValueError: mojolearn.fft." + fname + ": the result has " + String(len(field_shape))
                    + " axes with its (real, imaginary) pair axis; the C interface holds arrays of at most "
                    + String(FFT_FN_RANK_MAX))
    var count = 1
    for k in range(len(shape)):  # driver-loop: over the result's axes
        count *= shape[k]
    var out_bytes = count * (8 if wide else 4)
    var field_dtype = FFT_FN_DTYPE_C64 if as_c64 else MEMBER_F32
    if wide:
        field_dtype = MEMBER_C128 if as_c64 else MEMBER_F64
    var dst = a[unsafe_offset=_A_OUT]
    var own = List[UInt8]()
    if on_device(q[unsafe_offset=_I_A_DTYPE]):
        if dst == 0:
            return _lent_answer(words^, in_address, field_shape, field_dtype, out_bytes, program)
        words[0] = words[0] | Int64(FFT_IN_ON_DEVICE)
    if dst != 0:
        var given = _dims(q, _I_OUT_RANK)
        var out_dtype = q[unsafe_offset=_I_OUT_DTYPE] & ~DEVICE_ARRAY_BIT
        if on_device(q[unsafe_offset=_I_OUT_DTYPE]):
            # lane w701b: a caller's device array (core/device_write.mojo; a GPU column only): the program writes it there
            words[0] = words[0] | Int64(FFT_OUT_ON_DEVICE)
        if out_dtype != field_dtype:
            raise Error(_out_refused(fname, out_dtype, complex_out, as_c64, wide))
        if not same_ints(given, field_shape):
            raise Error("ValueError: mojolearn.fft." + fname + ": out has shape " + shape_text(given)
                        + ", the result has shape " + shape_text(field_shape))
    else:
        own = List[UInt8](unsafe_uninit_length=max(out_bytes, 8))
        dst = Int(own.unsafe_ptr())
    words[1] = Int64(in_address)
    words[2] = Int64(dst)
    var addresses: List[Int] = [Int(words.unsafe_ptr())]
    var ints: List[Int] = [len(words)]
    _ = native_descriptor_call(program, FFT_OP_RUN_WORDS, addresses, ints, List[Float64]())
    _ = len(words)  # read by the program through its address: named again past the call
    if a[unsafe_offset=_A_OUT] != 0:
        return 0
    # the same words either way: a complex array is the bytes of the (re, im) pairs (no copy, no conversion)
    return _mint(field_shape, field_dtype, own^)


def _transform(op: Int, a: _IntP, q: _IntP, program: NativeDescriptorCall) raises -> Int:
    """fft .. ihfft (`_one_axis`) and fftn .. irfft2 (`_many_axes`): norm and pairs are the schema's (read before
    the input, as the door reads them), then the input, then axis and n (or axes, then s), then the plan."""
    var fname = fft_op_name(op)
    var real_in = (op == FFT_DOOR_RFFT or op == FFT_DOOR_IHFFT or op == FFT_DOOR_RFFTN or op == FFT_DOOR_RFFT2
                   or op == FFT_DOOR_IHFFTN or op == FFT_DOOR_IHFFT2)
    var real_out = (op == FFT_DOOR_IRFFT or op == FFT_DOOR_HFFT or op == FFT_DOOR_IRFFTN or op == FFT_DOOR_IRFFT2
                    or op == FFT_DOOR_HFFTN or op == FFT_DOOR_HFFT2)
    var norm = q[unsafe_offset=_I_NORM]
    var pairs = q[unsafe_offset=_I_PAIRS] != 0
    if q[unsafe_offset=_I_WORKERS_GIVEN] != 0:
        _workers_check(q[unsafe_offset=_I_WORKERS])
    var wide = _word_int(q, _I_WORD) == _FLOAT64  # lane w1471: resolved once, here
    var input = _admit(fname, a, q, _WANT_REAL if real_in else _WANT_COMPLEX, pairs)
    var words = List[Int64]()
    var dims = List[Int]()
    if op <= FFT_DOOR_IHFFT:
        # n's absent-value flag (SN5), never a value of n itself: every given n reaches `fft_points`' refusal
        var has_n = q[unsafe_offset=_I_N_GIVEN] != 0
        var prog = fft_plan_one_axis(op, input.real, input.dims, q[unsafe_offset=_I_AXIS], has_n, q[unsafe_offset=_I_N] if has_n else 0, norm, wide)
        swap(words, prog.words)  # the aggregate stays whole (AGENTS.md part 6)
        swap(dims, prog.dims)
    else:
        var has_s = _word_int(q, _I_S_FORM) != 0
        var has_axes = _word_int(q, _I_AXES_FORM) != 0
        # the door reads axes before s (bindings/x_fft_door.mojo:456-457)
        var axes = _int_list(a[unsafe_offset=_A_AXES], q[unsafe_offset=_I_AXES_COUNT], "axes") if has_axes else List[Int]()
        var s = _int_list(a[unsafe_offset=_A_S], q[unsafe_offset=_I_S_COUNT], "s") if has_s else List[Int]()
        var prog = fft_plan_many_axes(op, input.real, input.dims, has_s, s, has_axes, axes, norm, wide)
        swap(words, prog.words)
        swap(dims, prog.dims)
    var given = _FftGiven(input, q[unsafe_offset=_I_A_DTYPE], wide)
    var handle = _run(fname, words^, dims, not real_out, pairs, given.address, a, q, program, wide)
    _ = given^  # the copy, read by the run, which waited
    return handle


def _freq(op: Int, a: _IntP, q: _IntP, f: _F64P, program: NativeDescriptorCall) raises -> Int:
    """fftfreq / rfftfreq (`_freq`): n and d are the schema's (int() / float() of the door), then the door's range
    refusals (`fft_freq_words`), then the float32 frequencies of length count. Lane w1327: a d that lies on the device is
    read there by the program (the range refusal then reads the schema's stand-in; a d of 0 gives NaN), and the frequencies
    stay there for it, or for a caller that keeps them (int 28)."""
    var fname = fft_op_name(op)
    var words = fft_freq_words(op, q[unsafe_offset=_I_N], f[unsafe_offset=0])
    var count = Int(words[4])
    var dims: List[Int] = [count]
    var lent = on_device(q[unsafe_offset=_I_A_DTYPE])
    if lent or q[unsafe_offset=_I_FREQ_KEEP] != 0:
        return _lent_answer(words^, a[unsafe_offset=_A_A] if lent else 0, dims, MEMBER_F32, count * 4, program, lent)
    return _run(fname, words^, dims, False, False, 0, a, q, program)


def _shift(op: Int, a: _IntP, q: _IntP, program: NativeDescriptorCall) raises -> Int:
    """fftshift / ifftshift (`_shift`): the input (pairs never: the door passes False), then axes (None, one int or
    a sequence), then `fft_shift_words`; a complex input rolls whole pairs and returns complex."""
    var fname = fft_op_name(op)
    var input = _admit(fname, a, q, _WANT_ANY, False)
    var form = _word_int(q, _I_AXES_FORM)
    var axes = List[Int]()
    if form == 1:
        axes = _int_list(a[unsafe_offset=_A_AXES], q[unsafe_offset=_I_AXES_COUNT], "axes")
    elif form == 2:
        axes.append(_word_int(q, _I_AXIS_ONE))
    # lane w649 (item 3, T5): SciPy's fftshift keeps the input's dtype (a roll computes nothing). The core lends every
    # numeric dtype as given (core/schema/functions/fft.json; audit w649a: the one- and two-byte ones too, which the
    # lane cast to float32) and the program moves each element as a
    # whole run of 32-bit words; the field takes the input's dtype. Was: every input cast to float32 (an int64 or
    # float64 value float32 cannot hold came back changed; plan defect 5). One compare chain per call
    var dtype = q[unsafe_offset=_I_A_DTYPE] & ~DEVICE_ARRAY_BIT
    var size = _shift_item_bytes(fname, dtype)
    var elements = 1
    for k in range(len(input.dims)):  # driver-loop: over the array's axes
        elements *= input.dims[k]
    if size < 4:
        # audit w649a: a one- or two-byte element (bool, int8, uint8, int16, uint16, float16) is moved as its bits
        # too (numpy keeps the dtype; the lane had cast it to float32): each element's bits widened into one 32-bit
        # word (zero-extended, no arithmetic), the same word program rolls them, and the low bytes written back. One
        # widening and one narrowing pass, split over the host's cores, in place of the core's float32 cast and its
        # pass (the same work as before, and the bits and dtype kept)
        var wide = List[UInt32](unsafe_uninit_length=max(elements, 2))
        var rolled = List[UInt32](unsafe_uninit_length=max(elements, 2))
        _shift_widen(input.address, Int(wide.unsafe_ptr()), elements, size)
        var narrow_words = fft_shift_words(op, 1, input.dims, form != 0, axes)
        narrow_words[1] = Int64(Int(wide.unsafe_ptr()))
        narrow_words[2] = Int64(Int(rolled.unsafe_ptr()))
        var narrow_addresses: List[Int] = [Int(narrow_words.unsafe_ptr())]
        var narrow_ints: List[Int] = [len(narrow_words)]
        _ = native_descriptor_call(program, FFT_OP_RUN_WORDS, narrow_addresses, narrow_ints, List[Float64]())
        _ = len(narrow_words)  # read by the program through its address: named again past the call
        var small = List[UInt8](unsafe_uninit_length=max(elements * size, 8))
        _shift_narrow(Int(rolled.unsafe_ptr()), Int(small.unsafe_ptr()), elements, size)
        _ = len(wide)  # the program read it: named again past the call
        _ = len(rolled)
        return _mint(input.dims, dtype, small^)
    var item_words = size // 4
    var words = fft_shift_words(op, item_words, input.dims, form != 0, axes)
    var count = item_words * elements
    if on_device(q[unsafe_offset=_I_A_DTYPE]):
        # (lane w880: the schema lends the dtypes of whole 32-bit words; what the words are decides the NaN words)
        if dtype == MEMBER_F64 or dtype == MEMBER_C128:
            words[0] = words[0] | Int64(FFT_WORDS_F64)
        elif dtype != MEMBER_F32 and dtype != MEMBER_C64:
            words[0] = words[0] | Int64(FFT_WORDS_INT)
        return _lent_answer(words^, input.address, input.dims, dtype, count * 4, program)
    var own = List[UInt8](unsafe_uninit_length=max(count * 4, 8))
    words[1] = Int64(input.address)
    words[2] = Int64(Int(own.unsafe_ptr()))
    var addresses: List[Int] = [Int(words.unsafe_ptr())]
    var ints: List[Int] = [len(words)]
    _ = native_descriptor_call(program, FFT_OP_RUN_WORDS, addresses, ints, List[Float64]())
    _ = len(words)  # read by the program through its address: named again past the call
    return _mint(input.dims, dtype, own^)


def _workers_check(workers: Int) raises:
    """SciPy's `_workers` (scipy/fft/_duccfft/helper.py:195-208, SciPy 1.18.1) on a given workers, audit w649a: 0 is
    refused, a negative count below minus the CPU's logical cores (os.cpu_count(), which SciPy reads) is refused, in
    SciPy's words; every other value is accepted and changes nothing (the transform runs over every core of the
    column whatever the count, and its answer does not depend on it). Once per call."""
    if workers == 0:
        raise Error("ValueError: workers must not be zero")
    if workers < 0:
        var cores = num_logical_cores()
        if workers < -cores:
            raise Error("ValueError: workers value out of range; got " + String(workers) + ", must not be less than "
                + String(-cores))


def _shift_item_bytes(fname: String, dtype: Int) raises -> Int:
    """The bytes of one element fftshift / ifftshift moves whole (lane w649; audit w649a: every numeric dtype, as
    numpy's roll keeps it): 1 for bool / int8 / uint8, 2 for int16 / uint16 / float16, 4 for float32 / int32 / uint32,
    8 for complex64 (a pair) / float64 / int64 / uint64, 16 for complex128. One compare chain per call."""
    if dtype == MEMBER_BOOL or dtype == MEMBER_I8 or dtype == MEMBER_U8:
        return 1
    if dtype == MEMBER_I16 or dtype == MEMBER_U16 or dtype == MEMBER_F16:
        return 2
    if dtype == MEMBER_F32 or dtype == MEMBER_I32 or dtype == MEMBER_U32:
        return 4
    if dtype == MEMBER_C64 or dtype == MEMBER_F64 or dtype == MEMBER_I64 or dtype == MEMBER_U64:
        return 8
    if dtype == MEMBER_C128:
        return 16
    raise Error("TypeError: mojolearn.fft." + fname + ": x of dtype code " + String(dtype) + " is not a numeric array")


def _shift_widen(src: Int, dst: Int, count: Int, size: Int):
    """Audit w649a: `count` one- or two-byte elements at `src` into one zero-extended 32-bit word each at `dst` (the
    element's bits, no arithmetic), the elements split over the host's cores."""
    var tasks = host_predict_task_count_work(count, count * size)
    var chunk = host_predict_chunk(count, tasks)

    def _part(t: Int) {imm src, imm dst, imm count, imm size, imm chunk}:
        var words = MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=dst)
        var lo = t * chunk
        var hi = min(count, lo + chunk)
        if size == 1:
            var bytes = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=src)
            for i in range(lo, hi):  # parallel: this task's elements
                words[unsafe_offset=i] = UInt32(bytes[unsafe_offset=i])
        else:
            var halves = MutPointer[UInt16, MutUntrackedOrigin](unsafe_from_address=src)
            for i in range(lo, hi):  # parallel: this task's elements
                words[unsafe_offset=i] = UInt32(halves[unsafe_offset=i])

    if tasks <= 1:
        _part(0)
    else:
        host_parallelize(_part, tasks)


def _shift_narrow(src: Int, dst: Int, count: Int, size: Int):
    """Audit w649a: the low `size` bytes of each of `count` 32-bit words at `src` (`_shift_widen`'s words, rolled)
    back into `count` elements at `dst`, the elements split over the host's cores."""
    var tasks = host_predict_task_count_work(count, count * size)
    var chunk = host_predict_chunk(count, tasks)

    def _part(t: Int) {imm src, imm dst, imm count, imm size, imm chunk}:
        var words = MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=src)
        var lo = t * chunk
        var hi = min(count, lo + chunk)
        if size == 1:
            var bytes = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=dst)
            for i in range(lo, hi):  # parallel: this task's elements
                bytes[unsafe_offset=i] = UInt8(words[unsafe_offset=i])
        else:
            var halves = MutPointer[UInt16, MutUntrackedOrigin](unsafe_from_address=dst)
            for i in range(lo, hi):  # parallel: this task's elements
                halves[unsafe_offset=i] = UInt16(words[unsafe_offset=i])

    if tasks <= 1:
        _part(0)
    else:
        host_parallelize(_part, tasks)


def fft_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != FFT_FN_ADDRESSES or np != FFT_FN_INTS or nf != FFT_FN_FLOATS or not aa or not pp or not ff
                or not result):
            raise Error("RuntimeError: fft functions entry: the request layout differs")
        var a = _IntP(unsafe_from_address=aa)
        var q = _IntP(unsafe_from_address=pp)
        var f = _F64P(unsafe_from_address=ff)
        if not a[unsafe_offset=_A_PROGRAM]:
            raise Error("RuntimeError: fft functions entry: no FFT program entry on this column")
        var program = MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=_A_PROGRAM])[unsafe_offset=0]
        var handle: Int
        if ((operation >= FFT_DOOR_FFT and operation <= FFT_DOOR_IRFFT2)
                or (operation >= FFT_DOOR_HFFTN and operation <= FFT_DOOR_IHFFT2)):
            if a[unsafe_offset=_A_A] == 0:
                raise Error("RuntimeError: fft functions entry: x is not lent")
            handle = _transform(operation, a, q, program)
        elif operation == FFT_DOOR_FFTFREQ or operation == FFT_DOOR_RFFTFREQ:
            handle = _freq(operation, a, q, f, program)
        elif operation == FFT_DOOR_FFTSHIFT or operation == FFT_DOOR_IFFTSHIFT:
            if a[unsafe_offset=_A_A] == 0:
                raise Error("RuntimeError: fft functions entry: x is not lent")
            handle = _shift(operation, a, q, program)
        else:
            raise Error("RuntimeError: mojolearn.fft: unknown operation " + String(operation))
        _IntP(unsafe_from_address=result)[] = handle
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
