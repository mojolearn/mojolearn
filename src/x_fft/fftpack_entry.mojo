# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TYPED ENTRY OF scipy.fftpack's OWN FUNCTIONS: the table "mojolearn.fftpack.v1", one Python-free `NativeDescriptorCall` per column
(`fftpack_fn_v1[DEVICE]`: DEVICE False the host column, True this library's GPU), for core/schema/functions/fftpack.json. What
scipy.fftpack has in common with scipy.fft are rows on that module's tables (fftpack_transforms.json, fftpack_real.json).

THE OPERATIONS: x_fft/fftpack_body.mojo PACK_* (0 rfft .. 14 convolve_z).

THE REQUEST (descriptor; borrowed until return):
  addresses (PACK_FN_ADDRESSES): 0 x (float32 or complex64, cast once by the core), 1 omega or omega_real, 2 omega_imag (float32)
  ints (PACK_FN_INTS): 0 x's rank, 1 .. 8 its extents, 9 its dtype, 10 n and 11 whether it was given, 12 axis, 13 diff's order, 14
    whether a period was given, 15 and 16 the count and the dtype word of address 1, 17 and 18 of address 2, 19 swap_real_imag
  floats (PACK_FN_FLOATS): 0 h or a, 1 b, 2 the period, 3 d
  rfftfreq, which has no array: address 0 and int 9 are d's when it is a tensor on the device (float 3 then holds the schema's
    stand-in), int 13 is 1 for a caller that keeps the frequencies there
THE RESULT: a RESULT this entry mints, one field of x's shape (rfft, irfft: n along axis): float32, or complex64 for a complex x. An x
lent where it lies on the device (int 9 carries core/device_write.mojo DEVICE_ARRAY_BIT) is answered there.

The operators run along the last axis, a period a line. Once per call; no state."""
from std.memory import unsafe_memcpy
from checks.numerics import identical_mul64
from core.d64_words import dw
from core.device_result import DeviceAnswer
from core.device_write import on_device, DEVICE_ARRAY_BIT
from core.fn_entry_kit import FN_C64, FN_F32, FnIntPtr, FnResult, fn_array, fn_shape_text
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.session_context import sequence_ctx
from x_fft.device.fftpack_device import pack_run_device
from x_fft.device.r2r_device import r2r_run_device
from x_fft.fft_door_plan import fft_axis
from x_fft.fft_plan import FFT_MAX_N, FFT_MAX_WORDS
from x_fft.fftpack_body import (
    PACK_CONVOLVE, PACK_CONVOLVE_Z, PACK_CS, PACK_DIFF, PACK_FREQ, PACK_HILBERT, PACK_IHILBERT, PACK_IRFFT, PACK_OPERATIONS_END, PACK_SS,
    PACK_TILBERT, PackProgram,
)
from x_fft.host.fftpack_host import pack_run_host
from x_fft.r2r_plan import R2rProgram

comptime PACK_FN_ABI = "mojolearn.fftpack.v1"
comptime PACK_FN_OPERATION_COUNT = 15
comptime PACK_FN_OPERATIONS = "0 rfft -;1 irfft -;2 rfftfreq -;3 diff -;4 tilbert -;5 itilbert -;6 hilbert -;7 ihilbert -;8 cs_diff -;9 sc_diff -;10 ss_diff -;11 cc_diff -;12 shift -;13 convolve -;14 convolve_z -"
comptime PACK_FN_ADDRESSES = 3
comptime PACK_FN_INTS = 20
comptime PACK_FN_FLOATS = 4

comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _TWO_PI = Float64(6.283185307179586)


def _name(operation: Int) -> String:
    var all = String("rfft,irfft,rfftfreq,diff,tilbert,itilbert,hilbert,ihilbert,cs_diff,sc_diff,ss_diff,cc_diff,shift,convolve.convolve,convolve.convolve_z")
    var names = all.split(",")
    return String(names[operation])


def _refused(operation: Int, text: String) -> Error:
    return Error("ValueError: mojolearn.fftpack." + _name(operation) + ": " + text)


def _finite(x: Float64) -> Bool:
    return x - x == 0.0


def _settings(operation: Int, q: FnIntPtr, f: _F64P, mut p: PackProgram) raises:
    """An operator's numbers, in radians: h, a and b times 2 pi over the period."""
    if operation == PACK_HILBERT or operation == PACK_IHILBERT:
        return
    var scale = Float64(1.0)
    if q[unsafe_offset=14] != 0:
        var period = f[unsafe_offset=2]
        if period == 0.0 or not _finite(period):
            raise _refused(operation, "period must be a number that is not 0")
        scale = _TWO_PI / period
    if operation == PACK_DIFF:
        p.order = q[unsafe_offset=13]
        p.a = dw(scale)
        return
    var a = f[unsafe_offset=0]
    var b = f[unsafe_offset=1]
    if not _finite(a) or not _finite(b):
        raise _refused(operation, "its numbers must be finite")
    if operation == PACK_TILBERT and a == 0.0:
        raise _refused(operation, "h must not be 0: coth(0) is infinite")
    if (operation == PACK_CS or operation == PACK_SS) and b == 0.0:
        raise _refused(operation, "b must not be 0: it divides by sinh(0)")
    p.a = dw(identical_mul64(a, scale))
    p.b = dw(identical_mul64(b, scale))


def _frequencies[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: _F64P) raises -> FnResult:
    """rfftfreq. A d that lies on the device is read there (a d of 0 gives NaN)."""
    var n = q[unsafe_offset=10]
    var d = f[unsafe_offset=3]
    if n < 1 or n > FFT_MAX_N:
        raise _refused(PACK_FREQ, "n must be 1 to 2**30, got " + String(n))
    if d == 0.0 or not _finite(d):
        raise _refused(PACK_FREQ, "d must be a number that is not 0")
    var program = PackProgram(PACK_FREQ, 1, 1, 1, n)
    program.a = dw(identical_mul64(d, Float64(n)))
    var fields = FnResult([String("result")], [FN_F32])
    comptime if DEVICE:
        var lent = on_device(q[unsafe_offset=9])
        if lent or q[unsafe_offset=13] != 0:
            var answer = DeviceAnswer(sequence_ctx(), 4 * n)
            program.in_addr = a[unsafe_offset=0] if lent else 0
            program.out_addr = answer.address
            program.resident = True
            pack_run_device(program)
            fields.fields.append(answer.field(String("result"), FN_F32, [n]))
            return fields^
    program.out_addr = fields.alloc(0, [n])
    comptime if DEVICE:
        pack_run_device(program)
    else:
        pack_run_host(program)
    return fields^


def _weights(operation: Int, a: FnIntPtr, q: FnIntPtr, mut p: PackProgram) raises:
    """convolve's omega and convolve_z's two, each lent where it lies or host memory."""
    for k in range(2 if operation == PACK_CONVOLVE_Z else 1):  # small-loop(at most two)
        var count = q[unsafe_offset=15 + 2 * k]
        if a[unsafe_offset=1 + k] == 0 or count != p.n:
            raise _refused(operation, "the weights must be as many as x's values along its last axis, " + String(p.n) + ", got " + String(count))
        var resident = on_device(q[unsafe_offset=16 + 2 * k])
        if k == 1 or (operation == PACK_CONVOLVE and q[unsafe_offset=19] != 0):
            p.turned = a[unsafe_offset=1 + k]
            p.turned_resident = resident
        else:
            p.plain = a[unsafe_offset=1 + k]
            p.plain_resident = resident


def _run[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, f: _F64P) raises -> FnResult:
    if operation == PACK_FREQ:
        return _frequencies[DEVICE](a, q, f)
    var x = fn_array(a, q, 0, 0, 9)
    x.dtype = x.dtype & ~DEVICE_ARRAY_BIT
    if x.address == 0 or x.rank() < 1:
        raise _refused(operation, "x must have at least one axis")
    if x.count() < 1:
        raise _refused(operation, "x has no elements, shape " + fn_shape_text(x.dims))
    if x.count() > FFT_MAX_WORDS // 2:
        raise _refused(operation, "x has more elements than one transform holds")
    var pairs = x.dtype == FN_C64
    var axis = x.rank() - 1
    var n = x.dims[axis]
    if operation <= PACK_IRFFT:
        if pairs:
            raise Error("TypeError: mojolearn.fftpack." + _name(operation) + ": x must be a real sequence")
        axis = fft_axis(q[unsafe_offset=12], x.rank())
        n = q[unsafe_offset=10] if q[unsafe_offset=11] != 0 else x.dims[axis]
        if n < 1:
            raise Error("ValueError: invalid number of data points (" + String(n) + ") specified")
    var outer = 1
    for k in range(axis):  # small-loop(the axes before the transformed one)
        outer *= x.dims[k]
    var inner = 2 if pairs else 1
    for k in range(axis + 1, x.rank()):  # small-loop(those after it)
        inner *= x.dims[k]
    var program = PackProgram(operation, outer, x.dims[axis], inner, n)
    if operation >= PACK_CONVOLVE:
        _weights(operation, a, q, program)
    elif operation > PACK_IRFFT:
        _settings(operation, q, f, program)
    var shape = x.dims.copy()
    shape[axis] = n
    var fields = FnResult([String("result")], [FN_C64 if pairs else FN_F32])
    var same = operation == PACK_DIFF and program.order == 0  # (x itself)
    comptime if DEVICE:
        if on_device(q[unsafe_offset=9]):
            var answer = DeviceAnswer(sequence_ctx(), 4 * program.answer())
            program.in_addr = x.address
            program.out_addr = answer.address
            program.resident = True
            if same:
                var copied = R2rProgram(1, False, False, [program.answer()])  # (a program of no pass: its words as they are)
                copied.in_addr = x.address
                copied.out_addr = answer.address
                copied.resident = True
                r2r_run_device(copied)
            else:
                pack_run_device(program)
            fields.fields.append(answer.field(String("result"), x.dtype, shape))
            return fields^
    program.in_addr = x.address
    program.out_addr = fields.alloc(0, shape)
    if same:
        unsafe_memcpy(dest=_F32P(unsafe_from_address=program.out_addr), src=_F32P(unsafe_from_address=x.address), count=program.answer())
        return fields^
    comptime if DEVICE:
        pack_run_device(program)
    else:
        pack_run_host(program)
    return fields^


def fftpack_fn_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                                sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.fftpack.v1" on the column DEVICE names (module note)."""
    try:
        if na != PACK_FN_ADDRESSES or np != PACK_FN_INTS or nf != PACK_FN_FLOATS or not aa or not pp or not ff or not result:
            raise Error("RuntimeError: mojolearn.fftpack entry: the request layout differs")
        if operation < 0 or operation >= PACK_OPERATIONS_END:
            raise Error("RuntimeError: mojolearn.fftpack entry: unknown operation " + String(operation))
        var fields = _run[DEVICE](operation, FnIntPtr(unsafe_from_address=aa), FnIntPtr(unsafe_from_address=pp),
                                  _F64P(unsafe_from_address=ff))
        FnIntPtr(unsafe_from_address=result)[] = fields.mint()
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
