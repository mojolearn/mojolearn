# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TYPED ENTRY OF THE COSINE, SINE AND HANKEL TRANSFORMS (lane w752, 2026-12-23): the table "mojolearn.fft.real.v1",
one Python-free `NativeDescriptorCall` per column (`fft_real_fn_v1[DEVICE]`: DEVICE False the host column, True this
library's GPU), for the functions of core/schema/functions/fft_real.json:

  0 dct  1 idct  2 dst  3 idst  4 dctn  5 idctn  6 dstn  7 idstn  8 fht  9 ifht  10 fhtoffset  11 next_fast_len
  12 prev_fast_len

THE REQUEST (descriptor; borrowed until return):
  addresses (RF_ADDRESSES): 0 x (float32 or complex64, cast once by the core), 1 s and 2 axes (float64 elements)
  ints (RF_INTS): 0 x's rank, 1 .. 8 its extents, 9 its dtype, 10 the type, 11 n and 12 whether it was given, 13 axis,
    14 norm (0 backward, 1 ortho, 2 forward), 15 orthogonalize and 23 whether it was given, 16 s's count, 17 axes'
    count, 18 s's and 19 axes' form (0 None, 1 a sequence, 2 one int), 20 workers and 21 whether it was given, 22 target,
    24 the fast lengths' real
  floats (RF_FLOATS): 0 dln, 1 mu, 2 offset (fhtoffset's initial), 3 bias, 4 s and 5 axes given as one int
THE RESULT: a RESULT this entry mints, one field: float32, or complex64 for a complex x; float64 for fhtoffset, int64
for the fast lengths. An x lent where it lies on the device (int 9 carries core/device_write.mojo DEVICE_ARRAY_BIT; lane
w880) is answered there: a device field, nothing crossing to the host.

The inverse of type 2 is the unscaled type 3 and that of type 3 the unscaled type 2, 1 and 4 are their own (SciPy
_duccfft/realtransforms.py _r2r); a transform's scale is 1, 1 / D or 1 / sqrt D for D twice the length (type 1: 2 (N - 1)
for the cosines, 2 (N + 1) for the sines), formed in float64 (x_fft/r2r_body.mojo says where it is applied).

ONE DIFFERENCE FROM SciPy 1.18.1, whose code drops `orthogonalize` for a complex x: here it holds for both parts.

ON THE HOST: the admission, the plan, u_0 of a Hankel transform. CARE: once per call. No state."""
from std.math import sqrt
from std.memory import unsafe_memcpy
from core.d64_words import dadd, ddiv, dexp, dfloor, dmul, dv, dw
from core.d64_math import D64_PI
from core.fn_entry_kit import FN_C64, FN_F32, FN_F64, FN_I64, FnArray, FnIntPtr, FnResult, fn_array, fn_shape_text
from core.fn_words import fn_word_int
from core.device_result import DeviceAnswer  # lane w880: the answer to an array lent on the device
from core.device_write import on_device, DEVICE_ARRAY_BIT
from core.session_context import sequence_ctx
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.special_gamma_d64 import sx_poch
from checks.numerics import identical_mul64
from signal.design_words import CW
from x_fft.device.r2r_device import hankel_run_device, r2r_run_device
from x_fft.fft_door_plan import FFT_NORM_BACKWARD, FFT_NORM_ORTHO, fft_axis
from x_fft.fft_plan import FFT_MAX_N, FFT_MAX_WORDS
from x_fft.fn_entry import _int_list, _workers_check
from x_fft.host.r2r_host import hankel_run_host, r2r_run_host
from x_fft.r2r_body import cloggamma_words, r2r_pass_length
from x_fft.r2r_plan import HankelProgram, R2rPass, R2rProgram

comptime RF_ABI = "mojolearn.fft.real.v1"
comptime RF_OPERATION_COUNT = 13
comptime RF_OPERATIONS = "0 dct -;1 idct -;2 dst -;3 idst -;4 dctn -;5 idctn -;6 dstn -;7 idstn -;8 fht -;9 ifht -;10 fhtoffset -;11 next_fast_len -;12 prev_fast_len -"
comptime RF_ADDRESSES = 3
comptime RF_INTS = 25
comptime RF_FLOATS = 6

comptime RF_DCT = 0
comptime RF_IDCT = 1
comptime RF_DST = 2
comptime RF_IDST = 3
comptime RF_DCTN = 4
comptime RF_IDCTN = 5
comptime RF_DSTN = 6
comptime RF_IDSTN = 7
comptime RF_FHT = 8
comptime RF_IFHT = 9
comptime RF_FHTOFFSET = 10
comptime RF_NEXT_FAST_LEN = 11
comptime RF_PREV_FAST_LEN = 12

comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _LN2 = Float64(0.6931471805599453)


def _name(operation: Int) -> String:
    var names: List[String] = [
        String("dct"), String("idct"), String("dst"), String("idst"), String("dctn"), String("idctn"), String("dstn"),
        String("idstn"), String("fht"), String("ifht"), String("fhtoffset"), String("next_fast_len"),
        String("prev_fast_len"),
    ]
    return names[operation].copy()


def _field(dtype: Int) -> FnResult:
    var names: List[String] = [String("result")]
    var dtypes: List[Int] = [dtype]
    return FnResult(names^, dtypes^)


def _admit(a: FnIntPtr, q: FnIntPtr, name: String, what: String) raises -> FnArray:
    var x = fn_array(a, q, 0, 0, 9)
    x.dtype = x.dtype & ~DEVICE_ARRAY_BIT  # (lane w880: an array lent on the device, read by `_real` / `_fht`)
    if x.address == 0 or x.rank() < 1:
        raise Error("ValueError: mojolearn.fft." + name + ": " + what + " must have at least one axis")
    if x.count() < 1:
        raise Error("ValueError: mojolearn.fft." + name + ": " + what + " has no elements, shape " + fn_shape_text(x.dims))
    if x.count() > FFT_MAX_WORDS:
        raise Error("ValueError: mojolearn.fft: the array has more than 2**31 - 1 elements")
    return x^


# ---------------------------------------------------------------- the cosine and sine transforms


def _points_text(s: List[Int]) -> String:
    var text = String("[")
    for i in range(len(s)):  # small-loop(a refusal's lengths)
        text += (", " if i > 0 else "") + String(s[i])
    return text + "]"


def _axes_of(a: FnIntPtr, q: FnIntPtr, f: _F64P, dims: List[Int], mut s: List[Int]) raises -> List[Int]:
    """SciPy's _init_nd_shape_and_axes (_duccfft/helper.py): the axes and their lengths `s`."""
    var s_form = fn_word_int(q, 18)
    var axes_form = fn_word_int(q, 19)
    var rank = len(dims)
    var axes = List[Int]()
    if axes_form == 1:
        axes = _int_list(a[unsafe_offset=2], q[unsafe_offset=17], "axes")
    elif axes_form == 2:
        axes = _int_list(Int(f) + 5 * 8, 1, "axes")
    if s_form == 1:
        s = _int_list(a[unsafe_offset=1], q[unsafe_offset=16], "s")
    elif s_form == 2:
        s = _int_list(Int(f) + 4 * 8, 1, "s")
    if axes_form != 0:
        for i in range(len(axes)):  # driver-loop: over the caller's axes
            var k = axes[i] + rank if axes[i] < 0 else axes[i]
            if k < 0 or k >= rank:
                raise Error("ValueError: axes exceeds dimensionality of input")
            for j in range(i):  # driver-loop: over the axes before it
                if axes[j] == k:
                    raise Error("ValueError: all axes must be unique")
            axes[i] = k
    if s_form != 0:
        if axes_form != 0:
            if len(axes) != len(s):
                raise Error("ValueError: when given, axes and shape arguments have to be of the same length")
        else:
            if len(s) > rank:
                raise Error("ValueError: shape requires more axes than are present")
            for i in range(len(s)):  # driver-loop: over the transformed axes
                axes.append(rank - len(s) + i)
        for i in range(len(s)):  # driver-loop: over the transformed axes
            if s[i] == -1:
                s[i] = dims[axes[i]]
    else:
        if axes_form == 0:
            for i in range(rank):  # driver-loop: over the array's axes
                axes.append(i)
        for i in range(len(axes)):  # driver-loop: over the transformed axes
            s.append(dims[axes[i]])
    for i in range(len(s)):  # driver-loop: over the transformed axes
        if s[i] < 1:
            raise Error("ValueError: invalid number of data points (" + _points_text(s) + ") specified")
    return axes^


def _real[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, f: _F64P) raises -> FnResult:
    var name = _name(operation)
    var kind = q[unsafe_offset=10]
    var forward = operation % 2 == 0
    var sine = operation == RF_DST or operation == RF_IDST or operation == RF_DSTN or operation == RF_IDSTN
    if kind < 1 or kind > 4:
        raise Error("ValueError: mojolearn.fft." + name + ": type must be 1, 2, 3 or 4, got " + String(kind))
    var norm = q[unsafe_offset=14]
    if q[unsafe_offset=21] != 0:
        _workers_check(q[unsafe_offset=20])
    var x = _admit(a, q, name, String("x"))
    var axes = List[Int]()
    var s = List[Int]()
    if operation <= RF_IDST:
        axes.append(fft_axis(q[unsafe_offset=13], x.rank()))
        s.append(q[unsafe_offset=11] if q[unsafe_offset=12] != 0 else x.dims[axes[0]])
        if s[0] < 1:
            raise Error("ValueError: invalid number of data points (" + String(s[0]) + ") specified")
    else:
        axes = _axes_of(a, q, f, x.dims, s)
    if not forward and (kind == 2 or kind == 3):
        kind = 5 - kind
    var ortho = norm == FFT_NORM_ORTHO if q[unsafe_offset=23] == 0 else q[unsafe_offset=15] != 0
    var pairs = x.dtype == FN_C64
    var dims = x.dims.copy()
    if pairs:
        dims.append(2)
    var shape = x.dims.copy()
    var program = R2rProgram(kind, sine, ortho, dims^)
    for i in range(len(axes)):  # driver-loop: over the transformed axes
        var n = s[i]
        if n > FFT_MAX_N:
            raise Error("ValueError: mojolearn.fft: " + String(n) + " points is above the largest length, 2**30")
        if kind == 1 and not sine and n < 2:
            raise Error("ValueError: mojolearn.fft." + name + ": type 1 needs at least 2 points along an axis, got "
                + String(n))
        var twice = r2r_pass_length(1, sine, n) if kind == 1 else 2 * n
        var scale = Float64(1.0)
        if norm == FFT_NORM_ORTHO:
            scale = Float64(1.0) / sqrt(Float64(twice))
        elif (norm == FFT_NORM_BACKWARD) != forward:
            scale = Float64(1.0) / Float64(twice)
        program.passes.append(R2rPass(axes[i], n, dw(scale)))
        shape[axes[i]] = n
    var fields = _field(FN_C64 if pairs else FN_F32)
    comptime if DEVICE:
        if on_device(q[unsafe_offset=9]):
            var words = 2 if pairs else 1
            for k in range(len(shape)):  # driver-loop: over the result's axes
                if shape[k] > FFT_MAX_WORDS // words:
                    raise Error("ValueError: mojolearn.fft: the transform needs more than 2**31 - 1 words of work "
                        + "storage")
                words *= shape[k]
            var answer = DeviceAnswer(sequence_ctx(), 4 * words)
            program.in_addr = x.address
            program.out_addr = answer.address
            program.resident = True
            r2r_run_device(program)
            fields.fields.append(answer.field(String("result"), x.dtype, shape))
            return fields^
    var dst = fields.alloc(0, shape)
    if len(axes) == 0:
        unsafe_memcpy(dest=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst),
                      src=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=x.address),
                      count=x.count() * (2 if pairs else 1))
        return fields^
    program.in_addr = x.address
    program.out_addr = dst
    comptime if DEVICE:
        r2r_run_device(program)
    else:
        r2r_run_host(program)
    return fields^


# ---------------------------------------------------------------- the Hankel transform


def _hankel_admit(name: String, dln: Float64, mu: Float64, offset: Float64, bias: Float64) raises:
    if dln == 0.0:
        raise Error("ZeroDivisionError: mojolearn.fft." + name + ": dln must not be zero")
    var total = dln + mu + offset + bias
    if total - total != 0.0:
        raise Error("ValueError: mojolearn.fft." + name + ": dln, mu, " + ("initial" if name == "fhtoffset" else "offset")
            + " and bias must be finite")
    if (mu + 1.0 - abs(bias)) / 2.0 < -1000.0:
        raise Error("ValueError: mojolearn.fft." + name + ": mu - |bias| must be at least -2001")


def _fht[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, f: _F64P) raises -> FnResult:
    """fht and ifht (scipy/fft/_fftlog_backend.py): every line of the last axis."""
    var name = _name(operation)
    var inverse = operation == RF_IFHT
    var dln = f[unsafe_offset=0]
    var mu = f[unsafe_offset=1]
    var offset = f[unsafe_offset=2]
    var bias = f[unsafe_offset=3]
    _hankel_admit(name, dln, mu, offset, bias)
    var x = _admit(a, q, name, String("A") if inverse else String("a"))
    var n = x.dims[x.rank() - 1]
    var program = HankelProgram(x.count() // n, n, inverse)
    var xp = (mu + 1.0 + bias) / 2.0
    var xm = (mu + 1.0 - bias) / 2.0
    program.dln = dw(dln)
    program.xp = dw(xp)
    program.xm = dw(xm)
    program.log_step = dw(2.0 * (_LN2 - offset))
    program.log_scale = dw(identical_mul64(_LN2, bias))
    # u_0 = 2^bias Gamma(xp) / Gamma(xm): real, and the one that can be infinite or zero
    var first = dv(dmul(dexp(program.log_scale), sx_poch(program.xm, dw(xp - xm))))
    var fields = _field(FN_F32)
    if first - first != 0.0 and not inverse:
        fields.notice(1, String("singular transform; consider changing the bias"))
        first = 0.0
    elif first == 0.0 and inverse:
        fields.notice(1, String("singular inverse transform; consider changing the bias"))
        first = dv(UInt64(0x7FF0000000000000))
    program.first = dw(first)
    program.biased = bias != 0.0
    var rate = identical_mul64(bias, dln)
    var shift = identical_mul64(bias, offset)
    if inverse:
        program.in_rate = dw(rate)
        program.in_shift = dw(shift)
        program.out_rate = dw(rate)
    else:
        program.in_rate = dw(-rate)
        program.out_rate = dw(-rate)
        program.out_shift = dw(-shift)
    program.in_addr = x.address
    comptime if DEVICE:
        if on_device(q[unsafe_offset=9]):
            var answer = DeviceAnswer(sequence_ctx(), 4 * x.count())
            program.out_addr = answer.address
            program.resident = True
            hankel_run_device(program)
            fields.fields.append(answer.field(String("result"), FN_F32, x.dims))
            return fields^
    program.out_addr = fields.alloc(0, x.dims)
    comptime if DEVICE:
        hankel_run_device(program)
    else:
        hankel_run_host(program)
    return fields^


def _fhtoffset(f: _F64P) raises -> FnResult:
    """The nearest offset with u_{n/2} real (Hamilton 2000, the low-ringing condition)."""
    var dln = f[unsafe_offset=0]
    var mu = f[unsafe_offset=1]
    var initial = f[unsafe_offset=2]
    var bias = f[unsafe_offset=3]
    _hankel_admit(String("fhtoffset"), dln, mu, initial, bias)
    # log Gamma's imaginary part is odd in y: the positive y is enough
    var y = Float64(3.141592653589793) / (2.0 * abs(dln))
    var up = cloggamma_words(CW(dw((mu + 1.0 + bias) / 2.0), dw(y)))
    var down = cloggamma_words(CW(dw((mu + 1.0 - bias) / 2.0), dw(y)))
    var turns = dv(ddiv(dadd(up.im, down.im), D64_PI))
    var arg = (_LN2 - initial) / dln + (-turns if dln < 0.0 else turns)
    # to the nearest whole number, a tie to the even one
    var near = dv(dfloor(dw(arg + 0.5)))
    if near - arg == 0.5 and dv(dfloor(dw(near / 2.0))) * 2.0 != near:
        near -= 1.0
    var fields = _field(FN_F64)
    var scalar = List[Int]()
    _F64P(unsafe_from_address=fields.alloc(0, scalar))[unsafe_offset=0] = initial + identical_mul64(arg - near, dln)
    return fields^


# ---------------------------------------------------------------- the fast lengths


def _fast_near(target: Int, real: Bool, above: Bool) -> Int:
    """The smallest (`above`) or the largest length of prime factors 2, 3, 5 (complex input: 7 and 11 too) not below
    or not above target: SciPy's good_size_real / good_size_cmplx and their prev_ forms. Each odd product takes the power
    of two that brings it to the target."""
    if target <= 6:
        return target
    var limit = target
    if above:
        limit = 1
        while limit < target:  # small-loop(the powers of two: at most 31)
            limit *= 2
    var odd: List[Int] = [1]
    var primes: List[Int] = [3, 5, 7, 11]
    for p in range(2 if real else 4):  # small-loop(the odd primes)
        for i in range(len(odd)):  # small-loop(the products of the primes before: at most a few thousand below 2^30)
            var m = odd[i] * primes[p]
            while m <= limit:  # small-loop(the prime's powers)
                odd.append(m)
                m *= primes[p]
    var best = limit if above else 1
    for i in range(len(odd)):  # small-loop(the odd products)
        var m = odd[i]
        if above:
            while m < target:  # small-loop(the powers of two)
                m *= 2
            best = min(best, m)
        else:
            while m * 2 <= target:  # small-loop(the powers of two)
                m *= 2
            best = max(best, m)
    return best


def _fast_len(operation: Int, q: FnIntPtr) raises -> FnResult:
    var target = q[unsafe_offset=22]
    if target < 0:
        raise Error("ValueError: Target length must be positive")
    if target > FFT_MAX_N:
        raise Error("ValueError: mojolearn.fft." + _name(operation) + ": the largest length of a transform is 2**30, got "
            + String(target))
    var fields = _field(FN_I64)
    var scalar = List[Int]()
    var dst = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=fields.alloc(0, scalar))
    dst[unsafe_offset=0] = Int64(_fast_near(target, q[unsafe_offset=24] != 0, operation == RF_NEXT_FAST_LEN))
    return fields^


def _run[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, f: _F64P) raises -> FnResult:
    if operation <= RF_IDSTN:
        return _real[DEVICE](operation, a, q, f)
    if operation <= RF_IFHT:
        return _fht[DEVICE](operation, a, q, f)
    if operation == RF_FHTOFFSET:
        return _fhtoffset(f)
    return _fast_len(operation, q)


def fft_real_fn_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                                 context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.fft.real.v1" on the column DEVICE names (module note)."""
    try:
        if (na != RF_ADDRESSES or np != RF_INTS or nf != RF_FLOATS or not aa or not pp or not ff or not result):
            raise Error("RuntimeError: mojolearn.fft real entry: the request layout differs")
        if operation < 0 or operation >= RF_OPERATION_COUNT:
            raise Error("RuntimeError: mojolearn.fft real entry: unknown operation " + String(operation))
        var fields = _run[DEVICE](operation, FnIntPtr(unsafe_from_address=aa), FnIntPtr(unsafe_from_address=pp),
                                  _F64P(unsafe_from_address=ff))
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
