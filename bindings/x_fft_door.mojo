# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The door of `mojolearn.fft` (lane fft-1, 2026-11-29): ONE native call per public function.

`x_fft_call(op, args, context)` is compiled into both FFT bindings (`_mojolearn_x_fft`, `_mojolearn_x_fft_host`);
python/mojolearn/fft.py connects the selected tier's entry once, at import, and every public function is one call
of it with an operation code (`FFT_DOOR_*` below, the Python module's literals) and its arguments as given.

UNPACK (this file, the only place a Python object is read): the argument words (numpy.fft's names, defaults and
refusals), the input buffer (float32 only, refused rather than cast; a complex array is float32 with a last axis of
2 holding (re, im)), the `out` buffer, the `device` word (core/function_device.mojo) and from it the compiled image
that runs the work (the GPU image, or the CPU identical image beside it for device="cpu"); the passes of the
program are planned here as Int64 words (x_fft/fft_plan.mojo). RUN is that image's `x_fft_run(words, count)`:
typed Mojo only, the GIL released. PACK returns the new Array (or `out`).

The operation codes belong to this door alone: no existing dispatch chain reads them.
"""
from std.math import sqrt
from std.memory import bitcast, unsafe_memcpy
from std.python import Python, PythonObject
from std.python._cpython import PyObjectPtr, GILReleased
from std.python.bindings import ExceptionType, raise_python_exception
from bindings.native_error_class import error_without_class
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_call, py_type, py_setattr
from bindings.py_attr import py_attr
from bindings.tensor_view import TensorView, base_format, shape_text
from bindings.admitted_input_unpack import (
    AdmittedBuf, AdmittedTypedPin, admit_view, admitted_typed_c, admitted_typed_output, admitted_unfilled,
)
from providers.python.function_device_boundary_door import function_device_admit
from providers.python.estimator_binding_pyapi_door import estimator_binding_device
from x_fft.fft_plan import (
    FFT_OP_TRANSFORM, FFT_OP_SHIFT, FFT_OP_FREQ, FFT_OP_SHT_FORWARD, FFT_OP_SHT_INVERSE, FFT_MAX_N,
)
from x_fft.sht_plan import (
    sht_table, SHT_GRID_EQUIANGULAR, SHT_GRID_LEGENDRE_GAUSS, SHT_NORM_ORTHO, SHT_NORM_FOUR_PI, SHT_NORM_SCHMIDT,
)

# The operation codes python/mojolearn/fft.py passes (literals there, in this order).
comptime FFT_DOOR_FFT = 1
comptime FFT_DOOR_IFFT = 2
comptime FFT_DOOR_RFFT = 3
comptime FFT_DOOR_IRFFT = 4
comptime FFT_DOOR_HFFT = 5
comptime FFT_DOOR_IHFFT = 6
comptime FFT_DOOR_FFTN = 7
comptime FFT_DOOR_IFFTN = 8
comptime FFT_DOOR_RFFTN = 9
comptime FFT_DOOR_IRFFTN = 10
comptime FFT_DOOR_FFT2 = 11
comptime FFT_DOOR_IFFT2 = 12
comptime FFT_DOOR_RFFT2 = 13
comptime FFT_DOOR_IRFFT2 = 14
comptime FFT_DOOR_FFTFREQ = 15
comptime FFT_DOOR_RFFTFREQ = 16
comptime FFT_DOOR_FFTSHIFT = 17
comptime FFT_DOOR_IFFTSHIFT = 18
comptime FFT_DOOR_SHT_INIT = 19
comptime FFT_DOOR_SHT_APPLY = 20

comptime _NORM_BACKWARD = 0
comptime _NORM_ORTHO = 1
comptime _NORM_FORWARD = 2

#: The binding name the image of a call is selected under (python/mojolearn/fft.py connects it at import).
comptime _FFT_BINDING = "_mojolearn_x_fft"


def _b() raises -> PythonObject:
    return native_loaded_module("builtins")


def _op_name(op: Int) -> String:
    if op == FFT_DOOR_FFT:
        return "fft"
    if op == FFT_DOOR_IFFT:
        return "ifft"
    if op == FFT_DOOR_RFFT:
        return "rfft"
    if op == FFT_DOOR_IRFFT:
        return "irfft"
    if op == FFT_DOOR_HFFT:
        return "hfft"
    if op == FFT_DOOR_IHFFT:
        return "ihfft"
    if op == FFT_DOOR_FFTN:
        return "fftn"
    if op == FFT_DOOR_IFFTN:
        return "ifftn"
    if op == FFT_DOOR_RFFTN:
        return "rfftn"
    if op == FFT_DOOR_IRFFTN:
        return "irfftn"
    if op == FFT_DOOR_FFT2:
        return "fft2"
    if op == FFT_DOOR_IFFT2:
        return "ifft2"
    if op == FFT_DOOR_RFFT2:
        return "rfft2"
    if op == FFT_DOOR_IRFFT2:
        return "irfft2"
    if op == FFT_DOOR_FFTFREQ:
        return "fftfreq"
    if op == FFT_DOOR_RFFTFREQ:
        return "rfftfreq"
    if op == FFT_DOOR_FFTSHIFT:
        return "fftshift"
    return "ifftshift"


# ---------------------------------------------------------------- argument words


def _index(value: PythonObject, what: String) raises -> Int:
    """`operator.index(value)`, refused in words (numpy's TypeError for a non-integer length or axis)."""
    var b = _b()
    if py_type(value) is b.bool:
        raise Error("TypeError: mojolearn.fft: " + what + " must be an integer, not bool")
    try:
        return Int(py=py_call(native_loaded_module("operator").index, value))
    except:
        raise Error("TypeError: mojolearn.fft: " + what + " must be an integer, got "
                    + String(py_call(b.repr, value)))


def _norm(value: PythonObject) raises -> Int:
    """None or "backward" / "ortho" / "forward" (numpy's refusal words otherwise)."""
    if value is None:
        return _NORM_BACKWARD
    var b = _b()
    if py_type(value) is b.str:
        var s = String(py=value)
        if s == "backward":
            return _NORM_BACKWARD
        if s == "ortho":
            return _NORM_ORTHO
        if s == "forward":
            return _NORM_FORWARD
    raise Error("ValueError: Invalid norm value " + String(py_call(b.str, value))
                + '; should be "backward", "ortho" or "forward".')


def _swap_norm(norm: Int) -> Int:
    """numpy's `_swap_direction`: hfft and ihfft are irfft and rfft with the norm's direction swapped."""
    if norm == _NORM_BACKWARD:
        return _NORM_FORWARD
    if norm == _NORM_FORWARD:
        return _NORM_BACKWARD
    return _NORM_ORTHO


def _scale_bits(norm: Int, n: Int, inverse: Bool) -> Int:
    """The float32 scale word of a length-n pass: 1 / n, 1 / sqrt(n) or 1, formed in float64 on the host and rounded
    once (the same word on every vendor, because it is made here)."""
    var one = 0x3F800000
    if norm == _NORM_ORTHO:
        return Int(bitcast[DType.uint32](Float32(Float64(1) / sqrt(Float64(n)))))
    if (norm == _NORM_BACKWARD and inverse) or (norm == _NORM_FORWARD and not inverse):
        return Int(bitcast[DType.uint32](Float32(Float64(1) / Float64(n))))
    return one


def _points(n: Int) raises -> Int:
    if n < 1:
        raise Error("ValueError: Invalid number of FFT data points (" + String(n) + ") specified.")
    if n > FFT_MAX_N:
        raise Error("ValueError: mojolearn.fft: " + String(n) + " points is above the largest length, 2**30")
    return n


def _axis(value: PythonObject, rank: Int) raises -> Int:
    var axis = _index(value, "axis")
    var a = axis + rank if axis < 0 else axis
    if a < 0 or a >= rank:
        raise Error("ValueError: axis " + String(axis) + " is out of bounds for array of dimension " + String(rank))
    return a


def _int_list(value: PythonObject, what: String) raises -> List[Int]:
    """A tuple or list of integers (`s`, `axes`)."""
    var b = _b()
    if py_type(value) is not b.tuple and py_type(value) is not b.list:
        raise Error("TypeError: mojolearn.fft: " + what + " must be a sequence of integers, got "
                    + String(py_call(b.repr, value)))
    var out = List[Int]()
    for i in range(len(value)):  # driver-loop: over the caller's axes (at most the array's rank)
        out.append(_index(value[i], what))
    return out^


# ---------------------------------------------------------------- buffers


struct _Input(Movable):
    """The admitted input: its C-order float32 words and its LOGICAL shape (a complex input without its pair axis)."""
    var buf: AdmittedBuf
    var dims: List[Int]

    def __init__(out self, var buf: AdmittedBuf, var dims: List[Int]):
        self.buf = buf^
        self.dims = dims^


def _dtype_text(v: TensorView) -> String:
    return "'" + v.fmt + "' (item size " + String(v.itemsize) + ")"


def _admit_input(source: PythonObject, complex: Bool, fn: String, context: PythonObject) raises -> _Input:
    var hold = AdmittedTypedPin()
    var view = admit_view(source, "a", context, hold)
    if base_format(view.fmt) != "f" or view.itemsize != 4:
        raise Error("TypeError: mojolearn.fft." + fn + ": a has buffer format " + _dtype_text(view)
                    + "; only float32 is computed, refused rather than cast. Convert it with "
                    + "np.asarray(a, dtype=np.float32)"
                    + (" and pass complex values as float32 pairs, a.view(np.float32).reshape(a.shape + (2,))"
                       if complex else ""))
    var shape = view.shape.copy()
    var dims = List[Int]()
    if complex:
        if len(shape) < 2 or shape[len(shape) - 1] != 2:
            raise Error("ValueError: mojolearn.fft." + fn + ": a complex input is a float32 array whose last axis "
                        + "holds the (real, imaginary) pair, shape (..., 2); got shape " + shape_text(shape))
        for i in range(len(shape) - 1):  # driver-loop: over the array's axes
            dims.append(shape[i])
    else:
        if len(shape) < 1:
            raise Error("ValueError: mojolearn.fft." + fn + ": a must have at least one axis")
        dims = shape.copy()
    for i in range(len(dims)):  # driver-loop: over the array's axes
        if dims[i] < 1:
            raise Error("ValueError: mojolearn.fft." + fn + ": a has no elements, shape " + shape_text(shape))
    var buf = admitted_typed_c(view, hold^, "<f4", "a", context)
    return _Input(buf^, dims^)


def _output(out: PythonObject, shape: List[Int], fn: String, context: PythonObject) raises -> AdmittedBuf:
    """`out`, admitted as a writable C-order float32 buffer of exactly `shape`, or a new Array of it."""
    if out is None:
        return admitted_unfilled(shape, "<f4", context)
    var hold = AdmittedTypedPin()
    var view = admit_view(out, "out", context, hold)
    if base_format(view.fmt) != "f" or view.itemsize != 4:
        raise Error("TypeError: mojolearn.fft." + fn + ": out has buffer format " + _dtype_text(view)
                    + "; it must be float32")
    if view.readonly or not view.c_contig:
        raise Error("ValueError: mojolearn.fft." + fn + ": out must be a writable C-contiguous float32 buffer")
    var same = len(view.shape) == len(shape)
    if same:
        for i in range(len(shape)):  # driver-loop: over the output's axes
            if view.shape[i] != shape[i]:
                same = False
    if not same:
        raise Error("ValueError: mojolearn.fft." + fn + ": out has shape " + shape_text(view.shape)
                    + ", the result has shape " + shape_text(shape))
    return admitted_typed_output(view, hold^)


# ---------------------------------------------------------------- the program words


struct _Program(Movable):
    var words: List[Int64]
    var dims: List[Int]
    var npass: Int

    def __init__(out self, in_real: Bool, out_real: Bool, pre_conj: Bool, post_conj: Bool, dims: List[Int]):
        self.words = List[Int64]()
        self.words.append(Int64(FFT_OP_TRANSFORM))
        self.words.append(0)  # in_addr, set at the call
        self.words.append(0)  # out_addr
        self.words.append(Int64(1 if in_real else 0))
        self.words.append(Int64(1 if out_real else 0))
        self.words.append(Int64(1 if pre_conj else 0))
        self.words.append(Int64(1 if post_conj else 0))
        self.words.append(Int64(len(dims)))
        self.words.append(0)  # npass
        for i in range(len(dims)):  # driver-loop: over the array's axes
            self.words.append(Int64(dims[i]))
        self.dims = dims.copy()
        self.npass = 0

    def add(mut self, axis: Int, n: Int, keep: Int, inverse: Bool, herm: Bool, norm: Int):
        self.words.append(Int64(axis))
        self.words.append(Int64(n))
        self.words.append(Int64(keep))
        self.words.append(Int64(1 if inverse else 0))
        self.words.append(Int64(1 if herm else 0))
        self.words.append(Int64(_scale_bits(norm, n, inverse)))
        self.dims[axis] = keep
        self.npass += 1
        self.words[8] = Int64(self.npass)


def _run(image: PythonObject, mut words: List[Int64], in_addr: Int, out_addr: Int) raises:
    """RUN: the selected image's typed entry over the program words (it releases the GIL)."""
    words[1] = Int64(in_addr)
    words[2] = Int64(out_addr)
    var addr = Int(words.unsafe_ptr())
    _ = py_call(image.x_fft_run, PythonObject(addr), PythonObject(len(words)))
    _ = len(words)  # read in place by the entry above


def _image(device_word: PythonObject, fn: String, context: PythonObject) raises -> PythonObject:
    """UNPACK of `device`, once per call: the compiled image that runs this call (the GPU image of the selected
    tier, or the CPU identical image beside it for an explicit device="cpu")."""
    var device = function_device_admit(device_word, "mojolearn.fft." + fn, True, True, context, _b())
    return estimator_binding_device(device, PythonObject(None), _FFT_BINDING, context)


def _transform(var prog: _Program, mut input: _Input, out: PythonObject, out_complex: Bool, fn: String,
               image: PythonObject, context: PythonObject) raises -> PythonObject:
    var shape = prog.dims.copy()
    if out_complex:
        shape.append(2)
    var result = _output(out, shape, fn, context)
    _run(image, prog.words, input.buf.addr, result.addr)
    _ = input.buf.keep  # the input words were read by the entry above
    return result.keep


def _one_axis(op: Int, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """fft, ifft, rfft, irfft, hfft, ihfft: args = (a, n, axis, norm, out, device)."""
    var fn = _op_name(op)
    if len(args) != 6:
        raise Error("TypeError: mojolearn.fft." + fn + " takes (a, n, axis, norm, out, device)")
    var real_in = op == FFT_DOOR_RFFT or op == FFT_DOOR_IHFFT
    var real_out = op == FFT_DOOR_IRFFT or op == FFT_DOOR_HFFT
    var norm = _norm(args[3])
    var image = _image(args[5], fn, context)
    var input = _admit_input(args[0], not real_in, fn, context)
    var axis = _axis(args[2], len(input.dims))
    var length = input.dims[axis]
    var n: Int
    if args[1] is None:
        n = 2 * (length - 1) if real_out else length
    else:
        n = _index(args[1], "n")
    n = _points(n)
    var prog = _Program(real_in, real_out, op == FFT_DOOR_HFFT, op == FFT_DOOR_IHFFT, input.dims)
    if op == FFT_DOOR_FFT:
        prog.add(axis, n, n, False, False, norm)
    elif op == FFT_DOOR_IFFT:
        prog.add(axis, n, n, True, False, norm)
    elif op == FFT_DOOR_RFFT:
        prog.add(axis, n, n // 2 + 1, False, False, norm)
    elif op == FFT_DOOR_IRFFT:
        prog.add(axis, n, n, True, True, norm)
    elif op == FFT_DOOR_HFFT:
        prog.add(axis, n, n, True, True, _swap_norm(norm))
    else:
        prog.add(axis, n, n // 2 + 1, False, False, _swap_norm(norm))
    return _transform(prog^, input, args[4], not real_out, fn, image, context)


def _many_axes(op: Int, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """fftn, ifftn, rfftn, irfftn and the 2-D forms: args = (a, s, axes, norm, out, device); numpy's
    `_cook_nd_args` for s and axes, and its pass order (fftn / ifftn: the axes last to first; rfftn: rfft on the
    last axis, then fft on the others last to first; irfftn: ifft on all but the last axis first to last, then
    irfft on the last)."""
    var fn = _op_name(op)
    if len(args) != 6:
        raise Error("TypeError: mojolearn.fft." + fn + " takes (a, s, axes, norm, out, device)")
    var real_in = op == FFT_DOOR_RFFTN or op == FFT_DOOR_RFFT2
    var real_out = op == FFT_DOOR_IRFFTN or op == FFT_DOOR_IRFFT2
    var inverse = op == FFT_DOOR_IFFTN or op == FFT_DOOR_IFFT2
    var norm = _norm(args[3])
    var image = _image(args[5], fn, context)
    var input = _admit_input(args[0], not real_in, fn, context)
    var rank = len(input.dims)
    var shapeless = args[1] is None
    var axes = List[Int]()
    var s = List[Int]()
    if args[2] is not None:
        var given = _int_list(args[2], "axes")
        for i in range(len(given)):  # driver-loop: over the caller's axes
            var a = given[i] + rank if given[i] < 0 else given[i]
            if a < 0 or a >= rank:
                raise Error("ValueError: axis " + String(given[i]) + " is out of bounds for array of dimension "
                            + String(rank))
            axes.append(a)
    if shapeless:
        if args[2] is None:
            for i in range(rank):  # driver-loop: over the array's axes
                axes.append(i)
        for i in range(len(axes)):  # driver-loop: over the transformed axes
            s.append(input.dims[axes[i]])
    else:
        s = _int_list(args[1], "s")
        if args[2] is None:
            if len(s) > rank:
                raise Error("ValueError: mojolearn.fft." + fn + ": s has " + String(len(s))
                            + " entries for an array of dimension " + String(rank))
            for i in range(len(s)):  # driver-loop: over the transformed axes
                axes.append(rank - len(s) + i)
    if len(s) != len(axes):
        raise Error("ValueError: Shape and axes have different lengths.")
    var k = len(axes)
    if (real_in or real_out) and k == 0:
        raise Error("ValueError: mojolearn.fft." + fn + ": axes must name at least one axis")
    if real_out and shapeless:
        s[k - 1] = (input.dims[axes[k - 1]] - 1) * 2
    for i in range(k):  # driver-loop: over the transformed axes
        if s[i] == -1:
            s[i] = input.dims[axes[i]]
        s[i] = _points(s[i])
    var prog = _Program(real_in, real_out, False, False, input.dims)
    if real_in:
        prog.add(axes[k - 1], s[k - 1], s[k - 1] // 2 + 1, False, False, norm)
        for i in range(k - 2, -1, -1):  # driver-loop: over the transformed axes, last to first
            prog.add(axes[i], s[i], s[i], False, False, norm)
    elif real_out:
        for i in range(k - 1):  # driver-loop: over the transformed axes, first to last
            prog.add(axes[i], s[i], s[i], True, False, norm)
        prog.add(axes[k - 1], s[k - 1], s[k - 1], True, True, norm)
    else:
        for i in range(k - 1, -1, -1):  # driver-loop: over the transformed axes, last to first
            prog.add(axes[i], s[i], s[i], inverse, False, norm)
    return _transform(prog^, input, args[4], not real_out, fn, image, context)


def _freq(op: Int, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """fftfreq(n, d, device) and rfftfreq(n, d, device): `fft_freq_point` on the call's image."""
    var fn = _op_name(op)
    if len(args) != 3:
        raise Error("TypeError: mojolearn.fft." + fn + " takes (n, d, device)")
    var image = _image(args[2], fn, context)
    var n = _index(args[0], "n")
    if n < 1 or n > FFT_MAX_N:
        raise Error("ValueError: mojolearn.fft." + fn + ": n must be a positive integer up to 2**30, got "
                    + String(n))
    var b = _b()
    var d = Float64(py=py_call(b.float, args[1]))
    if d == Float64(0):
        raise Error("ZeroDivisionError: mojolearn.fft." + fn + ": d must not be zero")
    var real = op == FFT_DOOR_RFFTFREQ
    var count = n // 2 + 1 if real else n
    var positive = count if real else (n - 1) // 2 + 1
    # numpy forms 1 / (n d) once and multiplies; here it is formed in float64 on the host and rounded once to
    # float32, the one word both columns multiply by.
    var val = Float32(Float64(1) / (Float64(n) * d))
    var words = List[Int64]()
    words.append(Int64(FFT_OP_FREQ))
    words.append(0)
    words.append(0)
    words.append(Int64(n))
    words.append(Int64(count))
    words.append(Int64(positive))
    words.append(Int64(Int(bitcast[DType.uint32](val))))
    var result = admitted_unfilled([count], "<f4", context)
    _run(image, words, 0, result.addr)
    return result.keep


def _shift(op: Int, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """fftshift(x, axes, device) and ifftshift(x, axes, device) on a float32 array of any rank."""
    var fn = _op_name(op)
    if len(args) != 3:
        raise Error("TypeError: mojolearn.fft." + fn + " takes (x, axes, device)")
    var image = _image(args[2], fn, context)
    var input = _admit_input(args[0], False, fn, context)
    var rank = len(input.dims)
    var shifts = List[Int](length=rank, fill=0)
    var axes = List[Int]()
    if args[1] is None:
        for i in range(rank):  # driver-loop: over the array's axes
            axes.append(i)
    else:
        var b = _b()
        if py_type(args[1]) is b.tuple or py_type(args[1]) is b.list:
            var given = _int_list(args[1], "axes")
            for i in range(len(given)):  # driver-loop: over the caller's axes
                axes.append(given[i])
        else:
            axes.append(_index(args[1], "axes"))
    for i in range(len(axes)):  # driver-loop: over the shifted axes
        var a = axes[i] + rank if axes[i] < 0 else axes[i]
        if a < 0 or a >= rank:
            raise Error("ValueError: axis " + String(axes[i]) + " is out of bounds for array of dimension "
                        + String(rank))
        var d = input.dims[a]
        var by = d // 2 if op == FFT_DOOR_FFTSHIFT else d - d // 2
        shifts[a] = (shifts[a] + by) % d
    var words = List[Int64]()
    words.append(Int64(FFT_OP_SHIFT))
    words.append(0)
    words.append(0)
    words.append(Int64(rank))
    for i in range(rank):  # driver-loop: over the array's axes
        words.append(Int64(input.dims[i]))
    for i in range(rank):  # driver-loop: over the array's axes
        words.append(Int64(shifts[i]))
    var result = admitted_unfilled(input.dims, "<f4", context)
    _run(image, words, input.buf.addr, result.addr)
    _ = input.buf.keep  # read by the entry above
    return result.keep


# ---------------------------------------------------------------- the spherical harmonic transforms


def _sht_grid(value: PythonObject) raises -> Int:
    var b = _b()
    if py_type(value) is b.str:
        var s = String(py=value)
        if s == "equiangular":
            return SHT_GRID_EQUIANGULAR
        if s == "legendre-gauss":
            return SHT_GRID_LEGENDRE_GAUSS
        if s == "lobatto":
            raise Error("NotImplementedError: mojolearn.fft: grid='lobatto' is not implemented; use "
                        + "'equiangular' or 'legendre-gauss'")
    raise Error("ValueError: Unknown quadrature mode " + String(py_call(b.repr, value))
                + "; grid must be 'equiangular' or 'legendre-gauss'")


def _sht_norm(value: PythonObject) raises -> Int:
    var b = _b()
    if py_type(value) is b.str:
        var s = String(py=value)
        if s == "ortho":
            return SHT_NORM_ORTHO
        if s == "four-pi":
            return SHT_NORM_FOUR_PI
        if s == "schmidt":
            return SHT_NORM_SCHMIDT
    raise Error("ValueError: Unknown normalization mode " + String(py_call(b.repr, value))
                + "; norm must be 'ortho', 'four-pi' or 'schmidt'")


def _sht_init(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """RealSHT / InverseRealSHT construction: args = (self, nlat, nlon, lmax, mmax, grid, norm, csphase, inverse,
    device).
    The table is made here, once per object (x_fft/sht_plan.mojo), and held on the object with the resolved sizes."""
    if len(args) != 10:
        raise Error("TypeError: mojolearn.fft spherical transform takes (nlat, nlon, lmax, mmax, grid, norm, csphase, "
                    + "device)")
    var b = _b()
    var obj = args[0]
    var nlat = _index(args[1], "nlat")
    var nlon = _index(args[2], "nlon")
    if nlat < 1 or nlon < 1:
        raise Error("ValueError: mojolearn.fft: nlat and nlon must be positive, got " + String(nlat) + " and "
                    + String(nlon))
    var lmax = nlat if args[3] is None else _index(args[3], "lmax")
    var mmax = nlon // 2 + 1 if args[4] is None else _index(args[4], "mmax")
    if lmax < 1:
        raise Error("ValueError: mojolearn.fft: lmax must be positive, got " + String(lmax))
    if mmax < 1 or mmax > nlon // 2 + 1:
        raise Error("ValueError: mojolearn.fft: mmax must be between 1 and nlon // 2 + 1 = " + String(nlon // 2 + 1)
                    + ", got " + String(mmax))
    var grid = _sht_grid(args[5])
    var norm = _sht_norm(args[6])
    if py_type(args[7]) is not b.bool:
        raise Error("TypeError: mojolearn.fft: csphase must be True or False")
    var csphase = Bool(py=args[7])
    var inverse = Bool(py=args[8])
    # the device word is admitted here (refused in the shared words before any table is made) and again per call
    _ = function_device_admit(args[9], "mojolearn.fft." + (String("InverseRealSHT") if inverse else String("RealSHT")),
                              True, True, context, b)
    if grid == SHT_GRID_EQUIANGULAR and nlat < 2:
        raise Error("ValueError: mojolearn.fft: an equiangular grid needs at least 2 latitudes")
    if mmax * lmax * nlat > FFT_MAX_N:
        raise Error("ValueError: mojolearn.fft: the transform's table of mmax x lmax x nlat words is above 2**30")
    var words = List[Float32]()
    with GILReleased(Python()):
        words = sht_table(nlat, lmax, mmax, grid, norm, csphase, inverse)
    var table = admitted_unfilled([mmax, lmax, nlat], "<f4", context)
    unsafe_memcpy(dest=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=table.addr),
                  src=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(words.unsafe_ptr())),
                  count=len(words))
    _ = len(words)  # copied above
    py_setattr(obj, "nlat", PythonObject(nlat))
    py_setattr(obj, "nlon", PythonObject(nlon))
    py_setattr(obj, "lmax", PythonObject(lmax))
    py_setattr(obj, "mmax", PythonObject(mmax))
    py_setattr(obj, "grid", args[5])
    py_setattr(obj, "norm", args[6])
    py_setattr(obj, "csphase", args[7])
    py_setattr(obj, "_sht_plan", Python.tuple(PythonObject(nlat), PythonObject(nlon), PythonObject(lmax),
                                              PythonObject(mmax), PythonObject(inverse), table.keep, args[9]))
    py_setattr(obj, "device", args[9])
    return PythonObject(None)


def _sht_apply(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """A RealSHT (fields -> coefficients) or InverseRealSHT (coefficients -> fields) call: args = (self, x); the
    device is the object's."""
    if len(args) != 2:
        raise Error("TypeError: mojolearn.fft spherical transform call takes (x)")
    var plan = py_attr(args[0], "_sht_plan")
    var nlat = Int(py=plan[0])
    var nlon = Int(py=plan[1])
    var lmax = Int(py=plan[2])
    var mmax = Int(py=plan[3])
    var inverse = Bool(py=plan[4])
    var fn = String("InverseRealSHT") if inverse else String("RealSHT")
    var image = _image(plan[6], fn, context)
    var input = _admit_input(args[1], inverse, fn, context)
    var rank = len(input.dims)
    var tail0 = lmax if inverse else nlat
    var tail1 = mmax if inverse else nlon
    if rank < 2 or input.dims[rank - 2] != tail0 or input.dims[rank - 1] != tail1:
        raise Error("ValueError: mojolearn.fft." + fn + ": the input's last axes must be (" + String(tail0) + ", "
                    + String(tail1) + (", 2" if inverse else "") + "), got shape " + shape_text(input.dims)
                    + (" (+ the pair axis)" if inverse else ""))
    var batch = 1
    var shape = List[Int]()
    for i in range(rank - 2):  # driver-loop: over the leading (batch) axes
        batch *= input.dims[i]
        shape.append(input.dims[i])
    if inverse:
        shape.append(nlat)
        shape.append(nlon)
    else:
        shape.append(lmax)
        shape.append(mmax)
        shape.append(2)
    var table_hold = AdmittedTypedPin()
    var table_view = admit_view(plan[5], "table", context, table_hold)
    var scale = Float32(1)
    if not inverse:
        # torch-harmonics' 2 pi rfft(norm="forward"): one factor 2 pi / nlon, formed in float64 and rounded once
        scale = Float32(Float64(6.283185307179586) / Float64(nlon))
    var result = admitted_unfilled(shape, "<f4", context)
    var words = List[Int64]()
    words.append(Int64(FFT_OP_SHT_INVERSE if inverse else FFT_OP_SHT_FORWARD))
    words.append(0)
    words.append(0)
    words.append(Int64(table_view.addr))
    words.append(Int64(batch))
    words.append(Int64(nlat))
    words.append(Int64(nlon))
    words.append(Int64(lmax))
    words.append(Int64(mmax))
    words.append(Int64(Int(bitcast[DType.uint32](scale))))
    _run(image, words, input.buf.addr, result.addr)
    _ = input.buf.keep  # read by the entry above
    _ = table_hold^
    return result.keep


def x_fft_operation(op: Int, args: PythonObject, context: PythonObject) raises -> PythonObject:
    if op >= FFT_DOOR_FFT and op <= FFT_DOOR_IHFFT:
        return _one_axis(op, args, context)
    if op >= FFT_DOOR_FFTN and op <= FFT_DOOR_IRFFT2:
        return _many_axes(op, args, context)
    if op == FFT_DOOR_FFTFREQ or op == FFT_DOOR_RFFTFREQ:
        return _freq(op, args, context)
    if op == FFT_DOOR_FFTSHIFT or op == FFT_DOOR_IFFTSHIFT:
        return _shift(op, args, context)
    if op == FFT_DOOR_SHT_INIT:
        return _sht_init(args, context)
    if op == FFT_DOOR_SHT_APPLY:
        return _sht_apply(args, context)
    raise Error("RuntimeError: mojolearn.fft: unknown operation " + String(op))


def _python_error(error: Error) -> PyObjectPtr:
    var message = String(error)
    if message.startswith("TypeError:"):
        return raise_python_exception(error_without_class(error, "TypeError"), ExceptionType.TypeError)
    if message.startswith("RuntimeError:"):
        return raise_python_exception(error_without_class(error, "RuntimeError"), ExceptionType("PyExc_RuntimeError"))
    if message.startswith("ImportError:"):
        return raise_python_exception(error_without_class(error, "ImportError"), ExceptionType("PyExc_ImportError"))
    if message.startswith("NotImplementedError:"):
        return raise_python_exception(error_without_class(error, "NotImplementedError"),
                                      ExceptionType("PyExc_NotImplementedError"))
    if message.startswith("ZeroDivisionError:"):
        return raise_python_exception(error_without_class(error, "ZeroDivisionError"),
                                      ExceptionType("PyExc_ZeroDivisionError"))
    return raise_python_exception(error_without_class(error, "ValueError"), ExceptionType.ValueError)


def x_fft_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    """`x_fft_call(op, args, context)`: the public functions' one native call."""
    try:
        var call = PythonObject(from_borrowed=args_ptr)
        if len(call) != 3:
            raise Error("TypeError: x_fft_call takes (op, args, context)")
        var op = Int(py=call[0])
        var result = x_fft_operation(op, call[1], call[2])
        return result.steal_data()
    except error:
        return _python_error(error)
