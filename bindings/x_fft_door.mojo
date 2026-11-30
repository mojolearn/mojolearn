# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The door of `mojolearn.fft` (lane fft-1, 2026-11-29; numpy's call shape and the one native call, lane fft-2):
ONE native call per public function.

`x_fft_call(op, args, context)` is the C entry of both FFT bindings (`_mojolearn_x_fft`, `_mojolearn_x_fft_host`,
each `x_fft_c` there); python/mojolearn/fft.py connects the selected tier's entry once, at import, and every public
function is one call of it with an operation code (`FFT_DOOR_*` below, the Python module's literals) and its
arguments as given. The entry is `x_fft_prepare` (UNPACK, this file), RUN, then `x_fft_finish` (PACK, this file):

UNPACK (this file, the only place a Python object is read): the argument words (numpy.fft's names, defaults and
refusals), the input buffer, the `out` buffer, the `device` word (core/function_device.mojo) and from it the image
that runs the work; the passes of the program are planned here as Int64 words (x_fft/fft_plan.mojo).
  INPUTS AS NUMPY TAKES THEM (lane fft-2). A complex64 array (NumPy's 'Zf', or a mojolearn Array of dtype '<c8')
  IS interleaved float32 pairs and is admitted without a copy when C-contiguous; complex128 is converted once to
  float32 pairs; a real array of any numeric dtype is the real input (float32 as it is, any other dtype converted
  once, natively: core/admitted_input_nd.mojo). The complex transforms take a real input as complex with zero
  imaginary parts (numpy's promotion) and run it as a real pass; the real-input transforms refuse a complex input
  (numpy's TypeError). With `pairs=True` the former form is kept: a real array whose last axis of 2 holds the
  (real, imaginary) parts is complex, and complex results are returned that way.
  RESULTS AS NUMPY RETURNS THEM. A complex result is a mojolearn Array of dtype '<c8' over the float32 pair
  buffer the kernels wrote (no copy; `numpy.asarray` reads it as complex64 without a copy); a real result is
  float32. `out` is a writable C-contiguous complex64 (or, for a real result, float32) buffer of the result's shape.
RUN is typed Mojo only, the GIL released: in the image this entry belongs to when the call's device and numeric
mode select it (no Python call at all), else through the selected image's `x_fft_run(words, count)` (an explicit
device="cpu" beside a GPU set, or another numeric mode than this image's).
PACK returns the new Array (or `out`).

The operation codes belong to this door alone: no existing dispatch chain reads them.
"""
from std.math import sqrt
from std.memory import bitcast, unsafe_memcpy
from std.python import Python, PythonObject
from std.python._cpython import PyObjectPtr, GILReleased
from std.python.bindings import ExceptionType, raise_python_exception
from bindings.native_error_class import error_without_class
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.native_loaded_module_door import native_loaded_module
from bindings.native_buffer_owner_pack import native_storage_allocate
from bindings.py_balanced import py_call, py_type, py_setattr
from bindings.py_attr import py_attr
from bindings.tensor_view import TensorView, base_format, shape_text
from bindings.admitted_input_unpack import (
    AdmittedBuf, AdmittedTypedPin, admit_view, admitted_typed_c, admitted_typed_output, admitted_unfilled,
    admitted_shape_tuple,
)
from bindings.admitted_input_run import admitted_view_kind
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from providers.python.function_device_boundary_door import function_device_admit
from providers.python.estimator_binding_pyapi_door import estimator_binding_device, _selected_mode
from x_fft.fft_plan import (
    FFT_OP_TRANSFORM, FFT_OP_SHIFT, FFT_OP_FREQ, FFT_OP_SHT_FORWARD, FFT_OP_SHT_INVERSE, FFT_MAX_N,
    FFT_OP_VSHT_FORWARD, FFT_OP_VSHT_INVERSE,
)
from x_fft.sht_plan import (
    sht_table, vsht_table, SHT_GRID_EQUIANGULAR, SHT_GRID_LEGENDRE_GAUSS, SHT_GRID_LOBATTO, SHT_NORM_ORTHO, SHT_NORM_FOUR_PI,
    SHT_NORM_SCHMIDT,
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
comptime FFT_DOOR_VSHT_INIT = 21  # lane ref-gaps-2: RealVectorSHT / InverseRealVectorSHT
comptime FFT_DOOR_VSHT_APPLY = 22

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


#: This image's numeric mode, as `_selected_mode` names it (a call in this mode, not "cpu" beside a GPU set, runs
#: here; lane fft-2).
comptime _OWN_MODE = "identical" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "fast"

# What an input may be (lane fft-2): the real-input transforms take real arrays only, the complex transforms take
# complex or real (promoted), the inverse spherical transform takes complex only, the shifts take either.
comptime _WANT_REAL = 0
comptime _WANT_COMPLEX = 1
comptime _WANT_COMPLEX_ONLY = 2
comptime _WANT_ANY = 3


# ---------------------------------------------------------------- buffers


struct _Input(Movable):
    """The admitted input: its C-order float32 words, its LOGICAL shape (a complex input without its pair axis)
    and whether the words are real (`real`) or (re, im) pairs."""
    var buf: AdmittedBuf
    var dims: List[Int]
    var real: Bool

    def __init__(out self, var buf: AdmittedBuf, var dims: List[Int], real: Bool):
        self.buf = buf^
        self.dims = dims^
        self.real = real


def _dtype_text(v: TensorView) -> String:
    if v.is_array:
        return "'" + v.dtype + "'"
    return "'" + v.fmt + "' (item size " + String(v.itemsize) + ")"


def _complex_kind(v: TensorView) raises -> Int:
    """8 for complex64 (interleaved float32 pairs), 16 for complex128, 0 for any other buffer; a complex type
    with no float32 form (long double) is refused."""
    if v.is_array:
        return 8 if v.dtype == "<c8" else 0
    var code = base_format(v.fmt)
    if code == "Zf" and v.itemsize == 8:
        return 8
    if code == "Zd" and v.itemsize == 16:
        return 16
    if code.startswith("Z"):
        raise Error("TypeError: mojolearn.fft: a complex input of buffer format '" + v.fmt
                    + "' is not supported; use complex64 or complex128")
    return 0


def _pair_view(v: TensorView, kind: Int) -> TensorView:
    """The complex view `v` as the real view of its parts: float32 (complex64) or float64 (complex128) with a
    trailing axis of 2, the same bytes."""
    var part = kind // 2
    var p = v.copy()
    p.itemsize = part
    p.fmt = String("f") if part == 4 else String("d")
    if p.is_array:
        p.dtype = String("<f4") if part == 4 else String("<f8")
    p.shape.append(2)
    if p.has_strides:
        p.strides.append(part)
    var expect = part
    var contig = True
    for k in range(len(p.shape) - 1, -1, -1):  # driver-loop: over the view's axes (its rank)
        if p.has_strides and p.shape[k] != 1 and p.strides[k] != expect:
            contig = False
        expect *= p.shape[k]
    p.c_contig = contig
    return p^


def _admit_input(source: PythonObject, want: Int, pairs: Bool, fname: String, context: PythonObject) raises -> _Input:
    var hold = AdmittedTypedPin()
    var view = admit_view(source, "a", context, hold)
    var kind = _complex_kind(view)
    if len(view.shape) < 1:
        raise Error("ValueError: mojolearn.fft." + fname + ": a must have at least one axis")
    for i in range(len(view.shape)):  # driver-loop: over the array's axes
        if view.shape[i] < 1:
            raise Error("ValueError: mojolearn.fft." + fname + ": a has no elements, shape " + shape_text(view.shape))
    if kind != 0:
        if want == _WANT_REAL:
            raise Error("TypeError: mojolearn.fft." + fname + ": a is complex (" + _dtype_text(view)
                        + "); this transform takes real input (numpy refuses it too); pass the real part")
        var dims = view.shape.copy()
        var pv = _pair_view(view, kind)
        # complex64, C-contiguous: the same words, borrowed; otherwise one native conversion to float32 pairs
        var cbuf = admitted_typed_c(pv, hold^, "<f4", "a", context)
        return _Input(cbuf^, dims^, False)
    _ = admitted_view_kind(view, "a")  # a numeric buffer, refused in words otherwise
    var shape = view.shape.copy()
    if pairs and want != _WANT_REAL:
        if len(shape) < 2 or shape[len(shape) - 1] != 2:
            raise Error("ValueError: mojolearn.fft." + fname + ": with pairs=True a complex input is a real array "
                        + "whose last axis holds the (real, imaginary) pair, shape (..., 2); got shape "
                        + shape_text(shape))
        var dims = List[Int]()
        for i in range(len(shape) - 1):  # driver-loop: over the array's axes
            dims.append(shape[i])
        var pbuf = admitted_typed_c(view, hold^, "<f4", "a", context)
        return _Input(pbuf^, dims^, False)
    if want == _WANT_COMPLEX_ONLY:
        raise Error("TypeError: mojolearn.fft." + fname + ": a is real (" + _dtype_text(view)
                    + "); this transform takes complex coefficients (complex64), or float32 (re, im) pairs with "
                    + "pairs=True")
    # a real input: float32 as it is, any other numeric dtype converted once (its float32 result is stated in
    # the public docstrings)
    var rbuf = admitted_typed_c(view, hold^, "<f4", "a", context)
    return _Input(rbuf^, shape^, True)


def _same_shape(a: List[Int], b: List[Int]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # driver-loop: over the output's axes
        if a[i] != b[i]:
            return False
    return True


struct _Output(Movable):
    """The destination words (`buf`) and the object the call returns (`result`)."""
    var buf: AdmittedBuf
    var result: PythonObject

    def __init__(out self, var buf: AdmittedBuf, result: PythonObject):
        self.buf = buf^
        self.result = result


def _complex_array(words: PythonObject, shape: List[Int], context: PythonObject) raises -> PythonObject:
    """A mojolearn Array of dtype '<c8' and the LOGICAL `shape` over the float32 pair Array `words` (the same
    memory, `words` kept alive as its base): the complex64 result `numpy.asarray` reads without a copy."""
    var view = native_storage_allocate(context["array_class"])
    var count = 1
    for i in range(len(shape)):  # driver-loop: over the result's axes
        count *= shape[i]
    var strides = List[Int](length=len(shape), fill=0)
    var step = 8
    for axis in range(len(shape) - 1, -1, -1):  # driver-loop: over the result's axes
        strides[axis] = step
        step *= shape[axis]
    py_setattr(view, "_store", py_attr(words, "_store"))
    py_setattr(view, "_base", words)
    py_setattr(view, "_pin", py_attr(words, "_pin"))
    # one element per item, the complex64 bytes (bindings/array_native_door.mojo "COMPLEX64 RESULTS"; lane fft-3)
    py_setattr(view, "_mv", py_call(py_call(py_attr(words, "_mv").cast, PythonObject("B")).cast, PythonObject("d")))
    py_setattr(view, "_addr", py_attr(words, "_addr"))
    py_setattr(view, "_readonly", PythonObject(False))
    py_setattr(view, "shape", admitted_shape_tuple(shape))
    py_setattr(view, "strides", admitted_shape_tuple(strides))
    py_setattr(view, "dtype", PythonObject("<c8"))
    py_setattr(view, "ndim", PythonObject(len(shape)))
    py_setattr(view, "size", PythonObject(count))
    py_setattr(view, "itemsize", PythonObject(8))
    py_setattr(view, "nbytes", PythonObject(8 * count))
    py_setattr(view, "order", PythonObject("C"))
    return view


def _output(target: PythonObject, shape: List[Int], complex: Bool, pairs: Bool, fname: String,
            context: PythonObject) raises -> _Output:
    """The destination of a result of LOGICAL `shape`: `out` admitted (a writable C-contiguous complex64 buffer of
    `shape` for a complex result, float32 of `shape` (+ the pair axis with `pairs`) otherwise), or a new float32
    Array the kernels fill, returned as a '<c8' Array for a complex result without `pairs`."""
    var words = shape.copy()
    if complex:
        words.append(2)
    if target is None:
        var buf = admitted_unfilled(words, "<f4", context)
        if complex and not pairs:
            var made = _complex_array(buf.keep, shape, context)
            return _Output(buf^, made)
        var keep = buf.keep
        return _Output(buf^, keep)
    var hold = AdmittedTypedPin()
    var view = admit_view(target, "out", context, hold)
    var kind = _complex_kind(view)
    if view.readonly or not view.c_contig:
        raise Error("ValueError: mojolearn.fft." + fname + ": out must be a writable C-contiguous buffer")
    if complex and not pairs:
        if kind != 8:
            raise Error("TypeError: mojolearn.fft." + fname + ": out has buffer format " + _dtype_text(view)
                        + "; a complex result is written to a complex64 array")
        if not _same_shape(view.shape, shape):
            raise Error("ValueError: mojolearn.fft." + fname + ": out has shape " + shape_text(view.shape)
                        + ", the result has shape " + shape_text(shape))
        var cbuf = admitted_typed_output(view, hold^)
        return _Output(cbuf^, target)
    if kind != 0 or base_format(view.fmt) != "f" or view.itemsize != 4:
        if not (view.is_array and view.dtype == "<f4"):
            raise Error("TypeError: mojolearn.fft." + fname + ": out has buffer format " + _dtype_text(view)
                        + "; it must be float32")
    if not _same_shape(view.shape, words):
        raise Error("ValueError: mojolearn.fft." + fname + ": out has shape " + shape_text(view.shape)
                    + ", the result has shape " + shape_text(words))
    var fbuf = admitted_typed_output(view, hold^)
    return _Output(fbuf^, target)


def _pairs(value: PythonObject) raises -> Bool:
    var b = _b()
    if py_type(value) is not b.bool:
        raise Error("TypeError: mojolearn.fft: pairs must be True or False")
    return Bool(py=value)


# ---------------------------------------------------------------- the job (UNPACK's product, RUN's input)


struct FftJob(Movable):
    """One public call between UNPACK and PACK: the program words RUN reads (none for a call with no work), where
    RUN runs (`run_here`, else `image`'s `x_fft_run`), the buffers kept alive across RUN and the object returned.
    `sht_object` is a spherical transform object just made for this image (the GPU binding gives it a lease)."""
    var words: List[Int64]
    var run_here: Bool
    var image: PythonObject
    var result: PythonObject
    var input: Optional[_Input]
    var output: Optional[_Output]
    var pin: AdmittedTypedPin
    var sht_object: PythonObject

    def __init__(out self):
        self.words = List[Int64]()
        self.run_here = True
        self.image = PythonObject(None)
        self.result = PythonObject(None)
        self.input = None
        self.output = None
        self.pin = AdmittedTypedPin()
        self.sht_object = PythonObject(None)

    def words_addr(self) -> Int:
        return Int(self.words.unsafe_ptr())


struct _Route(Movable):
    var here: Bool
    var image: PythonObject

    def __init__(out self, here: Bool, image: PythonObject):
        self.here = here
        self.image = image


def _route(device_word: PythonObject, fname: String, context: PythonObject) raises -> _Route:
    """UNPACK of `device`, once per call: this image (no Python call) when the call's device is the installation's
    and its numeric mode is this image's; else the compiled image that runs it (the CPU identical image beside a
    GPU set for an explicit device="cpu", or the image of the other numeric mode)."""
    var b = _b()
    var device = function_device_admit(device_word, "mojolearn.fft." + fname, True, True, context, b)
    if not device.host_beside and _selected_mode(b, PythonObject(None), context) == _OWN_MODE:
        return _Route(True, PythonObject(None))
    return _Route(False, estimator_binding_device(device, PythonObject(None), _FFT_BINDING, context))


def x_fft_run_elsewhere(job: FftJob) raises:
    """RUN in another image: its typed entry over the program words (it releases the GIL)."""
    _ = py_call(py_attr(job.image, "x_fft_run"), PythonObject(job.words_addr()), PythonObject(len(job.words)))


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


def _job(var words: List[Int64], route: _Route, var input: Optional[_Input], var output: _Output,
         in_addr: Int) -> FftJob:
    var job = FftJob()
    words[1] = Int64(in_addr)
    words[2] = Int64(output.buf.addr)
    job.words = words^
    job.run_here = route.here
    job.image = route.image
    job.result = output.result
    job.output = Optional[_Output](output^)
    job.input = input^
    return job^


def _transform(var prog: _Program, var input: _Input, target: PythonObject, out_complex: Bool, pairs: Bool, fname: String,
               route: _Route, context: PythonObject) raises -> FftJob:
    var output = _output(target, prog.dims, out_complex, pairs, fname,context)
    var addr = input.buf.addr
    var words = List[Int64]()
    swap(words, prog.words)  # the aggregate stays whole (AGENTS.md part 6)
    return _job(words^, route, Optional[_Input](input^), output^, addr)


def _one_axis(op: Int, args: PythonObject, context: PythonObject) raises -> FftJob:
    """fft, ifft, rfft, irfft, hfft, ihfft: args = (a, n, axis, norm, out, device, pairs)."""
    var fname =_op_name(op)
    if len(args) != 7:
        raise Error("TypeError: mojolearn.fft." + fname + " takes (a, n, axis, norm, out, device, pairs)")
    var real_in = op == FFT_DOOR_RFFT or op == FFT_DOOR_IHFFT
    var real_out = op == FFT_DOOR_IRFFT or op == FFT_DOOR_HFFT
    var norm = _norm(args[3])
    var pairs = _pairs(args[6])
    var route = _route(args[5], fname,context)
    var input = _admit_input(args[0], _WANT_REAL if real_in else _WANT_COMPLEX, pairs, fname,context)
    var axis = _axis(args[2], len(input.dims))
    var length = input.dims[axis]
    var n: Int
    if args[1] is None:
        n = 2 * (length - 1) if real_out else length
    else:
        n = _index(args[1], "n")
    n = _points(n)
    var prog = _Program(input.real, real_out, op == FFT_DOOR_HFFT, op == FFT_DOOR_IHFFT, input.dims)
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
    return _transform(prog^, input^, args[4], not real_out, pairs, fname,route, context)


def _many_axes(op: Int, args: PythonObject, context: PythonObject) raises -> FftJob:
    """fftn, ifftn, rfftn, irfftn and the 2-D forms: args = (a, s, axes, norm, out, device, pairs); numpy's
    `_cook_nd_args` for s and axes, and its pass order (fftn / ifftn: the axes last to first; rfftn: rfft on the
    last axis, then fft on the others last to first; irfftn: ifft on all but the last axis first to last, then
    irfft on the last)."""
    var fname =_op_name(op)
    if len(args) != 7:
        raise Error("TypeError: mojolearn.fft." + fname + " takes (a, s, axes, norm, out, device, pairs)")
    var real_in = op == FFT_DOOR_RFFTN or op == FFT_DOOR_RFFT2
    var real_out = op == FFT_DOOR_IRFFTN or op == FFT_DOOR_IRFFT2
    var inverse = op == FFT_DOOR_IFFTN or op == FFT_DOOR_IFFT2
    var norm = _norm(args[3])
    var pairs = _pairs(args[6])
    var route = _route(args[5], fname,context)
    var input = _admit_input(args[0], _WANT_REAL if real_in else _WANT_COMPLEX, pairs, fname,context)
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
                raise Error("ValueError: mojolearn.fft." + fname + ": s has " + String(len(s))
                            + " entries for an array of dimension " + String(rank))
            for i in range(len(s)):  # driver-loop: over the transformed axes
                axes.append(rank - len(s) + i)
    if len(s) != len(axes):
        raise Error("ValueError: Shape and axes have different lengths.")
    var k = len(axes)
    if (real_in or real_out) and k == 0:
        raise Error("ValueError: mojolearn.fft." + fname + ": axes must name at least one axis")
    if real_out and shapeless:
        s[k - 1] = (input.dims[axes[k - 1]] - 1) * 2
    for i in range(k):  # driver-loop: over the transformed axes
        if s[i] == -1:
            s[i] = input.dims[axes[i]]
        s[i] = _points(s[i])
    var prog = _Program(input.real, real_out, False, False, input.dims)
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
    return _transform(prog^, input^, args[4], not real_out, pairs, fname,route, context)


def _freq(op: Int, args: PythonObject, context: PythonObject) raises -> FftJob:
    """fftfreq(n, d, device) and rfftfreq(n, d, device): `fft_freq_point` on the call's image."""
    var fname =_op_name(op)
    if len(args) != 3:
        raise Error("TypeError: mojolearn.fft." + fname + " takes (n, d, device)")
    var route = _route(args[2], fname,context)
    var n = _index(args[0], "n")
    if n < 1 or n > FFT_MAX_N:
        raise Error("ValueError: mojolearn.fft." + fname + ": n must be a positive integer up to 2**30, got "
                    + String(n))
    var b = _b()
    var d = Float64(py=py_call(b.float, args[1]))
    if d == Float64(0):
        raise Error("ZeroDivisionError: mojolearn.fft." + fname + ": d must not be zero")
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
    var output = _output(PythonObject(None), [count], False, False, fname,context)
    return _job(words^, route, Optional[_Input](None), output^, 0)


def _shift(op: Int, args: PythonObject, context: PythonObject) raises -> FftJob:
    """fftshift(x, axes, device) and ifftshift(x, axes, device) on an array of any rank: a complex input moves
    whole (re, im) pairs and returns complex; a real one returns float32."""
    var fname =_op_name(op)
    if len(args) != 3:
        raise Error("TypeError: mojolearn.fft." + fname + " takes (x, axes, device)")
    var route = _route(args[2], fname,context)
    var input = _admit_input(args[0], _WANT_ANY, False, fname,context)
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
    # the kernel rolls float32 words: a complex input is its pairs, a last axis of 2 that is never shifted
    var wrank = rank if input.real else rank + 1
    var words = List[Int64]()
    words.append(Int64(FFT_OP_SHIFT))
    words.append(0)
    words.append(0)
    words.append(Int64(wrank))
    for i in range(rank):  # driver-loop: over the array's axes
        words.append(Int64(input.dims[i]))
    if not input.real:
        words.append(2)
    for i in range(rank):  # driver-loop: over the array's axes
        words.append(Int64(shifts[i]))
    if not input.real:
        words.append(0)
    var output = _output(PythonObject(None), input.dims, not input.real, False, fname,context)
    var addr = input.buf.addr
    return _job(words^, route, Optional[_Input](input^), output^, addr)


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
            return SHT_GRID_LOBATTO
    raise Error("ValueError: Unknown quadrature mode " + String(py_call(b.repr, value))
                + "; grid must be 'equiangular', 'legendre-gauss' or 'lobatto'")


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


def _sht_init(args: PythonObject, context: PythonObject, vector: Bool = False) raises -> FftJob:
    """RealSHT / InverseRealSHT construction: args = (self, nlat, nlon, lmax, mmax, grid, norm, csphase, inverse,
    device).
    The table is made here, once per object (x_fft/sht_plan.mojo), and held on the object with the resolved sizes.
    When the object's calls run in this image, the job names the object (`sht_object`): the GPU binding gives it
    a lease, so the table is uploaded once and kept on the device for the object's life (lane fft-2)."""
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
    var grid = _sht_grid(args[5])
    # torch_harmonics' defaults (torch_harmonics/sht.py:92,97,103,111 and :197-215): `lmax or nlat`, but
    # `lmax or nlat - 1` on the Lobatto grid (its quadrature is exact to degree 2 * nlat - 3); `mmax or nlon // 2 + 1`.
    # 0 takes the default, as `or` does there.
    var lmax = 0 if args[3] is None else _index(args[3], "lmax")
    var mmax = 0 if args[4] is None else _index(args[4], "mmax")
    if lmax == 0:
        lmax = nlat - 1 if grid == SHT_GRID_LOBATTO else nlat
    if mmax == 0:
        mmax = nlon // 2 + 1
    if lmax < 1:
        raise Error("ValueError: mojolearn.fft: lmax must be positive, got " + String(lmax))
    if mmax < 1 or mmax > nlon // 2 + 1:
        raise Error("ValueError: mojolearn.fft: mmax must be between 1 and nlon // 2 + 1 = " + String(nlon // 2 + 1)
                    + ", got " + String(mmax))
    var norm = _sht_norm(args[6])
    if py_type(args[7]) is not b.bool:
        raise Error("TypeError: mojolearn.fft: csphase must be True or False")
    var csphase = Bool(py=args[7])
    var inverse = Bool(py=args[8])
    # the device word is admitted here (refused in the shared words before any table is made) and again per call
    var name = String("InverseRealSHT") if inverse else String("RealSHT")
    if vector:
        name = String("InverseRealVectorSHT") if inverse else String("RealVectorSHT")
    var route = _route(args[9], name, context)
    if (grid == SHT_GRID_EQUIANGULAR or grid == SHT_GRID_LOBATTO) and nlat < 2:
        raise Error("ValueError: mojolearn.fft: an equiangular or Lobatto grid needs at least 2 latitudes")
    var planes = 2 if vector else 1
    if planes * mmax * lmax * nlat > FFT_MAX_N:
        raise Error("ValueError: mojolearn.fft: the transform's table of mmax x lmax x nlat words is above 2**30")
    var words = List[Float32]()
    with GILReleased(Python()):
        if vector:
            # lane ref-gaps-2: the vector table (dP/dtheta and m P / sin theta, x_fft/sht_plan.mojo `vsht_table`)
            words = vsht_table(nlat, lmax, mmax, grid, norm, csphase, inverse)
        else:
            words = sht_table(nlat, lmax, mmax, grid, norm, csphase, inverse)
    var tshape = List[Int]()
    if vector:
        tshape.append(2)
    tshape.append(mmax)
    tshape.append(lmax)
    tshape.append(nlat)
    var table = admitted_unfilled(tshape, "<f4", context)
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
    if vector:
        # the vector plan carries an eighth item, True: a vector call refuses a scalar plan (lane ref-gaps-2)
        py_setattr(obj, "_sht_plan", Python.tuple(PythonObject(nlat), PythonObject(nlon), PythonObject(lmax),
                                                  PythonObject(mmax), PythonObject(inverse), table.keep, args[9],
                                                  PythonObject(True)))
    else:
        py_setattr(obj, "_sht_plan", Python.tuple(PythonObject(nlat), PythonObject(nlon), PythonObject(lmax),
                                                  PythonObject(mmax), PythonObject(inverse), table.keep, args[9]))
    py_setattr(obj, "_sht_resident", PythonObject(None))
    py_setattr(obj, "device", args[9])
    var job = FftJob()
    if route.here:
        job.sht_object = obj
    return job^


def x_fft_sht_attach(job: FftJob, owner: PythonObject, lease: Int) raises:
    """The GPU binding's lease of a new spherical transform object (`owner` frees it): kept on the object with
    this image's numeric mode word, which a call compares before naming the lease."""
    py_setattr(job.sht_object, "_sht_resident", Python.tuple(owner, PythonObject(lease),
                                                             PythonObject(Int(GLOBAL_NUMERIC_MODE))))


def _sht_apply(args: PythonObject, context: PythonObject, vector: Bool = False) raises -> FftJob:
    """A RealSHT (fields -> coefficients) or InverseRealSHT (coefficients -> fields) call: args = (self, x, pairs);
    the device is the object's. With `vector` (lane ref-gaps-2) a RealVectorSHT / InverseRealVectorSHT call: the
    axis before the last two holds the two components ((theta, phi) fields, or (spheroidal, toroidal)
    coefficients)."""
    if len(args) != 3:
        raise Error("TypeError: mojolearn.fft spherical transform call takes (x, pairs)")
    var plan = py_attr(args[0], "_sht_plan")
    if vector and len(plan) != 8:
        raise Error("TypeError: mojolearn.fft: a vector transform call needs a vector transform object")
    var nlat = Int(py=plan[0])
    var nlon = Int(py=plan[1])
    var lmax = Int(py=plan[2])
    var mmax = Int(py=plan[3])
    var inverse = Bool(py=plan[4])
    var fname =String("InverseRealSHT") if inverse else String("RealSHT")
    if vector:
        fname = String("InverseRealVectorSHT") if inverse else String("RealVectorSHT")
    var pairs = _pairs(args[2])
    var route = _route(plan[6], fname,context)
    var input = _admit_input(args[1], _WANT_COMPLEX_ONLY if inverse else _WANT_REAL, pairs, fname,context)
    var rank = len(input.dims)
    var tail0 = lmax if inverse else nlat
    var tail1 = mmax if inverse else nlon
    var lead = 3 if vector else 2
    if vector and (rank < 3 or input.dims[rank - 3] != 2):
        # torch-harmonics: "Expected tensor with at least 3 dimensions"; the component axis holds 2
        raise Error("ValueError: mojolearn.fft." + fname + ": the input's last axes must be (2, " + String(tail0) + ", "
                    + String(tail1) + "), got shape " + shape_text(input.dims)
                    + (" (complex values)" if inverse else ""))
    if rank < 2 or input.dims[rank - 2] != tail0 or input.dims[rank - 1] != tail1:
        raise Error("ValueError: mojolearn.fft." + fname + ": the input's last axes must be (" + String(tail0) + ", "
                    + String(tail1) + "), got shape " + shape_text(input.dims)
                    + (" (complex values)" if inverse else ""))
    var batch = 1
    var shape = List[Int]()
    for i in range(rank - lead):  # driver-loop: over the leading (batch) axes
        batch *= input.dims[i]
        shape.append(input.dims[i])
    if vector:
        shape.append(2)
    if inverse:
        shape.append(nlat)
        shape.append(nlon)
    else:
        shape.append(lmax)
        shape.append(mmax)
    var scale = Float32(1)
    if not inverse:
        # torch-harmonics' 2 pi rfft(norm="forward"): one factor 2 pi / nlon, formed in float64 and rounded once
        scale = Float32(Float64(6.283185307179586) / Float64(nlon))
    # the object's kept device copy, named only in the image and numeric mode that took the lease
    var lease = 0
    var resident = py_attr(args[0], "_sht_resident")
    if route.here and resident is not None and Int(py=resident[2]) == Int(GLOBAL_NUMERIC_MODE):
        lease = Int(py=resident[1])
    var output = _output(PythonObject(None), shape, not inverse, pairs, fname,context)
    var table_hold = AdmittedTypedPin()
    var table_view = admit_view(plan[5], "table", context, table_hold)
    var words = List[Int64]()
    if vector:
        words.append(Int64(FFT_OP_VSHT_INVERSE if inverse else FFT_OP_VSHT_FORWARD))
    else:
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
    words.append(Int64(lease))
    var addr = input.buf.addr
    var job = _job(words^, route, Optional[_Input](input^), output^, addr)
    job.pin = table_hold^
    return job^


# ---------------------------------------------------------------- the entry's two halves


def x_fft_prepare(call: PythonObject) raises -> FftJob:
    """UNPACK of `x_fft_call(op, args, context)`: the job of one public call."""
    if len(call) != 3:
        raise Error("TypeError: x_fft_call takes (op, args, context)")
    var op = Int(py=call[0])
    var args = call[1]
    var context = call[2]
    # NumPy's types (ndarray, its scalars) join the shared context's admission tuples on the first call after NumPy
    # is loaded; every later call is one native dict probe. Without it the NumPy-free context's `native_value_types`
    # refused every ndarray input ("Sequential requires native input types"; L40S smoke of 1a2b017793, every
    # fn-fft lane). The same call x_image_operation makes (bindings/x_image_door.mojo).
    classical_connect_numpy(context)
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
    # lane ref-gaps-2: the vector transforms, after every older operation
    if op == FFT_DOOR_VSHT_INIT:
        return _sht_init(args, context, True)
    if op == FFT_DOOR_VSHT_APPLY:
        return _sht_apply(args, context, True)
    raise Error("RuntimeError: mojolearn.fft: unknown operation " + String(op))


def x_fft_finish(var job: FftJob) -> PythonObject:
    """PACK: the call's result; the buffers RUN read are released here, after it."""
    var result = job.result
    _ = job^
    return result


def x_fft_python_error(error: Error) -> PyObjectPtr:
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
