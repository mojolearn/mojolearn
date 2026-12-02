# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The door of `mojolearn.signal` (lane nf-signal, 2026-12-01): ONE native call per public function, scipy.signal's
names, parameters, defaults and refusal words.

`x_signal_call(op, args, context)` is the C entry of both signal bindings (`_mojolearn_x_signal`,
`_mojolearn_x_signal_host`, each `x_signal_c` there); python/mojolearn/signal.py connects the selected tier's entry
once, at import, and every public function is one call of it with an operation code (`SIG_DOOR_*` below, the Python
module's literals) and its arguments as given. The entry is `x_signal_prepare` (UNPACK, this file), RUN, then
`x_signal_finish` (PACK, this file):

UNPACK (this file, the only place a Python object is read): the argument words, the buffers (the signal as float32
words, converted once natively when it is another dtype; coefficients as float64), the `device` word and from it the
image that runs the work. The DESIGNS (get_window, firwin, butter, cheby1, cheby2, lfilter_zi, sosfilt_zi) are
SIG_OP_DESIGN programs RUN on the call's column (signal/design_words.mojo's float64 word units: the host cores or the
device; lane gpu-owed-2, 2026-12-02). The coefficient tables of the filters (a / a0, the filtfilt initial states,
resample_poly's FIR, the spectral windows) are made here by the host column's same units (signal/design.mojo), the
same words for every device, and rounded ONCE to float32 where a kernel reads them. The programs are Int64 words
(signal/sig_plan.mojo).
RUN is typed Mojo only, the GIL released: in this image when the call's device and numeric mode select it, else
through the selected image's `x_signal_run(words, count)`.
PACK returns the new Array, the (y, zf) tuple, or the design.

The operation codes belong to this door alone: no existing dispatch chain reads them.
"""
from std.python import Python, PythonObject
from std.python._cpython import PyObjectPtr
from std.python.bindings import ExceptionType, raise_python_exception
from bindings.native_error_class import error_without_class
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_call, py_type, py_setitem, py_setattr, py_item, py_contains
from bindings.py_attr import py_attr
from bindings.tensor_view import shape_text
from bindings.admitted_input_unpack import AdmittedBuf, admit_typed, admitted_unfilled, admitted_zeros
from core.hostptr import f64_ptr
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from providers.python.function_device_boundary_door import function_device_admit
from providers.python.estimator_binding_pyapi_door import estimator_binding_device, _selected_mode
from std.memory import bitcast
from signal.sig_math import C64, m64, sqrt64
from bindings.x_fft_door import _complex_array, _admit_input, _WANT_COMPLEX_ONLY
from signal.wavelets import WaveletFilters, wavelet_order, dwt_max_level, CwtTables, cwt_kind, cwt_taps
from signal.sig_body import (
    SIG_EXT_ZERO, SIG_EXT_CONSTANT, SIG_EXT_SYMMETRIC, SIG_EXT_REFLECT, SIG_EXT_PERIODIC, SIG_EXT_ANTISYMMETRIC,
    PAD_NONE, PAD_ODD, PAD_EVEN, PAD_CONSTANT, PAD_ZEROS, SIG_DETREND_NONE, SIG_DETREND_CONSTANT, SIG_DETREND_LINEAR,
)
from signal.sig_plan import (
    SIG_WORDS, SIG_OP_FIR, SIG_OP_IIR, SIG_OP_SOS, SIG_OP_FILTFILT, SIG_OP_SOSFILTFILT, SIG_OP_UPFIRDN, SIG_OP_WELCH,
    SIG_OP_STFT, SIG_OP_CSD, SIG_OP_ISTFT, SIG_OP_DWT, SIG_OP_IDWT, SIG_OP_CWT, SIG_OP_CUSUM, SIG_OP_PELT, SIG_OP_BOCPD,
    SIG_STFT_COMPLEX, SIG_STFT_PSD, SIG_OP_DESIGN, DS_WINDOW, DS_FIRWIN, DS_IIR, DS_LFILTER_ZI, DS_SOSFILT_ZI,
)
from signal.windows import (
    WinSpec, window_code, window_params_required, window_params_allowed, WIN_NOT_BUILT, WIN_KAISER,
    WIN_EXPONENTIAL, WIN_BOXCAR,
)
from signal.design import (
    window_values, window_check, firwin_design, firwin_edges, kaiser_atten, kaiser_beta, iir_check, normalize_ba,
    lfilter_zi_design, lfilter_zi_states, sosfilt_zi_design, design_error, FT_BUTTER, FT_CHEBY1, FT_CHEBY2,
    BT_LOWPASS, BT_HIGHPASS, BT_BANDPASS, BT_BANDSTOP,
)
from signal.design_words import IIR_ZPK, IIR_BA, IIR_SOS, iir_out_words
from core.d64_words import dv

# The operation codes python/mojolearn/signal.py passes (literals there, in this order).
comptime SIG_DOOR_LFILTER = 1
comptime SIG_DOOR_SOSFILT = 2
comptime SIG_DOOR_FILTFILT = 3
comptime SIG_DOOR_SOSFILTFILT = 4
comptime SIG_DOOR_UPFIRDN = 5
comptime SIG_DOOR_RESAMPLE_POLY = 6
comptime SIG_DOOR_GET_WINDOW = 7
comptime SIG_DOOR_FIRWIN = 8
comptime SIG_DOOR_IIRFILTER = 9
comptime SIG_DOOR_LFILTER_ZI = 10
comptime SIG_DOOR_SOSFILT_ZI = 11
comptime SIG_DOOR_WELCH = 12
comptime SIG_DOOR_PERIODOGRAM = 13
comptime SIG_DOOR_STFT = 14
comptime SIG_DOOR_ISTFT = 15
comptime SIG_DOOR_SPECTROGRAM = 16
comptime SIG_DOOR_CSD = 17
comptime SIG_DOOR_DWT = 18
comptime SIG_DOOR_IDWT = 19
comptime SIG_DOOR_WAVEDEC = 20
comptime SIG_DOOR_WAVEREC = 21
comptime SIG_DOOR_WP_DECOMPOSE = 22
comptime SIG_DOOR_WP_RECONSTRUCT = 23
comptime SIG_DOOR_CWT = 24
comptime SIG_DOOR_CUSUM = 25
comptime SIG_DOOR_PELT_FIT = 26
comptime SIG_DOOR_PELT_PREDICT = 27
comptime SIG_DOOR_BOCPD = 28
comptime SIG_DOOR_WP_LEVEL = 29
comptime SIG_DOOR_WP_MISSING = 30

#: The binding name the image of a call is selected under (python/mojolearn/signal.py connects it at import).
comptime _SIG_BINDING = "_mojolearn_x_signal"
#: This image's numeric mode, as `_selected_mode` names it.
comptime _OWN_MODE = "identical" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "fast"


def _b() raises -> PythonObject:
    return native_loaded_module("builtins")


# ---------------------------------------------------------------- argument words


def _index(value: PythonObject, what: String, fname: String) raises -> Int:
    """`operator.index(value)`, refused in words."""
    var b = _b()
    if py_type(value) is b.bool:
        raise Error("TypeError: mojolearn.signal." + fname + ": " + what + " must be an integer, not bool")
    try:
        return Int(py=py_call(native_loaded_module("operator").index, value))
    except:
        raise Error("TypeError: mojolearn.signal." + fname + ": " + what + " must be an integer, got "
                    + String(py_call(b.repr, value)))


def _float(value: PythonObject, what: String, fname: String) raises -> Float64:
    var b = _b()
    try:
        return Float64(py=py_call(b.float, value))
    except:
        raise Error("TypeError: mojolearn.signal." + fname + ": " + what + " must be a real number, got "
                    + String(py_call(b.repr, value)))


def _truth(value: PythonObject) raises -> Bool:
    return Bool(py=py_call(_b().bool, value))


def _text(value: PythonObject, what: String, fname: String) raises -> String:
    """A str argument, lower-cased (scipy lower-cases btype, output and ftype)."""
    var b = _b()
    if py_type(value) is not b.str:
        raise Error("TypeError: mojolearn.signal." + fname + ": " + what + " must be a string, got "
                    + String(py_call(b.repr, value)))
    return String(py=py_call(py_attr(value, "lower")))


def _floats(value: PythonObject, what: String, fname: String, context: PythonObject) raises -> List[Float64]:
    """A real scalar or a 1-D sequence or array of reals as float64 words (numpy.atleast_1d)."""
    var b = _b()
    var out = List[Float64]()
    var t = py_type(value)
    if t is b.bool:
        raise Error("TypeError: mojolearn.signal." + fname + ": " + what + " must be real numbers, not bool")
    if t is b.float or t is b.int:
        out.append(_float(value, what, fname))
        return out^
    if t is b.list or t is b.tuple:
        for i in range(len(value)):  # driver-loop: over the caller's few values (coefficients, frequencies)
            out.append(_float(value[i], what, fname))
        return out^
    var buf = admit_typed(value, "<f8", -1, what, context)
    if len(buf.shape) > 1:
        raise Error("ValueError: mojolearn.signal." + fname + ": " + what + " must be one-dimensional, got shape "
                    + shape_text(buf.shape))
    var count = 1
    for i in range(len(buf.shape)):  # driver-loop: over the shape words
        count *= buf.shape[i]
    var src = f64_ptr(buf.addr)
    for i in range(count):  # driver-loop: over the caller's coefficient words (a design table)
        out.append(src.unsafe_load(i))
    _ = buf^  # read above
    return out^


def _axis(value: PythonObject, rank: Int, fname: String) raises -> Int:
    var axis = _index(value, "axis", fname)
    var a = axis + rank if axis < 0 else axis
    if a < 0 or a >= rank:
        raise Error("ValueError: axis " + String(axis) + " is out of bounds for array of dimension " + String(rank))
    return a


def _f32(values: List[Float64]) -> List[Float32]:
    """float64 design words rounded once to float32 (what every kernel reads); at least one word."""
    var out = List[Float32]()
    for i in range(len(values)):  # driver-loop: over the table's words
        out.append(Float32(values[i]))
    if len(out) == 0:
        out.append(Float32(0))
    return out^


def _array64(values: List[Float64], shape: List[Int], context: PythonObject) raises -> PythonObject:
    """A new float64 Array of `shape` holding `values` (a design's result)."""
    var buf = admitted_unfilled(shape, "<f8", context)
    var dst = f64_ptr(buf.addr)
    for i in range(len(values)):  # driver-loop: over the design's words
        dst.unsafe_store(i, values[i])
    var keep = buf.keep
    _ = buf^
    return keep


# ---------------------------------------------------------------- the signal and its lines


struct _Signal(Movable):
    """The admitted signal: float32 C-order words, its shape, the filtered axis and the line geometry."""

    var buf: AdmittedBuf
    var dims: List[Int]
    var axis: Int
    var outer: Int
    var n: Int
    var inner: Int

    def __init__(out self, var buf: AdmittedBuf, axis: Int):
        self.dims = buf.shape.copy()
        self.buf = buf^
        self.axis = axis
        self.outer = 1
        for i in range(axis):  # driver-loop: over the axes before the filtered one
            self.outer *= self.dims[i]
        self.n = self.dims[axis]
        self.inner = 1
        for i in range(axis + 1, len(self.dims)):  # driver-loop: over the axes after the filtered one
            self.inner *= self.dims[i]

    def with_axis(self, length: Int) -> List[Int]:
        var s = self.dims.copy()
        s[self.axis] = length
        return s^


def _signal(value: PythonObject, axis_word: PythonObject, fname: String, context: PythonObject) raises -> _Signal:
    var buf = admit_typed(value, "<f4", -1, "x", context)
    var rank = len(buf.shape)
    if rank < 1:
        raise Error("ValueError: mojolearn.signal." + fname + ": x must have at least one axis")
    var axis = _axis(axis_word, rank, fname)
    return _Signal(buf^, axis)


def _state_in(value: PythonObject, shape: List[Int], fname: String, context: PythonObject) raises -> AdmittedBuf:
    """An initial-state array (`zi`) of exactly `shape`, as float32 words."""
    var buf = admit_typed(value, "<f4", -1, "zi", context)
    var same = len(buf.shape) == len(shape)
    if same:
        for i in range(len(shape)):  # driver-loop: over the shape words
            if buf.shape[i] != shape[i]:
                same = False
    if not same:
        raise Error("ValueError: mojolearn.signal." + fname + ": zi must have shape " + shape_text(shape)
                    + ", got " + shape_text(buf.shape))
    return buf^


# ---------------------------------------------------------------- the job (UNPACK's product, RUN's input)


struct SigJob(Movable):
    """One public call between UNPACK and PACK: the program words RUN reads (none for a design), where RUN runs,
    the buffers and tables kept alive across RUN, and the object returned."""

    var words: List[Int64]
    var run_here: Bool
    var image: PythonObject
    var result: PythonObject
    var x: Optional[AdmittedBuf]
    var zi: Optional[AdmittedBuf]
    var y: Optional[AdmittedBuf]
    var zf: Optional[AdmittedBuf]
    var tab_b: List[Float32]
    var tab_a: List[Float32]
    var tab_c: List[Float32]
    #: the arrays a multi-program job's later programs read or write (kept alive across RUN) and per-program tables
    var held: PythonObject
    var tabs: List[List[Float32]]
    #: PACK work after RUN: 0 none, 1 PELT's breakpoint list from the Int64 words at `post_addr`, 2 the result set
    #: as `data` on each object of `owners` (WaveletPacket.reconstruct with update=True), 3 a design's status word
    #: (and an IIR design's forms from `design_out`)
    var post: Int
    var post_addr: Int
    var owners: PythonObject
    #: a design's program (post 3, lane gpu-owed-2): its status word, its float64 input words, an IIR design's output
    #: words and form (-1: the result is the float64 Array made before RUN)
    var status: List[Int64]
    var design_in: List[Float64]
    var design_out: List[UInt64]
    var design_form: Int

    def __init__(out self):
        self.words = List[Int64]()
        self.run_here = True
        self.image = PythonObject(None)
        self.result = PythonObject(None)
        self.x = None
        self.zi = None
        self.y = None
        self.zf = None
        self.tab_b = List[Float32]()
        self.tab_a = List[Float32]()
        self.tab_c = List[Float32]()
        self.held = PythonObject(None)
        self.tabs = List[List[Float32]]()
        self.post = 0
        self.post_addr = 0
        self.owners = PythonObject(None)
        self.status = List[Int64]()
        self.design_in = List[Float64]()
        self.design_out = List[UInt64]()
        self.design_form = -1

    def words_addr(self) -> Int:
        return Int(self.words.unsafe_ptr())


struct _Route(Movable):
    var here: Bool
    var image: PythonObject

    def __init__(out self, here: Bool, image: PythonObject):
        self.here = here
        self.image = image


def _route(device_word: PythonObject, fname: String, context: PythonObject) raises -> _Route:
    """UNPACK of `device`, once per call: this image when the call's device is the installation's and its numeric
    mode is this image's; else the compiled image that runs it."""
    var b = _b()
    var device = function_device_admit(device_word, "mojolearn.signal." + fname, True, True, context, b)
    if not device.host_beside and _selected_mode(b, PythonObject(None), context) == _OWN_MODE:
        return _Route(True, PythonObject(None))
    return _Route(False, estimator_binding_device(device, PythonObject(None), _SIG_BINDING, context))


def x_signal_run_elsewhere(job: SigJob) raises:
    """RUN in another image: its typed entry over the program words (it releases the GIL)."""
    _ = py_call(py_attr(job.image, "x_signal_run"), PythonObject(job.words_addr()), PythonObject(len(job.words)))


# A job with no program (lane gpu-owed-2, 2026-12-02: since the designs became SIG_OP_DESIGN programs on the call's
# column, only the Pelt object's construction, which keeps its samples for `predict`).
def _design_job(route: _Route, result: PythonObject) -> SigJob:
    """A job with no program: the result made here."""
    var job = SigJob()
    job.run_here = route.here
    job.image = route.image
    job.result = result
    return job^


def _filter_job(op: Int, route: _Route, var sig: _Signal, n_out: Int, nc: Int, context: PythonObject) raises -> SigJob:
    """The job of a filter: the words with the signal, the output and the geometry; the caller sets the rest."""
    var shape = sig.with_axis(n_out)
    return _filter_job_shape(op, route, sig^, shape, n_out, nc, context)


def _filter_job_shape(op: Int, route: _Route, var sig: _Signal, out_shape: List[Int], n_out: Int, nc: Int,
                      context: PythonObject) raises -> SigJob:
    """`_filter_job` with the output's float32 shape given (stft's extra axes, a complex result's pair axis)."""
    var job = SigJob()
    job.run_here = route.here
    job.image = route.image
    var y = admitted_unfilled(out_shape, "<f4", context)
    job.result = y.keep
    job.words = List[Int64](length=SIG_WORDS, fill=Int64(0))
    job.words[0] = Int64(op)
    job.words[1] = Int64(sig.buf.addr)
    job.words[2] = Int64(y.addr)
    job.words[7] = Int64(sig.outer)
    job.words[8] = Int64(sig.inner)
    job.words[9] = Int64(sig.n)
    job.words[10] = Int64(n_out)
    job.words[11] = Int64(nc)
    job.y = Optional[AdmittedBuf](y^)
    var held = AdmittedBuf(PythonObject(None), 0, List[Int]())
    swap(held, sig.buf)  # the aggregate stays whole (AGENTS.md part 6)
    job.x = Optional[AdmittedBuf](held^)
    return job^


def _set_tables(mut job: SigJob, var tb: List[Float32], var ta: List[Float32], var tc: List[Float32]):
    """Move the coefficient tables into the job (their storage does not move with the list) and write their
    addresses: b, a (0 when empty), c (0 when empty)."""
    var has_a = len(ta) > 0
    var has_c = len(tc) > 0
    job.tab_b = tb^
    job.tab_a = ta^
    job.tab_c = tc^
    job.words[3] = Int64(Int(job.tab_b.unsafe_ptr()))
    job.words[4] = Int64(Int(job.tab_a.unsafe_ptr())) if has_a else Int64(0)
    job.words[16] = Int64(Int(job.tab_c.unsafe_ptr())) if has_c else Int64(0)


def _ba(b_word: PythonObject, a_word: PythonObject, fname: String, context: PythonObject,
        mut b: List[Float64], mut a: List[Float64], mut lb: Int, mut la: Int) raises:
    """lfilter's b and a: 1-D, b not empty, a[0] != 0; both divided by a[0] (float64) and padded with zeros to
    max(len(a), len(b)); `lb` and `la` receive the lengths as given."""
    var bv = _floats(b_word, "b", fname, context)
    var av = _floats(a_word, "a", fname, context)
    if len(bv) == 0 or len(av) == 0:
        raise Error("ValueError: mojolearn.signal." + fname + ": b and a must not be empty")
    if av[0] == Float64(0):
        raise Error("ValueError: BUG: filter coefficient a[0] == 0 not supported yet")
    lb = len(bv)
    la = len(av)
    normalize_ba(bv, av, b, a)


# ---------------------------------------------------------------- the filters


def _lfilter(args: PythonObject, context: PythonObject) raises -> SigJob:
    """lfilter(b, a, x, axis, zi, device): args = (b, a, x, axis, zi, device). a of one coefficient is the FIR
    form (one output word per thread), any longer a the DF2T recurrence (one line per thread)."""
    var fname = String("lfilter")
    if len(args) != 6:
        raise Error("TypeError: mojolearn.signal.lfilter takes (b, a, x, axis, zi, device)")
    var route = _route(args[5], fname, context)
    var b = List[Float64]()
    var a = List[Float64]()
    var lb = 0
    var la = 0
    _ba(args[0], args[1], fname, context, b, a, lb, la)
    var sig = _signal(args[2], args[3], fname, context)
    var fir = la == 1
    var nc = lb if fir else len(a)
    var states = nc - 1
    var zi_shape = sig.with_axis(states)
    var n = sig.n
    var job = _filter_job(SIG_OP_FIR if fir else SIG_OP_IIR, route, sig^, n, nc, context)
    var tb = List[Float32]()
    var ta = List[Float32]()
    for i in range(nc):  # driver-loop: over the coefficients
        tb.append(Float32(b[i]))
        if not fir:
            ta.append(Float32(a[i]))
    _set_tables(job, tb^, ta^, List[Float32]())
    if args[4] is not None:
        if states == 0:
            raise Error("ValueError: mojolearn.signal.lfilter: a filter of one coefficient has no state; pass "
                        + "zi=None")
        var zi = _state_in(args[4], zi_shape, fname, context)
        var zf = admitted_unfilled(zi_shape, "<f4", context)
        job.words[5] = Int64(zi.addr)
        job.words[6] = Int64(zf.addr)
        job.result = Python.tuple(job.result, zf.keep)
        job.zi = Optional[AdmittedBuf](zi^)
        job.zf = Optional[AdmittedBuf](zf^)
    return job^


def _sos(value: PythonObject, fname: String, context: PythonObject, mut nsec: Int) raises -> List[Float64]:
    """scipy's _validate_sos: an (n_sections, 6) array (a 1-D row of 6 is one section), sos[:, 3] all ones."""
    var buf = admit_typed(value, "<f8", -1, "sos", context)
    var rank = len(buf.shape)
    if rank == 1 and buf.shape[0] == 6:
        nsec = 1
    elif rank == 2 and buf.shape[1] == 6:
        nsec = buf.shape[0]
    else:
        raise Error("ValueError: sos array must be shape (n_sections, 6), got " + shape_text(buf.shape))
    var src = f64_ptr(buf.addr)
    var out = List[Float64]()
    for i in range(6 * nsec):  # driver-loop: over the sections' words (a design table)
        out.append(src.unsafe_load(i))
    _ = buf^  # read above
    if nsec < 1:
        raise Error("ValueError: sos array must have at least one section")
    for s in range(nsec):  # driver-loop: over the sections
        if out[6 * s + 3] != Float64(1):
            raise Error("ValueError: sos[:, 3] should be all ones")
    return out^


def _sosfilt(args: PythonObject, context: PythonObject) raises -> SigJob:
    """sosfilt(sos, x, axis, zi, device): args = (sos, x, axis, zi, device)."""
    var fname = String("sosfilt")
    if len(args) != 5:
        raise Error("TypeError: mojolearn.signal.sosfilt takes (sos, x, axis, zi, device)")
    var route = _route(args[4], fname, context)
    var nsec = 0
    var sos = _sos(args[0], fname, context, nsec)
    var sig = _signal(args[1], args[2], fname, context)
    var zi_shape = List[Int]()
    zi_shape.append(nsec)
    var per = sig.with_axis(2)
    for i in range(len(per)):  # driver-loop: over the shape words
        zi_shape.append(per[i])
    var n = sig.n
    var job = _filter_job(SIG_OP_SOS, route, sig^, n, nsec, context)
    _set_tables(job, _f32(sos), List[Float32](), List[Float32]())
    if args[3] is not None:
        var zi = _state_in(args[3], zi_shape, fname, context)
        var zf = admitted_unfilled(zi_shape, "<f4", context)
        job.words[5] = Int64(zi.addr)
        job.words[6] = Int64(zf.addr)
        job.result = Python.tuple(job.result, zf.keep)
        job.zi = Optional[AdmittedBuf](zi^)
        job.zf = Optional[AdmittedBuf](zf^)
    return job^


def _padtype(value: PythonObject) raises -> Int:
    if value is None:
        return PAD_NONE
    var b = _b()
    if py_type(value) is b.str:
        var s = String(py=value)
        if s == "odd":
            return PAD_ODD
        if s == "even":
            return PAD_EVEN
        if s == "constant":
            return PAD_CONSTANT
    raise Error("ValueError: Unknown value '" + String(py_call(b.str, value)) + "' given to padtype. padtype must "
                + "be 'even', 'odd', 'constant', or None.")


def _edge(padtype: Int, padlen: PythonObject, ntaps: Int, n: Int, fname: String) raises -> Int:
    """scipy's _validate_pad: no padding for padtype None, else padlen (default 3 ntaps), below the length."""
    if padtype == PAD_NONE:
        return 0
    var edge = 3 * ntaps
    if padlen is not None:
        edge = _index(padlen, "padlen", fname)
        if edge < 0:
            raise Error("ValueError: mojolearn.signal." + fname + ": padlen must be non-negative, got " + String(edge))
    if n <= edge:
        raise Error("ValueError: The length of the input vector x must be greater than padlen, which is "
                    + String(edge) + ".")
    return edge


def _filtfilt(args: PythonObject, context: PythonObject) raises -> SigJob:
    """filtfilt(b, a, x, axis, padtype, padlen, method, irlen, device). method='pad' (scipy's default); irlen is
    read only by method='gust' in scipy, so it is not read here either."""
    var fname = String("filtfilt")
    if len(args) != 9:
        raise Error("TypeError: mojolearn.signal.filtfilt takes (b, a, x, axis, padtype, padlen, method, irlen, "
                    + "device)")
    var route = _route(args[8], fname, context)
    var method = _text(args[6], "method", fname)
    if method == "gust":
        raise Error("ValueError: mojolearn.signal.filtfilt: method='gust' (Gustafsson's initial conditions) is not "
                    + "available; use method='pad'")
    if method != "pad":
        raise Error("ValueError: method must be 'pad' or 'gust'.")
    var b = List[Float64]()
    var a = List[Float64]()
    var lb = 0
    var la = 0
    _ba(args[0], args[1], fname, context, b, a, lb, la)
    var padtype = _padtype(args[4])
    var sig = _signal(args[2], args[3], fname, context)
    var edge = _edge(padtype, args[5], max(la, lb), sig.n, fname)
    var zi = lfilter_zi_design(b, a)
    var nc = len(a)
    var n = sig.n
    var job = _filter_job(SIG_OP_FILTFILT, route, sig^, n, nc, context)
    job.words[12] = Int64(edge)
    job.words[13] = Int64(padtype)
    _set_tables(job, _f32(b), _f32(a), _f32(zi))
    return job^


def _sosfiltfilt(args: PythonObject, context: PythonObject) raises -> SigJob:
    """sosfiltfilt(sos, x, axis, padtype, padlen, device); the default pad is scipy's: 3 (2 n_sections + 1 -
    min(#sos[:, 2] == 0, #sos[:, 5] == 0))."""
    var fname = String("sosfiltfilt")
    if len(args) != 6:
        raise Error("TypeError: mojolearn.signal.sosfiltfilt takes (sos, x, axis, padtype, padlen, device)")
    var route = _route(args[5], fname, context)
    var nsec = 0
    var sos = _sos(args[0], fname, context, nsec)
    var padtype = _padtype(args[3])
    var sig = _signal(args[1], args[2], fname, context)
    var zb = 0
    var za = 0
    for s in range(nsec):  # driver-loop: over the sections
        if sos[6 * s + 2] == Float64(0):
            zb += 1
        if sos[6 * s + 5] == Float64(0):
            za += 1
    var ntaps = 2 * nsec + 1 - min(zb, za)
    var edge = _edge(padtype, args[4], ntaps, sig.n, fname)
    var zi = sosfilt_zi_design(sos, nsec)
    var n = sig.n
    var job = _filter_job(SIG_OP_SOSFILTFILT, route, sig^, n, nsec, context)
    job.words[12] = Int64(edge)
    job.words[13] = Int64(padtype)
    _set_tables(job, _f32(sos), List[Float32](), _f32(zi))
    return job^


def _output_len(len_h: Int, in_len: Int, up: Int, down: Int) -> Int:
    """scipy.signal._upfirdn._output_len."""
    var pad = (up - len_h % up) % up
    var in_len_copy = in_len + (len_h + pad) // up - 1
    var nt = in_len_copy * up
    var need = nt // down
    if nt % down > 0:
        need += 1
    return need


def _constant_mode(mode: PythonObject, cval: PythonObject, fname: String) raises:
    """upfirdn's mode / resample_poly's padtype: 'constant' with a zero value only."""
    var what = String("mode") if fname == "upfirdn" else String("padtype")
    var m = _text(mode, what, fname)
    if m != "constant":
        raise Error("ValueError: mojolearn.signal." + fname + ": only the 'constant' extension (zeros) is available, "
                    + "got '" + m + "'")
    if cval is not None and _float(cval, "cval", fname) != Float64(0):
        raise Error("ValueError: mojolearn.signal." + fname + ": only cval=0 is available")


def _upfirdn(args: PythonObject, context: PythonObject) raises -> SigJob:
    """upfirdn(h, x, up, down, axis, mode, cval, device)."""
    var fname = String("upfirdn")
    if len(args) != 8:
        raise Error("TypeError: mojolearn.signal.upfirdn takes (h, x, up, down, axis, mode, cval, device)")
    var route = _route(args[7], fname, context)
    var h = _floats(args[0], "h", fname, context)
    if len(h) == 0:
        raise Error("ValueError: h must be 1-D with non-zero length")
    var up = _index(args[2], "up", fname)
    var down = _index(args[3], "down", fname)
    if up < 1 or down < 1:
        raise Error("ValueError: Both up and down must be >= 1")
    _constant_mode(args[5], args[6], fname)
    var sig = _signal(args[1], args[4], fname, context)
    var n_out = _output_len(len(h), sig.n, up, down)
    var job = _filter_job(SIG_OP_UPFIRDN, route, sig^, n_out, len(h), context)
    job.words[12] = Int64(up)
    job.words[13] = Int64(down)
    _set_tables(job, _f32(h), List[Float32](), List[Float32]())
    return job^


def _gcd(a: Int, b: Int) -> Int:
    var x = a
    var y = b
    while y != 0:  # driver-loop: Euclid's steps
        var t = x % y
        x = y
        y = t
    return x


def _resample_poly(args: PythonObject, context: PythonObject) raises -> SigJob:
    """resample_poly(x, up, down, axis, window, padtype, cval, device): scipy's sequence: up and down reduced by
    their gcd; the FIR h = up firwin(2 half_len + 1, 1 / max(up, down), window) with half_len = 10 max(up, down)
    (or the given coefficients, half_len = (len - 1) // 2); n_pre_pad = down - half_len mod down leading zero taps;
    the first (half_len + n_pre_pad) // down outputs dropped; ceil(n up / down) outputs kept."""
    var fname = String("resample_poly")
    if len(args) != 8:
        raise Error("TypeError: mojolearn.signal.resample_poly takes (x, up, down, axis, window, padtype, cval, "
                    + "device)")
    var route = _route(args[7], fname, context)
    var up = _index(args[1], "up", fname)
    var down = _index(args[2], "down", fname)
    if up < 1 or down < 1:
        raise Error("ValueError: up and down must be >= 1")
    _constant_mode(args[5], args[6], fname)
    var sig = _signal(args[0], args[3], fname, context)
    var g = _gcd(up, down)
    up = up // g
    down = down // g
    var n_in = sig.n
    var n_out = n_in * up
    n_out = n_out // down + (1 if n_out % down != 0 else 0)
    var h = List[Float64]()
    var half_len: Int
    var b = _b()
    # scipy: a list or an array (of at least one axis) is the FIR itself; anything else is a window for firwin
    var given_fir = py_type(args[4]) is b.list
    if not given_fir and py_type(args[4]) is not b.str and py_type(args[4]) is not b.tuple:
        if Bool(py=py_call(b.hasattr, args[4], PythonObject("shape"))):
            given_fir = len(py_attr(args[4], "shape")) > 0
    if up == 1 and down == 1:
        # scipy returns a copy of x: the one-tap filter [1] (a flushed copy)
        h.append(Float64(1))
        half_len = 0
    elif given_fir:
        # the FIR coefficients themselves (scipy: a list or an array)
        h = _floats(args[4], "window", fname, context)
        if len(h) == 0:
            raise Error("ValueError: mojolearn.signal.resample_poly: window must not be empty")
        half_len = (len(h) - 1) // 2
        for i in range(len(h)):  # driver-loop: over the taps
            h[i] = h[i] * Float64(up)
    else:
        var max_rate = max(up, down)
        half_len = 10 * max_rate
        var cut = List[Float64]()
        cut.append(Float64(1) / Float64(max_rate))
        h = firwin_design(2 * half_len + 1, cut, _window_spec(args[4], fname, context), True, True)
        for i in range(len(h)):  # driver-loop: over the taps
            h[i] = h[i] * Float64(up)
    var pre = 0
    var r = 0
    if not (up == 1 and down == 1):
        pre = down - half_len % down
        r = (half_len + pre) // down
    var job = _filter_job(SIG_OP_UPFIRDN, route, sig^, n_out, len(h), context)
    job.words[12] = Int64(up)
    job.words[13] = Int64(down)
    job.words[14] = Int64(r)
    job.words[15] = Int64(pre)
    _set_tables(job, _f32(h), List[Float32](), List[Float32]())
    return job^


# ---------------------------------------------------------------- the designs
#
# THE DESIGNS RUN ON THE CALL'S COLUMN (lane gpu-owed-2, 2026-12-02; was lane cov-nf-a's "a design has no kernel"):
# get_window, firwin, butter, cheby1, cheby2, lfilter_zi and sosfilt_zi are SIG_OP_DESIGN programs (signal/sig_plan.mojo
# DESIGN): UNPACK admits the parameters here (signal/design.mojo: the refusals, firwin's band edges, the critical
# frequencies over fs / 2), RUN is signal/design_words.mojo's units on the host cores (signal/host/design_host.mojo) or
# the device (signal/device/design_device.mojo), PACK reads the status word and, for an IIR design, its form. The
# filters' own tables (filtfilt's initial states, resample_poly's FIR, the spectral windows) are made here by the
# host column's same units (signal/design.mojo) and rounded once to float32 for their kernels.


def _design_program(route: _Route, kind: Int, n_out: Int) -> SigJob:
    """The job of a design: its program words, the status word RUN writes, the output words set by the caller."""
    var job = SigJob()
    job.run_here = route.here
    job.image = route.image
    job.post = 3
    job.status = List[Int64](length=1, fill=Int64(0))
    job.words = List[Int64](length=SIG_WORDS, fill=Int64(0))
    job.words[0] = Int64(SIG_OP_DESIGN)
    job.words[6] = Int64(Int(job.status.unsafe_ptr()))
    job.words[7] = Int64(1)
    job.words[8] = Int64(1)
    job.words[10] = Int64(n_out)
    job.words[11] = Int64(kind)
    return job^


def _design_window_words(mut job: SigJob, spec: WinSpec):
    job.words[12] = Int64(spec.code)
    job.words[13] = Int64(spec.count)
    job.words[14] = Int64(1 if spec.center_none else 0)
    job.words[19] = bitcast[DType.int64](spec.p0)
    job.words[20] = bitcast[DType.int64](spec.p1)


def _design_input(mut job: SigJob, var values: List[Float64]):
    job.design_in = values^
    job.words[1] = Int64(Int(job.design_in.unsafe_ptr()))
    job.words[9] = Int64(len(job.design_in))


def _design_array(mut job: SigJob, shape: List[Int], context: PythonObject) raises:
    """The float64 Array RUN writes (the design's result)."""
    var y = admitted_unfilled(shape, "<f8", context)
    job.words[2] = Int64(y.addr)
    job.result = y.keep
    _ = y^


def _iir_pack(job: SigJob) raises -> PythonObject:
    """PACK of an IIR design from its output words (signal/design_words.mojo `iir_out_words`)."""
    var w = job.design_out.copy()
    var context = job.held
    if job.design_form == IIR_ZPK:
        var nz = Int(w[1])
        var np = Int(w[2])
        var z = List[C64]()
        for i in range(nz):  # driver-loop: over the zeros (PACK)
            z.append(C64(dv(w[4 + 2 * i]), dv(w[5 + 2 * i])))
        var p = List[C64]()
        for i in range(np):  # driver-loop: over the poles (PACK)
            p.append(C64(dv(w[4 + 2 * nz + 2 * i]), dv(w[5 + 2 * nz + 2 * i])))
        return Python.tuple(_complex_list(z), _complex_list(p), PythonObject(dv(w[3])))
    if job.design_form == IIR_BA:
        var lb = Int(w[1])
        var la = Int(w[2])
        var bb = List[Float64](capacity=lb)
        for i in range(lb):  # driver-loop: over b (PACK)
            bb.append(dv(w[3 + i]))
        var aa = List[Float64](capacity=la)
        for i in range(la):  # driver-loop: over a (PACK)
            aa.append(dv(w[3 + lb + i]))
        var sb: List[Int] = [lb]
        var sa: List[Int] = [la]
        return Python.tuple(_array64(bb, sb, context), _array64(aa, sa, context))
    var nsec = Int(w[1])
    var sos = List[Float64](capacity=6 * nsec)
    for i in range(6 * nsec):  # driver-loop: over the sections' words (PACK)
        sos.append(dv(w[2 + i]))
    var shape: List[Int] = [nsec, 6]
    return _array64(sos, shape, context)



def _window_spec(value: PythonObject, fname: String, context: PythonObject) raises -> WinSpec:
    """scipy.signal.get_window's `window`: a name, a (name, *params) tuple, or a real number (Kaiser's beta)."""
    var b = _b()
    var t = py_type(value)
    var name = String("")
    var params = Python.list()
    if t is b.str:
        name = String(py=value)
    elif t is b.tuple:
        if len(value) == 0 or py_type(value[0]) is not b.str:
            raise Error("ValueError: Unknown window type.")
        name = String(py=value[0])
        for i in range(1, len(value)):  # driver-loop: over the window's parameters (at most two)
            _ = py_call(params.append, value[i])
    else:
        var beta = Float64(0)
        try:
            beta = Float64(py=py_call(b.float, value))
        except:
            raise Error("ValueError: " + String(py_call(b.str, t)) + " as window type is not supported.")
        return WinSpec(WIN_KAISER, beta, Float64(0), 1, False)
    var code = window_code(name)
    if code == -1:
        raise Error("ValueError: Unknown window type.")
    if code == WIN_NOT_BUILT:
        raise Error("ValueError: mojolearn.signal." + fname + ": the '" + name + "' window is not available; the "
                    + "windows are boxcar, triang, parzen, bohman, blackman, nuttall, blackmanharris, flattop, "
                    + "bartlett, hann, barthann, hamming, general_hamming, cosine, kaiser, gaussian, "
                    + "general_gaussian, tukey, exponential and lanczos")
    var count = len(params)
    var need = window_params_required(code)
    if count < need:
        raise Error("ValueError: The '" + name + "' window needs one or more parameters -- pass a tuple.")
    if count > window_params_allowed(code):
        raise Error("TypeError: mojolearn.signal." + fname + ": the '" + name + "' window takes at most "
                    + String(window_params_allowed(code)) + " parameter(s), got " + String(count))
    var p0 = Float64(0)
    var p1 = Float64(0)
    var center_none = False
    if count >= 1:
        if code == WIN_EXPONENTIAL and params[0] is None:
            center_none = True
        else:
            p0 = _float(params[0], "the window parameter", fname)
    if count >= 2:
        p1 = _float(params[1], "the window parameter", fname)
    return WinSpec(code, p0, p1, count, center_none)


def _get_window(args: PythonObject, context: PythonObject) raises -> SigJob:
    """get_window(window, Nx, fftbins, device): float64 (Nx,)."""
    var fname = String("get_window")
    if len(args) != 4:
        raise Error("TypeError: mojolearn.signal.get_window takes (window, Nx, fftbins, device)")
    var route = _route(args[3], fname, context)
    var spec = _window_spec(args[0], fname, context)
    var nx = _index(args[1], "Nx", fname)
    if nx < 1:
        raise Error("ValueError: mojolearn.signal.get_window: Nx must be a positive integer, got " + String(nx))
    var sym = not _truth(args[2])
    window_check(spec, nx, sym)
    var job = _design_program(route, DS_WINDOW, nx)
    _design_window_words(job, spec)
    job.words[15] = Int64(1 if sym else 0)
    var shape: List[Int] = [nx]
    _design_array(job, shape, context)
    return job^


def _firwin(args: PythonObject, context: PythonObject) raises -> SigJob:
    """firwin(numtaps, cutoff, width, window, pass_zero, scale, fs, device): float64 (numtaps,)."""
    var fname = String("firwin")
    if len(args) != 8:
        raise Error("TypeError: mojolearn.signal.firwin takes (numtaps, cutoff, width, window, pass_zero, scale, fs, "
                    + "device)")
    var route = _route(args[7], fname, context)
    var numtaps = _index(args[0], "numtaps", fname)
    var cutoff = _floats(args[1], "cutoff", fname, context)
    var fs = Float64(2) if args[6] is None else _float(args[6], "fs", fname)
    if not (fs > Float64(0)):
        raise Error("ValueError: mojolearn.signal.firwin: fs must be positive")
    var nyq = Float64(0.5) * fs
    var cut = List[Float64]()
    for i in range(len(cutoff)):  # driver-loop: over the cutoffs
        cut.append(cutoff[i] / nyq)
    var spec: WinSpec
    if args[2] is not None:
        var atten = kaiser_atten(numtaps, _float(args[2], "width", fname) / nyq)
        spec = WinSpec(WIN_KAISER, kaiser_beta(atten), Float64(0), 1, False)
    else:
        spec = _window_spec(args[3], fname, context)
    var b = _b()
    var pz = args[4]
    var pass_zero: Bool
    if py_type(pz) is b.str:
        var s = String(py=pz)
        if s == "lowpass" or s == "bandstop":
            if s == "lowpass" and len(cut) != 1:
                raise Error("ValueError: cutoff must have one element if pass_zero==\"lowpass\", got "
                            + String(len(cut)))
            if s == "bandstop" and len(cut) <= 1:
                raise Error("ValueError: cutoff must have at least two elements if pass_zero==\"bandstop\", got "
                            + String(len(cut)))
            pass_zero = True
        elif s == "bandpass" or s == "highpass":
            if s == "highpass" and len(cut) != 1:
                raise Error("ValueError: cutoff must have one element if pass_zero==\"highpass\", got "
                            + String(len(cut)))
            if s == "bandpass" and len(cut) <= 1:
                raise Error("ValueError: cutoff must have at least two elements if pass_zero==\"bandpass\", got "
                            + String(len(cut)))
            pass_zero = False
        else:
            raise Error("ValueError: pass_zero must be True, False, \"bandpass\", \"lowpass\", \"highpass\", or "
                        + "\"bandstop\", got " + s)
    else:
        pass_zero = _index(pz, "pass_zero", fname) != 0 if py_type(pz) is not b.bool else Bool(py=pz)
    var edges = firwin_edges(numtaps, cut, pass_zero)
    window_check(spec, numtaps, True)
    var job = _design_program(route, DS_FIRWIN, numtaps)
    _design_window_words(job, spec)
    job.words[15] = Int64(1 if _truth(args[5]) else 0)
    _design_input(job, edges^)
    var shape: List[Int] = [numtaps]
    _design_array(job, shape, context)
    return job^


def _btype(value: PythonObject, fname: String) raises -> Int:
    """scipy's band_dict (lower-cased)."""
    var s = _text(value, "btype", fname)
    if s == "band" or s == "bandpass" or s == "pass" or s == "bp":
        return BT_BANDPASS
    if s == "bs" or s == "bandstop" or s == "bands" or s == "stop":
        return BT_BANDSTOP
    if s == "l" or s == "low" or s == "lowpass" or s == "lp":
        return BT_LOWPASS
    if s == "high" or s == "highpass" or s == "h" or s == "hp":
        return BT_HIGHPASS
    raise Error("ValueError: '" + s + "' is an invalid bandtype for filter.")


def _complex_list(v: List[C64]) raises -> PythonObject:
    """Python complex numbers (the zpk form's zeros and poles; no complex128 Array exists)."""
    var b = _b()
    var out = Python.list()
    for i in range(len(v)):  # driver-loop: over the design's roots
        _ = py_call(out.append, py_call(b.complex, PythonObject(v[i].re), PythonObject(v[i].im)))
    return out


def _iirfilter(args: PythonObject, context: PythonObject) raises -> SigJob:
    """butter / cheby1 / cheby2: args = (ftype, N, Wn, rp, rs, btype, analog, output, fs, device)."""
    if len(args) != 10:
        raise Error("TypeError: mojolearn.signal IIR design takes (ftype, N, Wn, rp, rs, btype, analog, output, fs, "
                    + "device)")
    var ftype = Int(py=args[0])
    var fname = String("butter") if ftype == FT_BUTTER else (String("cheby1") if ftype == FT_CHEBY1 else String("cheby2"))
    var route = _route(args[9], fname, context)
    var order = _index(args[1], "N", fname)
    var wn = _floats(args[2], "Wn", fname, context)
    var rp = Float64(0) if args[3] is None else _float(args[3], "rp", fname)
    var rs = Float64(0) if args[4] is None else _float(args[4], "rs", fname)
    var btype = _btype(args[5], fname)
    var analog = _truth(args[6])
    var output = _text(args[7], "output", fname)
    if output != "ba" and output != "zpk" and output != "sos":
        raise Error("ValueError: '" + output + "' is not a valid output form.")
    if analog and output == "sos":
        raise Error("ValueError: mojolearn.signal." + fname + ": analog=True with output='sos' is not available; use "
                    + "output='zpk' or output='ba'")
    var has_fs = args[8] is not None
    var fs = Float64(0) if not has_fs else _float(args[8], "fs", fname)
    var wn_admitted = iir_check(order, wn, rp, rs, btype, analog, ftype, fs, has_fs)
    var form = IIR_ZPK if output == "zpk" else (IIR_BA if output == "ba" else IIR_SOS)
    var words = iir_out_words(order, form)
    var job = _design_program(route, DS_IIR, words)
    job.words[12] = Int64(order)
    job.words[13] = Int64(btype)
    job.words[14] = Int64(ftype)
    job.words[15] = Int64(1 if analog else 0)
    job.words[19] = bitcast[DType.int64](rp)
    job.words[20] = bitcast[DType.int64](rs)
    job.words[21] = Int64(form)
    _design_input(job, wn_admitted^)
    job.design_out = List[UInt64](length=words, fill=0)
    job.words[2] = Int64(Int(job.design_out.unsafe_ptr()))
    job.design_form = form
    job.held = context
    return job^


def _lfilter_zi(args: PythonObject, context: PythonObject) raises -> SigJob:
    """lfilter_zi(b, a, device): float64 (max(len(a), len(b)) - 1,)."""
    var fname = String("lfilter_zi")
    if len(args) != 3:
        raise Error("TypeError: mojolearn.signal.lfilter_zi takes (b, a, device)")
    var route = _route(args[2], fname, context)
    var b = _floats(args[0], "b", fname, context)
    var a = _floats(args[1], "a", fname, context)
    var big_l = lfilter_zi_states(b, a)
    if big_l == 0:
        raise Error("ValueError: mojolearn.signal.lfilter_zi: a filter whose b and a have one coefficient has no "
                    + "state")
    var x = List[Float64](capacity=len(b) + len(a))
    for i in range(len(b)):  # driver-loop: over b (UNPACK: the program's input words)
        x.append(b[i])
    for i in range(len(a)):  # driver-loop: over a
        x.append(a[i])
    var job = _design_program(route, DS_LFILTER_ZI, big_l)
    job.words[12] = Int64(len(b))
    job.words[13] = Int64(len(a))
    _design_input(job, x^)
    var shape: List[Int] = [big_l]
    _design_array(job, shape, context)
    return job^


def _sosfilt_zi(args: PythonObject, context: PythonObject) raises -> SigJob:
    """sosfilt_zi(sos, device): float64 (n_sections, 2)."""
    var fname = String("sosfilt_zi")
    if len(args) != 2:
        raise Error("TypeError: mojolearn.signal.sosfilt_zi takes (sos, device)")
    var route = _route(args[1], fname, context)
    var nsec = 0
    var sos = _sos(args[0], fname, context, nsec)
    if nsec < 1:
        raise Error("ValueError: sos array must be shape (n_sections, 6), got 0 sections")
    var job = _design_program(route, DS_SOSFILT_ZI, 2 * nsec)
    job.words[12] = Int64(nsec)
    _design_input(job, sos^)
    var shape: List[Int] = [nsec, 2]
    _design_array(job, shape, context)
    return job^


# ---------------------------------------------------------------- spectral density


def _is_array_like(value: PythonObject) raises -> Bool:
    """scipy's test for a window given as values: a list, or an object with a shape of at least one axis."""
    var b = _b()
    var t = py_type(value)
    if t is b.list:
        return True
    if t is b.str or t is b.tuple:
        return False
    if Bool(py=py_call(b.hasattr, value, PythonObject("shape"))):
        return len(py_attr(value, "shape")) > 0
    return False


def _detrend(value: PythonObject, fname: String) raises -> Int:
    """'constant', 'linear', or False / None (no detrending); a callable is refused."""
    var b = _b()
    if value is None or (py_type(value) is b.bool and not Bool(py=value)):
        return SIG_DETREND_NONE
    if py_type(value) is b.str:
        var s = String(py=value)
        if s == "constant" or s == "c":
            return SIG_DETREND_CONSTANT
        if s == "linear" or s == "l":
            return SIG_DETREND_LINEAR
        raise Error("ValueError: Trend type must be 'linear' or 'constant'.")
    raise Error("TypeError: mojolearn.signal." + fname + ": detrend must be 'constant', 'linear' or False; a "
                + "callable detrend is not available")


def _freq_array(nfft: Int, keep: Int, onesided: Bool, fs: Float64, context: PythonObject) raises -> PythonObject:
    """numpy's rfftfreq (one-sided) or fftfreq (two-sided) of nfft points at spacing 1 / fs: k val with
    val = 1 / (nfft (1 / fs)), float64."""
    var freqs = List[Float64]()
    var val = Float64(1) / (Float64(nfft) * (Float64(1) / fs))
    var positive = (nfft - 1) // 2 + 1
    for k in range(keep):  # driver-loop: over the kept frequencies
        var j = k if (onesided or k < positive) else k - nfft
        freqs.append(m64(Float64(j), val))
    var fshape = List[Int]()
    fshape.append(keep)
    return _array64(freqs, fshape, context)


def _times(count: Int, first: Float64, step: Int, shift: Float64, fs: Float64, context: PythonObject) raises -> PythonObject:
    """scipy's segment times: (first + s step) / fs - shift, s = 0 .. count - 1, float64."""
    var t = List[Float64]()
    for s in range(count):  # driver-loop: over the segments
        t.append((first + Float64(s * step)) / fs - shift)
    var shape = List[Int]()
    shape.append(count)
    return _array64(t, shape, context)


def _welch_job(route: _Route, var sig: _Signal, fs: Float64, win: List[Float64], nseg: Int, step: Int, nfft: Int,
               detrend: Int, onesided: Bool, density: Bool, context: PythonObject) raises -> SigJob:
    """The program of welch / periodogram and the (f, Pxx) result: f by numpy's rfftfreq / fftfreq of nfft points
    at 1 / fs (float64), Pxx float32 of x's shape with the axis of the kept frequencies."""
    var nperseg = len(win)
    var keep = nfft // 2 + 1 if onesided else nfft
    # the scale, float64 sums ascending with pinned products, rounded once
    var s1 = Float64(0)
    var s2 = Float64(0)
    for i in range(nperseg):  # driver-loop: over the window's words (a design table)
        s1 = s1 + win[i]
        s2 = s2 + m64(win[i], win[i])
    var scale = Float64(1) / m64(fs, s2) if density else Float64(1) / m64(s1, s1)
    var f = _freq_array(nfft, keep, onesided, fs, context)
    var job = _filter_job(SIG_OP_WELCH, route, sig^, keep, nseg, context)
    job.words[12] = Int64(nperseg)
    job.words[13] = Int64(step)
    job.words[14] = Int64(nfft)
    job.words[15] = Int64(detrend)
    job.words[17] = Int64(1 if onesided else 0)
    job.words[18] = Int64(Int(bitcast[DType.uint32](Float32(scale))))
    _set_tables(job, _f32(win), List[Float32](), List[Float32]())
    job.result = Python.tuple(f, job.result)
    return job^


def _scaling(value: PythonObject, fname: String) raises -> Bool:
    """True for 'density', False for 'spectrum'."""
    var b = _b()
    if py_type(value) is b.str:
        var s = String(py=value)
        if s == "density":
            return True
        if s == "spectrum":
            return False
    raise Error("ValueError: Unknown scaling: " + String(py_call(b.repr, value)))


struct _Seg(Movable):
    """welch / csd / stft / spectrogram segment parameters (scipy's _triage_segments and defaults)."""

    var win: List[Float64]
    var nperseg: Int
    var noverlap: Int
    var nfft: Int

    def __init__(out self):
        self.win = List[Float64]()
        self.nperseg = 0
        self.noverlap = 0
        self.nfft = 0


def _seg_params(window: PythonObject, nperseg_word: PythonObject, noverlap_word: PythonObject,
                nfft_word: PythonObject, n: Int, overlap_div: Int, fname: String, context: PythonObject) raises -> _Seg:
    """The window (given values, or get_window(window, nperseg) periodic), nperseg (default 256, at most n),
    noverlap (default nperseg // overlap_div: 2 for welch, csd and stft, 8 for spectrogram), nfft (default
    nperseg), with scipy's refusals."""
    var out = _Seg()
    if _is_array_like(window):
        out.win = _floats(window, "window", fname, context)
        if len(out.win) == 0:
            raise Error("ValueError: window must not be empty")
        if nperseg_word is not None and _index(nperseg_word, "nperseg", fname) != len(out.win):
            raise Error("ValueError: value specified for nperseg is different from length of window")
        if n < len(out.win):
            raise Error("ValueError: window is longer than input signal")
        out.nperseg = len(out.win)
    else:
        out.nperseg = 256 if nperseg_word is None else _index(nperseg_word, "nperseg", fname)
        if out.nperseg < 1:
            raise Error("ValueError: nperseg must be a positive integer")
        if out.nperseg > n:
            out.nperseg = n
        out.win = window_values(_window_spec(window, fname, context), out.nperseg, False)
    out.noverlap = out.nperseg // overlap_div if noverlap_word is None else _index(noverlap_word, "noverlap", fname)
    if out.noverlap >= out.nperseg:
        raise Error("ValueError: noverlap must be less than nperseg.")
    if out.noverlap < 0:
        raise Error("ValueError: mojolearn.signal." + fname + ": noverlap must be non-negative")
    out.nfft = out.nperseg if nfft_word is None else _index(nfft_word, "nfft", fname)
    if out.nfft < out.nperseg:
        raise Error("ValueError: nfft must be greater than or equal to nperseg.")
    return out^


def _average_mean(value: PythonObject, fname: String) raises:
    var b = _b()
    if py_type(value) is not b.str or (String(py=value) != "mean" and String(py=value) != "median"):
        raise Error("ValueError: average must be \"median\" or \"mean\", got " + String(py_call(b.str, value)))
    if String(py=value) == "median":
        raise Error("ValueError: mojolearn.signal." + fname + ": average='median' is not available; use average='mean'")


def _welch(args: PythonObject, context: PythonObject) raises -> SigJob:
    """welch(x, fs, window, nperseg, noverlap, nfft, detrend, return_onesided, scaling, axis, average, device)."""
    var fname = String("welch")
    if len(args) != 12:
        raise Error("TypeError: mojolearn.signal.welch takes (x, fs, window, nperseg, noverlap, nfft, detrend, "
                    + "return_onesided, scaling, axis, average, device)")
    var route = _route(args[11], fname, context)
    _average_mean(args[10], fname)
    var fs = _float(args[1], "fs", fname)
    var detrend = _detrend(args[6], fname)
    var onesided = _truth(args[7])
    var density = _scaling(args[8], fname)
    var sig = _signal(args[0], args[9], fname, context)
    var sp = _seg_params(args[2], args[3], args[4], args[5], sig.n, 2, fname, context)
    var step = sp.nperseg - sp.noverlap
    var nseg = (sig.n - sp.noverlap) // step
    return _welch_job(route, sig^, fs, sp.win, nseg, step, sp.nfft, detrend, onesided, density, context)


def _periodogram(args: PythonObject, context: PythonObject) raises -> SigJob:
    """periodogram(x, fs, window, nfft, detrend, return_onesided, scaling, axis, device): scipy's mapping onto one
    Welch segment (nperseg = min(len, nfft), the first nfft samples when nfft is shorter)."""
    var fname = String("periodogram")
    if len(args) != 9:
        raise Error("TypeError: mojolearn.signal.periodogram takes (x, fs, window, nfft, detrend, return_onesided, "
                    + "scaling, axis, device)")
    var route = _route(args[8], fname, context)
    var fs = _float(args[1], "fs", fname)
    var detrend = _detrend(args[4], fname)
    var onesided = _truth(args[5])
    var density = _scaling(args[6], fname)
    var sig = _signal(args[0], args[7], fname, context)
    var n = sig.n
    var nperseg = n
    var nfft = n
    if args[3] is not None:
        var given = _index(args[3], "nfft", fname)
        if given < 1:
            raise Error("ValueError: mojolearn.signal.periodogram: nfft must be a positive integer")
        nfft = given
        if given < n:
            nperseg = given
    var win: List[Float64]
    if args[2] is not None and _is_array_like(args[2]):
        win = _floats(args[2], "window", fname, context)
        if len(win) != nperseg:
            raise Error("ValueError: the size of the window must be the same size of the input on the specified axis")
    else:
        var spec = WinSpec(WIN_BOXCAR, Float64(0), Float64(0), 0, False)  # window=None is the boxcar
        if args[2] is not None:
            spec = _window_spec(args[2], fname, context)
        win = window_values(spec, nperseg, False)
    return _welch_job(route, sig^, fs, win, 1, nperseg, nfft, detrend, onesided, density, context)


def _scale_sums(win: List[Float64], mut s1: Float64, mut s2: Float64):
    """sum(w) and sum(w^2), ascending, pinned products."""
    s1 = Float64(0)
    s2 = Float64(0)
    for i in range(len(win)):  # driver-loop: over the window's words
        s1 = s1 + win[i]
        s2 = s2 + m64(win[i], win[i])


def _boundary(value: PythonObject) raises -> Int:
    """stft's boundary: None (no extension), 'zeros', 'even', 'odd', 'constant'."""
    if value is None:
        return PAD_NONE
    var b = _b()
    if py_type(value) is b.str:
        var s = String(py=value)
        if s == "zeros":
            return PAD_ZEROS
        if s == "even":
            return PAD_EVEN
        if s == "odd":
            return PAD_ODD
        if s == "constant":
            return PAD_CONSTANT
    raise Error("ValueError: Unknown boundary option '" + String(py_call(b.str, value)) + "', must be one of: "
                + "['even', 'odd', 'constant', 'zeros', None]")


def _segments_out(op: Int, route: _Route, var sig: _Signal, sp: _Seg, nseg: Int, step: Int, onesided: Bool,
                  scale: Float64, mode: Int, edge: Int, padtype: Int, n_tot: Int, detrend: Int, complex: Bool,
                  context: PythonObject) raises -> SigJob:
    """The STFT program (stft: complex scaled X; spectrogram: |X|^2 scaled) and its output of scipy's shape: the
    signal's shape with the axis of the kept frequencies, the segments last (complex: as complex64)."""
    var keep = sp.nfft // 2 + 1 if onesided else sp.nfft
    var shape = sig.with_axis(keep)
    shape.append(nseg)
    var words = shape.copy()
    if complex:
        words.append(2)
    var job = _filter_job_shape(op, route, sig^, words, keep, nseg, context)
    if complex:
        job.result = _complex_array(job.result, shape, context)
    job.words[12] = Int64(sp.nperseg)
    job.words[13] = Int64(step)
    job.words[14] = Int64(sp.nfft)
    job.words[15] = Int64(detrend)
    job.words[17] = Int64(1 if onesided else 0)
    job.words[18] = Int64(Int(bitcast[DType.uint32](Float32(scale))))
    job.words[19] = Int64(mode)
    job.words[20] = Int64(edge)
    job.words[21] = Int64(padtype)
    job.words[22] = Int64(n_tot)
    _set_tables(job, _f32(sp.win), List[Float32](), List[Float32]())
    return job^


def _stft(args: PythonObject, context: PythonObject) raises -> SigJob:
    """stft(x, fs, window, nperseg, noverlap, nfft, detrend, return_onesided, boundary, padded, axis, scaling,
    device) -> (f, t, Zxx)."""
    var fname = String("stft")
    if len(args) != 13:
        raise Error("TypeError: mojolearn.signal.stft takes (x, fs, window, nperseg, noverlap, nfft, detrend, "
                    + "return_onesided, boundary, padded, axis, scaling, device)")
    var route = _route(args[12], fname, context)
    var fs = _float(args[1], "fs", fname)
    var detrend = _detrend(args[6], fname)
    var onesided = _truth(args[7])
    var padtype = _boundary(args[8])
    var padded = _truth(args[9])
    var b = _b()
    var psd: Bool
    if py_type(args[11]) is b.str and String(py=args[11]) == "spectrum":
        psd = False
    elif py_type(args[11]) is b.str and String(py=args[11]) == "psd":
        psd = True
    else:
        raise Error("ValueError: Parameter scaling=" + String(py_call(b.repr, args[11]))
                    + " not in ['spectrum', 'psd']!")
    var sig = _signal(args[0], args[10], fname, context)
    var sp = _seg_params(args[2], args[3], args[4], args[5], sig.n, 2, fname, context)
    if detrend != SIG_DETREND_NONE and padtype != PAD_NONE:
        raise Error("ValueError: mojolearn.signal.stft: detrend is available with boundary=None only")
    var step = sp.nperseg - sp.noverlap
    var edge = sp.nperseg // 2 if padtype != PAD_NONE else 0
    var n_tot = sig.n + 2 * edge
    if padded:
        var r = (sp.nperseg - n_tot) % step
        if r < 0:
            r += step
        n_tot += r % sp.nperseg
    var nseg = (n_tot - sp.noverlap) // step
    var s1 = Float64(0)
    var s2 = Float64(0)
    _scale_sums(sp.win, s1, s2)
    var scale = Float64(1) / sqrt64(m64(fs, s2)) if psd else Float64(1) / s1
    var keep = sp.nfft // 2 + 1 if onesided else sp.nfft
    var f = _freq_array(sp.nfft, keep, onesided, fs, context)
    var half = Float64(sp.nperseg) * Float64(0.5)
    var t = _times(nseg, half, step, half / fs if padtype != PAD_NONE else Float64(0), fs, context)
    var job = _segments_out(SIG_OP_STFT, route, sig^, sp, nseg, step, onesided, scale, SIG_STFT_COMPLEX, edge,
                            padtype, n_tot, detrend, True, context)
    job.result = Python.tuple(f, t, job.result)
    return job^


def _spectrogram(args: PythonObject, context: PythonObject) raises -> SigJob:
    """spectrogram(x, fs, window, nperseg, noverlap, nfft, detrend, return_onesided, scaling, axis, mode, device)
    -> (f, t, Sxx); mode 'psd'."""
    var fname = String("spectrogram")
    if len(args) != 12:
        raise Error("TypeError: mojolearn.signal.spectrogram takes (x, fs, window, nperseg, noverlap, nfft, detrend, "
                    + "return_onesided, scaling, axis, mode, device)")
    var route = _route(args[11], fname, context)
    var mode = _text(args[10], "mode", fname)
    if mode != "psd":
        if mode == "complex" or mode == "magnitude" or mode == "angle" or mode == "phase":
            raise Error("ValueError: mojolearn.signal.spectrogram: mode='" + mode + "' is not available; use "
                        + "mode='psd' (or stft for the complex values)")
        raise Error("ValueError: unknown value for mode " + mode + ", must be one of ['psd', 'complex', "
                    + "'magnitude', 'angle', 'phase']")
    var fs = _float(args[1], "fs", fname)
    var detrend = _detrend(args[6], fname)
    var onesided = _truth(args[7])
    var density = _scaling(args[8], fname)
    var sig = _signal(args[0], args[9], fname, context)
    var sp = _seg_params(args[2], args[3], args[4], args[5], sig.n, 8, fname, context)
    var step = sp.nperseg - sp.noverlap
    var nseg = (sig.n - sp.noverlap) // step
    var s1 = Float64(0)
    var s2 = Float64(0)
    _scale_sums(sp.win, s1, s2)
    var scale = Float64(1) / m64(fs, s2) if density else Float64(1) / m64(s1, s1)
    var keep = sp.nfft // 2 + 1 if onesided else sp.nfft
    var f = _freq_array(sp.nfft, keep, onesided, fs, context)
    var t = _times(nseg, Float64(sp.nperseg) * Float64(0.5), step, Float64(0), fs, context)
    var n = sig.n
    var job = _segments_out(SIG_OP_STFT, route, sig^, sp, nseg, step, onesided, scale, SIG_STFT_PSD, 0, PAD_NONE,
                            n, detrend, False, context)
    job.result = Python.tuple(f, t, job.result)
    return job^


def _csd(args: PythonObject, context: PythonObject) raises -> SigJob:
    """csd(x, y, fs, window, nperseg, noverlap, nfft, detrend, return_onesided, scaling, axis, average, device)
    -> (f, Pxy complex64); x and y of one shape."""
    var fname = String("csd")
    if len(args) != 13:
        raise Error("TypeError: mojolearn.signal.csd takes (x, y, fs, window, nperseg, noverlap, nfft, detrend, "
                    + "return_onesided, scaling, axis, average, device)")
    var route = _route(args[12], fname, context)
    _average_mean(args[11], fname)
    var fs = _float(args[2], "fs", fname)
    var detrend = _detrend(args[7], fname)
    var onesided = _truth(args[8])
    var density = _scaling(args[9], fname)
    var sig = _signal(args[0], args[10], fname, context)
    var other = _signal(args[1], args[10], fname, context)
    var same = len(other.dims) == len(sig.dims)
    if same:
        for i in range(len(sig.dims)):  # driver-loop: over the shape words
            if other.dims[i] != sig.dims[i]:
                same = False
    if not same:
        raise Error("ValueError: mojolearn.signal.csd: x and y must have the same shape, got " + shape_text(sig.dims)
                    + " and " + shape_text(other.dims))
    var sp = _seg_params(args[3], args[4], args[5], args[6], sig.n, 2, fname, context)
    var step = sp.nperseg - sp.noverlap
    var nseg = (sig.n - sp.noverlap) // step
    var s1 = Float64(0)
    var s2 = Float64(0)
    _scale_sums(sp.win, s1, s2)
    var scale = Float64(1) / m64(fs, s2) if density else Float64(1) / m64(s1, s1)
    var keep = sp.nfft // 2 + 1 if onesided else sp.nfft
    var f = _freq_array(sp.nfft, keep, onesided, fs, context)
    var shape = sig.with_axis(keep)
    var words = shape.copy()
    words.append(2)
    var job = _filter_job_shape(SIG_OP_CSD, route, sig^, words, keep, nseg, context)
    job.result = _complex_array(job.result, shape, context)
    job.words[12] = Int64(sp.nperseg)
    job.words[13] = Int64(step)
    job.words[14] = Int64(sp.nfft)
    job.words[15] = Int64(detrend)
    job.words[17] = Int64(1 if onesided else 0)
    job.words[18] = Int64(Int(bitcast[DType.uint32](Float32(scale))))
    job.words[22] = Int64(other.buf.addr)
    _set_tables(job, _f32(sp.win), List[Float32](), List[Float32]())
    var held = AdmittedBuf(PythonObject(None), 0, List[Int]())
    swap(held, other.buf)
    job.zi = Optional[AdmittedBuf](held^)  # the second input, kept alive across RUN
    job.result = Python.tuple(f, job.result)
    return job^


def _istft(args: PythonObject, context: PythonObject) raises -> SigJob:
    """istft(Zxx, fs, window, nperseg, noverlap, nfft, input_onesided, boundary, time_axis, freq_axis, scaling,
    device) -> (t, x): scipy's inverse (irfft of each segment, window, overlap-add, divided by the summed squared
    window), the frequency and time axes the last two."""
    var fname = String("istft")
    if len(args) != 12:
        raise Error("TypeError: mojolearn.signal.istft takes (Zxx, fs, window, nperseg, noverlap, nfft, "
                    + "input_onesided, boundary, time_axis, freq_axis, scaling, device)")
    var route = _route(args[11], fname, context)
    var fs = _float(args[1], "fs", fname)
    if not _truth(args[6]):
        raise Error("ValueError: mojolearn.signal.istft: input_onesided=False is not available; pass the one-sided "
                    + "STFT of a real signal")
    var boundary = _truth(args[7])
    var b = _b()
    var psd: Bool
    if py_type(args[10]) is b.str and String(py=args[10]) == "spectrum":
        psd = False
    elif py_type(args[10]) is b.str and String(py=args[10]) == "psd":
        psd = True
    else:
        raise Error("ValueError: Parameter scaling=" + String(py_call(b.repr, args[10]))
                    + " not in ['spectrum', 'psd']!")
    var z = _admit_input(args[0], _WANT_COMPLEX_ONLY, False, fname, context)
    var rank = len(z.dims)
    if rank < 2:
        raise Error("ValueError: Input stft must be at least 2d!")
    var ta = _index(args[8], "time_axis", fname)
    var fa = _index(args[9], "freq_axis", fname)
    ta = ta + rank if ta < 0 else ta
    fa = fa + rank if fa < 0 else fa
    if ta == fa:
        raise Error("ValueError: Must specify differing time and frequency axes!")
    if ta != rank - 1 or fa != rank - 2:
        raise Error("ValueError: mojolearn.signal.istft: the frequency and time axes must be the last two "
                    + "(freq_axis=-2, time_axis=-1)")
    var nseg = z.dims[rank - 1]
    var nfreq = z.dims[rank - 2]
    var lines = 1
    var lead = List[Int]()
    for i in range(rank - 2):  # driver-loop: over the leading axes
        lines *= z.dims[i]
        lead.append(z.dims[i])
    var nperseg = 2 * (nfreq - 1) if args[3] is None else _index(args[3], "nperseg", fname)
    if nperseg < 1:
        raise Error("ValueError: nperseg must be a positive integer")
    var nfft = nperseg if args[5] is None else _index(args[5], "nfft", fname)
    if nfft < nperseg:
        raise Error("ValueError: nfft must be greater than or equal to nperseg.")
    var noverlap = nperseg // 2 if args[4] is None else _index(args[4], "noverlap", fname)
    if noverlap >= nperseg or noverlap < 0:
        raise Error("ValueError: noverlap must be less than nperseg.")
    var step = nperseg - noverlap
    var win: List[Float64]
    if _is_array_like(args[2]):
        win = _floats(args[2], "window", fname, context)
        if len(win) != nperseg:
            raise Error("ValueError: window must have length of nperseg")
    else:
        win = window_values(_window_spec(args[2], fname, context), nperseg, False)
    var s1 = Float64(0)
    var s2 = Float64(0)
    _scale_sums(win, s1, s2)
    var sc = sqrt64(m64(fs, s2)) if psd else s1
    var fac = List[Float64]()
    for i in range(nperseg):  # driver-loop: over the window's words
        fac.append(m64(win[i], sc))
    var full = nperseg + (nseg - 1) * step
    var crop = nperseg // 2 if boundary else 0
    var n_out = full - 2 * crop
    if n_out < 1:
        raise Error("ValueError: mojolearn.signal.istft: the inverse is empty after the boundary crop")
    var norm = List[Float64]()
    for j in range(n_out):  # driver-loop: over the output's positions (the norm table, host float64)
        var p = j + crop
        var acc = Float64(0)
        for s in range(nseg):  # the segments ascending
            var i = p - s * step
            if i >= 0 and i < nperseg:
                acc = acc + m64(win[i], win[i])
        norm.append(acc if acc > 1e-10 else Float64(1))
    var shape = lead.copy()
    shape.append(n_out)
    var y = admitted_unfilled(shape, "<f4", context)
    var job = SigJob()
    job.run_here = route.here
    job.image = route.image
    job.words = List[Int64](length=SIG_WORDS, fill=Int64(0))
    job.words[0] = Int64(SIG_OP_ISTFT)
    job.words[1] = Int64(z.buf.addr)
    job.words[2] = Int64(y.addr)
    job.words[7] = Int64(lines)
    job.words[8] = Int64(1)
    job.words[9] = Int64(nfreq)
    job.words[10] = Int64(n_out)
    job.words[11] = Int64(nseg)
    job.words[12] = Int64(nperseg)
    job.words[13] = Int64(step)
    job.words[14] = Int64(nfft)
    job.words[20] = Int64(crop)
    _set_tables(job, _f32(fac), List[Float32](), _f32(norm))
    var tlen = shape[0]
    var tv = List[Float64]()
    for i in range(tlen):  # driver-loop: scipy's time axis, arange(x.shape[0]) / fs
        tv.append(Float64(i) / fs)
    var tshape = List[Int]()
    tshape.append(tlen)
    job.result = Python.tuple(_array64(tv, tshape, context), y.keep)
    job.y = Optional[AdmittedBuf](y^)
    var held = AdmittedBuf(PythonObject(None), 0, List[Int]())
    swap(held, z.buf)
    job.x = Optional[AdmittedBuf](held^)
    return job^


# ---------------------------------------------------------------- wavelets (PyWavelets' names)


def _wavelet_order(value: PythonObject, fname: String) raises -> Int:
    var b = _b()
    if py_type(value) is not b.str:
        raise Error("TypeError: mojolearn.signal." + fname + ": wavelet must be a wavelet name (str), got "
                    + String(py_call(b.repr, value)))
    var name = String(py=value)
    var order = wavelet_order(name)
    if order == -1:
        raise Error("ValueError: Unknown wavelet name '" + name + "', check wavelist() for the list of available "
                    + "builtin wavelets.")
    if order == 0:
        raise Error("ValueError: mojolearn.signal." + fname + ": the wavelet '" + name + "' is not available (its "
                    + "filter is not derived here); the discrete wavelets are haar, db1 .. db8, sym2 and sym3")
    return order


def _wave_mode(value: PythonObject, fname: String) raises -> Int:
    """pywt's signal extension modes (and their short names)."""
    var s = _text(value, "mode", fname)
    if s == "zero" or s == "zpd":
        return SIG_EXT_ZERO
    if s == "constant" or s == "cpd":
        return SIG_EXT_CONSTANT
    if s == "symmetric" or s == "sym":
        return SIG_EXT_SYMMETRIC
    if s == "reflect":
        return SIG_EXT_REFLECT
    if s == "periodic" or s == "ppd":
        return SIG_EXT_PERIODIC
    if s == "antisymmetric":
        return SIG_EXT_ANTISYMMETRIC
    if s == "smooth" or s == "sp1" or s == "antireflect" or s == "periodization" or s == "per":
        raise Error("ValueError: mojolearn.signal." + fname + ": mode '" + s + "' is not available; the modes are "
                    + "zero, constant, symmetric, reflect, periodic and antisymmetric")
    raise Error("ValueError: Unknown mode name '" + s + "'.")


def _wave_job(route: _Route, f: WaveletFilters, dec: Bool) raises -> SigJob:
    """A wavelet job: the filters (float32) in its tables, no program yet."""
    var job = SigJob()
    job.run_here = route.here
    job.image = route.image
    job.tab_b = _f32(f.dec_lo if dec else f.rec_lo)
    job.tab_a = _f32(f.dec_hi if dec else f.rec_hi)
    job.held = Python.list()
    return job^


def _program(mut job: SigJob, op: Int, x: Int, y: Int, outer: Int, inner: Int, n: Int, n_out: Int, nc: Int) -> Int:
    """Append one program's words; returns its first word's index."""
    var at = len(job.words)
    for _ in range(SIG_WORDS):  # driver-loop: the program's words
        job.words.append(Int64(0))
    job.words[at] = Int64(op)
    job.words[at + 1] = Int64(x)
    job.words[at + 2] = Int64(y)
    job.words[at + 3] = Int64(Int(job.tab_b.unsafe_ptr()))
    job.words[at + 4] = Int64(Int(job.tab_a.unsafe_ptr()))
    job.words[at + 7] = Int64(outer)
    job.words[at + 8] = Int64(inner)
    job.words[at + 9] = Int64(n)
    job.words[at + 10] = Int64(n_out)
    job.words[at + 11] = Int64(nc)
    return at


def _dwt_level(mut job: SigJob, x: Int, dims: List[Int], axis: Int, outer: Int, inner: Int, flen: Int, mode: Int,
               context: PythonObject, mut ca: PythonObject, mut cd: PythonObject) raises -> List[Int]:
    """One dwt program from the array at `x` (shape `dims`): cA and cD new float32 Arrays (held by the job), their
    shape returned."""
    var n = dims[axis]
    var n_out = (n + flen - 1) // 2
    var shape = dims.copy()
    shape[axis] = n_out
    var a = admitted_unfilled(shape, "<f4", context)
    var d = admitted_unfilled(shape, "<f4", context)
    var at = _program(job, SIG_OP_DWT, x, a.addr, outer, inner, n, n_out, flen)
    job.words[at + 6] = Int64(d.addr)
    job.words[at + 12] = Int64(mode)
    ca = a.keep
    cd = d.keep
    _ = py_call(job.held.append, a.keep)
    _ = py_call(job.held.append, d.keep)
    return shape^


def _addr_of(array: PythonObject) raises -> Int:
    return Int(py=py_attr(array, "_addr"))


def _dwt(args: PythonObject, context: PythonObject) raises -> SigJob:
    """dwt(data, wavelet, mode, axis, device) -> (cA, cD)."""
    var fname = String("dwt")
    if len(args) != 5:
        raise Error("TypeError: mojolearn.signal.dwt takes (data, wavelet, mode, axis, device)")
    var route = _route(args[4], fname, context)
    var f = WaveletFilters(_wavelet_order(args[1], fname))
    var mode = _wave_mode(args[2], fname)
    var sig = _signal(args[0], args[3], fname, context)
    var job = _wave_job(route, f, True)
    var ca = PythonObject(None)
    var cd = PythonObject(None)
    _ = _dwt_level(job, sig.buf.addr, sig.dims, sig.axis, sig.outer, sig.inner, len(f.dec_lo), mode, context, ca, cd)
    job.result = Python.tuple(ca, cd)
    var held = AdmittedBuf(PythonObject(None), 0, List[Int]())
    swap(held, sig.buf)
    job.x = Optional[AdmittedBuf](held^)
    return job^


def _wavedec(args: PythonObject, context: PythonObject) raises -> SigJob:
    """wavedec(data, wavelet, mode, level, axis, device) -> [cA_n, cD_n, ..., cD_1]: one dwt program per level,
    each reading the previous level's cA (a driver loop over the levels)."""
    var fname = String("wavedec")
    if len(args) != 6:
        raise Error("TypeError: mojolearn.signal.wavedec takes (data, wavelet, mode, level, axis, device)")
    var route = _route(args[5], fname, context)
    var f = WaveletFilters(_wavelet_order(args[1], fname))
    var flen = len(f.dec_lo)
    var mode = _wave_mode(args[2], fname)
    var sig = _signal(args[0], args[4], fname, context)
    var level = dwt_max_level(sig.n, flen)
    if args[3] is not None:
        level = _index(args[3], "level", fname)
        if level < 0:
            raise Error("ValueError: Level value of " + String(level) + " is too low . Minimum level is 0.")
    var job = _wave_job(route, f, True)
    var details = Python.list()
    var x = sig.buf.addr
    var dims = sig.dims.copy()
    var approx = sig.buf.keep
    for _ in range(level):  # driver-loop: over the levels
        var ca = PythonObject(None)
        var cd = PythonObject(None)
        dims = _dwt_level(job, x, dims, sig.axis, sig.outer, sig.inner, flen, mode, context, ca, cd)
        _ = py_call(details.append, cd)
        approx = ca
        x = _addr_of(ca)
    var out = Python.list()
    _ = py_call(out.append, approx)
    for i in range(len(details) - 1, -1, -1):  # driver-loop: the details, coarsest first
        _ = py_call(out.append, details[i])
    job.result = out
    var held = AdmittedBuf(PythonObject(None), 0, List[Int]())
    swap(held, sig.buf)
    job.x = Optional[AdmittedBuf](held^)
    return job^


def _idwt_level(mut job: SigJob, a: Int, na: Int, d: Int, dims: List[Int], axis: Int, outer: Int, inner: Int,
                flen: Int, keep_len: Int, context: PythonObject) raises -> PythonObject:
    """One idwt program: cA at `a` (na words on the axis, the first n read), cD at `d` (shape `dims`, n on the
    axis); the output's first `keep_len` words (at most 2 n - flen + 2) into a new Array, returned."""
    var n = dims[axis]
    var shape = dims.copy()
    shape[axis] = keep_len
    var y = admitted_unfilled(shape, "<f4", context)
    var at = _program(job, SIG_OP_IDWT, a, y.addr, outer, inner, n, keep_len, flen)
    job.words[at + 5] = Int64(d)
    job.words[at + 13] = Int64(na)
    _ = py_call(job.held.append, y.keep)
    return y.keep


def _coef_in(value: PythonObject, axis_word: PythonObject, fname: String, context: PythonObject,
             mut job: SigJob) raises -> _Signal:
    """A coefficient array, admitted as float32 and held by the job."""
    var sig = _signal(value, axis_word, fname, context)
    _ = py_call(job.held.append, sig.buf.keep)
    return sig^


def _same_but_axis(a: List[Int], b: List[Int], axis: Int) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # driver-loop: over the shape words
        if i != axis and a[i] != b[i]:
            return False
    return True


def _idwt(args: PythonObject, context: PythonObject) raises -> SigJob:
    """idwt(cA, cD, wavelet, mode, axis, device): either coefficient may be None (zeros of the other's shape)."""
    var fname = String("idwt")
    if len(args) != 6:
        raise Error("TypeError: mojolearn.signal.idwt takes (cA, cD, wavelet, mode, axis, device)")
    var route = _route(args[5], fname, context)
    var f = WaveletFilters(_wavelet_order(args[2], fname))
    _ = _wave_mode(args[3], fname)
    if args[0] is None and args[1] is None:
        raise Error("ValueError: At least one coefficient parameter must be specified.")
    var job = _wave_job(route, f, False)
    var given = args[0] if args[0] is not None else args[1]
    var one = _coef_in(given, args[4], fname, context, job)
    var other_addr: Int
    if (args[0] is None) or (args[1] is None):
        var z = admitted_zeros(one.dims, "<f4", context)
        other_addr = z.addr
        _ = py_call(job.held.append, z.keep)
    else:
        var two = _coef_in(args[1], args[4], fname, context, job)
        if len(two.dims) != len(one.dims) or not _same_but_axis(one.dims, two.dims, -1) or two.n != one.n:
            raise Error("ValueError: Mismatch in shape of approximation and detail coefficients.")
        other_addr = two.buf.addr
    var a_addr = one.buf.addr if args[0] is not None else other_addr
    var d_addr = other_addr if args[0] is not None else one.buf.addr
    var flen = len(f.rec_lo)
    var full = 2 * one.n - flen + 2
    if full < 1:
        raise Error("ValueError: mojolearn.signal.idwt: the coefficients are shorter than the filter")
    job.result = _idwt_level(job, a_addr, one.n, d_addr, one.dims, one.axis, one.outer, one.inner, flen, full, context)
    return job^


def _waverec(args: PythonObject, context: PythonObject) raises -> SigJob:
    """waverec(coeffs, wavelet, mode, axis, device): idwt from the coarsest level up (one program each); a cA one
    longer than its cD is read without its last word, as pywt crops it."""
    var fname = String("waverec")
    if len(args) != 5:
        raise Error("TypeError: mojolearn.signal.waverec takes (coeffs, wavelet, mode, axis, device)")
    var route = _route(args[4], fname, context)
    var b = _b()
    var coeffs = args[0]
    if py_type(coeffs) is not b.list and py_type(coeffs) is not b.tuple:
        raise Error("ValueError: Expected sequence of coefficient arrays.")
    if len(coeffs) < 1:
        raise Error("ValueError: Coefficient list too short (minimum 1 arrays required).")
    var f = WaveletFilters(_wavelet_order(args[1], fname))
    _ = _wave_mode(args[2], fname)
    var flen = len(f.rec_lo)
    var job = _wave_job(route, f, False)
    var a = _coef_in(coeffs[0], args[3], fname, context, job)
    if len(coeffs) == 1:
        job.result = coeffs[0]
        return job^
    var a_addr = a.buf.addr
    var a_len = a.n
    var a_dims = a.dims.copy()
    var result = a.buf.keep
    for i in range(1, len(coeffs)):  # driver-loop: over the levels, coarsest first
        if coeffs[i] is None:
            raise Error("ValueError: mojolearn.signal.waverec: a detail coefficient of None is not available")
        var d = _coef_in(coeffs[i], args[3], fname, context, job)
        if not _same_but_axis(a_dims, d.dims, d.axis) or (a_len != d.n and a_len != d.n + 1):
            raise Error("ValueError: coefficient shape mismatch")
        var full = 2 * d.n - flen + 2
        result = _idwt_level(job, a_addr, a_len, d.buf.addr, d.dims, d.axis, d.outer, d.inner, flen, full, context)
        a_addr = _addr_of(result)
        a_len = full
        a_dims = d.dims.copy()
        a_dims[d.axis] = full
    job.result = result
    return job^


def _wp_decompose(args: PythonObject, context: PythonObject) raises -> SigJob:
    """WaveletPacket(data, wavelet, mode, maxlevel, axis, device, node_class): every node to maxlevel (default
    dwt_max_level), level by level, each node's dwt one program; returns (maxlevel, {path: array}, [lengths per
    level], {path: node}), the last the public node holders (the root "" holding `data`), made here in PACK
    (lane no-python-runtime, 2026-12-02: was a Python comprehension over the returned paths)."""
    var fname = String("WaveletPacket")
    if len(args) != 7:
        raise Error("TypeError: mojolearn.signal.WaveletPacket takes (data, wavelet, mode, maxlevel, axis, device, "
                    + "node_class)")
    var node_class = args[6]
    var route = _route(args[5], fname, context)
    var f = WaveletFilters(_wavelet_order(args[1], fname))
    var flen = len(f.dec_lo)
    var mode = _wave_mode(args[2], fname)
    var sig = _signal(args[0], args[4], fname, context)
    var maxlevel = dwt_max_level(sig.n, flen)
    if args[3] is not None:
        maxlevel = _index(args[3], "maxlevel", fname)
        if maxlevel < 0:
            raise Error("ValueError: maxlevel must be a non-negative integer")
    var job = _wave_job(route, f, True)
    var nodes = Python.dict()
    var holders = Python.dict()
    py_setitem(holders, PythonObject(String("")), _wp_node(node_class, String(""), String(""), 0, args[0]))
    var lengths = Python.list()
    _ = py_call(lengths.append, PythonObject(sig.n))
    var paths = List[String]()
    var addrs = List[Int]()
    paths.append(String(""))
    addrs.append(sig.buf.addr)
    var dims = sig.dims.copy()
    for lv in range(maxlevel):  # driver-loop: over the levels
        var next_paths = List[String]()
        var next_addrs = List[Int]()
        var next_dims = dims.copy()
        for i in range(len(paths)):  # driver-loop: over the level's nodes, natural order
            var ca = PythonObject(None)
            var cd = PythonObject(None)
            next_dims = _dwt_level(job, addrs[i], dims, sig.axis, sig.outer, sig.inner, flen, mode, context, ca, cd)
            py_setitem(nodes, PythonObject(paths[i] + "a"), ca)
            py_setitem(nodes, PythonObject(paths[i] + "d"), cd)
            py_setitem(holders, PythonObject(paths[i] + "a"), _wp_node(node_class, paths[i] + "a", "a", lv + 1, ca))
            py_setitem(holders, PythonObject(paths[i] + "d"), _wp_node(node_class, paths[i] + "d", "d", lv + 1, cd))
            next_paths.append(paths[i] + "a")
            next_paths.append(paths[i] + "d")
            next_addrs.append(_addr_of(ca))
            next_addrs.append(_addr_of(cd))
        dims = next_dims^
        _ = py_call(lengths.append, PythonObject(dims[sig.axis]))
        paths = next_paths^
        addrs = next_addrs^
    job.result = Python.tuple(PythonObject(maxlevel), nodes, lengths, holders)
    var held = AdmittedBuf(PythonObject(None), 0, List[Int]())
    swap(held, sig.buf)
    job.x = Optional[AdmittedBuf](held^)
    return job^


def _wp_node(node_class: PythonObject, path: String, name: String, level: Int,
             data: PythonObject) raises -> PythonObject:
    """PACK: one public node holder (`path`, `node_name`, `level`, `data`), made by `object.__new__` of the node
    class and plain attribute sets: no Python code of the class runs."""
    var b = _b()
    var node = py_call(b.object.__new__, node_class)
    py_setattr(node, "path", PythonObject(path))
    py_setattr(node, "node_name", PythonObject(name))
    py_setattr(node, "level", PythonObject(level))
    py_setattr(node, "data", data)
    return node


def _wp_paths(level: Int, freq: Bool) -> List[String]:
    """The paths of one level: natural order ("aa", "ad", "da", "dd") or pywt's frequency (Gray-code) order."""
    var paths: List[String] = ["a", "d"]
    for _ in range(level - 1):  # driver-loop: over the levels (path names, metadata)
        var grown = List[String]()
        if not freq:
            for i in range(len(paths)):  # driver-loop: over the level's paths
                grown.append(paths[i] + "a")
                grown.append(paths[i] + "d")
        else:
            for i in range(len(paths)):  # driver-loop: over the level's paths
                grown.append("a" + paths[i])
            for i in range(len(paths) - 1, -1, -1):  # driver-loop: over the level's paths, reversed
                grown.append("d" + paths[i])
        paths = grown^
    return paths^


def _wp_level(args: PythonObject) raises -> SigJob:
    """WaveletPacket.get_level: args = (holders, maxlevel, level, order); the nodes of `level` in natural or
    frequency order, with pywt's refusals (lane no-python-runtime, 2026-12-02: was a Python loop and checks)."""
    var fname = String("WaveletPacket.get_level")
    if len(args) != 4:
        raise Error("TypeError: mojolearn.signal.WaveletPacket.get_level takes (holders, maxlevel, level, order)")
    var b = _b()
    var order = args[3]
    var freq = False
    if py_type(order) is b.str and String(py=order) == "freq":
        freq = True
    elif not (py_type(order) is b.str and String(py=order) == "natural"):
        raise Error("ValueError: Invalid order: " + String(py_call(b.str, order)))
    var maxlevel = Int(py=args[1])
    var level = _index(args[2], "level", fname)
    if level < 1 or level > maxlevel:
        raise Error("ValueError: The level must be between 1 and maxlevel=" + String(maxlevel) + ", got "
                    + String(level))
    var paths = _wp_paths(level, freq)
    var holders = args[0]
    var out = Python.list()
    for i in range(len(paths)):  # driver-loop: over the level's nodes (PACK)
        _ = py_call(out.append, py_item(holders, PythonObject(paths[i])))
    var job = SigJob()
    job.result = out
    return job^


def _wp_missing(args: PythonObject) raises -> SigJob:
    """WaveletPacket[path] for a path the tree does not hold: args = (path, maxlevel); pywt's refusal."""
    if len(args) != 2:
        raise Error("TypeError: mojolearn.signal.WaveletPacket.__getitem__ takes (path, maxlevel)")
    raise Error("IndexError: Path " + String(py_call(_b().repr, args[0])) + " is not a node of this tree (maxlevel "
                + String(py_call(_b().str, args[1])) + ")")


def _wp_reconstruct(args: PythonObject, context: PythonObject) raises -> SigJob:
    """WaveletPacket.reconstruct: args = (holders, maxlevel, lengths per level, wavelet, mode, axis, device, update,
    tree); the leaves at maxlevel in natural order (read from the holders here, lane no-python-runtime,
    2026-12-02), idwt of each pair of siblings, bottom up, each parent cropped to its level's length (pywt's
    Node._reconstruct). maxlevel 0 returns the root's data. With `update`, PACK sets the result as `data` on the
    tree and its root node."""
    var fname = String("WaveletPacket.reconstruct")
    if len(args) != 9:
        raise Error("TypeError: mojolearn.signal.WaveletPacket.reconstruct takes (holders, maxlevel, lengths, "
                    + "wavelet, mode, axis, device, update, tree)")
    var holders = args[0]
    var maxlevel = Int(py=args[1])
    if maxlevel == 0:
        var root = SigJob()
        root.result = py_attr(args[8], "data")
        return root^
    var route = _route(args[6], fname, context)
    var f = WaveletFilters(_wavelet_order(args[3], fname))
    _ = _wave_mode(args[4], fname)
    var flen = len(f.rec_lo)
    var job = _wave_job(route, f, False)
    var leaves = Python.list()
    var natural = _wp_paths(maxlevel, False)
    for i in range(len(natural)):  # driver-loop: over the leaves, natural order
        _ = py_call(leaves.append, py_attr(py_item(holders, PythonObject(natural[i])), "data"))
    var lengths = args[2]
    var axis_word = args[5]
    if _truth(args[7]):
        job.post = 2
        job.owners = Python.list()
        _ = py_call(job.owners.append, args[8])
        _ = py_call(job.owners.append, py_item(holders, PythonObject(String(""))))
    var levels = len(lengths) - 1
    if levels < 1 or len(leaves) != (1 << levels):
        raise Error("ValueError: mojolearn.signal.WaveletPacket.reconstruct: a full tree of 2**maxlevel leaves is "
                    + "needed")
    var addrs = List[Int]()
    var dims = List[Int]()
    var axis = 0
    var outer = 1
    var inner = 1
    for i in range(len(leaves)):  # driver-loop: over the leaves
        var leaf = _coef_in(leaves[i], axis_word, fname, context, job)
        addrs.append(leaf.buf.addr)
        dims = leaf.dims.copy()
        axis = leaf.axis
        outer = leaf.outer
        inner = leaf.inner
    var result = PythonObject(None)
    for lv in range(levels, 0, -1):  # driver-loop: over the levels, bottom up
        var parent_len = Int(py=lengths[lv - 1])
        var ups = List[Int]()
        for i in range(len(addrs) // 2):  # driver-loop: over the level's sibling pairs
            var full = 2 * dims[axis] - flen + 2
            result = _idwt_level(job, addrs[2 * i], dims[axis], addrs[2 * i + 1], dims, axis, outer, inner, flen,
                                 min(parent_len, full), context)
            ups.append(_addr_of(result))
        dims[axis] = min(parent_len, 2 * dims[axis] - flen + 2)
        addrs = ups^
    job.result = result
    return job^


def _cwt(args: PythonObject, context: PythonObject) raises -> SigJob:
    """cwt(data, scales, wavelet, sampling_period, method, axis, device) -> (coefs float32 (len(scales),) +
    data.shape, frequencies float64): one program per scale (a driver loop over the scales)."""
    var fname = String("cwt")
    if len(args) != 7:
        raise Error("TypeError: mojolearn.signal.cwt takes (data, scales, wavelet, sampling_period, method, axis, "
                    + "device)")
    var route = _route(args[6], fname, context)
    var b = _b()
    if py_type(args[2]) is not b.str:
        raise Error("TypeError: mojolearn.signal.cwt: wavelet must be a wavelet name (str)")
    var kind = cwt_kind(String(py=args[2]))
    if kind == 0:
        raise Error("ValueError: mojolearn.signal.cwt: the wavelet '" + String(py=args[2]) + "' is not available; "
                    + "the continuous wavelets are morl and mexh")
    var method = _text(args[4], "method", fname)
    if method != "conv":
        raise Error("ValueError: mojolearn.signal.cwt: method='" + method + "' is not available; use method='conv'")
    var period = _float(args[3], "sampling_period", fname)
    var scales = _floats(args[1], "scales", fname, context)
    if len(scales) == 0:
        raise Error("ValueError: mojolearn.signal.cwt: scales must not be empty")
    for i in range(len(scales)):  # driver-loop: over the scales
        if not (scales[i] > Float64(0)):
            raise Error("ValueError: `scales` must only include positive values")
    var sig = _signal(args[0], args[5], fname, context)
    var tables = CwtTables(kind)
    var job = SigJob()
    job.run_here = route.here
    job.image = route.image
    job.held = Python.list()
    var shape = List[Int]()
    shape.append(len(scales))
    for i in range(len(sig.dims)):  # driver-loop: over the shape words
        shape.append(sig.dims[i])
    var out = admitted_unfilled(shape, "<f4", context)
    var per = sig.outer * sig.n * sig.inner
    for si in range(len(scales)):  # driver-loop: over the scales
        var taps = cwt_taps(tables, scales[si])
        if len(taps) < 2:
            raise Error("ValueError: Selected scale of " + String(scales[si]) + " too small.")
        job.tabs.append(_f32(taps))
    var freqs = List[Float64]()
    for si in range(len(scales)):  # driver-loop: over the scales
        var m = len(job.tabs[si])
        var at = len(job.words)
        for _ in range(SIG_WORDS):  # driver-loop: the program's words
            job.words.append(Int64(0))
        job.words[at] = Int64(SIG_OP_CWT)
        job.words[at + 1] = Int64(sig.buf.addr)
        job.words[at + 2] = Int64(out.addr + 4 * per * si)
        job.words[at + 3] = Int64(Int(job.tabs[si].unsafe_ptr()))
        job.words[at + 7] = Int64(sig.outer)
        job.words[at + 8] = Int64(sig.inner)
        job.words[at + 9] = Int64(sig.n)
        job.words[at + 10] = Int64(sig.n)
        job.words[at + 11] = Int64(m)
        job.words[at + 12] = Int64((m - 2) // 2)
        job.words[at + 18] = Int64(Int(bitcast[DType.uint32](Float32(-sqrt64(scales[si])))))
        freqs.append(tables.central / scales[si] / period)
    var fshape = List[Int]()
    fshape.append(len(scales))
    job.result = Python.tuple(out.keep, _array64(freqs, fshape, context))
    job.y = Optional[AdmittedBuf](out^)
    var held = AdmittedBuf(PythonObject(None), 0, List[Int]())
    swap(held, sig.buf)
    job.x = Optional[AdmittedBuf](held^)
    return job^


# ---------------------------------------------------------------- change points


def _cusum(args: PythonObject, context: PythonObject) raises -> SigJob:
    """cusum(x, target, k, axis, device) -> (s_pos, s_neg), Page's two-sided tabular CUSUM along `axis`."""
    var fname = String("cusum")
    if len(args) != 5:
        raise Error("TypeError: mojolearn.signal.cusum takes (x, target, k, axis, device)")
    var route = _route(args[4], fname, context)
    var target = Float32(_float(args[1], "target", fname))
    var k = Float32(_float(args[2], "k", fname))
    var sig = _signal(args[0], args[3], fname, context)
    var neg = admitted_unfilled(sig.dims, "<f4", context)
    var n = sig.n
    var job = _filter_job(SIG_OP_CUSUM, route, sig^, n, 1, context)
    job.words[6] = Int64(neg.addr)
    job.words[18] = Int64(Int(bitcast[DType.uint32](target)))
    job.words[19] = Int64(Int(bitcast[DType.uint32](k)))
    job.result = Python.tuple(job.result, neg.keep)
    job.zf = Optional[AdmittedBuf](neg^)
    return job^


def _samples64(value: PythonObject, fname: String, context: PythonObject, mut n: Int, mut d: Int) raises -> AdmittedBuf:
    """A change-point signal as float64 C-order words: shape (n,) or (n, d)."""
    var buf = admit_typed(value, "<f8", -1, "signal", context)
    if len(buf.shape) == 1:
        n = buf.shape[0]
        d = 1
    elif len(buf.shape) == 2:
        n = buf.shape[0]
        d = buf.shape[1]
    else:
        raise Error("ValueError: mojolearn.signal." + fname + ": the signal must be 1-D or 2-D (n_samples, "
                    + "n_features), got shape " + shape_text(buf.shape))
    return buf^


def _pelt_fit(args: PythonObject, context: PythonObject) raises -> SigJob:
    """Pelt(...).fit(signal): args = (signal, model, custom_cost, params, min_size, jump, device); the signal
    admitted as float64 (returned, kept by the object)."""
    var fname = String("Pelt")
    if len(args) != 7:
        raise Error("TypeError: mojolearn.signal.Pelt.fit takes (signal, model, custom_cost, params, min_size, jump, "
                    + "device)")
    var route = _route(args[6], fname, context)
    var model = _text(args[1], "model", fname)
    if model != "l2":
        raise Error("ValueError: mojolearn.signal.Pelt: model='" + model + "' is not available; use model='l2'")
    if args[2] is not None or args[3] is not None:
        raise Error("TypeError: mojolearn.signal.Pelt: custom_cost and params are not available (a Python cost is "
                    + "never called during the computation); use model='l2'")
    if _index(args[4], "min_size", fname) < 1 or _index(args[5], "jump", fname) < 1:
        raise Error("ValueError: mojolearn.signal.Pelt: min_size and jump must be positive integers")
    var n = 0
    var d = 0
    var buf = _samples64(args[0], fname, context, n, d)
    return _design_job(route, buf.keep)


def _pelt_predict(args: PythonObject, context: PythonObject) raises -> SigJob:
    """Pelt.predict(pen): args = (signal (float64, from fit), min_size, jump, pen, device) -> the sorted
    breakpoints, the last one n (ruptures' list of ints)."""
    var fname = String("Pelt")
    if len(args) != 5:
        raise Error("TypeError: mojolearn.signal.Pelt.predict takes (signal, min_size, jump, pen, device)")
    # The fitted-state refusal (lane no-python-runtime, 2026-12-02: was a Python check in Pelt.predict)
    if args[0] is None:
        raise Error("ValueError: Pelt.predict: call fit(signal) first")
    var route = _route(args[4], fname, context)
    var min_size = _index(args[1], "min_size", fname)
    var jump = _index(args[2], "jump", fname)
    var pen = _float(args[3], "pen", fname)
    if not (pen >= Float64(0)):
        raise Error("ValueError: mojolearn.signal.Pelt.predict: pen must be a non-negative number")
    var n = 0
    var d = 0
    var buf = _samples64(args[0], fname, context, n, d)
    if n < min_size:
        raise Error("ValueError: mojolearn.signal.Pelt: the signal has fewer samples than min_size")
    var shape = List[Int]()
    shape.append(n + 1)
    var out = admitted_unfilled(shape, "<i8", context)
    var job = SigJob()
    job.run_here = route.here
    job.image = route.image
    job.words = List[Int64](length=SIG_WORDS, fill=Int64(0))
    job.words[0] = Int64(SIG_OP_PELT)
    job.words[1] = Int64(buf.addr)
    job.words[2] = Int64(out.addr)
    job.words[7] = Int64(1)
    job.words[8] = Int64(1)
    job.words[9] = Int64(n)
    job.words[10] = Int64(n)
    job.words[11] = Int64(d)
    job.words[12] = Int64(min_size)
    job.words[13] = Int64(jump)
    job.words[19] = Int64(Int(bitcast[DType.uint64](pen)))
    job.post = 1
    job.post_addr = out.addr
    job.y = Optional[AdmittedBuf](out^)
    job.x = Optional[AdmittedBuf](buf^)
    return job^


def _bocpd(args: PythonObject, context: PythonObject) raises -> SigJob:
    """online_changepoint_detection(data, lam, alpha, beta, kappa, mu, device) -> (R, maxes)."""
    var fname = String("online_changepoint_detection")
    if len(args) != 7:
        raise Error("TypeError: mojolearn.signal.online_changepoint_detection takes (data, lam, alpha, beta, kappa, "
                    + "mu, device)")
    var route = _route(args[6], fname, context)
    var lam = _float(args[1], "lam", fname)
    var alpha = _float(args[2], "alpha", fname)
    var beta = _float(args[3], "beta", fname)
    var kappa = _float(args[4], "kappa", fname)
    var mu = _float(args[5], "mu", fname)
    if not (lam >= Float64(1)) or not (alpha > Float64(0)) or not (beta > Float64(0)) or not (kappa > Float64(0)):
        raise Error("ValueError: mojolearn.signal.online_changepoint_detection: lam must be at least 1 and alpha, "
                    + "beta, kappa positive")
    var n = 0
    var d = 0
    var buf = _samples64(args[0], fname, context, n, d)
    if d != 1:
        raise Error("ValueError: mojolearn.signal.online_changepoint_detection: data must be one-dimensional")
    if (n + 1) * (n + 1) > (1 << 28):
        raise Error("ValueError: mojolearn.signal.online_changepoint_detection: the (n + 1) x (n + 1) run-length "
                    + "matrix of " + String(n) + " samples needs more than 2**28 words")
    var rshape = List[Int]()
    rshape.append(n + 1)
    rshape.append(n + 1)
    var r = admitted_unfilled(rshape, "<f8", context)
    var mshape = List[Int]()
    mshape.append(n + 1)
    var maxes = admitted_unfilled(mshape, "<i8", context)
    var job = SigJob()
    job.run_here = route.here
    job.image = route.image
    job.words = List[Int64](length=SIG_WORDS, fill=Int64(0))
    job.words[0] = Int64(SIG_OP_BOCPD)
    job.words[1] = Int64(buf.addr)
    job.words[2] = Int64(r.addr)
    job.words[6] = Int64(maxes.addr)
    job.words[7] = Int64(1)
    job.words[8] = Int64(1)
    job.words[9] = Int64(n)
    job.words[10] = Int64(n)
    job.words[11] = Int64(1)
    job.words[19] = Int64(Int(bitcast[DType.uint64](lam)))
    job.words[20] = Int64(Int(bitcast[DType.uint64](alpha)))
    job.words[21] = Int64(Int(bitcast[DType.uint64](beta)))
    job.words[22] = Int64(Int(bitcast[DType.uint64](kappa)))
    job.words[23] = Int64(Int(bitcast[DType.uint64](mu)))
    job.result = Python.tuple(r.keep, maxes.keep)
    job.y = Optional[AdmittedBuf](r^)
    job.zf = Optional[AdmittedBuf](maxes^)
    job.x = Optional[AdmittedBuf](buf^)
    return job^


# ---------------------------------------------------------------- the entry's two halves


def x_signal_prepare(call: PythonObject) raises -> SigJob:
    """UNPACK of `x_signal_call(op, args, context)`: the job of one public call."""
    if len(call) != 3:
        raise Error("TypeError: x_signal_call takes (op, args, context)")
    var op = Int(py=call[0])
    var args = call[1]
    var context = call[2]
    # The tree's metadata reads (no array admitted, no program): before the NumPy connection
    if op == SIG_DOOR_WP_LEVEL:
        return _wp_level(args)
    if op == SIG_DOOR_WP_MISSING:
        return _wp_missing(args)
    # NumPy's types join the shared context's admission tuples on the first call after NumPy is loaded (the
    # same call the FFT and image doors make)
    classical_connect_numpy(context)
    if op == SIG_DOOR_LFILTER:
        return _lfilter(args, context)
    if op == SIG_DOOR_SOSFILT:
        return _sosfilt(args, context)
    if op == SIG_DOOR_FILTFILT:
        return _filtfilt(args, context)
    if op == SIG_DOOR_SOSFILTFILT:
        return _sosfiltfilt(args, context)
    if op == SIG_DOOR_UPFIRDN:
        return _upfirdn(args, context)
    if op == SIG_DOOR_RESAMPLE_POLY:
        return _resample_poly(args, context)
    if op == SIG_DOOR_GET_WINDOW:
        return _get_window(args, context)
    if op == SIG_DOOR_FIRWIN:
        return _firwin(args, context)
    if op == SIG_DOOR_IIRFILTER:
        return _iirfilter(args, context)
    if op == SIG_DOOR_LFILTER_ZI:
        return _lfilter_zi(args, context)
    if op == SIG_DOOR_SOSFILT_ZI:
        return _sosfilt_zi(args, context)
    if op == SIG_DOOR_WELCH:
        return _welch(args, context)
    if op == SIG_DOOR_PERIODOGRAM:
        return _periodogram(args, context)
    if op == SIG_DOOR_STFT:
        return _stft(args, context)
    if op == SIG_DOOR_ISTFT:
        return _istft(args, context)
    if op == SIG_DOOR_SPECTROGRAM:
        return _spectrogram(args, context)
    if op == SIG_DOOR_CSD:
        return _csd(args, context)
    if op == SIG_DOOR_DWT:
        return _dwt(args, context)
    if op == SIG_DOOR_IDWT:
        return _idwt(args, context)
    if op == SIG_DOOR_WAVEDEC:
        return _wavedec(args, context)
    if op == SIG_DOOR_WAVEREC:
        return _waverec(args, context)
    if op == SIG_DOOR_WP_DECOMPOSE:
        return _wp_decompose(args, context)
    if op == SIG_DOOR_WP_RECONSTRUCT:
        return _wp_reconstruct(args, context)
    if op == SIG_DOOR_CWT:
        return _cwt(args, context)
    if op == SIG_DOOR_CUSUM:
        return _cusum(args, context)
    if op == SIG_DOOR_PELT_FIT:
        return _pelt_fit(args, context)
    if op == SIG_DOOR_PELT_PREDICT:
        return _pelt_predict(args, context)
    if op == SIG_DOOR_BOCPD:
        return _bocpd(args, context)
    raise Error("RuntimeError: mojolearn.signal: unknown operation " + String(op))


def x_signal_finish(var job: SigJob) raises -> PythonObject:
    """PACK: the call's result (PELT: the list of breakpoints RUN wrote as Int64 words); the buffers RUN read are
    released here, after it."""
    var result = job.result
    if job.post == 1:
        var words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=job.post_addr)
        result = Python.list()
        for i in range(Int(words.unsafe_load(0))):  # driver-loop: over the breakpoints (PACK)
            _ = py_call(result.append, PythonObject(Int(words.unsafe_load(i + 1))))
    elif job.post == 2:
        for i in range(len(job.owners)):  # driver-loop: over the tree and its root node (PACK)
            py_setattr(job.owners[i], "data", result)
    elif job.post == 3:
        # a design (lane gpu-owed-2): its status word in scipy's words, then an IIR design's form
        design_error(Int(job.status[0]))
        if job.design_form >= 0:
            result = _iir_pack(job)
    _ = job^
    return result


def x_signal_python_error(error: Error) -> PyObjectPtr:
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
    if message.startswith("IndexError:"):
        return raise_python_exception(error_without_class(error, "IndexError"), ExceptionType("PyExc_IndexError"))
    return raise_python_exception(error_without_class(error, "ValueError"), ExceptionType.ValueError)
