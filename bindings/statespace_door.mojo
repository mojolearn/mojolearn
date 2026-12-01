# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The door of `mojolearn.statespace` (lane nf-kalman, 2026-12-01): ONE native call per public method.

`x_statespace_call(op, args, context)` is the C entry of both state-space bindings (`_mojolearn_x_statespace`, the
GPU image, and `_mojolearn_x_statespace_host`, the CPU image; each registers its `x_statespace_c`).
python/mojolearn/statespace.py connects the selected tier's entry once, at import; every public method is one call
of it with an operation code (`SSD_*` below, the Python module's literals) and its arguments. The entry is
`ss_prepare` (UNPACK, this file), RUN, then `ss_finish` (PACK, this file):

UNPACK (this file, the only place a Python object is read): the estimator's constructor fields (pykalman's names,
defaults and refusals), the observations (float32 C order, converted once natively when given in another dtype; a
NaN marks a missing observation, an infinity is refused; numpy masked arrays are refused with the NaN form named),
the model arrays (shared, or per filter with a leading axis of the batch; the defaults of pykalman made here as
words), the `device` word (core/function_device.mojo) and from it the image that runs the work. The request is
written as Int64 words (statespace/request.mojo).
RUN is typed Mojo only, the GIL released: in the image this entry belongs to when the call's device and numeric
mode select it, else through the selected image's `x_statespace_run(words, count)`.
PACK returns the new Arrays (or the float / Array of log-likelihoods).

The batch: observations of shape (n_timesteps, n_dim_obs) are one filter, (n_filters, n_timesteps, n_dim_obs) are
n_filters independent filters; a one-dimensional input is one filter of scalar observations. Results drop the
filter axis for a single filter, as pykalman returns them.
No module state.
"""
from std.python import Python, PythonObject
from std.python._cpython import PyObjectPtr
from std.python.bindings import ExceptionType, raise_python_exception
from bindings.native_error_class import error_without_class
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_call, py_type
from bindings.py_attr import py_attr
from bindings.tensor_view import shape_text
from bindings.admitted_input_unpack import (
    AdmittedBuf, AdmittedTypedPin, admit_view, admitted_typed_c, admitted_unfilled,
)
from bindings.admitted_input_run import admitted_view_kind
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.host_finite_scan import host_all_finite_f32, host_any_inf_f32
from providers.python.function_device_boundary_door import function_device_admit
from providers.python.estimator_binding_pyapi_door import estimator_binding_device, _selected_mode
from statespace.request import (
    KalmanRequest, SS_OP_FILTER, SS_OP_SMOOTH, SS_OP_LOGLIK, SS_OP_INFO, SS_KIND_LINEAR, SS_KIND_EKF, SS_KIND_UKF,
    SS_TM_CV, SS_TM_CT, SS_OM_POS, SS_OM_RB, SS_MAX_DIM, ss_bucket, ss_request_words, f32_bits,
)

# The operation codes python/mojolearn/statespace.py passes (literals there, in this order).
comptime SSD_KF_FILTER = 1
comptime SSD_KF_SMOOTH = 2
comptime SSD_KF_LOGLIK = 3
comptime SSD_KF_INFO = 4
comptime SSD_NL_FILTER = 5
comptime SSD_NL_LOGLIK = 6

#: The binding name the image of a call is selected under (python/mojolearn/statespace.py connects it at import).
comptime _SS_BINDING = "_mojolearn_x_statespace"
comptime _OWN_MODE = "identical" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "fast"  # as x_fft_door.mojo

# the defaults of a model array (pykalman's)
comptime _DEF_IDENTITY = 0
comptime _DEF_ZERO = 1

# the input slots a job keeps alive across RUN
comptime _IN_X = 0
comptime _IN_F = 1
comptime _IN_H = 2
comptime _IN_Q = 3
comptime _IN_R = 4
comptime _IN_BO = 5
comptime _IN_DOF = 6
comptime _IN_X0 = 7
comptime _IN_P0 = 8
comptime _IN_IV0 = 9
comptime _IN_IM0 = 10


def _b() raises -> PythonObject:
    return native_loaded_module("builtins")


# ---------------------------------------------------------------- the job (UNPACK's product, RUN's input)


struct SsJob(Movable):
    """One public call between UNPACK and PACK: the request words, where RUN runs, every buffer kept alive across
    RUN (the admitted inputs, the defaults made here, the outputs) and what PACK returns."""
    var words: List[Int64]
    var run_here: Bool
    var image: PythonObject
    var single: Bool
    var loglik: Bool
    var nf: Int
    var in0: Optional[AdmittedBuf]
    var in1: Optional[AdmittedBuf]
    var in2: Optional[AdmittedBuf]
    var in3: Optional[AdmittedBuf]
    var in4: Optional[AdmittedBuf]
    var in5: Optional[AdmittedBuf]
    var in6: Optional[AdmittedBuf]
    var in7: Optional[AdmittedBuf]
    var in8: Optional[AdmittedBuf]
    var in9: Optional[AdmittedBuf]
    var in10: Optional[AdmittedBuf]
    var out_mean: Optional[AdmittedBuf]
    var out_cov: Optional[AdmittedBuf]
    var out_ll: Optional[AdmittedBuf]
    var defaults: List[List[Float32]]
    var status: List[Int32]
    var ll_one: List[Float32]

    def __init__(out self):
        self.words = List[Int64]()
        self.run_here = True
        self.image = PythonObject(None)
        self.single = True
        self.loglik = False
        self.nf = 1
        self.in0 = None
        self.in1 = None
        self.in2 = None
        self.in3 = None
        self.in4 = None
        self.in5 = None
        self.in6 = None
        self.in7 = None
        self.in8 = None
        self.in9 = None
        self.in10 = None
        self.out_mean = None
        self.out_cov = None
        self.out_ll = None
        self.defaults = List[List[Float32]]()
        self.status = List[Int32]()
        self.ll_one = List[Float32]()

    def words_addr(self) -> Int:
        return Int(self.words.unsafe_ptr())

    def keep_in(mut self, which: Int, var buf: AdmittedBuf):
        if which == _IN_X:
            self.in0 = Optional[AdmittedBuf](buf^)
        elif which == _IN_F:
            self.in1 = Optional[AdmittedBuf](buf^)
        elif which == _IN_H:
            self.in2 = Optional[AdmittedBuf](buf^)
        elif which == _IN_Q:
            self.in3 = Optional[AdmittedBuf](buf^)
        elif which == _IN_R:
            self.in4 = Optional[AdmittedBuf](buf^)
        elif which == _IN_BO:
            self.in5 = Optional[AdmittedBuf](buf^)
        elif which == _IN_DOF:
            self.in6 = Optional[AdmittedBuf](buf^)
        elif which == _IN_X0:
            self.in7 = Optional[AdmittedBuf](buf^)
        elif which == _IN_P0:
            self.in8 = Optional[AdmittedBuf](buf^)
        elif which == _IN_IV0:
            self.in9 = Optional[AdmittedBuf](buf^)
        else:
            self.in10 = Optional[AdmittedBuf](buf^)

    def default_words(mut self, var values: List[Float32]) -> Int:
        """Keep `values` for the call and return their address (the heap words do not move with the list)."""
        var addr = Int(values.unsafe_ptr())
        self.defaults.append(values^)
        return addr


struct _Slot(Copyable, Movable):
    """A model array in the request: its address and whether it is per filter."""
    var addr: Int
    var per: Int

    def __init__(out self, addr: Int, per: Int):
        self.addr = addr
        self.per = per


struct _Dims(Copyable, Movable):
    var nf: Int
    var nt: Int
    var m: Int
    var single: Bool

    def __init__(out self, nf: Int, nt: Int, m: Int, single: Bool):
        self.nf = nf
        self.nt = nt
        self.m = m
        self.single = single


# ---------------------------------------------------------------- UNPACK helpers


def _who(op: Int) -> String:
    if op == SSD_KF_FILTER:
        return "KalmanFilter.filter"
    if op == SSD_KF_SMOOTH:
        return "KalmanFilter.smooth"
    if op == SSD_KF_LOGLIK:
        return "KalmanFilter.loglikelihood"
    if op == SSD_KF_INFO:
        return "KalmanFilter.filter_information"
    if op == SSD_NL_FILTER:
        return "filter"
    return "loglikelihood"


def _float(value: PythonObject, who: String, name: String) raises -> Float64:
    var b = _b()
    if py_type(value) is b.bool or value is None:
        raise Error("TypeError: " + who + ": " + name + " must be a real number")
    var v = Float64(py=py_call(b.float, value))
    if not (abs(v) <= 1.7976931348623157e308):  # NaN and the infinities fail this test
        raise Error("ValueError: " + who + ": " + name + " must be finite")
    return v


def _flag(value: PythonObject, who: String, name: String) raises -> Bool:
    var b = _b()
    if py_type(value) is not b.bool:
        raise Error("TypeError: " + who + ": " + name + " must be True or False")
    return Bool(py=value)


def _text(value: PythonObject, who: String, name: String) raises -> String:
    var b = _b()
    if py_type(value) is not b.str:
        raise Error("TypeError: " + who + ": " + name + " must be a string")
    return String(py=value)


def _opt_int(value: PythonObject, who: String, name: String) raises -> Int:
    """A positive int, or 0 for None."""
    if value is None:
        return 0
    var b = _b()
    if py_type(value) is b.bool or py_type(value) is b.float:
        raise Error("TypeError: " + who + ": " + name + " must be an int or None")
    var v = Int(py=py_call(b.int, value))
    if v < 1:
        raise Error("ValueError: " + who + ": " + name + " must be positive")
    return v


struct _Arr(Movable):
    var buf: AdmittedBuf
    var shape: List[Int]

    def __init__(out self, var buf: AdmittedBuf, var shape: List[Int]):
        self.buf = buf^
        self.shape = shape^


def _admit_f32(source: PythonObject, who: String, name: String, context: PythonObject) raises -> _Arr:
    """`source` as C-order float32 words (borrowed when it already is; any numeric dtype converted once)."""
    var hold = AdmittedTypedPin()
    var view = admit_view(source, name, context, hold)
    _ = admitted_view_kind(view, name)  # a numeric buffer, refused in words otherwise
    var shape = view.shape.copy()
    var buf = admitted_typed_c(view, hold^, "<f4", name, context)
    return _Arr(buf^, shape^)


def _axes_text(dims: List[Int]) -> String:
    """The sizes joined by ", " (no parentheses)."""
    var text = String("")
    for i in range(len(dims)):  # driver-loop: over the array's axes
        if i > 0:
            text += ", "
        text += String(dims[i])
    return text


def _observations(mut job: SsJob, source: PythonObject, who: String, context: PythonObject) raises -> _Dims:
    """X: (T,), (T, m) for one filter or (B, T, m) for B filters; NaN marks a missing observation."""
    if source is None:
        raise Error("ValueError: " + who + ": X is required")
    var tname = String(py=py_attr(py_type(source), "__name__"))
    if tname == "MaskedArray":
        raise Error("TypeError: " + who + ": X is a numpy masked array; mark each missing observation with NaN "
                    + "instead (a step with any NaN is skipped, as pykalman skips a masked step)")
    var arr = _admit_f32(source, who, "X", context)
    var shape = arr.shape.copy()
    var rank = len(shape)
    var nf = 1
    var nt = 0
    var m = 1
    if rank == 1:
        nt = shape[0]
    elif rank == 2:
        nt = shape[0]
        m = shape[1]
    elif rank == 3:
        nf = shape[0]
        nt = shape[1]
        m = shape[2]
    else:
        raise Error("ValueError: " + who + ": X must have shape (n_timesteps,), (n_timesteps, n_dim_obs) or "
                    + "(n_filters, n_timesteps, n_dim_obs); got " + shape_text(shape))
    if nf < 1 or nt < 1 or m < 1:
        raise Error("ValueError: " + who + ": X has no observations, shape " + shape_text(shape))
    if host_any_inf_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=arr.buf.addr), nf * nt * m):
        raise Error("ValueError: " + who + ": X holds an infinity (NaN marks a missing observation; infinities "
                    + "are refused)")
    job.keep_in(_IN_X, arr.buf^)
    return _Dims(nf, nt, m, rank < 3)


def _x_addr(job: SsJob) -> Int:
    return job.in0.value().addr


def _dim_of(value: PythonObject, axis_from_end: Int, batched: Bool, context: PythonObject) raises -> Int:
    """The size of a given model array along an axis counted from its end (0 when None)."""
    if value is None:
        return 0
    var hold = AdmittedTypedPin()
    var view = admit_view(value, "model", context, hold)
    var rank = len(view.shape)
    if rank == 0:
        return 1
    if axis_from_end >= rank:
        return 1
    return view.shape[rank - 1 - axis_from_end]


def _model(mut job: SsJob, which: Int, source: PythonObject, who: String, name: String, rows: Int, cols: Int,
           d: _Dims, default: Int, context: PythonObject) raises -> _Slot:
    """A model array of logical shape (rows, cols) (cols 0: a vector of `rows`): None takes pykalman's default
    (identity or zeros) made here; a given array is shared, or per filter with a leading axis of n_filters when X
    holds several filters. A 3-D matrix beside a single filter is pykalman's time-varying form, refused by name."""
    var want = List[Int]()
    want.append(rows)
    if cols > 0:
        want.append(cols)
    var words = rows * max(cols, 1)
    if source is None:
        var vals = List[Float32](length=words, fill=Float32(0.0))
        if default == _DEF_IDENTITY:
            for i in range(min(rows, cols)):  # driver-loop: over the identity's diagonal
                vals[i * cols + i] = Float32(1.0)
        return _Slot(job.default_words(vals^), 0)
    var arr = _admit_f32(source, who, name, context)
    var shape = arr.shape.copy()
    var per = 0
    var ok = False
    if len(shape) == 0:
        ok = words == 1
    elif len(shape) == len(want):
        ok = True
        for i in range(len(want)):  # driver-loop: over the array's axes
            if shape[i] != want[i]:
                ok = False
    elif len(shape) == len(want) + 1:
        if d.single:
            raise Error("ValueError: " + who + ": " + name + " has shape " + shape_text(shape)
                        + "; time-varying model arrays are not supported. Pass one array of shape "
                        + shape_text(want) + ", or per-filter arrays of shape (n_filters, " + _axes_text(want)
                        + ") with X of shape (n_filters, n_timesteps, n_dim_obs)")
        ok = shape[0] == d.nf
        for i in range(len(want)):  # driver-loop: over the array's axes
            if shape[i + 1] != want[i]:
                ok = False
        per = 1
    if not ok:
        var also = String("")
        if not d.single:
            also = String(" or (") + String(d.nf) + ", " + _axes_text(want) + ")"
        raise Error("ValueError: " + who + ": " + name + " has shape " + shape_text(shape) + "; expected "
                    + shape_text(want) + also)
    var count = words * (d.nf if per != 0 else 1)
    if not host_all_finite_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=arr.buf.addr), count):
        raise Error("ValueError: " + who + ": " + name + " must be finite (NaN or infinity found)")
    var addr = arr.buf.addr
    job.keep_in(which, arr.buf^)
    return _Slot(addr, per)


def _set_route(mut job: SsJob, device_word: PythonObject, who: String, context: PythonObject) raises:
    """UNPACK of `device`, once per call: this image (no Python call) when the call's device is the installation's
    and its numeric mode is this image's; else the compiled image that runs it (the CPU identical image beside a
    GPU set for an explicit device="cpu", or the image of the other numeric mode)."""
    var b = _b()
    var device = function_device_admit(device_word, who, True, True, context, b)
    if not device.host_beside and _selected_mode(b, PythonObject(None), context) == _OWN_MODE:
        job.run_here = True
        return
    job.run_here = False
    job.image = estimator_binding_device(device, PythonObject(None), _SS_BINDING, context)


def _outputs(mut job: SsJob, mut req: KalmanRequest, d: _Dims, n: Int, context: PythonObject) raises:
    """The output buffers of the operation: means and covariances (or information vectors and matrices), or the
    log-likelihoods; the per-filter status words."""
    job.status = List[Int32](length=d.nf, fill=Int32(0))
    req.out_status = Int(job.status.unsafe_ptr())
    if req.op == SS_OP_LOGLIK:
        job.loglik = True
        if d.single:
            job.ll_one = List[Float32](length=1, fill=Float32(0.0))
            req.out_ll = Int(job.ll_one.unsafe_ptr())
        else:
            var shape: List[Int] = [d.nf]
            var ll = admitted_unfilled(shape, "<f4", context)
            req.out_ll = ll.addr
            job.out_ll = Optional[AdmittedBuf](ll^)
        return
    var ms = List[Int]()
    var cs = List[Int]()
    if not d.single:
        ms.append(d.nf)
        cs.append(d.nf)
    ms.append(d.nt)
    ms.append(n)
    cs.append(d.nt)
    cs.append(n)
    cs.append(n)
    var mean = admitted_unfilled(ms, "<f4", context)
    var cov = admitted_unfilled(cs, "<f4", context)
    req.out_mean = mean.addr
    req.out_cov = cov.addr
    job.out_mean = Optional[AdmittedBuf](mean^)
    job.out_cov = Optional[AdmittedBuf](cov^)


# ---------------------------------------------------------------- the linear filter


def _kf(op: Int, args: PythonObject, context: PythonObject) raises -> SsJob:
    """KalmanFilter.filter / smooth / loglikelihood: args = (model, X); filter_information: args = (model, X,
    initial_information_vector, initial_information_matrix)."""
    var who = _who(op)
    var model = args[0]
    var job = SsJob()
    _set_route(job, py_attr(model, "device"), who, context)
    var d = _observations(job, args[1], who, context)
    var tm = py_attr(model, "transition_matrices")
    var om = py_attr(model, "observation_matrices")
    var tc = py_attr(model, "transition_covariance")
    var oc = py_attr(model, "observation_covariance")
    var to = py_attr(model, "transition_offsets")
    var oo = py_attr(model, "observation_offsets")
    var im = py_attr(model, "initial_state_mean")
    var ic = py_attr(model, "initial_state_covariance")
    var nds = _opt_int(py_attr(model, "n_dim_state"), who, "n_dim_state")
    var ndo = _opt_int(py_attr(model, "n_dim_obs"), who, "n_dim_obs")
    # pykalman's dimensionality: the state's from the first given of the arrays that carry it (then n_dim_state,
    # then 1); every given array is then checked against it. The observation's is X's last axis.
    var n = 0
    var cands = List[Int]()
    cands.append(_dim_of(tm, 0, not d.single, context))
    cands.append(_dim_of(to, 0, not d.single, context))
    cands.append(_dim_of(tc, 0, not d.single, context))
    cands.append(_dim_of(om, 0, not d.single, context))
    cands.append(_dim_of(im, 0, not d.single, context))
    cands.append(_dim_of(ic, 0, not d.single, context))
    for i in range(len(cands)):  # driver-loop: over the six arrays that carry the state dimension
        if n == 0 and cands[i] > 0:
            n = cands[i]
    if n == 0:
        n = nds if nds > 0 else 1
    if nds > 0 and nds != n:
        raise Error("ValueError: " + who + ": n_dim_state=" + String(nds) + " but the model arrays have "
                    + String(n) + " states")
    var m = d.m
    if ndo > 0 and ndo != m:
        raise Error("ValueError: " + who + ": n_dim_obs=" + String(ndo) + " but X has " + String(m)
                    + " observed components")
    if n > SS_MAX_DIM or m > SS_MAX_DIM:
        raise Error("ValueError: " + who + ": at most " + String(SS_MAX_DIM) + " states and observed components "
                    + "(got " + String(n) + " and " + String(m) + ")")
    var req = KalmanRequest()
    req.op = SS_OP_FILTER if op == SSD_KF_FILTER else (SS_OP_SMOOTH if op == SSD_KF_SMOOTH else (
        SS_OP_LOGLIK if op == SSD_KF_LOGLIK else SS_OP_INFO))
    req.kind = SS_KIND_LINEAR
    req.nb = ss_bucket(n, m)
    req.nf = d.nf
    req.nt = d.nt
    req.n = n
    req.m = m
    req.x = _x_addr(job)
    var s = _model(job, _IN_F, tm, who, "transition_matrices", n, n, d, _DEF_IDENTITY, context)
    req.f = s.addr
    req.f_per = s.per
    s = _model(job, _IN_H, om, who, "observation_matrices", m, n, d, _DEF_IDENTITY, context)
    req.h = s.addr
    req.h_per = s.per
    s = _model(job, _IN_Q, tc, who, "transition_covariance", n, n, d, _DEF_IDENTITY, context)
    req.q = s.addr
    req.q_per = s.per
    s = _model(job, _IN_R, oc, who, "observation_covariance", m, m, d, _DEF_IDENTITY, context)
    req.r = s.addr
    req.r_per = s.per
    s = _model(job, _IN_BO, to, who, "transition_offsets", n, 0, d, _DEF_ZERO, context)
    req.bo = s.addr
    req.bo_per = s.per
    s = _model(job, _IN_DOF, oo, who, "observation_offsets", m, 0, d, _DEF_ZERO, context)
    req.dof = s.addr
    req.dof_per = s.per
    s = _model(job, _IN_X0, im, who, "initial_state_mean", n, 0, d, _DEF_ZERO, context)
    req.x0 = s.addr
    req.x0_per = s.per
    s = _model(job, _IN_P0, ic, who, "initial_state_covariance", n, n, d, _DEF_IDENTITY, context)
    req.p0 = s.addr
    req.p0_per = s.per
    if op == SSD_KF_INFO:
        if len(args) != 4:
            raise Error("TypeError: " + who + " takes (X, initial_information_vector, initial_information_matrix)")
        var iv = args[2]
        var imx = args[3]
        if (iv is None) != (imx is None):
            raise Error("ValueError: " + who + ": give both initial_information_vector and "
                        + "initial_information_matrix, or neither")
        if iv is not None:
            req.info0 = 1
            s = _model(job, _IN_IV0, iv, who, "initial_information_vector", n, 0, d, _DEF_ZERO, context)
            req.iv0 = s.addr
            req.iv0_per = s.per
            s = _model(job, _IN_IM0, imx, who, "initial_information_matrix", n, n, d, _DEF_ZERO, context)
            req.im0 = s.addr
            req.im0_per = s.per
    elif len(args) != 2:
        raise Error("TypeError: " + who + " takes (X)")
    job.single = d.single
    job.nf = d.nf
    _outputs(job, req, d, n, context)
    job.words = ss_request_words(req)
    return job^


# ---------------------------------------------------------------- the nonlinear filters


def _transition_model(word: String, who: String) raises -> Int:
    if word == "constant_velocity":
        return SS_TM_CV
    if word == "constant_turn":
        return SS_TM_CT
    raise Error("ValueError: " + who + ": transition_model must be 'constant_velocity' or 'constant_turn', got '"
                + word + "'")


def _observation_model(word: String, who: String) raises -> Int:
    if word == "position":
        return SS_OM_POS
    if word == "range_bearing":
        return SS_OM_RB
    raise Error("ValueError: " + who + ": observation_model must be 'position' or 'range_bearing', got '"
                + word + "'")


def _nl(op: Int, args: PythonObject, context: PythonObject) raises -> SsJob:
    """ExtendedKalmanFilter / UnscentedKalmanFilter .filter and .loglikelihood: args = (model, X, kind)."""
    if len(args) != 3:
        raise Error("TypeError: the nonlinear filter call takes (model, X, kind)")
    var model = args[0]
    var kind = Int(py=args[2])
    var cls = String("UnscentedKalmanFilter") if kind == SS_KIND_UKF else String("ExtendedKalmanFilter")
    var who = cls + "." + _who(op)
    if kind == SS_KIND_UKF:
        if py_attr(model, "transition_functions") is not None or py_attr(model, "observation_functions") is not None:
            raise Error("TypeError: " + who + ": transition_functions and observation_functions (Python callables) "
                        + "are not supported: name a built-in model with transition_model= ('constant_velocity', "
                        + "'constant_turn') and observation_model= ('position', 'range_bearing')")
    var job = SsJob()
    _set_route(job, py_attr(model, "device"), who, context)
    var d = _observations(job, args[1], who, context)
    var tmodel = _transition_model(_text(py_attr(model, "transition_model"), who, "transition_model"), who)
    var omodel = _observation_model(_text(py_attr(model, "observation_model"), who, "observation_model"), who)
    var n = 4 if tmodel == SS_TM_CV else 5
    var m = 2
    if d.m != m:
        var parts = String("px, py") if omodel == SS_OM_POS else String("range, bearing")
        raise Error("ValueError: " + who + ": X must have 2 observed components per step (" + parts + "); got "
                    + String(d.m))
    var dt = _float(py_attr(model, "dt"), who, "dt")
    if not (dt > 0.0):
        raise Error("ValueError: " + who + ": dt must be positive")
    var sx = 0.0
    var sy = 0.0
    var sensor = py_attr(model, "sensor_position")
    if sensor is not None:
        if len(sensor) != 2:
            raise Error("ValueError: " + who + ": sensor_position must be (x, y)")
        sx = _float(sensor[0], who, "sensor_position")
        sy = _float(sensor[1], who, "sensor_position")
    var square_root = _flag(py_attr(model, "square_root"), who, "square_root")
    var req = KalmanRequest()
    req.op = SS_OP_FILTER if op == SSD_NL_FILTER else SS_OP_LOGLIK
    req.kind = kind
    req.nb = ss_bucket(n, m)
    req.nf = d.nf
    req.nt = d.nt
    req.n = n
    req.m = m
    req.x = _x_addr(job)
    req.tmodel = tmodel
    req.omodel = omodel
    req.sqrt_form = 1 if square_root else 0
    req.p_dt = f32_bits(Float32(dt))
    req.p_sx = f32_bits(Float32(sx))
    req.p_sy = f32_bits(Float32(sy))
    if kind == SS_KIND_UKF:
        var alpha = _float(py_attr(model, "alpha"), who, "alpha")
        var beta = _float(py_attr(model, "beta"), who, "beta")
        var kappa = _float(py_attr(model, "kappa"), who, "kappa")
        if not (alpha > 0.0):
            raise Error("ValueError: " + who + ": alpha must be positive")
        if not (Float64(n) + kappa > 0.0):
            raise Error("ValueError: " + who + ": n_dim_state + kappa must be positive (n_dim_state is "
                        + String(n) + ")")
        req.p_alpha = f32_bits(Float32(alpha))
        req.p_beta = f32_bits(Float32(beta))
        req.p_kappa = f32_bits(Float32(kappa))
    var s = _model(job, _IN_Q, py_attr(model, "transition_covariance"), who, "transition_covariance", n, n, d,
                   _DEF_IDENTITY, context)
    req.q = s.addr
    req.q_per = s.per
    s = _model(job, _IN_R, py_attr(model, "observation_covariance"), who, "observation_covariance", m, m, d,
               _DEF_IDENTITY, context)
    req.r = s.addr
    req.r_per = s.per
    s = _model(job, _IN_X0, py_attr(model, "initial_state_mean"), who, "initial_state_mean", n, 0, d, _DEF_ZERO,
               context)
    req.x0 = s.addr
    req.x0_per = s.per
    s = _model(job, _IN_P0, py_attr(model, "initial_state_covariance"), who, "initial_state_covariance", n, n, d,
               _DEF_IDENTITY, context)
    req.p0 = s.addr
    req.p0_per = s.per
    # the linear slots the nonlinear body never reads: shared one-word zeros (valid addresses for the upload)
    req.f = job.default_words(List[Float32](length=1, fill=Float32(0.0)))
    req.h = job.default_words(List[Float32](length=1, fill=Float32(0.0)))
    req.bo = job.default_words(List[Float32](length=1, fill=Float32(0.0)))
    req.dof = job.default_words(List[Float32](length=1, fill=Float32(0.0)))
    job.single = d.single
    job.nf = d.nf
    _outputs(job, req, d, n, context)
    job.words = ss_request_words(req)
    return job^


# ---------------------------------------------------------------- the entry's halves


def ss_prepare(call: PythonObject) raises -> SsJob:
    """UNPACK of `x_statespace_call(op, args, context)`: the job of one public call."""
    if len(call) != 3:
        raise Error("TypeError: x_statespace_call takes (op, args, context)")
    var op = Int(py=call[0])
    var args = call[1]
    var context = call[2]
    # NumPy's types join the shared context's admission tuples on the first call after NumPy is loaded (the same
    # call x_fft_call makes, bindings/x_fft_door.mojo)
    classical_connect_numpy(context)
    if op >= SSD_KF_FILTER and op <= SSD_KF_INFO:
        return _kf(op, args, context)
    if op == SSD_NL_FILTER or op == SSD_NL_LOGLIK:
        return _nl(op, args, context)
    raise Error("RuntimeError: mojolearn.statespace: unknown operation " + String(op))


def ss_run_elsewhere(job: SsJob) raises:
    """RUN in another image: its typed entry over the request words (it releases the GIL; None or the error's
    text)."""
    var got = py_call(py_attr(job.image, "x_statespace_run"), PythonObject(job.words_addr()),
                      PythonObject(len(job.words)))
    if got is not None:
        raise Error(String(py=got))


def ss_finish(var job: SsJob) raises -> PythonObject:
    """PACK: (means, covariances), or the log-likelihood (a float for one filter, an Array of n_filters)."""
    if job.loglik:
        if job.single:
            var v = Float64(job.ll_one[0])
            _ = job^
            return PythonObject(v)
        var ll = job.out_ll.value().keep
        _ = job^
        return ll
    var mean = job.out_mean.value().keep
    var cov = job.out_cov.value().keep
    _ = job^
    return Python.tuple(mean, cov)


def ss_python_error(error: Error) -> PyObjectPtr:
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
    return raise_python_exception(error_without_class(error, "ValueError"), ExceptionType.ValueError)
