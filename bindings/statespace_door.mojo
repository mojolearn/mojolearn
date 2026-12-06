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
mode select it, else through the selected image's typed table `statespace_native_api_v1` (operation 0 over the
words; statespace/native_entry.mojo, statespace/host_native_entry.mojo).
PACK returns the new Arrays (or the float / Array of log-likelihoods).

The batch: observations of shape (n_timesteps, n_dim_obs) are one filter, (n_filters, n_timesteps, n_dim_obs) are
n_filters independent filters; a one-dimensional input is one filter of scalar observations. Results drop the
filter axis for a single filter, as pykalman returns them.
No module state.
"""
from std.python import Python, PythonObject
from std.python._cpython import PyObjectPtr
from bindings.py_error_raise import native_error_raise, ERR_TYPE, ERR_RUNTIME, ERR_IMPORT, ERR_NOT_IMPLEMENTED
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_call, py_type, py_setattr, py_setitem
from bindings.py_attr import py_attr
from core.tensor_view import shape_text
from bindings.admitted_input_unpack import (
    AdmittedBuf, AdmittedTypedPin, admit_view, admitted_typed_c, admitted_unfilled,
)
from bindings.admitted_input_run import admitted_view_kind
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.host_finite_scan import host_all_finite_f32, host_any_inf_f32
from bindings.function_device_boundary_door import function_device_admit
from bindings.estimator_binding_pyapi_door import estimator_binding_device, _selected_mode
from bindings.family_image_vendor_pack import family_image_vendor
from bindings.neural_descriptor_pyapi_door import neural_descriptor_connect_once, neural_descriptor_execute
from statespace.native_abi import STATESPACE_NATIVE_ABI, STATESPACE_NATIVE_COUNT, STATESPACE_OP_RUN_WORDS
from statespace.request import (
    KalmanRequest, SS_OP_FILTER, SS_OP_SMOOTH, SS_OP_LOGLIK, SS_OP_INFO, SS_OP_UC_FIT, SS_KIND_LINEAR, SS_KIND_EKF,
    SS_KIND_UKF, SS_KIND_UC, SS_TM_CV, SS_TM_CT, SS_OM_POS, SS_OM_RB, SS_MAX_DIM, ss_bucket, ss_request_words,
    f32_bits, SS_UC_LEVEL, SS_UC_TREND, SS_UC_STOCH_LEVEL, SS_UC_STOCH_TREND, SS_UC_STOCH_SEASONAL, SS_UC_IRREGULAR,
)
from statespace.structural import uc_states, uc_params, UC_EXTRA

# The operation codes bindings/mojolearn/statespace.py passes (literals there, in this order).
comptime SSD_KF_FILTER = 1
comptime SSD_KF_SMOOTH = 2
comptime SSD_KF_LOGLIK = 3
comptime SSD_KF_INFO = 4
comptime SSD_NL_FILTER = 5
comptime SSD_NL_LOGLIK = 6
comptime SSD_UC_FIT = 7
#: `vendor_used()` (lane PYFIX-E, 2026-12-05): metadata, answered before UNPACK by `ss_vendor_used`.
comptime SSD_VENDOR_USED = 8

#: The binding name the image of a call is selected under (bindings/mojolearn/statespace.py connects it at import).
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
    var uc: Bool
    var uc_k: Int
    var uc_flags: Int
    var uc_period: Int
    var uc_nt: Int
    var uc_extra: List[Float32]
    var uc_start: List[Float32]
    var results: PythonObject
    var context: PythonObject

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
        self.uc = False
        self.uc_k = 0
        self.uc_flags = 0
        self.uc_period = 0
        self.uc_nt = 0
        self.uc_extra = List[Float32]()
        self.uc_start = List[Float32]()
        self.results = PythonObject(None)
        self.context = PythonObject(None)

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
    var held = AdmittedBuf(PythonObject(None), 0, List[Int]())
    swap(held, arr.buf)  # the aggregate stays whole (AGENTS.md part 6)
    job.keep_in(_IN_X, held^)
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
           d: _Dims, dflt: Int, context: PythonObject) raises -> _Slot:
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
        if dflt == _DEF_IDENTITY:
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
    var held = AdmittedBuf(PythonObject(None), 0, List[Int]())
    swap(held, arr.buf)  # the aggregate stays whole (AGENTS.md part 6)
    job.keep_in(which, held^)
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


# ---------------------------------------------------------------- the structural model


def _uc_spec(level: PythonObject, model: PythonObject, who: String) raises -> Int:
    """statsmodels' trend specification: a name (its table) or True with the trend / irregular / stochastic_*
    flags. A model without a level or without an irregular component is refused by name."""
    var b = _b()
    var flags = 0
    if py_type(level) is b.str:
        var name = String(py=level)
        if name == "local level" or name == "llevel":
            flags = SS_UC_LEVEL | SS_UC_STOCH_LEVEL | SS_UC_IRREGULAR
        elif name == "local linear trend" or name == "lltrend":
            flags = SS_UC_LEVEL | SS_UC_STOCH_LEVEL | SS_UC_TREND | SS_UC_STOCH_TREND | SS_UC_IRREGULAR
        elif name == "smooth trend" or name == "strend":
            flags = SS_UC_LEVEL | SS_UC_TREND | SS_UC_STOCH_TREND | SS_UC_IRREGULAR
        elif name == "deterministic constant" or name == "dconstant":
            flags = SS_UC_LEVEL | SS_UC_IRREGULAR
        elif name == "deterministic trend" or name == "dtrend":
            flags = SS_UC_LEVEL | SS_UC_TREND | SS_UC_IRREGULAR
        elif name == "local linear deterministic trend" or name == "lldtrend":
            flags = SS_UC_LEVEL | SS_UC_STOCH_LEVEL | SS_UC_TREND | SS_UC_IRREGULAR
        elif (name == "random walk" or name == "rwalk" or name == "random trend" or name == "rtrend"
              or name == "fixed intercept" or name == "fixed slope" or name == "random walk with drift"
              or name == "rwdrift" or name == "ntrend" or name == "irregular"):
            raise Error("NotImplementedError: " + who + ": level='" + name + "' has no irregular component or no "
                        + "level; the supported specifications are 'local level', 'local linear trend', "
                        + "'smooth trend', 'deterministic constant', 'deterministic trend' and "
                        + "'local linear deterministic trend' (or level=True with irregular=True)")
        else:
            raise Error("ValueError: " + who + ": invalid level specification '" + name + "'")
        return flags
    if not _flag(level, who, "level"):
        raise Error("NotImplementedError: " + who + ": a model without a level is not supported; pass level=True or "
                    + "a specification such as 'local level'")
    flags = SS_UC_LEVEL
    if _flag(py_attr(model, "stochastic_level"), who, "stochastic_level"):
        flags |= SS_UC_STOCH_LEVEL
    if _flag(py_attr(model, "trend"), who, "trend"):
        flags |= SS_UC_TREND
        if _flag(py_attr(model, "stochastic_trend"), who, "stochastic_trend"):
            flags |= SS_UC_STOCH_TREND
    if not _flag(py_attr(model, "irregular"), who, "irregular"):
        raise Error("NotImplementedError: " + who + ": a model without an irregular component is not supported; "
                    + "pass irregular=True")
    return flags | SS_UC_IRREGULAR


def _uc_unsupported(model: PythonObject, who: String) raises:
    """The components of statsmodels' UnobservedComponents this family does not have: refused by name when set."""
    var b = _b()
    var names: List[String] = ["freq_seasonal", "autoregressive", "exog", "stochastic_freq_seasonal",
                               "cycle_period_bounds"]
    for i in range(len(names)):  # driver-loop: over the five optional components
        if py_attr(model, names[i]) is not None:
            raise Error("NotImplementedError: " + who + ": " + names[i] + " is not supported; leave it None")
    var flags: List[String] = ["cycle", "stochastic_cycle", "damped_cycle"]
    for i in range(len(flags)):  # driver-loop: over the three cycle switches
        var v = py_attr(model, flags[i])
        if py_type(v) is not b.bool or Bool(py=v):
            raise Error("NotImplementedError: " + who + ": " + flags[i] + " is not supported; leave it False")
    _ = _flag(py_attr(model, "mle_regression"), who, "mle_regression")
    _ = _flag(py_attr(model, "use_exact_diffuse"), who, "use_exact_diffuse")


def _uc(args: PythonObject, context: PythonObject) raises -> SsJob:
    """UnobservedComponents.fit: args = (model, results, start_params, method, maxiter, disp, callback)."""
    var who = String("UnobservedComponents.fit")
    if len(args) != 7:
        raise Error("TypeError: " + who + " takes (start_params, method, maxiter, disp, callback)")
    var model = args[0]
    if args[6] is not None:
        raise Error("TypeError: " + who + ": callback (a Python callable) is not supported; leave it None")
    var method = _text(args[3], who, "method")
    if method != "nm":
        raise Error("NotImplementedError: " + who + ": method='" + method + "' is not available; the variances "
                    + "are fitted by Nelder-Mead, method='nm'")
    var maxiter = _opt_int(args[4], who, "maxiter")
    if maxiter == 0:
        raise Error("ValueError: " + who + ": maxiter must be a positive int")
    _ = _flag(args[5], who, "disp")
    _uc_unsupported(model, who)
    var flags = _uc_spec(py_attr(model, "level"), model, who)
    var period = 0
    var seasonal = py_attr(model, "seasonal")
    if seasonal is not None:
        period = _opt_int(seasonal, who, "seasonal")
        if period < 2:
            raise Error("ValueError: " + who + ": seasonal must be a period of at least 2")
        if _flag(py_attr(model, "stochastic_seasonal"), who, "stochastic_seasonal"):
            flags |= SS_UC_STOCH_SEASONAL
    var n = uc_states(flags, period)
    var k = uc_params(flags, period)
    if n > SS_MAX_DIM:
        raise Error("ValueError: " + who + ": the model has " + String(n) + " states; at most " + String(SS_MAX_DIM)
                    + " (a seasonal period of at most " + String(SS_MAX_DIM - n + period) + ")")
    var job = SsJob()
    _set_route(job, py_attr(model, "device"), who, context)
    # endog: (nobs,) or (nobs, 1) is one series, (n_series, nobs) a batch
    var endog = py_attr(model, "endog")
    var arr = _admit_f32(endog, who, "endog", context)
    var shape = arr.shape.copy()
    var nf = 1
    var nt = 0
    var single = True
    if len(shape) == 1:
        nt = shape[0]
    elif len(shape) == 2 and shape[1] == 1:
        nt = shape[0]
    elif len(shape) == 2:
        nf = shape[0]
        nt = shape[1]
        single = False
    else:
        raise Error("ValueError: " + who + ": endog must have shape (nobs,), (nobs, 1) or (n_series, nobs); got "
                    + shape_text(shape))
    if nt < n + 1:
        raise Error("ValueError: " + who + ": " + String(nt) + " observations for " + String(n) + " diffuse states")
    if host_any_inf_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=arr.buf.addr), nf * nt):
        raise Error("ValueError: " + who + ": endog holds an infinity (NaN marks a missing observation)")
    var req = KalmanRequest()
    req.op = SS_OP_UC_FIT
    req.kind = SS_KIND_UC
    req.nb = ss_bucket(n, 1)
    req.nf = nf
    req.nt = nt
    req.n = n
    req.m = 1
    req.x = arr.buf.addr
    var held = AdmittedBuf(PythonObject(None), 0, List[Int]())
    swap(held, arr.buf)  # the aggregate stays whole (AGENTS.md part 6)
    job.keep_in(_IN_X, held^)
    req.uc_flags = flags
    req.uc_period = period
    req.uc_maxiter = maxiter
    var start = args[2]
    job.uc_start = List[Float32](length=k, fill=Float32(0.0))
    if start is not None:
        var sa = _admit_f32(start, who, "start_params", context)
        if len(sa.shape) != 1 or sa.shape[0] != k:
            raise Error("ValueError: " + who + ": start_params must hold the " + String(k) + " variances")
        var sp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=sa.buf.addr)
        for j in range(k):  # driver-loop: over the model's k variances
            if not (sp[j] > Float32(0.0)) or not (sp[j] < Float32(3.0e38)):
                raise Error("ValueError: " + who + ": start_params must be positive and finite")
            job.uc_start[j] = sp[j]
        req.info0 = 1
    req.iv0 = Int(job.uc_start.unsafe_ptr())
    job.uc_extra = List[Float32](length=nf * (k + UC_EXTRA), fill=Float32(0.0))
    req.out_extra = Int(job.uc_extra.unsafe_ptr())
    job.status = List[Int32](length=nf, fill=Int32(0))
    req.out_status = Int(job.status.unsafe_ptr())
    var ms = List[Int]()
    var cs = List[Int]()
    if not single:
        ms.append(nf)
        cs.append(nf)
    ms.append(n)
    ms.append(nt)
    cs.append(n)
    cs.append(n)
    cs.append(nt)
    var mean = admitted_unfilled(ms, "<f4", context)
    var cov = admitted_unfilled(cs, "<f4", context)
    req.out_mean = mean.addr
    req.out_cov = cov.addr
    job.out_mean = Optional[AdmittedBuf](mean^)
    job.out_cov = Optional[AdmittedBuf](cov^)
    # the linear slots the structural body never reads: one-word zeros (valid addresses for the upload)
    req.f = job.default_words(List[Float32](length=1, fill=Float32(0.0)))
    req.h = job.default_words(List[Float32](length=1, fill=Float32(0.0)))
    req.q = job.default_words(List[Float32](length=1, fill=Float32(0.0)))
    req.r = job.default_words(List[Float32](length=1, fill=Float32(0.0)))
    req.bo = job.default_words(List[Float32](length=1, fill=Float32(0.0)))
    req.dof = job.default_words(List[Float32](length=1, fill=Float32(0.0)))
    req.x0 = job.default_words(List[Float32](length=1, fill=Float32(0.0)))
    req.p0 = job.default_words(List[Float32](length=1, fill=Float32(0.0)))
    job.single = single
    job.nf = nf
    job.uc = True
    job.uc_k = k
    job.uc_flags = flags
    job.uc_period = period
    job.uc_nt = nt
    job.results = args[1]
    job.words = ss_request_words(req)
    return job^


def _uc_column(job: SsJob, col: Int, context: PythonObject) raises -> PythonObject:
    """Column `col` of the per-series extra words: a float for one series, else an Array of n_series."""
    var w = job.uc_k + UC_EXTRA
    if job.single:
        return PythonObject(Float64(job.uc_extra[col]))
    var shape: List[Int] = [job.nf]
    var a = admitted_unfilled(shape, "<f4", context)
    var p = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=a.addr)
    for b in range(job.nf):  # driver-loop: PACK of one word per series
        p[b] = job.uc_extra[b * w + col]
    return a.keep


def _uc_finish(job: SsJob, context: PythonObject) raises -> PythonObject:
    """PACK of the structural fit onto the results object: statsmodels' attribute names."""
    var res = job.results
    var k = job.uc_k
    var w = k + UC_EXTRA
    var shape = List[Int]()
    if not job.single:
        shape.append(job.nf)
    shape.append(k)
    var params = admitted_unfilled(shape, "<f4", context)
    var pp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=params.addr)
    for b in range(job.nf):  # driver-loop: PACK of the k variances per series
        for j in range(k):
            pp[b * k + j] = job.uc_extra[b * w + j]
    py_setattr(res, "params", params.keep)
    var names = Python.list()
    if (job.uc_flags & SS_UC_IRREGULAR) != 0:
        _ = py_call(names.append, PythonObject("sigma2.irregular"))
    if (job.uc_flags & SS_UC_STOCH_LEVEL) != 0:
        _ = py_call(names.append, PythonObject("sigma2.level"))
    if (job.uc_flags & SS_UC_TREND) != 0 and (job.uc_flags & SS_UC_STOCH_TREND) != 0:
        _ = py_call(names.append, PythonObject("sigma2.trend"))
    if job.uc_period >= 2 and (job.uc_flags & SS_UC_STOCH_SEASONAL) != 0:
        _ = py_call(names.append, PythonObject("sigma2.seasonal"))
    py_setattr(res, "param_names", names)
    py_setattr(res, "llf", _uc_column(job, k, context))
    py_setattr(res, "aic", _uc_column(job, k + 1, context))
    py_setattr(res, "bic", _uc_column(job, k + 2, context))
    py_setattr(res, "nobs_effective", _uc_column(job, k + 3, context))
    py_setattr(res, "nobs", PythonObject(job.uc_nt))
    var retvals = Python.dict()
    py_setitem(retvals, PythonObject("iterations"), _uc_column(job, k + 4, context))
    py_setitem(retvals, PythonObject("converged"), _uc_column(job, k + 5, context))
    py_setattr(res, "mle_retvals", retvals)
    py_setattr(res, "smoothed_state", job.out_mean.value().keep)
    py_setattr(res, "smoothed_state_cov", job.out_cov.value().keep)
    # The fitted flag of the shared `is_fitted` rule (bindings/mode_metadata_native_door.mojo `_fitted`): the
    # results carry statsmodels' names, none ending in "_", so `digest_` (bindings/mojolearn/_digest_rows_statespace.py)
    # needs the flag to read them. One attribute per fit (lane cov-nf-a, 2026-12-01).
    py_setattr(res, "_mojolearn_fitted", PythonObject(True))
    return res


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
        var job = _kf(op, args, context)
        job.context = context
        return job^
    if op == SSD_NL_FILTER or op == SSD_NL_LOGLIK:
        var job = _nl(op, args, context)
        job.context = context
        return job^
    if op == SSD_UC_FIT:
        var job = _uc(args, context)
        job.context = context
        return job^
    raise Error("RuntimeError: mojolearn.statespace: unknown operation " + String(op))


def ss_is_vendor_used(call: PythonObject) raises -> Bool:
    """True when `x_statespace_call(op, args, context)` asks `vendor_used()` (one compare per call)."""
    return len(call) == 3 and Int(py=call[0]) == SSD_VENDOR_USED


def ss_vendor_used(call: PythonObject) raises -> PythonObject:
    """`vendor_used()` of KalmanFilter, ExtendedKalmanFilter, UnscentedKalmanFilter and UnobservedComponents:
    call = (SSD_VENDOR_USED, (model,), context). The image the model's calls run in, selected from its admitted
    `device` and the installation's numeric mode as `_set_route` selects it (the image of this entry when a call
    runs here: the selected tier's `_mojolearn_x_statespace`, the one python/mojolearn/statespace.py connected; else
    the CPU identical image beside a GPU set), and that image's own vendor word ("cpu" for the CPU image). Metadata,
    no input, in no loop."""
    var context = call[2]
    var model = call[1][0]
    var b = _b()
    var who = "mojolearn." + String(py_type(model).__name__)
    var device = function_device_admit(py_attr(model, "device"), who, True, True, context, b)
    var image = estimator_binding_device(device, PythonObject(None), _SS_BINDING, context)
    return family_image_vendor(image, "x_statespace")


def ss_run_elsewhere(job: SsJob) raises:
    """RUN in another image: operation 0 of its typed table `statespace_native_api_v1` (statespace/native_entry.mojo,
    statespace/host_native_entry.mojo: `ss_run_device` / `ss_run_host` over `ss_request_read`; the by-name
    `x_statespace_run` export that ran the same body for the build gate was deleted by lane FW-FN1, wave 6) over the
    request words, with the GIL
    released, connected once per process (a hit is one entry read and one identity compare); its refusal propagates
    in its own words. Lane typed-core-L9 (wave 6): was a by-name `x_statespace_run` attribute read and a Python call
    with two boxed integers whose returned error text was raised here (the same text). The words are read in place:
    `job` (the caller's) keeps them alive."""
    var provider = neural_descriptor_connect_once(job.image, "statespace_native_api_v1",
                                                  String(STATESPACE_NATIVE_ABI), STATESPACE_NATIVE_COUNT)
    _ = neural_descriptor_execute(provider, STATESPACE_OP_RUN_WORDS, [job.words_addr()], [len(job.words)],
                                  List[Float64]())


def ss_finish(var job: SsJob) raises -> PythonObject:
    """PACK: (means, covariances), or the log-likelihood (a float for one filter, an Array of n_filters), or the
    structural fit's results object."""
    if job.uc:
        var res = _uc_finish(job, job.context)
        _ = job^
        return res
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


#: The classes this family's errors raise (its ladder before the typed-core conversion: these, else ValueError with
#: the text; lane typed-core-L5, bindings/py_error_raise.mojo B3).
comptime _SS_ERRORS = ERR_TYPE | ERR_RUNTIME | ERR_IMPORT | ERR_NOT_IMPLEMENTED


def ss_python_error(error: Error) -> PyObjectPtr:
    """The Python exception of a family error (the entry bindings call it by this name)."""
    return native_error_raise(error, _SS_ERRORS)