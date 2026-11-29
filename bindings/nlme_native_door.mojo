# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`nlme_native_call(model, operation, args, context)`: the one native call
of every public method of `mojolearn.NonlinearMixedEffects` (lane nlme-1).

UNPACK (Python objects, here only): the estimator's constructor values and
the record columns become a typed `NlmeRequest` and `NlmeRecordInput`
(nlme/fit.mojo, nlme/records.mojo); every column is admitted once by the one
admission path (bindings/admitted_input_unpack.mojo `admit_f32`, float32,
non-finite values passed through to the record checks).
RUN (typed Mojo, GIL released): the column `C` the binding compiles
(nlme/host_column.mojo or nlme/device_column.mojo).
PACK: the fitted attributes and the per-record arrays (input order).

THE FAMILY'S OWN DOOR. Operation codes 0..3 are this family's alone; no
other family's dispatch chain tests them, and this door tests no other
family's code. A later method (SAEM, importance sampling) is a new method
word (nlme/layout.mojo), not a new operation.

    0  initialize  store the constructor values (validated at fit)
    1  fit         (ID, TIME, DV, AMT, EVID, MDV, RATE, CMT, SS, II, ADDL, COV)
    2  predict     (ID, TIME, AMT, EVID, MDV, RATE, CMT, SS, II, ADDL, COV, kind)
    3  simulate    (ID, TIME, AMT, EVID, MDV, RATE, CMT, SS, II, ADDL, COV, seed)
"""
from std.math import sqrt
from std.python import Python, PythonObject
from std.python._cpython import PyObjectPtr, GILReleased
from std.python.bindings import ExceptionType, raise_python_exception
from core.host_parallel import host_parallelize
from checks.numerics import identical_log64
from bindings.native_error_class import error_without_class
from bindings.causal_exception_unpack import causal_borrowed_item, causal_set_exception
from bindings.py_balanced import py_call, py_setattr, py_item, py_type
from bindings.py_attr import py_attr
from bindings.native_loaded_module_door import native_loaded_module
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.classical_arrays_door import classical_address
from bindings.admitted_input_unpack import admit_f32, admitted_storage, AdmittedX
from nlme.layout import (
    MK, MQ, MC, SPEC_WORDS, FSPEC_WORDS, SP_MODEL, SP_METHOD, SP_ERROR, SP_K, SP_Q, SP_C, SP_OMFULL, SP_NSIG,
    SP_P, SP_MAXINNER, SP_NCOV, SP_ZF, SP_NOM, SP_ETA_OF, SP_ETA_KIND, SP_COV_PARAM, SP_COV_COL, SP_COV_KIND,
    FS_COV_REF, FS_INNER_TOL, MODEL_ONE_CMT, MODEL_ONE_CMT_ORAL, MODEL_TWO_CMT, MODEL_TWO_CMT_ORAL,
    METHOD_FO, METHOD_FOCE, METHOD_FOCEI, ERROR_ADDITIVE, ERROR_PROPORTIONAL, ERROR_COMBINED,
    ETA_EXPONENTIAL, ETA_ADDITIVE, ETA_PROPORTIONAL, COV_POWER, COV_EXPONENTIAL, COV_LINEAR,
    DG_STRIDE, DG_PRED, DG_IPRED, DG_IWRES, DG_CWRES, model_params, omega_params, sigma_params,
)
from nlme.records import NlmeRecordInput, NlmeRecords, nlme_records
from nlme.driver import NlmeOptions, NlmeShape, NlmeFitResult, nlme_omega
from nlme.fit import NlmeRequest, NlmeColumn

comptime NLME_OP_INITIALIZE = 0
comptime NLME_OP_FIT = 1
comptime NLME_OP_PREDICT = 2
comptime NLME_OP_SIMULATE = 3

comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]

#: The constructor's parameters, in its order (python/mojolearn/nlme.py).
comptime NLME_PARAMETERS = 13


def _param_names(model: Int) -> List[String]:
    var names = List[String]()
    if model == MODEL_ONE_CMT:
        names.append("CL")
        names.append("V")
    elif model == MODEL_ONE_CMT_ORAL:
        names.append("KA")
        names.append("CL")
        names.append("V")
    elif model == MODEL_TWO_CMT:
        names.append("CL")
        names.append("V1")
        names.append("Q")
        names.append("V2")
    else:
        names.append("KA")
        names.append("CL")
        names.append("V1")
        names.append("Q")
        names.append("V2")
    return names^


def _len(value: PythonObject) raises -> Int:
    return Int(py=py_call(native_loaded_module("builtins").len, value))


def _is_str(value: PythonObject) raises -> Bool:
    return py_type(value) is py_type(PythonObject(""))


def _str(value: PythonObject, what: String) raises -> String:
    if not _is_str(value):
        raise Error("TypeError: " + what + " must be a string")
    return String(py=value).lower()


def _index_of(names: List[String], name: String, what: String) raises -> Int:
    for i in range(len(names)):  # driver-loop: over the model's parameter names
        if names[i] == name.upper():
            return i
    var known = String("")
    for i in range(len(names)):  # driver-loop: over the model's parameter names
        known += (", " if i > 0 else "") + names[i]
    raise Error("ValueError: " + what + " names " + name + ", which is not a parameter of this model (" + known + ")")


def _floats(value: PythonObject, what: String, context: PythonObject) raises -> List[Float64]:
    """A sequence of numbers (any rank up to 2, row-major) as float64."""
    var x = admit_f32(value, -1, what, context, finite=False)
    var n = x.rows * x.cols
    var p = _F32P(unsafe_from_address=x.address)
    var out = List[Float64](capacity=n)
    for i in range(n):  # driver-loop: over a constructor vector's entries (model size)
        out.append(Float64(p[i]))
    _ = x^
    return out^


@fieldwise_init
struct _Parsed(Copyable, Movable):
    var req: NlmeRequest
    var model: Int
    var k: Int
    var q: Int
    var ncov_needed: Int


def _finite_positive(x: Float64) -> Bool:
    return (x - x) == Float64(0.0) and x > Float64(0.0)


def _parse(model_obj: PythonObject, context: PythonObject) raises -> _Parsed:
    """The constructor values (attributes of the estimator) as the typed spec
    and the starting phi (nlme/layout.mojo)."""
    var mname = _str(py_attr(model_obj, "model"), "model")
    var model = 0
    if mname == "one_compartment":
        model = MODEL_ONE_CMT
    elif mname == "one_compartment_oral":
        model = MODEL_ONE_CMT_ORAL
    elif mname == "two_compartment":
        model = MODEL_TWO_CMT
    elif mname == "two_compartment_oral":
        model = MODEL_TWO_CMT_ORAL
    else:
        raise Error("ValueError: model must be 'one_compartment', 'one_compartment_oral', 'two_compartment' or "
                    "'two_compartment_oral', not '" + mname + "'")
    var meth = _str(py_attr(model_obj, "method"), "method")
    var method = 0
    if meth == "fo":
        method = METHOD_FO
    elif meth == "foce":
        method = METHOD_FOCE
    elif meth == "focei":
        method = METHOD_FOCEI
    else:
        raise Error("ValueError: method must be 'fo', 'foce' or 'focei', not '" + meth + "'")
    var ename = _str(py_attr(model_obj, "error"), "error")
    var error = 0
    if ename == "additive":
        error = ERROR_ADDITIVE
    elif ename == "proportional":
        error = ERROR_PROPORTIONAL
    elif ename == "combined":
        error = ERROR_COMBINED
    else:
        raise Error("ValueError: error must be 'additive', 'proportional' or 'combined', not '" + ename + "'")
    var names = _param_names(model)
    var k = model_params(model)
    for req_name in ["theta", "omega", "sigma"]:  # driver-loop: over the three required initial estimates
        if py_attr(model_obj, String(req_name)) is None:
            raise Error("ValueError: " + String(req_name) + " (initial estimates) is required")
    var theta = _floats(py_attr(model_obj, "theta"), "theta", context)
    if len(theta) != k:
        raise Error("ValueError: theta must have " + String(k) + " values for this model, got " + String(len(theta)))
    for i in range(k):  # driver-loop: over the structural parameters
        if not _finite_positive(theta[i]):
            raise Error("ValueError: every theta value must be finite and positive")
    # etas: which parameters carry one, in order
    var eta_of = List[Int](length=MK, fill=-1)
    var eta_obj = py_attr(model_obj, "eta")
    var q = 0
    if eta_obj is None:
        for i in range(k):  # driver-loop: over the structural parameters
            eta_of[i] = i
        q = k
    else:
        if _is_str(eta_obj):
            raise Error("TypeError: eta must be a sequence of parameter names or None")
        q = _len(eta_obj)
        if q < 1 or q > MQ:
            raise Error("ValueError: eta must name between 1 and " + String(MQ) + " parameters")
        for a in range(q):  # driver-loop: over the etas
            var pk = _index_of(names, _str(py_item(eta_obj, PythonObject(a)), "each eta name"), "eta")
            if eta_of[pk] >= 0:
                raise Error("ValueError: eta names " + names[pk] + " twice")
            eta_of[pk] = a
    var eta_kind = List[Int](length=MK, fill=ETA_EXPONENTIAL)
    var em_obj = py_attr(model_obj, "eta_model")
    var kinds = List[Int](length=q, fill=ETA_EXPONENTIAL)
    if _is_str(em_obj):
        var kd = _eta_kind(_str(em_obj, "eta_model"))
        for a in range(q):  # driver-loop: over the etas
            kinds[a] = kd
    else:
        if _len(em_obj) != q:
            raise Error("ValueError: eta_model must be one name or one name per eta (" + String(q) + ")")
        for a in range(q):  # driver-loop: over the etas
            kinds[a] = _eta_kind(_str(py_item(em_obj, PythonObject(a)), "each eta_model"))
    for i in range(k):  # driver-loop: over the structural parameters
        if eta_of[i] >= 0:
            eta_kind[i] = kinds[eta_of[i]]
    # OMEGA: q variances (diagonal) or a q x q matrix (full block)
    var om_obj = py_attr(model_obj, "omega")
    var omx = admit_f32(om_obj, -1, "omega", context, finite=False)
    var full = omx.ndim == 2 and omx.cols > 1
    var omp = _F32P(unsafe_from_address=omx.address)
    var om_phi = List[Float64]()
    if full:
        if omx.rows != q or omx.cols != q:
            raise Error("ValueError: a full omega must be " + String(q) + " x " + String(q))
        var a64 = List[Float64](length=q * q, fill=Float64(0.0))
        for i in range(q * q):  # driver-loop: over OMEGA's entries (q <= 5)
            a64[i] = Float64(omp[i])
        for i in range(q):  # driver-loop: over OMEGA's rows
            for j in range(i):  # driver-loop: over OMEGA's columns
                if a64[i * q + j] != a64[j * q + i]:
                    raise Error("ValueError: omega must be symmetric")
        # its Cholesky factor
        for j in range(q):  # driver-loop: over OMEGA's columns
            var dd = a64[j * q + j]
            for kk in range(j):  # driver-loop: over OMEGA's columns
                dd = dd - a64[j * q + kk] * a64[j * q + kk]
            if not _finite_positive(dd):
                raise Error("ValueError: omega must be positive definite")
            var l = sqrt(dd)
            a64[j * q + j] = l
            for i in range(j + 1, q):  # driver-loop: over OMEGA's rows
                var s = a64[i * q + j]
                for kk in range(j):  # driver-loop: over OMEGA's columns
                    s = s - a64[i * q + kk] * a64[j * q + kk]
                a64[i * q + j] = s / l
        for a in range(q):  # driver-loop: over the etas
            om_phi.append(identical_log64(a64[a * q + a]))
        for a in range(1, q):  # driver-loop: over OMEGA's rows
            for b in range(a):  # driver-loop: over OMEGA's columns
                om_phi.append(a64[a * q + b])
    else:
        if omx.rows * omx.cols != q:
            raise Error("ValueError: omega must hold " + String(q) + " variances (one per eta) or a " + String(q)
                        + " x " + String(q) + " matrix")
        for a in range(q):  # driver-loop: over the etas
            var v = Float64(omp[a])
            if not _finite_positive(v):
                raise Error("ValueError: every omega variance must be finite and positive")
            om_phi.append(Float64(0.5) * identical_log64(v))
    _ = omx^
    # SIGMA variances
    var nsig = sigma_params(error)
    var sig = _floats(py_attr(model_obj, "sigma"), "sigma", context)
    if len(sig) != nsig:
        raise Error("ValueError: sigma must hold " + String(nsig) + " variance(s) for this error model")
    for i in range(nsig):  # driver-loop: over the residual parameters
        if not _finite_positive(sig[i]):
            raise Error("ValueError: every sigma variance must be finite and positive")
    # covariate effects
    var cv_obj = py_attr(model_obj, "covariates")
    var c = 0 if cv_obj is None else _len(cv_obj)
    if c > MC:
        raise Error("ValueError: at most " + String(MC) + " covariate effects are supported")
    var cov_param = List[Int](length=MC, fill=0)
    var cov_col = List[Int](length=MC, fill=0)
    var cov_kind = List[Int](length=MC, fill=0)
    var cov_ref = List[Float64](length=MC, fill=Float64(0.0))
    var cov_init = List[Float64](length=MC, fill=Float64(0.0))
    var ncov_needed = 0
    for e in range(c):  # driver-loop: over the covariate effects
        var item = py_item(cv_obj, PythonObject(e))
        if _len(item) != 5:
            raise Error("ValueError: each covariate effect is (parameter, column, kind, reference, initial)")
        cov_param[e] = _index_of(names, _str(py_item(item, PythonObject(0)), "a covariate's parameter"), "covariates")
        var col = Int(py=py_item(item, PythonObject(1)))
        if col < 0:
            raise Error("ValueError: a covariate column must be >= 0")
        cov_col[e] = col
        ncov_needed = max(ncov_needed, col + 1)
        var kn = _str(py_item(item, PythonObject(2)), "a covariate's kind")
        if kn == "power":
            cov_kind[e] = COV_POWER
        elif kn == "exponential":
            cov_kind[e] = COV_EXPONENTIAL
        elif kn == "linear":
            cov_kind[e] = COV_LINEAR
        else:
            raise Error("ValueError: a covariate's kind must be 'power', 'exponential' or 'linear', not '" + kn + "'")
        cov_ref[e] = Float64(py=py_item(item, PythonObject(3)))
        cov_init[e] = Float64(py=py_item(item, PythonObject(4)))
        if not ((cov_ref[e] - cov_ref[e]) == Float64(0.0)) or not ((cov_init[e] - cov_init[e]) == Float64(0.0)):
            raise Error("ValueError: a covariate's reference and initial value must be finite")
        if cov_kind[e] == COV_POWER and not (cov_ref[e] > Float64(0.0)):
            raise Error("ValueError: a power covariate effect needs a positive reference")
    var max_iter = Int(py=py_attr(model_obj, "max_iter"))
    var tol = Float64(py=py_attr(model_obj, "tol"))
    var max_inner = Int(py=py_attr(model_obj, "max_inner_iter"))
    var covariance = Int(py=py_attr(model_obj, "covariance")) != 0
    if max_iter < 1 or max_inner < 1:
        raise Error("ValueError: max_iter and max_inner_iter must be at least 1")
    if not _finite_positive(tol):
        raise Error("ValueError: tol must be finite and positive")
    var nom = omega_params(q, full)
    var p = k + c + nom + nsig
    var spec = List[Int32](length=SPEC_WORDS, fill=Int32(0))
    spec[SP_MODEL] = Int32(model)
    spec[SP_METHOD] = Int32(method)
    spec[SP_ERROR] = Int32(error)
    spec[SP_K] = Int32(k)
    spec[SP_Q] = Int32(q)
    spec[SP_C] = Int32(c)
    spec[SP_OMFULL] = Int32(1) if full else Int32(0)
    spec[SP_NSIG] = Int32(nsig)
    spec[SP_P] = Int32(p)
    spec[SP_MAXINNER] = Int32(max_inner)
    spec[SP_ZF] = Int32(k + c)
    spec[SP_NOM] = Int32(nom)
    for i in range(MK):  # driver-loop: over the structural parameter slots
        spec[SP_ETA_OF + i] = Int32(eta_of[i])
        spec[SP_ETA_KIND + i] = Int32(eta_kind[i])
    for e in range(MC):  # driver-loop: over the covariate effect slots
        spec[SP_COV_PARAM + e] = Int32(cov_param[e])
        spec[SP_COV_COL + e] = Int32(cov_col[e])
        spec[SP_COV_KIND + e] = Int32(cov_kind[e])
    var fs = List[Float32](length=FSPEC_WORDS, fill=Float32(0.0))
    for e in range(MC):  # driver-loop: over the covariate effect slots
        fs[FS_COV_REF + e] = Float32(cov_ref[e])
    fs[FS_INNER_TOL] = Float32(1.0e-5)
    var phi = List[Float64](capacity=p)
    for i in range(k):  # driver-loop: over the structural parameters
        phi.append(identical_log64(theta[i]))
    for e in range(c):  # driver-loop: over the covariate effects
        phi.append(cov_init[e])
    for i in range(nom):  # driver-loop: over the OMEGA parameters
        phi.append(om_phi[i])
    for i in range(nsig):  # driver-loop: over the residual parameters
        phi.append(Float64(0.5) * identical_log64(sig[i]))
    var sh = NlmeShape(k, c, q, full, error, nom, nsig, p)
    var req = NlmeRequest(spec^, fs^, phi^, sh, method, NlmeOptions(max_iter, tol, covariance), List[Float32](),
                          UInt64(0), False)
    return _Parsed(req^, model, k, q, ncov_needed)


def _eta_kind(name: String) raises -> Int:
    if name == "exponential":
        return ETA_EXPONENTIAL
    if name == "additive":
        return ETA_ADDITIVE
    if name == "proportional":
        return ETA_PROPORTIONAL
    raise Error("ValueError: eta_model must be 'exponential', 'additive' or 'proportional', not '" + name + "'")


struct _Columns(Movable):
    """The admitted record columns (kept alive until the records are built)."""
    var cols: List[AdmittedX]
    var input: NlmeRecordInput

    def __init__(out self, var cols: List[AdmittedX], inp: NlmeRecordInput):
        self.cols = cols^
        self.input = inp.copy()


def _column(value: PythonObject, name: String, n: Int, context: PythonObject, mut keep: List[AdmittedX]) raises -> Int:
    """The address of one admitted record column (0 for None)."""
    if value is None:
        return 0
    var x = admit_f32(value, 1, name, context, finite=False)
    if x.rows * x.cols != n:
        raise Error("ValueError: " + name + " has " + String(x.rows * x.cols) + " values; ID has " + String(n))
    var addr = x.address
    keep.append(x^)
    return addr


def _admit_records(args: PythonObject, first: Int, with_dv: Bool, model: Int, ncov_needed: Int,
                   context: PythonObject) raises -> _Columns:
    """(ID, TIME, [DV,] AMT, EVID, MDV, RATE, CMT, SS, II, ADDL, COV) from args[first ...]."""
    var keep = List[AdmittedX]()
    var idx = admit_f32(py_item(args, PythonObject(first)), 1, "ID", context, finite=False)
    var n = idx.rows * idx.cols
    var id_addr = idx.address
    keep.append(idx^)
    var at = first + 1
    var time = _column(py_item(args, PythonObject(at)), "TIME", n, context, keep)
    if time == 0:
        raise Error("ValueError: TIME is required")
    at += 1
    var dvp = 0
    if with_dv:
        dvp = _column(py_item(args, PythonObject(at)), "DV", n, context, keep)
        if dvp == 0:
            raise Error("ValueError: DV is required to fit")
        at += 1
    var amt = _column(py_item(args, PythonObject(at)), "AMT", n, context, keep)
    var evid = _column(py_item(args, PythonObject(at + 1)), "EVID", n, context, keep)
    var mdv = _column(py_item(args, PythonObject(at + 2)), "MDV", n, context, keep)
    var rate = _column(py_item(args, PythonObject(at + 3)), "RATE", n, context, keep)
    var cmt = _column(py_item(args, PythonObject(at + 4)), "CMT", n, context, keep)
    var ss = _column(py_item(args, PythonObject(at + 5)), "SS", n, context, keep)
    var ii = _column(py_item(args, PythonObject(at + 6)), "II", n, context, keep)
    var addl = _column(py_item(args, PythonObject(at + 7)), "ADDL", n, context, keep)
    var cov_obj = py_item(args, PythonObject(at + 8))
    var cov = 0
    var ncov = 0
    if cov_obj is not None:
        var cx = admit_f32(cov_obj, -1, "COV", context, finite=False)
        ncov = cx.cols if cx.ndim == 2 else 1
        if cx.rows * cx.cols != n * ncov:
            raise Error("ValueError: COV must have one row per record")
        cov = cx.address
        keep.append(cx^)
    if ncov < ncov_needed:
        raise Error("ValueError: the covariate effects read COV column " + String(ncov_needed - 1) + " but COV has "
                    + String(ncov) + " column(s)")
    var inp = NlmeRecordInput(n, ncov, model, with_dv, id_addr, time, dvp, amt, evid, mdv, rate, cmt, ss, ii, addl, cov)
    return _Columns(keep^, inp)


def _vec64(values: List[Float64], lo: Int, n: Int, context: PythonObject) raises -> PythonObject:
    var arr = admitted_storage(Python.tuple(n), "<f8", context)
    var p = _F64P(unsafe_from_address=Int(py=classical_address(arr)))
    for i in range(n):  # driver-loop: over an estimate vector (model size)
        p[i] = values[lo + i]
    return arr


def _scatter(dg: List[Float32], stride: Int, order: List[Int], word: Int, context: PythonObject) raises -> PythonObject:
    """Word `word` of every sorted record (`stride` words each), back in
    input order (parallel over chunks)."""
    var n = len(order)
    var arr = admitted_storage(Python.tuple(n), "<f4", context)
    var dst = _F32P(unsafe_from_address=Int(py=classical_address(arr)))
    var src = _F32P(unsafe_from_address=Int(dg.unsafe_ptr()))
    var op = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(order.unsafe_ptr()))
    var tasks = max(1, min(64, (n + 4095) // 4096))
    var chunk = (n + tasks - 1) // tasks

    def task(t: Int) {imm dst, imm src, imm op, imm chunk, imm n, imm word, imm stride}:
        for p in range(t * chunk, min(n, t * chunk + chunk)):  # driver-loop: over one chunk's records (parallel chunks)
            dst[op[p]] = src[p * stride + word]

    with GILReleased(Python()):
        host_parallelize(task, tasks)
    return arr


def _rows32(src: List[Float32], src_stride: Int, rows: Int, width: Int, context: PythonObject) raises -> PythonObject:
    """A (rows, width) float32 array (a vector when width is 0) of the first
    `width` words of each `src_stride`-word row (parallel over chunks of rows)."""
    var w = max(width, 1)
    var arr = admitted_storage(Python.tuple(rows, width) if width > 0 else Python.tuple(rows), "<f4", context)
    var dst = _F32P(unsafe_from_address=Int(py=classical_address(arr)))
    var sp = _F32P(unsafe_from_address=Int(src.unsafe_ptr()))
    var tasks = max(1, min(64, (rows + 4095) // 4096))
    var chunk = (rows + tasks - 1) // tasks

    def task(t: Int) {imm dst, imm sp, imm chunk, imm rows, imm w, imm src_stride}:
        for s in range(t * chunk, min(rows, t * chunk + chunk)):  # driver-loop: over one chunk's rows (parallel chunks)
            for a in range(w):  # driver-loop: over a row's words (model size)
                dst[s * w + a] = sp[s * src_stride + a]

    with GILReleased(Python()):
        host_parallelize(task, tasks)
    return arr


def _nlme_initialize(model: PythonObject, args: PythonObject) raises -> PythonObject:
    if _len(args) != NLME_PARAMETERS:
        raise Error("TypeError: NonlinearMixedEffects takes " + String(NLME_PARAMETERS) + " parameters")
    var names = List[String]()
    for nm in ["model", "method", "theta", "omega", "sigma", "eta", "eta_model", "error", "covariates", "max_iter",
               "tol", "max_inner_iter", "covariance"]:  # driver-loop: over the constructor's parameter names
        names.append(String(nm))
    for i in range(NLME_PARAMETERS):  # driver-loop: over the constructor's parameters
        py_setattr(model, names[i], py_item(args, PythonObject(i)))
    return PythonObject(None)


def _nlme_fit[C: NlmeColumn](model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    var parsed = _parse(model, context)
    var cols = _admit_records(args, 0, True, parsed.model, parsed.ncov_needed, context)
    var req = parsed.req.copy()
    var res = NlmeFitResult()
    var order = List[Int]()
    var sub_id = List[Float32]()
    var n_sub = 0
    var n_obs = 0
    with GILReleased(Python()):
        var rec = nlme_records(cols.input)
        order = rec.order.copy()
        sub_id = rec.sub_id.copy()
        n_sub = rec.n_sub
        n_obs = rec.n_obs
        res = C.fit(rec^, req)
    _ = cols^
    var sh = req.sh.copy()
    var q = sh.q
    # PACK: estimates, standard errors, covariance, objective
    py_setattr(model, "theta_", _vec64(res.rep, 0, sh.k, context))
    py_setattr(model, "theta_se_", _vec64(res.se, 0, sh.k, context))
    py_setattr(model, "covariate_theta_", _vec64(res.rep, sh.k, sh.c, context))
    py_setattr(model, "covariate_theta_se_", _vec64(res.se, sh.k, sh.c, context))
    var om = nlme_omega(sh, res.phi)
    py_setattr(model, "omega_", _mat64(om, q, context))
    py_setattr(model, "omega_se_", _omega_se(sh, res.se, context))
    py_setattr(model, "sigma_", _vec64(res.rep, sh.k + sh.c + sh.nom, sh.nsig, context))
    py_setattr(model, "sigma_se_", _vec64(res.se, sh.k + sh.c + sh.nom, sh.nsig, context))
    py_setattr(model, "covariance_", _mat64(res.cov_rep, sh.p, context))
    py_setattr(model, "covariance_ok_", PythonObject(res.cov_ok))
    py_setattr(model, "ofv_", PythonObject(res.ofv))
    py_setattr(model, "gradient_", _vec64(res.grad, 0, sh.p, context))
    py_setattr(model, "n_iter_", PythonObject(res.n_iter))
    py_setattr(model, "n_evaluations_", PythonObject(res.n_eval))
    py_setattr(model, "converged_", PythonObject(res.status <= 1))
    py_setattr(model, "n_subjects_", PythonObject(n_sub))
    py_setattr(model, "n_observations_", PythonObject(n_obs))
    py_setattr(model, "eta_shrinkage_", _vec64(res.eta_shrinkage, 0, q, context))
    py_setattr(model, "eps_shrinkage_", PythonObject(res.eps_shrinkage))
    # EBEs and subjects
    py_setattr(model, "eta_", _rows32(res.eta, MQ, n_sub, q, context))
    py_setattr(model, "subject_ids_", _rows32(sub_id, 1, n_sub, 0, context))
    # per record, input order
    py_setattr(model, "pred_", _scatter(res.dg, DG_STRIDE, order, DG_PRED, context))
    py_setattr(model, "ipred_", _scatter(res.dg, DG_STRIDE, order, DG_IPRED, context))
    py_setattr(model, "iwres_", _scatter(res.dg, DG_STRIDE, order, DG_IWRES, context))
    py_setattr(model, "cwres_", _scatter(res.dg, DG_STRIDE, order, DG_CWRES, context))
    py_setattr(model, "_nlme_phi", _vec64(res.phi, 0, sh.p, context))
    return model


def _mat64(values: List[Float64], n: Int, context: PythonObject) raises -> PythonObject:
    var arr = admitted_storage(Python.tuple(n, n), "<f8", context)
    var p = _F64P(unsafe_from_address=Int(py=classical_address(arr)))
    for i in range(n * n):  # driver-loop: over a small matrix's entries (model size)
        p[i] = values[i]
    return arr


def _omega_se(sh: NlmeShape, se: List[Float64], context: PythonObject) raises -> PythonObject:
    """OMEGA's standard errors as a q x q matrix (NaN where OMEGA has no
    parameter: the off-diagonal of a diagonal OMEGA)."""
    var q = sh.q
    var arr = admitted_storage(Python.tuple(q, q), "<f8", context)
    var p = _F64P(unsafe_from_address=Int(py=classical_address(arr)))
    var nan = Float64(0.0) / Float64(0.0)
    for i in range(q * q):  # driver-loop: over OMEGA's entries
        p[i] = nan
    var base = sh.k + sh.c
    for a in range(q):  # driver-loop: over the etas
        p[a * q + a] = se[base + a]
    if sh.full:
        var idx = base + q
        for a in range(1, q):  # driver-loop: over OMEGA's rows
            for b in range(a):  # driver-loop: over OMEGA's columns
                p[a * q + b] = se[idx]
                p[b * q + a] = se[idx]
                idx += 1
    return arr


def _fitted_phi(model: PythonObject, context: PythonObject, mut req: NlmeRequest, required: Bool) raises -> Bool:
    """The fitted phi into req.phi when the estimator is fitted; a
    NotFittedError when `required`."""
    var fields = py_attr(model, "__dict__")
    var key = PythonObject("_nlme_phi")
    if not Bool(py=py_call(py_attr(fields, "__contains__"), key)):
        if required:
            raise Error("NotFittedError: This NonlinearMixedEffects instance is not fitted yet. Call 'fit' first.")
        return False
    req.phi = _floats(py_item(fields, key), "_nlme_phi", context)
    return True


def _nlme_predict[C: NlmeColumn](model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    var parsed = _parse(model, context)
    var req = parsed.req.copy()
    _ = _fitted_phi(model, context, req, True)
    var kind = _str(py_item(args, PythonObject(11)), "kind")
    if kind != "ipred" and kind != "pred":
        raise Error("ValueError: kind must be 'ipred' or 'pred', not '" + kind + "'")
    var cols = _admit_records(args, 0, False, parsed.model, parsed.ncov_needed, context)
    # the fitted subjects' etas by id (ascending ids, binary search per subject)
    var fids = admit_f32(py_attr(model, "subject_ids_"), 1, "subject_ids_", context, finite=False)
    var feta = admit_f32(py_attr(model, "eta_"), -1, "eta_", context, finite=False)
    var nf = fids.rows * fids.cols
    var q = parsed.q
    var fip = _F32P(unsafe_from_address=fids.address)
    var fep = _F32P(unsafe_from_address=feta.address)
    var dg = List[Float32]()
    var order = List[Int]()
    with GILReleased(Python()):
        var rec = nlme_records(cols.input)
        var n_sub = rec.n_sub
        req.eta = List[Float32](length=n_sub * MQ, fill=Float32(0.0))
        var etp = _F32P(unsafe_from_address=Int(req.eta.unsafe_ptr()))
        var sip = _F32P(unsafe_from_address=Int(rec.sub_id.unsafe_ptr()))

        def look(s: Int) {imm etp, imm sip, imm fip, imm fep, imm nf, imm q}:
            var lo = 0
            var hi = nf
            var want = sip[s]
            while lo < hi:  # driver-loop: one binary search over the fitted ids
                var mid = (lo + hi) // 2
                if fip[mid] < want:
                    lo = mid + 1
                else:
                    hi = mid
            if lo < nf and fip[lo] == want:
                for a in range(q):  # driver-loop: over the etas
                    etp[s * MQ + a] = fep[lo * q + a]

        host_parallelize(look, n_sub)
        req.pred_only = True
        order = rec.order.copy()
        dg = C.predict(rec^, req)
    _ = cols^
    _ = fids^
    _ = feta^
    return _scatter(dg, DG_STRIDE, order, DG_IPRED if kind == "ipred" else DG_PRED, context)


def _nlme_simulate[C: NlmeColumn](model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    var parsed = _parse(model, context)
    var req = parsed.req.copy()
    _ = _fitted_phi(model, context, req, False)
    var seed = Int(py=py_item(args, PythonObject(11)))
    if seed < 0:
        raise Error("ValueError: seed must be a non-negative integer")
    req.seed = UInt64(seed)
    var cols = _admit_records(args, 0, False, parsed.model, parsed.ncov_needed, context)
    var sim = List[Float32]()
    var order = List[Int]()
    with GILReleased(Python()):
        var rec = nlme_records(cols.input)
        order = rec.order.copy()
        sim = C.simulate(rec^, req)
    _ = cols^
    return _scatter(sim, 1, order, 0, context)


def nlme_door[C: NlmeColumn](args_ptr: PyObjectPtr) -> PyObjectPtr:
    """The C entry body: `(model, operation, args, context)`."""
    try:
        var call = PythonObject(from_borrowed=args_ptr)
        var model = py_item(call, PythonObject(0))
        var operation = Int(py=py_item(call, PythonObject(1)))
        var args = py_item(call, PythonObject(2))
        var context = py_item(call, PythonObject(3))
        if operation == NLME_OP_INITIALIZE:
            return _nlme_initialize(model, args).steal_data()
        classical_connect_numpy(context)
        if operation == NLME_OP_FIT:
            return _nlme_fit[C](model, args, context).steal_data()
        if operation == NLME_OP_PREDICT:
            return _nlme_predict[C](model, args, context).steal_data()
        if operation == NLME_OP_SIMULATE:
            return _nlme_simulate[C](model, args, context).steal_data()
        raise Error("RuntimeError: unknown NonlinearMixedEffects operation " + String(operation))
    except error:
        var text = String(error)
        if text.startswith("NotFittedError:"):
            try:
                ref cpy = Python().cpython()
                var cls = causal_borrowed_item(cpy.PyTuple_GetItem(args_ptr, 3), "active_not_fitted_class")
                return causal_set_exception(error_without_class(error, "NotFittedError"), cls)
            except nested:
                return raise_python_exception(nested)
        if text.startswith("TypeError:"):
            return raise_python_exception(error_without_class(error, "TypeError"), ExceptionType.TypeError)
        if text.startswith("RuntimeError:"):
            return raise_python_exception(error_without_class(error, "RuntimeError"), ExceptionType("PyExc_RuntimeError"))
        return raise_python_exception(error_without_class(error, "ValueError"), ExceptionType.ValueError)
