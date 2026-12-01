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
(nlme/route_host.mojo or nlme/route_device.mojo), or with `device='cpu'` in
the GPU binary its CPU route `H` (lane nlme-2, chosen once per public call in
UNPACK; lane nlme-light-1: nlme/route_cpu.mojo, the host binaries' units, so
the GPU binary compiles no host body). A route runs the base unit itself and
the family's other units (nlme/unit_abi.mojo) by one native call.
PACK: the fitted attributes and the per-record arrays (input order).

THE FAMILY'S OWN DOOR. Operation codes 0..3 are this family's alone; no
other family's dispatch chain tests them, and this door tests no other
family's code. A later method (SAEM, importance sampling) is a new method
word (nlme/layout.mojo), not a new operation.

    0  initialize  store the constructor values (validated at fit)
    1  fit         (ID, TIME, DV, AMT, EVID, MDV, RATE, CMT, SS, II, ADDL, COV)
    2  predict     (ID, TIME, AMT, EVID, MDV, RATE, CMT, SS, II, ADDL, COV, kind)
    3  simulate    (ID, TIME, AMT, EVID, MDV, RATE, CMT, SS, II, ADDL, COV, seed)
    4  read_nmtran (control_stream,)                       lane nmtran-1: bindings/nlme_nmtran_door.mojo
    5  from_nmtran (control_stream, params, kwdefaults)
    6  to_nmtran   ()
Codes 4..6 are tested after 0..3, so the family's own operations pay nothing for them; a fit of an estimator
built by from_nmtran also packs its NONMEM-order outputs (one dictionary lookup per fit for every other fit).
"""
from std.python import Python, PythonObject
from std.python._cpython import PyObjectPtr, GILReleased
from std.python.bindings import ExceptionType, raise_python_exception
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work
from bindings.native_error_class import error_without_class
from bindings.causal_exception_unpack import causal_borrowed_item, causal_set_exception
from bindings.py_balanced import py_call, py_setattr, py_item, py_type, py_contains
from bindings.py_attr import py_attr
from bindings.native_loaded_module_door import native_loaded_module
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.classical_arrays_door import classical_address
from bindings.admitted_input_unpack import admit_f32, admit_typed, admitted_storage, AdmittedX
from nlme.layout import (
    MQ, MC, MODEL_ONE_CMT, MODEL_ONE_CMT_ORAL, MODEL_TWO_CMT, MODEL_TWO_CMT_ORAL, MODEL_THREE_CMT,
    MODEL_THREE_CMT_ORAL,
    METHOD_FO, METHOD_FOCE, METHOD_FOCEI, METHOD_LAPLACE, METHOD_SAEM, COVMAT_SANDWICH, COVMAT_R, COVMAT_S, ERROR_ADDITIVE,
    ERROR_PROPORTIONAL, ERROR_COMBINED, ERROR_COMBINED1,
    ETA_EXPONENTIAL, ETA_ADDITIVE, ETA_PROPORTIONAL, COV_POWER, COV_EXPONENTIAL, COV_LINEAR,
    DG_STRIDE, DG_PRED, DG_IPRED, DG_IWRES, DG_CWRES, model_params, sigma_params, model_is_oral,
    MODEL_ONE_CMT_RATE, MODEL_ONE_CMT_ORAL_RATE, MODEL_THREE_CMT_RATE, MODEL_ONE_CMT_KCL, MODEL_ONE_CMT_ORAL_KCL,
    NLME_LAPLACE_BUILT, NLME_LAPLACE_REFUSAL,
)
from nlme.records import NlmeRecordInput, NlmeRecords, nlme_records
from nlme.driver import NlmeShape, NlmeFitResult, nlme_omega
from nlme.fit import NlmeRequest, NlmeColumn
from nlme.settings import NlmeSettings, nlme_request
from core.device_route import DEVICE_INSTALL, device_code, device_refusal
from core.function_device import function_device_decide
from nlme.saem_types import SaemFitResult
from bindings.nlme_saem_unpack import SAEM_PARAMETERS, saem_parameter_names, saem_settings, saem_pack
from checks.numerics import identical_mul64, identical_log64
from bindings.nlme_nmtran_door import nmtran_read, nmtran_from, nmtran_to, nmtran_pack_fit

comptime NLME_OP_INITIALIZE = 0
comptime NLME_OP_FIT = 1
comptime NLME_OP_PREDICT = 2
comptime NLME_OP_SIMULATE = 3
# lane nmtran-1: NM-TRAN control streams (bindings/nlme_nmtran_door.mojo), after the family's own codes
comptime NLME_OP_READ_NMTRAN = 4
comptime NLME_OP_FROM_NMTRAN = 5
comptime NLME_OP_TO_NMTRAN = 6

comptime _NLME_PI = Float64(3.141592653589793)   # nlme/saem_driver.mojo `_PI` (the log-likelihood constant)
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]

#: The constructor's parameters, in its order (python/mojolearn/_pmx_estimator.py): the
#: family's 15 (lane nlme-2's covariance_matrix and device included), then
#: SAEM's (lane saem-1, bindings/nlme_saem_unpack.mojo; merge-wave-5), then the
#: bounds, fixed parameters and parameterization (lane pmx-gaps-2; the names in `_nlme_initialize`).
comptime NLME_PMX2_PARAMETERS = 8
comptime NLME_PARAMETERS = 15 + SAEM_PARAMETERS + NLME_PMX2_PARAMETERS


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
    elif model == MODEL_TWO_CMT_ORAL:
        names.append("KA")
        names.append("CL")
        names.append("V1")
        names.append("Q")
        names.append("V2")
    elif model >= MODEL_ONE_CMT_RATE:
        # lane pmx-gaps-2: the rate-constant forms (NONMEM TRANS1 names; central compartment 1)
        if model_is_oral(model):
            names.append("KA")
        names.append("K")
        if model == MODEL_ONE_CMT_KCL or model == MODEL_ONE_CMT_ORAL_KCL:
            names.append("CL")
        elif model <= MODEL_ONE_CMT_ORAL_RATE:
            names.append("V")
        else:
            names.append("V1")
            names.append("K12")
            names.append("K21")
            if model >= MODEL_THREE_CMT_RATE:
                names.append("K13")
                names.append("K31")
    else:
        # lane pmx-gaps-1: the three-compartment models (NONMEM ADVAN11 / ADVAN12 TRANS4 names)
        if model == MODEL_THREE_CMT_ORAL:
            names.append("KA")
        names.append("CL")
        names.append("V1")
        names.append("Q2")
        names.append("V2")
        names.append("Q3")
        names.append("V3")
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
    raise Error("ValueError: " + what + " names " + name.upper() + ", which is not a parameter of this model (" + known + ")")


def _floats_shaped(value: PythonObject, what: String, context: PythonObject, mut ndim: Int, mut cols: Int) raises -> List[Float64]:
    """A sequence of numbers (any rank up to 2, row-major) as float64, admitted as float64 words (smoke2-pharm,
    2026-11-30: was float32, so a constructor value such as omega 0.09 reached the fit as 0.0900000035762787 and a
    FIXED parameter was reported as that, not as the value given; test_nlme_gaps2_boundary omega_and_sigma_fixed).
    `ndim` and `cols` receive the input's rank and its column count (1 below rank 2)."""
    var x = admit_typed(value, "<f8", -1, what, context)
    ndim = len(x.shape)
    if ndim > 2:
        raise Error("ValueError: " + what + " must have at most 2 dimensions, got " + String(ndim))
    var n = 1
    for d in range(ndim):  # driver-loop: over the input's axes (at most two)
        n *= x.shape[d]
    cols = x.shape[1] if ndim == 2 else 1
    var p = _F64P(unsafe_from_address=x.addr)
    var out = List[Float64](capacity=n)
    for i in range(n):  # driver-loop: over a constructor vector's entries (model size)
        out.append(p[i])
    _ = x^
    return out^


def _floats(value: PythonObject, what: String, context: PythonObject) raises -> List[Float64]:
    """A sequence of numbers (any rank up to 2, row-major) as float64 (`_floats_shaped`)."""
    var ndim = 0
    var cols = 1
    return _floats_shaped(value, what, context, ndim, cols)


@fieldwise_init
struct _Parsed(Copyable, Movable):
    var req: NlmeRequest
    var model: Int
    var k: Int
    var q: Int
    var ncov_needed: Int
    var host: Bool               # lane nlme-2: run the host column (device='cpu', or a CPU-only binary)


def _parse[HAS_GPU: Bool](model_obj: PythonObject, context: PythonObject) raises -> _Parsed:
    """UNPACK: the constructor values (attributes of the estimator) as typed
    settings; `nlme_request` (nlme/settings.mojo) validates the values and
    lays out the spec words and the starting phi."""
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
    elif mname == "three_compartment":
        model = MODEL_THREE_CMT
    elif mname == "three_compartment_oral":
        model = MODEL_THREE_CMT_ORAL
    else:
        raise Error("ValueError: model must be 'one_compartment', 'one_compartment_oral', 'two_compartment', "
                    "'two_compartment_oral', 'three_compartment' or 'three_compartment_oral', not '" + mname + "'")
    # lane pmx-gaps-2: the parameterisation, once per public call: the clearance form (NONMEM TRANS2 / TRANS4, the
    # default), the rate constants (TRANS1), or K and CL (one-compartment models: V = CL / K)
    var trans = _str(py_attr(model_obj, "parameterization"), "parameterization")
    if trans == "rate":
        model = model + (MODEL_ONE_CMT_RATE - MODEL_ONE_CMT)
    elif trans == "rate_clearance":
        if model != MODEL_ONE_CMT and model != MODEL_ONE_CMT_ORAL:
            raise Error("ValueError: parameterization='rate_clearance' (K and CL) is offered for the one-compartment "
                        "models; use 'clearance' or 'rate' for " + mname)
        model = MODEL_ONE_CMT_KCL if model == MODEL_ONE_CMT else MODEL_ONE_CMT_ORAL_KCL
    elif trans != "clearance":
        raise Error("ValueError: parameterization must be 'clearance', 'rate' or 'rate_clearance', not '" + trans + "'")
    var meth = _str(py_attr(model_obj, "method"), "method")
    var method = 0
    if meth == "fo":
        method = METHOD_FO
    elif meth == "foce":
        method = METHOD_FOCE
    elif meth == "focei":
        method = METHOD_FOCEI
    elif meth == "laplace":
        # deferred (nlme/layout.mojo NLME_LAPLACE_BUILT): refused by name unless built with -D MOJOLEARN_NLME_LAPLACE
        comptime if NLME_LAPLACE_BUILT:
            method = METHOD_LAPLACE
        else:
            raise Error(NLME_LAPLACE_REFUSAL)
    elif meth == "saem":
        method = METHOD_SAEM
    else:
        comptime if NLME_LAPLACE_BUILT:
            raise Error("ValueError: method must be 'fo', 'foce', 'focei', 'laplace' or 'saem', not '" + meth + "'")
        else:
            raise Error("ValueError: method must be 'fo', 'foce', 'focei' or 'saem', not '" + meth + "'")
    var ename = _str(py_attr(model_obj, "error"), "error")
    var error = 0
    if ename == "additive":
        error = ERROR_ADDITIVE
    elif ename == "proportional":
        error = ERROR_PROPORTIONAL
    elif ename == "combined" or ename == "combined2":
        # variances add (NONMEM Y = F + F*EPS(1) + EPS(2); nlmixr2 'combined2', its default); 'combined2' an alias
        error = ERROR_COMBINED
    elif ename == "combined1":
        # lane pmx-gaps-2: standard deviations add (nlmixr2 'combined1'): the extended width
        error = ERROR_COMBINED1
    else:
        raise Error("ValueError: error must be 'additive', 'proportional', 'combined' (or 'combined2', variances add) "
                    "or 'combined1' (standard deviations add), not '" + ename + "'")
    var st = NlmeSettings(model, method, error)
    var names = _param_names(model)
    # lane pmx-gaps-2: ALAG1 and F1 (doses into CMT 1) as estimated parameters, named after the model's own
    _dose_parameters(py_attr(model_obj, "dose_parameters"), st, names)
    var k = len(names)
    for req_name in ["theta", "omega", "sigma"]:  # driver-loop: over the three required initial estimates
        if py_attr(model_obj, String(req_name)) is None:
            raise Error("ValueError: " + String(req_name) + " (initial estimates) is required")
    st.theta = _floats(py_attr(model_obj, "theta"), "theta", context)
    # etas: which parameters carry one, in OMEGA's order
    var eta_obj = py_attr(model_obj, "eta")
    var q = 0
    if eta_obj is None:
        for i in range(k):  # driver-loop: over the structural parameters
            st.eta_of[i] = i
        q = k
    else:
        if _is_str(eta_obj):
            raise Error("TypeError: eta must be a sequence of parameter names or None")
        q = _len(eta_obj)
        if q < 1 or q > MQ:
            raise Error("ValueError: eta must name between 1 and " + String(MQ) + " parameters")
        for a in range(q):  # driver-loop: over the etas
            var pk = _index_of(names, _str(py_item(eta_obj, PythonObject(a)), "each eta name"), "eta")
            if st.eta_of[pk] >= 0:
                raise Error("ValueError: eta names " + names[pk] + " twice")
            st.eta_of[pk] = a
    st.q = q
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
        if st.eta_of[i] >= 0:
            st.eta_kind[i] = kinds[st.eta_of[i]]
    # OMEGA: q variances (diagonal) or a q x q matrix (full block)
    var om_ndim = 0
    var om_cols = 1
    var omv = _floats_shaped(py_attr(model_obj, "omega"), "omega", context, om_ndim, om_cols)
    st.omega_full = om_ndim == 2 and om_cols > 1
    for i in range(len(omv)):  # driver-loop: over OMEGA's entries (q x q at most, q <= 5)
        st.omega.append(omv[i])
    st.sigma = _floats(py_attr(model_obj, "sigma"), "sigma", context)
    # covariate effects
    var cv_obj = py_attr(model_obj, "covariates")
    var c = 0 if cv_obj is None else _len(cv_obj)
    if c > MC:
        raise Error("ValueError: at most " + String(MC) + " covariate effects are supported")
    st.c = c
    var ncov_needed = 0
    for e in range(c):  # driver-loop: over the covariate effects
        var item = py_item(cv_obj, PythonObject(e))
        if _len(item) != 5:
            raise Error("ValueError: each covariate effect is (parameter, column, kind, reference, initial)")
        st.cov_param[e] = _index_of(names, _str(py_item(item, PythonObject(0)), "a covariate's parameter"),
                                    "covariates")
        var col = Int(py=py_item(item, PythonObject(1)))
        if col < 0:
            raise Error("ValueError: a covariate column must be >= 0")
        st.cov_col[e] = col
        ncov_needed = max(ncov_needed, col + 1)
        var kn = _str(py_item(item, PythonObject(2)), "a covariate's kind")
        if kn == "power":
            st.cov_kind[e] = COV_POWER
        elif kn == "exponential":
            st.cov_kind[e] = COV_EXPONENTIAL
        elif kn == "linear":
            st.cov_kind[e] = COV_LINEAR
        else:
            raise Error("ValueError: a covariate's kind must be 'power', 'exponential' or 'linear', not '" + kn + "'")
        st.cov_ref[e] = Float64(py=py_item(item, PythonObject(3)))
        st.cov_init[e] = Float64(py=py_item(item, PythonObject(4)))
    st.max_iter = Int(py=py_attr(model_obj, "max_iter"))
    st.tol = Float64(py=py_attr(model_obj, "tol"))
    st.max_inner = Int(py=py_attr(model_obj, "max_inner_iter"))
    st.covariance = Int(py=py_attr(model_obj, "covariance")) != 0
    st.matrix = _covariance_matrix(py_attr(model_obj, "covariance_matrix"))
    # lane pmx-gaps-2: THETA bounds and fixed parameters, read once per public call (None: none)
    _bounds_into(py_attr(model_obj, "theta_bounds"), k, "theta_bounds", st.theta_has_lo, st.theta_lo,
                 st.theta_has_hi, st.theta_hi)
    _flags_into(py_attr(model_obj, "theta_fixed"), k, "theta_fixed", st.theta_fixed)
    _bounds_into(py_attr(model_obj, "covariate_bounds"), c, "covariate_bounds", st.cov_has_lo, st.cov_lo,
                 st.cov_has_hi, st.cov_hi)
    _flags_into(py_attr(model_obj, "covariate_fixed"), c, "covariate_fixed", st.cov_fixed)
    var omf = py_attr(model_obj, "omega_fixed")
    if _is_bool(omf):
        st.omega_block_fixed = Bool(py=omf)
    else:
        _flags_into(omf, q, "omega_fixed", st.omega_fixed)
    var sgf = py_attr(model_obj, "sigma_fixed")
    if _is_bool(sgf):
        var all_fixed = Bool(py=sgf)
        for i in range(sigma_params(error)):  # driver-loop: over the residual parameters
            st.sigma_fixed[i] = all_fixed
    else:
        _flags_into(sgf, sigma_params(error), "sigma_fixed", st.sigma_fixed)
    var host = _device_host[HAS_GPU](py_attr(model_obj, "device"))
    var req = nlme_request(st)
    return _Parsed(req^, model, k, q, ncov_needed, host)


def _dose_parameters(value: PythonObject, mut st: NlmeSettings, mut names: List[String]) raises:
    """`dose_parameters`: None, or names among 'ALAG1' (the lag time of doses into CMT 1) and 'F1' (their
    bioavailability), case-insensitive, each at most once. They become structural parameters after the model's own,
    ALAG1 first (theta, eta, covariates and the bounds name them so); lane pmx-gaps-2."""
    if value is None:
        return
    if _is_str(value):
        raise Error("TypeError: dose_parameters must be None or a sequence of names ('ALAG1', 'F1')")
    for i in range(_len(value)):  # driver-loop: over at most two names
        var w = _str(py_item(value, PythonObject(i)), "each dose_parameters name")
        if w == "alag1":
            if st.dose_alag:
                raise Error("ValueError: dose_parameters names ALAG1 twice")
            st.dose_alag = True
        elif w == "f1":
            if st.dose_f:
                raise Error("ValueError: dose_parameters names F1 twice")
            st.dose_f = True
        else:
            raise Error("ValueError: dose_parameters takes 'ALAG1' and 'F1' (doses into CMT 1), not '" + w + "'")
    if st.dose_alag:
        names.append("ALAG1")
    if st.dose_f:
        names.append("F1")


def _is_bool(value: PythonObject) raises -> Bool:
    return py_type(value) is py_type(PythonObject(True))


def _flags_into(value: PythonObject, n: Int, what: String, mut flags: List[Bool]) raises:
    """`what`: None (nothing fixed) or n booleans, one per parameter in order (lane pmx-gaps-2)."""
    if value is None:
        return
    if _is_str(value) or _is_bool(value):
        raise Error("TypeError: " + what + " must be None or a sequence of " + String(n) + " booleans")
    if _len(value) != n:
        raise Error("ValueError: " + what + " must hold " + String(n) + " booleans (one per parameter), got "
                    + String(_len(value)))
    for i in range(n):  # driver-loop: over a model-size vector
        var item = py_item(value, PythonObject(i))
        if not _is_bool(item):
            raise Error("TypeError: each entry of " + what + " must be True or False")
        flags[i] = Bool(py=item)


def _bounds_into(value: PythonObject, n: Int, what: String, mut has_lo: List[Bool], mut lo: List[Float64],
                 mut has_hi: List[Bool], mut hi: List[Float64]) raises:
    """`what`: None (no bounds) or n pairs (lower, upper), one per parameter in order, either side None for no
    bound (NONMEM's $THETA (lower, initial, upper); lane pmx-gaps-2)."""
    if value is None:
        return
    if _is_str(value):
        raise Error("TypeError: " + what + " must be None or a sequence of (lower, upper) pairs")
    if _len(value) != n:
        raise Error("ValueError: " + what + " must hold " + String(n) + " (lower, upper) pairs (one per parameter), got "
                    + String(_len(value)))
    for i in range(n):  # driver-loop: over a model-size vector
        var pair = py_item(value, PythonObject(i))
        if pair is None:
            continue
        if _is_str(pair) or _len(pair) != 2:
            raise Error("ValueError: each entry of " + what + " is None or a (lower, upper) pair")
        var a = py_item(pair, PythonObject(0))
        var b = py_item(pair, PythonObject(1))
        if a is not None:
            has_lo[i] = True
            lo[i] = Float64(py=a)
        if b is not None:
            has_hi[i] = True
            hi[i] = Float64(py=b)
        if has_lo[i] and has_hi[i] and not (lo[i] < hi[i]):
            raise Error("ValueError: a lower bound in " + what + " must be below its upper bound")


def _covariance_matrix(value: PythonObject) raises -> Int:
    """NONMEM's $COVARIANCE MATRIX= (lane nlme-2): 'sandwich' (R^-1 S R^-1, the
    default; nlmixr2's 'r,s' is the same form), 'r' (2 R^-1) or 's' (4 S^-1),
    case-insensitive."""
    var word = _str(value, "covariance_matrix")
    if word == "sandwich" or word == "r,s":
        return COVMAT_SANDWICH
    if word == "r":
        return COVMAT_R
    if word == "s":
        return COVMAT_S
    raise Error("ValueError: covariance_matrix must be 'sandwich' (or 'r,s'), 'R' or 'S', not '" + word + "'")


def _device_host[HAS_GPU: Bool](value: PythonObject) raises -> Bool:
    """`device=` (lane nlme-2), read once per public call: None (this
    installation's device), exact 'gpu' or 'cpu', in the estimators' words
    (core/device_route.mojo, core/function_device.mojo). True when the host
    column runs: an explicit 'cpu' in the GPU binary (its host column, the same
    source as the CPU binding's), or any accepted value in the CPU binary. An
    explicit 'gpu' in the CPU binary is refused (`device_gpu_absent`)."""
    var request = DEVICE_INSTALL
    if value is not None:
        var code = device_code(String(py=value)) if _is_str(value) else -1
        if code < 0:
            device_refusal(String(py=py_call(native_loaded_module("builtins").repr, value)))
        request = code
    var device = function_device_decide(request, not HAS_GPU, True, True, "NonlinearMixedEffects")
    return device.host_beside or not HAS_GPU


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
    # the host's task count with its grain floor (perf-audit-12: was capped at 64 tasks whatever the host's cores)
    var tasks = max(1, host_predict_task_count_work(n, n))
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
    var tasks = max(1, host_predict_task_count_work(rows, rows * w))  # the host's task count (was capped at 64)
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
               "tol", "max_inner_iter", "covariance", "covariance_matrix", "device"]:  # driver-loop: over the constructor's parameter names
        names.append(String(nm))
    saem_parameter_names(names)
    # lane pmx-gaps-2: the bounds and fixed parameters, after SAEM's (the constructor's order)
    for nm in ["theta_bounds", "theta_fixed", "covariate_bounds", "covariate_fixed", "omega_fixed",
               "sigma_fixed", "parameterization", "dose_parameters"]:  # driver-loop: over the constructor's parameter names
        names.append(String(nm))
    for i in range(NLME_PARAMETERS):  # driver-loop: over the constructor's parameters
        py_setattr(model, names[i], py_item(args, PythonObject(i)))
    return PythonObject(None)


def _nlme_fit[C: NlmeColumn, H: NlmeColumn, HAS_GPU: Bool](model: PythonObject, args: PythonObject,
                                                         context: PythonObject) raises -> PythonObject:
    var parsed = _parse[HAS_GPU](model, context)
    if parsed.req.method == METHOD_SAEM:
        return _nlme_fit_saem[C, H](model, args, context, parsed)
    var host = parsed.host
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
        if host:
            res = H.fit(rec^, req)
        else:
            res = C.fit(rec^, req)
    _ = cols^
    return _nlme_pack_fit(model, res, req.sh, order, sub_id, n_sub, n_obs, context)


def _nlme_fit_saem[C: NlmeColumn, H: NlmeColumn](model: PythonObject, args: PythonObject, context: PythonObject,
                                                 parsed: _Parsed) raises -> PythonObject:
    """method='saem' (lane saem-1): the SAEM settings unpacked once, the
    column's SAEM fit, the family's fitted attributes and SAEM's own. The
    column is `H` when `device=` chose the host (lane nlme-2, parsed.host;
    merge-wave-5), else `C`."""
    var host = parsed.host
    var st = saem_settings(model)
    var cols = _admit_records(args, 0, True, parsed.model, parsed.ncov_needed, context)
    var req = parsed.req.copy()
    var res = SaemFitResult()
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
        if host:
            res = H.fit_saem(rec^, req, st)
        else:
            res = C.fit_saem(rec^, req, st)
    _ = cols^
    _ = _nlme_pack_fit(model, res.base, req.sh, order, sub_id, n_sub, n_obs, context)
    saem_pack(model, res, req.sh, n_sub, context)
    return model


def _nlme_pack_fit(model: PythonObject, res: NlmeFitResult, sh: NlmeShape, order: List[Int], sub_id: List[Float32],
                   n_sub: Int, n_obs: Int, context: PythonObject) raises -> PythonObject:
    """PACK of a fit: the family's fitted attributes (lane saem-1 moved them
    here unchanged from `_nlme_fit`, so the SAEM fit packs the same ones)."""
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
    # lane nlme-2: the covariance step's correlation matrix, its eigenvalues and condition number, and
    # NONMEM's message when the step failed ("" otherwise)
    py_setattr(model, "correlation_", _mat64(res.corr, sh.p, context))
    # lane pmx-gaps-2: the eigenvalues of the estimated parameters' correlation (p, or the free ones when some are fixed)
    py_setattr(model, "covariance_eigenvalues_", _vec64(res.eig, 0, len(res.eig), context))
    py_setattr(model, "condition_number_", PythonObject(res.cond))
    py_setattr(model, "covariance_message_", PythonObject(res.cov_message))
    py_setattr(model, "ofv_", PythonObject(res.ofv))
    # lane pmx-e2e-1: the log-likelihood with its constant and the criteria nlmixr2 prints beside its OBJF (logLik,
    # AIC, BIC): -2 LL = OFV + N log(2 pi) with N the observations, AIC = -2 LL + 2 p, BIC = -2 LL + p log N, p the
    # estimated parameters. Once per fit; with SAEM the OFV is the importance-sampling one, so loglik_ = loglik_is_.
    var m2ll = res.ofv + identical_mul64(Float64(n_obs), identical_log64(identical_mul64(Float64(2.0), _NLME_PI)))
    py_setattr(model, "loglik_", PythonObject(identical_mul64(Float64(-0.5), m2ll)))
    # lane pmx-gaps-2: p counts the estimated parameters only (a fixed one is not estimated)
    var p_est = sh.p if res.n_est < 0 else res.n_est
    py_setattr(model, "aic_", PythonObject(m2ll + Float64(2 * p_est)))
    py_setattr(model, "bic_", PythonObject(m2ll + identical_mul64(Float64(p_est), identical_log64(Float64(n_obs)))))
    py_setattr(model, "gradient_", _vec64(res.grad, 0, sh.p, context))
    py_setattr(model, "n_iter_", PythonObject(res.n_iter))
    py_setattr(model, "n_evaluations_", PythonObject(res.n_eval))
    py_setattr(model, "converged_", PythonObject(res.status <= 1))
    py_setattr(model, "n_subjects_", PythonObject(n_sub))
    py_setattr(model, "n_observations_", PythonObject(n_obs))
    py_setattr(model, "eta_shrinkage_", _vec64(res.eta_shrinkage, 0, q, context))
    py_setattr(model, "eps_shrinkage_", PythonObject(res.eps_shrinkage))
    # lane pmx-gaps-2: NONMEM's other shrinkage forms (ETASHRINKVR, EBVSHRINKSD / VR, EPSSHRINKVR), fractions
    py_setattr(model, "eta_shrinkage_vr_", _vec64(res.eta_shrinkage_vr, 0, q, context))
    py_setattr(model, "ebv_shrinkage_", _vec64(res.ebv_shrinkage, 0, q, context))
    py_setattr(model, "ebv_shrinkage_vr_", _vec64(res.ebv_shrinkage_vr, 0, q, context))
    py_setattr(model, "eps_shrinkage_vr_", PythonObject(res.eps_shrinkage_vr))
    # EBEs and subjects
    py_setattr(model, "eta_", _rows32(res.eta, MQ, n_sub, q, context))
    py_setattr(model, "subject_ids_", _rows32(sub_id, 1, n_sub, 0, context))
    # per record, input order
    py_setattr(model, "pred_", _scatter(res.dg, DG_STRIDE, order, DG_PRED, context))
    py_setattr(model, "ipred_", _scatter(res.dg, DG_STRIDE, order, DG_IPRED, context))
    py_setattr(model, "iwres_", _scatter(res.dg, DG_STRIDE, order, DG_IWRES, context))
    py_setattr(model, "cwres_", _scatter(res.dg, DG_STRIDE, order, DG_CWRES, context))
    py_setattr(model, "_nlme_phi", _vec64(res.phi, 0, sh.p, context))
    # lane nmtran-1: an estimator built by from_nmtran also gets its estimates in NONMEM's order (one dictionary
    # lookup per fit for every other estimator; the control stream is parsed once, here, outside every loop)
    if py_contains(py_attr(model, "__dict__"), PythonObject("_nmtran_text")):
        nmtran_pack_fit(model, res, sh, context)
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
    if not py_contains(fields, key):
        if required:
            raise Error("NotFittedError: This NonlinearMixedEffects instance is not fitted yet. Call 'fit' first.")
        return False
    req.phi = _floats(py_item(fields, key), "_nlme_phi", context)
    return True


def _nlme_predict[C: NlmeColumn, H: NlmeColumn, HAS_GPU: Bool](model: PythonObject, args: PythonObject,
                                                             context: PythonObject) raises -> PythonObject:
    var parsed = _parse[HAS_GPU](model, context)
    var host = parsed.host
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

        # perf-audit-12: chunks of subjects per task (the host's task count), not one task per subject for a single
        # binary search each
        var l_tasks = max(1, host_predict_task_count_work(n_sub, n_sub * 16))
        var l_chunk = (n_sub + l_tasks - 1) // l_tasks

        def look(t: Int) {imm etp, imm sip, imm fip, imm fep, imm nf, imm q, imm l_chunk, imm n_sub}:
            for s in range(t * l_chunk, min(n_sub, t * l_chunk + l_chunk)):  # this task's subjects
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

        host_parallelize(look, l_tasks)
        req.pred_only = True
        order = rec.order.copy()
        if host:
            dg = H.predict(rec^, req)
        else:
            dg = C.predict(rec^, req)
    _ = cols^
    _ = fids^
    _ = feta^
    return _scatter(dg, DG_STRIDE, order, DG_IPRED if kind == "ipred" else DG_PRED, context)


def _nlme_simulate[C: NlmeColumn, H: NlmeColumn, HAS_GPU: Bool](model: PythonObject, args: PythonObject,
                                                              context: PythonObject) raises -> PythonObject:
    var parsed = _parse[HAS_GPU](model, context)
    var host = parsed.host
    var req = parsed.req.copy()
    _ = _fitted_phi(model, context, req, False)
    var seed = Int(py=py_item(args, PythonObject(11)))
    if seed < 0:
        raise Error("ValueError: seed must be a non-negative integer")
    req.seed = UInt64(seed)
    # n_replicates (lane nlme-sim-1): None is one simulation, returned as one row per record (as before); an int
    # K >= 1 is K replicates in the one launch, returned as (K, n_records). Read once per call.
    var reps = py_item(args, PythonObject(12))
    var stacked = not (reps is None)
    req.n_rep = 1
    if stacked:
        var b = native_loaded_module("builtins")
        if py_type(reps) is not b.int:
            raise Error("TypeError: n_replicates must be an int or None")
        req.n_rep = Int(py=reps)
        if req.n_rep < 1:
            raise Error("ValueError: n_replicates must be at least 1")
    var cols = _admit_records(args, 0, False, parsed.model, parsed.ncov_needed, context)
    if req.n_rep * cols.input.n >= 2147483647:
        raise Error("ValueError: n_replicates times the records exceeds 2^31")
    var sim = List[Float32]()
    var order = List[Int]()
    with GILReleased(Python()):
        var rec = nlme_records(cols.input)
        order = rec.order.copy()
        if host:
            sim = H.simulate(rec^, req)
        else:
            sim = C.simulate(rec^, req)
    _ = cols^
    if not stacked:
        return _scatter(sim, 1, order, 0, context)
    return _scatter_replicates(sim, req.n_rep, order, context)


def _scatter_replicates(sim: List[Float32], n_rep: Int, order: List[Int], context: PythonObject) raises -> PythonObject:
    """A (n_rep, n) float32 array: replicate r's sorted records (sim[r n ..]) back in input order, parallel over
    (replicate, chunk) units (lane nlme-sim-1; `_scatter` per replicate)."""
    var n = len(order)
    var arr = admitted_storage(Python.tuple(n_rep, n), "<f4", context)
    var dst = _F32P(unsafe_from_address=Int(py=classical_address(arr)))
    var src = _F32P(unsafe_from_address=Int(sim.unsafe_ptr()))
    var op = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(order.unsafe_ptr()))
    # the host's task count over every replicate's records, split per replicate (was capped at 64 chunks)
    var units = max(1, host_predict_task_count_work(n * n_rep, n * n_rep))
    var chunks = max(1, (units + max(n_rep, 1) - 1) // max(n_rep, 1))
    var chunk = (n + chunks - 1) // chunks

    def task(t: Int) {imm dst, imm src, imm op, imm chunk, imm chunks, imm n}:
        var r = t // chunks
        var c = t % chunks
        for p in range(c * chunk, min(n, c * chunk + chunk)):  # driver-loop: over one chunk's records (parallel units)
            dst[r * n + op[p]] = src[r * n + p]

    with GILReleased(Python()):
        host_parallelize(task, n_rep * chunks)
    return arr


def nlme_door[C: NlmeColumn, H: NlmeColumn, HAS_GPU: Bool](args_ptr: PyObjectPtr) -> PyObjectPtr:
    """The C entry body: `(model, operation, args, context)`. `C` is the
    binary's column, `H` its host column (the same as `C` in the CPU binary),
    `HAS_GPU` whether `C` is the device column (lane nlme-2: `device=`)."""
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
            return _nlme_fit[C, H, HAS_GPU](model, args, context).steal_data()
        if operation == NLME_OP_PREDICT:
            return _nlme_predict[C, H, HAS_GPU](model, args, context).steal_data()
        if operation == NLME_OP_SIMULATE:
            return _nlme_simulate[C, H, HAS_GPU](model, args, context).steal_data()
        if operation == NLME_OP_READ_NMTRAN:
            return nmtran_read(args).steal_data()
        if operation == NLME_OP_FROM_NMTRAN:
            return nmtran_from(model, args).steal_data()
        if operation == NLME_OP_TO_NMTRAN:
            return nmtran_to(model).steal_data()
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
