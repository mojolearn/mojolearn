# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The door of `mojolearn.pharmacometrics.expm` (also `mojolearn.linalg.expm`), `expm_multiply` and `simulate`
(lane pk-ode-1, 2026-11-29; lane pkpd-unify-1: was `mojolearn.pkpd`), reached from the pkpd family's entry
`x_pkpd_call` (bindings/pkpd_family_door.mojo, `_mojolearn_pkpd_host`; codes bindings/operation_names_pkpd.mojo).
Until lane audit-build it was the linalg door's owner FR_PKPD, so the shared parallel host compiled it.

UNPACK: every argument admitted and refused by name here (shapes, names, ranges), the binding chosen once from
`numeric_mode` and `device` (`estimator_binding_device`), the record columns packed into the engine's row words
and the subjects found from ID (one pass; NONMEM's rule: a new subject wherever ID changes), per-subject parameter rows
broadcast. RUN: pkpd/pkpd_api.mojo `PkpdDriver` on the binding's `pkpd_native_api_v1` table, the GIL released (one
launch on a GPU image, every host core on the CPU image). PACK: the result arrays, or the refusal of the first
failing unit by name.

The data passes around the driver call (the record packing, the subjects from ID, the per-subject rows, the
catalogue models' rate matrices, the rate matrix's transpose, the statistics' per-subject PACK pass and
expm_multiply's time grid) are pkpd/door_run.mojo's typed functions (lane FW-FN1, wave 6: moved there unchanged,
parallel as before); this file hands them addresses and names each buffer again after the call."""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.native_loaded_module_door import NativeModules, native_loaded_module
from bindings.py_balanced import py_call, py_type
from bindings.admitted_input_unpack import AdmittedBuf, admit_typed, admitted_zeros
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.operation_names_pkpd import PKPD_OPN_FAMILY_PK_EXPM, PKPD_OPN_FAMILY_PK_EXPM_MULTIPLY
from providers.python.estimator_binding_pyapi_door import estimator_binding_device
from providers.python.function_device_boundary_door import function_device_admit
from core.function_device import FunctionDevice, function_device_default
from providers.python.neural_descriptor_pyapi_door import (
    NeuralDescriptorProvider, neural_descriptor_entry, neural_descriptor_connect_factory_once,
)
from pkpd.pkpd_api import PKPD_ABI, PKPD_COUNT, PkpdDriver, PkpdSimRequest
from pkpd.door_run import (
    pk_time_grid, pk_pack_records, pk_subject_changes, pk_rows_fill, pk_rows_copy, pk_catalogue_params,
    pk_catalogue_matrices, pk_reorder3, pk_rate_rows, pk_pack_subjects, PK_CAT_NONE, PK_CAT_ONE, PK_CAT_ONE_ORAL,
    PK_CAT_TWO, PK_CAT_TWO_ORAL,
)
# Only the leaf of codes: the solvers stay out of the linalg and parallel host bindings' closures.
from pkpd.codes import (
    PK_NMAX, PK_MMAX, PK_METHOD_ANALYTIC3, PK_METHOD_EXPM, PK_METHOD_RK45, PK_METHOD_BDF, PK_STAT_WORDS, PK_REC_F,
    PK_REC_I, PK_ERR_RECORD, PK_ERR_RATE, PK_ERR_DEGENERATE, PK_ERR_MAX_STEPS, PK_ERR_TOO_SMALL, PK_ERR_NONFINITE,
    PK_ERR_SS, PK_ERR_QUEUE, PK_ERR_SINGULAR, PK_ERR_SS2_LAG, PK_ERR_PARAMS, PK_ROUTE_IV, PK_ROUTE_ORAL, PK3_PARAMS,
    PK_EXPM_SINGULAR, PK_TERM_MM, PK_TERM_IDR, PK_TERM_TMDD, PK_TERM_ZERO, PK_TERM_TRANSIT, PK_TERM_WORDS,
    PK_TERMS_MAX, pk_term_params,
)

comptime _BINDING = "_mojolearn_pkpd"


@fieldwise_init
struct PkpdConnection(Movable):
    var provider: PythonObject
    var driver: PkpdDriver


def _connection(numeric_mode: PythonObject, device_word: PythonObject, name: String, context: PythonObject,
                b: PythonObject) raises -> PkpdConnection:
    """The binding of this call (its `numeric_mode` and `device`), its table connected once."""
    var device: FunctionDevice
    if device_word is None:
        device = function_device_default()
    else:
        device = function_device_admit(device_word, name, True, True, context, b)
    var binding = estimator_binding_device(device, numeric_mode, _BINDING, context, False)
    var factory = neural_descriptor_entry(binding, "pkpd_native_api_v1")
    var provider = neural_descriptor_connect_factory_once(factory, String(PKPD_ABI), PKPD_COUNT)
    var driver = PkpdDriver(provider.downcast_value_ptr[NeuralDescriptorProvider]()[].record[0].entry)
    var mode = driver.mode()
    if mode != 0 and mode != 1:
        raise Error("pkpd native provider: unsupported compiled numeric mode")
    return PkpdConnection(provider, driver^)


def _f32(source: PythonObject, name: String, context: PythonObject) raises -> AdmittedBuf:
    return admit_typed(source, "<f4", -1, name, context)


def _i32(source: PythonObject, name: String, context: PythonObject) raises -> AdmittedBuf:
    return admit_typed(source, "<i4", -1, name, context)


def _fword(buf: AdmittedBuf, i: Int) -> Float32:
    return MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=buf.addr)[i]


def _iword(buf: AdmittedBuf, i: Int) -> Int32:
    return MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=buf.addr)[i]


# The record and subject chunk sizes and the address readers of the parallel passes moved with the passes to
# pkpd/door_run.mojo (lane FW-FN1, wave 6).


def _float(v: PythonObject, b: PythonObject) raises -> Float64:
    return Float64(py=py_call(b.float, v))


def _int(v: PythonObject, b: PythonObject) raises -> Int:
    return Int(py=py_call(b.int, v))


def _str(v: PythonObject, name: String, where: String, b: PythonObject) raises -> String:
    if py_type(v) is not b.str:
        raise Error("TypeError: " + where + ": " + name + " must be a string")
    return String(py=v)


# ---------------------------------------------------------------- expm
def _pk_expm(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args: A, numeric_mode, device."""
    # UNPACK
    var mods = NativeModules()
    var b = mods.module("builtins")
    var a = _f32(args[0], "A", context)
    var nd = len(a.shape)
    var batch = 1
    var n = 0
    if nd == 2 and a.shape[0] == a.shape[1]:
        n = a.shape[0]
    elif nd == 3 and a.shape[1] == a.shape[2]:
        batch = a.shape[0]
        n = a.shape[1]
    else:
        raise Error("ValueError: expm: A must be a square matrix (n, n) or a stack of them (b, n, n)")
    if n > PK_MMAX:
        raise Error("ValueError: expm: matrices up to " + String(PK_MMAX) + " x " + String(PK_MMAX)
                    + " are supported, got " + String(n) + " x " + String(n))
    var dst = admitted_zeros(a.shape.copy(), "<f4", context)
    var status = List[Int32](length=batch, fill=Int32(0))
    var connection = _connection(args[1], args[2], "expm", context, b)
    # RUN
    var failed = -1  # lane final-pmx: initialised (the tree has no precedent of a var first set inside `with`)
    try:
        with GILReleased(Python()):
            failed = connection.driver.expm(a.addr, dst.addr, Int(status.unsafe_ptr()), batch, n)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = mods
        _ = dst
        _ = a
        _ = connection
        raise released_error^
    _ = connection
    _ = a^
    # PACK
    mods.released()
    if failed >= 0:
        var why = String("a singular Pade denominator") if Int(status[failed]) == PK_EXPM_SINGULAR else String("a non-finite entry")
        raise Error("ValueError: expm: matrix " + String(failed) + " has " + why)
    _ = status^
    return dst.keep


# ---------------------------------------------------------------- expm_multiply
def _pk_expm_multiply(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args: A, B, start, stop, num, endpoint, traceA, t, u, numeric_mode, device."""
    # UNPACK
    var mods = NativeModules()
    var b = mods.module("builtins")
    var where = String("expm_multiply")
    var a = _f32(args[0], "A", context)
    var nd = len(a.shape)
    var batch = 1
    var n = 0
    if nd == 2 and a.shape[0] == a.shape[1]:
        n = a.shape[0]
    elif nd == 3 and a.shape[1] == a.shape[2]:
        batch = a.shape[0]
        n = a.shape[1]
    else:
        raise Error("ValueError: expm_multiply: A must be a square matrix (n, n) or a stack of them (b, n, n)")
    if n > PK_NMAX:
        raise Error("ValueError: expm_multiply: matrices up to " + String(PK_NMAX) + " x " + String(PK_NMAX)
                    + " are supported, got " + String(n) + " x " + String(n))
    var bv = _f32(args[1], "B", context)
    if (nd == 2 and not (len(bv.shape) == 1 and bv.shape[0] == n)) or (
        nd == 3 and not (len(bv.shape) == 2 and bv.shape[0] == batch and bv.shape[1] == n)
    ):
        raise Error("ValueError: expm_multiply: B must have shape (n,) for one matrix, or (b, n) for a stack")
    var ub: AdmittedBuf
    if args[8] is None:
        ub = admitted_zeros(bv.shape.copy(), "<f4", context)
    else:
        ub = _f32(args[8], "u", context)
        if len(ub.shape) != len(bv.shape) or ub.shape[len(ub.shape) - 1] != n or (nd == 3 and ub.shape[0] != batch):
            raise Error("ValueError: expm_multiply: u must have the shape of B")
    # the times: SciPy's (start, stop, num, endpoint), or t (a number or a 1-D array), default t = 1
    var start = args[2]
    var stop = args[3]
    var num = args[4]
    var endpoint = args[5]
    var times = List[Float32]()
    var scalar_t = False
    if start is not None or stop is not None or num is not None or endpoint is not None:
        if args[7] is not None:
            raise Error("ValueError: expm_multiply: pass either t or start, stop and num, not both")
        if start is None or stop is None or num is None:
            raise Error("ValueError: expm_multiply: start, stop and num are all required for a time grid")
        var t0 = _float(start, b)
        var t1 = _float(stop, b)
        var m = _int(num, b)
        var ep = True if endpoint is None else Bool(py=py_call(b.bool, endpoint))
        if m < 1:
            raise Error("ValueError: expm_multiply: num must be at least 1")
        times = pk_time_grid(t0, t1, m, ep)  # lane FW-FN1: the grid's loop moved to pkpd/door_run.mojo, unchanged
    elif args[7] is None:
        times.append(Float32(1.0))
        scalar_t = True
    else:
        if py_type(args[7]) is b.float or py_type(args[7]) is b.int:
            times.append(Float32(_float(args[7], b)))
            scalar_t = True
        else:
            var tb = _f32(args[7], "t", context)
            if len(tb.shape) != 1:
                raise Error("ValueError: expm_multiply: t must be a number or a 1-D array of times")
            for k in range(tb.shape[0]):  # small-loop(times: the caller's time points)
                times.append(_fword(tb, k))
            _ = tb^
    var m = len(times)
    for k in range(m):  # small-loop(times: the time points, refused when not finite)
        var tk = times[k]
        if not (tk == tk) or tk - tk != Float32(0):
            raise Error("ValueError: expm_multiply: every time must be finite")
    var shape = List[Int]()
    if nd == 3:
        shape.append(batch)
    if not scalar_t:
        shape.append(m)
    shape.append(n)
    var dst = admitted_zeros(shape^, "<f4", context)
    var status = List[Int32](length=batch * m, fill=Int32(0))
    var connection = _connection(args[9], args[10], where, context, b)
    # RUN
    var failed = -1  # lane final-pmx: initialised (no precedent of a var first set inside `with`)
    try:
        with GILReleased(Python()):
            failed = connection.driver.expm_affine(a.addr, bv.addr, ub.addr, Int(times.unsafe_ptr()), dst.addr,
                                                   Int(status.unsafe_ptr()), batch, n, m)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = mods
        _ = bv
        _ = dst
        _ = a
        _ = connection
        _ = ub
        raise released_error^
    _ = connection
    _ = a^
    _ = bv^
    _ = ub^
    _ = times^
    # PACK
    mods.released()
    if failed >= 0:
        raise Error("ValueError: expm_multiply: matrix " + String(failed // m) + " at time index " + String(failed % m)
                    + " has a non-finite entry")
    _ = status^
    return dst.keep


# ---------------------------------------------------------------- simulate
def _status_text(code: Int) -> String:
    if code == PK_ERR_RECORD:
        return "a malformed record (times must not decrease within a subject; EVID 0-4; CMT 0..n; SS 0-2; ADDL >= 0; II > 0 with SS or ADDL)"
    if code == PK_ERR_RATE:
        return "an infusion whose RATE is not 0, positive, -1 or -2, or whose modelled rate or duration is not positive"
    if code == PK_ERR_DEGENERATE:
        return "rate constants too close to separate (for example KA equal to a disposition rate constant)"
    if code == PK_ERR_MAX_STEPS:
        return "more than max_steps integration steps"
    if code == PK_ERR_TOO_SMALL:
        return "a step size below the smallest representable step"
    if code == PK_ERR_NONFINITE:
        return "a non-finite state"
    if code == PK_ERR_SS:
        return "a steady state that did not converge in max_ss_iter dosing intervals"
    if code == PK_ERR_QUEUE:
        return "more than 32 running infusions or 32 pending dose series"
    if code == PK_ERR_SINGULAR:
        return "a singular linear system"
    if code == PK_ERR_SS2_LAG:
        return "SS=2 on a compartment with a lag time, which is not supported"
    return "an invalid parameter (non-positive clearance or volume, negative bioavailability or lag, or a non-finite value)"


def _rows(source: PythonObject, rows: Int, name: String, context: PythonObject) raises -> AdmittedBuf:
    var buf = _f32(source, name, context)
    if len(buf.shape) != 1 or buf.shape[0] != rows:
        raise Error("ValueError: simulate: " + name + " must have one value per record (" + String(rows) + ")")
    return buf^


def _irows(source: PythonObject, rows: Int, name: String, context: PythonObject) raises -> AdmittedBuf:
    var buf = _i32(source, name, context)
    if len(buf.shape) != 1 or buf.shape[0] != rows:
        raise Error("ValueError: simulate: " + name + " must have one value per record (" + String(rows) + ")")
    return buf^


def _rows_opt(source: PythonObject, rows: Int, name: String, context: PythonObject) raises -> AdmittedBuf:
    """`_rows`, or an empty buffer (address 0) when the column is None."""
    if source is None:
        return AdmittedBuf(PythonObject(None), 0, List[Int]())
    return _rows(source, rows, name, context)


def _irows_opt(source: PythonObject, rows: Int, name: String, context: PythonObject) raises -> AdmittedBuf:
    """`_irows`, or an empty buffer (address 0) when the column is None."""
    if source is None:
        return AdmittedBuf(PythonObject(None), 0, List[Int]())
    return _irows(source, rows, name, context)


def _per_subject(source: PythonObject, s: Int, width: Int, name: String, fill: Float32, mut dst: List[Float32],
                 dst_stride: Int, dst_off: Int, context: PythonObject) raises:
    """A per-subject row of `width` words: None (every word `fill`), shape (width,) (every subject), or
    (subjects, width). Written into dst[subject * dst_stride + dst_off ..]."""
    # lane audit-devices (2026-11-29): the subjects' rows are written across the host's cores (were serial passes
    # over the subjects); the same words. Lane FW-FN1: the two parallel loops moved to pkpd/door_run.mojo
    # (`pk_rows_fill`, `pk_rows_copy`), unchanged.
    var dst_address = Int(dst.unsafe_ptr())
    if source is None:
        pk_rows_fill(dst_address, s, width, dst_stride, dst_off, fill)
        _ = len(dst)  # written by every task above
        return
    var buf = _f32(source, name, context)
    var shared = len(buf.shape) == 1 and buf.shape[0] == width
    var each = len(buf.shape) == 2 and buf.shape[0] == s and buf.shape[1] == width
    if width == 1 and len(buf.shape) == 1 and buf.shape[0] == s:
        each = True
        shared = shared and s == 1
    if not shared and not each:
        raise Error("ValueError: simulate: " + name + " must have shape (" + String(width) + ",) or ("
                    + String(s) + ", " + String(width) + ")")
    pk_rows_copy(dst_address, buf.addr, s, width, dst_stride, dst_off, shared)
    _ = len(dst)  # written by every task above
    _ = buf^  # read by every task above


# ---- lane pmx-gaps-1: the population estimator's model names (one model set for both entry points). The four
# one- and two-compartment closed forms are linear systems: their rate matrix is built from the subject's
# parameters (CL, V, ... in the estimator's order; pkpd/door_run.mojo `pk_catalogue_matrices`, lane FW-FN1) and they
# run as model='linear' (exact by expm, or RK45 / BDF). The codes are pkpd/door_run.mojo's.
comptime _CAT_NONE = PK_CAT_NONE
comptime _CAT_ONE = PK_CAT_ONE
comptime _CAT_ONE_ORAL = PK_CAT_ONE_ORAL
comptime _CAT_TWO = PK_CAT_TWO
comptime _CAT_TWO_ORAL = PK_CAT_TWO_ORAL


def _catalogue_code(model: String) -> Int:
    if model == "one_compartment":
        return _CAT_ONE
    if model == "one_compartment_oral":
        return _CAT_ONE_ORAL
    if model == "two_compartment":
        return _CAT_TWO
    if model == "two_compartment_oral":
        return _CAT_TWO_ORAL
    return _CAT_NONE


@always_inline
def _catalogue_states(code: Int) -> Int:
    return 1 if code == _CAT_ONE else (2 if code == _CAT_ONE_ORAL or code == _CAT_TWO else 3)


@always_inline
def _catalogue_params(code: Int) -> Int:
    return pk_catalogue_params(code)


def _catalogue_matrices(code: Int, given: List[Float32], w: Int, s: Int, n: Int, mut prm: List[Float32],
                        nparams: Int) raises:
    """Every subject's rate matrix: RUN is pkpd/door_run.mojo `pk_catalogue_matrices` (lane FW-FN1: the parallel
    loop and `_catalogue_fill` moved there, unchanged; perf-audit-12's split). A refusal names the lowest failing
    subject, as the serial loop did."""
    var failed = pk_catalogue_matrices(code, Int(given.unsafe_ptr()), w, s, n, Int(prm.unsafe_ptr()), nparams)
    _ = len(given)
    _ = len(prm)
    if failed >= 0:
        raise Error("ValueError: simulate: subject " + String(failed) + ": every parameter of model "
                    + "one_compartment / two_compartment (oral) must be finite and positive")


def _term_code(kind: String) raises -> Int:
    if kind == "michaelis_menten":
        return PK_TERM_MM
    if kind == "indirect_response":
        return PK_TERM_IDR
    if kind == "tmdd":
        return PK_TERM_TMDD
    if kind == "zero_order":
        return PK_TERM_ZERO
    if kind == "transit":
        return PK_TERM_TRANSIT
    raise Error("ValueError: simulate: unknown term " + kind + "; the terms are 'michaelis_menten', "
                + "'indirect_response', 'tmdd', 'zero_order' and 'transit'")


def _pk_simulate(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args: time, amt, id, evid, cmt, rate, ii, ss, addl, model, route, params, rate_matrix, terms, method,
    bioavailability, lag, modeled_rate, modeled_duration, initial, rtol, atol, max_step, first_step, dense_output,
    max_steps, ss_rtol, ss_atol, max_ss_iter, result_class, numeric_mode, device."""
    # UNPACK
    var mods = NativeModules()
    var b = mods.module("builtins")
    var where = String("simulate")
    var time = _f32(args[0], "time", context)
    if len(time.shape) != 1:
        raise Error("ValueError: simulate: time must be a 1-D array of record times")
    var rows = time.shape[0]
    # the model and its state count
    var model = _str(args[9], "model", where, b)
    var route_name = _str(args[10], "route", where, b)
    var method_word = args[14]
    var method: Int
    var route = PK_ROUTE_IV
    var n: Int
    var catalogue = _CAT_NONE   # lane pmx-gaps-1: a one- or two-compartment model name
    var ka_first = False        # lane pmx-gaps-1: three_compartment_oral's params in the estimator's order
    if model == "three_compartment":
        if route_name == "oral":
            route = PK_ROUTE_ORAL
        elif route_name != "iv":
            raise Error("ValueError: simulate: route must be 'iv' or 'oral'")
        if method_word is not None and _str(method_word, "method", where, b) != "analytic":
            raise Error("ValueError: simulate: the three-compartment model is solved in closed form (method='analytic')")
        if args[12] is not None or len(args[13]) != 0:
            raise Error("ValueError: simulate: rate_matrix and terms belong to model='linear'")
        method = PK_METHOD_ANALYTIC3
        n = 4 if route == PK_ROUTE_ORAL else 3
    elif model == "linear":
        if route_name != "iv":
            raise Error("ValueError: simulate: route applies to model='three_compartment'; dose into any "
                        + "compartment of a linear model with cmt")
        if args[11] is not None:
            raise Error("ValueError: simulate: params belongs to model='three_compartment'; a linear model takes "
                        + "rate_matrix and terms")
        if args[12] is None:
            raise Error("ValueError: simulate: model='linear' requires rate_matrix")
        var nterms = len(args[13])
        if method_word is None:
            method = PK_METHOD_EXPM if nterms == 0 else PK_METHOD_RK45
        else:
            var mname = _str(method_word, "method", where, b)
            if mname == "expm":
                method = PK_METHOD_EXPM
            elif mname == "RK45":
                method = PK_METHOD_RK45
            elif mname == "BDF":
                method = PK_METHOD_BDF
            else:
                raise Error("ValueError: simulate: method must be 'expm', 'RK45' or 'BDF' for model='linear'")
        if method == PK_METHOD_EXPM and nterms != 0:
            raise Error("ValueError: simulate: nonlinear terms need method='RK45' or method='BDF'")
        n = 0
    else:
        # lane pmx-gaps-1: the estimator's model names, tested after the two above (an existing call reaches none
        # of this). 'three_compartment_oral' is model='three_compartment' with route='oral' and the estimator's
        # parameter order (KA first); the one- and two-compartment models run as linear systems.
        catalogue = _catalogue_code(model)
        if model == "three_compartment_oral":
            if route_name != "iv" and route_name != "oral":
                raise Error("ValueError: simulate: route must be 'iv' or 'oral'")
            if method_word is not None and _str(method_word, "method", where, b) != "analytic":
                raise Error("ValueError: simulate: the three-compartment model is solved in closed form "
                            + "(method='analytic')")
            if args[12] is not None or len(args[13]) != 0:
                raise Error("ValueError: simulate: rate_matrix and terms belong to model='linear'")
            route = PK_ROUTE_ORAL
            method = PK_METHOD_ANALYTIC3
            n = 4
            ka_first = True
        elif catalogue != _CAT_NONE:
            if args[12] is not None or len(args[13]) != 0:
                raise Error("ValueError: simulate: rate_matrix and terms belong to model='linear'; model='" + model
                            + "' takes params")
            if route_name != "iv":
                raise Error("ValueError: simulate: model='" + model + "' fixes its dosing compartments (use the "
                            + "oral model for a depot)")
            if method_word is None:
                method = PK_METHOD_EXPM
            else:
                var mname = _str(method_word, "method", where, b)
                if mname == "expm":
                    method = PK_METHOD_EXPM
                elif mname == "RK45":
                    method = PK_METHOD_RK45
                elif mname == "BDF":
                    method = PK_METHOD_BDF
                else:
                    raise Error("ValueError: simulate: method must be 'expm', 'RK45' or 'BDF' for model='" + model
                                + "'")
            n = _catalogue_states(catalogue)
        else:
            raise Error("ValueError: simulate: model must be 'three_compartment', 'linear', 'one_compartment', "
                        + "'one_compartment_oral', 'two_compartment', 'two_compartment_oral' or "
                        + "'three_compartment_oral'")
    # the records
    var rf = List[Float32](length=rows * PK_REC_F, fill=Float32(0))
    var ri = List[Int32](length=rows * PK_REC_I, fill=Int32(0))
    # lane audit-devices (2026-11-29): every column is admitted first, in the order (and with the refusals) the
    # column-by-column packing had; then ONE pass over the records, split over the host's cores, writes each record's
    # engine words (were nine serial passes over the rows). An absent column keeps its word's zero fill (0 for amt,
    # rate, ii, cmt, ss, addl), and an absent EVID is NONMEM's convention: a record with an amount is a dose.
    var amt = _rows_opt(args[1], rows, "amt", context)
    var rate = _rows_opt(args[5], rows, "rate", context)
    var ii = _rows_opt(args[6], rows, "ii", context)
    var evid = _irows_opt(args[3], rows, "evid", context)
    var cmt = _irows_opt(args[4], rows, "cmt", context)
    var ss = _irows_opt(args[7], rows, "ss", context)
    var addl = _irows_opt(args[8], rows, "addl", context)
    # RUN of the pass: pkpd/door_run.mojo `pk_pack_records` (lane FW-FN1: moved there unchanged)
    pk_pack_records(Int(rf.unsafe_ptr()), Int(ri.unsafe_ptr()), time.addr, amt.addr, rate.addr, ii.addr, evid.addr,
                    cmt.addr, ss.addr, addl.addr, rows)
    _ = len(rf)  # written by every task above
    _ = len(ri)
    _ = amt^  # read by every task above
    _ = rate^
    _ = ii^
    _ = evid^
    _ = cmt^
    _ = ss^
    _ = addl^
    _ = time^
    # the subjects: a new one wherever ID changes (NONMEM)
    var offsets = List[Int32]()
    offsets.append(Int32(0))
    var id_values = List[Int64]()
    if args[2] is not None:
        var ids = admit_typed(args[2], "<i8", 1, "id", context)
        if ids.shape[0] != rows:
            raise Error("ValueError: simulate: id must have one value per record (" + String(rows) + ")")
        var idp = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=ids.addr)
        id_values.append(idp[0])
        # lane audit-devices (2026-11-29): the ID-change records found in parallel; RUN is pkpd/door_run.mojo
        # `pk_subject_changes` (lane FW-FN1: moved there unchanged), the same offsets and IDs in the same order.
        pk_subject_changes(ids.addr, rows, offsets, id_values)
        _ = ids^
    else:
        id_values.append(Int64(1))
    offsets.append(Int32(rows))
    var s = len(offsets) - 1
    # the per-subject parameter rows
    var nparams: Int
    var prm = List[Float32]()
    var spec = List[Int32](length=1 + PK_TERM_WORDS * PK_TERMS_MAX, fill=Int32(0))
    if method == PK_METHOD_ANALYTIC3 and not ka_first:
        if args[11] is None:
            raise Error("ValueError: simulate: model='three_compartment' requires params (CL, V1, Q2, V2, Q3, V3, KA)")
        nparams = PK3_PARAMS
        prm = List[Float32](length=s * nparams, fill=Float32(0))
        # lane pmx-gaps-1: the IV route also takes the estimator's six values (CL, V1, Q2, V2, Q3, V3; KA unused)
        var width = PK3_PARAMS
        if route == PK_ROUTE_IV:
            var peek = _f32(args[11], "params", context)
            if len(peek.shape) >= 1 and peek.shape[len(peek.shape) - 1] == PK3_PARAMS - 1:
                width = PK3_PARAMS - 1
            _ = peek^
        _per_subject(args[11], s, width, "params", Float32(0), prm, nparams, 0, context)
    elif method == PK_METHOD_ANALYTIC3:
        # lane pmx-gaps-1: three_compartment_oral, params (KA, CL, V1, Q2, V2, Q3, V3) as the estimator's theta,
        # into the closed form's order (CL, V1, Q2, V2, Q3, V3, KA)
        if args[11] is None:
            raise Error("ValueError: simulate: model='three_compartment_oral' requires params (KA, CL, V1, Q2, V2, "
                        + "Q3, V3)")
        nparams = PK3_PARAMS
        var given = List[Float32](length=s * PK3_PARAMS, fill=Float32(0))
        _per_subject(args[11], s, PK3_PARAMS, "params", Float32(0), given, PK3_PARAMS, 0, context)
        prm = List[Float32](length=s * nparams, fill=Float32(0))
        # into the closed form's order across the host's cores: pkpd/door_run.mojo `pk_reorder3` (lane FW-FN1: moved
        # there unchanged; perf-audit-12's split)
        pk_reorder3(Int(given.unsafe_ptr()), Int(prm.unsafe_ptr()), s, nparams)
        _ = len(given)
        _ = len(prm)
    elif catalogue != _CAT_NONE:
        # lane pmx-gaps-1: a one- or two-compartment model as the linear system of its rate matrix
        if args[11] is None:
            raise Error("ValueError: simulate: model='" + model + "' requires params (the estimator's theta order)")
        var w = _catalogue_params(catalogue)
        var given = List[Float32](length=s * w, fill=Float32(0))
        _per_subject(args[11], s, w, "params", Float32(0), given, w, 0, context)
        nparams = n * n
        prm = List[Float32](length=s * nparams, fill=Float32(0))
        _catalogue_matrices(catalogue, given, w, s, n, prm, nparams)
    else:
        var kbuf = _f32(args[12], "rate_matrix", context)
        var kshared = len(kbuf.shape) == 2 and kbuf.shape[0] == kbuf.shape[1]
        var keach = len(kbuf.shape) == 3 and kbuf.shape[0] == s and kbuf.shape[1] == kbuf.shape[2]
        if not kshared and not keach:
            raise Error("ValueError: simulate: rate_matrix must have shape (n, n) or (subjects, n, n)")
        n = kbuf.shape[len(kbuf.shape) - 1]
        if n < 1 or n > PK_NMAX:
            raise Error("ValueError: simulate: up to " + String(PK_NMAX) + " states are supported, got " + String(n))
        # the terms: (kind, indices, values) each
        var terms = args[13]
        var nterms = len(terms)
        if nterms > PK_TERMS_MAX:
            raise Error("ValueError: simulate: at most " + String(PK_TERMS_MAX) + " terms are supported")
        spec[0] = Int32(nterms)
        var poff = 0
        for t in range(nterms):  # small-loop(terms: the model's term list)
            var term = terms[t]
            if (py_type(term) is not b.tuple and py_type(term) is not b.list) or len(term) != 3:
                raise Error("TypeError: simulate: each term is a tuple (kind, indices, values)")
            var code = _term_code(_str(term[0], "a term's kind", where, b))
            var idx = term[1]
            var want = 1 if code == PK_TERM_MM or code == PK_TERM_ZERO else 3
            if (py_type(idx) is not b.tuple and py_type(idx) is not b.list) or len(idx) != want:
                raise Error("ValueError: simulate: a " + String(py=term[0]) + " term takes " + String(want)
                            + " indices")
            var at = 1 + t * PK_TERM_WORDS
            spec[at] = Int32(code)
            for k in range(want):  # small-loop(terms: the term's state indices)
                spec[at + 1 + k] = Int32(_int(idx[k], b))
            spec[at + 4] = Int32(poff)
            poff += pk_term_params(code)
        nparams = n * n + poff
        prm = List[Float32](length=s * nparams, fill=Float32(0))
        # K row-major (K[i, j] = d x_i / d x_j) into column-major words; lane audit-devices (2026-11-29): the
        # subjects split over the host's cores; pkpd/door_run.mojo `pk_rate_rows` (lane FW-FN1: moved there unchanged)
        pk_rate_rows(Int(prm.unsafe_ptr()), kbuf.addr, kshared, n, nparams, s)
        _ = len(prm)  # written by every task above
        _ = kbuf^  # read by every task above
        for t in range(nterms):  # small-loop(terms: their parameter rows)
            var at = 1 + t * PK_TERM_WORDS
            var code = Int(spec[at])
            _per_subject(terms[t][2], s, pk_term_params(code), "a " + String(py=terms[t][0]) + " term's values",
                         Float32(0), prm, nparams, n * n + Int(spec[at + 4]), context)
    var dmod = List[Float32](length=s * 4 * n, fill=Float32(0))
    _per_subject(args[15], s, n, "bioavailability", Float32(1.0), dmod, 4 * n, 0, context)
    _per_subject(args[16], s, n, "lag", Float32(0), dmod, 4 * n, n, context)
    _per_subject(args[17], s, n, "modeled_rate", Float32(0), dmod, 4 * n, 2 * n, context)
    _per_subject(args[18], s, n, "modeled_duration", Float32(0), dmod, 4 * n, 3 * n, context)
    var x0 = List[Float32](length=s * n, fill=Float32(0))
    _per_subject(args[19], s, n, "initial", Float32(0), x0, n, 0, context)
    # the solver options
    var rtol = _float(args[20], b)
    var atol = _float(args[21], b)
    var max_step = _float(args[22], b)
    var first_step = 0.0 if args[23] is None else _float(args[23], b)
    var dense = Bool(py=py_call(b.bool, args[24]))
    var max_steps = _int(args[25], b)
    var ss_rtol = _float(args[26], b)
    var ss_atol = _float(args[27], b)
    var max_ss_iter = _int(args[28], b)
    if not (rtol > 0.0) or not (atol >= 0.0):
        raise Error("ValueError: simulate: rtol must be positive and atol non-negative")
    if not (max_step > 0.0):
        raise Error("ValueError: simulate: max_step must be positive")
    if args[23] is not None and not (first_step > 0.0):
        raise Error("ValueError: simulate: first_step must be positive")
    if max_steps < 1 or max_ss_iter < 1:
        raise Error("ValueError: simulate: max_steps and max_ss_iter must be positive")
    if not (ss_rtol >= 0.0) or not (ss_atol >= 0.0) or not (ss_rtol > 0.0 or ss_atol > 0.0):
        raise Error("ValueError: simulate: ss_rtol and ss_atol must be non-negative, one of them positive")
    var out = admitted_zeros([rows, n], "<f4", context)
    var stats = List[Int32](length=s * PK_STAT_WORDS, fill=Int32(0))
    var request = PkpdSimRequest(Int(rf.unsafe_ptr()), Int(ri.unsafe_ptr()), Int(offsets.unsafe_ptr()),
                                 Int(prm.unsafe_ptr()), Int(dmod.unsafe_ptr()), Int(x0.unsafe_ptr()),
                                 Int(spec.unsafe_ptr()), out.addr, Int(stats.unsafe_ptr()), method, route, n, s, rows,
                                 nparams, 1 if dense else 0, max_steps, max_ss_iter, rtol, atol, max_step, first_step,
                                 ss_rtol, ss_atol)
    var connection = _connection(args[30], args[31], where, context, b)
    # RUN
    var failed = -1  # lane final-pmx: initialised (no precedent of a var first set inside `with`)
    try:
        with GILReleased(Python()):
            failed = connection.driver.sim(request)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = mods
        _ = out
        _ = connection
        raise released_error^
    _ = connection
    _ = rf^
    _ = ri^
    _ = prm^
    _ = dmod^
    _ = x0^
    _ = spec^
    # PACK
    mods.released()
    if failed >= 0:
        var code = Int(stats[failed * PK_STAT_WORDS])
        var row = Int(stats[failed * PK_STAT_WORDS + 1])
        raise Error("ValueError: simulate: subject " + String(failed) + " (ID " + String(id_values[failed])
                    + "), record " + String(row) + ": " + _status_text(code))
    # lane audit-devices (2026-11-29): the four statistics arrays and the subjects' first records are written in one
    # pass over the subjects, split over the host's cores (were five serial passes); the same words
    var counts = List[PythonObject]()
    var count_addr = List[Int]()
    for _ in range(2, PK_STAT_WORDS):  # small-loop(statistics: nfev, njev, nlu, nsteps)
        var arr = admitted_zeros([s], "<i4", context)
        count_addr.append(arr.addr)
        counts.append(arr.keep)
    var starts = admitted_zeros([s], "<i4", context)
    # the per-subject pass: pkpd/door_run.mojo `pk_pack_subjects` (lane FW-FN1: moved there unchanged)
    pk_pack_subjects(Int(stats.unsafe_ptr()), Int(offsets.unsafe_ptr()), Int(count_addr.unsafe_ptr()), starts.addr, s)
    _ = len(count_addr)  # read by every task above
    _ = offsets^
    _ = stats^
    return py_call(args[29], amounts=out.keep, subject_starts=starts.keep, nfev=counts[0], njev=counts[1],
                   nlu=counts[2], nsteps=counts[3])


def pkpd_operation(leaf: Int, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """One pharmacometrics numerics call by its PKPD_OPN_* word (bindings/operation_names_pkpd.mojo)."""
    classical_connect_numpy(context)
    if leaf == PKPD_OPN_FAMILY_PK_EXPM:
        return _pk_expm(args, context)
    if leaf == PKPD_OPN_FAMILY_PK_EXPM_MULTIPLY:
        return _pk_expm_multiply(args, context)
    return _pk_simulate(args, context)
