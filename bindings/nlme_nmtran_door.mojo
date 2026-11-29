# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""UNPACK / PACK of the NM-TRAN operations of the nonlinear mixed-effects door (lane nmtran-1, 2026-11-29), called
by bindings/nlme_native_door.mojo `nlme_door` for its operation codes 4, 5 and 6 (tested AFTER the family's 0..3):

    4  read_nmtran   (control_stream,)                      -> dict: the spec (nlme/nmtran.mojo NmModel)
    5  from_nmtran   (control_stream, params, kwdefaults)   -> the estimator, its constructor values set
    6  to_nmtran     ()                                     -> str: the control stream with the final estimates

and once per fit of an estimator built by `from_nmtran` (`nmtran_pack_fit`, from the fit's PACK): the fitted values in
NONMEM's order (nm_theta_, nm_omega_, nm_sigma_ and their standard errors, nm_parameter_names_, nm_bounds_message_).

The control stream is handed over as ONE str (its text, or the path of a file, read here in Mojo) and parsed by
nlme/nmtran.mojo; Python objects only here. A str holding a newline or a '$' is the text; any other str is a path.
MODULE STATE: none.
"""
from std.python import Python, PythonObject
from bindings.py_balanced import py_call, py_setattr, py_item, py_type, py_contains, py_setitem
from bindings.py_attr import py_attr
from bindings.native_loaded_module_door import native_loaded_module
from bindings.classical_arrays_door import classical_address
from bindings.admitted_input_unpack import admitted_storage
from nlme.nmtran import NmModel, NmReport, nmtran_parse, nmtran_report, nmtran_write, nmtran_dirname
from nlme.driver import NlmeShape, NlmeFitResult, nlme_omega

comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


def _nm_len(value: PythonObject) raises -> Int:
    return Int(py=py_call(native_loaded_module("builtins").len, value))


def _nm_text(value: PythonObject, mut base_dir: String) raises -> String:
    """UNPACK: the control stream's text (from the str, or from the file it names) and the directory $DATA's file
    name is resolved against."""
    if py_type(value) is not py_type(PythonObject("")):
        raise Error("TypeError: the control stream must be a str: its text, or the path of its file (pass str(path) "
                    "for a path object)")
    var s = String(py=value)
    var b = s.as_bytes()
    var is_text = False
    for i in range(len(b)):  # driver-loop: over the argument's bytes (once per call)
        if Int(b[i]) == 10 or Int(b[i]) == 36:
            is_text = True
            break
    if is_text:
        base_dir = String("")
        return s^
    var text = String("")
    try:
        var f = open(s, "r")
        text = f.read()
        f.close()
    except error:
        raise Error("ValueError: cannot read the control stream file '" + s + "' (" + String(error) + "); a control "
                    "stream's text holds its '$' records")
    base_dir = nmtran_dirname(s)
    return text^


def _flist(values: List[Float64]) raises -> PythonObject:
    var l = Python.list()
    for i in range(len(values)):  # driver-loop: over a model-size vector
        l.append(PythonObject(values[i]))
    return l


def _slist(values: List[String]) raises -> PythonObject:
    var l = Python.list()
    for i in range(len(values)):  # driver-loop: over a model-size list of names
        l.append(PythonObject(values[i]))
    return l


def _set(d: PythonObject, key: String, value: PythonObject) raises:
    py_setitem(d, PythonObject(key), value)


def _omega_object(m: NmModel) raises -> PythonObject:
    """The estimator's omega: q variances, or the q x q block as a list of rows."""
    var q = len(m.eta_names)
    if not m.omega_full:
        return _flist(m.omega)
    var rows = Python.list()
    for a in range(q):  # driver-loop: over OMEGA's rows (q <= 5)
        var row = Python.list()
        for b in range(q):  # driver-loop: over OMEGA's columns
            row.append(PythonObject(m.omega[a * q + b]))
        rows.append(row)
    return rows


def _flags_object(flags: List[Bool]) raises -> PythonObject:
    """None when no flag is set, else the list of bools (lane pmx-gaps-2)."""
    var seen = False
    for i in range(len(flags)):  # driver-loop: over a model-size vector
        if flags[i]:
            seen = True
    if not seen:
        return PythonObject(None)
    var l = Python.list()
    for i in range(len(flags)):  # driver-loop: over a model-size vector
        l.append(PythonObject(flags[i]))
    return l


def _bounds_object(has_lo: List[Bool], lo: List[Float64], has_hi: List[Bool], hi: List[Float64]) raises -> PythonObject:
    """None when no bound is set, else one entry per parameter: None or (lower or None, upper or None)."""
    var seen = False
    for i in range(len(has_lo)):  # driver-loop: over a model-size vector
        if has_lo[i] or has_hi[i]:
            seen = True
    if not seen:
        return PythonObject(None)
    var l = Python.list()
    for i in range(len(has_lo)):  # driver-loop: over a model-size vector
        if not has_lo[i] and not has_hi[i]:
            l.append(PythonObject(None))
        else:
            var a = PythonObject(lo[i]) if has_lo[i] else PythonObject(None)
            var b = PythonObject(hi[i]) if has_hi[i] else PythonObject(None)
            l.append(Python.tuple(a, b))
    return l


def _estimator_kwargs(m: NmModel) raises -> PythonObject:
    """The NonlinearMixedEffects constructor values the control stream sets (python/mojolearn/_pmx_estimator.py)."""
    var d = Python.dict()
    _set(d, "model", PythonObject(m.model_word))
    _set(d, "parameterization", PythonObject(m.param_word))   # lane pmx-gaps-2: TRANS1 rate constants -> 'rate'
    _set(d, "method", PythonObject(m.method_word))
    _set(d, "theta", _flist(m.theta))
    _set(d, "omega", _omega_object(m))
    _set(d, "sigma", _flist(m.sigma))
    _set(d, "eta", _slist(m.eta_names))
    _set(d, "eta_model", _slist(m.eta_models))
    _set(d, "error", PythonObject(m.error_word))
    var cv = Python.list()
    for e in range(len(m.cv_param)):  # driver-loop: over the covariate effects (at most 8)
        cv.append(Python.tuple(PythonObject(m.cv_param[e]), PythonObject(m.cv_col[e]), PythonObject(m.cv_kind[e]),
                               PythonObject(m.cv_ref[e]), PythonObject(m.cv_init[e])))
    _set(d, "covariates", cv if len(m.cv_param) > 0 else PythonObject(None))
    # lane pmx-gaps-2: $THETA bounds and FIX, $OMEGA / $SIGMA FIX (None where the stream has none)
    _set(d, "theta_bounds", _bounds_object(m.t_has_lo, m.t_lo, m.t_has_hi, m.t_hi))
    _set(d, "theta_fixed", _flags_object(m.t_fixed))
    _set(d, "covariate_bounds", _bounds_object(m.c_has_lo, m.c_lo, m.c_has_hi, m.c_hi))
    _set(d, "covariate_fixed", _flags_object(m.c_fixed))
    if m.om_block_fixed:
        _set(d, "omega_fixed", PythonObject(True))
    else:
        _set(d, "omega_fixed", _flags_object(m.om_fixed))
    _set(d, "sigma_fixed", _flags_object(m.sg_fixed))
    # lane pmx-gaps-2: $PK ALAG1 / F1 as parameters -> dose_parameters (None when the stream has neither)
    if m.dose_alag or m.dose_f:
        var dp = Python.list()
        if m.dose_alag:
            dp.append(PythonObject("ALAG1"))
        if m.dose_f:
            dp.append(PythonObject("F1"))
        _set(d, "dose_parameters", dp)
    else:
        _set(d, "dose_parameters", PythonObject(None))
    _set(d, "covariance", PythonObject(m.covariance))
    _set(d, "covariance_matrix", PythonObject(m.matrix_word))
    if m.has_max_iter:
        _set(d, "max_iter", PythonObject(m.max_iter))
    if m.has_tol:
        _set(d, "tol", PythonObject(m.tol))
    if m.has_n_exploratory:
        _set(d, "n_exploratory", PythonObject(m.n_exploratory))
    if m.has_n_smoothing:
        _set(d, "n_smoothing", PythonObject(m.n_smoothing))
    if m.has_n_chains:
        _set(d, "n_chains", PythonObject(m.n_chains))
    if m.has_seed:
        _set(d, "seed", PythonObject(m.seed))
    if m.has_n_is:
        _set(d, "n_is_samples", PythonObject(m.n_is))
    return d


def _spec(m: NmModel) raises -> PythonObject:
    """PACK of read_nmtran: the spec as plain Python values."""
    var d = Python.dict()
    var inf = Float64(1.0) / Float64(0.0)
    _set(d, "problem", PythonObject(m.problem))
    _set(d, "advan", PythonObject(m.advan))
    _set(d, "trans", PythonObject(m.trans))
    _set(d, "model", PythonObject(m.model_word))
    _set(d, "estimator", _estimator_kwargs(m))
    _set(d, "parameters", _slist(m.param_names))
    _set(d, "nonmem_parameters", _slist(m.nm_param_names))
    # $INPUT and the positions of the reserved items in the data file (0-based, dropped columns counted)
    var cols = Python.list()
    var positions = Python.dict()
    for i in range(len(m.in_name)):  # driver-loop: over $INPUT's columns
        cols.append(Python.tuple(PythonObject(m.in_name[i]), PythonObject(m.in_alias[i]), PythonObject(m.in_drop[i])))
        if not m.in_drop[i]:
            _set(positions, m.in_name[i], PythonObject(i))
    _set(d, "input", cols)
    _set(d, "columns", positions)
    var cc = Python.list()
    for i in range(len(m.cc_label)):  # driver-loop: over the COV columns
        var cond = PythonObject(None)
        if m.cc_has_eq[i]:
            cond = Python.tuple(PythonObject(m.cc_op[i]), PythonObject(m.cc_eq[i]))
        cc.append(Python.tuple(PythonObject(m.cc_label[i]), PythonObject(m.cc_source[i]), cond))
    _set(d, "cov_columns", cc)
    var data = Python.dict()
    _set(data, "file", PythonObject(m.data_file))
    _set(data, "path", PythonObject(m.data_path))
    _set(data, "ignore", PythonObject(m.ignore_char))
    var ign = Python.list()
    var acc = Python.list()
    for i in range(len(m.dc_col)):  # driver-loop: over $DATA's conditions
        var c = Python.tuple(PythonObject(m.dc_col[i]), PythonObject(m.dc_op[i]), PythonObject(m.dc_val[i]))
        if m.dc_accept[i]:
            acc.append(c)
        else:
            ign.append(c)
    _set(data, "ignore_conditions", ign)
    _set(data, "accept_conditions", acc)
    _set(d, "data", data)
    # THETA, in NONMEM's order
    var lo = Python.list()
    var hi = Python.list()
    var fix = Python.list()
    var names = Python.list()
    for i in range(len(m.th_init)):  # driver-loop: over the THETAs
        lo.append(PythonObject(m.th_lo[i] if m.th_has_lo[i] else -inf))
        hi.append(PythonObject(m.th_hi[i] if m.th_has_hi[i] else inf))
        fix.append(PythonObject(m.th_fix[i]))
        names.append(Python.tuple(PythonObject("THETA(" + String(i + 1) + ")"), PythonObject(m.th_desc[i]),
                                  PythonObject(m.th_label[i])))
    _set(d, "theta_init", _flist(m.th_init))
    _set(d, "theta_lower", lo)
    _set(d, "theta_upper", hi)
    _set(d, "theta_fix", fix)
    _set(d, "theta_roles", names)
    var eta_map = Python.list()
    for j in range(m.n_eta):  # driver-loop: over the ETAs
        eta_map.append(PythonObject(m.eta_our[j]) if m.eta_our[j] >= 0 else PythonObject(None))
    _set(d, "eta_index", eta_map)
    # $TABLE
    var tables = Python.list()
    for t in range(len(m.tbl_file)):  # driver-loop: over the tables
        var td = Python.dict()
        var items = Python.list()
        for i in range(len(m.tb_item)):  # driver-loop: over the table items
            if m.tb_of[i] == t:
                items.append(Python.tuple(PythonObject(m.tb_item[i]),
                                          PythonObject(m.tb_src[i]) if m.tb_src[i] != "" else PythonObject(None)))
        _set(td, "file", PythonObject(m.tbl_file[t]))
        _set(td, "items", items)
        tables.append(td)
    _set(d, "tables", tables)
    _set(d, "notes", _slist(m.notes))
    return d


def nmtran_read(args: PythonObject) raises -> PythonObject:
    """Operation 4: `read_nmtran(control_stream)`."""
    if _nm_len(args) != 1:
        raise Error("TypeError: read_nmtran takes one control stream")
    var base = String("")
    var text = _nm_text(py_item(args, PythonObject(0)), base)
    var m = nmtran_parse(text, base)
    return _spec(m)


def nmtran_from(model: PythonObject, args: PythonObject) raises -> PythonObject:
    """Operation 5: `NonlinearMixedEffects.from_nmtran(control_stream, **params)`. `model` is a new instance
    (`cls.__new__(cls)`); every constructor value is set: the constructor's defaults (its `__kwdefaults__`, handed
    over), then what the control stream sets, then `params` (any constructor parameter but those the control stream
    defines). The control stream's text is kept for the fit's NONMEM-order outputs and for `to_nmtran`."""
    if _nm_len(args) != 3:
        raise Error("TypeError: from_nmtran takes the control stream, the parameters and the defaults")
    var base = String("")
    var text = _nm_text(py_item(args, PythonObject(0)), base)
    var m = nmtran_parse(text, base)
    var params = py_item(args, PythonObject(1))
    var defaults = py_item(args, PythonObject(2))
    var b = native_loaded_module("builtins")
    if py_type(params) is not b.dict or py_type(defaults) is not b.dict:
        raise Error("TypeError: from_nmtran takes keyword parameters")
    # lane pmx-gaps-2: $THETA bounds / FIX and $OMEGA / $SIGMA FIX are the stream's too
    var defined: List[String] = ["model", "theta", "omega", "sigma", "eta", "eta_model", "error", "covariates",
                                 "theta_bounds", "theta_fixed", "covariate_bounds", "covariate_fixed", "omega_fixed",
                                 "sigma_fixed", "parameterization", "dose_parameters"]
    var pkeys = py_call(b.list, params)
    for i in range(_nm_len(pkeys)):  # driver-loop: over the keyword parameters (once per call)
        var key = py_item(pkeys, PythonObject(i))
        if py_type(key) is not b.str or not py_contains(defaults, key):
            raise Error("TypeError: from_nmtran() got an unexpected keyword argument "
                        + String(py=py_call(b.repr, key)))
        var name = String(py=key)
        for j in range(len(defined)):  # driver-loop: over the names the control stream defines
            if defined[j] == name:
                raise Error("TypeError: from_nmtran(): " + name + " is set by the control stream")
    var dkeys = py_call(b.list, defaults)
    for i in range(_nm_len(dkeys)):  # driver-loop: over the constructor's parameters (once per call)
        var key = py_item(dkeys, PythonObject(i))
        py_setattr(model, String(py=key), py_item(defaults, key))
    var kw = _estimator_kwargs(m)
    var kkeys = py_call(b.list, kw)
    for i in range(_nm_len(kkeys)):  # driver-loop: over the values the control stream sets
        var key = py_item(kkeys, PythonObject(i))
        py_setattr(model, String(py=key), py_item(kw, key))
    for i in range(_nm_len(pkeys)):  # driver-loop: over the keyword parameters
        var key = py_item(pkeys, PythonObject(i))
        py_setattr(model, String(py=key), py_item(params, key))
    py_setattr(model, "_nmtran_text", PythonObject(text))
    py_setattr(model, "_nmtran_base", PythonObject(base))
    py_setattr(model, "nmtran_spec_", _spec(m))
    return model


def _vec(values: List[Float64], context: PythonObject) raises -> PythonObject:
    var n = len(values)
    var arr = admitted_storage(Python.tuple(n), "<f8", context)
    var p = _F64P(unsafe_from_address=Int(py=classical_address(arr)))
    for i in range(n):  # driver-loop: over a model-size vector
        p[i] = values[i]
    return arr


def _mat(values: List[Float64], n: Int, context: PythonObject) raises -> PythonObject:
    var arr = admitted_storage(Python.tuple(n, n), "<f8", context)
    var p = _F64P(unsafe_from_address=Int(py=classical_address(arr)))
    for i in range(n * n):  # driver-loop: over a model-size matrix
        p[i] = values[i]
    return arr


def nmtran_pack_fit(model: PythonObject, res: NlmeFitResult, sh: NlmeShape, context: PythonObject) raises:
    """PACK, once per fit of an estimator built by `from_nmtran`: the fitted values in NONMEM's order and scale."""
    var fields = py_attr(model, "__dict__")
    var text = String(py=py_item(fields, PythonObject("_nmtran_text")))
    var base = String(py=py_item(fields, PythonObject("_nmtran_base")))
    var m = nmtran_parse(text, base)
    var q = sh.q
    if sh.k != len(m.theta) or sh.c != len(m.cv_param) or q != len(m.eta_names) or sh.nsig != len(m.sigma):
        py_setattr(model, "nm_bounds_message_", PythonObject("the estimator's model no longer matches its control "
                                                              "stream: no NONMEM-order outputs"))
        return
    var om = nlme_omega(sh, res.phi)
    var nan = Float64(0.0) / Float64(0.0)
    var om_se = List[Float64](length=q * q, fill=nan)
    var at = sh.k + sh.c
    if len(res.se) >= sh.p:
        for a in range(q):  # driver-loop: over the etas
            om_se[a * q + a] = res.se[at + a]
        if sh.full:
            var idx = at + q
            for a in range(1, q):  # driver-loop: over OMEGA's rows
                for b in range(a):  # driver-loop: over OMEGA's columns
                    om_se[a * q + b] = res.se[idx]
                    om_se[b * q + a] = res.se[idx]
                    idx += 1
    var rp = nmtran_report(m, res.rep, res.se, res.cov_rep, om, om_se, sh.p)
    py_setattr(model, "nm_theta_", _vec(rp.theta, context))
    py_setattr(model, "nm_theta_se_", _vec(rp.theta_se, context))
    py_setattr(model, "nm_omega_", _mat(rp.omega, m.n_eta, context))
    py_setattr(model, "nm_omega_se_", _mat(rp.omega_se, m.n_eta, context))
    py_setattr(model, "nm_sigma_", _mat(rp.sigma, m.n_eps, context))
    py_setattr(model, "nm_sigma_se_", _mat(rp.sigma_se, m.n_eps, context))
    py_setattr(model, "nm_bounds_message_", PythonObject(rp.message))
    var names = Python.list()
    for i in range(len(m.th_init)):  # driver-loop: over the THETAs
        names.append(PythonObject("THETA(" + String(i + 1) + ")"))
    for i in range(m.n_eta):  # driver-loop: over OMEGA's rows
        for j in range(i + 1):  # driver-loop: over OMEGA's columns
            names.append(PythonObject("OMEGA(" + String(i + 1) + "," + String(j + 1) + ")"))
    for i in range(m.n_eps):  # driver-loop: over SIGMA's rows
        for j in range(i + 1):  # driver-loop: over SIGMA's columns
            names.append(PythonObject("SIGMA(" + String(i + 1) + "," + String(j + 1) + ")"))
    py_setattr(model, "nm_parameter_names_", names)
    # the values to_nmtran writes back, exactly (float64)
    var values = Python.list()
    for i in range(len(rp.theta)):  # driver-loop: over the THETAs
        values.append(PythonObject(rp.theta[i]))
    for i in range(len(rp.omega)):  # driver-loop: over OMEGA's entries
        values.append(PythonObject(rp.omega[i]))
    for i in range(len(rp.sigma)):  # driver-loop: over SIGMA's entries
        values.append(PythonObject(rp.sigma[i]))
    py_setattr(model, "_nmtran_values", values)


def nmtran_to(model: PythonObject) raises -> PythonObject:
    """Operation 6: `to_nmtran()`: the control stream with $THETA, $OMEGA and $SIGMA holding the final estimates."""
    var fields = py_attr(model, "__dict__")
    if not py_contains(fields, PythonObject("_nmtran_text")):
        raise Error("ValueError: to_nmtran writes the control stream of an estimator made by "
                    "NonlinearMixedEffects.from_nmtran")
    if not py_contains(fields, PythonObject("_nmtran_values")):
        raise Error("NotFittedError: This NonlinearMixedEffects instance is not fitted yet. Call 'fit' first.")
    var text = String(py=py_item(fields, PythonObject("_nmtran_text")))
    var base = String(py=py_item(fields, PythonObject("_nmtran_base")))
    var m = nmtran_parse(text, base)
    var values = py_item(fields, PythonObject("_nmtran_values"))
    var nt = len(m.th_init)
    var no = m.n_eta * m.n_eta
    var ns = m.n_eps * m.n_eps
    if _nm_len(values) != nt + no + ns:
        raise Error("ValueError: the fitted values do not match the control stream")
    var rp = NmReport()
    for i in range(nt):  # driver-loop: over the THETAs
        rp.theta.append(Float64(py=py_item(values, PythonObject(i))))
    for i in range(no):  # driver-loop: over OMEGA's entries
        rp.omega.append(Float64(py=py_item(values, PythonObject(nt + i))))
    for i in range(ns):  # driver-loop: over SIGMA's entries
        rp.sigma.append(Float64(py=py_item(values, PythonObject(nt + no + i))))
    return PythonObject(nmtran_write(m, rp))
