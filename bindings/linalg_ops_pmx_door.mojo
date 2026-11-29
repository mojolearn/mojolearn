# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# The public functions of python/mojolearn/pharmacometrics.py (simulate_random_effects, vpc, npde), one native call
# each (`family_pm_*`, leaf codes 27-29 of bindings/operation_names_linops.mojo, owner word FR_PMX, tested after
# every older owner of the linalg door). UNPACK / RUN / PACK as bindings/linalg_ops_resample_door.mojo: each
# function admits its Python arguments into AdmittedBuf pins, Int words and Float64 scalars and allocates every
# output (UNPACK), hands them to the table "mojolearn.pmx.v1" of `_mojolearn_x_pmx` (pmx/native_device.mojo; the
# CPU image pmx/native_host.mojo for device="cpu" or a CPU installation) with the GIL released (RUN holds no Python
# object), and builds the result dict from the admitted outputs (PACK). Nothing here is reached by an older
# operation: the owner word routes only `family_pm_*` names to `pm_operation`.
# Defines read here: none.
from core.mode_answer import MODE_FAMILY_LINALG, answer_mode_word
from std.python import Python, PythonObject
from bindings.py_balanced import py_item, py_setitem, py_type
from bindings.native_loaded_module_door import NativeModules, native_loaded_module
from bindings.classical_pandas_door import _classical_admit, _ClassicalAdmitTypes
from bindings.sequential_admission_door import _SequentialValueTypes
from bindings.host_inference_scalars_door import host_inference_scalar
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.family_common_unpack import family_is_str, family_repr, family_type_name
from bindings.admitted_input_unpack import AdmittedBuf, admitted_zeros
from bindings.linalg_keys_unpack import linalg_keys
from bindings.linalg_ops_resample_door import rs_int, rs_real, _rs_typed
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_connect_once, neural_descriptor_execute
from providers.python.estimator_binding_pyapi_door import estimator_binding_device
from providers.python.function_device_boundary_door import function_device_admit
from core.function_device import FunctionDevice, function_device_default
from bindings.operation_names_linops import (
    LINOPS_OPN_FAMILY_PM_SIMULATE_RANDOM_EFFECTS, LINOPS_OPN_FAMILY_PM_VPC, LINOPS_OPN_FAMILY_PM_NPDE,
)
from pmx.native_words import (
    PMX_NATIVE_ABI_NAME, PMX_NATIVE_OPERATION_COUNT, PMX_OP_DRAWS, PMX_OP_STRATA, PMX_OP_VPC, PMX_OP_NPDE,
    PMX_OP_NUMERIC_MODE,
)
from pmx.words import (
    PMX_DECORR_CHOLESKY, PMX_DECORR_INVERSE, PMX_ERR_NONFINITE, PMX_ERR_NOT_PD, PMX_ERR_PRED_LB,
    PMX_ERR_SUBJECT_SIZE, PMX_MAX_SUBJECT_OBS, PMX_TEST_SLOTS,
)

# The pharmacometrics functions have a device image (`_mojolearn_x_pmx` of the GPU set) and a CPU identical image
# (its host route, connected beside it at import: python/mojolearn/pharmacometrics.py `connect_bindings`).
comptime PM_HAS_GPU = True
comptime PM_HAS_CPU = True
comptime PM_BINDING = "_mojolearn_x_pmx"
comptime PM_INT32_MAX = 2147483647


def pm_arguments(operation: Int, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """The binding of one call, selected inside the native boundary: a public call's last item is its `device`, the
    item before it its numeric_mode. Returns (binding,) + args[1:-1]: the device word is not handed on."""
    var last = len(args) - 1
    var name = String("simulate_random_effects")
    if operation == LINOPS_OPN_FAMILY_PM_VPC:
        name = "vpc"
    elif operation == LINOPS_OPN_FAMILY_PM_NPDE:
        name = "npde"
    var device: FunctionDevice
    if args[last] is None:
        device = function_device_default()
    else:
        device = function_device_admit(args[last], name, PM_HAS_GPU, PM_HAS_CPU, context, native_loaded_module("builtins"))
    var binding = estimator_binding_device(device, args[last - 1], PM_BINDING, context, False)
    from bindings.py_slice_native import py_slice
    return Python.tuple(binding) + py_slice(args, 1, last)


def pm_extension(binding: PythonObject, numeric_mode: PythonObject, where: String, context: PythonObject) raises -> PythonObject:
    """The binding's operations table, connected once per process and binding; the binary's compile-time mode must
    be the requested one (bindings/linalg_ops_resample_door.mojo `rs_extension`'s check)."""
    var nk = linalg_keys()
    var b = native_loaded_module("builtins")
    var want = numeric_mode
    if want is None:
        want = py_item(py_item(context, nk[].k_backend_fields), nk[].k__DEFAULT_MODE)
    if py_type(want) is not b.str:
        raise Error("ValueError: numeric_mode must be fast, identical or None")
    var text = String(py=want)
    if text != "fast" and text != "identical":
        want = want.strip().lower()
    var provider = neural_descriptor_connect_once(binding, "pmx_native_api_v1", PMX_NATIVE_ABI_NAME, PMX_NATIVE_OPERATION_COUNT)
    var got = neural_descriptor_execute(provider, PMX_OP_NUMERIC_MODE, List[Int](), List[Int](), List[Float64](), False)
    var mode = String(want)
    answer_mode_word(mode, MODE_FAMILY_LINALG)
    if (mode != "fast" and mode != "identical") or got != (1 if mode == "identical" else 0):
        raise Error("RuntimeError: mojolearn " + where + ": requested mode differs from compiled mode; rebuild it with bash bindings/build_x_pmx.sh")
    return provider


def _pm_raise(code: Int, where: String) raises:
    """The words of a run's status code (pmx/words.mojo PMX_ERR_*); 0 returns."""
    if code == 0:
        return
    if code == PMX_ERR_NONFINITE:
        raise Error("ValueError: mojolearn " + where + ": the input contains NaN or infinity")
    if code == PMX_ERR_NOT_PD:
        if where == "npde":
            raise Error("ValueError: mojolearn npde: the covariance of a subject's simulated observations is not "
                        + "positive definite; simulate more replicates than the subject has observations")
        raise Error("ValueError: mojolearn " + where + ": omega and sigma must be symmetric positive definite")
    if code == PMX_ERR_PRED_LB:
        raise Error("ValueError: mojolearn vpc: every pred must be greater than pred_corr_lower_bnd")
    if code == PMX_ERR_SUBJECT_SIZE:
        raise Error("ValueError: mojolearn npde: a subject has more than " + String(PMX_MAX_SUBJECT_OBS)
                    + " observations")
    raise Error("RuntimeError: mojolearn " + where + ": native status " + String(code))


def _pm_run(provider: PythonObject, op: Int, addresses: List[Int], ints: List[Int], floats: List[Float64]) raises -> Int:
    return neural_descriptor_execute(provider, op, addresses, ints, floats)


def _pm_bool(value: PythonObject, name: String, where: String) raises -> Bool:
    """An exact bool (never `bool(value)`, which could run a caller's `__bool__`)."""
    var b = native_loaded_module("builtins")
    if py_type(value) is not b.bool:
        raise Error("TypeError: mojolearn " + where + ": " + name + " must be True or False, got " + family_type_name(value))
    return Bool(py=value)


def _pm_word(value: PythonObject, name: String, where: String, choices: List[String]) raises -> Int:
    """The index of an exact str option in `choices`."""
    if not family_is_str(value):
        raise Error("TypeError: mojolearn " + where + ": " + name + " must be a str, got " + family_type_name(value))
    var text = String(py=value)
    for i in range(len(choices)):  # small-loop(over the fixed option names)
        if text == choices[i]:
            return i
    var listed = String("")
    for i in range(len(choices)):  # small-loop(over the fixed option names)
        listed += ("" if i == 0 else ", ") + "'" + choices[i] + "'"
    raise Error("ValueError: mojolearn " + where + ": " + name + " must be one of " + listed + ", got " + family_repr(value))


def _pm_limit(value: PythonObject, name: String, where: String, below: Bool) raises -> Float64:
    """An LLOQ / ULOQ: None is -inf (below) or +inf (above), else a finite real."""
    if value is None:
        return Float64(-1e308) if below else Float64(1e308)  # -inf / +inf once narrowed to float32: no censoring
    var v = Float64(py=rs_real(value, name, where))
    if v != v or v > Float64(3.4e38) or v < Float64(-3.4e38):
        raise Error("ValueError: mojolearn " + where + ": " + name + " must be finite")
    return v


def _pm_probs(value: PythonObject, name: String, where: String, context: PythonObject) raises -> AdmittedBuf:
    var p = _rs_typed(value, "<f4", 1, name, context)
    var ptr = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=p.addr)
    for i in range(p.dim(0)):  # driver-loop: over the requested levels (a parameter, not the data)
        var v = ptr[i]
        if not (v >= Float32(0)) or not (v <= Float32(1)):
            raise Error("ValueError: mojolearn " + where + ": every value of " + name + " must be in [0, 1]")
    return p^


def _pm_set(d: PythonObject, key: String, value: PythonObject) raises:
    py_setitem(d, PythonObject(key), value)


def _pm_tests(block: MutPointer[Float32, MutUntrackedOrigin]) raises -> PythonObject:
    """One test block (pmx/words.mojo PMX_TEST_*) as a dict of floats."""
    var d = Python.dict()
    _pm_set(d, "n", PythonObject(Int(block[0])))
    _pm_set(d, "mean", PythonObject(Float64(block[1])))
    _pm_set(d, "variance", PythonObject(Float64(block[2])))
    _pm_set(d, "skewness", PythonObject(Float64(block[3])))
    _pm_set(d, "kurtosis", PythonObject(Float64(block[4])))
    _pm_set(d, "t_statistic", PythonObject(Float64(block[5])))
    _pm_set(d, "p_mean", PythonObject(Float64(block[6])))
    _pm_set(d, "p_variance", PythonObject(Float64(block[7])))
    _pm_set(d, "w_statistic", PythonObject(Float64(block[8])))
    _pm_set(d, "p_normality", PythonObject(Float64(block[9])))
    _pm_set(d, "p_global", PythonObject(Float64(block[10])))
    return d


# ---------------------------------------------------------------------------
# simulate_random_effects(omega, sigma, n_subjects, n_observations, n_replicates, random_state, numeric_mode)


def _pm_square(value: PythonObject, name: String, where: String, context: PythonObject) raises -> AdmittedBuf:
    var a = _rs_typed(value, "<f4", 2, name, context)
    var k = a.dim(0)
    if a.dim(1) != k:
        raise Error("ValueError: mojolearn " + where + ": " + name + " must be square, got shape ("
                    + String(k) + ", " + String(a.dim(1)) + ")")
    var p = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=a.addr)
    for i in range(k):  # driver-loop: over the parameter matrix's rows (a parameter, not the data)
        for j in range(i):  # driver-loop: over the lower row
            if p[i * k + j] != p[j * k + i]:
                raise Error("ValueError: mojolearn " + where + ": " + name + " must be symmetric")
    return a^


def _pm_simulate(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args: binding, omega, sigma, n_subjects, n_observations, n_replicates, random_state, numeric_mode."""
    var where = String("simulate_random_effects")
    var omega = _pm_square(args[1], "omega", where, context)
    var k = omega.dim(0)
    var m = 0
    var sigma = admitted_zeros([1], "<f4", context)  # no residual draws: an unread placeholder
    if not (args[2] is None):
        sigma = _pm_square(args[2], "sigma", where, context)
        m = sigma.dim(0)
    var n_subjects = Int(py=rs_int(args[3], "n_subjects", where))
    var n_obs = Int(py=rs_int(args[4], "n_observations", where))
    var n_rep = Int(py=rs_int(args[5], "n_replicates", where))
    var seed = Int(py=rs_int(args[6], "random_state", where))
    if n_subjects < 0 or n_obs < 0:
        raise Error("ValueError: mojolearn " + where + ": n_subjects and n_observations must be non-negative")
    if n_rep < 1:
        raise Error("ValueError: mojolearn " + where + ": n_replicates must be at least 1")
    if seed < 0:
        raise Error("ValueError: mojolearn " + where + ": random_state must be a non-negative int")
    if n_rep * n_subjects >= PM_INT32_MAX or n_rep * n_obs >= PM_INT32_MAX or n_rep * n_subjects * k >= PM_INT32_MAX or n_rep * n_obs * m >= PM_INT32_MAX:
        raise Error("ValueError: mojolearn " + where + ": n_replicates times the units exceeds 2^31")
    var eta = admitted_zeros([n_rep, n_subjects, k], "<f4", context)
    var eps = admitted_zeros([n_rep, n_obs, m], "<f4", context)
    var provider = pm_extension(args[0], args[7], where, context)
    # ORDER MATCHES pmx/native_words.mojo operation 0: omega, sigma, eta, eps; k, m, n_subjects, n_obs, n_rep, seed
    var code = _pm_run(provider, PMX_OP_DRAWS, [omega.addr, sigma.addr, eta.addr, eps.addr],
                       [k, m, n_subjects, n_obs, n_rep, seed], List[Float64]())
    _ = sigma  # keep the Python object alive through the native call above
    _ = omega  # keep the Python object alive through the native call above
    _pm_raise(code, where)
    var d = Python.dict()
    _pm_set(d, "eta", eta.keep)
    _pm_set(d, "eps", eps.keep)
    _ = eps^
    _ = eta^
    return d


# ---------------------------------------------------------------------------
# vpc(time, observed, simulated, bins, stratify, pi, ci, pred_corr, pred, pred_corr_lower_bnd, lloq, uloq,
#     bin_mid, numeric_mode)


def _pm_vpc(args: PythonObject, context: PythonObject) raises -> PythonObject:
    var where = String("vpc")
    var b = native_loaded_module("builtins")
    var x = _rs_typed(args[1], "<f4", 1, "time", context)
    var n = x.dim(0)
    var y = _rs_typed(args[2], "<f4", 1, "observed", context)
    if y.dim(0) != n:
        raise Error("ValueError: mojolearn vpc: observed has " + String(y.dim(0)) + " values, time has " + String(n))
    var sim = _rs_typed(args[3], "<f4", 2, "simulated", context)
    if sim.dim(1) != n:
        raise Error("ValueError: mojolearn vpc: simulated must have shape (n_replicates, " + String(n)
                    + "), got second dimension " + String(sim.dim(1)))
    var n_rep = sim.dim(0)
    # bins: an int (equal-count bins over time) or the ascending edges
    var explicit = False
    var n_bins = 0
    var edges_in = admitted_zeros([1], "<f4", context)  # equal-count bins: an unread placeholder
    if py_type(args[4]) is b.int:
        n_bins = Int(py=args[4])
        if n_bins < 1:
            raise Error("ValueError: mojolearn vpc: bins must be at least 1")
    else:
        edges_in = _rs_typed(args[4], "<f4", 1, "bins", context)
        explicit = True
        n_bins = edges_in.dim(0) - 1
        if n_bins < 1:
            raise Error("ValueError: mojolearn vpc: bins as edges needs at least two values")
        var ep = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=edges_in.addr)
        for i in range(n_bins + 1):  # driver-loop: over the bin edges (a parameter, not the data)
            var e = ep[i]
            if e != e or e > Float32(3.4e38) or e < Float32(-3.4e38):
                raise Error("ValueError: mojolearn vpc: the bin edges must be finite")
            if i > 0 and not (e > ep[i - 1]):
                raise Error("ValueError: mojolearn vpc: the bin edges must be strictly increasing")
    var pi = _pm_probs(args[6], "pi", where, context)
    var ci = _pm_probs(args[7], "ci", where, context)
    var correct = _pm_bool(args[8], "pred_corr", where)
    var pred = admitted_zeros([1], "<f4", context)  # no prediction correction: an unread placeholder
    if correct:
        if args[9] is None:
            raise Error("ValueError: mojolearn vpc: pred_corr=True needs pred, the population predictions")
        pred = _rs_typed(args[9], "<f4", 1, "pred", context)
        if pred.dim(0) != n:
            raise Error("ValueError: mojolearn vpc: pred has " + String(pred.dim(0)) + " values, time has " + String(n))
    var lower = Float64(py=rs_real(args[10], "pred_corr_lower_bnd", where))
    var lloq = _pm_limit(args[11], "lloq", where, True)
    var uloq = _pm_limit(args[12], "uloq", where, False)
    var mid_words: List[String] = ["mean", "middle"]
    var mid_mode = _pm_word(args[13], "bin_mid", where, mid_words)
    var provider = pm_extension(args[0], args[14], where, context)
    var n_strata = 1
    var strata = admitted_zeros([1], "<i4", context)  # one stratum: an unread placeholder
    if not (args[5] is None):
        strata = _rs_typed(args[5], "<i4", 1, "stratify", context)
        if strata.dim(0) != n:
            raise Error("ValueError: mojolearn vpc: stratify has " + String(strata.dim(0)) + " values, time has " + String(n))
        # ORDER MATCHES pmx/native_words.mojo operation 1: codes; n
        n_strata = _pm_run(provider, PMX_OP_STRATA, [strata.addr], [n], List[Float64]())
        if n_strata < 1:
            raise Error("ValueError: mojolearn vpc: stratify must hold non-negative integer codes")
    var G = n_strata * n_bins
    var P = pi.dim(0)
    var C = ci.dim(0)
    if n_rep * n >= PM_INT32_MAX or n_rep * G * P >= PM_INT32_MAX:
        raise Error("ValueError: mojolearn vpc: n_replicates times the observations or the bins exceeds 2^31")
    var edges = admitted_zeros([n_bins + 1], "<f4", context)
    var count = admitted_zeros([n_strata, n_bins], "<i4", context)
    var mid = admitted_zeros([n_strata, n_bins], "<f4", context)
    var obs_q = admitted_zeros([n_strata, n_bins, P], "<f4", context)
    var sim_q = admitted_zeros([n_rep, n_strata, n_bins, P], "<f4", context)
    var ci_q = admitted_zeros([n_strata, n_bins, P, C], "<f4", context)
    var obs_blq = admitted_zeros([n_strata, n_bins], "<f4", context)
    var blq_ci = admitted_zeros([n_strata, n_bins, C], "<f4", context)
    var pred_bin = admitted_zeros([n_strata, n_bins], "<f4", context)
    # ORDER MATCHES pmx/native_words.mojo operation 2
    var code = _pm_run(provider, PMX_OP_VPC,
                       [x.addr, y.addr, sim.addr, pred.addr, strata.addr, edges_in.addr, pi.addr, ci.addr,
                        edges.addr, count.addr, mid.addr, obs_q.addr, sim_q.addr, ci_q.addr, obs_blq.addr,
                        blq_ci.addr, pred_bin.addr],
                       [n, n_rep, n_strata, n_bins, P, C, 1 if explicit else 0, 1 if correct else 0, mid_mode],
                       [lower, lloq, uloq])
    _ = strata  # keep the Python objects alive through the native call above
    _ = pred
    _ = edges_in
    _ = ci
    _ = pi
    _ = sim
    _ = y
    _ = x
    _pm_raise(code, where)
    var d = Python.dict()
    _pm_set(d, "bin_edges", edges.keep)
    _pm_set(d, "bin_count", count.keep)
    _pm_set(d, "bin_mid", mid.keep)
    _pm_set(d, "obs_quantiles", obs_q.keep)
    _pm_set(d, "sim_quantiles", sim_q.keep)
    _pm_set(d, "sim_quantiles_ci", ci_q.keep)
    _pm_set(d, "obs_blq_fraction", obs_blq.keep)
    _pm_set(d, "sim_blq_fraction_ci", blq_ci.keep)
    _pm_set(d, "pred_bin_median", pred_bin.keep)
    _pm_set(d, "pi", pi.keep)
    _pm_set(d, "ci", ci.keep)
    return d


# ---------------------------------------------------------------------------
# npde(observed, simulated, ids, decorr_method, lloq, cens_method, ties, numeric_mode)


def _pm_npde(args: PythonObject, context: PythonObject) raises -> PythonObject:
    var where = String("npde")
    var y = _rs_typed(args[1], "<f4", 1, "observed", context)
    var n = y.dim(0)
    var sim = _rs_typed(args[2], "<f4", 2, "simulated", context)
    if sim.dim(1) != n:
        raise Error("ValueError: mojolearn npde: simulated must have shape (n_replicates, " + String(n)
                    + "), got second dimension " + String(sim.dim(1)))
    var k = sim.dim(0)
    if k < 2:
        raise Error("ValueError: mojolearn npde: simulated needs at least two replicates")
    var ids = _rs_typed(args[3], "<i4", 1, "ids", context)
    if ids.dim(0) != n:
        raise Error("ValueError: mojolearn npde: ids has " + String(ids.dim(0)) + " values, observed has " + String(n))
    var decorr_words: List[String] = ["cholesky", "inverse", "polar"]
    var method = _pm_word(args[4], "decorr_method", where, decorr_words)
    if method == 2:
        raise Error("ValueError: mojolearn npde: decorr_method='polar' is not supported; use 'cholesky' or 'inverse'")
    var lloq = _pm_limit(args[5], "lloq", where, True)
    var cens_words: List[String] = ["omit", "cdf", "ipred", "ppred", "fix"]
    var cens = _pm_word(args[6], "cens_method", where, cens_words)
    if cens != 0:
        raise Error("ValueError: mojolearn npde: cens_method=" + family_repr(args[6])
                    + " is not supported; censored observations are omitted (cens_method='omit')")
    if not _pm_bool(args[7], "ties", where):
        raise Error("ValueError: mojolearn npde: ties=False (smoothing of tied prediction discrepancies) is not supported")
    if k * n >= PM_INT32_MAX:
        raise Error("ValueError: mojolearn npde: n_replicates times the observations exceeds 2^31")
    var pd = admitted_zeros([n], "<f4", context)
    var pde = admitted_zeros([n], "<f4", context)
    var npd = admitted_zeros([n], "<f4", context)
    var npde = admitted_zeros([n], "<f4", context)
    var tests = admitted_zeros([2, PMX_TEST_SLOTS], "<f4", context)
    var provider = pm_extension(args[0], args[8], where, context)
    # ORDER MATCHES pmx/native_words.mojo operation 3: y, sim, ids, pd, pde, npd, npde, tests; n, n_sim, method; lloq
    var code = _pm_run(provider, PMX_OP_NPDE, [y.addr, sim.addr, ids.addr, pd.addr, pde.addr, npd.addr, npde.addr, tests.addr],
                       [n, k, PMX_DECORR_CHOLESKY if method == 0 else PMX_DECORR_INVERSE], [lloq])
    _ = ids  # keep the Python objects alive through the native call above
    _ = sim
    _ = y
    _pm_raise(code, where)
    var tp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=tests.addr)
    var d = Python.dict()
    _pm_set(d, "npde", npde.keep)
    _pm_set(d, "npd", npd.keep)
    _pm_set(d, "pde", pde.keep)
    _pm_set(d, "pd", pd.keep)
    _pm_set(d, "npde_tests", _pm_tests(tp))
    _pm_set(d, "npd_tests", _pm_tests(tp + PMX_TEST_SLOTS))
    _ = tests^
    return d


def pm_operation(operation: Int, var args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`family_pm_*` (leaf codes of bindings/operation_names_linops.mojo, routed here by owner word FR_PMX)."""
    classical_connect_numpy(context)
    args = pm_arguments(operation, args, context)
    # One module handle and one set of admission type vectors for every argument of this call, as rs_operation.
    var mods = NativeModules()
    _ = mods.module("builtins")
    var seq = _SequentialValueTypes(mods, context)
    var kinds = _ClassicalAdmitTypes()
    var last = len(args) - 1  # the numeric_mode word
    for i in range(1, len(args)):  # driver-loop: admit native public inputs before any scalar operation
        _classical_admit(mods, seq, kinds, args[i], context, 0)
        # array arguments: simulate's omega/sigma (1, 2); vpc's time, observed, simulated, bins, stratify, pi, ci,
        # pred (1-7, 9); npde's observed, simulated, ids (1-3)
        var data: Bool
        if operation == LINOPS_OPN_FAMILY_PM_SIMULATE_RANDOM_EFFECTS:
            data = i <= 2
        elif operation == LINOPS_OPN_FAMILY_PM_VPC:
            data = i <= 7 or i == 9
        else:
            data = i <= 3
        if not data and i != last and not (args[i] is None):
            host_inference_scalar(args[i], context, True)
    if operation == LINOPS_OPN_FAMILY_PM_SIMULATE_RANDOM_EFFECTS:
        return _pm_simulate(args, context)
    if operation == LINOPS_OPN_FAMILY_PM_VPC:
        return _pm_vpc(args, context)
    if operation == LINOPS_OPN_FAMILY_PM_NPDE:
        return _pm_npde(args, context)
    raise Error("RuntimeError: unknown pharmacometrics operation " + String(operation))
