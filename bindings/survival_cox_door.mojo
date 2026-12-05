# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The door of `CoxPHFitter` (lane survival-2, 2026-11-29; the GPU route, left truncation and constructor strata:
lane survival-3), reached from the survival family's entry (bindings/survival_family_door.mojo) for SURV_OP_COX_FIT
and SURV_OP_COX_PREDICT.

UNPACK: the estimator's constructor fields and the call's arguments, read ONCE per call before any work (every
refusal comes first); X as float64 rows (n x p), the durations, events (0 or 1, bool accepted), weights (positive),
entry times (each before its duration), strata (given to the constructor or to fit, never both) and cluster labels
as int32 codes; the `device` (core/function_device.mojo) and from it the image of the call (survival_unpack
`surv_image`: the host column, or the GPU image `_mojolearn_x_survival`). The door then writes ONE request
(survival/run.mojo: the sizes, the options, the input addresses and the output buffers it owns) and RUN is that
request on the chosen column (`surv_run`): every n-sized step on the host cores or on the device, the same bodies, the
same words. PACK: the fitted attributes as float64 Arrays on the estimator; a prediction as an Array.
No module state.
"""
from std.python import Python, PythonObject
from bindings.native_loaded_module_door import NativeModules
from bindings.py_balanced import py_call, py_type, py_setattr, py_get, py_contains, py_setitem
from bindings.py_attr import py_attr
from bindings.family_raw_attr_pack import family_raw_get, family_raw_get_or
from bindings.classical_arrays_door import classical_address, classical_input
from bindings.admitted_family_door import admit_family_f64
from bindings.classical_labels_door import classical_encode_labels
from core.host_finite_scan import host_all_finite_f64
from bindings.survival_unpack import (
    _Vec, _vec, _ones, _f64_out, _f64_out_n, _alpha, _events, _weights, surv_device, surv_image, surv_run,
)
from survival.common import F64P, WP
from survival.common import any_not_binary, any_at_or_after
from survival.cox_door_run import (
    CoxSummary, cox_fit_summary, cox_naive_variance_units, cox_aic_partial, cox_lr_test, cox_remap_strata,
)
from survival.km import km_sorted
from survival.cox import (
    COX_EFRON, COX_BRESLOW, COX_PARTIAL_HAZARD, COX_LOG_PARTIAL_HAZARD, COX_CUMULATIVE_HAZARD, COX_SURVIVAL_FUNCTION,
    COX_MEDIAN, COX_PERCENTILE, COX_EXPECTATION,
)
from survival.run import (
    CoxFitRequest, CoxPredictRequest, COX_OUT_LOGLIK, COX_OUT_LL_NULL, COX_OUT_CINDEX, COX_OUT_EVENTS,
    COX_OUT_ITERATIONS, COX_OUT_CONVERGED, COX_OUT_TIMES, COX_OUT_WORDS,
)

#: the Cox model runs on the host cores and on the device (lane survival-3)
comptime _COX_HAS_GPU = True

#: the likelihood-ratio read of SURV_OP_COX_PREDICT (bindings/mojolearn/_survival_cox.py spells the same word); the
#: prediction kinds 0 .. 6 are survival/cox.mojo's COX_*
comptime COX_LR_TEST = 7


struct _Mat(Movable):
    """An admitted float64 matrix: its array (kept alive), address, rows and columns."""
    var array: PythonObject
    var address: Int
    var rows: Int
    var cols: Int

    def __init__(out self, array: PythonObject, address: Int, rows: Int, cols: Int):
        self.array = array
        self.address = address
        self.rows = rows
        self.cols = cols

    def ptr(self) -> F64P:
        return F64P(unsafe_from_address=self.address)


def _mat(source: PythonObject, who: String, name: String, context: PythonObject) raises -> _Mat:
    """`source` as float64 rows: a 2-D input, or a 1-D input as one column; refused when not finite."""
    var view = classical_input(source, context, name)
    var arr = admit_family_f64(view, name, context)
    var nd = Int(py=arr.ndim)
    if nd == 0:
        raise Error("ValueError: " + who + ": " + name + " must be one- or two-dimensional")
    var rows = Int(py=arr.shape[0])
    var cols = Int(py=arr.shape[1]) if nd == 2 else 1
    var address = Int(py=classical_address(arr))
    if not host_all_finite_f64(F64P(unsafe_from_address=address), rows * cols):
        raise Error("ValueError: " + who + ": " + name + " must be finite (NaN or infinity found)")
    return _Mat(arr, address, rows, cols)


def _text(value: PythonObject, b: PythonObject) raises -> String:
    if py_type(value) is not b.str:
        return String("")
    return String(value)


def _flags01(v: _Vec, who: String, name: String) raises:
    if any_not_binary(v.ptr(), v.n):
        raise Error("ValueError: " + who + ": " + name + " must hold 0 and 1 (or False and True)")


def _penalties(word: PythonObject, p: Int, b: PythonObject, context: PythonObject) raises -> List[Float64]:
    """`penalizer`: one non-negative float for every coefficient, or one per coefficient."""
    var out = List[Float64](length=p, fill=0.0)
    if py_type(word) is b.float or py_type(word) is b.int:
        var c = Float64(py=py_call(b.float, word))
        if not (c >= 0.0):
            raise Error("ValueError: CoxPHFitter: penalizer must be non-negative")
        for k in range(p):  # small-loop(p: coefficients)
            out[k] = c
        return out^
    var v = _vec(word, "CoxPHFitter", "penalizer", context)
    if v.n != p:
        raise Error("ValueError: CoxPHFitter: penalizer has " + String(v.n) + " values for " + String(p)
                    + " covariates")
    var vp = v.ptr()
    for k in range(p):  # small-loop(p: coefficients)
        if not (vp[k] >= 0.0):
            raise Error("ValueError: CoxPHFitter: penalizer must be non-negative")
        out[k] = vp[k]
    return out^


def _option(options: PythonObject, key: String, default: Float64, b: PythonObject) raises -> Float64:
    var got = py_get(options, PythonObject(key), PythonObject(None))
    if got is None:
        return default
    return Float64(py=py_call(b.float, got))


def _percent(alpha: Float64) -> String:
    var pct = 100.0 * (1.0 - alpha)
    var whole = Int(pct + 0.5)
    if abs(pct - Float64(whole)) < 1.0e-9:
        return String(whole) + "%"
    return String(pct) + "%"




def _addr(values: List[Float64]) -> Int:
    return Int(values.unsafe_ptr())


struct CoxFitJob(Movable):
    """An admitted CoxPHFitter fit (UNPACK done): the request's inputs and everything they point into, kept alive
    until the job is dropped; the image of the call; the values PACK reads."""
    var mods: NativeModules
    var model: PythonObject
    var alpha: Float64
    var robust: Bool
    var has_cluster: Bool
    var has_strata: Bool
    var k: Int
    var n: Int
    var p: Int
    var strata_classes: PythonObject
    var codes_array: PythonObject
    var cluster_array: PythonObject
    var timeline: PythonObject
    var image: PythonObject
    var xm: _Mat
    var dur: _Vec
    var ev: _Vec
    var wt: _Vec
    var ent: _Vec
    var ones: List[Float64]
    var dummy_codes: List[Int32]
    var dummy_entry: List[Float64]
    var beta0: List[Float64]
    var pen: List[Float64]
    var req: CoxFitRequest

    def __init__(out self, var mods: NativeModules, model: PythonObject, alpha: Float64, robust: Bool,
                 has_cluster: Bool, has_strata: Bool, k: Int, n: Int, p: Int, strata_classes: PythonObject,
                 codes_array: PythonObject, cluster_array: PythonObject, timeline: PythonObject, image: PythonObject,
                 var xm: _Mat, var dur: _Vec, var ev: _Vec, var wt: _Vec, var ent: _Vec, var ones: List[Float64],
                 var dummy_codes: List[Int32], var dummy_entry: List[Float64], var beta0: List[Float64],
                 var pen: List[Float64], req: CoxFitRequest):
        self.mods = mods^
        self.model = model
        self.alpha = alpha
        self.robust = robust
        self.has_cluster = has_cluster
        self.has_strata = has_strata
        self.k = k
        self.n = n
        self.p = p
        self.strata_classes = strata_classes
        self.codes_array = codes_array
        self.cluster_array = cluster_array
        self.timeline = timeline
        self.image = image
        self.xm = xm^
        self.dur = dur^
        self.ev = ev^
        self.wt = wt^
        self.ent = ent^
        self.ones = ones^
        self.dummy_codes = dummy_codes^
        self.dummy_entry = dummy_entry^
        self.beta0 = beta0^
        self.pen = pen^
        self.req = req.copy()


def cox_fit_admit(args: PythonObject, context: PythonObject) raises -> CoxFitJob:
    """UNPACK of CoxPHFitter.fit: args = (model, X, durations, event_observed, strata, weights, cluster, robust,
    initial_point, timeline, entry, fit_options, show_progress, batch_mode); every constructor field and argument,
    once, before any work, and the request's inputs. The addresses in the request point into the job's own fields
    (List heap buffers and admitted arrays, which a move does not relocate)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("CoxPHFitter")
    var model = args[0]
    var device = surv_device(family_raw_get(model, "device"), "mojolearn.CoxPHFitter", _COX_HAS_GPU, context, b)
    var alpha = _alpha(family_raw_get(model, "alpha"), who, b)
    var ties_word = _text(family_raw_get(model, "ties"), b)
    var ties = COX_EFRON
    if ties_word == "breslow":
        ties = COX_BRESLOW
    elif ties_word != "efron":
        raise Error("ValueError: CoxPHFitter: ties must be 'efron' or 'breslow'")
    var method = _text(family_raw_get(model, "baseline_estimation_method"), b)
    if method != "breslow":
        raise Error("ValueError: CoxPHFitter: baseline_estimation_method must be 'breslow' (the spline and piecewise "
                    + "baselines are not available)")
    if (family_raw_get(model, "n_baseline_knots") is not None or family_raw_get(model, "knots") is not None
            or family_raw_get(model, "breakpoints") is not None):
        raise Error("ValueError: CoxPHFitter: n_baseline_knots, knots and breakpoints belong to the spline and "
                    + "piecewise baselines, which are not available; leave them None")
    # strata: one mechanism, two spellings (the constructor's or fit's); both given is refused
    var ctor_strata = family_raw_get(model, "strata")
    if ctor_strata is not None and args[4] is not None:
        raise Error("ValueError: CoxPHFitter: strata was given to the constructor and to fit; give it once")
    var strata_src = args[4] if args[4] is not None else ctor_strata
    var l1 = Float64(py=py_call(b.float, family_raw_get(model, "l1_ratio")))
    if not (l1 >= 0.0 and l1 <= 1.0):
        raise Error("ValueError: CoxPHFitter: l1_ratio must be in [0, 1]")
    var xm = _mat(args[1], who, "X", context)
    var n = xm.rows
    var p = xm.cols
    if p < 1:
        raise Error("ValueError: CoxPHFitter: X must hold at least one covariate (column)")
    if n < 2:
        raise Error("ValueError: CoxPHFitter: X must hold at least two subjects")
    var dur = _vec(args[2], who, "durations", context)
    if dur.n != n:
        raise Error("ValueError: CoxPHFitter: durations has " + String(dur.n) + " values for " + String(n) + " rows")
    var ev = _events(args[3], n, who, "event_observed", context)
    if ev.address != 0:
        _flags01(ev, who, "event_observed")
    var wt = _weights(args[5], n, who, "weights", context)
    var has_strata = strata_src is not None
    var strata_classes = PythonObject(None)
    var codes_array = PythonObject(None)
    var k = 1
    var dummy_codes = List[Int32](length=1, fill=Int32(0))
    var codes_addr = Int(dummy_codes.unsafe_ptr())
    if has_strata:
        var labels = classical_encode_labels(strata_src, context)
        if labels.n != n:
            raise Error("ValueError: CoxPHFitter: strata has " + String(labels.n) + " labels for " + String(n)
                        + " rows")
        strata_classes = labels.classes
        codes_array = labels.codes
        k = Int(py=py_call(b.len, strata_classes))
        codes_addr = Int(py=classical_address(codes_array))
    var has_cluster = args[6] is not None
    var cluster_array = PythonObject(None)
    var n_clusters = 0
    var cluster_addr = Int(dummy_codes.unsafe_ptr())
    if has_cluster:
        var labels = classical_encode_labels(args[6], context)
        if labels.n != n:
            raise Error("ValueError: CoxPHFitter: cluster has " + String(labels.n) + " labels for " + String(n)
                        + " rows")
        cluster_array = labels.codes
        n_clusters = Int(py=py_call(b.len, labels.classes))
        cluster_addr = Int(py=classical_address(cluster_array))
    var robust = Bool(py=py_call(b.bool, args[7]))
    var beta0 = List[Float64](length=p, fill=0.0)
    if args[8] is not None:
        var start = _vec(args[8], who, "initial_point", context)
        if start.n != p:
            raise Error("ValueError: CoxPHFitter: initial_point has " + String(start.n) + " values for " + String(p)
                        + " covariates")
        for j in range(p):  # small-loop(p: coefficients)
            beta0[j] = start.ptr()[j]
    var timeline = PythonObject(None)
    if args[9] is not None:
        var given = _vec(args[9], who, "timeline", context)
        if given.n < 1:
            raise Error("ValueError: CoxPHFitter: timeline must hold at least one time")
        var tl = km_sorted(given.ptr(), given.n)
        timeline = _f64_out(tl, Python.tuple(given.n), mods.module("array"), context)
    # entry (lifelines' entry_col, left truncation): a subject is at risk on (entry, duration]
    var has_entry = args[10] is not None
    var ent = _Vec(PythonObject(None), 0, 0, False)
    var dummy_entry = List[Float64](length=1, fill=0.0)
    var entry_addr = Int(dummy_entry.unsafe_ptr())
    if has_entry:
        ent = _vec(args[10], who, "entry", context)
        if ent.n != n:
            raise Error("ValueError: CoxPHFitter: entry has " + String(ent.n) + " values for " + String(n) + " rows")
        if any_at_or_after(ent.ptr(), dur.ptr(), n):
            raise Error("ValueError: CoxPHFitter: every entry time must be before its duration (a subject is at "
                        + "risk on (entry, duration])")
        entry_addr = ent.address
    var options = args[11]
    var step_size = 0.95
    var precision = 1.0e-7
    var r_precision = 1.0e-9
    var max_steps = 500
    if options is not None:
        if py_type(options) is not b.dict:
            raise Error("TypeError: CoxPHFitter: fit_options must be a dict")
        var keys = py_call(b.list, options)
        for q in range(Int(py=py_call(b.len, keys))):  # small-loop(the caller's fit_options keys)
            var key = _text(keys[q], b)
            if key != "step_size" and key != "precision" and key != "r_precision" and key != "max_steps":
                raise Error("ValueError: CoxPHFitter: fit_options accepts step_size, precision, r_precision and "
                            + "max_steps")
        step_size = _option(options, "step_size", 0.95, b)
        precision = _option(options, "precision", 1.0e-7, b)
        r_precision = _option(options, "r_precision", 1.0e-9, b)
        max_steps = Int(_option(options, "max_steps", 500.0, b))
        if not (step_size > 0.0 and precision > 0.0 and r_precision > 0.0 and max_steps >= 1):
            raise Error("ValueError: CoxPHFitter: fit_options values must be positive")
    if Bool(py=py_call(b.bool, args[12])):
        raise Error("ValueError: CoxPHFitter: show_progress=True is not available (the native fit prints nothing); "
                    + "read iterations_ and converged_ after the fit")
    # batch_mode selects lifelines' vectorized or row loop; one native method serves both (documented as fixed)
    if args[13] is not None and py_type(args[13]) is not b.bool:
        raise Error("TypeError: CoxPHFitter: batch_mode must be None, True or False")
    var pen = _penalties(family_raw_get(model, "penalizer"), p, b, context)
    var image = surv_image(device, context, "mojolearn.CoxPHFitter", b)
    var ones = _ones(n if (ev.address == 0 or wt.address == 0) else 0)
    # the request's inputs (its output addresses are set per RUN, `cox_fit_run`)
    var req = CoxFitRequest()
    req.n = n
    req.p = p
    req.k = k
    req.has_strata = has_strata
    req.ties = ties
    req.x = xm.address
    req.t = dur.address
    req.e = ev.address if ev.address != 0 else Int(ones.unsafe_ptr())
    req.w = wt.address if wt.address != 0 else Int(ones.unsafe_ptr())
    req.codes = codes_addr
    req.has_cluster = has_cluster
    req.cluster = cluster_addr
    req.n_clusters = n_clusters
    req.robust = robust
    req.has_entry = has_entry
    req.entry = entry_addr
    req.beta0 = _addr(beta0)
    req.pen = _addr(pen)
    req.l1_ratio = l1
    req.step_size = step_size
    req.precision = precision
    req.r_precision = r_precision
    req.max_steps = max_steps
    return CoxFitJob(mods^, model, alpha, robust, has_cluster, has_strata, k, n, p, strata_classes, codes_array,
                     cluster_array, timeline, image, xm^, dur^, ev^, wt^, ent^, ones^, dummy_codes^, dummy_entry^,
                     beta0^, pen^, req)


struct CoxFitOut(Movable):
    """The buffers one RUN writes (the baseline's at most n unique durations x k strata); fresh per RUN, as the
    single-call door allocated them."""
    var out_mean: List[Float64]
    var out_std: List[Float64]
    var out_beta: List[Float64]
    var out_grad: List[Float64]
    var out_hess: List[Float64]
    var out_variance: List[Float64]
    var out_times: List[Float64]
    var out_hazard: List[Float64]
    var out_cumulative: List[Float64]
    var out_survival: List[Float64]
    var out_scalars: List[Float64]

    def __init__(out self, n: Int, p: Int, k: Int):
        self.out_mean = List[Float64](length=p, fill=0.0)
        self.out_std = List[Float64](length=p, fill=0.0)
        self.out_beta = List[Float64](length=p, fill=0.0)
        self.out_grad = List[Float64](length=p, fill=0.0)
        self.out_hess = List[Float64](length=p * p, fill=0.0)
        self.out_variance = List[Float64](length=p * p, fill=0.0)
        self.out_times = List[Float64](unsafe_uninit_length=n)
        self.out_hazard = List[Float64](unsafe_uninit_length=n * k)
        self.out_cumulative = List[Float64](unsafe_uninit_length=n * k)
        self.out_survival = List[Float64](unsafe_uninit_length=n * k)
        self.out_scalars = List[Float64](length=COX_OUT_WORDS, fill=0.0)


def cox_fit_run(mut job: CoxFitJob, events: Int) raises -> CoxFitOut:
    """RUN of the admitted fit (survival/run.mojo through `surv_run`, on the admitted column) into fresh output
    buffers. `events` 0: the admitted events (or ones); else the address of n float64 0/1 words the caller keeps alive
    through the call (CauseSpecificCoxFitter's indicator of one cause, lane typed-core-L9 wave 6)."""
    var o = CoxFitOut(job.n, job.p, job.k)
    if events != 0:
        job.req.e = events
    job.req.out_mean = _addr(o.out_mean)
    job.req.out_std = _addr(o.out_std)
    job.req.out_beta = _addr(o.out_beta)
    job.req.out_grad = _addr(o.out_grad)
    job.req.out_hess = _addr(o.out_hess)
    job.req.out_variance = _addr(o.out_variance)
    job.req.out_times = _addr(o.out_times)
    job.req.out_hazard = _addr(o.out_hazard)
    job.req.out_cumulative = _addr(o.out_cumulative)
    job.req.out_survival = _addr(o.out_survival)
    job.req.out_scalars = _addr(o.out_scalars)
    var words = job.req.write()
    # RUN
    surv_run(job.image, words)
    _ = words^
    job.mods.released()
    return o^


def survival_cox_fit(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """CoxPHFitter.fit: args = (model, X, durations, event_observed, strata, weights, cluster, robust,
    initial_point, timeline, entry, fit_options, show_progress, batch_mode). UNPACK (`cox_fit_admit`), RUN
    (`cox_fit_run`), PACK (`cox_fit_pack`), in that order, as one function did before (lane typed-core-L9 wave 6
    split it so CauseSpecificCoxFitter admits once and runs per cause)."""
    var job = cox_fit_admit(args, context)
    var model = job.model
    var o = cox_fit_run(job, 0)
    _ = cox_fit_pack(job, model, o.out_mean, o.out_std, o.out_beta, o.out_grad, o.out_hess, o.out_variance,
                     o.out_times, o.out_hazard, o.out_cumulative, o.out_survival, o.out_scalars, context)
    _ = job^
    _ = o^
    return model


def cox_fit_pack(mut job: CoxFitJob, model: PythonObject, out_mean: List[Float64], out_std: List[Float64],
                 out_beta: List[Float64], out_grad: List[Float64], out_hess: List[Float64],
                 out_variance: List[Float64], out_times: List[Float64], out_hazard: List[Float64],
                 out_cumulative: List[Float64], out_survival: List[Float64], out_scalars: List[Float64],
                 context: PythonObject) raises -> CoxSummary:
    """PACK of one RUN onto `model` (CoxPHFitter's fitted attributes, the old door's order); returns the summary
    (params_ and standard_errors_ among it) for a caller that composes fits."""
    var p = job.p
    var k = job.k
    var n = job.n
    var alpha = job.alpha
    var robust = job.robust
    var has_cluster = job.has_cluster
    var has_strata = job.has_strata
    var timeline = job.timeline
    var strata_classes = job.strata_classes
    # PACK
    var am = job.mods.module("array")
    # the per-coefficient statistics: survival/cox_door_run.mojo `cox_fit_summary` (moved there unchanged, lane
    # typed-core-L9 wave 6)
    var s = cox_fit_summary(out_beta, out_std, out_variance, p, alpha)
    var shape_p = Python.tuple(p)
    py_setattr(model, "params_", _f64_out(s.params, shape_p, am, context))
    py_setattr(model, "hazard_ratios_", _f64_out(s.hr, shape_p, am, context))
    py_setattr(model, "standard_errors_", _f64_out(s.se, shape_p, am, context))
    if robust or has_cluster:
        # the naive variance in the covariates' units: survival/cox_door_run.mojo `cox_naive_variance_units`
        var naive = cox_naive_variance_units(out_hess, out_std, p)
        py_setattr(model, "variance_matrix_", _f64_out(naive, Python.tuple(p, p), am, context))
    else:
        py_setattr(model, "variance_matrix_", _f64_out(out_variance, Python.tuple(p, p), am, context))
    py_setattr(model, "confidence_intervals_", _f64_out(s.ci, Python.tuple(p, 2), am, context))
    var summary = Python.dict()
    var pct = _percent(alpha)
    py_setitem(summary, PythonObject("coef"), _f64_out(s.params, shape_p, am, context))
    py_setitem(summary, PythonObject("exp(coef)"), _f64_out(s.hr, shape_p, am, context))
    py_setitem(summary, PythonObject("se(coef)"), _f64_out(s.se, shape_p, am, context))
    py_setitem(summary, PythonObject("coef lower " + pct), _f64_out(s.lo, shape_p, am, context))
    py_setitem(summary, PythonObject("coef upper " + pct), _f64_out(s.hi, shape_p, am, context))
    py_setitem(summary, PythonObject("exp(coef) lower " + pct), _f64_out(s.elo, shape_p, am, context))
    py_setitem(summary, PythonObject("exp(coef) upper " + pct), _f64_out(s.ehi, shape_p, am, context))
    py_setitem(summary, PythonObject("cmp to"), _f64_out(s.zero, shape_p, am, context))
    py_setitem(summary, PythonObject("z"), _f64_out(s.z, shape_p, am, context))
    py_setitem(summary, PythonObject("p"), _f64_out(s.pv, shape_p, am, context))
    py_setitem(summary, PythonObject("-log2(p)"), _f64_out(s.nlp, shape_p, am, context))
    py_setattr(model, "summary", summary)
    var u_count = Int(out_scalars[COX_OUT_TIMES])
    var shape_b = Python.tuple(u_count, k) if has_strata else Python.tuple(u_count)
    py_setattr(model, "baseline_timeline_", _f64_out_n(_addr(out_times), u_count, Python.tuple(u_count), am, context))
    py_setattr(model, "baseline_hazard_", _f64_out_n(_addr(out_hazard), u_count * k, shape_b, am, context))
    py_setattr(model, "baseline_cumulative_hazard_", _f64_out_n(_addr(out_cumulative), u_count * k, shape_b, am,
                                                                context))
    py_setattr(model, "baseline_survival_", _f64_out_n(_addr(out_survival), u_count * k, shape_b, am, context))
    if timeline is None:
        timeline = _f64_out_n(_addr(out_times), u_count, Python.tuple(u_count), am, context)
    py_setattr(model, "timeline_", timeline)
    py_setattr(model, "strata_", strata_classes)
    py_setattr(model, "norm_mean_", _f64_out(out_mean, shape_p, am, context))
    py_setattr(model, "norm_std_", _f64_out(out_std, shape_p, am, context))
    py_setattr(model, "score_", _f64_out(out_grad, shape_p, am, context))
    var ll = out_scalars[COX_OUT_LOGLIK]
    py_setattr(model, "log_likelihood_", PythonObject(ll))
    py_setattr(model, "log_likelihood_null_", PythonObject(out_scalars[COX_OUT_LL_NULL]))
    py_setattr(model, "AIC_partial_", PythonObject(cox_aic_partial(ll, p)))
    py_setattr(model, "concordance_index_", PythonObject(out_scalars[COX_OUT_CINDEX]))
    py_setattr(model, "iterations_", PythonObject(Int(out_scalars[COX_OUT_ITERATIONS])))
    py_setattr(model, "converged_", PythonObject(out_scalars[COX_OUT_CONVERGED] != 0.0))
    py_setattr(model, "alpha_", PythonObject(alpha))
    py_setattr(model, "robust_", PythonObject(robust or has_cluster))
    py_setattr(model, "n_samples_", PythonObject(n))
    py_setattr(model, "n_features_in_", PythonObject(p))
    py_setattr(model, "n_events_", PythonObject(Int(out_scalars[COX_OUT_EVENTS] + 0.5)))
    _ = len(out_times)
    _ = len(out_hazard)
    _ = len(out_cumulative)
    _ = len(out_survival)
    return s^


def _strata_codes(model: PythonObject, word: PythonObject, m: Int, context: PythonObject,
                  b: PythonObject) raises -> List[Int32]:
    """The fitted stratum of every row to predict: 0 without strata; the given labels mapped to `strata_`."""
    var out = List[Int32](length=m, fill=Int32(0))
    var fitted = family_raw_get(model, "strata_")
    if fitted is None:
        if word is not None:
            raise Error("ValueError: CoxPHFitter: the model was fitted without strata; leave strata None")
        return out^
    if word is None:
        raise Error("ValueError: CoxPHFitter: the model was fitted with strata; pass the stratum of every row")
    var labels = classical_encode_labels(word, context)
    if labels.n != m:
        raise Error("ValueError: CoxPHFitter: strata has " + String(labels.n) + " labels for " + String(m) + " rows")
    var classes = labels.classes
    var kk = Int(py=py_call(b.len, classes))
    var mapped = List[Int32](length=kk, fill=Int32(0))
    var fitted_index = py_attr(fitted, "index")  # lane loop-calls: resolved once before the loop (was one lookup per iteration)
    for c in range(kk):  # small-loop(the given stratum labels: one lookup each among the fitted ones)
        if not py_contains(fitted, classes[c]):
            raise Error("ValueError: CoxPHFitter: stratum " + String(py_call(b.repr, classes[c]))
                        + " was not seen in fit")
        mapped[c] = Int32(Int(py=py_call(fitted_index, classes[c])))
    # every row's code to the fitted stratum: survival/cox_door_run.mojo `cox_remap_strata` (moved there unchanged,
    # lane typed-core-L9 wave 6)
    cox_remap_strata(Int(py=classical_address(labels.codes)), Int(mapped.unsafe_ptr()), Int(out.unsafe_ptr()), m)
    _ = len(mapped)
    _ = labels^
    return out^


def survival_cox_predict(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """A fitted CoxPHFitter read: args = (model, X, kind, times_or_p, strata, result). The kinds are COX_*; X is
    unused by COX_LR_TEST, which fills `result` (a StatisticalResult)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("CoxPHFitter")
    var model = args[0]
    var params_word = family_raw_get_or(model, "params_", PythonObject(None))
    if params_word is None:
        raise Error("ValueError: This CoxPHFitter instance is not fitted yet. Call 'fit' first.")
    var kind = Int(py=py_call(b.int, args[2]))
    if kind == COX_LR_TEST:
        var result = args[5]
        var ll = Float64(py=family_raw_get(model, "log_likelihood_"))
        var ll0 = Float64(py=family_raw_get(model, "log_likelihood_null_"))
        var dof = Int(py=family_raw_get(model, "n_features_in_"))
        var lr = cox_lr_test(ll, ll0, dof)  # survival/cox_door_run.mojo (moved unchanged, lane typed-core-L9 wave 6)
        py_setattr(result, "test_statistic", PythonObject(lr[0]))
        py_setattr(result, "p_value", PythonObject(lr[1]))
        py_setattr(result, "degrees_of_freedom", PythonObject(dof))
        py_setattr(result, "test_name", PythonObject("log-likelihood ratio test"))
        py_setattr(result, "null_distribution", PythonObject("chi squared"))
        return result
    if kind < COX_PARTIAL_HAZARD or kind > COX_EXPECTATION:
        raise Error("RuntimeError: unknown CoxPHFitter read " + String(kind))
    var device = surv_device(family_raw_get(model, "device"), "mojolearn.CoxPHFitter", _COX_HAS_GPU, context, b)
    var params = _vec(params_word, who, "params_", context)
    var mean = _vec(family_raw_get(model, "norm_mean_"), who, "norm_mean_", context)
    var p = params.n
    var xm = _mat(args[1], who, "X", context)
    var m = xm.rows
    if xm.cols != p:
        raise Error("ValueError: CoxPHFitter: X has " + String(xm.cols) + " columns; the model was fitted with "
                    + String(p))
    var strata = _strata_codes(model, args[4], m, context, b)
    var has_strata = family_raw_get(model, "strata_") is not None
    var cum = classical_input(family_raw_get(model, "baseline_cumulative_hazard_"), context, "baseline")
    var cum64 = admit_family_f64(cum, "baseline", context)
    var k = Int(py=cum64.shape[1]) if has_strata else 1
    var base_t = _vec(family_raw_get(model, "baseline_timeline_"), who, "baseline_timeline_", context)
    var times = _Vec(PythonObject(None), 0, 0, False)
    var q = 0.5
    if kind == COX_PERCENTILE:
        q = Float64(py=py_call(b.float, args[3]))
        if not (q >= 0.0 and q <= 1.0):
            raise Error("ValueError: CoxPHFitter: p must be in [0, 1]")
    if (kind == COX_CUMULATIVE_HAZARD or kind == COX_SURVIVAL_FUNCTION) and args[3] is not None:
        times = _vec(args[3], who, "times", context, True)
    else:
        times = _vec(family_raw_get(model, "timeline_"), who, "timeline_", context)
    var nt = times.n
    var width = nt if (kind == COX_CUMULATIVE_HAZARD or kind == COX_SURVIVAL_FUNCTION) else 1
    var image = surv_image(device, context, "mojolearn.CoxPHFitter", b)
    # every word is written by the RUN (survival/cox.mojo `cox_predict_body`: each row's m x width or m words), so the
    # scratch is not zero-filled first (perf-audit-12: one pass over m x nt words per call less)
    var out_values = List[Float64](unsafe_uninit_length=m * width)
    var req = CoxPredictRequest()
    req.m = m
    req.p = p
    req.kind = kind
    req.q = q
    req.x = xm.address
    req.params = params.address
    req.mean = mean.address
    req.times = times.address
    req.nt = nt
    req.base_t = base_t.address
    req.nb = base_t.n
    req.strata = Int(strata.unsafe_ptr())
    req.k = k
    req.cumulative = Int(py=classical_address(cum64))
    req.out = _addr(out_values)
    req.width = width
    var words = req.write()
    surv_run(image, words)
    _ = words^
    _ = xm^
    _ = params^
    _ = mean^
    _ = base_t^
    _ = cum64
    _ = len(strata)
    mods.released()
    var am = mods.module("array")
    if kind == COX_CUMULATIVE_HAZARD or kind == COX_SURVIVAL_FUNCTION:
        _ = times^
        return _f64_out(out_values, Python.tuple(width, m), am, context)
    _ = times^
    return _f64_out(out_values, Python.tuple(m), am, context)


def survival_cox_call(op: Int, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """SURV_OP_COX_FIT (4) or SURV_OP_COX_PREDICT (5)."""
    if op == 4:
        return survival_cox_fit(args, context)
    return survival_cox_predict(args, context)
