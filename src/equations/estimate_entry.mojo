# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TYPED ENTRY OF the estimation, the identifiability and the design of a compiled system by its names: the table "mojolearn.integrate.estimate.v1"
(core/schema/functions/integrate_estimate.json), one entry on every column.

  0 system_fit   1 system_fit_vjp   2 system_identifiability   3 system_design

Each is a method of EquationModel in the form every language calls. What a call lowers to is equations/estimate.mojo's note; the names become places once, in
equations/named.mojo, before any of it begins.

THE REQUEST: array k its address (A_*), its rank at int 9 k and its extents from 9 k + 1 on; a list of texts its address, its length and its count; a setting
an int (I_*) or a float (F_*). Once per call; no state."""
from core.device_lent import lent_home
from core.device_write import on_device
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_count, f5_field, f5_fill, f5_floats, f5_ints, f5_lent, f5_mint, f5_rank_shape, f5_text_field
from core.member_dtypes import MEMBER_F64, MEMBER_U8
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_store import ResultArray
from equations.compiled import FORM_ODE, Model, PART_PROJECTION, model_read, single_of
from equations.equations_entry import _doubles, _listed, _singles, _wholes, _words
from equations.estimate import (
    Design, Examined, Fitted, Settings, Slopes, Surety, Told, Trial, design_informed, design_selected, deviation_of, directions_said, fit_pulled,
)
from equations.named import Chosen, Observed, Places

comptime ES_FN_ABI = "mojolearn.integrate.estimate.v1"
comptime ES_FN_FIT = 0
comptime ES_FN_FIT_VJP = 1
comptime ES_FN_IDENTIFIABILITY = 2
comptime ES_FN_DESIGN = 3
comptime ES_FN_OPERATION_COUNT = 4
comptime ES_FN_OPERATIONS = "0 system_fit -;1 system_fit_vjp -;2 system_identifiability -;3 system_design -"
comptime ES_FN_ADDRESSES = 15
comptime ES_FN_INTS = 133
comptime ES_FN_FLOATS = 7

# ---- the arrays
comptime A_MODEL = 0
comptime A_T = 1
comptime A_Y = 2
comptime A_SIGMA = 3
comptime A_START = 4        # the fit's start; where a fit ended, for the others
comptime A_LOWER = 5
comptime A_UPPER = 6
comptime A_FIXED = 7
comptime A_GRAD = 8
comptime A_PRIOR = 9
comptime A_SAMPLES = 10
comptime A_LOG_WEIGHTS = 11
# ---- the lists of texts
comptime T_FREE = 12
comptime T_FIXED = 13
comptime T_OBSERVED = 14
# ---- the ints behind the arrays' 9 each
comptime I_FREE = 108
comptime I_FREE_COUNT = 109
comptime I_FIXED = 110
comptime I_FIXED_COUNT = 111
comptime I_OBSERVED = 112
comptime I_OBSERVED_COUNT = 113
comptime I_METHOD = 114
comptime I_ESTIMATOR = 115   # 0: as the system's form asks, 1 multiple_shooting, 2 least_squares
comptime I_SEGMENTS = 116
comptime I_MOST = 117
comptime I_ABSOLUTE = 118
comptime I_IDENTIFIABILITY = 119
comptime I_NUM = 120
comptime I_PROFILE = 121
comptime I_K = 122
comptime I_CRITERION = 123
comptime I_APART = 124
comptime I_REPLACE = 125
comptime I_MAXITER = 126
comptime I_DRAWS = 127
comptime I_SEED = 128
comptime I_SEED_GIVEN = 129
comptime I_REACH_NONE = 130
comptime I_Y_DTYPE = 131     # system_fit's: whether y and sigma were lent on the device
comptime I_SIGMA_DTYPE = 132
# ---- the floats
comptime F_T0 = 0
comptime F_RTOL = 1
comptime F_ATOL = 2
comptime F_CONF = 3
comptime F_RANK = 4
comptime F_REACH = 5

comptime _INFORMATION = 3    # the criterion that asks samples


def _dims(q: F5IntPtr, k: Int) raises -> List[Int]:
    return f5_rank_shape(q, 9 * k, 9 * k + 1)


def _given[D: DType](a: F5IntPtr, q: F5IntPtr, k: Int) raises -> List[Scalar[D]]:
    """The numbers of array k; none for one that is not given."""
    if a[unsafe_offset=k] == 0:
        return List[Scalar[D]]()
    return f5_lent[D](a[unsafe_offset=k], f5_count(_dims(q, k)))


def _observations(a: F5IntPtr, q: F5IntPtr, rows: Int, stay: Bool) raises -> Told:
    """y and sigma. Those lent on the device stay there where the estimator reads them so (`stay`), sigma where it has a number an observation; else they come
    home, counted."""
    var told = Told()
    if a[unsafe_offset=A_Y] != 0:
        told.y_dims = _dims(q, A_Y)
        if not on_device(q[unsafe_offset=I_Y_DTYPE]):
            told.y = _given[DType.float32](a, q, A_Y)
        elif stay:
            told.y_at = a[unsafe_offset=A_Y]
        else:
            told.y = lent_home[DType.float32](a[unsafe_offset=A_Y], f5_count(told.y_dims))
    if a[unsafe_offset=A_SIGMA] != 0:
        told.sigma_dims = _dims(q, A_SIGMA)
        if not on_device(q[unsafe_offset=I_SIGMA_DTYPE]):
            told.sigma = _given[DType.float32](a, q, A_SIGMA)
        elif stay and (len(told.sigma_dims) == 2 or (len(told.sigma_dims) == 1 and rows == 1)):
            told.sigma_at = a[unsafe_offset=A_SIGMA]
        else:
            told.sigma = lent_home[DType.float32](a[unsafe_offset=A_SIGMA], f5_count(told.sigma_dims))
    return told^


def _table(name: String, values: List[Float64], rows: Int, cols: Int) raises -> ResultArray:
    var shape: List[Int] = [rows, cols]
    var field = f5_field(name, MEMBER_F64, shape, False)
    f5_fill(field, values)
    return field^


def _number(name: String, value: Float64) raises -> ResultArray:
    var field = f5_field(name, MEMBER_F64, List[Int](), False)
    var one: List[Float64] = [value]
    f5_fill(field, one)
    return field^


def _settings(q: F5IntPtr, f: F5FloatPtr, where: String) raises -> Settings:
    var methods: List[String] = ["", "RK45", "RK23", "DOP853", "Radau", "BDF", "LSODA"]
    var s = Settings(methods[q[unsafe_offset=I_METHOD]].copy(), f[unsafe_offset=F_RTOL], f[unsafe_offset=F_ATOL])
    s.segments = q[unsafe_offset=I_SEGMENTS]
    s.most = q[unsafe_offset=I_MOST]
    s.absolute = q[unsafe_offset=I_ABSOLUTE] != 0
    s.rank_tol = f[unsafe_offset=F_RANK]
    return s^


def _judging(mut s: Settings, q: F5IntPtr, f: F5FloatPtr, where: String) raises:
    """The settings of a judgment, which a fit and an identifiability have and the other two functions do not."""
    s.num = q[unsafe_offset=I_NUM]
    s.conf_level = f[unsafe_offset=F_CONF]
    if q[unsafe_offset=I_REACH_NONE] == 0:
        s.reach = f[unsafe_offset=F_REACH]
        if not (s.reach > 0.0):
            raise Error("ValueError: " + where + ": reach must be above 0, or None")


struct _Asked(Movable):
    """What every function here is told of: the model, its free numbers, what is observed, and the observations."""

    var m: Model
    var c: Chosen
    var o: Observed
    var t: Trial
    var s: Settings

    def __init__(out self, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, home: Bool, fitted: Bool, where: String) raises:
        """`home`: y and sigma are read on the host; else where they lie, for a system that integrate.multiple_shooting fits. `fitted`: the array of the
        start holds a fit's values."""
        self.m = model_read(_words(a, q, A_MODEL), where)
        self.s = _settings(q, f, where)
        var places = Places(self.m, where)
        var free = _listed(a, q, T_FREE, I_FREE, I_FREE_COUNT)
        var fixed = _listed(a, q, T_FIXED, I_FIXED, I_FIXED_COUNT)
        var observed = _listed(a, q, T_OBSERVED, I_OBSERVED, I_OBSERVED_COUNT)
        self.c = Chosen(self.m, places, free, fixed, _given[DType.float64](a, q, A_FIXED), where)
        self.c.some(where)
        self.c.sides_read(self.m, _given[DType.float64](a, q, A_START), fitted, _given[DType.float64](a, q, A_LOWER), _given[DType.float64](a, q, A_UPPER),
                          where)
        self.o = Observed(self.m, places, observed, where)
        var stay = not home and self.m.form == FORM_ODE and self.m.which(PART_PROJECTION) < 0  # (`Trial.shoots`)
        var told = _observations(a, q, len(self.o.roots), stay)
        self.t = Trial(self.m, self.c, self.o, _given[DType.float64](a, q, A_T), f[unsafe_offset=F_T0], told, where)


def _told(mut fields: List[ResultArray], k: _Asked, values: List[Float64], slopes: Slopes, mut surety: Surety, profile: Bool) raises:
    """Whether the observations determine the free numbers at `values`, by name."""
    surety.combined(slopes, k.t.free, values, k.s)
    var free = k.t.free
    fields.append(f5_text_field("unseen", directions_said(surety, k.c.names, False), 1))
    fields.append(f5_text_field("seen", directions_said(surety, k.c.names, True), 1))
    fields.append(_wholes("rank", [surety.rank], 0))
    fields.append(_doubles("singular_values", surety.singular_values))
    fields.append(_table("directions", surety.directions, free, free))
    fields.append(_doubles("null_share", surety.null_share))
    if not profile:
        fields.append(_doubles("conf_low", surety.conf_low))
        fields.append(_doubles("conf_high", surety.conf_high))
        return
    var found = Examined(k.t, k.c, k.s, values)
    var partners = List[String](capacity=free)
    for j in range(free):  # small-loop(the free numbers)
        partners.append(k.c.names[found.partner[j]].copy() if found.partner[j] >= 0 else String(""))
    fields.append(_doubles("conf_low", found.conf_low))
    fields.append(_doubles("conf_high", found.conf_high))
    fields.append(f5_text_field("verdict", found.verdict, 1))
    fields.append(f5_text_field("reason", found.reason, 1))
    fields.append(f5_text_field("partner", partners, 1))
    fields.append(_doubles("partner_correlation", found.correlation))


def _named(mut fields: List[ResultArray], k: _Asked) raises:
    """The free numbers' names and their declared units."""
    var units = List[String](capacity=k.t.free)
    for j in range(k.t.free):  # small-loop(the free numbers)
        units.append(k.m.units[k.c.free[j]].copy())
    fields.append(f5_text_field("names", k.c.names, 1))
    fields.append(f5_text_field("units", units, 1))


def _opened(k: _Asked) raises -> List[ResultArray]:
    """The free numbers of a call that fits none: their values, their names and their units."""
    var fields = List[ResultArray]()
    fields.append(_doubles("values", k.c.start))
    _named(fields, k)
    return fields^


def _shooting(t: Trial, estimator: Int, where: String) raises -> Bool:
    """Whether a fit is integrate.multiple_shooting's: as the call named (1 it, 2 optimize.least_squares), and 0 as the system allows."""
    if t.shoots():
        return estimator != 2
    if estimator == 1:
        var why = (String("this system keeps algebraic ones (its form is ") + String(t.form) + ")") if t.form != FORM_ODE else String(
            "this system is projected onto its constraints at the end of every step")
        raise Error("ValueError: " + where + ": estimator='multiple_shooting' integrates ordinary equations, and " + why + ": use 'least_squares', or None")
    return False


def _fit(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, where: String) raises -> List[ResultArray]:
    """system_fit."""
    if a[unsafe_offset=A_Y] == 0:
        raise Error("TypeError: " + where + ": y is required")
    var k = _Asked(a, q, f, q[unsafe_offset=I_ESTIMATOR] == 2 or q[unsafe_offset=I_IDENTIFIABILITY] != 0, False, where)
    _judging(k.s, q, f, where)
    var shooting = _shooting(k.t, q[unsafe_offset=I_ESTIMATOR], where)
    if not shooting and k.s.segments > 0:
        raise Error("ValueError: " + where + ": n_segments is multiple shooting's, and the estimator is 'least_squares'")
    var fitted = Fitted(k.t, k.c, k.o, k.s, shooting)
    var slopes = Slopes(k.t, k.c, k.o, k.s, fitted.values)
    var surety = Surety(slopes, List[Float64](), k.t.free, fitted.values, k.s, deviation_of(k.t, slopes, k.s))
    var fields = List[ResultArray]()  # (the first two are the numbers 0 and 1 that equations/rules_estimate.mojo reads)
    fields.append(_doubles("values", fitted.values))
    fields.append(_wholes("status", [fitted.status], 0))
    _named(fields, k)
    fields.append(_doubles("standard_errors", surety.standard_errors))
    fields.append(_table("covariance", surety.covariance, k.t.free, k.t.free))
    fields.append(_singles("y", slopes.seen, _dims(q, A_Y)))
    # the whole vectors a solver takes, in the SI's units
    var whole = k.c.whole(fitted.values)
    var y0 = List[Float32](capacity=k.t.n)
    var args = List[Float32]()
    var names = k.m.names()
    for e in range(len(whole)):  # small-loop(the numbers of a model)
        var one = single_of(whole[e], "the value of '" + names[e] + "' in the SI's unit", where)
        if e < k.t.n:
            y0.append(one)
        else:
            args.append(one)
    fields.append(_singles("args", args, [len(args)]))
    fields.append(_singles("y0", y0, [len(y0)]))
    fields.append(_number("cost", fitted.cost))
    fields.append(_wholes("nfev", [fitted.nfev], 0))
    var said: List[String] = [fitted.message.copy()]
    fields.append(f5_text_field("message", said, 0))
    var flag = f5_field("success", MEMBER_U8, List[Int](), False)
    var flags: List[UInt8] = [UInt8(1) if fitted.success else UInt8(0)]
    f5_fill(flag, flags)
    fields.append(flag^)
    var ran: List[String] = [String("multiple_shooting") if shooting else String("least_squares")]
    fields.append(f5_text_field("estimator", ran, 0))
    if q[unsafe_offset=I_IDENTIFIABILITY] != 0:
        _told(fields, k, fitted.values, slopes, surety, True)
    return fields^


def _fit_vjp(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, where: String) raises -> List[ResultArray]:
    """system_fit_vjp: `start` holds the fitted numbers in their declared units."""
    if a[unsafe_offset=A_Y] == 0 or a[unsafe_offset=A_GRAD] == 0 or a[unsafe_offset=A_START] == 0:
        raise Error("TypeError: " + where + ": y, values and grad are required")
    var k = _Asked(a, q, f, True, True, where)
    var shooting = _shooting(k.t, q[unsafe_offset=I_ESTIMATOR], where)
    var grad = _given[DType.float64](a, q, A_GRAD)
    if len(grad) != k.t.free:
        raise Error("ValueError: " + where + ": grad holds " + String(len(grad)) + " numbers, and " + String(k.t.free) + " were fitted")
    var y_bar = List[Float32]()
    var sigma_bar = List[Float32]()
    fit_pulled(k.t, k.c, k.o, k.s, shooting, k.c.start, grad, y_bar, sigma_bar)
    var fields = List[ResultArray]()
    fields.append(_singles("grad_y", y_bar, _dims(q, A_Y)))
    if len(sigma_bar) > 0:
        # back to the numbers sigma was given as: one, one a row, or one an observation
        var dims = _dims(q, A_SIGMA)
        var count = f5_count(dims)
        var times = len(sigma_bar) // k.t.rows
        var summed = List[Float32](length=count, fill=Float32(0))
        for e in range(len(sigma_bar)):  # admission: the observations
            var at = e if count == len(sigma_bar) else (0 if count == 1 else e // times)
            summed[at] += sigma_bar[e]
        fields.append(_singles("grad_sigma", summed, dims))
    return fields^


def _identifiability(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, where: String) raises -> List[ResultArray]:
    """system_identifiability."""
    if a[unsafe_offset=A_Y] == 0:
        raise Error("TypeError: " + where + ": y is required")
    var k = _Asked(a, q, f, True, False, where)
    _judging(k.s, q, f, where)
    k.s.maxiter = q[unsafe_offset=I_MAXITER]
    var slopes = Slopes(k.t, k.c, k.o, k.s, k.c.start)
    var surety = Surety(slopes, List[Float64](), k.t.free, k.c.start, k.s, deviation_of(k.t, slopes, k.s))
    var fields = _opened(k)
    fields.append(_doubles("standard_errors", surety.standard_errors))
    fields.append(_table("fisher", surety.fisher, k.t.free, k.t.free))
    _told(fields, k, k.c.start, slopes, surety, q[unsafe_offset=I_PROFILE] != 0)
    return fields^


def _design(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, where: String) raises -> List[ResultArray]:
    """system_design."""
    var k = _Asked(a, q, f, True, False, where)
    var free = k.t.free
    var apart = q[unsafe_offset=I_APART] != 0
    var replace = q[unsafe_offset=I_REPLACE] != 0
    var times = k.t.wide() - k.t.lead
    var candidates = times * k.t.rows if apart else times
    var count = q[unsafe_offset=I_K]
    if count < 1 or (count > candidates and not replace):
        raise Error("ValueError: " + where + ": k must be at least 1 and, without replace, at most the number of candidates, " + String(candidates)
                    + "; got " + String(count))
    var samples = _given[DType.float64](a, q, A_SAMPLES)
    var prior = _given[DType.float64](a, q, A_PRIOR)
    var which = q[unsafe_offset=I_CRITERION]
    var taken: Design
    var expected = List[Float64]()  # the standard errors that the set promises
    if which == _INFORMATION:
        if len(samples) == 0 or len(_dims(q, A_SAMPLES)) != 2 or _dims(q, A_SAMPLES)[1] != free:
            raise Error("ValueError: " + where + ": criterion='information_gain' takes samples of the free numbers from what is known of them, (samples, "
                        + String(free) + "), a column each in their order")
        if len(prior) > 0:
            raise Error("ValueError: " + where + ": prior is an information matrix, for 'D', 'A' and 'E'; with 'information_gain' samples say what is known")
        for e in range(len(samples)):  # admission: the samples
            samples[e] *= k.c.given[e % free]
        taken = design_informed(k.t, k.s, k.c.start, samples, count, apart, replace, q[unsafe_offset=I_DRAWS],
                                q[unsafe_offset=I_SEED] if q[unsafe_offset=I_SEED_GIVEN] != 0 else -1, _given[DType.float64](a, q, A_LOG_WEIGHTS))
    else:
        if len(samples) > 0 or a[unsafe_offset=A_LOG_WEIGHTS] != 0:
            raise Error("ValueError: " + where + ": samples and log_weights are for criterion='information_gain'")
        if len(prior) != 0 and len(prior) != free * free:
            raise Error("ValueError: " + where + ": prior is the information there is of the free numbers, (" + String(free) + ", " + String(free) + ")")
        var criteria: List[String] = ["D", "A", "E"]
        var slopes = Slopes(k.t, k.c, k.o, k.s, k.c.start)
        taken = design_selected(k.t, slopes, count, criteria[which], apart, replace, q[unsafe_offset=I_MAXITER], prior)
        if len(taken.fisher) == free * free:
            var surety = Surety(slopes, taken.fisher, free, k.c.start, k.s, 1.0)
            expected = surety.standard_errors.copy()
    var fields = _opened(k)
    var at = List[Float64](capacity=len(taken.indices))
    var what = List[String](capacity=len(taken.indices))
    for e in range(len(taken.indices)):  # small-loop(the candidates taken)
        at.append(k.t.times[k.t.lead + taken.indices[e] % times])
        what.append(k.o.names[taken.indices[e] // times].copy() if apart else ", ".join(k.o.names))
    fields.append(_wholes("indices", taken.indices, 1))
    fields.append(_doubles("times", at))
    fields.append(f5_text_field("observed", what, 1))
    fields.append(_number("value", taken.value))
    if which == _INFORMATION:
        fields.append(_doubles("gain_lower", taken.lower))
        fields.append(_doubles("gain_upper", taken.upper))
        return fields^
    fields.append(_table("fisher", taken.fisher, free, free))
    fields.append(_doubles("expected_errors", expected))
    fields.append(_wholes("exchanges", [taken.exchanges], 0))
    fields.append(_wholes("converged", [taken.converged], 0))
    return fields^


def estimate_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                         sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.integrate.estimate.v1" (module note)."""
    try:
        if na != ES_FN_ADDRESSES or np != ES_FN_INTS or nf != ES_FN_FLOATS or not aa or not pp or not ff or not result:
            raise Error("RuntimeError: mojolearn estimate entry: the request layout differs")
        var a = f5_ints(aa)
        var q = f5_ints(pp)
        var f = f5_floats(ff)
        var fields: List[ResultArray]
        if operation == ES_FN_FIT:
            fields = _fit(a, q, f, String("mojolearn.integrate.EquationModel.fit"))
        elif operation == ES_FN_FIT_VJP:
            fields = _fit_vjp(a, q, f, String("mojolearn.integrate.system_fit_vjp"))
        elif operation == ES_FN_IDENTIFIABILITY:
            fields = _identifiability(a, q, f, String("mojolearn.integrate.EquationModel.identifiability"))
        elif operation == ES_FN_DESIGN:
            fields = _design(a, q, f, String("mojolearn.integrate.EquationModel.design"))
        else:
            raise Error("RuntimeError: mojolearn estimate entry: unknown operation " + String(operation))
        f5_mint(fields^, result)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
