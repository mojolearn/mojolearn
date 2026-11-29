# SPDX-License-Identifier: Apache-2.0
"""The door of the statistics functions (lane stats-kit-1, 2026-11-29), reached from
bindings/prep_owner_native_door.mojo after every older operation code: `mannwhitneyu`, `ranksums`, `wilcoxon`,
`ttest_ind`, `ttest_rel`, `ttest_1samp`, `false_discovery_control`, `multipletests`.

UNPACK: the method words (SciPy's and statsmodels' names and refusals), each array as float32 words with the
strides of its axis (`admit_f32`, NaN admitted: nan_policy decides), the sizes checks of the exact methods.
RUN: ONE x_prep program (bindings/stats_tests_run.mojo; units x_prep/stats_tests.mojo and rank_genes_groups'
x_prep/markers.mojo): the operands go to the device once, every feature (or p-value) is a unit. PACK: the result
object the Python made (statistic, pvalue and the test's other attributes, a float for one feature, a float32
Array for many) or the corrections' arrays; nan_policy='raise' refuses from the program's NaN flag.

Every value is computed in the program: the door does arithmetic only on the method parameters (the exact
methods' size bounds, the trimmed counts int(m * trim), Benjamini-Yekutieli's sum 1/i, the Sidak and Bonferroni
levels of alpha), never on the data.
"""
from std.python import Python, PythonObject
from bindings.native_loaded_module_door import NativeModules
from bindings.py_balanced import py_call, py_type, py_setattr
from bindings.admitted_input_unpack import admit_f32, AdmittedX
from bindings.scaler_lifecycle_native_door import _entries
from bindings.prep_encode_native_door import EncProg, _default_mode, _iword
from bindings.family_common_array_pack import _xc_array
from providers.python.x_cluster_out_pyapi_pack import _py_array
from bindings.prep_keys_unpack import (
    PREP_OPN_STATS_MANNWHITNEYU, PREP_OPN_STATS_RANKSUMS, PREP_OPN_STATS_WILCOXON, PREP_OPN_STATS_TTEST_IND,
    PREP_OPN_STATS_TTEST_REL, PREP_OPN_STATS_TTEST_1SAMP, PREP_OPN_STATS_FDR, PREP_OPN_STATS_MULTIPLETESTS,
)
from bindings.stats_tests_run import (
    StOperand, StPlan, rank_sum_stage, signed_rank_stage, ttest_ind_stage, ttest_one_stage, fdr_stage,
    multitest_stage, MT_BONFERRONI, MT_SIDAK, MT_HOLM, MT_HOLM_SIDAK, MT_FDR_BH, MT_FDR_BY,
)
from x_prep.stats_tests import (
    ST_ALT_TWO, ST_ALT_LESS, ST_ALT_GREATER, ST_F_CONT, ST_F_OMIT, ST_F_MWU, ST_M_ASYMPTOTIC, ST_M_EXACT,
    ST_M_AUTO, ST_F_FITS, ST_Z_SHIFT, ST_Z_WILCOX, ST_Z_PRATT, ST_Z_ZSPLIT, ST_T_WELCH, ST_T_STUDENT,
    ST_SR_EXACT_MAX, st_binom_fits,
)

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]

comptime _NP_PROPAGATE = 0
comptime _NP_OMIT = 1
comptime _NP_RAISE = 2


# ---------------------------------------------------------------- UNPACK: the parameters


def _text(value: PythonObject, name: String, who: String, choices: String, b: PythonObject) raises -> String:
    """A str parameter, lower-cased (SciPy lower-cases these words)."""
    if py_type(value) is not b.str:
        raise Error("ValueError: " + who + ": `" + name + "` must be one of " + choices)
    return String(value).lower()


def _flag(value: PythonObject, name: String, who: String, b: PythonObject) raises -> Bool:
    """True or False (or 1 / 0, which SciPy's set test admits too)."""
    if py_type(value) is b.bool:
        return Bool(py=value)
    if py_type(value) is b.int:
        var v = Int(py=value)
        if v == 0 or v == 1:
            return v == 1
    raise Error("ValueError: " + who + ": `" + name + "` must be one of {True, False}.")


def _alternative(value: PythonObject, who: String, b: PythonObject) raises -> Int:
    var choices = String("{'two-sided', 'less', 'greater'}")
    var text = _text(value, "alternative", who, choices, b)
    if text == "two-sided":
        return ST_ALT_TWO
    if text == "less":
        return ST_ALT_LESS
    if text == "greater":
        return ST_ALT_GREATER
    raise Error("ValueError: " + who + ": `alternative` must be one of " + choices + ".")


def _nan_policy(value: PythonObject, who: String, b: PythonObject) raises -> Int:
    var choices = String("{'propagate', 'omit', 'raise'}")
    var text = _text(value, "nan_policy", who, choices, b)
    if text == "propagate":
        return _NP_PROPAGATE
    if text == "omit":
        return _NP_OMIT
    if text == "raise":
        return _NP_RAISE
    raise Error("ValueError: " + who + ": `nan_policy` must be one of " + choices + ".")


def _method(value: PythonObject, who: String, b: PythonObject) raises -> Int:
    """'auto', 'asymptotic' or 'exact'. A `PermutationMethod` (or any other object) is refused: it runs a Python
    statistic per resample, which no native call does."""
    var choices = String("{'auto', 'asymptotic', 'exact'}")
    if py_type(value) is not b.str:
        raise Error("ValueError: " + who + ": `method` must be one of " + choices + "; a PermutationMethod instance"
                    " (a Python statistic per resample) is not supported")
    var text = String(value).lower()
    if text == "auto":
        return ST_M_AUTO
    if text == "asymptotic":
        return ST_M_ASYMPTOTIC
    if text == "exact":
        return ST_M_EXACT
    raise Error("ValueError: " + who + ": `method` must be one of " + choices + ".")


@fieldwise_init
struct _Axis(Copyable, Movable):
    """`axis`: None (`flat`: every value one sample of one feature) or an integer."""
    var flat: Bool
    var which: Int


def _axis(value: PythonObject, who: String, b: PythonObject) raises -> _Axis:
    if value is None:
        return _Axis(True, 0)
    if py_type(value) is b.float or py_type(value) is b.str:
        raise Error("ValueError: " + who + ": `axis` must be an integer or None.")
    return _Axis(False, Int(py=py_call(b.int, value)))


@fieldwise_init
struct _Layout(Copyable, Movable):
    """An operand along its axis: `n` samples of `d` features, sample i of feature c at word i*si + c*sc; `nd` the
    input's rank and `axis` the 2-D input's axis (0 or 1), -1 for a vector, a scalar or `axis=None`."""
    var n: Int
    var d: Int
    var si: Int
    var sc: Int
    var nd: Int
    var axis: Int


def _layout(x: AdmittedX, ax: _Axis, who: String, name: String) raises -> _Layout:
    var nd = x.ndim
    if ax.flat or nd < 2:
        if not ax.flat and nd == 1 and ax.which != 0 and ax.which != -1:
            raise Error("ValueError: " + who + ": axis " + String(ax.which) + " is out of bounds for the 1-D `"
                        + name + "`")
        return _Layout(x.rows * x.cols, 1, 1, 0, nd, -1)
    var a = ax.which
    if a == -2:
        a = 0
    elif a == -1:
        a = 1
    if a == 0:
        return _Layout(x.rows, x.cols, x.cols, 1, nd, 0)
    if a == 1:
        return _Layout(x.cols, x.rows, 1, x.cols, nd, 1)
    raise Error("ValueError: " + who + ": axis " + String(ax.which) + " is out of bounds for the 2-D `" + name + "`")


def _operand(value: PythonObject, name: String, who: String, context: PythonObject) raises -> AdmittedX:
    """The float32 words of an array-like of rank 0, 1 or 2 (NaN and infinity admitted: nan_policy decides)."""
    return admit_f32(value, -1, name, context, finite=False)


def _same_features(a: _Layout, b2: _Layout, who: String, an: String, bn: String) raises:
    """Two samples tested feature by feature: the same rank and the same features (no broadcasting)."""
    if a.d != b2.d or (a.axis >= 0) != (b2.axis >= 0):
        raise Error("ValueError: " + who + ": `" + an + "` and `" + bn + "` must have the same shape except along"
                    " `axis` (" + String(a.d) + " and " + String(b2.d) + " features)")


def _shape(lay: _Layout, keepdims: Bool) -> PythonObject:
    """The result's shape; None for one Python float (a vector, a scalar, or axis=None without keepdims)."""
    if lay.axis < 0:
        if not keepdims or lay.nd == 0:
            return PythonObject(None)
        if lay.nd == 2:
            return Python.tuple(1, 1)
        return Python.tuple(1)
    if not keepdims:
        return Python.tuple(lay.d)
    if lay.axis == 0:
        return Python.tuple(1, lay.d)
    return Python.tuple(lay.d, 1)


# ---------------------------------------------------------------- PACK


def _arena(ran: PythonObject) raises -> Int:
    return Int(py=ran[0][1])


def _block(ran: PythonObject, at: Int, d: Int, shape: PythonObject, mut mods: NativeModules,
           context: PythonObject) raises -> PythonObject:
    """d float32 result words at arena word `at`: one Python float when `shape` is None, else a float32 Array of
    `shape` (one copy of the words)."""
    var words = _F32P(unsafe_from_address=_arena(ran) + 4 * at)
    if shape is None:
        return PythonObject(Float64(words[0]))
    var flat = _py_array(mods.module("array"), "f", words.bitcast[UInt8](), d * 4)
    return _xc_array(flat, shape, "<f4", "f", context)


def _raise_nan(ran: PythonObject, plan: StPlan, policy: Int) raises:
    if policy == _NP_RAISE and _iword(ran, plan.flag) != 0:
        raise Error("ValueError: The input contains nan values")


def _run_entries(context: PythonObject) raises -> PythonObject:
    return _entries(_default_mode(context), context)


# ---------------------------------------------------------------- the rank tests


def _rank_sum(op: Int, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """mannwhitneyu: args = (result, device, x, y, use_continuity, alternative, axis, method, nan_policy,
    keepdims); ranksums: (result, device, x, y, alternative, axis, nan_policy, keepdims)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var mwu = op == PREP_OPN_STATS_MANNWHITNEYU
    var who = String("mannwhitneyu") if mwu else String("ranksums")
    var cont = False
    var alt: Int
    var ax: _Axis
    var method = ST_M_ASYMPTOTIC
    var policy: Int
    var keepdims: Bool
    if mwu:
        cont = _flag(args[4], "use_continuity", who, b)
        alt = _alternative(args[5], who, b)
        ax = _axis(args[6], who, b)
        method = _method(args[7], who, b)
        policy = _nan_policy(args[8], who, b)
        keepdims = _flag(args[9], "keepdims", who, b)
    else:
        alt = _alternative(args[4], who, b)
        ax = _axis(args[5], who, b)
        policy = _nan_policy(args[6], who, b)
        keepdims = _flag(args[7], "keepdims", who, b)
    var x = _operand(args[2], "x", who, context)
    var y = _operand(args[3], "y", who, context)
    var lx = _layout(x, ax, who, "x")
    var ly = _layout(y, ax, who, "y")
    _same_features(lx, ly, who, "x", "y")
    if mwu and (lx.n < 1 or ly.n < 1):
        raise Error("ValueError: mannwhitneyu: `x` and `y` must be of nonzero size.")
    var omit = policy == _NP_OMIT
    var flags = alt + (ST_F_CONT if cont else 0) + (ST_F_OMIT if omit else 0) + (ST_F_MWU if mwu else 0) + method
    var kmax = -1
    if mwu:
        var small = min(lx.n, ly.n)
        var large = max(lx.n, ly.n)
        var fits = st_binom_fits(large, small)
        if fits:
            flags += ST_F_FITS
        if method == ST_M_EXACT:
            if not fits:
                raise Error("ValueError: mannwhitneyu: method='exact' counts the arrangements of the two samples"
                            " in 64-bit integers, which holds C(n1 + n2, n1) below 2**62; these sizes ("
                            + String(lx.n) + ", " + String(ly.n) + ") exceed it: use 'asymptotic' or 'auto'")
            kmax = (lx.n * ly.n) // 2
        elif method == ST_M_AUTO and fits and (small <= 8 or omit):
            # SciPy takes the exact test only when a size is at most 8 (per feature under 'omit')
            kmax = min((lx.n * ly.n) // 2, 4 * large)
    # RUN
    var fin = EncProg()
    var xo = fin.own(x.array, x.rows * x.cols)
    var yo = fin.own(y.array, y.rows * y.cols)
    var plan = rank_sum_stage(fin.prog, StOperand(xo, x.rows * x.cols, lx.n, lx.si, lx.sc),
                              StOperand(yo, y.rows * y.cols, ly.n, ly.si, ly.sc), lx.d, flags, mwu, kmax)
    var ran = fin.run(_run_entries(context), context)
    # PACK
    mods.released()  # the run may have released the GIL: re-check on this request
    _raise_nan(ran, plan, policy)
    var result = args[0]
    var shape = _shape(lx, keepdims)
    var d = lx.d
    py_setattr(result, "statistic", _block(ran, plan.out, d, shape, mods, context))
    py_setattr(result, "pvalue", _block(ran, plan.out + d, d, shape, mods, context))
    if mwu and method == ST_M_ASYMPTOTIC:
        # SciPy's MannwhitneyuResult carries `zstatistic` for method='asymptotic' only (RanksumsResult never)
        py_setattr(result, "zstatistic", _block(ran, plan.out + 2 * d, d, shape, mods, context))
    _ = ran
    _ = fin^
    _ = x^
    _ = y^
    return result


def _wilcoxon(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """wilcoxon: args = (result, device, x, y, zero_method, correction, alternative, method, axis, nan_policy,
    keepdims); y None for the one-sample test of x."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("wilcoxon")
    var zchoices = String("{'wilcox', 'pratt', 'zsplit'}")
    var ztext = _text(args[4], "zero_method", who, zchoices, b)
    var zmode: Int
    if ztext == "wilcox":
        zmode = ST_Z_WILCOX
    elif ztext == "pratt":
        zmode = ST_Z_PRATT
    elif ztext == "zsplit":
        zmode = ST_Z_ZSPLIT
    else:
        raise Error("ValueError: wilcoxon: `zero_method` must be one of " + zchoices + ".")
    var cont = _flag(args[5], "correction", who, b)
    var alt = _alternative(args[6], who, b)
    var method = _method(args[7], who, b)
    var ax = _axis(args[8], who, b)
    var policy = _nan_policy(args[9], who, b)
    var keepdims = _flag(args[10], "keepdims", who, b)
    var x = _operand(args[2], "x", who, context)
    var paired = args[3] is not None
    var y = x.copy()
    if paired:
        y = _operand(args[3], "y", who, context)
    var lx = _layout(x, ax, who, "x")
    var ly = _layout(y, ax, who, "y")
    if paired:
        _same_features(lx, ly, who, "x", "y")
        if lx.n != ly.n:
            raise Error("ValueError: wilcoxon: `x` and `y` must have the same length along `axis`.")
    var omit = policy == _NP_OMIT
    var n_full = lx.n
    if method == ST_M_EXACT and n_full > ST_SR_EXACT_MAX:
        raise Error("ValueError: wilcoxon: method='exact' counts the signed-rank null distribution in 64-bit"
                    " integers, at most " + String(ST_SR_EXACT_MAX) + " samples; got " + String(n_full)
                    + ": use 'asymptotic' or 'auto'")
    # the exact counts' (or the sign-flip ranks') words per feature, where SciPy's rules can ask for them
    var ncap = -1
    if method == ST_M_EXACT:
        ncap = n_full
    elif method == ST_M_AUTO and (n_full <= 50 or omit):
        ncap = min(n_full, 50)
    var hw = 0
    if ncap >= 0:
        var half = (ncap * (ncap + 1) // 2) // 2
        hw = max(2 * (half + 1), 14)
    var flags = alt + (ST_F_CONT if cont else 0) + (ST_F_OMIT if omit else 0) + method + (zmode << ST_Z_SHIFT)
    var fin = EncProg()
    var xo = fin.own(x.array, x.rows * x.cols)
    var yo = xo
    if paired:
        yo = fin.own(y.array, y.rows * y.cols)
    var plan = signed_rank_stage(fin.prog, StOperand(xo, x.rows * x.cols, lx.n, lx.si, lx.sc),
                                 StOperand(yo, y.rows * y.cols, ly.n, ly.si, ly.sc), paired, lx.d, flags, zmode,
                                 zmode == ST_Z_WILCOX, hw)
    var ran = fin.run(_run_entries(context), context)
    mods.released()
    _raise_nan(ran, plan, policy)
    var result = args[0]
    var shape = _shape(lx, keepdims)
    var d = lx.d
    py_setattr(result, "statistic", _block(ran, plan.out, d, shape, mods, context))
    py_setattr(result, "pvalue", _block(ran, plan.out + d, d, shape, mods, context))
    if method == ST_M_ASYMPTOTIC:
        py_setattr(result, "zstatistic", _block(ran, plan.out + 2 * d, d, shape, mods, context))
    _ = ran
    _ = fin^
    _ = x^
    _ = y^
    return result


# ---------------------------------------------------------------- the t-tests


def _publish_t(result: PythonObject, ran: PythonObject, plan: StPlan, d: Int, shape: PythonObject,
               mut mods: NativeModules, context: PythonObject) raises:
    py_setattr(result, "statistic", _block(ran, plan.out, d, shape, mods, context))
    py_setattr(result, "pvalue", _block(ran, plan.out + d, d, shape, mods, context))
    py_setattr(result, "df", _block(ran, plan.out + 2 * d, d, shape, mods, context))
    py_setattr(result, "standard_error", _block(ran, plan.out + 3 * d, d, shape, mods, context))
    py_setattr(result, "estimate", _block(ran, plan.out + 4 * d, d, shape, mods, context))


def _ttest_ind(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """ttest_ind: args = (result, device, a, b, axis, equal_var, nan_policy, alternative, trim, method,
    keepdims)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("ttest_ind")
    var ax = _axis(args[4], who, b)
    var equal_var = _flag(args[5], "equal_var", who, b)
    var policy = _nan_policy(args[6], who, b)
    var alt = _alternative(args[7], who, b)
    var trim = Float64(py=py_call(b.float, args[8]))
    if not (trim >= 0.0 and trim < 0.5):
        raise Error("ValueError: ttest_ind: Trimming percentage should be 0 <= `trim` < .5.")
    if args[9] is not None:
        raise Error("ValueError: ttest_ind: `method` must be None (the t distribution); a PermutationMethod or"
                    " MonteCarloMethod (a Python statistic per resample) is not supported")
    var keepdims = _flag(args[10], "keepdims", who, b)
    var x = _operand(args[2], "a", who, context)
    var y = _operand(args[3], "b", who, context)
    var lx = _layout(x, ax, who, "a")
    var ly = _layout(y, ax, who, "b")
    _same_features(lx, ly, who, "a", "b")
    var flags = alt + (ST_F_OMIT if policy == _NP_OMIT else 0)
    var trim_g = List[Int]()
    if trim > 0.0:
        # SciPy's g = int(m * trim) for every size a feature can have once NaNs are left out
        var top = max(lx.n, ly.n)
        for m in range(top + 1):  # driver-loop: over the sample sizes 0 .. n, a parameter table (sizes only)
            trim_g.append(Int(Float64(m) * trim))
    var fin = EncProg()
    var xo = fin.own(x.array, x.rows * x.cols)
    var yo = fin.own(y.array, y.rows * y.cols)
    var plan = ttest_ind_stage(fin.prog, StOperand(xo, x.rows * x.cols, lx.n, lx.si, lx.sc),
                               StOperand(yo, y.rows * y.cols, ly.n, ly.si, ly.sc), lx.d, flags,
                               ST_T_STUDENT if equal_var else ST_T_WELCH, trim_g)
    var ran = fin.run(_run_entries(context), context)
    mods.released()
    _raise_nan(ran, plan, policy)
    var result = args[0]
    _publish_t(result, ran, plan, lx.d, _shape(lx, keepdims), mods, context)
    _ = ran
    _ = fin^
    _ = x^
    _ = y^
    return result


def _ttest_one(op: Int, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """ttest_rel: args = (result, device, a, b, axis, nan_policy, alternative, keepdims); ttest_1samp: (result,
    device, a, popmean, axis, nan_policy, alternative, keepdims)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var paired = op == PREP_OPN_STATS_TTEST_REL
    var who = String("ttest_rel") if paired else String("ttest_1samp")
    var ax = _axis(args[4], who, b)
    var policy = _nan_policy(args[5], who, b)
    var alt = _alternative(args[6], who, b)
    var keepdims = _flag(args[7], "keepdims", who, b)
    var x = _operand(args[2], "a", who, context)
    var lx = _layout(x, ax, who, "a")
    var y = x.copy()
    var pop = x.copy()
    var pop_given = False
    var pop_value = Float64(0)
    if paired:
        y = _operand(args[3], "b", who, context)
        var ly = _layout(y, ax, who, "b")
        _same_features(lx, ly, who, "a", "b")
        if lx.n != ly.n:
            raise Error("ValueError: ttest_rel: unequal length arrays")
    else:
        if py_type(args[3]) is b.float or py_type(args[3]) is b.int:
            # one popmean for every feature (rounded to float32 with the data, in the program's parameter words)
            pop_value = Float64(py=py_call(b.float, args[3]))
        else:
            pop = _operand(args[3], "popmean", who, context)
            var count = pop.rows * pop.cols
            if count == 1:
                pop_value = Float64(_F32P(unsafe_from_address=pop.address)[0])
            elif count == lx.d:
                pop_given = True
            else:
                raise Error("ValueError: ttest_1samp: `popmean` must be one value or one per feature ("
                            + String(lx.d) + "), got " + String(count))
    var flags = alt + (ST_F_OMIT if policy == _NP_OMIT else 0)
    var fin = EncProg()
    var xo = fin.own(x.array, x.rows * x.cols)
    var yo = xo
    if paired:
        yo = fin.own(y.array, y.rows * y.cols)
    var po = xo
    if pop_given:
        po = fin.own(pop.array, pop.rows * pop.cols)
    var ly2 = _layout(y, ax, who, "b")
    var plan = ttest_one_stage(fin.prog, StOperand(xo, x.rows * x.cols, lx.n, lx.si, lx.sc),
                               StOperand(yo, y.rows * y.cols, ly2.n, ly2.si, ly2.sc), paired, lx.d, flags,
                               StOperand(po, pop.rows * pop.cols, lx.d, 1, 0), pop_given, pop_value)
    var ran = fin.run(_run_entries(context), context)
    mods.released()
    _raise_nan(ran, plan, policy)
    var result = args[0]
    _publish_t(result, ran, plan, lx.d, _shape(lx, keepdims), mods, context)
    _ = ran
    _ = fin^
    _ = x^
    _ = y^
    _ = pop^
    return result


# ---------------------------------------------------------------- the corrections


def _harmonic(m: Int) -> Float64:
    """sum over i = 1 .. m of 1 / i (Benjamini-Yekutieli's factor), smallest terms first, in float64."""
    var s = Float64(0)
    var i = m
    while i >= 1:  # driver-loop: over the test count, a parameter of the correction (sizes only)
        s += 1.0 / Float64(i)
        i -= 1
    return s


def _fdr(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """false_discovery_control: args = (None, device, ps, axis, method)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("false_discovery_control")
    var ax = _axis(args[3], who, b)
    var mchoices = String("{'bh', 'by'}")
    var mtext = _text(args[4], "method", who, mchoices, b)
    if mtext != "bh" and mtext != "by":
        raise Error("ValueError: false_discovery_control: `method` must be one of " + mchoices)
    var ps = _operand(args[2], "ps", who, context)
    var lay = _layout(ps, ax, who, "ps")
    var m = lay.n
    if m < 1:
        raise Error("ValueError: false_discovery_control: `ps` must hold at least one p-value")
    var by = mtext == "by"
    var fin = EncProg()
    var po = fin.own(ps.array, ps.rows * ps.cols)
    var plan = fdr_stage(fin.prog, StOperand(po, ps.rows * ps.cols, m, lay.si, lay.sc), lay.d, by,
                         _harmonic(m) if by else 0.0, lay.axis == 0)
    var ran = fin.run(_run_entries(context), context)
    mods.released()
    if _iword(ran, plan.flag) != 0:
        raise Error("ValueError: false_discovery_control: `ps` must include only numbers between 0 and 1.")
    var shape: PythonObject
    if ax.flat or lay.nd < 2:
        shape = Python.tuple(m * lay.d)
    else:
        shape = Python.tuple(ps.rows, ps.cols)
    var out = _block(ran, plan.out, m * lay.d, shape, mods, context)
    _ = ran
    _ = fin^
    _ = ps^
    return out


def _multipletests(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """multipletests: args = (None, device, pvals, alpha, method, maxiter, is_sorted, returnsorted). Returns
    (reject, pvals_corrected, alphacSidak, alphacBonf)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("multipletests")
    var alpha = Float64(py=py_call(b.float, args[3]))
    if py_type(args[4]) is not b.str:
        raise Error("ValueError: multipletests: `method` must be a str")
    var mtext = String(args[4]).lower()
    var method: Int
    if mtext == "b" or mtext == "bonf" or mtext == "bonferroni":
        method = MT_BONFERRONI
    elif mtext == "s" or mtext == "sidak":
        method = MT_SIDAK
    elif mtext == "hs" or mtext == "holm-sidak":
        method = MT_HOLM_SIDAK
    elif mtext == "h" or mtext == "holm":
        method = MT_HOLM
    elif mtext == "fdr_bh" or mtext == "fdr_i" or mtext == "fdr_p" or mtext == "fdri" or mtext == "fdrp":
        method = MT_FDR_BH
    elif mtext == "fdr_by" or mtext == "fdr_n" or mtext == "fdr_c" or mtext == "fdrn" or mtext == "fdrcorr":
        method = MT_FDR_BY
    elif (mtext == "sh" or mtext == "simes-hochberg" or mtext == "ho" or mtext == "hommel" or mtext == "fdr_tsbky"
          or mtext == "fdr_2sbky" or mtext == "fdr_twostage" or mtext == "fdr_tsbh" or mtext == "fdr_2sbh"
          or mtext == "fdr_gbs" or mtext == "lfdr" or mtext == "lfdr_sl"):
        raise Error("ValueError: multipletests: method '" + mtext + "' is not supported; use 'bonferroni',"
                    " 'sidak', 'holm-sidak', 'holm', 'fdr_bh' or 'fdr_by'")
    else:
        raise Error("ValueError: multipletests: method not recognized")
    # maxiter: statsmodels reads it for the two-stage FDR methods only, which are refused above
    _ = Int(py=py_call(b.int, args[5]))
    var is_sorted = _flag(args[6], "is_sorted", who, b)
    var returnsorted = _flag(args[7], "returnsorted", who, b)
    var ps = _operand(args[2], "pvals", who, context)
    if ps.ndim > 1:
        raise Error("ValueError: multipletests: `pvals` must be 1-D")
    var m = ps.rows * ps.cols
    if m < 1:
        raise Error("ValueError: multipletests: `pvals` must hold at least one p-value")
    var sidak_level = 1.0 - (1.0 - alpha) ** (1.0 / Float64(m))
    var bonf_level = alpha / Float64(m)
    var threshold = alpha
    if method == MT_BONFERRONI:
        threshold = bonf_level
    elif method == MT_SIDAK:
        threshold = sidak_level
    var fin = EncProg()
    var po = fin.own(ps.array, m)
    var plan = multitest_stage(fin.prog, StOperand(po, m, m, 1, 0), method, threshold, is_sorted, returnsorted,
                               _harmonic(m) if method == MT_FDR_BY else 0.0)
    var ran = fin.run(_run_entries(context), context)
    mods.released()
    if _iword(ran, plan.flag) != 0:
        raise Error("ValueError: multipletests: `pvals` must include only numbers between 0 and 1.")
    var shape = Python.tuple(m)
    var corrected = _block(ran, plan.out, m, shape, mods, context)
    var bytes = _F32P(unsafe_from_address=_arena(ran) + 4 * plan.mask).bitcast[UInt8]()
    var flat = _py_array(mods.module("array"), "B", bytes, m)
    var reject = _xc_array(flat, shape, "<u1", "B", context)
    _ = ran
    _ = fin^
    _ = ps^
    return Python.tuple(reject, corrected, PythonObject(sidak_level), PythonObject(bonf_level))


def stats_call(op: Int, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """The statistics functions' dispatch (codes PREP_OPN_STATS_*, every one after the older prep codes)."""
    if op == PREP_OPN_STATS_MANNWHITNEYU or op == PREP_OPN_STATS_RANKSUMS:
        return _rank_sum(op, args, context)
    if op == PREP_OPN_STATS_WILCOXON:
        return _wilcoxon(args, context)
    if op == PREP_OPN_STATS_TTEST_IND:
        return _ttest_ind(args, context)
    if op == PREP_OPN_STATS_TTEST_REL or op == PREP_OPN_STATS_TTEST_1SAMP:
        return _ttest_one(op, args, context)
    if op == PREP_OPN_STATS_FDR:
        return _fdr(args, context)
    return _multipletests(args, context)
