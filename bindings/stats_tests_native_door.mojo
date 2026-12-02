# SPDX-License-Identifier: Apache-2.0
"""The door of the statistics functions (lane stats-kit-1, 2026-11-29; its own family since lane stats-kit-2):
`mannwhitneyu`, `ranksums`, `wilcoxon`, `ttest_ind`, `ttest_rel`, `ttest_1samp`, `false_discovery_control`,
`multipletests` and `TtestResult.confidence_interval`, reached from the family's one entry
(bindings/stats_family_door.mojo `x_stats_call`).

UNPACK: the method words (SciPy's and statsmodels' names and refusals), each array as float32 words with the
strides of its axis (`admit_f32`, NaN admitted: nan_policy decides), the sizes checks of the exact methods; the
corrections' p-values as float64 words. RUN: for a test ONE x_prep program (bindings/stats_tests_run.mojo; units
x_prep/stats_tests.mojo and rank_genes_groups' x_prep/markers.mojo): the operands go to the device once, every
feature is a unit, and the program returns each feature's statistic and THE TAIL WORDS; then the float64 tails,
once per feature on the host (bindings/stats_tests_run.mojo `st_rank_tails`, `st_t_tails`: core/tails64.mojo, the features split across the host
cores), the documented final small step, O(features), never over samples. The corrections are the x_prep image's
SC_OP_PADJUST / SC_OP_MULTITEST (core/padjust_words.mojo on the float64 p-values, on the host cores or the GPU set;
lane gpu-owed, 2026-12-02). PACK: the result object the Python made (statistic, pvalue
and the test's other attributes, a float for one feature, a float64 Array for many: every value SciPy returns as
float64 is float64, the statistics widened once from their float32 words) or the corrections' arrays;
nan_policy='raise' refuses from the program's NaN flag.

A resampling `method` (lane stats-resample-1: PermutationMethod for mannwhitneyu, wilcoxon and ttest_ind,
MonteCarloMethod for ttest_ind) is admitted by exact type in UNPACK (`_resampling`) and adds its stages to the same
program (bindings/stats_tests_run.mojo `resample_stage`): the null of the test's own statistic, every resample in one
launch, and SciPy's p-value as a count over a total; a call without one builds and runs exactly the stages it did.

Every value is computed natively: the door does arithmetic only on the method parameters (the exact methods' size
bounds, the trimmed counts int(m * trim), Benjamini-Yekutieli's sum 1/i, the Sidak and Bonferroni levels of alpha)
and the tails of the program's results. No module state.
"""
from std.python import Python, PythonObject
from bindings.native_loaded_module_door import NativeModules
from bindings.py_balanced import py_call, py_type, py_setattr, py_fields, py_contains, py_item, py_get
from bindings.admitted_input_unpack import admit_f32, AdmittedX
from bindings.admitted_family_door import admit_family_f64
from bindings.classical_arrays_door import classical_address, classical_input
from bindings.scaler_lifecycle_native_door import _entries
from bindings.prep_encode_native_door import EncProg, _default_mode, _iword
from bindings.family_common_array_pack import _xc_array
from providers.python.x_cluster_out_pyapi_pack import _py_array
from core.host_parallel import host_parallelize
from core.tails64 import student_ppf, inf64
from core.padjust64 import harmonic
from core.padjust_words import (
    ADJ_BONFERRONI, ADJ_SIDAK, ADJ_HOLM, ADJ_HOLM_SIDAK, ADJ_BH, ADJ_BY, MT_SIMES_HOCHBERG, MT_HOMMEL, MT_FDR_TSBH,
    MT_FDR_TSBKY, MT_FDR_GBS,
)
from std.python._cpython import GILReleased
from core.native_descriptor_abi import NativeDescriptorCall
from core.neighbors_entry_table import NeighborsEntryKey
from x_prep.scorecard_table import SC_OP_PADJUST, SC_OP_MULTITEST, sc_ops_entry, sc_call
from std.memory import bitcast
from std.math import nan
from checks.numerics import identical_mul64, identical_pow64
from bindings.stats_tests_run import (
    StOperand, StPlan, rank_sum_stage, signed_rank_stage, ttest_ind_stage, ttest_one_stage, st_rank_tails, st_t_tails,
    st_tail_tasks, ST_TAIL_CHUNK, StResample, resample_stage, ST_RS_MWU, ST_RS_WILCOXON, ST_RS_TTEST,
)
from x_prep.stats_tests import (
    ST_ALT_TWO, ST_ALT_LESS, ST_ALT_GREATER, ST_F_CONT, ST_F_OMIT, ST_F_MWU, ST_M_ASYMPTOTIC, ST_M_EXACT,
    ST_M_AUTO, ST_F_FITS, ST_Z_SHIFT, ST_Z_WILCOX, ST_Z_PRATT, ST_Z_ZSPLIT, ST_T_WELCH, ST_T_STUDENT,
    ST_SR_EXACT_MAX, st_binom_fits,
)

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]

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
    """'auto', 'asymptotic' or 'exact'. The callers hand a non-str `method` to `_resampling` (lane stats-resample-1:
    a `PermutationMethod` is admitted there by exact type, anything else refused by name); this text stays the
    refusal of any other value."""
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


# ---------------------------------------------------------------- UNPACK: the resampling methods (lane stats-resample-1)
#
# `method=PermutationMethod(...)` (mannwhitneyu, wilcoxon, ttest_ind) and `method=MonteCarloMethod(...)` (ttest_ind),
# python/mojolearn/_stats.py: admitted by exact type (the two classes travel in the call's last argument), their
# fields read from the instance dictionary (no Python hook runs), with SciPy 1.18's validation words
# (`_resampling.py:1607-1677`, `:2203-2290`). A user `rvs` callable, a NumPy Generator or RandomState, or another
# library's resampling object is refused by name before any work: the null is drawn natively from an integer seed.


def _rs_int(value: PythonObject, mut mods: NativeModules) raises -> Int:
    """An integer argument through `operator.index` (int and NumPy integers; a bool is refused by the callers)."""
    return Int(py=py_call(mods.module("operator").index, value))


def _rs_count(value: PythonObject, mc: Bool, who: String, mut mods: NativeModules) raises -> Int:
    """`n_resamples`: a positive integer (an integral float too: SciPy tests int(n) == n), below 2**31; for a
    PermutationMethod also infinity, every arrangement (-1)."""
    var b = mods.module("builtins")
    var bad = String("ValueError: " + who + ": `n_resamples` must be a positive integer.")
    if py_type(value) is b.bool:
        raise Error(bad)
    var n = 0
    if py_type(value) is b.float:
        var v = Float64(py=value)
        if v == inf64() and not mc:
            return -1
        if not (v >= 1.0 and v < 2147483648.0) or v != Float64(Int(v)):
            raise Error(bad)
        n = Int(v)
    else:
        try:
            n = _rs_int(value, mods)
        except:
            raise Error(bad)
    if n < 1:
        raise Error(bad)
    if n >= (1 << 31):
        raise Error("ValueError: " + who + ": `n_resamples` is at most 2**31 - 1 here (every resample of every"
                    " feature runs in one launch, addressed in 31 bits); got " + String(n))
    return n


def _rs_batch(value: PythonObject, who: String, mut mods: NativeModules) raises:
    """`batch`: None or a positive integer (SciPy's check). It changes no value: every resample runs in one launch."""
    if value is None:
        return
    var b = mods.module("builtins")
    var bad = String("ValueError: " + who + ": `batch` must be a positive integer or None.")
    if py_type(value) is b.bool:
        raise Error(bad)
    var n = 0
    try:
        n = _rs_int(value, mods)
    except:
        raise Error(bad)
    if n < 1:
        raise Error(bad)


def _rs_seed(value: PythonObject, name: String, who: String, mut mods: NativeModules) raises -> Int:
    """`rng` / `random_state`: None (the stream of seed 0, the same on every device) or a non-negative integer seed.
    A NumPy Generator or RandomState (or any other object) is refused by name: it would draw in Python."""
    if value is None:
        return 0
    var b = mods.module("builtins")
    var refused = String("TypeError: " + who + ": `" + name + "` must be None or an integer seed; a "
                         + String(py_type(value).__name__) + " is refused: the resamples are drawn natively from the"
                         " seed's stream (a NumPy Generator or RandomState would draw in Python)")
    if py_type(value) is b.bool or py_type(value) is b.float:
        raise Error(refused)
    var s = 0
    try:
        s = _rs_int(value, mods)
    except:
        raise Error(refused)
    if s < 0:
        raise Error("ValueError: " + who + ": `" + name + "` must be a non-negative integer seed; got " + String(s))
    return s


def _resampling(value: PythonObject, types: PythonObject, allow_mc: Bool, who: String,
                mut mods: NativeModules) raises -> StResample:
    """UNPACK of a resampling `method`: `types` = (PermutationMethod, MonteCarloMethod), python/mojolearn/_stats.py
    `_RESAMPLING`. Exact type admission, then the fields: n_resamples, batch (checked, no effect: one launch), and
    rng / random_state (PermutationMethod; both given is SciPy's TypeError) or rng with rvs None (MonteCarloMethod;
    a user `rvs` callable is refused by name)."""
    var ty = py_type(value)
    var mc: Bool
    if ty is py_item(types, PythonObject(0)):
        mc = False
    elif ty is py_item(types, PythonObject(1)):
        if not allow_mc:
            raise Error("ValueError: " + who + ": `method` must be one of {'auto', 'asymptotic', 'exact'} or an"
                        " instance of `PermutationMethod`; a MonteCarloMethod is accepted by ttest_ind")
        mc = True
    else:
        var what = String("{'auto', 'asymptotic', 'exact'} or an instance of `mojolearn.PermutationMethod`")
        if allow_mc:
            what = String("None, an instance of `mojolearn.PermutationMethod` or an instance of"
                          " `mojolearn.MonteCarloMethod`")
        raise Error("ValueError: " + who + ": `method` must be " + what + ", got " + String(ty.__name__)
                    + " (another library's resampling object is refused by name: its fields are Python properties;"
                    " pass mojolearn's class with the same fields)")
    var fields = py_fields(value)
    var count = _rs_count(py_get(fields, PythonObject("n_resamples")), mc, who, mods)
    _rs_batch(py_get(fields, PythonObject("batch")), who, mods)
    var seed: Int
    if mc:
        if py_get(fields, PythonObject("rvs")) is not None:
            raise Error("TypeError: " + who + ": MonteCarloMethod `rvs` is a Python callable and is refused: the"
                        " native null draws standard normal samples (SciPy's own for ttest_ind, rng.normal); leave"
                        " rvs=None and seed the draws with `rng` (an int)")
        seed = _rs_seed(py_get(fields, PythonObject("rng")), "rng", who, mods)
    else:
        var rng = py_get(fields, PythonObject("rng"))
        var state = py_get(fields, PythonObject("random_state"))
        if rng is not None and state is not None:
            raise Error("TypeError: " + who + ": the PermutationMethod has both `rng` and `random_state`; specify"
                        " one of `rng` or `random_state`.")
        if rng is not None:
            seed = _rs_seed(rng, "rng", who, mods)
        else:
            seed = _rs_seed(state, "random_state", who, mods)
    return StResample(mc, count, seed)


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


def _layout_of(rows: Int, cols: Int, nd: Int, ax: _Axis, who: String, name: String) raises -> _Layout:
    if ax.flat or nd < 2:
        if not ax.flat and nd == 1 and ax.which != 0 and ax.which != -1:
            raise Error("ValueError: " + who + ": axis " + String(ax.which) + " is out of bounds for the 1-D `"
                        + name + "`")
        return _Layout(rows * cols, 1, 1, 0, nd, -1)
    var a = ax.which
    if a == -2:
        a = 0
    elif a == -1:
        a = 1
    if a == 0:
        return _Layout(rows, cols, cols, 1, nd, 0)
    if a == 1:
        return _Layout(cols, rows, 1, cols, nd, 1)
    raise Error("ValueError: " + who + ": axis " + String(ax.which) + " is out of bounds for the 2-D `" + name + "`")


def _layout(x: AdmittedX, ax: _Axis, who: String, name: String) raises -> _Layout:
    return _layout_of(x.rows, x.cols, x.ndim, ax, who, name)


def _operand(value: PythonObject, name: String, who: String, context: PythonObject) raises -> AdmittedX:
    """The float32 words of an array-like of rank 0, 1 or 2 (NaN and infinity admitted: nan_policy decides)."""
    return admit_f32(value, -1, name, context, finite=False)


def _same_features(a: _Layout, b2: _Layout, who: String, an: String, bn: String) raises:
    """Two samples tested feature by feature: the same rank and the same features (no broadcasting)."""
    if a.d != b2.d or (a.axis >= 0) != (b2.axis >= 0):
        raise Error("ValueError: " + who + ": `" + an + "` and `" + bn + "` must have the same shape except along"
                    " `axis` (" + String(a.d) + " and " + String(b2.d) + " features)")


def _shape(lay: _Layout, keepdims: Bool) raises -> PythonObject:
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


# ---------------------------------------------------------------- RUN: the float64 tails


def _arena(ran: PythonObject) raises -> Int:
    return Int(py=ran[0][1])



# ---------------------------------------------------------------- PACK


def _f64_block(values: List[Float64], at: Int, d: Int, shape: PythonObject, mut mods: NativeModules,
               context: PythonObject) raises -> PythonObject:
    """d float64 values from values[at]: one Python float when `shape` is None, else a float64 Array of `shape`
    (one copy)."""
    if shape is None:
        return PythonObject(values[at])
    var flat = _py_array(mods.module("array"), "d", (values.unsafe_ptr() + at).bitcast[UInt8](), d * 8)
    return _xc_array(flat, shape, "<f8", "d", context)


def _raise_nan(ran: PythonObject, plan: StPlan, policy: Int) raises:
    if policy == _NP_RAISE and _iword(ran, plan.flag) != 0:
        raise Error("ValueError: The input contains nan values")


def _run_entries(context: PythonObject) raises -> PythonObject:
    return _entries(_default_mode(context), context)


def _publish_rank(result: PythonObject, ran: PythonObject, plan: StPlan, d: Int, alt: Int, shape: PythonObject,
                  zstat: Bool, mut mods: NativeModules, context: PythonObject) raises:
    var vals = List[Float64](length=3 * d, fill=0.0)
    var base = vals.unsafe_ptr()
    st_rank_tails(_arena(ran), plan.out, d, alt, _F64P(unsafe_from_address=Int(base)),
                _F64P(unsafe_from_address=Int(base) + 8 * d), _F64P(unsafe_from_address=Int(base) + 16 * d))
    py_setattr(result, "statistic", _f64_block(vals, 0, d, shape, mods, context))
    py_setattr(result, "pvalue", _f64_block(vals, d, d, shape, mods, context))
    if zstat:
        py_setattr(result, "zstatistic", _f64_block(vals, 2 * d, d, shape, mods, context))


# ---------------------------------------------------------------- the rank tests


def stats_rank_sum(mwu: Bool, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """mannwhitneyu: args = (result, device, x, y, use_continuity, alternative, axis, method, nan_policy,
    keepdims); ranksums: (result, device, x, y, alternative, axis, nan_policy, keepdims)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("mannwhitneyu") if mwu else String("ranksums")
    var cont = False
    var alt: Int
    var ax: _Axis
    var method = ST_M_ASYMPTOTIC
    var policy: Int
    var keepdims: Bool
    # a PermutationMethod (lane stats-resample-1): the statistic as the asymptotic call forms it, then the null
    var resampled = False
    var rs = StResample(False, 0, 0)
    if mwu:
        cont = _flag(args[4], "use_continuity", who, b)
        alt = _alternative(args[5], who, b)
        ax = _axis(args[6], who, b)
        if py_type(args[7]) is b.str:
            method = _method(args[7], who, b)
        else:
            rs = _resampling(args[7], args[10], False, who, mods)
            resampled = True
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
    # RUN: the program (statistics and tail words), then the float64 tails
    var fin = EncProg()
    var xo = fin.own(x.array, x.rows * x.cols)
    var yo = fin.own(y.array, y.rows * y.cols)
    var xop = StOperand(xo, x.rows * x.cols, lx.n, lx.si, lx.sc)
    var yop = StOperand(yo, y.rows * y.cols, ly.n, ly.si, ly.sc)
    var plan = rank_sum_stage(fin.prog, xop, yop, lx.d, flags, mwu, kmax)
    if resampled:
        _ = resample_stage(fin.prog, plan, rs, ST_RS_MWU, xop, yop, lx.d, flags, 0, List[Int](), False)
    var ran = fin.run(_run_entries(context), context)
    # PACK
    mods.released()  # the run may have released the GIL: re-check on this request
    _raise_nan(ran, plan, policy)
    var result = args[0]
    # SciPy's MannwhitneyuResult carries `zstatistic` for method='asymptotic' only (RanksumsResult never)
    _publish_rank(result, ran, plan, lx.d, alt, _shape(lx, keepdims),
                  mwu and method == ST_M_ASYMPTOTIC and not resampled, mods, context)
    _ = ran
    _ = fin^
    _ = x^
    _ = y^
    return result


def stats_wilcoxon(args: PythonObject, context: PythonObject) raises -> PythonObject:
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
    # a PermutationMethod (lane stats-resample-1): the statistic as the asymptotic call forms it, then the null
    var method = ST_M_ASYMPTOTIC
    var resampled = False
    var rs = StResample(False, 0, 0)
    if py_type(args[7]) is b.str:
        method = _method(args[7], who, b)
    else:
        rs = _resampling(args[7], args[11], False, who, mods)
        resampled = True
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
    var xop = StOperand(xo, x.rows * x.cols, lx.n, lx.si, lx.sc)
    var yop = StOperand(yo, y.rows * y.cols, ly.n, ly.si, ly.sc)
    var plan = signed_rank_stage(fin.prog, xop, yop, paired, lx.d, flags, zmode, zmode == ST_Z_WILCOX, hw)
    if resampled:
        _ = resample_stage(fin.prog, plan, rs, ST_RS_WILCOXON, xop, yop, lx.d, flags, 0, List[Int](),
                           zmode == ST_Z_WILCOX)
    var ran = fin.run(_run_entries(context), context)
    mods.released()
    _raise_nan(ran, plan, policy)
    var result = args[0]
    _publish_rank(result, ran, plan, lx.d, alt, _shape(lx, keepdims), method == ST_M_ASYMPTOTIC and not resampled,
                  mods, context)
    _ = ran
    _ = fin^
    _ = x^
    _ = y^
    return result


# ---------------------------------------------------------------- the t-tests


def _publish_t[PERM: Bool = False](result: PythonObject, ran: PythonObject, plan: StPlan, d: Int, alt: Int,
                                   shape: PythonObject, mut mods: NativeModules, context: PythonObject,
                                   pw: Int = -1) raises:
    """PERM (lane stats-resample-1): the p-value is the resampling null's (`st_t_tails[True]`, words at pw)."""
    var vals = List[Float64](length=5 * d, fill=0.0)
    st_t_tails[PERM](_arena(ran), plan.out, d, alt, _F64P(unsafe_from_address=Int(vals.unsafe_ptr())), pw)
    py_setattr(result, "statistic", _f64_block(vals, 0, d, shape, mods, context))
    py_setattr(result, "pvalue", _f64_block(vals, d, d, shape, mods, context))
    py_setattr(result, "df", _f64_block(vals, 2 * d, d, shape, mods, context))
    py_setattr(result, "standard_error", _f64_block(vals, 3 * d, d, shape, mods, context))
    py_setattr(result, "estimate", _f64_block(vals, 4 * d, d, shape, mods, context))
    # read back by confidence_interval() (stats_t_ci): the alternative word of this result
    py_setattr(result, "_alternative", PythonObject(alt))


def stats_ttest_ind(args: PythonObject, context: PythonObject) raises -> PythonObject:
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
    # a PermutationMethod or MonteCarloMethod (lane stats-resample-1): the statistic and the other outputs as the
    # t-distribution call forms them, the p-value from the null
    var resampled = args[9] is not None
    var rs = StResample(False, 0, 0)
    if resampled:
        rs = _resampling(args[9], args[11], True, who, mods)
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
    var xop = StOperand(xo, x.rows * x.cols, lx.n, lx.si, lx.sc)
    var yop = StOperand(yo, y.rows * y.cols, ly.n, ly.si, ly.sc)
    var kind = ST_T_STUDENT if equal_var else ST_T_WELCH
    var plan = ttest_ind_stage(fin.prog, xop, yop, lx.d, flags, kind, trim_g)
    var pw = -1
    if resampled:
        pw = resample_stage(fin.prog, plan, rs, ST_RS_TTEST, xop, yop, lx.d, flags, kind, trim_g, False)
    var ran = fin.run(_run_entries(context), context)
    mods.released()
    _raise_nan(ran, plan, policy)
    var result = args[0]
    if resampled:
        _publish_t[True](result, ran, plan, lx.d, alt, _shape(lx, keepdims), mods, context, pw)
    else:
        _publish_t(result, ran, plan, lx.d, alt, _shape(lx, keepdims), mods, context)
    _ = ran
    _ = fin^
    _ = x^
    _ = y^
    return result


def stats_ttest_one(paired: Bool, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """ttest_rel: args = (result, device, a, b, axis, nan_policy, alternative, keepdims); ttest_1samp: (result,
    device, a, popmean, axis, nan_policy, alternative, keepdims)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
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
    _publish_t(result, ran, plan, lx.d, alt, _shape(lx, keepdims), mods, context)
    _ = ran
    _ = fin^
    _ = x^
    _ = y^
    _ = pop^
    return result


# ---------------------------------------------------------------- confidence intervals


struct _F64In(Movable):
    """One admitted float64 operand: the array (kept alive while `address` is read), its word count and its
    shape (None for a scalar: the result is a Python float)."""
    var array: PythonObject
    var address: Int
    var n: Int
    var shape: PythonObject

    def __init__(out self, array: PythonObject, address: Int, n: Int, shape: PythonObject):
        self.array = array
        self.address = address
        self.n = n
        self.shape = shape


def _f64_in(value: PythonObject, name: String, context: PythonObject) raises -> _F64In:
    """`value` as C-order float64 words (rank 0, 1 or 2; NaN and infinity admitted)."""
    var arr = admit_family_f64(classical_input(value, context, name), name, context)
    var nd = Int(py=arr.ndim)
    var n = 1
    for k in range(nd):  # small-loop(the rank: at most two axes)
        n *= Int(py=arr.shape[k])
    var shape = PythonObject(None) if nd == 0 else arr.shape
    return _F64In(arr, Int(py=classical_address(arr)), n, shape)


def stats_t_ci(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """TtestResult.confidence_interval: args = (interval, the TtestResult, confidence_level); its `df`,
    `standard_error`, `estimate` and `_alternative` are read here from its instance dictionary (lane audit-python:
    Python read them and handed them over). SciPy's `_t_confidence_interval`: 'two-sided' the t quantiles at (1 - level) / 2 and
    (1 + level) / 2, 'less' (-inf, the quantile at level), 'greater' (the quantile at 1 - level, inf); each times the
    standard error plus the estimate. Fills `interval.low`, `interval.high` (floats or float64 Arrays of df's
    shape), one element per task chunk across the host cores."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var level = Float64(py=py_call(b.float, args[2]))
    if not (level >= 0.0 and level <= 1.0):
        raise Error("ValueError: `confidence_level` must be a number between 0 and 1.")
    var fields = py_fields(args[1])
    if not py_contains(fields, PythonObject("_alternative")):
        raise Error("TypeError: confidence_interval: not a result of a t-test")
    var alt = Int(py=py_item(fields, PythonObject("_alternative")))
    var df = _f64_in(py_item(fields, PythonObject("df")), "df", context)
    var se = _f64_in(py_item(fields, PythonObject("standard_error")), "standard_error", context)
    var est = _f64_in(py_item(fields, PythonObject("estimate")), "estimate", context)
    var n = df.n
    if se.n != n or est.n != n:
        raise Error("ValueError: confidence_interval: df, standard_error and estimate must have one shape")
    var vals = List[Float64](length=2 * n, fill=0.0)
    var outp = _F64P(unsafe_from_address=Int(vals.unsafe_ptr()))
    var dfp = _F64P(unsafe_from_address=df.address)
    var sep = _F64P(unsafe_from_address=se.address)
    var estp = _F64P(unsafe_from_address=est.address)

    def task(i: Int) {imm outp, imm dfp, imm sep, imm estp, imm n, imm alt, imm level}:
        var lo = i * ST_TAIL_CHUNK
        var hi = min(n, lo + ST_TAIL_CHUNK)
        for k in range(lo, hi):  # driver-loop: over one chunk of tested features (one interval each)
            var q_lo: Float64
            var q_hi: Float64
            if alt == ST_ALT_LESS:
                q_lo = -inf64()
                q_hi = student_ppf(level, dfp[k])
            elif alt == ST_ALT_GREATER:
                q_lo = student_ppf(1.0 - level, dfp[k])
                q_hi = inf64()
            else:
                var tp = (1.0 - level) / 2.0
                q_lo = student_ppf(tp, dfp[k])
                q_hi = student_ppf(1.0 - tp, dfp[k])
            outp[k] = identical_mul64(q_lo, sep[k]) + estp[k]
            outp[n + k] = identical_mul64(q_hi, sep[k]) + estp[k]

    host_parallelize(task, st_tail_tasks(n))
    var interval = args[0]
    mods.released()
    py_setattr(interval, "low", _f64_block(vals, 0, n, df.shape, mods, context))
    py_setattr(interval, "high", _f64_block(vals, n, n, df.shape, mods, context))
    _ = df^
    _ = se^
    _ = est^
    return interval


# ---------------------------------------------------------------- the corrections (float64, no program)


def _check_sets(src: _F64P, m: Int, sets: Int, si: Int, sc: Int) -> Bool:
    """Every p-value in [0, 1] (no NaN): one flag per set, each set's task scanning its own m values."""
    var bad = List[Int](length=sets, fill=0)
    var badp = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(bad.unsafe_ptr()))

    def task(c: Int) {imm src, imm m, imm si, imm sc, imm badp}:
        for i in range(m):  # driver-loop: over one set's p-values (the admission of that set)
            var v = src[i * si + c * sc]
            if not (v >= 0.0 and v <= 1.0):
                badp[c] = 1
                return

    host_parallelize(task, sets)
    for c in range(sets):  # small-loop(the sets' flags)
        if bad[c] != 0:
            return False
    return True


def _corrections_entry(context: PythonObject, b: PythonObject) raises -> NativeDescriptorCall:
    """The x_prep table of the image this call runs on (lane gpu-owed: SC_OP_PADJUST, SC_OP_MULTITEST): the
    `(mode, vendor)` the image recorded when it published its table (`x_prep_scorecard_native_key`), one exact
    dictionary read (bindings/prep_scorecard_native_door.mojo `_scorecard_entry`'s read). The split of the sets
    across the cores or the device moved into the image (x_prep/host/padjust_host.mojo PADJ_SPLIT_SETS)."""
    var module = py_item(_run_entries(context), PythonObject("arena_binding"))
    var key = py_get(py_fields(module), PythonObject("x_prep_scorecard_native_key"))
    if (key is None or py_type(key) is not b.tuple or len(key) != 2 or py_type(key[0]) is not b.int
            or py_type(key[1]) is not b.int):
        raise Error("ImportError: mojolearn: this x_prep binding publishes no corrections table; rebuild it")
    return sc_ops_entry(NeighborsEntryKey(Int(py=key[0]), Int(py=key[1])))


def stats_fdr(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """false_discovery_control: args = (None, device, ps, axis, method). Each set of p-values along `axis` is one
    correction (fdr_bh / fdr_by), RUN by the call's image (SC_OP_PADJUST)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("false_discovery_control")
    var ax = _axis(args[3], who, b)
    var mchoices = String("{'bh', 'by'}")
    var mtext = _text(args[4], "method", who, mchoices, b).lower()  # SciPy _morestats.py:5021-5025 lowers it
    if mtext != "bh" and mtext != "by":
        raise Error("ValueError: false_discovery_control: `method` must be one of " + mchoices)
    var ps = _f64_in(args[2], "ps", context)
    var nd = 0 if ps.shape is None else Int(py=py_call(b.len, ps.shape))
    var rows = 1
    var cols = 1
    if nd >= 1:
        rows = Int(py=ps.shape[0])
    if nd == 2:
        cols = Int(py=ps.shape[1])
    var lay = _layout_of(rows, cols, nd, ax, who, "ps")
    var m = lay.n
    if m < 1:
        # SciPy _morestats.py:5034-5035: no p-values come back as given (an empty float64 array here)
        mods.released()
        var empty = List[Float64]()
        var out0 = _f64_block(empty, 0, 0, ps.shape if ps.shape is not None else Python.tuple(0), mods, context)
        _ = ps^
        return out0
    var src = _F64P(unsafe_from_address=ps.address)
    if not _check_sets(src, m, lay.d, lay.si, lay.sc):
        raise Error("ValueError: false_discovery_control: `ps` must include only numbers between 0 and 1.")
    var method = ADJ_BY if mtext == "by" else ADJ_BH
    var cm = harmonic(m) if mtext == "by" else 1.0
    var vals = List[Float64](length=m * lay.d, fill=0.0)
    # lane gpu-owed (2026-12-02): RUN is the x_prep image's SC_OP_PADJUST (x_prep/host/padjust_host.mojo on the host
    # cores, x_prep/padjust_device.mojo on the GPU set; core/padjust_words.mojo's units in both), so device='gpu'
    # runs the correction on the GPU. Before (lanes stats-kit-2, devices-gaps-a): a host step here, 'gpu' refused.
    var addresses: List[Int] = [ps.address, Int(vals.unsafe_ptr())]
    var ints: List[Int] = [m, lay.d, lay.si, lay.sc, method, Int(bitcast[DType.int64](cm))]
    var floats = List[Float64]()
    var entry = _corrections_entry(context, b)
    with GILReleased(Python()):
        _ = sc_call(entry, SC_OP_PADJUST, addresses, ints, floats)
    var shape: PythonObject
    if ax.flat or lay.nd < 2:
        shape = Python.tuple(m * lay.d)
    else:
        shape = Python.tuple(rows, cols)
    mods.released()
    var out = _f64_block(vals, 0, m * lay.d, shape, mods, context)
    _ = ps^
    return out


def stats_multipletests(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """multipletests: args = (None, device, pvals, alpha, method, maxiter, is_sorted, returnsorted). Returns
    (reject, pvals_corrected, alphacSidak, alphacBonf), statsmodels' tuple: one sorted set, RUN by the call's image
    (SC_OP_MULTITEST: core/padjust_words.mojo `mt_sorted_words`)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("multipletests")
    var alpha = Float64(py=py_call(b.float, args[3]))
    if py_type(args[4]) is not b.str:
        raise Error("ValueError: multipletests: `method` must be a str")
    var mtext = String(args[4]).lower()
    var method: Int
    if mtext == "b" or mtext == "bonf" or mtext == "bonferroni":
        method = ADJ_BONFERRONI
    elif mtext == "s" or mtext == "sidak":
        method = ADJ_SIDAK
    elif mtext == "hs" or mtext == "holm-sidak":
        method = ADJ_HOLM_SIDAK
    elif mtext == "h" or mtext == "holm":
        method = ADJ_HOLM
    elif mtext == "fdr_bh" or mtext == "fdr_i" or mtext == "fdr_p" or mtext == "fdri" or mtext == "fdrp":
        method = ADJ_BH
    elif mtext == "fdr_by" or mtext == "fdr_n" or mtext == "fdr_c" or mtext == "fdrn" or mtext == "fdrcorr":
        method = ADJ_BY
    elif mtext == "sh" or mtext == "simes-hochberg":
        method = MT_SIMES_HOCHBERG
    elif mtext == "ho" or mtext == "hommel":
        method = MT_HOMMEL
    elif mtext == "fdr_tsbh" or mtext == "fdr_2sbh":
        method = MT_FDR_TSBH
    elif mtext == "fdr_tsbky" or mtext == "fdr_2sbky" or mtext == "fdr_twostage":
        method = MT_FDR_TSBKY
    elif mtext == "fdr_gbs":
        method = MT_FDR_GBS
    elif mtext == "lfdr" or mtext == "lfdr_sl":
        raise Error("ValueError: multipletests: method '" + mtext + "' (statsmodels' support-line local FDR, an "
                    "isotonic Grenander fit) is not supported; use 'fdr_bh', 'fdr_by', 'fdr_tsbh', 'fdr_tsbky' or "
                    "'fdr_gbs'")
    else:
        raise Error("ValueError: multipletests: method not recognized")
    var is_sorted = _flag(args[6], "is_sorted", who, b)
    var returnsorted = _flag(args[7], "returnsorted", who, b)
    # smoke2-pharm, 2026-11-30: an empty list or tuple is the documented empty input (statsmodels :194-202: empty
    # results, NaN corrected alphas); the sequence admission refuses an empty sequence, so it is taken here as m = 0
    var empty_seq = (py_type(args[2]) is b.list or py_type(args[2]) is b.tuple) and Int(py=py_call(b.len, args[2])) == 0
    var ps: _F64In
    if empty_seq:
        ps = _F64In(PythonObject(None), 0, 0, Python.tuple(0))
    else:
        ps = _f64_in(args[2], "pvals", context)
    if ps.shape is not None and Int(py=py_call(b.len, ps.shape)) > 1:
        raise Error("ValueError: multipletests: `pvals` must be 1-D")
    var m = ps.n
    # maxiter (statsmodels :128-134, fdrcorrection_twostage :689-691): read by the two-stage methods only; -1 or
    # None is m stages, a bool is 0 or 1 stages
    var maxiter = m
    if args[5] is not None:
        maxiter = Int(py=py_call(b.int, args[5]))
        if maxiter == -1:
            maxiter = m
    var src = _F64P(unsafe_from_address=ps.address)
    if m > 0 and not _check_sets(src, m, 1, 1, 0):
        raise Error("ValueError: multipletests: `pvals` must include only numbers between 0 and 1.")
    # statsmodels :194-202: no p-values give empty results and NaN corrected alphas
    # final-tab: the portable pow (checks/numerics.mojo `identical_pow64`), not the platform libm's `**`, so the
    # returned alphacSidak is the same word on every host
    var sidak_level = 1.0 - identical_pow64(1.0 - alpha, 1.0 / Float64(m)) if m > 0 else nan[DType.float64]()
    var bonf_level = alpha / Float64(m) if m > 0 else nan[DType.float64]()
    # lane gpu-owed (2026-12-02): RUN is the x_prep image's SC_OP_MULTITEST (x_prep/host/padjust_host.mojo: the
    # gather, the parallel stable sort and the scatter across the host cores; x_prep/padjust_device.mojo: the same
    # stages on the GPU set; core/padjust_words.mojo `mt_sorted_words` the rules in both). Before (lanes api-gaps-tab,
    # devices-gaps-a, merge-wave-11): those stages ran here on the host and device='gpu' was refused.
    var cm = harmonic(m) if method == ADJ_BY else 1.0
    var corrected_words = List[Float64](length=max(m, 1), fill=0.0)
    var mask = List[UInt8](length=max(m, 1), fill=0)
    var status = List[Int64](length=1, fill=0)
    var flags = (1 if is_sorted else 0) | (2 if returnsorted else 0)
    var addresses: List[Int] = [ps.address, Int(corrected_words.unsafe_ptr()), Int(mask.unsafe_ptr()),
                                Int(status.unsafe_ptr())]
    var ints: List[Int] = [m, method, maxiter, flags, Int(bitcast[DType.int64](alpha)), Int(bitcast[DType.int64](cm)),
                           Int(bitcast[DType.int64](sidak_level)), Int(bitcast[DType.int64](bonf_level))]
    var floats = List[Float64]()
    if m > 0:
        var entry = _corrections_entry(context, b)
        with GILReleased(Python()):
            _ = sc_call(entry, SC_OP_MULTITEST, addresses, ints, floats)
        if status[0] != 0:
            # statsmodels fdrcorrection_twostage's assertion (a later stage rejected fewer)
            raise Error("RuntimeError:  oops - should not be here")
    mods.released()
    var shape = Python.tuple(m)
    var corrected = _f64_block(corrected_words, 0, m, shape, mods, context)
    var flat = _py_array(mods.module("array"), "B", mask.unsafe_ptr(), m)
    # statsmodels returns `reject` as a NumPy bool array: a bool view of the mask's bytes when NumPy is installed
    # (it keeps the store alive), else the uint8 Array (lane api-gaps-tab; the Array type has no bool dtype)
    # NumPy is looked up among the loaded modules (no import is attempted; an installed NumPy that the caller has
    # not imported leaves the uint8 Array)
    var reject = PythonObject(None)
    var loaded = Python.import_module("sys").modules
    var numpy = py_call(loaded.get, PythonObject("numpy"))
    if numpy is not None:
        reject = py_call(numpy.frombuffer, flat, numpy.bool_)
    else:
        reject = _xc_array(flat, shape, "<u1", "B", context)
    _ = ps^
    _ = len(status)
    return Python.tuple(reject, corrected, PythonObject(sidak_level), PythonObject(bonf_level))
