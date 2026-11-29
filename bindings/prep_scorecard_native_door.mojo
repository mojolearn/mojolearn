# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The door of the scorecard and inference functions (lane scorecard-1, 2026-11-29), reached from
bindings/prep_owner_native_door.mojo by one range test after every existing prep operation:

  woe_binning                     the optimal WoE binning of every feature against a binary target
  woe_transform                   a binning's WoE, event rate or bin index of every value
  select_features_by_iv           the features whose information value is within [min_iv, max_iv], highest first
  scorecard_points                the points of every bin (pdo_odds, min_max or no scaling)
  scorecard_score                 the score of every row
  population_stability_index      PSI of one variable (bins from the expected sample)
  characteristic_stability_index  CSI of every column
  ks_2samp                        scipy's two-sample Kolmogorov-Smirnov test, per column
  scorecard_ks                    the KS statistic of a score between the events and the non-events
  logistic_inference              statsmodels-style inference on a fitted LogisticRegression

UNPACK: the inputs as float32 (NaN kept where it means missing), the labels as int32 codes (`classical_encode_labels`,
the larger label the event), the parameters as typed words, a fitted binning's arrays from its dict. RUN: ONE call of
the scorecard table (x_prep/scorecard_table.mojo) of the x_prep image the call runs on, with the GIL released.
PACK: dicts of mojolearn Arrays and Python numbers. The only host loops here are over model-sized words (the features
of a table, its bins, the parameters); every loop over records runs in the table's units."""
from std.memory import unsafe_memcpy
from std.math import ceil, floor
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.native_loaded_module_door import NativeModules
from bindings.py_balanced import py_call, py_type, py_get, py_fields, py_setitem, py_contains, py_item
from bindings.classical_arrays_door import classical_address
from bindings.admitted_input_unpack import admit_x, classical_view
from bindings.classical_labels_door import classical_encode_labels
from bindings.prep_classify_common_door import _i32_vector
from bindings.family_common_pack import family_array
from bindings.scaler_lifecycle_native_door import _entries
from bindings.prep_encode_native_door import _default_mode
from bindings.prep_keys_unpack import (
    PREP_OPN_WOE_BINNING, PREP_OPN_WOE_TRANSFORM, PREP_OPN_SELECT_FEATURES_BY_IV, PREP_OPN_SCORECARD_POINTS,
    PREP_OPN_SCORECARD_SCORE, PREP_OPN_POPULATION_STABILITY_INDEX, PREP_OPN_CHARACTERISTIC_STABILITY_INDEX,
    PREP_OPN_KS_2SAMP, PREP_OPN_SCORECARD_KS, PREP_OPN_LOGISTIC_INFERENCE,
)
from core.native_descriptor_abi import NativeDescriptorCall
from core.host_sort64 import host_sort_ids64
from core.neighbors_entry_table import NeighborsEntryKey
from providers.python.function_device_boundary_door import function_device_admit
from x_prep.scorecard_table import (
    SC_OP_BIN_FIT, SC_OP_BIN_APPLY, SC_OP_POINTS, SC_OP_PSI, SC_OP_KS, SC_OP_LOGIT, sc_ops_entry, sc_call,
)
from x_prep.scorecard import (
    SCQ_WORDS, SC_PREBIN_CART, SC_PREBIN_QUANTILE, SC_PREBIN_UNIFORM, SC_TREND_NONE, SC_TREND_ASCENDING,
    SC_TREND_DESCENDING, SC_TREND_PEAK, SC_TREND_VALLEY, SC_TREND_AUTO, SC_TREND_AUTO_ASC_DESC, SC_KIND_NUMERIC,
    SC_KIND_CATEGORICAL, SC_STATUS_OPTIMAL, SC_STATUS_INFEASIBLE, SCO_NBINS, SCO_NSPLITS, SCO_STATUS, SCO_TREND,
    SCO_NCAT, SCO_NVALID, SCO_NPREBINS, SCO_HEAD, SCF_IV, SCF_JS, SCF_HEAD, SC_METRIC_WOE, SC_METRIC_EVENT_RATE,
    SC_METRIC_INDICES, SC_METRIC_SCORE, SC_SCALE_PDO_ODDS, SC_SCALE_MIN_MAX, SC_SCALE_NONE, SC_PSI_QUANTILE,
    SC_PSI_UNIFORM, SC_PSI_GIVEN, SC_KS_TWO_SIDED, SC_KS_LESS, SC_KS_GREATER, SC_KS_AUTO, SC_KS_EXACT, SC_KS_ASYMP,
    SC_KS_OI, SC_KS_OF, SC_COV_NONROBUST, SC_COV_HC0, SC_COV_HC1, SC_LOGIT_SCALARS, sc_rows, sc_oi_stride,
    sc_of_stride, sc_psi_oi_stride, sc_psi_of_stride,
)
from x_prep.scorecard import ScF, sc_logit_conf_int  # lane audit-python: conf_int at another level

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64Ps = MutPointer[Float64, MutUntrackedOrigin]  # core/host_sort64.mojo's key pointer
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]


# ---------------------------------------------------------------- UNPACK helpers


def _repr(value: PythonObject, b: PythonObject) raises -> String:
    return String(py_call(b.repr, value))


def _real(value: PythonObject, fn_name: String, what: String, b: PythonObject) raises -> Float64:
    if py_type(value) is b.bool or py_type(value) is b.str or value is None:
        raise Error("TypeError: " + fn_name + ": " + what + " must be a real number, got " + _repr(value, b))
    return Float64(py=py_call(b.float, value))


def _whole(value: PythonObject, fn_name: String, what: String, b: PythonObject) raises -> Int:
    if py_type(value) is b.bool or py_type(value) is b.float or py_type(value) is b.str or value is None:
        raise Error("TypeError: " + fn_name + ": " + what + " must be an integer, got " + _repr(value, b))
    return Int(py=py_call(b.int, value))


def _word(value: PythonObject, fn_name: String, what: String, choices: String, b: PythonObject) raises -> String:
    if py_type(value) is not b.str:
        raise Error("ValueError: " + fn_name + ": " + what + " must be one of " + choices + ", got " + _repr(value, b))
    return String(value)


def _refuse_set(value: PythonObject, fn_name: String, what: String, why: String) raises:
    if value is not None:
        raise Error("NotImplementedError: " + fn_name + ": " + what + " is not supported (" + why + ")")


def _addr(value: PythonObject) raises -> Int:
    return Int(py=classical_address(value))


def _f32_out(shape: PythonObject, context: PythonObject) raises -> PythonObject:
    return family_array(shape, "<f4", context["output_context"])


def _i32_out(shape: PythonObject, context: PythonObject) raises -> PythonObject:
    return family_array(shape, "<i4", context["output_context"])


@fieldwise_init
struct _Mat(Copyable, Movable):
    """A float32 C-order input held for one call: its array, rows and columns (a 1-D input is one column)."""
    var values: PythonObject
    var rows: Int
    var cols: Int
    var ndim: Int


def _matrix(source: PythonObject, fn_name: String, name: String, finite: Bool, context: PythonObject) raises -> _Mat:
    """A 1-D or 2-D input as float32 C-order words (borrowed when it already is one)."""
    var view = classical_view(source, context, name)
    var nd = Int(py=view.ndim)
    if nd != 1 and nd != 2:
        raise Error("ValueError: " + fn_name + ": " + name + " must be 1-D or 2-D")
    var values = admit_x(view, nd, name, context, admitted=True, finite=finite)
    var rows = Int(py=values.shape[0])
    var cols = Int(py=values.shape[1]) if nd == 2 else 1
    if rows < 1 or cols < 1:
        raise Error("ValueError: " + fn_name + ": " + name + " must not be empty")
    return _Mat(values, rows, cols, nd)


def _scorecard_entry(context: PythonObject, b: PythonObject) raises -> NativeDescriptorCall:
    """The scorecard table of the x_prep image this call runs on: the `(mode, vendor)` the image recorded when it
    published it (`x_prep_scorecard_native_key`), one exact dictionary read of the module's namespace."""
    var entries = _entries(_default_mode(context), context)
    var module = py_item(entries, PythonObject("arena_binding"))
    var key = py_get(py_fields(module), PythonObject("x_prep_scorecard_native_key"))
    if (key is None or py_type(key) is not b.tuple or len(key) != 2 or py_type(key[0]) is not b.int
            or py_type(key[1]) is not b.int):
        raise Error("ImportError: mojolearn: this x_prep binding publishes no scorecard table; rebuild it")
    return sc_ops_entry(NeighborsEntryKey(Int(py=key[0]), Int(py=key[1])))


def _binary_codes(y: PythonObject, n: Int, fn_name: String, context: PythonObject, b: PythonObject) raises -> PythonObject:
    """The int32 codes of a binary target (the larger label is the event, code 1)."""
    var labels = classical_encode_labels(y, context)
    if Int(py=py_call(b.len, labels.classes)) != 2:
        raise Error("ValueError: " + fn_name + ": the target must hold exactly two classes")
    if labels.n != n:
        raise Error("ValueError: " + fn_name + ": X has " + String(n) + " rows but the target has " + String(labels.n))
    return labels.codes


def _copy_f32(src: Int, dst: PythonObject, count: Int) raises:
    if count > 0:
        unsafe_memcpy(dest=_F32P(unsafe_from_address=_addr(dst)), src=_F32P(unsafe_from_address=src), count=count)


def _f32_vector(src: Int, count: Int, context: PythonObject) raises -> PythonObject:
    var out = _f32_out(Python.tuple(count), context)
    _copy_f32(src, out, count)
    return out


def _i32_vector_out(src: Int, count: Int, context: PythonObject) raises -> PythonObject:
    var out = _i32_out(Python.tuple(count), context)
    if count > 0:
        unsafe_memcpy(dest=_I32P(unsafe_from_address=_addr(out)), src=_I32P(unsafe_from_address=src), count=count)
    return out


def _trend_name(code: Int) -> String:
    if code == SC_TREND_ASCENDING:
        return "ascending"
    if code == SC_TREND_DESCENDING:
        return "descending"
    if code == SC_TREND_PEAK:
        return "peak"
    if code == SC_TREND_VALLEY:
        return "valley"
    if code == SC_TREND_AUTO:
        return "auto"
    if code == SC_TREND_AUTO_ASC_DESC:
        return "auto_asc_desc"
    return "none"


# ---------------------------------------------------------------- woe_binning


def _woe_binning(args: PythonObject, context: PythonObject, b: PythonObject) raises -> PythonObject:
    """args = (X, y, dtype, prebinning_method, max_n_prebins, min_prebin_size, min_n_bins, max_n_bins, min_bin_size,
    max_bin_size, min_bin_n_nonevent, max_bin_n_nonevent, min_bin_n_event, max_bin_n_event, monotonic_trend,
    min_event_rate_diff, special_codes, cat_cutoff, divergence, solver, max_pvalue, gamma, user_splits, cat_unknown,
    class_weight, outlier_detector, split_digits, outlier_params, user_splits_fixed, max_pvalue_policy, mip_solver,
    time_limit, verbose, device)."""
    var fn_name = String("woe_binning")
    _refuse_set(args[20], fn_name, "max_pvalue", "the bin p-value constraint needs a statistical test between bins")
    _refuse_set(args[22], fn_name, "user_splits", "the prebins come from prebinning_method")
    _refuse_set(args[23], fn_name, "cat_unknown", "an unseen category is transformed as the missing bin")
    _refuse_set(args[24], fn_name, "class_weight", "the table counts records")
    _refuse_set(args[25], fn_name, "outlier_detector", "no outlier filtering")
    _refuse_set(args[26], fn_name, "split_digits", "splits are float32 words")
    var gamma = _real(args[21], fn_name, "gamma", b)
    if gamma != 0.0:
        raise Error("NotImplementedError: woe_binning: gamma (the IV regularization) must be 0")
    var divergence = _word(args[18], fn_name, "divergence", "'iv'", b)
    if divergence != "iv":
        raise Error("NotImplementedError: woe_binning: divergence must be 'iv' (the objective of the exact merge)")
    var solver = _word(args[19], fn_name, "solver", "'cp', 'mip', 'dp'", b)
    if solver == "ls":
        raise Error("NotImplementedError: woe_binning: solver 'ls' (a local-search heuristic) is not supported; the "
                    "exact solvers 'cp', 'mip' and 'dp' all run the exact dynamic programme")
    if solver != "cp" and solver != "mip" and solver != "dp":
        raise Error("ValueError: woe_binning: solver must be 'cp', 'mip' or 'dp'")
    _refuse_set(args[27], fn_name, "outlier_params", "no outlier filtering")
    _refuse_set(args[28], fn_name, "user_splits_fixed", "the prebins come from prebinning_method")
    var policy = _word(args[29], fn_name, "max_pvalue_policy", "'consecutive', 'all'", b)
    if policy != "consecutive" and policy != "all":
        raise Error("ValueError: woe_binning: max_pvalue_policy must be 'consecutive' or 'all'")
    _ = _word(args[30], fn_name, "mip_solver", "a solver name", b)
    if not (_real(args[31], fn_name, "time_limit", b) > 0.0):
        raise Error("ValueError: woe_binning: time_limit must be positive")
    _ = Bool(py=py_call(b.bool, args[32]))
    var x = _matrix(args[0], fn_name, "X", False, context)
    var n = x.rows
    var d = x.cols
    var codes = _binary_codes(args[1], n, fn_name, context, b)
    # dtype: one word for every feature, or one per feature
    var kinds = _i32_out(Python.tuple(d), context)
    var kp = _I32P(unsafe_from_address=_addr(kinds))
    var has_cat = 0
    var dt = args[2]
    if dt is None or py_type(dt) is b.str:
        var word = String("numerical") if dt is None else String(dt)
        if word != "numerical" and word != "categorical":
            raise Error("ValueError: woe_binning: dtype must be 'numerical', 'categorical' or one of them per feature")
        var kind = SC_KIND_CATEGORICAL if word == "categorical" else SC_KIND_NUMERIC
        for j in range(d):  # small-loop(features: the dtype words)
            kp[j] = Int32(kind)
        has_cat = 1 if kind == SC_KIND_CATEGORICAL else 0
    else:
        if Int(py=py_call(b.len, dt)) != d:
            raise Error("ValueError: woe_binning: dtype must name one type per feature (" + String(d) + ")")
        for j in range(d):  # small-loop(features: the dtype words)
            var w = dt[j]
            if py_type(w) is not b.str or (String(w) != "numerical" and String(w) != "categorical"):
                raise Error("ValueError: woe_binning: every dtype entry must be 'numerical' or 'categorical'")
            if String(w) == "categorical":
                kp[j] = Int32(SC_KIND_CATEGORICAL)
                has_cat = 1
            else:
                kp[j] = Int32(SC_KIND_NUMERIC)
    var method_word = _word(args[3], fn_name, "prebinning_method", "'cart', 'quantile', 'uniform'", b)
    var method = SC_PREBIN_CART
    if method_word == "quantile":
        method = SC_PREBIN_QUANTILE
    elif method_word == "uniform":
        method = SC_PREBIN_UNIFORM
    elif method_word == "mdlp":
        raise Error("NotImplementedError: woe_binning: prebinning_method 'mdlp' is not supported")
    elif method_word != "cart":
        raise Error("ValueError: woe_binning: prebinning_method must be 'cart', 'quantile' or 'uniform'")
    var m_max = _whole(args[4], fn_name, "max_n_prebins", b)
    if m_max < 2 or m_max > 256:
        raise Error("ValueError: woe_binning: max_n_prebins must be an integer in [2, 256]")
    var prebin_size = _real(args[5], fn_name, "min_prebin_size", b)
    if not (prebin_size > 0.0 and prebin_size <= 0.5):
        raise Error("ValueError: woe_binning: min_prebin_size must be in (0, 0.5]")
    var min_prebin = max(Int(ceil(prebin_size * Float64(n))), 1)
    var min_nb = 0
    if args[6] is not None:
        min_nb = _whole(args[6], fn_name, "min_n_bins", b)
        if min_nb < 1:
            raise Error("ValueError: woe_binning: min_n_bins must be a positive integer or None")
    var max_nb = m_max
    if args[7] is not None:
        var v = _whole(args[7], fn_name, "max_n_bins", b)
        if v < 1:
            raise Error("ValueError: woe_binning: max_n_bins must be a positive integer or None")
        if min_nb > v:
            raise Error("ValueError: woe_binning: min_n_bins must be <= max_n_bins")
        max_nb = min(v, m_max)
    var min_bin = 0
    if args[8] is not None:
        var v = _real(args[8], fn_name, "min_bin_size", b)
        if not (v > 0.0 and v <= 0.5):
            raise Error("ValueError: woe_binning: min_bin_size must be in (0, 0.5] or None")
        min_bin = Int(ceil(v * Float64(n)))
    var max_bin = 0
    if args[9] is not None:
        var v = _real(args[9], fn_name, "max_bin_size", b)
        if not (v > 0.0 and v <= 1.0):
            raise Error("ValueError: woe_binning: max_bin_size must be in (0, 1] or None")
        max_bin = max(Int(floor(v * Float64(n))), 1)
        if args[8] is not None and min_bin > max_bin:
            raise Error("ValueError: woe_binning: min_bin_size must be <= max_bin_size")
    var counts = List[Int](length=4, fill=0)
    for c in range(4):  # small-loop(the four count bounds)
        var v = args[10 + c]
        if v is not None:
            var w = _whole(v, fn_name, "min_bin_n_nonevent, max_bin_n_nonevent, min_bin_n_event and max_bin_n_event", b)
            if w < (0 if c % 2 == 0 else 1):
                raise Error("ValueError: woe_binning: min_bin_n_* must be >= 0 and max_bin_n_* >= 1")
            counts[c] = w
    var trend = SC_TREND_NONE
    var tw = args[14]
    if tw is not None:
        var t = _word(tw, fn_name, "monotonic_trend",
                      "'auto', 'auto_asc_desc', 'ascending', 'descending', 'peak', 'valley', None", b)
        if t == "auto":
            trend = SC_TREND_AUTO
        elif t == "auto_asc_desc":
            trend = SC_TREND_AUTO_ASC_DESC
        elif t == "ascending":
            trend = SC_TREND_ASCENDING
        elif t == "descending":
            trend = SC_TREND_DESCENDING
        elif t == "peak":
            trend = SC_TREND_PEAK
        elif t == "valley":
            trend = SC_TREND_VALLEY
        elif t == "concave" or t == "convex" or t == "auto_heuristic" or t == "peak_heuristic" or t == "valley_heuristic":
            raise Error("NotImplementedError: woe_binning: monotonic_trend '" + t + "' is not supported")
        else:
            raise Error("ValueError: woe_binning: monotonic_trend must be 'auto', 'auto_asc_desc', 'ascending', "
                        "'descending', 'peak', 'valley' or None")
    var diff = _real(args[15], fn_name, "min_event_rate_diff", b)
    if not (diff >= 0.0 and diff < 1.0):
        raise Error("ValueError: woe_binning: min_event_rate_diff must be in [0, 1)")
    var special = _f32_out(Python.tuple(1), context)
    var s = 0
    if args[16] is not None:
        if Int(py=py_call(b.len, args[16])) > 0:
            var sv = _matrix(args[16], fn_name, "special_codes", True, context)
            if sv.ndim != 1:
                raise Error("ValueError: woe_binning: special_codes must be a flat list of numbers")
            special = sv.values
            s = sv.rows
    var cat_min = 0
    if args[17] is not None:
        var v = _real(args[17], fn_name, "cat_cutoff", b)
        if not (v > 0.0 and v <= 1.0):
            raise Error("ValueError: woe_binning: cat_cutoff must be in (0, 1] or None")
        cat_min = Int(ceil(v * Float64(n)))
    var bmax = max_nb
    var oi_n = d * sc_oi_stride(bmax)
    var of_n = d * sc_of_stride(bmax)
    var outi = _i32_out(Python.tuple(oi_n), context)
    var outf = _f32_out(Python.tuple(of_n), context)
    var cwords = d * n if has_cat != 0 else 1
    var cv = _f32_out(Python.tuple(cwords), context)
    var cb = _i32_out(Python.tuple(cwords), context)
    var entry = _scorecard_entry(context, b)
    var addresses: List[Int] = [_addr(x.values), _addr(codes), _addr(kinds), _addr(special), _addr(outi),
                                _addr(outf), _addr(cv), _addr(cb)]
    var ints: List[Int] = [n, d, s, method, m_max, min_prebin, min_bin, max_bin, min_nb, max_nb, trend, counts[2],
                           counts[0], cat_min, has_cat, counts[3], counts[1]]
    var floats: List[Float64] = [diff]
    with GILReleased(Python()):
        _ = sc_call(entry, SC_OP_BIN_FIT, addresses, ints, floats)
    _ = x^
    _ = codes
    # PACK: the per-feature views of the table (model-sized copies), and the raw words woe_transform reads back
    var rows = sc_rows(bmax)
    var oi = _I32P(unsafe_from_address=_addr(outi))
    var of_ = _F32P(unsafe_from_address=_addr(outf))
    var cnt = _i32_out(Python.tuple(d, rows), context)
    var ev = _i32_out(Python.tuple(d, rows), context)
    var nev = _i32_out(Python.tuple(d, rows), context)
    var er = _f32_out(Python.tuple(d, rows), context)
    var woe = _f32_out(Python.tuple(d, rows), context)
    var iv = _f32_out(Python.tuple(d, rows), context)
    var js = _f32_out(Python.tuple(d, rows), context)
    var nbins = _i32_out(Python.tuple(d), context)
    var nprebins = _i32_out(Python.tuple(d), context)
    var nvalid = _i32_out(Python.tuple(d), context)
    var total_iv = _f32_out(Python.tuple(d), context)
    var total_js = _f32_out(Python.tuple(d), context)
    var pc = _I32P(unsafe_from_address=_addr(cnt))
    var pe = _I32P(unsafe_from_address=_addr(ev))
    var pn = _I32P(unsafe_from_address=_addr(nev))
    var per = _F32P(unsafe_from_address=_addr(er))
    var pw = _F32P(unsafe_from_address=_addr(woe))
    var pi = _F32P(unsafe_from_address=_addr(iv))
    var pj = _F32P(unsafe_from_address=_addr(js))
    var pnb = _I32P(unsafe_from_address=_addr(nbins))
    var ppb = _I32P(unsafe_from_address=_addr(nprebins))
    var pnv = _I32P(unsafe_from_address=_addr(nvalid))
    var piv = _F32P(unsafe_from_address=_addr(total_iv))
    var pjs = _F32P(unsafe_from_address=_addr(total_js))
    var splits = Python.list()
    var categories = Python.list()
    var category_bins = Python.list()
    var status = Python.list()
    var trends = Python.list()
    var dtypes = Python.list()
    var cvp = _F32P(unsafe_from_address=_addr(cv))
    var cbp = _I32P(unsafe_from_address=_addr(cb))
    for j in range(d):  # small-loop(features: the binning table's rows, model-sized)
        var hi = oi + j * sc_oi_stride(bmax)
        var hf = of_ + j * sc_of_stride(bmax)
        for r in range(rows):  # small-loop(bins: the table's rows)
            pc[j * rows + r] = hi[SCO_HEAD + 3 * r]
            pe[j * rows + r] = hi[SCO_HEAD + 3 * r + 1]
            pn[j * rows + r] = hi[SCO_HEAD + 3 * r + 2]
            per[j * rows + r] = hf[SCF_HEAD + bmax + 4 * r]
            pw[j * rows + r] = hf[SCF_HEAD + bmax + 4 * r + 1]
            pi[j * rows + r] = hf[SCF_HEAD + bmax + 4 * r + 2]
            pj[j * rows + r] = hf[SCF_HEAD + bmax + 4 * r + 3]
        pnb[j] = hi[SCO_NBINS]
        ppb[j] = hi[SCO_NPREBINS]
        pnv[j] = hi[SCO_NVALID]
        piv[j] = hf[SCF_IV]
        pjs[j] = hf[SCF_JS]
        var cat = Int(kp[j]) == SC_KIND_CATEGORICAL
        _ = dtypes.append(PythonObject(String("categorical") if cat else String("numerical")))
        _ = splits.append(_f32_vector(Int(hf) + 4 * SCF_HEAD, Int(hi[SCO_NSPLITS]), context))
        var nc = Int(hi[SCO_NCAT]) if cat else 0
        _ = categories.append(_f32_vector(Int(cvp) + 4 * (j * n), nc, context))
        _ = category_bins.append(_i32_vector_out(Int(cbp) + 4 * (j * n), nc, context))
        var st = Int(hi[SCO_STATUS])
        var st_word = String("NO_VALUES")
        if st == SC_STATUS_OPTIMAL:
            st_word = String("OPTIMAL")
        elif st == SC_STATUS_INFEASIBLE:
            st_word = String("INFEASIBLE")
        _ = status.append(PythonObject(st_word))
        _ = trends.append(PythonObject(_trend_name(Int(hi[SCO_TREND]))))
    # perf-audit-12: the fitted category tables are kept at the widest feature's category count, not the fit's row
    # count: every transform / score uploads d x stride words of each (x_prep/scorecard_device.mojo
    # `sc_bin_apply_device`) and reads only the first NCAT of a feature's (x_prep/scorecard.mojo `sc_bin_row`).
    var cstride_kept = 0
    if has_cat != 0:
        var cmax = 1
        for j in range(d):  # small-loop(features: their category counts, model-sized)
            if Int(kp[j]) == SC_KIND_CATEGORICAL:
                cmax = max(cmax, Int(oi[j * sc_oi_stride(bmax) + SCO_NCAT]))
        cstride_kept = cmax
        var cv_kept = _f32_out(Python.tuple(d * cmax), context)
        var cb_kept = _i32_out(Python.tuple(d * cmax), context)
        var kvp = _F32P(unsafe_from_address=_addr(cv_kept))
        var kbp = _I32P(unsafe_from_address=_addr(cb_kept))
        for j in range(d):  # small-loop(features: one row copy each, model-sized)
            var nc = Int(oi[j * sc_oi_stride(bmax) + SCO_NCAT]) if Int(kp[j]) == SC_KIND_CATEGORICAL else 0
            if nc > 0:
                unsafe_memcpy(dest=kvp + j * cmax, src=cvp + j * n, count=nc)
                unsafe_memcpy(dest=kbp + j * cmax, src=cbp + j * n, count=nc)
            for c in range(nc, cmax):  # small-loop(the row's unused words: written, never read)
                kvp[j * cmax + c] = Float32(0.0)
                kbp[j * cmax + c] = Int32(0)
        cv = cv_kept
        cb = cb_kept
    var result = Python.dict()
    py_setitem(result, "n_features", PythonObject(d))
    py_setitem(result, "max_n_bins", PythonObject(bmax))
    py_setitem(result, "dtype", dtypes)
    py_setitem(result, "n_bins", nbins)
    py_setitem(result, "n_prebins", nprebins)
    py_setitem(result, "n_valid", nvalid)
    py_setitem(result, "splits", splits)
    py_setitem(result, "categories", categories)
    py_setitem(result, "category_bins", category_bins)
    py_setitem(result, "status", status)
    py_setitem(result, "monotonic_trend", trends)
    py_setitem(result, "count", cnt)
    py_setitem(result, "event", ev)
    py_setitem(result, "non_event", nev)
    py_setitem(result, "event_rate", er)
    py_setitem(result, "woe", woe)
    py_setitem(result, "iv", iv)
    py_setitem(result, "js", js)
    py_setitem(result, "total_iv", total_iv)
    py_setitem(result, "total_js", total_js)
    py_setitem(result, "_table_int", outi)
    py_setitem(result, "_table_float", outf)
    py_setitem(result, "_kinds", kinds)
    py_setitem(result, "_special", special)
    py_setitem(result, "_n_special", PythonObject(s))
    py_setitem(result, "_categories", cv)
    py_setitem(result, "_category_bins", cb)
    py_setitem(result, "_cstride", PythonObject(cstride_kept))
    return result


# ---------------------------------------------------------------- a fitted binning, read back


@fieldwise_init
struct _Binning(Movable):
    var d: Int
    var bmax: Int
    var s: Int
    var cstride: Int
    var bi: PythonObject
    var bf: PythonObject
    var kinds: PythonObject
    var special: PythonObject
    var cv: PythonObject
    var cb: PythonObject


def _binning(value: PythonObject, fn_name: String, context: PythonObject, b: PythonObject) raises -> _Binning:
    """UNPACK of a woe_binning result: its raw words, checked against their stated sizes."""
    if py_type(value) is not b.dict or not py_contains(value, PythonObject("_table_int")):
        raise Error("TypeError: " + fn_name + ": binning must be the dict woe_binning returned")
    var d = _whole(py_item(value, PythonObject("n_features")), fn_name, "binning['n_features']", b)
    var bmax = _whole(py_item(value, PythonObject("max_n_bins")), fn_name, "binning['max_n_bins']", b)
    var s = _whole(py_item(value, PythonObject("_n_special")), fn_name, "binning['_n_special']", b)
    var cstride = _whole(py_item(value, PythonObject("_cstride")), fn_name, "binning['_cstride']", b)
    var bi = _i32_vector(py_item(value, PythonObject("_table_int")), "binning['_table_int']", context)
    var bf = admit_x(py_item(value, PythonObject("_table_float")), 1, "binning['_table_float']", context, finite=False)
    var kinds = _i32_vector(py_item(value, PythonObject("_kinds")), "binning['_kinds']", context)
    var special = admit_x(py_item(value, PythonObject("_special")), 1, "binning['_special']", context, finite=False)
    var cv = admit_x(py_item(value, PythonObject("_categories")), 1, "binning['_categories']", context, finite=False)
    var cb = _i32_vector(py_item(value, PythonObject("_category_bins")), "binning['_category_bins']", context)
    if (d < 1 or bmax < 1 or s < 0 or cstride < 0 or Int(py=bi.size) != d * sc_oi_stride(bmax)
            or Int(py=bf.size) != d * sc_of_stride(bmax) or Int(py=kinds.size) != d or Int(py=special.size) < max(s, 1)
            or Int(py=cv.size) < max(d * cstride, 1) or Int(py=cb.size) < max(d * cstride, 1)):
        raise Error("ValueError: " + fn_name + ": binning's arrays do not match its sizes")
    return _Binning(d, bmax, s, cstride, bi, bf, kinds, special, cv, cb)


def _check_width(x: _Mat, bn: _Binning, fn_name: String) raises:
    if x.cols != bn.d:
        raise Error("ValueError: " + fn_name + ": X has " + String(x.cols) + " features, the binning has "
                    + String(bn.d))


def _woe_transform(args: PythonObject, context: PythonObject, b: PythonObject) raises -> PythonObject:
    """args = (X, binning, metric, metric_special, metric_missing, show_digits, check_input, device)."""
    var fn_name = String("woe_transform")
    var bn = _binning(args[1], fn_name, context, b)
    var metric_word = _word(args[2], fn_name, "metric", "'woe', 'event_rate', 'indices'", b)
    var metric = SC_METRIC_WOE
    if metric_word == "event_rate":
        metric = SC_METRIC_EVENT_RATE
    elif metric_word == "indices":
        metric = SC_METRIC_INDICES
    elif metric_word == "bins":
        raise Error("NotImplementedError: woe_transform: metric 'bins' (the bins' text labels) is not supported; use "
                    "'indices'")
    elif metric_word != "woe":
        raise Error("ValueError: woe_transform: metric must be 'woe', 'event_rate' or 'indices'")
    var consts = List[Float64](length=2, fill=0.0)
    var given = List[Int](length=2, fill=1)
    for c in range(2):  # small-loop(metric_special, metric_missing)
        var v = args[3 + c]
        if py_type(v) is b.str:
            if String(v) != "empirical":
                raise Error("ValueError: woe_transform: metric_special and metric_missing must be a number or "
                            "'empirical'")
            given[c] = 0
        else:
            consts[c] = _real(v, fn_name, "metric_special and metric_missing", b)
    _ = _whole(args[5], fn_name, "show_digits", b)
    _ = Bool(py=py_call(b.bool, args[6]))
    var x = _matrix(args[0], fn_name, "X", False, context)
    _check_width(x, bn, fn_name)
    var rows = x.rows
    var out_f = PythonObject(None)
    var out_i = PythonObject(None)
    var fa = 0
    var ia = 0
    var shape = Python.tuple(rows, bn.d) if x.ndim == 2 else Python.tuple(rows)
    if metric == SC_METRIC_INDICES:
        out_i = _i32_out(shape, context)
        ia = _addr(out_i)
    else:
        out_f = _f32_out(shape, context)
        fa = _addr(out_f)
    var entry = _scorecard_entry(context, b)
    var addresses: List[Int] = [_addr(x.values), _addr(bn.kinds), _addr(bn.special), _addr(bn.bi), _addr(bn.bf),
                                _addr(bn.cv), _addr(bn.cb), 0, fa, ia]
    var ints: List[Int] = [rows, bn.d, bn.s, bn.bmax, bn.cstride, metric, given[0], given[1]]
    var floats: List[Float64] = [consts[0], consts[1], 0.0]
    with GILReleased(Python()):
        _ = sc_call(entry, SC_OP_BIN_APPLY, addresses, ints, floats)
    _ = x^
    _ = bn^
    if metric == SC_METRIC_INDICES:
        return out_i
    return out_f


def _select_by_iv(args: PythonObject, context: PythonObject, b: PythonObject) raises -> PythonObject:
    """args = (binning, min_iv, max_iv, top, device): the feature indices, highest IV first (a tie by the lower
    index), a model-sized selection over the binning's d totals.

    HOST-ONLY BY DECISION (orchestrator, lane devices-gaps-a 2026-11-29): the selection is a read of a fitted binning
    (d IV totals, no data), so it has no device route; an explicit device='gpu' is refused by name
    (`function_device_admit` with no GPU implementation), 'cpu' and None run this host step; its identity lane is
    declared one-sided (tools/identity_lanes/functions_scorecard.py)."""
    var fn_name = String("select_features_by_iv")
    if args[4] is not None:
        _ = function_device_admit(args[4], fn_name, False, True, context, b)
    var bn = _binning(args[0], fn_name, context, b)
    var lo = _real(args[1], fn_name, "min_iv", b)
    var has_hi = args[2] is not None
    var hi = _real(args[2], fn_name, "max_iv", b) if has_hi else 0.0
    var top = bn.d
    if args[3] is not None:
        top = _whole(args[3], fn_name, "top", b)
        if top < 1:
            raise Error("ValueError: select_features_by_iv: top must be a positive integer or None")
    var bf = _F32P(unsafe_from_address=_addr(bn.bf))
    var keep = List[Int]()
    for j in range(bn.d):  # small-loop(features: the binning's IV totals)
        var v = Float64(bf[j * sc_of_stride(bn.bmax) + SCF_IV])
        if v >= lo and (not has_hi or v <= hi):
            keep.append(j)
    # highest IV first, a tie by the lower index: the host's stable sort of the negated IVs (ascending (key, position),
    # positions ascending in the feature index). perf-audit-12: an O(d^2) serial insertion sort before; the same
    # order (the kept IVs hold no NaN: the range test above drops one).
    var kept = len(keep)
    var neg = List[Float64](length=max(kept, 1), fill=0.0)
    for a in range(kept):  # small-loop(features: the kept IVs, gathered once)
        neg[a] = -Float64(bf[keep[a] * sc_of_stride(bn.bmax) + SCF_IV])
    var order = host_sort_ids64(_F64Ps(unsafe_from_address=Int(neg.unsafe_ptr())), kept)
    var count = min(kept, top)
    var out = _i32_out(Python.tuple(count), context)
    var op = _I32P(unsafe_from_address=_addr(out))
    for a in range(count):  # small-loop(features)
        op[a] = Int32(keep[order[a]])
    _ = len(neg)
    _ = bn^
    return out


# ---------------------------------------------------------------- scorecard points and scores


def _scorecard_points(args: PythonObject, context: PythonObject, b: PythonObject) raises -> PythonObject:
    """args = (binning, coef, intercept, scaling_method, scaling_method_params, intercept_based, reverse_scorecard,
    rounding, device)."""
    var fn_name = String("scorecard_points")
    var bn = _binning(args[0], fn_name, context, b)
    var coef = _matrix(args[1], fn_name, "coef", True, context)
    if coef.rows * coef.cols != bn.d or (coef.ndim == 2 and coef.rows != 1):
        raise Error("ValueError: scorecard_points: coef must hold one coefficient per binned feature (" + String(bn.d)
                    + "), as an (n_features,) or (1, n_features) array")
    var icpt = Float64(0.0)
    var iv = args[2]
    if not Bool(py=py_call(b.hasattr, iv, PythonObject("__len__"))):
        # a number (a Python or NumPy scalar)
        icpt = _real(iv, fn_name, "intercept", b)
    else:
        var im = _matrix(iv, fn_name, "intercept", True, context)
        if im.rows * im.cols != 1:
            raise Error("ValueError: scorecard_points: intercept must be a number or a one-element array")
        icpt = Float64(_F32P(unsafe_from_address=_addr(im.values))[0])
    var method = SC_SCALE_NONE
    var pdo = 0.0
    var odds = 1.0
    var pts0 = 0.0
    var smin = 0.0
    var smax = 0.0
    var params = args[4]
    if args[3] is None and params is not None:
        raise Error("ValueError: scorecard_points: scaling_method_params needs a scaling_method")
    if args[3] is not None:
        var mw = _word(args[3], fn_name, "scaling_method", "'pdo_odds', 'min_max', None", b)
        if params is not None and py_type(params) is not b.dict:
            raise Error("TypeError: scorecard_points: scaling_method_params must be a dict or None")
        if mw == "pdo_odds":
            method = SC_SCALE_PDO_ODDS
            pdo = 20.0
            odds = 50.0
            pts0 = 600.0
            if params is not None:
                var v_pdo = py_get(params, PythonObject("pdo"))
                if v_pdo is not None:
                    pdo = _real(v_pdo, fn_name, "pdo", b)
                var v_odds = py_get(params, PythonObject("odds"))
                if v_odds is not None:
                    odds = _real(v_odds, fn_name, "odds", b)
                var v_pts = py_get(params, PythonObject("scorecard_points"))
                if v_pts is not None:
                    pts0 = _real(v_pts, fn_name, "scorecard_points", b)
            if not (pdo > 0.0) or not (odds > 0.0):
                raise Error("ValueError: scorecard_points: pdo and odds must be positive")
        elif mw == "min_max":
            method = SC_SCALE_MIN_MAX
            if params is None or not py_contains(params, PythonObject("min")) or not py_contains(params, PythonObject("max")):
                raise Error("ValueError: scorecard_points: min_max scaling needs scaling_method_params "
                            "{'min': ..., 'max': ...}")
            smin = _real(py_item(params, PythonObject("min")), fn_name, "min", b)
            smax = _real(py_item(params, PythonObject("max")), fn_name, "max", b)
            if not (smin < smax):
                raise Error("ValueError: scorecard_points: min must be < max")
        else:
            raise Error("ValueError: scorecard_points: scaling_method must be 'pdo_odds', 'min_max' or None")
    var ibased = Bool(py=py_call(b.bool, args[5]))
    var reverse = Bool(py=py_call(b.bool, args[6]))
    var rounding = Bool(py=py_call(b.bool, args[7]))
    var rows = sc_rows(bn.bmax)
    var points = _f32_out(Python.tuple(bn.d, rows), context)
    var scale = _f32_out(Python.tuple(5), context)
    var entry = _scorecard_entry(context, b)
    var addresses: List[Int] = [_addr(bn.kinds), _addr(bn.bi), _addr(bn.bf), _addr(coef.values), _addr(points),
                                _addr(scale)]
    var ints: List[Int] = [bn.d, bn.bmax, method, Int(ibased), Int(reverse), Int(rounding)]
    var floats: List[Float64] = [icpt, pdo, odds, pts0, smin, smax]
    with GILReleased(Python()):
        _ = sc_call(entry, SC_OP_POINTS, addresses, ints, floats)
    _ = coef^
    _ = bn^
    var sp = _F32P(unsafe_from_address=_addr(scale))
    var result = Python.dict()
    py_setitem(result, "points", points)
    py_setitem(result, "factor", PythonObject(Float64(sp[0])))
    py_setitem(result, "offset", PythonObject(Float64(sp[1])))
    py_setitem(result, "min_log_odds", PythonObject(Float64(sp[2])))
    py_setitem(result, "max_log_odds", PythonObject(Float64(sp[3])))
    py_setitem(result, "intercept_points", PythonObject(Float64(sp[4])))
    py_setitem(result, "scaling_method", args[3])
    py_setitem(result, "_scale", scale)
    return result


def _scorecard_score(args: PythonObject, context: PythonObject, b: PythonObject) raises -> PythonObject:
    """args = (X, binning, points, device)."""
    var fn_name = String("scorecard_score")
    var bn = _binning(args[1], fn_name, context, b)
    var pv = args[2]
    if py_type(pv) is not b.dict or not py_contains(pv, PythonObject("_scale")):
        raise Error("TypeError: scorecard_score: points must be the dict scorecard_points returned")
    var points = admit_x(py_item(pv, PythonObject("points")), 2, "points['points']", context, finite=False)
    var scale = admit_x(py_item(pv, PythonObject("_scale")), 1, "points['_scale']", context, finite=False)
    if Int(py=points.size) != bn.d * sc_rows(bn.bmax) or Int(py=scale.size) != 5:
        raise Error("ValueError: scorecard_score: points do not belong to this binning")
    var x = _matrix(args[0], fn_name, "X", False, context)
    _check_width(x, bn, fn_name)
    var out = _f32_out(Python.tuple(x.rows), context)
    var base_pts = Float64(_F32P(unsafe_from_address=_addr(scale))[4])
    var entry = _scorecard_entry(context, b)
    var addresses: List[Int] = [_addr(x.values), _addr(bn.kinds), _addr(bn.special), _addr(bn.bi), _addr(bn.bf),
                                _addr(bn.cv), _addr(bn.cb), _addr(points), _addr(out), 0]
    var ints: List[Int] = [x.rows, bn.d, bn.s, bn.bmax, bn.cstride, SC_METRIC_SCORE, 1, 1]
    var floats: List[Float64] = [0.0, 0.0, base_pts]
    with GILReleased(Python()):
        _ = sc_call(entry, SC_OP_BIN_APPLY, addresses, ints, floats)
    _ = x^
    _ = bn^
    _ = points
    _ = scale
    return out


# ---------------------------------------------------------------- PSI and CSI


def _stability(args: PythonObject, columns: Bool, context: PythonObject, b: PythonObject) raises -> PythonObject:
    """args = (expected, actual, bins, strategy, eps, device). `columns`: CSI, one index per column of 2-D samples;
    else PSI of one 1-D variable."""
    var fn_name = String("characteristic_stability_index") if columns else String("population_stability_index")
    var e = _matrix(args[0], fn_name, "expected", False, context)
    var a = _matrix(args[1], fn_name, "actual", False, context)
    if columns:
        if e.ndim != 2 or a.ndim != 2 or e.cols != a.cols:
            raise Error("ValueError: characteristic_stability_index: expected and actual must be 2-D with the same "
                        "columns")
    elif e.ndim != 1 or a.ndim != 1:
        raise Error("ValueError: population_stability_index: expected and actual must be 1-D; use "
                    "characteristic_stability_index for columns")
    var d = e.cols
    var strategy = _word(args[3], fn_name, "strategy", "'quantile', 'uniform'", b)
    var method = SC_PSI_QUANTILE
    if strategy == "uniform":
        method = SC_PSI_UNIFORM
    elif strategy != "quantile":
        raise Error("ValueError: " + fn_name + ": strategy must be 'quantile' or 'uniform'")
    var nb = 10
    var given = _f32_out(Python.tuple(1), context)
    var ngiven = 0
    var bins = args[2]
    if py_type(bins) is b.int:
        nb = _whole(bins, fn_name, "bins", b)
        if nb < 2:
            raise Error("ValueError: " + fn_name + ": bins must be an integer >= 2 or 1-D interior edges")
    else:
        var g = _matrix(bins, fn_name, "bins", True, context)
        if g.ndim != 1:
            raise Error("ValueError: " + fn_name + ": bins edges must be 1-D")
        given = g.values
        ngiven = g.rows
        nb = ngiven + 1
        method = SC_PSI_GIVEN
    var eps = _real(args[4], fn_name, "eps", b)
    if not (eps > 0.0 and eps < 1.0):
        raise Error("ValueError: " + fn_name + ": eps must be in (0, 1)")
    var outi = _i32_out(Python.tuple(d * sc_psi_oi_stride(nb)), context)
    var outf = _f32_out(Python.tuple(d * sc_psi_of_stride(nb)), context)
    var entry = _scorecard_entry(context, b)
    var addresses: List[Int] = [_addr(e.values), _addr(a.values), _addr(given), _addr(outi), _addr(outf)]
    var ints: List[Int] = [e.rows, a.rows, d, nb, method, ngiven]
    var floats: List[Float64] = [eps]
    with GILReleased(Python()):
        _ = sc_call(entry, SC_OP_PSI, addresses, ints, floats)
    _ = e^
    _ = a^
    _ = given
    var oi = _I32P(unsafe_from_address=_addr(outi))
    var of_ = _F32P(unsafe_from_address=_addr(outf))
    for j in range(d):  # small-loop(columns: the status words)
        if Int(oi[j * sc_psi_oi_stride(nb) + 1]) != 0:
            raise Error("ValueError: " + fn_name + ": bins edges must be strictly increasing")
    var result = Python.dict()
    if not columns:
        var ne_ = Int(oi[0])
        var nbins = ne_ + 1
        # the rows: the nbins bins, then the missing row (row nb of the words)
        var ec = _i32_out(Python.tuple(nbins + 1), context)
        var ac = _i32_out(Python.tuple(nbins + 1), context)
        var ep = _f32_out(Python.tuple(nbins + 1), context)
        var ap = _f32_out(Python.tuple(nbins + 1), context)
        var co = _f32_out(Python.tuple(nbins + 1), context)
        var pec = _I32P(unsafe_from_address=_addr(ec))
        var pac = _I32P(unsafe_from_address=_addr(ac))
        var pep = _F32P(unsafe_from_address=_addr(ep))
        var pap = _F32P(unsafe_from_address=_addr(ap))
        var pco = _F32P(unsafe_from_address=_addr(co))
        for r in range(nbins + 1):  # small-loop(bins)
            var src = r if r < nbins else nb
            pec[r] = oi[2 + src]
            pac[r] = oi[2 + (nb + 1) + src]
            pep[r] = of_[4 + nb + src]
            pap[r] = of_[4 + nb + (nb + 1) + src]
            pco[r] = of_[4 + nb + 2 * (nb + 1) + src]
        py_setitem(result, "psi", PythonObject(Float64(of_[0])))
        py_setitem(result, "edges", _f32_vector(Int(of_) + 16, ne_, context))
        py_setitem(result, "expected_count", ec)
        py_setitem(result, "actual_count", ac)
        py_setitem(result, "expected_pct", ep)
        py_setitem(result, "actual_pct", ap)
        py_setitem(result, "contribution", co)
        _ = outi^
        _ = outf^
        return result
    var csi = _f32_out(Python.tuple(d), context)
    var nbin = _i32_out(Python.tuple(d), context)
    var ec = _i32_out(Python.tuple(d, nb + 1), context)
    var ac = _i32_out(Python.tuple(d, nb + 1), context)
    var ep = _f32_out(Python.tuple(d, nb + 1), context)
    var ap = _f32_out(Python.tuple(d, nb + 1), context)
    var co = _f32_out(Python.tuple(d, nb + 1), context)
    var edges = Python.list()
    var pcs = _F32P(unsafe_from_address=_addr(csi))
    var pnb = _I32P(unsafe_from_address=_addr(nbin))
    var pec = _I32P(unsafe_from_address=_addr(ec))
    var pac = _I32P(unsafe_from_address=_addr(ac))
    var pep = _F32P(unsafe_from_address=_addr(ep))
    var pap = _F32P(unsafe_from_address=_addr(ap))
    var pco = _F32P(unsafe_from_address=_addr(co))
    for j in range(d):  # small-loop(columns: the tables, model-sized)
        var hi = oi + j * sc_psi_oi_stride(nb)
        var hf = of_ + j * sc_psi_of_stride(nb)
        pcs[j] = hf[0]
        pnb[j] = Int32(Int(hi[0]) + 1)
        _ = edges.append(_f32_vector(Int(hf) + 16, Int(hi[0]), context))
        for r in range(nb + 1):  # small-loop(bins)
            pec[j * (nb + 1) + r] = hi[2 + r]
            pac[j * (nb + 1) + r] = hi[2 + (nb + 1) + r]
            pep[j * (nb + 1) + r] = hf[4 + nb + r]
            pap[j * (nb + 1) + r] = hf[4 + nb + (nb + 1) + r]
            pco[j * (nb + 1) + r] = hf[4 + nb + 2 * (nb + 1) + r]
    py_setitem(result, "csi", csi)
    py_setitem(result, "n_bins", nbin)
    py_setitem(result, "edges", edges)
    py_setitem(result, "expected_count", ec)
    py_setitem(result, "actual_count", ac)
    py_setitem(result, "expected_pct", ep)
    py_setitem(result, "actual_pct", ap)
    py_setitem(result, "contribution", co)
    _ = outi^
    _ = outf^
    return result


# ---------------------------------------------------------------- KS


def _ks_result(cls: PythonObject, stat: PythonObject, pvalue: PythonObject, location: PythonObject,
               sign: PythonObject, b: PythonObject) raises -> PythonObject:
    """SciPy's KstestResult form: the 2-tuple (statistic, pvalue) of the result class the caller passed, built by
    tuple.__new__ (no Python __init__ runs), with statistic, pvalue, statistic_location and statistic_sign set in
    its instance dictionary."""
    if py_type(cls) is not b.type:
        raise Error("TypeError: ks_2samp: the result class must be a class")
    var result = py_call(b.tuple.__new__, cls, Python.tuple(stat, pvalue))
    var fields = py_fields(result)
    py_setitem(fields, "statistic", stat)
    py_setitem(fields, "pvalue", pvalue)
    py_setitem(fields, "statistic_location", location)
    py_setitem(fields, "statistic_sign", sign)
    return result


def _ks_pack(outi: PythonObject, outf: PythonObject, d: Int, scalar: Bool, cls: PythonObject, context: PythonObject,
             b: PythonObject) raises -> PythonObject:
    var oi = _I32P(unsafe_from_address=_addr(outi))
    var of_ = _F32P(unsafe_from_address=_addr(outf))
    if scalar:
        return _ks_result(cls, PythonObject(Float64(of_[0])), PythonObject(Float64(of_[1])),
                          PythonObject(Float64(of_[2])), PythonObject(Int(oi[0])), b)
    var st = _f32_out(Python.tuple(d), context)
    var pv = _f32_out(Python.tuple(d), context)
    var lc = _f32_out(Python.tuple(d), context)
    var sg = _i32_out(Python.tuple(d), context)
    var pst = _F32P(unsafe_from_address=_addr(st))
    var ppv = _F32P(unsafe_from_address=_addr(pv))
    var plc = _F32P(unsafe_from_address=_addr(lc))
    var psg = _I32P(unsafe_from_address=_addr(sg))
    for j in range(d):  # small-loop(columns: the results)
        pst[j] = of_[j * SC_KS_OF]
        ppv[j] = of_[j * SC_KS_OF + 1]
        plc[j] = of_[j * SC_KS_OF + 2]
        psg[j] = oi[j * SC_KS_OI]
    return _ks_result(cls, st, pv, lc, sg, b)


def _ks_2samp(args: PythonObject, context: PythonObject, b: PythonObject) raises -> PythonObject:
    """args = (data1, data2, alternative, method, axis, nan_policy, keepdims, the KstestResult class, device)."""
    var fn_name = String("ks_2samp")
    var alt_word = _word(args[2], fn_name, "alternative", "'two-sided', 'less', 'greater'", b)
    # SciPy _stats_py.py:8047-8048: the first letter, any case, names the alternative
    var alt_low = alt_word.lower()
    if alt_low.startswith("t"):
        alt_word = "two-sided"
    elif alt_low.startswith("g"):
        alt_word = "greater"
    elif alt_low.startswith("l"):
        alt_word = "less"
    var alternative = SC_KS_TWO_SIDED
    if alt_word == "less":
        alternative = SC_KS_LESS
    elif alt_word == "greater":
        alternative = SC_KS_GREATER
    elif alt_word != "two-sided":
        raise Error("ValueError: ks_2samp: alternative must be 'two-sided', 'less' or 'greater'")
    if py_type(args[7]) is not b.type:
        raise Error("TypeError: ks_2samp: the result class must be a class")
    var mw = _word(args[3], fn_name, "method", "'auto', 'exact', 'asymp'", b)
    var method = SC_KS_AUTO
    if mw == "exact":
        method = SC_KS_EXACT
    elif mw == "asymp":
        method = SC_KS_ASYMP
    elif mw != "auto":
        raise Error("ValueError: ks_2samp: method must be 'auto', 'exact' or 'asymp'")
    var axis = _whole(args[4], fn_name, "axis", b)
    var policy = _word(args[5], fn_name, "nan_policy", "'propagate', 'raise'", b)
    if policy == "omit":
        raise Error("NotImplementedError: ks_2samp: nan_policy 'omit' is not supported")
    if policy != "propagate" and policy != "raise":
        raise Error("ValueError: ks_2samp: nan_policy must be 'propagate' or 'raise'")
    if Bool(py=py_call(b.bool, args[6])):
        raise Error("NotImplementedError: ks_2samp: keepdims=True is not supported")
    var s1 = _matrix(args[0], fn_name, "data1", False, context)
    var s2 = _matrix(args[1], fn_name, "data2", False, context)
    if s1.ndim != s2.ndim or s1.cols != s2.cols:
        raise Error("ValueError: ks_2samp: data1 and data2 must both be 1-D, or 2-D with the same columns")
    if (s1.ndim == 1 and axis != 0 and axis != -1) or (s1.ndim == 2 and axis != 0 and axis != -2):
        raise Error("NotImplementedError: ks_2samp: only axis=0 (the samples along the rows) is supported")
    var d = s1.cols
    var outi = _i32_out(Python.tuple(d * SC_KS_OI), context)
    var outf = _f32_out(Python.tuple(d * SC_KS_OF), context)
    var entry = _scorecard_entry(context, b)
    var addresses: List[Int] = [_addr(s1.values), _addr(s2.values), _addr(outi), _addr(outf)]
    var ints: List[Int] = [s1.rows, s2.rows, d, alternative, method, 0]
    var floats = List[Float64]()
    with GILReleased(Python()):
        _ = sc_call(entry, SC_OP_KS, addresses, ints, floats)
    _ = s1^
    _ = s2^
    if policy == "raise":
        var oi = _I32P(unsafe_from_address=_addr(outi))
        for j in range(d):  # small-loop(columns: the NaN words)
            if Int(oi[j * SC_KS_OI + 1]) == -1:
                raise Error("ValueError: ks_2samp: the input contains NaN")
    return _ks_pack(outi, outf, d, s1.ndim == 1, args[7], context, b)


def _scorecard_ks(args: PythonObject, context: PythonObject, b: PythonObject) raises -> PythonObject:
    """args = (y_true, y_score, device): the KS of the score between the events (the larger label) and the
    non-events, its threshold (the score at the maximum) and its two-sided p-value."""
    var fn_name = String("scorecard_ks")
    var sc = _matrix(args[1], fn_name, "y_score", True, context)
    if sc.ndim != 1:
        raise Error("ValueError: scorecard_ks: y_score must be 1-D")
    var codes = _binary_codes(args[0], sc.rows, fn_name, context, b)
    var outi = _i32_out(Python.tuple(SC_KS_OI), context)
    var outf = _f32_out(Python.tuple(SC_KS_OF), context)
    var entry = _scorecard_entry(context, b)
    var addresses: List[Int] = [_addr(sc.values), _addr(codes), _addr(outi), _addr(outf)]
    var ints: List[Int] = [sc.rows, 0, 1, SC_KS_TWO_SIDED, SC_KS_AUTO, 1]
    var floats = List[Float64]()
    with GILReleased(Python()):
        _ = sc_call(entry, SC_OP_KS, addresses, ints, floats)
    _ = sc^
    _ = codes
    var oi = _I32P(unsafe_from_address=_addr(outi))
    var of_ = _F32P(unsafe_from_address=_addr(outf))
    var result = Python.dict()
    py_setitem(result, "statistic", PythonObject(Float64(of_[0])))
    py_setitem(result, "pvalue", PythonObject(Float64(of_[1])))
    py_setitem(result, "threshold", PythonObject(Float64(of_[2])))
    py_setitem(result, "n_event", PythonObject(Int(oi[2])))
    py_setitem(result, "n_non_event", PythonObject(Int(oi[3])))
    _ = outi^
    _ = outf^
    return result


# ---------------------------------------------------------------- logistic regression inference


def _logistic_inference(args: PythonObject, context: PythonObject, b: PythonObject) raises -> PythonObject:
    """args = (estimator, X, y, cov_type, alpha, the results class, device). The fitted model is read, never
    refitted: its coef_, intercept_, fit_intercept, penalty, C, class_weight and classes_."""
    var fn_name = String("logistic_inference")
    var rcls = args[5]
    if py_type(rcls) is not b.type:
        raise Error("TypeError: logistic_inference: the results class must be a class")
    var est = args[0]
    var cls = py_type(est)
    if String(cls.__name__) != "LogisticRegression" or not String(cls.__module__).startswith("mojolearn"):
        raise Error("TypeError: logistic_inference: estimator must be a fitted mojolearn LogisticRegression")
    var fields = py_fields(est)
    if not py_contains(fields, PythonObject("coef_")):
        raise Error("RuntimeError: logistic_inference: this LogisticRegression instance is not fitted yet")
    var penalty = py_get(fields, PythonObject("penalty"))
    var lam = 0.0
    if penalty is not None:
        if py_type(penalty) is not b.str:
            raise Error("TypeError: logistic_inference: the estimator's penalty is not a string")
        var pw = String(penalty)
        if pw == "l2":
            var c = _real(py_get(fields, PythonObject("C")), fn_name, "the estimator's C", b)
            if not (c > 0.0):
                raise Error("ValueError: logistic_inference: the estimator's C must be > 0")
            lam = 1.0 / c
        elif pw == "l1" or pw == "elasticnet":
            raise Error("NotImplementedError: logistic_inference: a fit with an l1 part has no observed-information "
                        "standard errors; refit with penalty='l2' or None")
        else:
            raise Error("ValueError: logistic_inference: unknown penalty " + pw)
    _refuse_set(py_get(fields, PythonObject("class_weight")), fn_name, "a class-weighted fit",
                "the information matrix of unweighted records")
    var icpt = 1 if Bool(py=py_call(b.bool, py_get(fields, PythonObject("fit_intercept"), PythonObject(True)))) else 0
    var coef = _matrix(py_item(fields, PythonObject("coef_")), fn_name, "coef_", True, context)
    if coef.ndim == 2 and coef.rows != 1:
        raise Error("NotImplementedError: logistic_inference: a multinomial fit (more than two classes) is not "
                    "supported")
    var pf = coef.rows * coef.cols
    var x = _matrix(args[1], fn_name, "X", True, context)
    if x.cols != pf:
        raise Error("ValueError: logistic_inference: X has " + String(x.cols) + " features, the estimator was fitted "
                    "with " + String(pf))
    var n = x.rows
    var k = pf + icpt
    if n <= k:
        raise Error("ValueError: logistic_inference: needs more rows than parameters (" + String(k) + ")")
    var labels = classical_encode_labels(args[2], context)
    if labels.n != n:
        raise Error("ValueError: logistic_inference: X has " + String(n) + " rows but y has " + String(labels.n))
    var model_classes = py_get(fields, PythonObject("classes_"))
    if model_classes is None:
        raise Error("RuntimeError: logistic_inference: this LogisticRegression instance has no classes_")
    # Equality through the C API (the bound `__eq__` of a std PythonObject is an overload set, not a value).
    var left = py_call(b.list, labels.classes)
    var right = py_call(b.list, model_classes)
    ref cpy = Python().cpython()
    var same = cpy.lib.get_function[Int32]("PyObject_RichCompareBool")(left._obj_ptr, right._obj_ptr, Int32(2))
    if same < 0:
        raise cpy.unsafe_get_error()
    if same == 0:
        raise Error("ValueError: logistic_inference: y must hold the estimator's two classes")
    var ct = _word(args[3], fn_name, "cov_type", "'nonrobust', 'HC0', 'HC1'", b)
    var cov_type = SC_COV_NONROBUST
    if ct == "HC0":
        cov_type = SC_COV_HC0
    elif ct == "HC1":
        cov_type = SC_COV_HC1
    elif ct == "HC2" or ct == "HC3":
        raise Error("NotImplementedError: logistic_inference: cov_type '" + ct + "' is not supported")
    elif ct != "nonrobust":
        raise Error("ValueError: logistic_inference: cov_type must be 'nonrobust', 'HC0' or 'HC1'")
    var alpha = _real(args[4], fn_name, "alpha", b)
    if not (alpha > 0.0 and alpha < 1.0):
        raise Error("ValueError: logistic_inference: alpha must be in (0, 1)")
    # beta: the intercept first (statsmodels' const column), then the coefficients
    var beta = _f32_out(Python.tuple(k), context)
    var bp = _F32P(unsafe_from_address=_addr(beta))
    if icpt != 0:
        var im = _matrix(py_item(fields, PythonObject("intercept_")), fn_name, "intercept_", True, context)
        bp[0] = _F32P(unsafe_from_address=_addr(im.values))[0]
        _ = im^
    unsafe_memcpy(dest=bp + icpt, src=_F32P(unsafe_from_address=_addr(coef.values)), count=pf)
    var vec = _f32_out(Python.tuple(6 * k), context)
    var cov = _f32_out(Python.tuple(k, k), context)
    var scal = _f32_out(Python.tuple(SC_LOGIT_SCALARS + 1), context)
    var status = _i32_out(Python.tuple(1), context)
    var entry = _scorecard_entry(context, b)
    var addresses: List[Int] = [_addr(x.values), _addr(labels.codes), _addr(beta), _addr(vec), _addr(cov),
                                _addr(scal), _addr(status)]
    var ints: List[Int] = [n, pf, icpt, cov_type]
    var floats: List[Float64] = [lam, alpha]
    with GILReleased(Python()):
        _ = sc_call(entry, SC_OP_LOGIT, addresses, ints, floats)
    _ = x^
    _ = coef^
    _ = labels^
    _ = beta^
    if Int(_I32P(unsafe_from_address=_addr(status))[0]) != 0:
        raise Error("ValueError: logistic_inference: the information matrix is not positive definite (perfect "
                    "separation or collinear features)")
    _ = status^
    var vp = _F32P(unsafe_from_address=_addr(vec))
    var sp = _F32P(unsafe_from_address=_addr(scal))
    var ci = _f32_out(Python.tuple(k, 2), context)
    var cp = _F32P(unsafe_from_address=_addr(ci))
    for a in range(k):  # small-loop(parameters)
        cp[2 * a] = vp[4 * k + a]
        cp[2 * a + 1] = vp[5 * k + a]
    var names = Python.list()
    if icpt != 0:
        _ = names.append(PythonObject("const"))
    for a in range(pf):  # small-loop(parameters: their names)
        _ = names.append(PythonObject("x" + String(a + 1)))
    # PACK: an instance of the results class the caller passed (object.__new__, no Python __init__ runs), its
    # statsmodels attribute names set in its instance dictionary
    var result = py_call(b.object.__new__, rcls)
    var rf = py_fields(result)
    py_setitem(rf, "params", _f32_vector(Int(vp), k, context))
    py_setitem(rf, "bse", _f32_vector(Int(vp) + 4 * k, k, context))
    py_setitem(rf, "tvalues", _f32_vector(Int(vp) + 8 * k, k, context))
    py_setitem(rf, "pvalues", _f32_vector(Int(vp) + 12 * k, k, context))
    py_setitem(rf, "_conf_int", ci)
    py_setitem(rf, "_cov_params", cov)
    py_setitem(rf, "_alpha", PythonObject(alpha))
    py_setitem(rf, "exog_names", names)
    py_setitem(rf, "llf", PythonObject(Float64(sp[0])))
    py_setitem(rf, "llnull", PythonObject(Float64(sp[1])))
    py_setitem(rf, "llr", PythonObject(Float64(sp[2])))
    py_setitem(rf, "llr_pvalue", PythonObject(Float64(sp[3])))
    py_setitem(rf, "prsquared", PythonObject(Float64(sp[4])))
    py_setitem(rf, "aic", PythonObject(Float64(sp[5])))
    py_setitem(rf, "bic", PythonObject(Float64(sp[6])))
    py_setitem(rf, "df_model", PythonObject(k - icpt))
    py_setitem(rf, "df_resid", PythonObject(n - k))
    py_setitem(rf, "nobs", PythonObject(n))
    py_setitem(rf, "cov_type", PythonObject(ct))
    py_setitem(rf, "k_constant", PythonObject(icpt))
    py_setitem(rf, "penalized", PythonObject(lam > 0.0))
    _ = vec^
    _ = scal^
    return result


def prep_logit_conf_int(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`LogitInferenceResults.conf_int(alpha)`: args = (the result, alpha). None or the level logistic_inference
    used: the intervals it stored; another level in (0, 1): params -/+ z(1 - alpha / 2) bse from the stored
    float32 vectors (x_prep/scorecard.mojo sc_logit_conf_int, the fit's own quantile and bounds), statsmodels'
    conf_int at that level (lane audit-python: the level was compared in Python and any other one refused)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var fn_name = String("conf_int")
    var rf = py_fields(args[0])
    if not py_contains(rf, PythonObject("_conf_int")) or not py_contains(rf, PythonObject("_alpha")):
        raise Error("TypeError: conf_int: not a result of logistic_inference")
    var stored = py_item(rf, PythonObject("_conf_int"))
    if args[1] is None:
        return stored
    var alpha = _real(args[1], fn_name, "alpha", b)
    if not (alpha > 0.0 and alpha < 1.0):
        raise Error("ValueError: conf_int: alpha must be in (0, 1)")
    if alpha == Float64(py=py_item(rf, PythonObject("_alpha"))):
        return stored
    var beta = _matrix(py_item(rf, PythonObject("params")), fn_name, "params", False, context)
    var bse = _matrix(py_item(rf, PythonObject("bse")), fn_name, "bse", False, context)
    var k = beta.rows * beta.cols
    if bse.rows * bse.cols != k:
        raise Error("ValueError: conf_int: params and bse differ in length")
    var ci = _f32_out(Python.tuple(k, 2), context)
    sc_logit_conf_int(k, Float32(alpha), ScF(unsafe_from_address=_addr(beta.values)),
                      ScF(unsafe_from_address=_addr(bse.values)), ScF(unsafe_from_address=_addr(ci)))
    _ = beta^
    _ = bse^
    return ci


# ---------------------------------------------------------------- dispatch


def prep_scorecard_call(op: Int, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """One scorecard or inference function (argument orders: python/mojolearn/_prep_scorecard.py)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    if op == PREP_OPN_WOE_BINNING:
        return _woe_binning(args, context, b)
    if op == PREP_OPN_WOE_TRANSFORM:
        return _woe_transform(args, context, b)
    if op == PREP_OPN_SELECT_FEATURES_BY_IV:
        return _select_by_iv(args, context, b)
    if op == PREP_OPN_SCORECARD_POINTS:
        return _scorecard_points(args, context, b)
    if op == PREP_OPN_SCORECARD_SCORE:
        return _scorecard_score(args, context, b)
    if op == PREP_OPN_POPULATION_STABILITY_INDEX:
        return _stability(args, False, context, b)
    if op == PREP_OPN_CHARACTERISTIC_STABILITY_INDEX:
        return _stability(args, True, context, b)
    if op == PREP_OPN_KS_2SAMP:
        return _ks_2samp(args, context, b)
    if op == PREP_OPN_SCORECARD_KS:
        return _scorecard_ks(args, context, b)
    if op == PREP_OPN_LOGISTIC_INFERENCE:
        return _logistic_inference(args, context, b)
    raise Error("unknown native prep operation")
