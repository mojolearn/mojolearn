# SPDX-License-Identifier: Apache-2.0
# UNPACK of the cross-validated fits (RidgeCV, LassoCV, ElasticNetCV,
# LogisticRegressionCV; python/mojolearn/_expansion_linear.py): the refusals
# in the order and words the Python made them, X and y through the one
# admission, the folds, the checked weights and the typed requests, one
# function per public operation. RUN (x_linear/door_run.mojo `xl_fit_run`,
# `xl_logcv_fit_run`, `xl_ridge_cv_*_run`) holds no Python object; PACK is
# bindings/x_linear_cv_pack.mojo.
#
# The folds. An int (or None) cv takes the same integer fold ids the Python
# assigned (the base binding's `fold_ids` / `select_fold_i64`, or the
# binding's own StratifiedKFold ids); one of our splitters is split natively
# over X and y (`prep_native_split`), an index list is read natively; a
# user's own splitter object is refused before it is called (AGENTS.md "No
# calls back into Python"; `_xl_cv_splits`).
#
# RidgeCV fits on the XLinear member on every path (wave 4d/4e); this file
# keeps its first refusals (`xl_ridge_cv_refuse`) and the split helpers the
# member boundary's door split route reads (`_xl_default_folds`,
# `_xl_cv_splits`, `_xl_r2_entry`, `_xl_undefined_warning`).
from std.math import isinf
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from core.native_descriptor_abi import NativeDescriptorCall
from core.device_route import device_mode_code, device_vendor_code
from core.metrics_entry_table import MetricsEntryKey, metrics_r2_entry
from x_linear.door_run import (
    ALGO_LOGCV, xl_logcv_sizes, xl_run_parts, xl_parts_total, XlSplitWords,
    xl_cv_fold_ids_run,
    xl_cv_roles_limit, xl_cv_roles_run, XlClassPrepRequest,
)
from bindings.x_linear_route_unpack import XLinearOps, xl_ops_require
from bindings.x_linear_common_unpack import (
    _b, _truth, _float, _int, _eq, _isinstance, _is_int, _name, _xl_scope, _xl_matrix, _xl_owned, XlFit, xl_fit_build, xl_class_weights_unpack,
)
from bindings.x_linear_sgd_unpack import _xl_class_codes
from bindings.py_balanced import py_call, py_type, py_get, py_contains, py_item
from bindings.base_helpers_key_unpack import base_helpers_key
from bindings.py_attr import py_attr
from bindings.native_loaded_module_door import native_loaded_module
from bindings.classical_arrays_door import classical_wrap_array
from bindings.classical_warnings_unpack import classical_warning
from bindings.prep_native_estimator_door import prep_native_context, prep_native_split
from bindings.msel_split_unpack import msel_split_route, msel_split_finish
from bindings.msel_split_plan_run import MselSplitPlan, MselSeed, msel_plan_kfold
from x_linear.cv_fold_ids_run import xl_kfold_ids_f32_run
from bindings.msel_inputs_unpack import msel_admit
from bindings.admitted_input_unpack import admit_weight_words, admitted_vector, admitted_storage_native, admit_ids
from bindings.py_optional import py_or_none, py_present
from bindings.x_linear_keys_unpack import x_linear_keys
from bindings.classical_labels_door import (
    labels_full_f32, labels_address, labels_cast, labels_integral_type, labels_table,
)

# ------------------------------------------------------------ cv helpers


def _xl_is_int_cv(cv: PythonObject, context: PythonObject) raises -> Bool:
    """`_is_int_cv`: an exact native integer that is not a bool (identity,
    never the numbers.Integral ABC hook)."""
    return labels_integral_type(py_type(cv), context)


def _xl_index_i64(values: PythonObject, name: String, context: PythonObject) raises -> PythonObject:
    """`as_index_i64(values, name=name)`: row indices as a 1-D int64 Array
    (a list, tuple or range through `array('q', ...)` in C; a buffer through
    the native cast)."""
    var nk = x_linear_keys()
    var b = _b()
    var cls = py_type(values)
    if cls is b.list or cls is b.tuple or cls is b.range:
        var store = py_call(py_item(context, nk[].k_array_type), PythonObject("q"), values)
        return classical_wrap_array(store, Python.tuple(len(store)), "<i8", "C", context)
    # The one integer admission (bindings/admitted_input_unpack.mojo admit_ids):
    # one parallel read of the exporter's strides into fresh int64 words.
    return admit_ids(values, name, context)


comptime XL_CV_CALLBACK_WORDS = "TypeError: native linear CV requires a native splitter or list of index pairs; Python callbacks cannot execute"


def xl_cv_is_callback(cv: PythonObject, context: PythonObject) -> Bool:
    """A cv that `_xl_cv_splits` refuses before calling it (lane mf-split4b:
    a member caller's UNPACK refuses it in the same words, never calls it):
    neither None, an exact native integer, an index list nor one of our
    splitters. False when the splitter table is not connected (the door
    decides)."""
    try:
        if cv is None or _xl_is_int_cv(cv, context):
            return False
        var nk = x_linear_keys()
        var b = _b()
        if py_type(cv) is b.list or py_type(cv) is b.tuple:
            return False
        if py_type(py_type(cv)) is b.type and py_contains(py_item(prep_native_context(context),
                                                                  nk[].k_family_msel_splitter_layouts), py_type(cv)):
            return False
        return True
    except:
        return False


def _xl_cv_splits(cv: PythonObject, x_source: PythonObject, y_source: PythonObject,
                  context: PythonObject) raises -> PythonObject:
    """`_cv_splits(cv, X, y)`: a list of (train, test) int64 Arrays from a
    splitter's `split(X, y)` (called once) or an iterable of pairs."""
    var nk = x_linear_keys()
    var b = _b()
    var pairs = PythonObject(None)
    if py_type(py_type(cv)) is b.type and py_contains(py_item(prep_native_context(context), nk[].k_family_msel_splitter_layouts), py_type(cv)):
        pairs = prep_native_split(cv, x_source, y_source, context)
    elif py_type(cv) is b.list or py_type(cv) is b.tuple:
        msel_admit(cv, prep_native_context(context))
        pairs = cv
    else:
        raise Error(XL_CV_CALLBACK_WORDS)
    var listed = py_call(b.list, pairs)
    var splits = Python.list()
    for k in range(len(listed)):  # driver-loop: over the cv splits
        var pair = py_call(b.tuple, listed[k])
        if len(pair) != 2:
            if len(pair) > 2:
                raise Error("too many values to unpack (expected 2, got " + String(len(pair)) + ")")
            raise Error("not enough values to unpack (expected 2, got " + String(len(pair)) + ")")
        _ = py_call(splits.append, Python.tuple(_xl_index_i64(pair[0], "train", context),
                                                _xl_index_i64(pair[1], "test", context)))
    if len(splits) == 0:
        raise Error("mojolearn: cv produced no (train, test) split")
    return splits


def _xl_default_folds(n: Int, k: Int, context: PythonObject) raises -> PythonObject:
    """`KFold(n_splits=k).split(...)` unshuffled, by the splitters' own plan
    and fill (lane mf-split5: bindings/msel_split_plan_run.mojo
    `msel_plan_kfold`, ONE body with the public KFold door and with an
    x_linear CV member's integer cv; before, this door called the base
    binding's `fold_ids` and one `select_fold_i64` per fold by name: the
    same contiguous folds, the same rows). A list of (train, test) int64
    Arrays."""
    var native = prep_native_context(context)
    var pin = msel_split_route(native, False)
    var route = pin.route
    var plan = MselSplitPlan()
    with GILReleased(Python()):
        plan = msel_plan_kfold(route, n, k, False, MselSeed(0, False), False)
    return msel_split_finish(pin, plan, native)


def _xl_split_words(splits: PythonObject) raises -> XlSplitWords:
    """UNPACK of the cv splits: each side's int64 index address (0 when
    empty) and count. The caller keeps `splits` alive through RUN."""
    var words = XlSplitWords(List[Int](), List[Int](), List[Int](), List[Int]())
    for k in range(len(splits)):  # driver-loop: over the cv splits
        var tr = splits[k][0]
        var te = splits[k][1]
        var tr_size = Int(py=tr.size)
        var te_size = Int(py=te.size)
        words.train.append(labels_address(tr) if tr_size > 0 else 0)
        words.train_sizes.append(tr_size)
        words.test.append(labels_address(te) if te_size > 0 else 0)
        words.test_sizes.append(te_size)
    return words^


def _xl_full_i32(n: Int, value: Int, context: PythonObject) raises -> PythonObject:
    """`full((n,), value, '<i4')`: the store repeated in C."""
    var nk = x_linear_keys()
    var one = py_call(py_item(context, nk[].k_array_type), PythonObject("i"), Python.list(PythonObject(value)))
    var store = py_call(py_attr(one, "__mul__"), PythonObject(n))
    return classical_wrap_array(store, Python.tuple(n), "<i4", "C", context)


def _xl_cv_fold_ids_f32(splits: PythonObject, n: Int, name: String,
                        context: PythonObject) raises -> Tuple[PythonObject, PythonObject]:
    """`_cv_fold_ids_f32(splits, n, name)`: (fold ids, None) for a
    partition, else (the -(n + 1) words, the per-split roles).

    `_cv_fold_ids(splits, n)`: the int32 fold of every row when the test
    sides partition the rows and every train side is the complement of its
    test side (RUN: x_linear/door_run.mojo, on the base helper table).
    The split words and the helper key are read once for both RUNs, and
    both RUNs run with the GIL released: the former `assign_fold_i64`,
    `check_indices_i64`, `count_fold_hits_i64` and `mark_split_roles_f32`
    exports released it around their work (lane perf-audit-2-a)."""
    var nk = x_linear_keys()
    var key = base_helpers_key(py_item(context, nk[].k_xl_helpers))
    var words = _xl_split_words(splits)
    var ids = _xl_full_i32(n, -1, context)
    var ids_addr = labels_address(ids)
    var partition = False
    var py = Python()
    with GILReleased(py):
        partition = xl_cv_fold_ids_run(key, words, n, ids_addr)
    _ = ids  # keep the Python object alive through the native calls above
    _ = splits  # keep the index Arrays alive through the native calls above
    if partition:
        var out = admitted_vector(n, "<f4", context)
        labels_cast(labels_address(ids), "<i4", labels_address(out), "<f4", n, context)
        _ = out  # keep the Python object alive through the native call above
        _ = ids  # keep the Python object alive through the native call above
        return (out, PythonObject(None))
    # `_cv_roles_f32`: per-split roles (x_linear/cv_roles.mojo)
    xl_cv_roles_limit(n, name)
    var roles = admitted_vector(len(splits) * n, "<f4", context)
    var roles_addr = labels_address(roles)
    with GILReleased(py):
        xl_cv_roles_run(key, words, n, roles_addr, name)
    _ = words^
    _ = splits  # keep the index Arrays alive through the native calls above
    return (labels_full_f32(n, -Float64(n + 1), context), roles)


def _xl_parts(addrs: List[Int], counts: List[Int], context: PythonObject) raises -> PythonObject:
    """`_concat_f32_parts(parts)`: the parts' 32-bit words in order, one
    float32 vector (one byte copy per part)."""
    var out = admitted_vector(xl_parts_total(counts), "<f4", context)
    xl_run_parts(labels_address(out), addrs, counts)
    return out


def _xl_undefined_warning(message: String, context: PythonObject) raises:
    """`_expansion_metrics._undefined_warning(message)`: scikit-learn's
    UndefinedMetricWarning when sklearn.exceptions is loaded, else
    mojolearn's, at the public method's frame."""
    var nk = x_linear_keys()
    var category = py_item(context, nk[].k_xl_undefined_warning)
    var sk = py_get(py_item(context, nk[].k_modules), "sklearn.exceptions")
    if sk is not None:
        category = py_call(_b().getattr, sk, PythonObject("UndefinedMetricWarning"), category)
    var frame = py_call(native_loaded_module("sys")._getframe, PythonObject(0))
    var module = py_get(frame.f_globals, nk[].k___name__, "")
    classical_warning(message, category, context, Python.tuple(frame.f_code.co_filename, frame.f_lineno, module),
                      "UndefinedMetricWarning")


# ------------------------------------------------------------------ RidgeCV


def _xl_r2_entry(entries: XLinearOps, context: PythonObject) raises -> NativeDescriptorCall:
    """The typed R^2 entry of the metrics image the fold scores run on
    (core/metrics_entry_table.mojo): the `_mojolearn_score` image (the
    metrics binding's until lane metrics-split-1) of the
    process default mode in the scope of the estimator's device, which is
    the image `metrics.r2_score(..., numeric_mode=None)` selected per fold
    and alpha through its Python entries. Read once per fit; an image that
    is not connected refuses in the metrics door's words, and one whose
    compiled mode or vendor is not the scope's has no table under this key
    and refuses in the table's."""
    var nk = x_linear_keys()
    var scope = _xl_scope(entries, context)
    var default_mode = py_item(py_item(scope, nk[].k_backend_fields), nk[].k__DEFAULT_MODE)
    var selected = String(py=py_call(py_call(default_mode.strip).lower))
    _ = labels_table(scope, selected, "_mojolearn_score")
    var vendor = device_vendor_code(String(py=py_item(scope, PythonObject("vendor"))))
    return metrics_r2_entry(MetricsEntryKey(device_mode_code(selected), vendor))


def xl_ridge_cv_refuse(fields: PythonObject) raises -> List[Float64]:
    """RidgeCV.fit's first refusals (scoring, alpha_per_target, the alpha
    grid), in the old door's order; returns the grid. Then the caller tests
    the route and admits X and y and picks the path (cv=None and
    `_fit_kfold` on the XLinear member: providers/python/
    member_xlinear_boundary_door.mojo `xl_ridge_cv_public_fit`; every other
    cv `xl_fit_ridge_cv_splits_unpack`)."""
    var nk = x_linear_keys()
    var b = _b()
    if py_item(fields, nk[].k_scoring) is not None or _truth(py_item(fields, nk[].k_alpha_per_target)):
        raise Error("mojolearn RidgeCV: only scoring=None, alpha_per_target=False are implemented")
    var given = py_item(fields, nk[].k_alphas)
    var listed = given if Bool(py=py_call(b.hasattr, given, PythonObject("__len__"))) else Python.list(given)
    var floats = py_call(b.list, py_call(b.map, b.float, listed))
    var alphas = List[Float64]()
    for i in range(len(floats)):  # driver-loop: over the alpha grid
        alphas.append(Float64(py=floats[i]))
    var refuse = len(alphas) == 0
    for i in range(len(alphas)):  # driver-loop: over the alpha grid
        refuse = refuse or not (alphas[i] > 0)
    if refuse:
        raise Error("mojolearn RidgeCV: alphas must be positive")
    return alphas^


# TOMBSTONE (lane typed-core-L1, wave 4d, 2026-12-04): the cv=None and
# `_fit_kfold` paths of `xl_fit_ridge_cv_unpack` (and their packs
# `xl_fit_ridge_cv_pack` / `xl_fit_ridge_cv_kfold_pack`) are deleted: they fit
# through the XLinear member (`xl_ridge_cv_public_fit`, same refusals in the same
# order, same `xl_ridge_cv_plain_run` / `xl_ridge_cv_kfold_run` requests in
# core/xlinear_member.mojo `_ridge_cv_fit`). Code recoverable at 419a8874a2.


# TOMBSTONE (lane typed-core-L1, wave 4e, 2026-12-04): RidgeCV's split path
# (`XlRidgeCv`, `XL_RIDGE_CV_SPLITS`, `xl_fit_ridge_cv_splits_unpack`,
# `xl_ridge_cv_split_words`) is deleted: its UNPACK moved unchanged into
# providers/python/member_xlinear_boundary_door.mojo
# `xl_ridge_cv_splits_public_fit` and its RUN into the XLinear member's door
# split route (core/xlinear_member.mojo `_ridge_cv_given`, MEMBER_SPLITS_GIVEN).
# Code recoverable at 0ae4b69032.


# ------------------------------------------------------ LassoCV / ElasticNetCV


# TOMBSTONE (lane typed-core-L1, wave 4e, 2026-12-04): LassoCV / ElasticNetCV
# (`XlEnetCvFit`, `_xl_enetcv_unpack`, `xl_fit_lasso_cv_unpack`,
# `xl_fit_elastic_net_cv_unpack`, `_xl_kfold_ids_f32`) fit on the XLinear member
# (providers/python/member_xlinear_boundary_door.mojo `xl_enetcv_public_fit`:
# the same refusals in the same order; the member makes the contiguous ids
# with the same `xl_kfold_ids_f32_run` and, for the door's own splits,
# MEMBER_SPLITS_GIVEN runs the same fold-id / role RUNs). Code recoverable at
# dab3070a13.


def _is_int_plain(value: PythonObject) raises -> Bool:
    """`isinstance(value, int)` (bools included, as the Python test was)."""
    return _isinstance(value, _b().int)



# ---------------------------------------------------- LogisticRegressionCV


struct XlLogCvFit(Movable):
    """One admitted LogisticRegressionCV.fit: the fit call, the class-weight
    step RUN makes before it (`prep`), the sorted class labels, the objects
    the step addresses (`pins`: the int32 codes, the class weights, the
    sample weights), the Cs grid, the fitted problems (`kp`), the folds and
    whether they are the binding's stratified ones (checked in RUN against
    the largest class)."""
    var fit: XlFit
    var prep: XlClassPrepRequest
    var classes: PythonObject
    var pins: PythonObject
    var cs: List[Float64]
    var kp: Int
    var folds: Int
    var stratified: Bool

    def __init__(out self, var fit: XlFit, var prep: XlClassPrepRequest, var classes: PythonObject,
                 var pins: PythonObject, var cs: List[Float64], kp: Int, folds: Int, stratified: Bool):
        self.fit = fit^
        self.prep = prep^
        self.classes = classes^
        self.pins = pins^
        self.cs = cs^
        self.kp = kp
        self.folds = folds
        self.stratified = stratified


def _xl_cs_grid(cs: PythonObject, context: PythonObject) raises -> List[Float64]:
    """The Cs grid: `np.logspace(-4, 4, m)` through `_pm.powr` (10 ** y by
    the decimal module at 50 digits, one correctly rounded conversion), or
    the user's values."""
    var nk = x_linear_keys()
    var grid = List[Float64]()
    if _is_int(cs):
        var m = _int(cs)
        if m <= 1:
            grid.append(1e-4)
            return grid^
        var ten = py_call(py_item(context, nk[].k_xl_decimal), PythonObject(10.0))
        var ctx = py_item(context, nk[].k_xl_pow_context)
        for i in range(m):  # driver-loop: over the Cs grid
            var exponent = -4.0 + Float64(8 * i) / Float64(m - 1)
            var value = Float64(py=py_call(_b().float, py_call(ctx.power, ten, py_call(py_item(context, nk[].k_xl_decimal), PythonObject(exponent)))))
            if isinf(value):
                raise Error("OverflowError: math range error")
            grid.append(value)
        return grid^
    var floats = py_call(_b().list, py_call(_b().map, _b().float, cs))
    for i in range(len(floats)):  # driver-loop: over the user Cs grid
        grid.append(Float64(py=floats[i]))
    return grid^


def xl_fit_logistic_cv_unpack(model: PythonObject, fields: PythonObject, args: PythonObject, entries: XLinearOps,
                              context: PythonObject) raises -> XlLogCvFit:
    """LogisticRegressionCV.fit(X, y, sample_weight): the class codes, the
    Cs grid, the folds, the weights and the typed requests of the
    class-weight step and of the fit. The class-weight step (its row
    weights and the largest class count the stratified folds are checked
    against) is RUN's (`xl_logcv_fit_run`)."""
    var nk = x_linear_keys()
    if not _eq(py_item(fields, nk[].k_penalty), PythonObject("l2")) or _truth(py_item(fields, nk[].k_dual)) or py_item(fields, nk[].k_l1_ratios) is not None:
        raise Error("mojolearn LogisticRegressionCV: only penalty='l2' (primal) is implemented")
    if py_item(fields, nk[].k_scoring) is not None or not _truth(py_item(fields, nk[].k_refit)):
        raise Error("mojolearn LogisticRegressionCV: scoring and refit=False are not implemented")
    if not py_contains(Python.tuple("lbfgs", "newton-cg", "newton-cholesky"), py_item(fields, nk[].k_solver)):
        raise Error("mojolearn LogisticRegressionCV: solver must be lbfgs (newton-* run L-BFGS too)")
    xl_ops_require(entries)
    var x = _xl_matrix(args[0], _name(model), context)
    var n = x.rows
    var d = x.cols
    var labels = _xl_class_codes(model, args[1], n, _xl_scope(entries, context))
    var K = len(labels.classes)
    var kp = 1 if K == 2 else K
    var Cs = _xl_cs_grid(py_item(fields, nk[].k_Cs), context)
    var cv = py_item(fields, nk[].k_cv)
    var explicit = not (cv is None or _xl_is_int_cv(cv, context))
    # Optional, not a PythonObject(None) sentinel (modular/modular#7546).
    var roles = Optional[PythonObject]()
    var fold_ids = PythonObject(None)
    var folds = 0
    if explicit:
        var splits = _xl_cv_splits(cv, args[0], args[1], context)
        folds = len(splits)
        var got = _xl_cv_fold_ids_f32(splits, n, "LogisticRegressionCV", context)
        fold_ids = got[0]
        roles = py_present(got[1])
    else:
        folds = 5 if cv is None else _int(cv)
    var sample_weight = args[2]
    # Optional, not a PythonObject(None) sentinel (modular/modular#7546).
    var raw = Optional[PythonObject]()
    if sample_weight is not None:
        raw = _xl_owned(admit_weight_words(sample_weight, n, context), context)
    var class_weight = py_item(fields, nk[].k_class_weight)
    var weigh = sample_weight is not None or class_weight is not None or Bool(roles)
    # `_class_prep(est, class_weight, classes, codes, sample_weight, True,
    # class_weight is not None)`: its class-weight words here, its call in RUN
    var weights = xl_class_weights_unpack(class_weight, labels.classes, context)
    var sw_addr = 0 if not raw else labels_address(raw.value())
    var codes = admitted_vector(n, "<f4", context)
    labels_cast(labels_address(labels.codes), "<i4", labels_address(codes), "<f4", n, context)
    _ = codes  # keep the Python object alive through the native call above
    var zeros = admitted_vector(n, "<f4", context)
    var addrs = List[Int]()
    var counts = List[Int]()
    addrs.append(labels_address(codes))
    _ = codes  # keep the Python object alive through the native call above
    counts.append(n)
    addrs.append(labels_address(fold_ids) if explicit else labels_address(zeros))
    _ = zeros  # keep the Python object alive through the native call above
    _ = fold_ids  # keep the Python object alive through the native call above
    counts.append(n)
    var has_sw = 0
    if weigh:
        if not raw:
            raw = labels_full_f32(n, 1.0, context)
        # The fit weights, then the raw weights. With class_weight the fit
        # weights are the class-weight step's row weights, which RUN writes
        # over this part (the third n words); without, they are the raw ones.
        addrs.append(labels_address(raw.value()))
        counts.append(n)
        addrs.append(labels_address(raw.value()))
        _ = raw  # keep the Python object alive through the native call above
        counts.append(n)
        has_sw = 1
    if Bool(roles):
        addrs.append(labels_address(roles.value()))
        _ = roles  # keep the Python object alive through the native call above
        counts.append(Int(py=roles.value().size))
    var yy = _xl_parts(addrs, counts, context)
    _ = codes  # keep the parts' owners alive through the copies above
    _ = zeros  # keep the parts' owners alive through the copies above
    _ = fold_ids  # keep the parts' owners alive through the copies above
    _ = roles  # keep the parts' owners alive through the copies above
    var rows_addr = labels_address(yy) + 4 * 2 * n if class_weight is not None else 0
    var prep = XlClassPrepRequest(True, labels_address(labels.codes), sw_addr, labels_address(weights[0]), rows_addr,
                                  n, K, weights[1], True)
    var nc = len(Cs)
    var ip: List[Int] = [_int(py_item(fields, nk[].k_max_iter)), 1 if _truth(py_item(fields, nk[].k_fit_intercept)) else 0, kp, nc, folds, has_sw]
    if explicit:
        ip.append(1)
    var fp = List[Float64]()
    fp.append(_float(py_item(fields, nk[].k_tol)))
    for i in range(nc):  # driver-loop: over the Cs grid
        fp.append(Cs[i])
    var sz = xl_logcv_sizes(n, d, kp, folds, nc)
    var fit = xl_fit_build(entries, ALGO_LOGCV, x.address, n * d, n, d, x.array, labels_address(yy), Int(py=yy.size),
                           yy, ip^, fp^, sz.out, sz.fw, sz.iw, context)
    return XlLogCvFit(fit^, prep^, labels.classes, Python.tuple(labels.codes, weights[0], py_or_none(raw)), Cs^, kp,
                      folds, not explicit)
