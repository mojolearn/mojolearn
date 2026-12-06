# SPDX-License-Identifier: Apache-2.0
"""The member boundary of the XLinear family; RUN is core/xlinear_member.mojo.
Published kinds: 0 PoissonRegressor, 1 GammaRegressor, 2 TweedieRegressor,
3 HuberRegressor, 4 BayesianRidge, 5 ARDRegression, 6 Lars, 7 LassoLars, 8 QuantileRegressor, 9 RidgeClassifier, 10 RidgeCV,
11 LassoCV, 12 ElasticNetCV, 13 LogisticRegressionCV, 14 IsotonicRegression (`_mojolearn_member = (MEMBER_FAMILY_XLINEAR, kind)` on
each class).

  * `xlinear_member_admit` (UNPACK, once per member): the estimator's own
    route (bindings/x_linear_route_unpack.mojo `xl_route`: a hit is one
    record read), the metrics R^2 entry of the process's tier on the route's
    device in the route's fifth slot when that image is loaded, and the
    kind's parameter words (core/xlinear_member.mojo docstring) after the
    estimator's own checks (bindings/x_linear_regressors_unpack.mojo: the
    kind's `xl_fit_<kind>_unpack` refusals).
  * `xlinear_member_pack` (PACK): the fitted attributes the kind's
    `xl_fit_<kind>_pack` writes (bindings/x_linear_regressors_pack.mojo).
  * `xlinear_member_state` (UNPACK): a member state from a fitted estimator.

The family's classes not published yet (each takes its own kind here, the
same pattern over its own fit request and result layout) are listed in the
lane's result file.

SERIAL BY NATURE: one member's admission or publication; a caller runs its
members in parallel.
"""
from std.ffi import c_int, c_long
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from std.python._cpython import PyObjectPtr
from bindings.admitted_input_unpack import admit_x
from bindings.classical_arrays_door import classical_array, classical_address
from bindings.member_owner_unpack import MemberOwner, member_labels_take
from bindings.member_class_weight_unpack import member_cw_kind_accepted
from core.member_class_weight import (
    MEMBER_CW_BALANCED, MEMBER_CW_DICT, MEMBER_CW_INVALID, member_cw_balanced_words, member_cw_pending_words,
    member_cw_invalid_words,
)
from core.member_families import MEMBER_FAMILY_XLINEAR, MEMBER_FAMILY_SGD
from bindings.admitted_input_unpack import admitted_array
from bindings.py_lists import py_list_f64
from bindings.py_lists import py_list_int
from bindings.py_balanced import py_call, py_type
from bindings.py_balanced import py_get, py_item, py_contains, py_setitem
from bindings.x_linear_common_unpack import _truth, _ge, _float, _int, _name, _class_attr, _attr, _lt, _b, _xl_bayes_refuse, _xl_or
from bindings.x_linear_common_unpack import _eq, _is_int, _repr
from bindings.x_linear_keys_unpack import x_linear_keys
from bindings.x_linear_regressors_unpack import _xl_tweedie_link
from bindings.x_linear_cv_unpack import (
    _xl_is_int_cv, _is_int_plain, _xl_cs_grid, xl_cv_is_callback, XL_CV_CALLBACK_WORDS, _xl_index_i64,
    _xl_default_folds, _xl_cv_splits, _xl_r2_entry, _xl_undefined_warning,
)
from core.member_abi import MEMBER_SPLITS_GIVEN, MEMBER_I64, MEMBER_BLOCK_NOTICES
from core.member_notices import MEMBER_NOTICE_WORDS, MEMBER_NOTICE_R2_FEW
from bindings.prep_native_estimator_door import prep_native_context
from bindings.base_helpers_key_unpack import base_helpers_key
from bindings.classical_labels_door import labels_address, labels_real_type
from bindings.msel_inputs_unpack import msel_admit
from bindings.msel_split_door import MselSplitter, SPLITTER_ITERABLE
from bindings.msel_split_unpack import MselRoutePin, msel_split_route
from bindings.msel_split_spec_unpack import msel_split_spec_read
from bindings.msel_split_spec_pack import msel_spec_capsule
from core.msel_split_spec_run import MselSplitSpec, msel_spec_mint, MSEL_SPEC_LISTED, MSEL_SPEC_KFOLD
from bindings.x_linear_common_unpack import _xl_column
from bindings.x_linear_route_unpack import xl_route, xl_ops_require
from core.entry_table import EntryRef, entry_ref_word
from core.hostptr import f32_ptr
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_new, member_free,
    MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_BLOCK_COEF, MEMBER_BLOCK_INTERCEPT, MEMBER_BLOCK_SCALARS, MEMBER_IMPORT_DONE, MEMBER_F64,
    MEMBER_BLOCK_BY_INDEX,
)
from core.xlinear_member import (
    XL_MEMBER_HUBER, XL_MEMBER_BAYES, XL_MEMBER_ARD, XL_MEMBER_LARS, XL_MEMBER_LASSO_LARS, XL_MEMBER_QUANTILE, XL_MEMBER_RIDGE_CLASSIFIER, XL_MEMBER_RIDGE_CV, XL_MEMBER_BLOCK_CV_RESULTS,
    XL_MEMBER_BLOCK_OUTLIERS, XL_MEMBER_BLOCK_LAMBDA,
    XL_MEMBER_BLOCK_ACTIVE, XL_MEMBER_LASSO_CV, XL_MEMBER_ELASTIC_NET_CV, XL_MEMBER_LOGISTIC_CV, XL_MEMBER_ISOTONIC,
    XL_MEMBER_BLOCK_ALPHAS, XL_MEMBER_BLOCK_MSE_PATH, XL_MEMBER_BLOCK_SCORES, XL_MEMBER_BLOCK_THRESHOLDS,
    XL_MEMBER_BLOCK_SIGMA, XL_MEMBER_BLOCK_X_OFFSET, XL_MEMBER_BLOCK_FACTOR, xl_member_param_count,
    XL_MEMBER_VIEWS_READ, XL_MEMBER_FOLDS_GIVEN, xl_member_cv_fold_words,
)
from bindings.classical_labels_door import labels_full_f32
from core.metrics_entry_table import MetricsEntryKey, metrics_r2_entry, MR_OP_COUNT
from bindings.device_route_boundary_door import device_route_value
from x_linear.door_run import LINK_IDENTITY, LINK_EXP, xl_block_dims, xl_run_word
from bindings.x_linear_common_unpack import _xl_words
from std.python._cpython import GILReleased
from bindings.admitted_input_unpack import AdmittedX, admit_weight_words, admitted_vector
from bindings.member_held_owner_unpack import member_held_type_ready
from bindings.member_held_view_door import (
    MemberHeldView, member_held_route_plan, member_held_key, member_held_object_keep, member_held_view_identify,
    member_held_object_view, member_held_object_extra,
)
from bindings.member_view_array_pack import member_view_native_array
from bindings.member_view_native_array_pack import member_view_native_array3
from bindings.py_balanced import py_fields
from bindings.x_linear_common_unpack import _xl_matrix, _xl_vector, _xl_check_fitted, _xl_width
from bindings.x_linear_route_unpack import XLinearOps
from core.member_abi import member_resolve_family, MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_X_UNTESTED, MEMBER_EXPORT_BYTES
from core.member_abi import MEMBER_OP_PREDICT_STD
from bindings.x_linear_regressors_pack import _xl_huber_mask
from core.admitted_refusals import admitted_finite_wording
from bindings.x_linear_common_unpack import _xl_fold_matrix, _xl_scope, xl_class_weights_unpack
from bindings.classical_labels_door import classical_encode_labels, classical_decode_labels
from core.member_abi import (
    MEMBER_CW_GIVEN, MEMBER_CW_GIVEN_BALANCED, MEMBER_X_FOLD_GIVEN, MEMBER_HOME_DEVICE, MEMBER_I32, MEMBER_OP_DECISION,
)
from core.member_abi import MEMBER_CODES_ADMITTED, MEMBER_OP_PREDICT_PROBA, MEMBER_OP_SCORE_SAMPLES
from core.sgd_member import (
    SGD_MEMBER_PA_REGRESSOR, SGD_MEMBER_CLASSIFIER, SGD_MEMBER_PA_CLASSIFIER, SGD_MEMBER_ONE_CLASS,
    SGD_MEMBER_PARAMS, SGD_MEMBER_BLOCK_FIT_LOOP, SGD_MEMBER_PROBA_ASKED, SGD_MEMBER_VIEWS_READ,
)
from bindings.member_sgd_boundary_door import (
    sgd_member_words, sgd_member_state, sgd_member_kind_refuse, sgd_batch_refuse,
)
from bindings.x_linear_sgd_unpack import _xl_class_codes
from bindings.classical_labels_door import labels_cast

# `_link` of a regressor fitted on its Sgd member (lane typed-core-L1 wave
# 4g): a mark, not a link function (the prediction is identity); the public
# regressor predict reads `_link` already and splits on this value.
comptime XL_LINK_SGD_MEMBER = 16


def _xl_glm_refuse(model: PythonObject, fields: PythonObject) raises:
    """Kinds 0..2: the estimator's own checks before X (the old
    `xl_fit_glm_unpack`'s first three refusals, in its words and order)."""
    var nk = x_linear_keys()
    var name = _name(model)
    if not py_contains(Python.tuple("lbfgs", "newton-cholesky"), py_item(fields, nk[].k_solver)):
        raise Error("mojolearn " + name + ": solver must be 'lbfgs' or 'newton-cholesky'")
    if _truth(py_item(fields, nk[].k_warm_start)):
        raise Error("mojolearn " + name + ": warm_start is not implemented")
    if not _ge(py_item(fields, nk[].k_alpha), PythonObject(0)):
        raise Error("mojolearn " + name + ": alpha must be >= 0")


def _xl_glm_param_words(model: PythonObject, fields: PythonObject, kind: Int, link: Int) raises -> List[Float64]:
    """Kinds 0..2: the seven NEW words with the prediction's `link` (0
    identity, 1 log) given: a fit's checked link, or a fitted model's stored
    `_link` (its import)."""
    var nk = x_linear_keys()
    var power = _float(py_item(fields, nk[].k_power)) if kind == 2 else _float(_class_attr(model, "_power"))
    return [Float64(kind), _intercept_word(fields), Float64(_int(py_item(fields, nk[].k_max_iter))), Float64(link),
        power, _float(py_item(fields, nk[].k_alpha)), _float(py_item(fields, nk[].k_tol))]


def _xl_glm_words(model: PythonObject, fields: PythonObject, kind: Int) raises -> List[Float64]:
    """Kinds 0..2: the old `xl_fit_glm_unpack`'s refusals, then the seven words."""
    _xl_glm_refuse(model, fields)
    var link = _xl_tweedie_link(fields) if kind == 2 else 1
    return _xl_glm_param_words(model, fields, kind, link)


def _xl_huber_refuse(fields: PythonObject) raises:
    """Kind 3: the old `xl_fit_huber_unpack`'s checks before X, in its
    words and order."""
    var nk = x_linear_keys()
    if not _ge(py_item(fields, nk[].k_epsilon), PythonObject(1.0)):
        raise Error("mojolearn HuberRegressor: epsilon must be >= 1.0")
    if _truth(py_item(fields, nk[].k_warm_start)):
        raise Error("mojolearn HuberRegressor: warm_start is not implemented")


def _xl_huber_param_words(fields: PythonObject) raises -> List[Float64]:
    """Kind 3: the six NEW words, no checks."""
    var nk = x_linear_keys()
    return [Float64(XL_MEMBER_HUBER), _intercept_word(fields), Float64(_int(py_item(fields, nk[].k_max_iter))),
        _float(py_item(fields, nk[].k_epsilon)), _float(py_item(fields, nk[].k_alpha)),
        _float(py_item(fields, nk[].k_tol))]


def _xl_huber_words(fields: PythonObject) raises -> List[Float64]:
    """Kind 3: `xl_fit_huber_unpack`'s refusals, then the six words."""
    _xl_huber_refuse(fields)
    return _xl_huber_param_words(fields)


def _xl_bayes_words(model: PythonObject, fields: PythonObject) raises -> List[Float64]:
    """Kind 4: the old `xl_fit_bayes_unpack`'s refusals, then the ten words."""
    _xl_bayes_refuse(model, fields)
    return _xl_bayes_param_words(fields)


def _xl_bayes_param_words(fields: PythonObject) raises -> List[Float64]:
    """Kind 4's ten words, no checks (the public fit's, after its refusals,
    and a fitted model's import)."""
    var nk = x_linear_keys()
    return [Float64(XL_MEMBER_BAYES), _intercept_word(fields), Float64(_int(py_item(fields, nk[].k_max_iter))),
        _float(py_item(fields, nk[].k_tol)), _float(py_item(fields, nk[].k_alpha_1)),
        _float(py_item(fields, nk[].k_alpha_2)), _float(py_item(fields, nk[].k_lambda_1)),
        _float(py_item(fields, nk[].k_lambda_2)), _xl_or(py_item(fields, nk[].k_alpha_init), -1.0),
        _xl_or(py_item(fields, nk[].k_lambda_init), -1.0)]


def _xl_ard_words(model: PythonObject, fields: PythonObject) raises -> List[Float64]:
    """Kind 5: the old `xl_fit_ard_unpack`'s refusals (the two-sample rule
    runs at the member's fit), then the nine words."""
    _xl_bayes_refuse(model, fields)
    return _xl_ard_param_words(fields)


def _xl_ard_param_words(fields: PythonObject) raises -> List[Float64]:
    """Kind 5's nine words, no checks."""
    var nk = x_linear_keys()
    return [Float64(XL_MEMBER_ARD), _intercept_word(fields), Float64(_int(py_item(fields, nk[].k_max_iter))),
        _float(py_item(fields, nk[].k_tol)), _float(py_item(fields, nk[].k_alpha_1)),
        _float(py_item(fields, nk[].k_alpha_2)), _float(py_item(fields, nk[].k_lambda_1)),
        _float(py_item(fields, nk[].k_lambda_2)), _float(py_item(fields, nk[].k_threshold_lambda))]


def _xl_lars_refuse(model: PythonObject, fields: PythonObject, lasso: Bool) raises:
    """Kinds 6, 7: the old `xl_fit_lars_unpack`'s checks before X, in its
    words and order."""
    var nk = x_linear_keys()
    if lasso and not _ge(py_item(fields, nk[].k_alpha), PythonObject(0)):
        raise Error("mojolearn LassoLars: alpha must be >= 0")
    if _attr(model, "jitter", PythonObject(None)) is not None:
        raise Error("mojolearn " + _name(model) + ": jitter is not implemented")


def _xl_lars_param_words(model: PythonObject, fields: PythonObject, lasso: Bool) raises -> List[Float64]:
    """Kinds 6, 7: the four (Lars) or five (LassoLars) NEW words, no checks."""
    var nk = x_linear_keys()
    var limit = py_item(fields, nk[].k_max_iter) if lasso else py_item(fields, nk[].k_n_nonzero_coefs)
    var words: List[Float64] = [Float64(XL_MEMBER_LASSO_LARS if lasso else XL_MEMBER_LARS), _intercept_word(fields),
        Float64(_int(limit)), 1.0 if _truth(_attr(model, "positive", PythonObject(False))) else 0.0]
    if lasso:
        words.append(_float(py_item(fields, nk[].k_alpha)))
    return words^


def _xl_lars_words(model: PythonObject, fields: PythonObject, lasso: Bool) raises -> List[Float64]:
    """Kinds 6, 7: `xl_fit_lars_unpack`'s refusals, then the four (Lars)
    or five (LassoLars) words."""
    _xl_lars_refuse(model, fields, lasso)
    return _xl_lars_param_words(model, fields, lasso)


def _xl_quantile_refuse(fields: PythonObject) raises:
    """Kind 8: the old `xl_fit_quantile_unpack`'s checks before X, in its
    words and order."""
    var nk = x_linear_keys()
    var q = py_item(fields, nk[].k_quantile)
    if not (_lt(PythonObject(0), q) and _lt(q, PythonObject(1))):
        raise Error("mojolearn QuantileRegressor: quantile must be strictly between 0 and 1")
    if not _ge(py_item(fields, nk[].k_alpha), PythonObject(0)):
        raise Error("mojolearn QuantileRegressor: alpha must be >= 0")


def _xl_quantile_param_words(fields: PythonObject) raises -> List[Float64]:
    """Kind 8: the six NEW words (no checks: a fit checked them first, an
    import of a fitted model reads them only)."""
    var nk = x_linear_keys()
    return [Float64(XL_MEMBER_QUANTILE), _intercept_word(fields), Float64(_int(py_item(fields, nk[].k_max_iter))),
        _float(py_item(fields, nk[].k_quantile)), _float(py_item(fields, nk[].k_alpha)),
        _float(py_item(fields, nk[].k_tol))]


def _xl_quantile_words(fields: PythonObject) raises -> List[Float64]:
    """Kind 8: `xl_fit_quantile_unpack`'s refusals, then the six words."""
    _xl_quantile_refuse(fields)
    return _xl_quantile_param_words(fields)


def _xl_ridge_classifier_words(model: PythonObject, fields: PythonObject) raises -> List[Float64]:
    """Kind 9: `xl_fit_ridge_classifier_unpack`'s refusals, then the three
    words."""
    var nk = x_linear_keys()
    var name = _name(model)
    if _truth(_attr(model, "positive", PythonObject(False))):
        raise Error("mojolearn " + name + ": positive=True is not implemented")
    if not py_contains(Python.tuple("auto", "cholesky"), _attr(model, "solver", PythonObject("auto"))):
        raise Error("mojolearn " + name + ": solver must be 'auto' or 'cholesky'")
    var alpha = py_item(fields, nk[].k_alpha)
    if not _ge(alpha, PythonObject(0)):
        raise Error("mojolearn RidgeClassifier: alpha must be >= 0")
    return [Float64(XL_MEMBER_RIDGE_CLASSIFIER), _intercept_word(fields), _float(alpha)]


def _xl_listed(pairs: PythonObject, context: PythonObject, mut spec: MselSplitSpec) raises:
    """A user's (train, test) index pairs read ONCE into the spec, as the
    door's `_xl_cv_splits` reads an iterable: the admission of the list,
    each pair as a tuple, its two sides (`as_index_i64`, train then test).
    Every refusal is the door's, in its words and order (lane mf-lin6): the
    list's admission, a pair that is not iterable, a pair that is not two
    sides ("too many / not enough values to unpack"), a side the integer
    admission refuses. No pair at all is the door's "cv produced no (train,
    test) split", raised by the fit (core/xlinear_member.mojo `_cv_sides`,
    `_ridge_cv_splits`) at the moment the door raises it."""
    msel_admit(pairs, prep_native_context(context))
    var b = _b()
    var listed = py_call(b.list, pairs)
    for k in range(len(listed)):  # driver-loop: over the user's pairs (UNPACK, once per admission)
        var pair = py_call(b.tuple, listed[k])
        if len(pair) != 2:
            if len(pair) > 2:
                raise Error("too many values to unpack (expected 2, got " + String(len(pair)) + ")")
            raise Error("not enough values to unpack (expected 2, got " + String(len(pair)) + ")")
        var sides = List[List[Int64]]()
        for side in range(2):  # small-loop(the pair's train then test side)
            var rows = _xl_index_i64(pair[side], String("train") if side == 0 else String("test"), context)
            var count = Int(py=rows.size)
            var words = List[Int64](length=count, fill=Int64(0))
            if count > 0:
                unsafe_memcpy(dest=words.unsafe_ptr(),
                              src=MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=labels_address(rows)),
                              count=count)
            _ = rows  # the copy above read its words
            sides.append(words^)
        spec.listed_train.append(sides[0].copy())
        spec.listed_test.append(sides[1].copy())
    spec.kind = MSEL_SPEC_LISTED


def _xl_spec_pins(var spec: MselSplitSpec, pin: MselRoutePin, context: PythonObject,
                  mut handle: Int) raises -> PythonObject:
    """The spec kept in the spec store (with the x_linear base helper table
    its fold-id and role passes call), its handle, and the pins the owner
    keeps for every fit: the store entry's capsule and the splitters'
    connections."""
    var nk = x_linear_keys()
    spec.rows_helpers = base_helpers_key(py_item(context, nk[].k_xl_helpers))
    handle = msel_spec_mint(spec)
    return Python.tuple(msel_spec_capsule(handle), pin.provider, pin.entries)


def _xl_cv_spec(cv: PythonObject, context: PythonObject, mut handle: Int,
                mut pins: PythonObject) raises:
    """THE SPLITTER CV of an x_linear CV member (lane mf-split5): a cv that is
    one of our splitters (read as the splitter door reads it), an
    `_IterableCV`'s stored pairs or a user's index list (`_xl_listed`), kept
    by handle; each fit splits its own rows by the door's plans (a
    regressor's stratified splitter on its targets' values, as the door's
    split, lane mf-del5). Every cv the door's `_xl_cv_splits` splits is
    taken (lane mf-lin6: `msel_split_spec_read` strict, so a splitter
    setting the door refuses is refused here in the door's words, and one it
    refuses only for some rows is refused by the fit's plan); nothing answers
    False. A user's own splitter object is refused before this,
    never called (`xl_cv_is_callback`); one that reaches here because the
    splitter table answered nothing is refused in the same words."""
    var b = _b()
    var native = prep_native_context(context)
    var spec = MselSplitSpec()
    var pin = MselRoutePin()
    if py_type_is_listed(cv, b):
        _xl_listed(cv, context, spec)
    else:
        var layouts = py_get(native, "family_msel_splitter_layouts")
        if layouts is None or not py_contains(layouts, py_call(b.type, cv)):
            raise Error(XL_CV_CALLBACK_WORDS)
        var sp = MselSplitter(cv, native)
        if sp.kind == SPLITTER_ITERABLE:
            _xl_listed(sp.field("_pairs", native), context, spec)
        elif not msel_split_spec_read(cv, native, spec, pin, True):
            raise Error(XL_CV_CALLBACK_WORDS)
    pins = _xl_spec_pins(spec^, pin, context, handle)


def py_type_is_listed(cv: PythonObject, b: PythonObject) raises -> Bool:
    """An exact list or tuple (the door's iterable cv)."""
    return py_call(b.type, cv) is b.list or py_call(b.type, cv) is b.tuple


def _xl_int_spec(folds: Int, context: PythonObject, mut handle: Int) raises -> PythonObject:
    """RidgeCV's integer cv as a spec (lane mf-split5): an unshuffled KFold of
    `folds` folds marked `int_cv`, so that a fit the door sends down its
    split path (weighted, or fewer than two rows a fold) splits its rows by
    the same KFold plan the door's `_xl_default_folds` uses."""
    var native = prep_native_context(context)
    var spec = MselSplitSpec()
    spec.kind = MSEL_SPEC_KFOLD
    spec.k = folds
    spec.int_cv = True
    var pin = msel_split_route(native, False)
    spec.route = pin.route
    return _xl_spec_pins(spec^, pin, context, handle)


def _xl_ridge_cv_words(fields: PythonObject, context: PythonObject,
                       mut pins: PythonObject) raises -> List[Float64]:
    """Kind 10: `xl_fit_ridge_cv_unpack`'s refusals, then 5 + A words, word 3
    minus the handle of the cv's splitter spec (an integer cv, one of our
    splitters or an index list; lane mf-split5; every cv the door splits,
    lane mf-lin6: `_xl_cv_spec`); `pins` the spec's pins."""
    var nk = x_linear_keys()
    var b = _b()
    if py_item(fields, nk[].k_scoring) is not None or _truth(py_item(fields, nk[].k_alpha_per_target)):
        raise Error("mojolearn RidgeCV: only scoring=None, alpha_per_target=False are implemented")
    var given = py_item(fields, nk[].k_alphas)
    var listed = given if Bool(py=py_call(b.hasattr, given, PythonObject("__len__"))) else Python.list(given)
    var floats = py_call(b.list, py_call(b.map, b.float, listed))
    var grid = len(floats)
    var words: List[Float64] = [Float64(XL_MEMBER_RIDGE_CV), _intercept_word(fields),
        1.0 if _truth(py_item(fields, nk[].k_store_cv_results)) else 0.0, 0.0, Float64(grid)]
    var refuse = grid == 0
    for i in range(grid):  # driver-loop: over the alpha grid
        var alpha = Float64(py=floats[i])
        refuse = refuse or not (alpha > 0)
        words.append(alpha)
    if refuse:
        raise Error("mojolearn RidgeCV: alphas must be positive")
    var cv = py_item(fields, nk[].k_cv)
    if cv is None:
        return words^
    if xl_cv_is_callback(cv, context):
        raise Error(XL_CV_CALLBACK_WORDS)  # a user's own splitter object: never called (lane mf-split4b)
    if _truth(py_item(fields, nk[].k_store_cv_results)):
        raise Error("cv!=None and store_cv_results=True are incompatible")
    var handle = 0
    if _xl_is_int_cv(cv, context):
        pins = _xl_int_spec(_int(cv), context, handle)
    else:
        _xl_cv_spec(cv, context, handle, pins)
    words[3] = -Float64(handle)
    return words^


def _xl_enetcv_ratios(model: PythonObject, fields: PythonObject, elastic: Bool) raises -> PythonObject:
    """Kinds 11, 12, the first refusals of `_xl_enetcv_unpack` in its order
    (selection, the l1_ratio range); returns the l1_ratio grid as floats
    (LassoCV: [1.0])."""
    var nk = x_linear_keys()
    var name = _name(model)
    var b = _b()
    if not _eq(py_item(fields, nk[].k_selection), PythonObject("cyclic")):
        raise Error("mojolearn " + name + ": selection='random' is not implemented")
    var ratios = Python.list(PythonObject(1.0))
    if elastic:
        var given = py_item(fields, nk[].k_l1_ratio)
        var listed = py_call(b.list, given) if Bool(py=py_call(b.hasattr, given, PythonObject("__len__"))) else Python.list(given)
        ratios = py_call(b.list, py_call(b.map, b.float, listed))
    var L = len(ratios)
    for i in range(L):  # driver-loop: over the l1_ratio grid
        var r = Float64(py=ratios[i])
        if not (r > 0 and r <= 1):
            raise Error("mojolearn " + name + ": l1_ratio must be in (0, 1]")
    return ratios


def _xl_enetcv_grid(model: PythonObject, fields: PythonObject, mut explicit: Bool,
    mut values: PythonObject) raises -> Int:
    """Kinds 11, 12: the alpha grid's length (`explicit` and the user's
    values sorted descending when given) and its empty-grid refusal, as
    `_xl_enetcv_unpack`."""
    var nk = x_linear_keys()
    var b = _b()
    var alphas = py_item(fields, nk[].k_alphas)
    var n_alphas = _attr(model, "n_alphas", PythonObject(None))
    var grid = 0
    explicit = False
    if _is_int(alphas):
        grid = _int(alphas)
    elif alphas is None or py_contains(Python.tuple("warn", "deprecated"), alphas):
        grid = _int(n_alphas) if _is_int_plain(n_alphas) else 100
    else:
        explicit = True
        values = py_call(b.sorted, py_call(b.map, b.float, alphas), reverse=PythonObject(True))
        grid = len(values)
    if grid < 1:
        raise Error("mojolearn " + _name(model) + ": at least one alpha is required")
    return grid


def _xl_enetcv_param_words(fields: PythonObject, elastic: Bool, folds: Int, grid: Int, explicit: Bool,
    ratios: PythonObject, values: PythonObject) raises -> List[Float64]:
    """Kinds 11, 12: the 10 + L (+ G) NEW words (core/xlinear_member.mojo)."""
    var nk = x_linear_keys()
    var L = len(ratios)
    var kind = XL_MEMBER_ELASTIC_NET_CV if elastic else XL_MEMBER_LASSO_CV
    var words: List[Float64] = [Float64(kind), _intercept_word(fields), Float64(_int(py_item(fields, nk[].k_max_iter))),
        _float(py_item(fields, nk[].k_eps)), _float(py_item(fields, nk[].k_tol)),
        1.0 if _truth(py_item(fields, nk[].k_positive)) else 0.0, Float64(folds), Float64(grid),
        1.0 if explicit else 0.0, Float64(L)]
    for i in range(L):  # driver-loop: over the l1_ratio grid
        words.append(Float64(py=ratios[i]))
    if explicit:
        for i in range(grid):  # driver-loop: over the user alpha grid
            words.append(Float64(py=values[i]))
    return words^


def _xl_enetcv_words(model: PythonObject, fields: PythonObject, context: PythonObject, elastic: Bool,
    mut pins: PythonObject) raises -> List[Float64]:
    """Kinds 11, 12: `_xl_enetcv_unpack`'s refusals (selection, the
    l1_ratio range, the cv count, an empty grid), then 10 + L (+ G) words;
    word 6 minus the handle of the cv's splitter spec for one of our
    splitters or an index list (lane mf-split5; every cv the door splits,
    lane mf-lin6: `_xl_cv_spec`); `pins` the spec's pins."""
    var b = _b()
    var nk = x_linear_keys()
    var ratios = _xl_enetcv_ratios(model, fields, elastic)
    var cv = py_item(fields, nk[].k_cv)
    var folds = 5
    if cv is not None:
        if xl_cv_is_callback(cv, context):
            raise Error(XL_CV_CALLBACK_WORDS)  # a user's own splitter object: never called (lane mf-split4b)
        if not _xl_is_int_cv(cv, context):
            var handle = 0
            _xl_cv_spec(cv, context, handle, pins)
            folds = -handle
        else:
            var k = py_call(b.int, cv)
            if not _is_int(k) or _lt(k, PythonObject(2)):
                raise Error("mojolearn: cv must be None or an int in [2, n_samples]")
            folds = _int(k)
    var explicit = False
    var values = Python.list()
    var grid = _xl_enetcv_grid(model, fields, explicit, values)
    return _xl_enetcv_param_words(fields, elastic, folds, grid, explicit, ratios, values)


def _xl_logistic_cv_refuse(fields: PythonObject) raises:
    """`xl_fit_logistic_cv_unpack`'s first refusals (penalty, scoring,
    refit, solver), in its order and words."""
    var nk = x_linear_keys()
    if not _eq(py_item(fields, nk[].k_penalty), PythonObject("l2")) or _truth(py_item(fields, nk[].k_dual)) or py_item(fields, nk[].k_l1_ratios) is not None:
        raise Error("mojolearn LogisticRegressionCV: only penalty='l2' (primal) is implemented")
    if py_item(fields, nk[].k_scoring) is not None or not _truth(py_item(fields, nk[].k_refit)):
        raise Error("mojolearn LogisticRegressionCV: scoring and refit=False are not implemented")
    if not py_contains(Python.tuple("lbfgs", "newton-cg", "newton-cholesky"), py_item(fields, nk[].k_solver)):
        raise Error("mojolearn LogisticRegressionCV: solver must be lbfgs (newton-* run L-BFGS too)")


def _xl_logistic_cv_words(fields: PythonObject, context: PythonObject,
                          mut pins: PythonObject) raises -> List[Float64]:
    """Kind 13: `xl_fit_logistic_cv_unpack`'s refusals (penalty, scoring,
    refit, solver), then 7 + C words (and, for an exact dict class_weight,
    word 5 = 2 and the pending class-weight tail: lane mf-adm3, filled over
    the caller's labels by `member_cw_fill`; a value the door refuses: the
    INVALID tail); word 4 minus the handle of the cv's splitter spec for one
    of our splitters or an index list (lane mf-split5; every cv the door
    splits, lane mf-lin6: `_xl_cv_spec`); `pins` the spec's pins."""
    var nk = x_linear_keys()
    _xl_logistic_cv_refuse(fields)
    var class_weight = py_item(fields, nk[].k_class_weight)
    var balanced = False
    var keyed = False
    var invalid = False
    if class_weight is not None:
        # THE FALLBACK RULE (lane mf-cal5): every value the fit door accepts is admitted; -1 is a value it
        # refuses: the INVALID tail, whose words the FIT caller's UNPACK raises (lane mf-left4).
        var weighting = member_cw_kind_accepted(MEMBER_FAMILY_XLINEAR, PythonObject(None), class_weight, _b())
        if weighting == MEMBER_CW_DICT:
            keyed = True
        elif weighting == MEMBER_CW_BALANCED:
            balanced = True
        else:
            invalid = True
    var cv = py_item(fields, nk[].k_cv)
    var folds = 5
    if cv is not None:
        if xl_cv_is_callback(cv, context):
            raise Error(XL_CV_CALLBACK_WORDS)  # a user's own splitter object: never called (lane mf-split4b)
        if not _xl_is_int_cv(cv, context):
            var handle = 0
            _xl_cv_spec(cv, context, handle, pins)
            folds = -handle
        else:
            folds = _int(cv)
    var cs = _xl_cs_grid(py_item(fields, nk[].k_Cs), context)
    var words: List[Float64] = [Float64(XL_MEMBER_LOGISTIC_CV), _intercept_word(fields),
        Float64(_int(py_item(fields, nk[].k_max_iter))), _float(py_item(fields, nk[].k_tol)), Float64(folds),
        2.0 if (keyed or invalid) else (1.0 if balanced else 0.0), Float64(len(cs))]
    for i in range(len(cs)):  # driver-loop: over the Cs grid
        words.append(cs[i])
    if keyed:
        member_cw_pending_words(words)
    elif invalid:
        member_cw_invalid_words(words)
    return words^


def _xl_isotonic_check(fields: PythonObject) raises:
    """IsotonicRegression.fit's first refusal (out_of_bounds), the old
    `xl_isotonic_fit_unpack`'s words (moved here, lane typed-core-L1 wave 4h)."""
    var nk = x_linear_keys()
    if not py_contains(Python.tuple("nan", "clip", "raise"), py_item(fields, nk[].k_out_of_bounds)):
        raise Error("mojolearn IsotonicRegression: out_of_bounds must be 'nan', 'clip' or 'raise'")


def _xl_isotonic_oob(fields: PythonObject) raises -> Float64:
    """The out-of-bounds word (2 'raise', 1 'clip', else 0 'nan'), read as
    the old transform read it on every call."""
    var nk = x_linear_keys()
    var mode = py_item(fields, nk[].k_out_of_bounds)
    return 2.0 if _eq(mode, PythonObject("raise")) else (1.0 if _eq(mode, PythonObject("clip")) else 0.0)


def _xl_isotonic_words(fields: PythonObject) raises -> List[Float64]:
    """Kind 14: `xl_isotonic_fit_unpack`'s refusal (out_of_bounds), then
    the seven words."""
    _xl_isotonic_check(fields)
    return _xl_isotonic_param_words(fields)


def _xl_isotonic_param_words(fields: PythonObject) raises -> List[Float64]:
    """Kind 14's seven NEW words, no refusal (an import of a fitted model:
    the old transform checked nothing)."""
    var nk = x_linear_keys()
    var increasing = py_item(fields, nk[].k_increasing)
    var direction = 2.0 if _eq(increasing, PythonObject("auto")) else (1.0 if _truth(increasing) else 0.0)
    var y_min = py_item(fields, nk[].k_y_min)
    var y_max = py_item(fields, nk[].k_y_max)
    var oob = _xl_isotonic_oob(fields)
    return [Float64(XL_MEMBER_ISOTONIC), direction, 0.0 if y_min is None else 1.0, _xl_or(y_min, 0.0),
        0.0 if y_max is None else 1.0, _xl_or(y_max, 0.0), oob]


def _xl_isotonic_import_words(fields: PythonObject) raises -> List[Float64]:
    """Kind 14's words for an import of a fitted model: the kind and the
    out-of-bounds word only (the member's transform reads word 6 alone; the
    old transform read out_of_bounds, never increasing / y_min / y_max, so a
    value set there after fit does not refuse a transform; lane typed-core-L1
    audit, 2026-12-04)."""
    return [Float64(XL_MEMBER_ISOTONIC), 0.0, 0.0, 0.0, 0.0, 0.0, _xl_isotonic_oob(fields)]


def _intercept_word(fields: PythonObject) raises -> Float64:
    var nk = x_linear_keys()
    return 1.0 if _truth(py_item(fields, nk[].k_fit_intercept)) else 0.0


def xlinear_member_admit(model: PythonObject, fields: PythonObject, kind: Int, context: PythonObject,
    b: PythonObject, mut owner: MemberOwner) raises -> Bool:
    """UNPACK: fill `owner.plan.route`, `owner.plan.params` and `owner.pins`
    from the unfitted estimator. Always True: every cv the CV kinds' doors
    split is a spec (lane mf-lin6); every refusal is the door's, in its
    words."""
    var nk = x_linear_keys()
    var words: List[Float64]
    # THE SPLITTER CV's pins (lane mf-split5; None: no spec).
    var spec_pins = PythonObject(None)
    if kind >= 0 and kind <= 2:
        words = _xl_glm_words(model, fields, kind)
    elif kind == XL_MEMBER_HUBER:
        words = _xl_huber_words(fields)
    elif kind == XL_MEMBER_BAYES:
        words = _xl_bayes_words(model, fields)
    elif kind == XL_MEMBER_ARD:
        words = _xl_ard_words(model, fields)
    elif kind == XL_MEMBER_LARS or kind == XL_MEMBER_LASSO_LARS:
        words = _xl_lars_words(model, fields, kind == XL_MEMBER_LASSO_LARS)
    elif kind == XL_MEMBER_QUANTILE:
        words = _xl_quantile_words(fields)
    elif kind == XL_MEMBER_RIDGE_CLASSIFIER:
        # A class_weight is the tail from word 3 (lane mf-adm3): 'balanced',
        # or a dict's pending table the caller fills over its labels
        # (`member_cw_fill`); any other value keeps the estimator's own doors.
        var weighting = member_cw_kind_accepted(MEMBER_FAMILY_XLINEAR, model, py_item(fields, nk[].k_class_weight), b)
        if weighting < 0:
            # A value the fit door refuses (lane mf-left4): the INVALID tail (-1 is never a value the door
            # accepts: lane mf-cal5).
            weighting = MEMBER_CW_INVALID
        words = _xl_ridge_classifier_words(model, fields)
        if weighting == MEMBER_CW_BALANCED:
            member_cw_balanced_words(words)
        elif weighting == MEMBER_CW_DICT:
            member_cw_pending_words(words)
        elif weighting == MEMBER_CW_INVALID:
            member_cw_invalid_words(words)
    elif kind == XL_MEMBER_RIDGE_CV:
        words = _xl_ridge_cv_words(fields, context, spec_pins)
    elif kind == XL_MEMBER_LASSO_CV:
        words = _xl_enetcv_words(model, fields, context, False, spec_pins)
    elif kind == XL_MEMBER_ELASTIC_NET_CV:
        words = _xl_enetcv_words(model, fields, context, True, spec_pins)
    elif kind == XL_MEMBER_LOGISTIC_CV:
        words = _xl_logistic_cv_words(fields, context, spec_pins)
    elif kind == XL_MEMBER_ISOTONIC:
        words = _xl_isotonic_words(fields)
    else:
        raise Error("RuntimeError: mojolearn: unknown XLinear member kind " + String(kind))
    var ops = xl_route(model, fields, context, False)
    xl_ops_require(ops)
    var route = device_route_value(ops.owner)
    if not route.has_fifth:
        # The metrics image's R^2 entry the estimator's own score reaches
        # (its process tier, the route's device), when that image is loaded.
        var metric_mode = 1 if String(py_item(py_item(context, nk[].k_backend_fields), nk[].k__DEFAULT_MODE)) == "identical" else 0
        try:
            var entry = metrics_r2_entry(MetricsEntryKey(metric_mode, route.vendor))
            route.fifth = EntryRef(entry, entry_ref_word(metric_mode, route.vendor, MR_OP_COUNT))
            route.has_fifth = True
        except problem:
            # Not loaded: score is refused in words; the caller runs its own metric.
            _ = String(problem)
    owner.plan.route = route
    owner.plan.params = words^
    owner.pins = Python.tuple(ops.owner, ops.scope, spec_pins)
    return True


def _bool_list(address: Int, count: Int) raises -> PythonObject:
    """One Python list of bools from `count` int32 words (0 / 1), published
    straight into its slots (bindings/x_linear_regressors_pack.mojo
    `_xl_huber_mask`'s form)."""
    ref cpy = Python().cpython()
    var raw = cpy.lib.get_function[PyObjectPtr]("PyList_New")(count)
    if not raw:
        raise cpy.unsafe_get_error()
    var out = PythonObject(from_owned=raw)
    var box = cpy.lib.get_function[PyObjectPtr]("PyBool_FromLong")
    var set_item = cpy.lib.get_function[c_int]("PyList_SetItem")
    var data = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=address)
    for i in range(count):  # driver-loop: publish completed native result words as Python bool slots
        var item = box(c_long(data[i] != 0))
        if not item:
            raise cpy.unsafe_get_error()
        if set_item(out._obj_ptr, i, item) != 0:
            raise cpy.unsafe_get_error()
    return out


def xlinear_member_pack(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan, state: Int) raises:
    """PACK: write the fitted attributes of state `state` into `model`, as
    the estimator's own fit does (bindings/x_linear_regressors_pack.mojo)."""
    var nk = x_linear_keys()
    var kind = Int(plan.params[0])
    var call = MemberCall(plan.route, state)
    if kind == XL_MEMBER_ISOTONIC:
        _xl_isotonic_pack(fields, context, plan, call)
        return
    if kind == XL_MEMBER_RIDGE_CLASSIFIER or kind == XL_MEMBER_LOGISTIC_CV:
        # coef_ (T, d), intercept_ (T,), n_features_in_; classes_ is the caller's PACK
        # (LogisticRegressionCV takes the labels: its scores_ is keyed by them).
        var logcv = kind == XL_MEMBER_LOGISTIC_CV
        var labels = PythonObject(None)
        if logcv:
            labels = member_labels_take(fields, b)
            if labels is not None:
                py_setitem(fields, nk[].k_classes_, labels)
        call.block = MEMBER_BLOCK_COEF
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        var outputs = call.dst.rows
        var d = call.dst.cols
        var weights = classical_array(outputs, d, context)
        unsafe_memcpy(dest=f32_ptr(Int(py=classical_address(weights))), src=f32_ptr(call.dst.data), count=outputs * d)
        call.block = MEMBER_BLOCK_INTERCEPT
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        var offsets = classical_array(outputs, 0, context)
        unsafe_memcpy(dest=f32_ptr(Int(py=classical_address(offsets))), src=f32_ptr(call.dst.data), count=outputs)
        var classes = call.classes
        var blocks = call.out_cols
        py_setitem(fields, nk[].k_coef_, weights)
        py_setitem(fields, nk[].k_intercept_, offsets)
        if logcv:
            _xl_logistic_cv_pack(fields, context, plan, call, labels, outputs, classes, blocks)
        py_setitem(fields, nk[].k_n_features_in_, PythonObject(d))
        return
    call.block = MEMBER_BLOCK_COEF
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    var cols = call.dst.cols
    var coef = classical_array(cols, 0, context)
    unsafe_memcpy(dest=f32_ptr(Int(py=classical_address(coef))), src=f32_ptr(call.dst.data), count=cols)
    var blocks = call.out_cols
    call.block = MEMBER_BLOCK_SCALARS
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
    # float32 words, published as Python floats (the result words' rounding)
    var intercept = Float64(Float32(scalars[0]))
    py_setitem(fields, nk[].k_coef_, coef)
    py_setitem(fields, nk[].k_intercept_, PythonObject(intercept))
    if kind == XL_MEMBER_HUBER:
        py_setitem(fields, nk[].k_scale_, PythonObject(Float64(Float32(scalars[1]))))
        py_setitem(fields, nk[].k_n_iter_, PythonObject(Int(scalars[2])))
        py_setitem(fields, nk[].k_n_features_in_, PythonObject(cols))
        if blocks > 2:
            call.block = XL_MEMBER_BLOCK_OUTLIERS
            _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
            py_setitem(fields, nk[].k_outliers_, _bool_list(call.dst.data, call.dst.cols))
        return
    if kind == XL_MEMBER_BAYES:
        py_setitem(fields, nk[].k_alpha_, PythonObject(Float64(Float32(scalars[1]))))
        py_setitem(fields, nk[].k_lambda_, PythonObject(Float64(Float32(scalars[2]))))
        py_setitem(fields, nk[].k_n_iter_, PythonObject(Int(scalars[3])))
        py_setitem(fields, nk[].k_n_features_in_, PythonObject(cols))
        _xl_posterior_pack(fields, context, plan, call, blocks, cols)
        return
    if kind == XL_MEMBER_ARD:
        py_setitem(fields, nk[].k_alpha_, PythonObject(Float64(Float32(scalars[1]))))
        py_setitem(fields, nk[].k_n_iter_, PythonObject(Int(scalars[2])))
        py_setitem(fields, nk[].k_n_features_in_, PythonObject(cols))
        if blocks > 2:
            call.block = XL_MEMBER_BLOCK_LAMBDA
            _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
            var lam = classical_array(call.dst.cols, 0, context)
            unsafe_memcpy(dest=f32_ptr(Int(py=classical_address(lam))), src=f32_ptr(call.dst.data),
                count=call.dst.cols)
            py_setitem(fields, nk[].k_lambda_, lam)
        _xl_posterior_pack(fields, context, plan, call, blocks, cols)
        return
    if kind == XL_MEMBER_RIDGE_CV:
        py_setitem(fields, nk[].k_alpha_, PythonObject(scalars[1]))
        py_setitem(fields, nk[].k_best_score_, PythonObject(scalars[2]))
        if blocks > 2:
            call.block = XL_MEMBER_BLOCK_CV_RESULTS
            _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
            var table = classical_array(call.dst.cols, 0, context)
            unsafe_memcpy(dest=f32_ptr(Int(py=classical_address(table))), src=f32_ptr(call.dst.data),
                count=call.dst.cols)
            py_setitem(fields, nk[].k_cv_results_, table)
        py_setitem(fields, nk[].k_n_features_in_, PythonObject(cols))
        return
    if kind == XL_MEMBER_LASSO_CV or kind == XL_MEMBER_ELASTIC_NET_CV:
        # `_xl_enetcv_pack`'s order: alpha_, n_iter_, alphas_, mse_path_, n_features_in_ (then l1_ratio_)
        var alpha = Float64(Float32(scalars[1]))
        var l1_ratio = scalars[2]
        var n_iter = Int(scalars[3])
        py_setitem(fields, nk[].k_alpha_, PythonObject(alpha))
        py_setitem(fields, nk[].k_n_iter_, PythonObject(n_iter))
        if blocks > 2:
            var L = Int(plan.params[9])
            var grid = Int(plan.params[7])
            call.block = XL_MEMBER_BLOCK_ALPHAS
            _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
            var path = admitted_array(Python.tuple(grid) if L == 1 else Python.tuple(L, grid), "<f4", context)
            unsafe_memcpy(dest=f32_ptr(Int(py=classical_address(path))), src=f32_ptr(call.dst.data), count=L * grid)
            py_setitem(fields, nk[].k_alphas_, path)
            call.block = XL_MEMBER_BLOCK_MSE_PATH
            _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
            # The fit's fold count (a splitter's is the fit's: lane mf-split5).
            var folds = call.dst.cols
            var mse = admitted_array(Python.tuple(grid, folds) if L == 1 else Python.tuple(L, grid, folds), "<f4",
                context)
            unsafe_memcpy(dest=f32_ptr(Int(py=classical_address(mse))), src=f32_ptr(call.dst.data),
                count=L * grid * folds)
            py_setitem(fields, nk[].k_mse_path_, mse)
        py_setitem(fields, nk[].k_n_features_in_, PythonObject(cols))
        if kind == XL_MEMBER_ELASTIC_NET_CV:
            py_setitem(fields, nk[].k_l1_ratio_, PythonObject(l1_ratio))
        return
    if kind == XL_MEMBER_LARS or kind == XL_MEMBER_LASSO_LARS:
        py_setitem(fields, nk[].k_n_iter_, PythonObject(Int(scalars[1])))
        py_setitem(fields, nk[].k_alpha_, PythonObject(Float64(Float32(scalars[2]))))
        if blocks > 2:
            call.block = XL_MEMBER_BLOCK_ACTIVE
            _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
            var words = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
            var active = List[Int](capacity=call.dst.cols)
            for i in range(call.dst.cols):  # driver-loop: over the active features (model structure)
                active.append(Int(words[i]))
            py_setitem(fields, nk[].k_active_, py_list_int(active))
        py_setitem(fields, nk[].k_n_features_in_, PythonObject(cols))
        return
    py_setitem(fields, nk[].k_n_iter_, PythonObject(Int(scalars[1])))
    py_setitem(fields, nk[].k_n_features_in_, PythonObject(cols))
    if kind <= 2:
        # the GLM's prediction link; QuantileRegressor keeps the class's identity
        py_setitem(fields, nk[].k__link, PythonObject(LINK_EXP if plan.params[3] == 1.0 else LINK_IDENTITY))


def _xl_logistic_cv_pack(fields: PythonObject, context: PythonObject, plan: MemberPlan, mut call: MemberCall,
    labels: PythonObject, kp: Int, classes: Int, blocks: Int) raises:
    """Kind 13 after coef_ / intercept_: `Cs_`, `C_` (one entry per fitted
    problem), `n_iter_`, `scores_` (one (folds, Cs) table per class label;
    the first label is skipped for two classes) as
    `xl_fit_logistic_cv_pack` writes them. Without labels the tables are
    keyed by the class codes."""
    var nk = x_linear_keys()
    var nc = Int(plan.params[6])
    call.block = MEMBER_BLOCK_SCALARS
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
    var chosen_c = scalars[0]
    var n_iter = Int(scalars[1])
    var cs = List[Float64](capacity=nc)
    for i in range(nc):  # driver-loop: over the Cs grid
        cs.append(plan.params[7 + i])
    py_setitem(fields, nk[].k_Cs_, py_list_f64(cs))
    var chosen = Python.list()
    for c in range(kp):  # driver-loop: over the fitted problems (model structure)
        _ = py_call(chosen.append, PythonObject(chosen_c))
    py_setitem(fields, nk[].k_C_, chosen)
    py_setitem(fields, nk[].k_n_iter_, PythonObject(n_iter))
    var scores = Python.dict()
    if blocks > 3:
        call.block = XL_MEMBER_BLOCK_SCORES
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        # The fit's fold count (a splitter's is the fit's: lane mf-split5).
        var folds = call.dst.rows
        var names = py_call(_b().list, labels) if labels is not None else Python.list()
        var first = 1 if kp == 1 else 0
        for c in range(first, classes):  # driver-loop: over the class labels (one score table each)
            var table = admitted_array(Python.tuple(folds, nc), "<f4", context)
            unsafe_memcpy(dest=f32_ptr(Int(py=classical_address(table))), src=f32_ptr(call.dst.data),
                count=folds * nc)
            py_setitem(scores, names[c] if labels is not None else PythonObject(c), table)
    py_setitem(fields, nk[].k_scores_, scores)


def _xl_isotonic_pack(fields: PythonObject, context: PythonObject, plan: MemberPlan, mut call: MemberCall) raises:
    """Kind 14: `increasing_`, `X_min_`, `X_max_`, `X_thresholds_`,
    `y_thresholds_` and `n_features_in_` as `xl_isotonic_fit_pack` writes
    them."""
    var nk = x_linear_keys()
    call.block = MEMBER_BLOCK_SCALARS
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
    var rising = scalars[0] != 0.0
    var x_min = scalars[1]
    var x_max = scalars[2]
    call.block = XL_MEMBER_BLOCK_THRESHOLDS
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    var k = call.dst.cols
    var xs = admitted_array(Python.tuple(k), "<f4", context)
    var ys = admitted_array(Python.tuple(k), "<f4", context)
    unsafe_memcpy(dest=f32_ptr(Int(py=classical_address(xs))), src=f32_ptr(call.dst.data), count=k)
    unsafe_memcpy(dest=f32_ptr(Int(py=classical_address(ys))), src=f32_ptr(call.dst.data + 4 * k), count=k)
    py_setitem(fields, nk[].k_increasing_, PythonObject(rising))
    py_setitem(fields, nk[].k_X_min_, PythonObject(x_min))
    py_setitem(fields, nk[].k_X_max_, PythonObject(x_max))
    py_setitem(fields, nk[].k_X_thresholds_, xs)
    py_setitem(fields, nk[].k_y_thresholds_, ys)
    py_setitem(fields, nk[].k_n_features_in_, PythonObject(1))


def _xl_posterior_pack(fields: PythonObject, context: PythonObject, plan: MemberPlan, mut call: MemberCall,
    blocks: Int, cols: Int) raises:
    """The posterior fields `xl_fit_bayes_pack` / `xl_fit_ard_pack` write,
    from the state's posterior blocks when it holds them (lane mf-iterimp2):
    BayesianRidge its factor (V, ev; sigma_ is formed on its first read, so
    a kept one is dropped), ARDRegression its sigma_; X_offset_ and X_scale_."""
    var nk = x_linear_keys()
    var ard = Int(plan.params[0]) == XL_MEMBER_ARD
    var named = XL_MEMBER_BLOCK_SIGMA if ard else XL_MEMBER_BLOCK_FACTOR
    var held = False
    for i in range(blocks):  # driver-loop: over the state's few fitted blocks (names by index)
        call.block = i
        call.flags = MEMBER_BLOCK_BY_INDEX
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        held = held or call.block == named
    call.flags = 0
    if not held:
        return
    call.block = XL_MEMBER_BLOCK_X_OFFSET
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    var offset = classical_array(cols, 0, context)
    if cols > 0:
        unsafe_memcpy(dest=f32_ptr(Int(py=classical_address(offset))), src=f32_ptr(call.dst.data), count=cols)
    call.block = named
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    if ard:
        var dk = call.dst.rows
        # (0, 0) when an ARD fit kept no feature, as its own fit publishes it
        var sigma = admitted_array(Python.tuple(0, 0), "<f4", context)
        if dk > 0:
            sigma = classical_array(dk, dk, context)
            unsafe_memcpy(dest=f32_ptr(Int(py=classical_address(sigma))), src=f32_ptr(call.dst.data),
                count=dk * dk)
        py_setitem(fields, nk[].k_sigma_, sigma)
    else:
        var d = call.dst.cols
        var v = classical_array(d, d, context)
        var ev = classical_array(d, 0, context)
        if d > 0:
            unsafe_memcpy(dest=f32_ptr(Int(py=classical_address(v))), src=f32_ptr(call.dst.data), count=d * d)
            unsafe_memcpy(dest=f32_ptr(Int(py=classical_address(ev))), src=f32_ptr(call.dst.data) + d * d, count=d)
        py_setitem(fields, nk[].k__bayes_v, v)
        py_setitem(fields, nk[].k__bayes_ev, ev)
        _ = py_call(_b().dict.pop, fields, nk[].k__bayes_sigma, PythonObject(None))
    py_setitem(fields, nk[].k_X_offset_, offset)
    py_setitem(fields, nk[].k_X_scale_, labels_full_f32(cols, 1.0, context))


def _xl_posterior_read(fields: PythonObject, context: PythonObject, plan: MemberPlan, mut call: MemberCall,
    ard: Bool, s_source: PythonObject, offset_source: PythonObject) raises:
    """`_xl_posterior_state(query=True)`: the posterior read as the old predict(return_std) read it (f2ed0dbf1e
    bindings/x_linear_native_door.mojo `xl_bayes_predict_std` :404-434: `_xl_words` each, no finite scan, an
    empty ARD sigma_ not read), ALL admitted before ANY block is imported: a field that does not admit, or a
    BayesianRidge factor whose sizes disagree, imports no posterior at all (a plain predict does not read it;
    predict(return_std) then finds no held posterior and refuses in the old words, `_xl_posterior_refuse`)."""
    var nk = x_linear_keys()
    var s_keep = PythonObject(None)
    var s_address = 0
    var s_rows = 0
    var s_cols = 0
    var offset_keep = PythonObject(None)
    var offset_address = 0
    var offset_words = 0
    var other_keep = PythonObject(None)
    var other_address = 0
    var other_words = 0
    try:
        if Int(py=s_source.size) > 0:
            var s = _xl_words(s_source, "sigma_" if ard else "posterior factor", context)
            s_keep = s.array
            s_address = s.address
            s_rows = s.rows
            s_cols = s.cols
        var offset = _xl_words(offset_source, "X_offset_", context)
        offset_keep = offset.array
        offset_address = offset.address
        offset_words = offset.rows * offset.cols
        if ard:
            var lambdas = _xl_words(py_item(fields, nk[].k_lambda_), "lambda_", context)
            other_keep = lambdas.array
            other_address = lambdas.address
            other_words = lambdas.rows * lambdas.cols
        else:
            var ev_source = py_get(fields, nk[].k__bayes_ev)
            if ev_source is None:
                return
            var ev = _xl_words(ev_source, "posterior factor", context)
            other_keep = ev.array
            other_address = ev.address
            other_words = ev.rows * ev.cols
    except:
        return
    if ard and s_rows != s_cols:
        return  # the member's sigma block is square: a non-square sigma_ comes in as no posterior
    call.flags = 0
    if ard:
        if s_rows * s_cols > 0:
            call.block = XL_MEMBER_BLOCK_SIGMA
            call.x = MemberMatrix(s_address, s_rows, s_cols)
            _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    else:
        var d = other_words
        if s_rows * s_cols != d * d or d < 1:
            return
        # one (d + 1) x d block: V's rows, then ev
        var block = classical_array(d + 1, d, context)
        unsafe_memcpy(dest=f32_ptr(Int(py=classical_address(block))), src=f32_ptr(s_address), count=d * d)
        unsafe_memcpy(dest=f32_ptr(Int(py=classical_address(block))) + d * d, src=f32_ptr(other_address), count=d)
        call.block = XL_MEMBER_BLOCK_FACTOR
        call.x = MemberMatrix(Int(py=classical_address(block)), d + 1, d)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        _ = block
    call.block = XL_MEMBER_BLOCK_X_OFFSET
    call.x = MemberMatrix(offset_address, 1, offset_words)
    _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    if ard:
        call.block = XL_MEMBER_BLOCK_LAMBDA
        call.x = MemberMatrix(other_address, 1, other_words)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    _ = s_keep
    _ = offset_keep
    _ = other_keep


def _xl_posterior_state(fields: PythonObject, context: PythonObject, plan: MemberPlan, mut call: MemberCall,
    kind: Int, query: Bool = False) raises:
    """IMPORT of the fitted posterior when the estimator holds it, before
    DONE: X_offset_ and BayesianRidge's factor (its private fields, never
    the public sigma_, which is not read here) or ARDRegression's sigma_
    and lambda_. `query`: a public hold's miss (`_xl_posterior_read`)."""
    var nk = x_linear_keys()
    var ard = kind == XL_MEMBER_ARD
    var s_source = py_get(fields, nk[].k_sigma_ if ard else nk[].k__bayes_v)
    var offset_source = py_get(fields, nk[].k_X_offset_)
    if s_source is None or offset_source is None:
        return
    if query:
        _xl_posterior_read(fields, context, plan, call, ard, s_source, offset_source)
        return
    var offset = admit_x(offset_source, 1, "X_offset_", context)
    call.flags = 0
    var s_words = PythonObject(None)
    var ev = PythonObject(None)
    if ard:
        # an ARD fit that kept no feature has an empty (0, 0) sigma_: nothing to import
        if Int(py=s_source.size) > 0:
            s_words = admit_x(s_source, 2, "sigma_", context)
            call.block = XL_MEMBER_BLOCK_SIGMA
            call.x = MemberMatrix(Int(py=classical_address(s_words)), Int(py=s_words.shape[0]),
                Int(py=s_words.shape[1]))
            _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    else:
        var ev_source = py_get(fields, nk[].k__bayes_ev)
        if ev_source is None:
            return
        s_words = admit_x(s_source, 2, "posterior factor", context)
        ev = admit_x(ev_source, 1, "posterior factor", context)
        var d = Int(py=ev.size)
        if Int(py=s_words.size) != d * d:
            raise Error("ValueError: the posterior factor does not match n_features_in_")
        # one (d + 1) x d block: V's rows, then ev
        var block = classical_array(d + 1, d, context)
        unsafe_memcpy(dest=f32_ptr(Int(py=classical_address(block))), src=f32_ptr(Int(py=classical_address(s_words))),
            count=d * d)
        unsafe_memcpy(dest=f32_ptr(Int(py=classical_address(block))) + d * d,
            src=f32_ptr(Int(py=classical_address(ev))), count=d)
        call.block = XL_MEMBER_BLOCK_FACTOR
        call.x = MemberMatrix(Int(py=classical_address(block)), d + 1, d)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        _ = block
    call.block = XL_MEMBER_BLOCK_X_OFFSET
    call.x = MemberMatrix(Int(py=classical_address(offset)), 1, Int(py=offset.size))
    _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    if ard:
        var lam = admit_x(py_item(fields, nk[].k_lambda_), 1, "lambda_", context)
        call.block = XL_MEMBER_BLOCK_LAMBDA
        call.x = MemberMatrix(Int(py=classical_address(lam)), 1, Int(py=lam.size))
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        _ = lam
    _ = s_words
    _ = ev
    _ = offset


def _count_word(fields: PythonObject, key: PythonObject) raises -> Float64:
    var value = py_get(fields, key)
    if value is None:
        return 0.0
    return Float64(Int(py=value))


def _xl_unread_float(fields: PythonObject, key: PythonObject) raises -> Float64:
    """A fitted scalar no prediction reads, on a public hold miss: its float, 0.0 when absent or not a number
    (the re-point publishes none of them)."""
    var value = py_get(fields, key)
    if value is None:
        return 0.0
    try:
        return Float64(py=value)
    except:
        return 0.0


def _xl_unread_count(fields: PythonObject, key: PythonObject) raises -> Float64:
    """`_count_word` on a public hold miss: 0 when absent or not an integer."""
    try:
        return _count_word(fields, key)
    except:
        return 0.0


def xlinear_member_state(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan, query: Bool = False) raises -> Int:
    """UNPACK: a new member state holding the fitted attributes of `model`
    (coef_ and the kind's scalars; training records are not imported).
    The caller frees it (`member_free`). `query`: a public hold's miss
    (predict, decision_function, predict_proba, score, predict(return_std)
    after unpickle, load, clone or an assigned field), which reads coef_ and
    intercept_ as the old decision read them (f2ed0dbf1e
    bindings/x_linear_common_unpack.mojo `xl_decision_build` -> `_xl_block`
    -> `_xl_words`: their words as they are, any rank, NO finite scan, a
    Python number as one word), the kind's scalars (read by no prediction:
    scale_, alpha_, lambda_, best_score_, l1_ratio_, n_iter_, C_) as 0 when
    absent or not numbers, and the posterior as the old predict(return_std)
    read it (`xl_bayes_predict_std` :397-430: `_xl_words`, no scan), whole or
    not at all (`_xl_posterior_state`). META callers are unchanged."""
    var nk = x_linear_keys()
    var kind = Int(plan.params[0])
    if kind == XL_MEMBER_ISOTONIC:
        return _xl_isotonic_state(fields, context, plan)
    var coefficient_source = py_get(fields, nk[].k_coef_)
    if coefficient_source is None:
        raise Error("NotFittedError: this member is not fitted yet")
    if kind == XL_MEMBER_RIDGE_CLASSIFIER or kind == XL_MEMBER_LOGISTIC_CV:
        return _xl_classifier_state(fields, context, plan, coefficient_source, query)
    if query:
        return _xl_regressor_state_read(fields, context, plan, kind, coefficient_source)
    var coef = admit_x(coefficient_source, 1, "coef_", context)
    var cols = Int(py=coef.size)
    var intercept = Float64(py=py_item(fields, nk[].k_intercept_))
    var scalars: List[Float64]
    if kind == XL_MEMBER_HUBER:
        scalars = [intercept, Float64(py=py_item(fields, nk[].k_scale_)), _count_word(fields, nk[].k_n_iter_)]
    elif kind == XL_MEMBER_BAYES:
        scalars = [intercept, Float64(py=py_item(fields, nk[].k_alpha_)), Float64(py=py_item(fields, nk[].k_lambda_)),
            _count_word(fields, nk[].k_n_iter_)]
    elif kind == XL_MEMBER_ARD:
        scalars = [intercept, Float64(py=py_item(fields, nk[].k_alpha_)), _count_word(fields, nk[].k_n_iter_)]
    elif kind == XL_MEMBER_RIDGE_CV:
        var best = py_get(fields, nk[].k_best_score_)
        scalars = [intercept, Float64(py=py_item(fields, nk[].k_alpha_)),
            0.0 if best is None else Float64(py=best)]
    elif kind == XL_MEMBER_LARS or kind == XL_MEMBER_LASSO_LARS:
        scalars = [intercept, _count_word(fields, nk[].k_n_iter_), Float64(py=py_item(fields, nk[].k_alpha_))]
    elif kind == XL_MEMBER_LASSO_CV or kind == XL_MEMBER_ELASTIC_NET_CV:
        var l1_ratio = 1.0
        if kind == XL_MEMBER_ELASTIC_NET_CV:
            l1_ratio = Float64(py=py_item(fields, nk[].k_l1_ratio_))
        scalars = [intercept, Float64(py=py_item(fields, nk[].k_alpha_)), l1_ratio, _count_word(fields, nk[].k_n_iter_)]
    else:
        scalars = [intercept, _count_word(fields, nk[].k_n_iter_)]
    var call = member_new(plan)
    try:
        call.block = MEMBER_BLOCK_COEF
        call.x = MemberMatrix(Int(py=classical_address(coef)), 1, cols)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, len(scalars), MEMBER_F64)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        if kind == XL_MEMBER_BAYES or kind == XL_MEMBER_ARD:
            _xl_posterior_state(fields, context, plan, call, kind)
        call.block = 0
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = coef
    _ = len(scalars)
    return call.state


def _xl_regressor_state_read(fields: PythonObject, context: PythonObject, plan: MemberPlan, kind: Int,
    coefficient_source: PythonObject) raises -> Int:
    """`xlinear_member_state(query=True)` of a regressor kind: coef_ by `_xl_words` (the old decision's read),
    intercept_ as the hold's word reads it (`_float`), the kind's scalars by `_xl_unread_float` /
    `_xl_unread_count` in the META layout, the posterior (BayesianRidge / ARDRegression) by
    `_xl_posterior_state(query=True)`."""
    var nk = x_linear_keys()
    var coef = _xl_words(coefficient_source, "coef_", context)
    var cols = coef.rows * coef.cols
    var intercept = _xl_intercept_word(py_item(fields, nk[].k_intercept_), context)
    var scalars: List[Float64]
    if kind == XL_MEMBER_HUBER:
        scalars = [intercept, _xl_unread_float(fields, nk[].k_scale_), _xl_unread_count(fields, nk[].k_n_iter_)]
    elif kind == XL_MEMBER_BAYES:
        scalars = [intercept, _xl_unread_float(fields, nk[].k_alpha_), _xl_unread_float(fields, nk[].k_lambda_),
            _xl_unread_count(fields, nk[].k_n_iter_)]
    elif kind == XL_MEMBER_ARD:
        scalars = [intercept, _xl_unread_float(fields, nk[].k_alpha_), _xl_unread_count(fields, nk[].k_n_iter_)]
    elif kind == XL_MEMBER_RIDGE_CV:
        scalars = [intercept, _xl_unread_float(fields, nk[].k_alpha_), _xl_unread_float(fields, nk[].k_best_score_)]
    elif kind == XL_MEMBER_LARS or kind == XL_MEMBER_LASSO_LARS:
        scalars = [intercept, _xl_unread_count(fields, nk[].k_n_iter_), _xl_unread_float(fields, nk[].k_alpha_)]
    elif kind == XL_MEMBER_LASSO_CV or kind == XL_MEMBER_ELASTIC_NET_CV:
        var l1_ratio = 1.0
        if kind == XL_MEMBER_ELASTIC_NET_CV:
            l1_ratio = _xl_unread_float(fields, nk[].k_l1_ratio_)
        scalars = [intercept, _xl_unread_float(fields, nk[].k_alpha_), l1_ratio,
            _xl_unread_count(fields, nk[].k_n_iter_)]
    else:
        scalars = [intercept, _xl_unread_count(fields, nk[].k_n_iter_)]
    var call = member_new(plan)
    try:
        call.block = MEMBER_BLOCK_COEF
        call.x = MemberMatrix(coef.address, 1, cols)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, len(scalars), MEMBER_F64)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        if kind == XL_MEMBER_BAYES or kind == XL_MEMBER_ARD:
            _xl_posterior_state(fields, context, plan, call, kind, True)
        call.block = 0
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = coef^
    _ = len(scalars)
    return call.state


def _xl_classifier_state(fields: PythonObject, context: PythonObject, plan: MemberPlan,
    coefficient_source: PythonObject, query: Bool = False) raises -> Int:
    """Kind 9: coef_ (T, d), intercept_ (T,) and the class count of classes_. `query` (a public hold's miss):
    coef_ and intercept_ by `_xl_words` as the old decision read them (no scan, any rank: T is intercept_'s
    word count, d coef_'s words over T, `xl_block_dims`), LogisticRegressionCV's C_ / n_iter_ (read by no query)
    0 when they do not convert."""
    var nk = x_linear_keys()
    var classes = 0
    if not query:
        var classes_source = py_get(fields, nk[].k_classes_)
        if classes_source is None:
            raise Error("NotFittedError: this member is not fitted yet")
        classes = len(classes_source)
    var coef = PythonObject(None)
    var coef_address = 0
    var intercept = PythonObject(None)
    var intercept_address = 0
    var intercept_words = 0
    var outputs = 0
    var d = 0
    if query:
        var c = _xl_words(coefficient_source, "coef_", context)
        var i = _xl_words(py_item(fields, nk[].k_intercept_), "intercept_", context)
        intercept_words = i.rows * i.cols
        var dims = xl_block_dims(c.rows * c.cols, intercept_words)
        outputs = dims[0]
        d = dims[1]
        coef = c.array
        coef_address = c.address
        intercept = i.array
        intercept_address = i.address
    else:
        coef = admit_x(coefficient_source, 2, "coef_", context)
        coef_address = Int(py=classical_address(coef))
        outputs = Int(py=coef.shape[0])
        d = Int(py=coef.shape[1])
        intercept = admit_x(py_item(fields, nk[].k_intercept_), 1, "intercept_", context)
        intercept_address = Int(py=classical_address(intercept))
        intercept_words = Int(py=intercept.size)
    var logcv = Int(plan.params[0]) == XL_MEMBER_LOGISTIC_CV
    var scalars = List[Float64]()
    if logcv:
        # [C_ (the one chosen C), n_iter_]
        if query:
            var chosen = Float64(0.0)
            try:
                chosen = Float64(py=py_item(py_item(fields, nk[].k_C_), PythonObject(0)))
            except:
                chosen = 0.0
            scalars = [chosen, _xl_unread_count(fields, nk[].k_n_iter_)]
        else:
            scalars = [Float64(py=py_item(py_item(fields, nk[].k_C_), PythonObject(0))),
                _count_word(fields, nk[].k_n_iter_)]
    var call = member_new(plan)
    try:
        call.block = MEMBER_BLOCK_COEF
        call.x = MemberMatrix(coef_address, outputs, d)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        if logcv:
            call.block = MEMBER_BLOCK_SCALARS
            call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, 2, MEMBER_F64)
            _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = MEMBER_BLOCK_INTERCEPT
        call.x = MemberMatrix(intercept_address, 1, intercept_words)
        # `query`: the old decision never read classes_ (predict decodes over
        # it after the decision, in the door), so the import's class count is
        # the one the T decision rows imply (lane R2-LIN: a missing or
        # differently sized classes_ was refused here)
        call.classes = (2 if outputs == 1 else outputs) if query else classes
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = coef
    _ = intercept
    _ = len(scalars)
    return call.state


def _xl_isotonic_state(fields: PythonObject, context: PythonObject, plan: MemberPlan, query: Bool = False) raises -> Int:
    """Kind 14: [increasing_, X_min_, X_max_] and the joined thresholds. `query` (the public hold's miss): the
    thresholds as the old transform read them (f2ed0dbf1e bindings/x_linear_isotonic_unpack.mojo
    `_xl_isotonic_knots` :121-122: `_xl_words`, no finite scan), X_min_ / X_max_ by `_float` (its words), and
    increasing_ (read by no transform) 0 when absent or without a truth value."""
    var nk = x_linear_keys()
    var x_source = py_get(fields, nk[].k_X_thresholds_)
    if x_source is None:
        raise Error("NotFittedError: this member is not fitted yet")
    var xs = PythonObject(None)
    var ys = PythonObject(None)
    var x_at = 0
    var y_at = 0
    var k = 0
    var y_count = 0
    if query:
        var xt = _xl_words(x_source, "X_thresholds_", context)
        var yt = _xl_words(py_item(fields, nk[].k_y_thresholds_), "y_thresholds_", context)
        xs = xt.array
        ys = yt.array
        x_at = xt.address
        y_at = yt.address
        k = xt.rows * xt.cols
        y_count = yt.rows * yt.cols
    else:
        xs = admit_x(x_source, 1, "X_thresholds_", context)
        ys = admit_x(py_item(fields, nk[].k_y_thresholds_), 1, "y_thresholds_", context)
        x_at = Int(py=classical_address(xs))
        y_at = Int(py=classical_address(ys))
        k = Int(py=xs.size)
        y_count = Int(py=ys.size)
    if y_count != k:
        raise Error("ValueError: X_thresholds_ and y_thresholds_ have different lengths")
    var knots = List[Float32](length=2 * k, fill=0.0)
    unsafe_memcpy(dest=knots.unsafe_ptr(), src=f32_ptr(x_at), count=k)
    unsafe_memcpy(dest=knots.unsafe_ptr() + k, src=f32_ptr(y_at), count=k)
    var scalars = List[Float64]()
    if query:
        var rising = 0.0
        try:
            rising = 1.0 if _truth(py_item(fields, nk[].k_increasing_)) else 0.0
        except:
            rising = 0.0
        scalars = [rising, _float(py_item(fields, nk[].k_X_min_)), _float(py_item(fields, nk[].k_X_max_))]
    else:
        scalars = [1.0 if _truth(py_item(fields, nk[].k_increasing_)) else 0.0,
            Float64(py=py_item(fields, nk[].k_X_min_)), Float64(py=py_item(fields, nk[].k_X_max_))]
    var call = member_new(plan)
    try:
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, 3, MEMBER_F64)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = XL_MEMBER_BLOCK_THRESHOLDS
        call.x = MemberMatrix(Int(knots.unsafe_ptr()), 2, k)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = xs
    _ = ys
    _ = len(knots)
    _ = len(scalars)
    return call.state


# ================================================================ THE PUBLIC DOOR
# (lane typed-core-L1, wave 4c, 2026-12-04: Python out of the core). The public
# fits and the shared regressor predict of bindings/x_linear_native_door.mojo
# become, one kind at a time, UNPACK -> member_call -> PACK over THIS family's
# member (core/xlinear_member.mojo), with THE VIEW HOLD
# (bindings/member_held_view_door.mojo): `coef_` IS a view of the member state's
# COEF block (a mojolearn Array, as the old door's `admitted_array` was). UNPACK
# keeps the old door's admissions, refusals and their order; RUN is the member
# (the same `xl_fit_run` / `xl_decision_run` requests on the route's x_linear
# entry); nothing here decides a route or runs a kernel. score stays the door's
# composition (this predict, then the metrics door's R^2).
#
# Converted: PoissonRegressor, GammaRegressor, TweedieRegressor (kinds 0..2),
# HuberRegressor (3), Lars, LassoLars (6, 7) and QuantileRegressor (8); wave 4d:
# BayesianRidge (4) and ARDRegression (5), their posterior fields views too and
# predict(return_std=True) the held state's PREDICT_STD (`xl_bayes_public_predict_std`;
# old `xl_fit_bayes_unpack` / `_pack`, `xl_fit_ard_unpack` / `_pack` deleted, code
# recoverable at 419a8874a2). Old door deleted (code recoverable at f2b535acaf): bindings/x_linear_regressors_unpack.mojo
# `xl_fit_glm_unpack`, `xl_fit_huber_unpack` (and `XlHuberFit`),
# `xl_fit_lars_unpack`, `xl_fit_quantile_unpack`;
# bindings/x_linear_regressors_pack.mojo `xl_fit_glm_pack`, `xl_fit_huber_pack`,
# `xl_fit_lars_pack`, `xl_fit_quantile_pack`.
#
# THE LINK of the shared regressor predict: a GLM's fit writes `_link` in its
# fields (as the old `xl_fit_glm_pack`); every other regressor kind's predict
# reads the class's `_link` (LINK_IDENTITY), as the old predict did (lane
# R2-LIN: no `_link` written for them); an Sgd regressor's fit writes the mark
# XL_LINK_SGD_MEMBER (design item D3 of w7-round2-R2-LIN-RESULT.md).


def _xl_public_plan(model: PythonObject, entries: XLinearOps, context: PythonObject) raises -> MemberPlan:
    """The member plan of this estimator's route: the one its held state was
    made with (a refit resolves nothing), else resolved ONCE here (the kind
    from the class's `_mojolearn_member`). The caller sets the params."""
    var plan = MemberPlan()
    var prior = member_held_route_plan(model, entries.owner, context)
    if prior.published:
        swap(plan, prior.plan)  # moved out of the view: no second copy (SHR-B)
        return plan^
    # the class constant through getattr on the class (`_class_attr`, as `_power`):
    # this door's context connects no public class layouts, so the classical
    # attribute door refused every read (lane TFIX-B)
    var mark = _class_attr(model, "_mojolearn_member")
    # the Sgd family's classes (lane typed-core-L1 wave 4g) run on their own
    # member (core/sgd_member.mojo), every other class here on XLinear's
    plan.family = MEMBER_FAMILY_SGD if Int(py=mark[0]) == MEMBER_FAMILY_SGD else MEMBER_FAMILY_XLINEAR
    plan.kind = Int(py=mark[1])
    plan.route = device_route_value(entries.owner)
    plan.member = member_resolve_family(plan.family, plan.route)
    return plan^


def _xl_plan_link(plan: MemberPlan) -> Int:
    """The prediction's link word of the plan's kind (a GLM's state word;
    every other kind identity)."""
    return LINK_EXP if plan.kind <= 2 and plan.params[3] == 1.0 else LINK_IDENTITY


def _xl_import_words(model: PythonObject, fields: PythonObject, kind: Int, link: Int) raises -> List[Float64]:
    """The NEW words of a fitted model's import (no fit checks: the old
    predict made none): a GLM with its stored link.

    Outside FIT the member reads only word 0 (the kind), a GLM's word 3 (the
    link), ARDRegression's word 8 (threshold_lambda: the kept columns of
    predict(return_std), which the old door read on that call) and
    IsotonicRegression's word 6 (out_of_bounds) (core/xlinear_member.mojo
    `_predict_into`, `_predict_std`, `_isotonic_into`). The old predict read no
    other fit parameter, so an import reads no other field: a parameter set
    after fit to a value the fit would refuse never refuses a predict (lane
    typed-core-L1 audit, 2026-12-04; the other words are zero)."""
    if (kind <= 2 or kind == XL_MEMBER_QUANTILE or kind == XL_MEMBER_HUBER or kind == XL_MEMBER_LARS
            or kind == XL_MEMBER_LASSO_LARS or kind == XL_MEMBER_BAYES or kind == XL_MEMBER_ARD):
        var words = List[Float64](length=xl_member_param_count(kind), fill=0.0)
        words[0] = Float64(kind)
        if kind <= 2:
            words[3] = 1.0 if link == LINK_EXP else 0.0
        elif kind == XL_MEMBER_ARD:
            words[8] = _float(py_item(fields, x_linear_keys()[].k_threshold_lambda))
        return words^
    if kind == XL_MEMBER_RIDGE_CV:
        # cv=None and no grid: the import reads coef_, intercept_, alpha_ and
        # best_score_ only (no spec is minted, nothing is checked)
        return [Float64(XL_MEMBER_RIDGE_CV), _intercept_word(fields), 0.0, 0.0, 0.0]
    if kind == XL_MEMBER_LASSO_CV or kind == XL_MEMBER_ELASTIC_NET_CV:
        # five folds, one alpha, one ratio: the import reads coef_ and the
        # scalars only (no spec is minted, nothing is checked)
        return [Float64(kind), _intercept_word(fields), 0.0, 0.0, 0.0, 0.0, 5.0, 1.0, 0.0, 1.0, 1.0]
    if kind == XL_MEMBER_RIDGE_CLASSIFIER:
        # the import reads coef_, intercept_ and the class count only (the old
        # decision made no fit checks)
        return [Float64(XL_MEMBER_RIDGE_CLASSIFIER), 0.0, 0.0]
    if kind == XL_MEMBER_LOGISTIC_CV:
        # one C: the import reads coef_, intercept_, C_, n_iter_ and the class
        # count only (no cv spec is minted, nothing is checked; lane
        # typed-core-L1 wave 4g)
        return [Float64(XL_MEMBER_LOGISTIC_CV), _intercept_word(fields), 100.0, 1.0e-4, 5.0, 0.0, 1.0, 1.0]
    if kind == XL_MEMBER_ISOTONIC:
        return _xl_isotonic_import_words(fields)
    raise Error("RuntimeError: mojolearn: XLinear kind " + String(kind) + " has no public member predict")


def _xl_regressor_pack_views(model: PythonObject, fields: PythonObject, context: PythonObject, plan: MemberPlan,
    state: Int, plan_key: PythonObject, fit: Bool) raises -> PythonObject:
    """PACK AS VIEWS: hand `state` to the estimator's held owner (one record
    write) and point `coef_` at a view of its COEF block; `fit`: also the
    other fitted attributes in the old pack's order (coef_, intercept_,
    n_iter_, n_features_in_), then a GLM's `_link`. Returns the owner. Used by fit
    and by the hold's import fallback (the re-point)."""
    var nk = x_linear_keys()
    var call = MemberCall(plan.route, state)
    var coef_address = 0
    var cols = 0
    var scalars_address = 0
    var blocks = 0
    try:
        call.block = MEMBER_BLOCK_COEF
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        coef_address = call.dst.data
        cols = call.dst.cols
        blocks = call.out_cols
        call.block = MEMBER_BLOCK_SCALARS
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        scalars_address = call.dst.data
    except error:
        member_free(plan, call)
        raise error^
    var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scalars_address)
    var link = _xl_plan_link(plan)
    # THE BLOCK LIST of kinds 0..3, 6..8: coef_ -> COEF (a view, compared);
    # intercept_ -> SCALARS[0] (a word, compared: predict reads it); _link (a
    # word, compared: predict reads it); n_iter_ -> SCALARS[1] (a word nothing
    # after fit reads). THE OBJECT KEY (lane HK, wave 5): coef_ by its data
    # address AND its identity; a held posterior's views as extras
    # (`_xl_posterior_keys`), all given once the views are published.
    var words: List[Float64] = [scalars[0], Float64(link)]
    # THE SAFETY RULES 4 (lane R3-LIN): the keep's one raise before its owner takes the state is its type
    # refusal; the state is still this call's then and is freed here (it leaked)
    var owner = PythonObject(None)
    try:
        owner = member_held_object_keep(model, plan_key, context, plan_key, plan, state, words^)
    except error:
        if not member_held_type_ready():
            member_free(plan, call)
        raise error^
    var coef = member_view_native_array(owner, coef_address, cols, 0, "<f4", context)
    var keys = List[Int](capacity=2)
    member_held_key(keys, coef, coef_address)
    var posterior = plan.kind == XL_MEMBER_BAYES or plan.kind == XL_MEMBER_ARD
    if not fit:
        py_setitem(fields, nk[].k_coef_, coef)
        if posterior:
            # the re-point of an import: the posterior fields too, so the
            # next predict(return_std=True) finds its views
            _xl_posterior_views(fields, context, plan, call, owner, cols, blocks, False)
        member_held_view_identify(owner, keys, _xl_posterior_keys(fields, plan, blocks))
        return owner
    py_setitem(fields, nk[].k_coef_, coef)
    py_setitem(fields, nk[].k_intercept_, PythonObject(scalars[0]))
    if plan.kind == XL_MEMBER_HUBER:
        # the old `xl_fit_huber_pack`: scale_ (the float32 word), then n_iter_
        py_setitem(fields, nk[].k_scale_, PythonObject(Float64(Float32(scalars[1]))))
        py_setitem(fields, nk[].k_n_iter_, PythonObject(Int(scalars[2])))
    elif plan.kind == XL_MEMBER_BAYES:
        # the old `xl_fit_bayes_pack`: alpha_, lambda_ (float32 words), n_iter_
        py_setitem(fields, nk[].k_alpha_, PythonObject(Float64(Float32(scalars[1]))))
        py_setitem(fields, nk[].k_lambda_, PythonObject(Float64(Float32(scalars[2]))))
        py_setitem(fields, nk[].k_n_iter_, PythonObject(Int(scalars[3])))
    elif plan.kind == XL_MEMBER_ARD:
        # the old `xl_fit_ard_pack`: alpha_, lambda_ (one per feature: a view
        # of the LAMBDA block), n_iter_
        py_setitem(fields, nk[].k_alpha_, PythonObject(Float64(Float32(scalars[1]))))
        call.block = XL_MEMBER_BLOCK_LAMBDA
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        py_setitem(fields, nk[].k_lambda_, member_view_native_array(owner, call.dst.data, call.dst.cols, 0, "<f4",
            context))
        py_setitem(fields, nk[].k_n_iter_, PythonObject(Int(scalars[2])))
    elif plan.kind == XL_MEMBER_RIDGE_CV:
        # the old `xl_fit_ridge_cv_pack` / `_kfold_pack`: alpha_ (cv=None: the
        # float32 word; k-fold: the user's own value), best_score_, and with
        # store_cv_results cv_results_ (a view of CV_RESULTS)
        py_setitem(fields, nk[].k_alpha_, PythonObject(scalars[1]))
        py_setitem(fields, nk[].k_best_score_, PythonObject(scalars[2]))
        if blocks > 2:
            call.block = XL_MEMBER_BLOCK_CV_RESULTS
            _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
            py_setitem(fields, nk[].k_cv_results_, member_view_native_array(owner, call.dst.data, call.dst.cols, 0,
                "<f4", context))
    elif plan.kind == XL_MEMBER_LASSO_CV or plan.kind == XL_MEMBER_ELASTIC_NET_CV:
        # the old `_xl_enetcv_pack`: alpha_ (the float32 word), n_iter_, then
        # alphas_ and mse_path_ as views of ALPHAS / MSE_PATH ((grid,) and
        # (grid, folds) for one ratio, else (L, grid) and (L, grid, folds))
        py_setitem(fields, nk[].k_alpha_, PythonObject(scalars[1]))
        py_setitem(fields, nk[].k_n_iter_, PythonObject(Int(scalars[3])))
        var L = Int(plan.params[9])
        var grid = Int(plan.params[7])
        call.block = XL_MEMBER_BLOCK_ALPHAS
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        py_setitem(fields, nk[].k_alphas_, member_view_native_array(owner, call.dst.data, grid if L == 1 else L,
            0 if L == 1 else grid, "<f4", context))
        call.block = XL_MEMBER_BLOCK_MSE_PATH
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        var folds = call.dst.cols
        if L == 1:
            py_setitem(fields, nk[].k_mse_path_, member_view_native_array(owner, call.dst.data, grid, folds, "<f4",
                context))
        else:
            py_setitem(fields, nk[].k_mse_path_, member_view_native_array3(owner, call.dst.data, L, grid, folds,
                "<f4", context))
    else:
        py_setitem(fields, nk[].k_n_iter_, PythonObject(Int(scalars[1])))
    if plan.kind == XL_MEMBER_LARS or plan.kind == XL_MEMBER_LASSO_LARS:
        # the old `xl_fit_lars_pack`: alpha_ (the float32 word), active_ (one
        # list of the active feature indices, the ACTIVE block's int32 words)
        py_setitem(fields, nk[].k_alpha_, PythonObject(Float64(Float32(scalars[2]))))
        call.block = XL_MEMBER_BLOCK_ACTIVE
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        var active_words = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
        var active = List[Int](capacity=call.dst.cols)
        for i in range(call.dst.cols):  # driver-loop: over the active features (model structure)
            active.append(Int(active_words[i]))
        py_setitem(fields, nk[].k_active_, py_list_int(active))
    py_setitem(fields, nk[].k_n_features_in_, PythonObject(cols))
    if plan.kind == XL_MEMBER_ELASTIC_NET_CV:
        # the old `xl_fit_elastic_net_cv_pack`: l1_ratio_ last, the user's own
        # grid entry nearest the returned word (the member's pick)
        py_setitem(fields, nk[].k_l1_ratio_, PythonObject(scalars[2]))
    if posterior:
        _xl_posterior_views(fields, context, plan, call, owner, cols, blocks, True)
    if plan.kind == XL_MEMBER_HUBER:
        # outliers_: one bool per training row, published straight from the
        # fit's flag bytes (MEMBER_EXPORT_BYTES; the old door's
        # `_xl_huber_mask` over the same bytes, no int32 copy)
        call.block = XL_MEMBER_BLOCK_OUTLIERS
        call.flags = MEMBER_EXPORT_BYTES
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        call.flags = 0
        py_setitem(fields, nk[].k_outliers_, _xl_huber_mask(PythonObject(None), call.dst.data, call.dst.cols))
    if plan.kind <= 2:
        # `_link` in the fields for the GLMs only, as the old `xl_fit_glm_pack`
        # (lane R2-LIN: every other kind's predict reads the class's
        # `_link`, LINK_IDENTITY, as the old door did; written for every
        # regressor since wave 4c)
        py_setitem(fields, nk[].k__link, PythonObject(link))
    member_held_view_identify(owner, keys, _xl_posterior_keys(fields, plan, blocks))
    return owner


def _xl_posterior_keys(fields: PythonObject, plan: MemberPlan, blocks: Int) raises -> List[Int]:
    """THE OBJECT KEY's extras of a BayesianRidge / ARDRegression state that
    holds its posterior (`blocks` 4 or more; `_xl_posterior_views` has just
    published it): the (address, identity) pairs `_xl_posterior_same`
    compares, in its fixed order: 0 X_offset_, 1 sigma_ (ARD) / _bayes_v
    (BayesianRidge), 2 lambda_ (ARD) / _bayes_ev (BayesianRidge). Read back
    from the fields once per fit or import. Empty for any other kind or
    state (nothing compares them)."""
    if not (plan.kind == XL_MEMBER_BAYES or plan.kind == XL_MEMBER_ARD) or blocks < 4:
        return List[Int]()
    var extras = List[Int](capacity=6)
    var nk = x_linear_keys()
    var ard = plan.kind == XL_MEMBER_ARD
    _xl_posterior_key(extras, py_get(fields, nk[].k_X_offset_))
    _xl_posterior_key(extras, py_get(fields, nk[].k_sigma_ if ard else nk[].k__bayes_v))
    _xl_posterior_key(extras, py_get(fields, nk[].k_lambda_ if ard else nk[].k__bayes_ev))
    return extras^


def _xl_posterior_key(mut extras: List[Int], value: PythonObject) raises:
    """One posterior field's (address, identity) pair (`_xl_posterior_keys`);
    a field without a data address keys -1, which no field matches."""
    var address = -1
    try:
        address = Int(py=classical_address(value))
    except:
        address = -1
    member_held_key(extras, value, address)


def _xl_posterior_views(fields: PythonObject, context: PythonObject, plan: MemberPlan, mut call: MemberCall,
    owner: PythonObject, cols: Int, blocks: Int, fit: Bool) raises:
    """The posterior fields of BayesianRidge (`_bayes_v`, `_bayes_ev`: views
    of the FACTOR block's rows; a kept `sigma_` dropped on a fit) or
    ARDRegression (`sigma_`: a view of SIGMA, (0, 0) when the fit kept no
    feature), then `X_offset_` (a view of X_OFFSET) and, on a fit,
    `X_scale_`, in the old packs' order. `blocks` is the state's block
    count: 4 or more when it holds the posterior (an import of a model
    without one holds none, and nothing is written). Not a fit: ARD's
    `lambda_` is re-pointed first (a fit wrote it in its own place)."""
    var nk = x_linear_keys()
    var ard = plan.kind == XL_MEMBER_ARD
    if ard and not fit and (blocks == 3 or blocks == 5):
        call.block = XL_MEMBER_BLOCK_LAMBDA
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        py_setitem(fields, nk[].k_lambda_, member_view_native_array(owner, call.dst.data, call.dst.cols, 0, "<f4",
            context))
    if blocks < 4:
        return
    if ard:
        call.block = XL_MEMBER_BLOCK_SIGMA
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        var dk = call.dst.rows
        if dk == 0:
            py_setitem(fields, nk[].k_sigma_, admitted_array(Python.tuple(0, 0), "<f4", context))
        else:
            py_setitem(fields, nk[].k_sigma_, member_view_native_array(owner, call.dst.data, dk, dk, "<f4", context))
    else:
        call.block = XL_MEMBER_BLOCK_FACTOR
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        py_setitem(fields, nk[].k__bayes_v, member_view_native_array(owner, call.dst.data, cols, cols, "<f4", context))
        py_setitem(fields, nk[].k__bayes_ev, member_view_native_array(owner, call.dst.data + 4 * cols * cols, cols, 0,
            "<f4", context))
        if fit:
            _ = py_call(_b().dict.pop, fields, nk[].k__bayes_sigma, PythonObject(None))
    call.block = XL_MEMBER_BLOCK_X_OFFSET
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    py_setitem(fields, nk[].k_X_offset_, member_view_native_array(owner, call.dst.data, cols, 0, "<f4", context))
    if fit:
        py_setitem(fields, nk[].k_X_scale_, labels_full_f32(cols, 1.0, context))


def _xl_member_fit(model: PythonObject, fields: PythonObject, plan: MemberPlan, x: AdmittedX, y: AdmittedX,
    weights: Int, entries: XLinearOps, context: PythonObject) raises:
    """RUN + PACK of one admitted fit: a NEW member state fitted with the GIL
    released (the fit entry tests X and y as the old door's did; the member
    joins targets and weights, the one join the old door made with
    `_xl_join`), then PACK as views. Nothing is published before the fit
    returned."""
    var call = member_new(plan)
    call.x = MemberMatrix(x.address, x.rows, x.cols)
    call.y = MemberMatrix(y.address, x.rows, 1)
    if weights != 0:
        call.weights = MemberMatrix(weights, x.rows, 1)
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        member_free(plan, call)
        _xl_refuse_as_model(error^, model)
    _ = _xl_regressor_pack_views(model, fields, context, plan, call.state, entries.owner, True)


def xl_glm_public_fit(model: PythonObject, args: PythonObject, entries: XLinearOps,
    context: PythonObject) raises -> PythonObject:
    """`_GLMBase.fit(X, y, sample_weight)`: Poisson, Gamma and Tweedie. The
    old door's refusals in its order (the estimator's checks, the route, X,
    y, Tweedie's power and link, the weights); the member refuses targets
    outside the loss's range after the fit, in the old words."""
    var fields = py_fields(model)
    _xl_glm_refuse(model, fields)
    xl_ops_require(entries)
    var x = _xl_matrix(args[0], _name(model), context)
    var y = _xl_vector(args[1], x.rows, context)
    var plan = _xl_public_plan(model, entries, context)
    var link = _xl_tweedie_link(fields) if plan.kind == 2 else 1
    var w_keep = PythonObject(None)
    var w_addr = 0
    if args[2] is not None:
        var w = admit_weight_words(args[2], x.rows, context)
        w_keep = w.array
        w_addr = w.address
        _ = w^
    plan.params = _xl_glm_param_words(model, fields, plan.kind, link)
    _xl_member_fit(model, fields, plan, x, y, w_addr, entries, context)
    _ = x
    _ = y
    _ = w_keep
    return model


def xl_quantile_public_fit(model: PythonObject, args: PythonObject, entries: XLinearOps,
    context: PythonObject) raises -> PythonObject:
    """QuantileRegressor.fit(X, y, sample_weight): the old door's refusals in
    its order (quantile, alpha, the route, X, y, the weights)."""
    var fields = py_fields(model)
    _xl_quantile_refuse(fields)
    xl_ops_require(entries)
    var x = _xl_matrix(args[0], _name(model), context)
    var y = _xl_vector(args[1], x.rows, context)
    var w_keep = PythonObject(None)
    var w_addr = 0
    if args[2] is not None:
        var w = admit_weight_words(args[2], x.rows, context)
        w_keep = w.array
        w_addr = w.address
        _ = w^
    var plan = _xl_public_plan(model, entries, context)
    plan.params = _xl_quantile_param_words(fields)
    _xl_member_fit(model, fields, plan, x, y, w_addr, entries, context)
    _ = x
    _ = y
    _ = w_keep
    return model


def xl_huber_public_fit(model: PythonObject, args: PythonObject, entries: XLinearOps,
    context: PythonObject) raises -> PythonObject:
    """HuberRegressor.fit(X, y, sample_weight): the old door's refusals in
    its order (epsilon, warm_start, the route, X, y, the weights); the member
    runs the same fit and outlier flags (`xl_huber_fit_run`, one session)."""
    var fields = py_fields(model)
    _xl_huber_refuse(fields)
    xl_ops_require(entries)
    var x = _xl_matrix(args[0], _name(model), context)
    var y = _xl_vector(args[1], x.rows, context)
    var w_keep = PythonObject(None)
    var w_addr = 0
    if args[2] is not None:
        var w = admit_weight_words(args[2], x.rows, context)
        w_keep = w.array
        w_addr = w.address
        _ = w^
    var plan = _xl_public_plan(model, entries, context)
    plan.params = _xl_huber_param_words(fields)
    _xl_member_fit(model, fields, plan, x, y, w_addr, entries, context)
    _ = x
    _ = y
    _ = w_keep
    return model


def xl_lars_public_fit(model: PythonObject, args: PythonObject, lasso: Bool, entries: XLinearOps,
    context: PythonObject) raises -> PythonObject:
    """Lars.fit(X, y) and (`lasso`) LassoLars.fit(X, y): the old door's
    refusals in its order (LassoLars' alpha, jitter, the route, X, y); no
    sample weights (the old door read none)."""
    var fields = py_fields(model)
    _xl_lars_refuse(model, fields, lasso)
    xl_ops_require(entries)
    var x = _xl_matrix(args[0], _name(model), context)
    var y = _xl_vector(args[1], x.rows, context)
    var plan = _xl_public_plan(model, entries, context)
    plan.params = _xl_lars_param_words(model, fields, lasso)
    _xl_member_fit(model, fields, plan, x, y, 0, entries, context)
    _ = x
    _ = y
    return model


def xl_bayes_public_fit(model: PythonObject, args: PythonObject, entries: XLinearOps,
    context: PythonObject) raises -> PythonObject:
    """BayesianRidge.fit(X, y, sample_weight): the old door's refusals in its
    order (the estimator's checks, the route, X, y, the weights); the member
    joins targets and weights and runs the same ALGO_BAYES request."""
    var fields = py_fields(model)
    _xl_bayes_refuse(model, fields)
    xl_ops_require(entries)
    var x = _xl_matrix(args[0], _name(model), context)
    var y = _xl_vector(args[1], x.rows, context)
    var w_keep = PythonObject(None)
    var w_addr = 0
    if args[2] is not None:
        var w = admit_weight_words(args[2], x.rows, context)
        w_keep = w.array
        w_addr = w.address
        _ = w^
    var plan = _xl_public_plan(model, entries, context)
    plan.params = _xl_bayes_param_words(fields)
    _xl_member_fit(model, fields, plan, x, y, w_addr, entries, context)
    _ = x
    _ = y
    _ = w_keep
    return model


def xl_ard_public_fit(model: PythonObject, args: PythonObject, entries: XLinearOps,
    context: PythonObject) raises -> PythonObject:
    """ARDRegression.fit(X, y): the old door's refusals in its order (the
    estimator's checks, the route, X, the two-sample rule, y); no sample
    weights (the old door read none). The two-sample rule is refused here,
    before y, where the old door refused it (the member's own test of the
    same integer stays for its other callers: one compare per fit)."""
    var fields = py_fields(model)
    _xl_bayes_refuse(model, fields)
    xl_ops_require(entries)
    var x = _xl_matrix(args[0], _name(model), context)
    if x.rows < 2:
        raise Error("mojolearn ARDRegression: at least 2 samples are required")
    var y = _xl_vector(args[1], x.rows, context)
    var plan = _xl_public_plan(model, entries, context)
    plan.params = _xl_ard_param_words(fields)
    _xl_member_fit(model, fields, plan, x, y, 0, entries, context)
    _ = x
    _ = y
    return model


def xl_ridge_cv_public_fit(model: PythonObject, fields: PythonObject, args: PythonObject, x: AdmittedX,
    y: AdmittedX, var alphas: List[Float64], cv: PythonObject, entries: XLinearOps,
    context: PythonObject) raises -> PythonObject:
    """RidgeCV.fit(X, y, sample_weight) on cv=None and on `_fit_kfold` (an
    integer cv, unweighted, at least two rows a fold): the caller
    (bindings/x_linear_native_door.mojo `xl_fit_ridge_cv`) made the old
    door's refusals, the route test and X and y in their order and chose
    the path by the old rule; here the k-fold path's store_cv_results
    refusal, then (cv=None) the weights, as the old door. The member runs
    the same `xl_ridge_cv_plain_run` / `xl_ridge_cv_kfold_run` request
    (word 3: the fold count, no spec minted) and refuses a system that does
    not factor in the old words (`_xl_refuse_as_model`)."""
    var nk = x_linear_keys()
    var folds = 0
    if cv is not None:
        folds = _int(cv)
        if _truth(py_item(fields, nk[].k_store_cv_results)):
            raise Error("cv!=None and store_cv_results=True are incompatible")
    var w_keep = PythonObject(None)
    var w_addr = 0
    if args[2] is not None:
        var w = admit_weight_words(args[2], x.rows, context)
        w_keep = w.array
        w_addr = w.address
        _ = w^
    var plan = _xl_public_plan(model, entries, context)
    var grid = len(alphas)
    var words: List[Float64] = [Float64(XL_MEMBER_RIDGE_CV), _intercept_word(fields),
        1.0 if folds == 0 and _truth(py_item(fields, nk[].k_store_cv_results)) else 0.0, Float64(folds),
        Float64(grid)]
    for i in range(grid):  # driver-loop: over the alpha grid
        words.append(alphas[i])
    plan.params = words^
    _xl_member_fit(model, fields, plan, x, y, w_addr, entries, context)
    _ = w_keep
    return model


def _xl_split_rows(splits: PythonObject) raises -> List[Int64]:
    """UNPACK of the door's cv splits (GIL held), once: each split's four
    int64 words for MEMBER_SPLITS_GIVEN (train address, train count, test
    address, test count; address 0 when a side is empty), the words the
    door's `_xl_split_words` read. `splits` keeps the Arrays alive."""
    var rows = List[Int64](capacity=4 * len(splits))
    for k in range(len(splits)):  # driver-loop: over the cv splits
        var tr = splits[k][0]
        var te = splits[k][1]
        var tr_size = Int(py=tr.size)
        var te_size = Int(py=te.size)
        rows.append(Int64(labels_address(tr) if tr_size > 0 else 0))
        rows.append(Int64(tr_size))
        rows.append(Int64(labels_address(te) if te_size > 0 else 0))
        rows.append(Int64(te_size))
    return rows^


def _xl_split_warnings(plan: MemberPlan, state: Int, context: PythonObject) raises:
    """PACK of the split route's notices, in split order: scikit-learn's
    undefined-R^2 warning once per split the member marked (the door's
    `xl_ridge_cv_splits_finish` -> `_xl_undefined_warning`, same words, same
    category, same frame). Read from the state's NOTICES block (a view)."""
    var call = MemberCall(plan.route, state)
    call.block = MEMBER_BLOCK_NOTICES
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    var words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
    for i in range(call.dst.rows):  # driver-loop: over the splits whose R^2 was undefined
        if Int(words[i * MEMBER_NOTICE_WORDS]) == MEMBER_NOTICE_R2_FEW:
            _xl_undefined_warning("R^2 score is not well-defined with less than two samples.", context)


def xl_ridge_cv_splits_public_fit(model: PythonObject, fields: PythonObject, args: PythonObject, x: AdmittedX,
    y: AdmittedX, var alphas: List[Float64], cv: PythonObject, int_cv: Bool, entries: XLinearOps,
    context: PythonObject) raises -> PythonObject:
    """RidgeCV.fit, `_fit_splits` (any cv the k-fold rule does not take), on
    the XLinear member's DOOR SPLIT ROUTE (MEMBER_SPLITS_GIVEN, lane
    typed-core-L1 wave 4e): the door's UNPACK unchanged and in its order (the
    store_cv_results refusal, the cv range, the door's own splits
    `_xl_default_folds` / `_xl_cv_splits`, the weights, the R^2 entry, the
    base helper table), then the member runs the door's ONE RUN over exactly
    those splits (core/xlinear_member.mojo `_ridge_cv_given`), so the values
    are the door's by construction. PACK: the undefined-R^2 warnings in split
    order, THEN a stop's refusal (the member wrote the notices before it
    refused) or the views. Replaces `xl_fit_ridge_cv_splits_unpack`,
    `xl_ridge_cv_splits_finish` and `xl_fit_ridge_cv_splits_pack` (code
    recoverable at 0ae4b69032)."""
    var nk = x_linear_keys()
    var n = x.rows
    if _truth(py_item(fields, nk[].k_store_cv_results)):
        raise Error("cv!=None and store_cv_results=True are incompatible")
    var splits = PythonObject(None)
    if int_cv:
        var folds = _int(cv)
        if not (2 <= folds and folds <= n):
            raise Error("mojolearn RidgeCV: cv must be in [2, n_samples]")
        splits = _xl_default_folds(n, folds, context)
    else:
        splits = _xl_cv_splits(cv, args[0], args[1], context)
    var w_keep = PythonObject(None)
    var w_addr = 0
    if args[2] is not None:
        var w = admit_weight_words(args[2], n, context)
        w_keep = w.array
        w_addr = w.address
        _ = w^
    var r2 = _xl_r2_entry(entries, context)
    var helpers = base_helpers_key(py_item(context, nk[].k_xl_helpers))
    var rows = _xl_split_rows(splits)
    var plan = _xl_public_plan(model, entries, context)
    var grid = len(alphas)
    var words: List[Float64] = [Float64(XL_MEMBER_RIDGE_CV), _intercept_word(fields), 0.0, 0.0, Float64(grid)]
    for i in range(grid):  # driver-loop: over the alpha grid
        words.append(alphas[i])
    plan.params = words^
    var call = member_new(plan)
    call.x = MemberMatrix(x.address, n, x.cols)
    call.y = MemberMatrix(y.address, n, 1)
    if w_addr != 0:
        call.weights = MemberMatrix(w_addr, n, 1)
    call.flags = MEMBER_SPLITS_GIVEN
    call.column_index = MemberMatrix(Int(rows.unsafe_ptr()), len(rows) // 4, 4, MEMBER_I64)
    call.route.fourth = helpers
    call.route.has_fourth = True
    call.route.fifth = EntryRef(r2, 0)  # the request reads the call only (the door's `_xl_r2_entry`)
    call.route.has_fifth = True
    var py = Python()
    var failed = False
    var failure = Error("")
    try:
        with GILReleased(py):
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = splits
        _ = w_keep
        failed = True
        failure = error^
    _ = len(rows)  # the RUN read every split's words through the block
    _ = splits  # and the index Arrays through their addresses
    _ = w_keep
    try:
        _xl_split_warnings(plan, call.state, context)
    except error:
        member_free(plan, call)
        raise error^
    if failed:
        member_free(plan, call)
        _xl_refuse_as_model(failure^, model)
    _ = _xl_regressor_pack_views(model, fields, context, plan, call.state, entries.owner, True)
    _ = x
    _ = y
    return model


def _xl_cv_fold_words(splits: PythonObject, n: Int, name: String, context: PythonObject,
    mut ids: List[Float32], mut roles: List[Float32]) raises:
    """THE OLD DOOR'S `_xl_cv_fold_ids_f32(splits, n, name)` AT ITS PLACE
    (f2ed0dbf1e bindings/x_linear_cv_unpack.mojo :205-243, called right after
    `_xl_cv_splits` by `_xl_enetcv_unpack` :477 and `xl_fit_logistic_cv_unpack`;
    lane R2-LIN, the orchestrator's D1): the fold-id and role RUNs with the
    GIL released over the door's split rows and base helper table, by the
    member's own body (core/xlinear_member.mojo `xl_member_cv_fold_words`), so
    their refusals ("a cv split holds an index outside [0, n_samples)", ...,
    the non-partition limit) come before the alpha grid, the weights and the
    class-weight table, in `name`'s words. The fit then reads `ids` / `roles`
    (XL_MEMBER_FOLDS_GIVEN): the same RUNs once per fit, moved, not repeated.
    The caller keeps `splits` alive."""
    var nk = x_linear_keys()
    var helpers = base_helpers_key(py_item(context, nk[].k_xl_helpers))
    var rows = _xl_split_rows(splits)
    var py = Python()
    with GILReleased(py):
        xl_member_cv_fold_words(helpers, rows, n, name, ids, roles)
    _ = len(rows)
    _ = splits  # the index Arrays are read through the RUNs above


def _xl_folds_given(mut call: MemberCall, n: Int, folds: Int, ids: List[Float32], roles: List[Float32]):
    """XL_MEMBER_FOLDS_GIVEN (with MEMBER_SPLITS_GIVEN): the door's fold ids
    in `column_index` (n x 1 float32) and its per-split roles in `dst`
    (splits x n float32, none for a partition). The caller keeps both Lists
    alive through the FIT."""
    call.flags |= MEMBER_SPLITS_GIVEN | XL_MEMBER_FOLDS_GIVEN
    call.column_index = MemberMatrix(Int(ids.unsafe_ptr()), n, 1)
    if len(roles) > 0:
        call.dst = MemberMatrix(Int(roles.unsafe_ptr()), folds, n)


def _xl_member_fit_splits(model: PythonObject, fields: PythonObject, plan: MemberPlan, x: AdmittedX, y: AdmittedX,
    weights: Int, folds: Int, ids: List[Float32], roles: List[Float32], entries: XLinearOps,
    context: PythonObject) raises:
    """`_xl_member_fit` with THE DOOR'S FOLD WORDS (`_xl_folds_given`): the
    fold ids and roles the door's `_xl_cv_fold_words` made from its splits."""
    var call = member_new(plan)
    call.x = MemberMatrix(x.address, x.rows, x.cols)
    call.y = MemberMatrix(y.address, x.rows, 1)
    if weights != 0:
        call.weights = MemberMatrix(weights, x.rows, 1)
    _xl_folds_given(call, x.rows, folds, ids, roles)
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        member_free(plan, call)
        _xl_refuse_as_model(error^, model)
    _ = len(ids)  # the FIT read the fold words through their addresses
    _ = len(roles)
    _ = _xl_regressor_pack_views(model, fields, context, plan, call.state, entries.owner, True)


def xl_enetcv_public_fit(model: PythonObject, args: PythonObject, elastic: Bool, entries: XLinearOps,
    context: PythonObject) raises -> PythonObject:
    """LassoCV.fit / (`elastic`) ElasticNetCV.fit(X, y, sample_weight) on the
    XLinear member (lane typed-core-L1 wave 4e). The old `_xl_enetcv_unpack`
    in its order: selection, the l1_ratio range, the route, X, y, the cv
    (None or an integer: its range and fold count, the member making KFold's
    contiguous ids with the door's own body `xl_kfold_ids_f32_run`; any other
    cv: the door's own splits `_xl_cv_splits` and, right after them, the
    fold-id / role RUNs and their refusals (`_xl_cv_fold_words`, lane R2-LIN),
    passed as XL_MEMBER_FOLDS_GIVEN), the
    alpha grid, the weights (a plain number is none). The member joins
    [y | fold ids | weights (| roles)] as the door's `_xl_parts` did and runs
    the same ALGO_ENETCV request; PACK as views."""
    var nk = x_linear_keys()
    var b = _b()
    var fields = py_fields(model)
    var ratios = _xl_enetcv_ratios(model, fields, elastic)
    xl_ops_require(entries)
    var x = _xl_matrix(args[0], _name(model), context)
    var n = x.rows
    var y = _xl_vector(args[1], n, context)
    var cv = py_item(fields, nk[].k_cv)
    var folds = 0
    var splits = PythonObject(None)
    if cv is None or _xl_is_int_cv(cv, context):
        # `_xl_kfold_ids_f32`'s refusals, in its order
        var k = PythonObject(5) if cv is None else py_call(b.int, cv)
        if not _is_int(k) or _lt(k, PythonObject(2)):
            raise Error("mojolearn: cv must be None or an int in [2, n_samples]")
        folds = _int(k)
        if folds > n:
            raise Error("Cannot have number of splits n_splits=" + String(folds) + " greater than the "
                        + "number of samples: n_samples=" + String(n) + ".")
    else:
        splits = _xl_cv_splits(cv, args[0], args[1], context)
        folds = len(splits)
    # the fold-id / role RUNs and their refusals here, as the old door
    # (lane R2-LIN, D1)
    var ids = List[Float32]()
    var roles = List[Float32]()
    if splits is not None:
        _xl_cv_fold_words(splits, n, _name(model), context, ids, roles)
    var explicit = False
    var values = Python.list()
    var grid = _xl_enetcv_grid(model, fields, explicit, values)
    var sample_weight = args[2]
    # A plain number is no weight vector (the former numbers.Number test,
    # by exact native type identity).
    if labels_real_type(py_type(sample_weight), context) or py_type(sample_weight) is b.complex:
        sample_weight = PythonObject(None)
    var w_keep = PythonObject(None)
    var w_addr = 0
    if sample_weight is not None:
        var w = admit_weight_words(sample_weight, n, context)
        w_keep = w.array
        w_addr = w.address
        _ = w^
    var plan = _xl_public_plan(model, entries, context)
    plan.params = _xl_enetcv_param_words(fields, elastic, folds, grid, explicit, ratios, values)
    if splits is None:
        _xl_member_fit(model, fields, plan, x, y, w_addr, entries, context)
    else:
        _xl_member_fit_splits(model, fields, plan, x, y, w_addr, folds, ids, roles, entries, context)
    _ = x
    _ = y
    _ = w_keep
    return model


def _xl_intercept_word(value: PythonObject, context: PythonObject) raises -> Float64:
    """A regressor's intercept word as the old decision read `intercept_`
    (f2ed0dbf1e bindings/x_linear_common_unpack.mojo `_xl_block` ->
    `_xl_words`): `float(value)` (a number, a NumPy scalar or one-element
    array); on its refusal, the one float32 word of an array of one word (a
    mojolearn Array, which has no `__float__`: lane R2-LIN, refused since the
    view hold read `float()`). An array of k != 1 words, which the old
    decision served as k outputs, keeps float()'s refusal (design: the
    member's regressor decision has one output). Success costs what
    `_float` cost."""
    try:
        return _float(value)
    except error:
        var words = _xl_words(value, "intercept_", context)
        if words.rows * words.cols != 1:
            raise error^
        var word = xl_run_word(words.address, 0)
        # `words` owns the array at that address (a converted copy for a non-float32 value): named after the read,
        # or Mojo may free it at `words.address`, its last named use (tools/admitted_addr_audit.py; lane PYFIX-E)
        _ = words^
        return Float64(word)


def _xl_regressor_hold(model: PythonObject, fields: PythonObject, link: Int, entries: XLinearOps,
    context: PythonObject) raises -> MemberHeldView:
    """UNPACK of THE VIEW HOLD: the held state when `coef_` is still its
    view and `intercept_` and `_link` its words; else (load, unpickle, clone,
    an assigned field) the fields imported ONCE into a new state (a GLM with
    the stored link), kept, and `coef_` re-pointed to its view."""
    var nk = x_linear_keys()
    var coef = PythonObject(None)
    var address = -1
    try:
        coef = py_item(fields, nk[].k_coef_)
        address = Int(py=classical_address(coef))
    except:
        address = -1
    # THE OBJECT KEY: the field's data address and its identity
    var keys = List[Int](capacity=2)
    member_held_key(keys, coef, address)
    var words: List[Float64] = [_xl_intercept_word(py_item(fields, nk[].k_intercept_), context), Float64(link)]
    var held = member_held_object_view(model, entries.owner, context, keys, words)
    if held.published:
        return held^
    return _xl_regressor_import(model, fields, link, entries, context)


def _xl_regressor_import(model: PythonObject, fields: PythonObject, link: Int, entries: XLinearOps,
    context: PythonObject) raises -> MemberHeldView:
    """THE FALLBACK of the hold: the fields imported ONCE into a new state
    (BayesianRidge / ARDRegression with their posterior when the fields hold
    it), kept, and its views re-pointed. The old door read coef_,
    intercept_ and _link (and, for return_std, the posterior) on every call;
    the imported state holds the same values."""
    var plan = _xl_public_plan(model, entries, context)
    if plan.family == MEMBER_FAMILY_SGD:
        # an SGDRegressor / PassiveAggressiveRegressor whose fields hold no
        # `_link` mark (lane typed-core-L1 wave 4h: the old door's decision
        # served it): its own Sgd member hold (miss path only)
        return _xl_sgd_hold(model, fields, False, entries, context)
    var held = MemberHeldView()
    plan.params = _xl_import_words(model, fields, plan.kind, link)
    var state = xlinear_member_state(model, fields, context, PythonObject(None), plan, True)
    var owner = _xl_regressor_pack_views(model, fields, context, plan, state, entries.owner, False)
    held.plan = plan^
    held.state = state
    held.keeper = owner
    held.published = True
    return held^


def xl_regressor_public_predict(model: PythonObject, fields: PythonObject, source: PythonObject,
    stored_link: PythonObject, entries: XLinearOps, context: PythonObject) raises -> PythonObject:
    """`predict(X)` of a regressor fitted on its member (kinds 0..8):
    link(X @ coef_ + intercept_), (n,) float32, RUN by the held member state.
    The old door's checks in its order (fitted, route, X, width); X's finite
    test stays deferred to the decision entry (MEMBER_X_UNTESTED)."""
    _xl_check_fitted(fields, model)
    xl_ops_require(entries)
    var x = _xl_matrix(source, _name(model), context)
    _xl_width(x.view(), fields, model)
    var prediction = admitted_vector(x.rows, "<f4", context)
    if x.rows == 0:
        # the old decision of no rows wrote nothing (the member reads no
        # empty view)
        return prediction
    var link = _int(stored_link)
    # the `_link` word this call already read: SGDRegressor and
    # PassiveAggressiveRegressor mark their Sgd member fit with
    # XL_LINK_SGD_MEMBER (identity prediction; lane typed-core-L1 wave 4g)
    var held: MemberHeldView
    if link == XL_LINK_SGD_MEMBER:
        held = _xl_sgd_hold(model, fields, False, entries, context)
    else:
        held = _xl_regressor_hold(model, fields, link, entries, context)
    var call = MemberCall(held.plan.route, held.state)
    call.x = MemberMatrix(x.address, x.rows, x.cols)
    call.dst = MemberMatrix(labels_address(prediction), x.rows, 1)
    # an Sgd regressor's decision reads its published coef_ / intercept_
    # views on this call (SGD_MEMBER_VIEWS_READ, lane R2-LIN); an XLinear
    # regressor's coef_ already views the block its decision reads
    call.flags = ((0 if x.finite else MEMBER_X_UNTESTED)
        | (SGD_MEMBER_VIEWS_READ if held.plan.family == MEMBER_FAMILY_SGD else 0))
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(held.plan.member, MEMBER_OP_PREDICT, call)
    except error:
        # THE SAFETY RULES 1 (lane R3-LIN): the keeper and every array named past the window on the raise edge too
        _ = x
        _ = held.keeper
        _ = prediction
        _xl_refuse_as_model(error^, model)
    _ = x
    _ = held.keeper
    return prediction


def _xl_refuse_as_model(var error: Error, model: PythonObject) raises:
    """FAILURE PATH ONLY: the member's deferred non-finite X refusal names
    the member's kind; the old door named the estimator's own class (a user
    subclass's name), so that wording is raised again with `_name(model)`.
    Every other error is raised as it came. Nothing runs on success."""
    var text = String(error)
    if text.startswith("Input X contains NaN or infinity ("):
        raise Error(admitted_finite_wording(_name(model)))
    # RidgeCV's split route (lane typed-core-L1 wave 4g): the old door's
    # split checks (x_linear/door_run.mojo `xl_cv_roles_run`,
    # `xl_cv_roles_limit`) named the estimator's own class; the member names
    # its kind, so those wordings are raised again with `_name(model)`
    var kind_words = "mojolearn RidgeCV: "
    if text.startswith("mojolearn RidgeCV: a cv split ") or text.startswith("mojolearn RidgeCV: every cv split "):
        raise Error("mojolearn " + _name(model) + ": " + String(text[byte=kind_words.byte_length():text.byte_length()]))
    var limit_words = "NotImplementedError: mojolearn RidgeCV: "
    if text.startswith("NotImplementedError: mojolearn RidgeCV: cv splits that are not a partition"):
        raise Error("NotImplementedError: mojolearn " + _name(model) + ": "
            + String(text[byte=limit_words.byte_length():text.byte_length()]))
    var singular = "mojolearn RidgeCV: X'X + alpha I is singular even in float-float (alpha="
    if not text.startswith(singular):
        # RidgeClassifier's (lane typed-core-L1 wave 4f): the old
        # `xl_fit_ridge_classifier_pack` refusal, the same words
        singular = "mojolearn RidgeClassifier: X'X + alpha I is singular even in float-float (alpha="
    if text.startswith(singular):
        # the old `xl_ridge_singular_refuse`: the class's name and alpha as
        # Python's format(alpha, "g") (the member's text holds the word in
        # its shortest round-trip form)
        var rest = String(text[byte=singular.byte_length():text.byte_length()])
        var cut = rest.find(")")
        var alpha = py_call(_b().float, PythonObject(String(rest[byte=0:cut])))
        raise Error("mojolearn " + _name(model) + ": X'X + alpha I is singular even in float-float (alpha="
            + String(py=py_call(_b().format, alpha, PythonObject("g"))) + "); rescale X or use a larger alpha")
    raise error^


def _xl_posterior_same(fields: PythonObject, held: MemberHeldView, ard: Bool, s_source: PythonObject,
    offset_source: PythonObject) raises -> Bool:
    """THE POSTERIOR HOLD of predict(return_std=True): True when the fields
    the old door read on every such call (X_offset_, BayesianRidge's factor
    `_bayes_v` / `_bayes_ev`, alpha_, lambda_; ARDRegression's sigma_,
    lambda_, alpha_) are still the held state's views and words. One EXPORT
    per block (no copy) and one compare each; any miss (an assigned field, a
    state imported without its posterior) is False and the caller imports
    once. THE OBJECT KEY (lane HK, wave 5): each compared view also by its
    identity, against the owner's extras (`_xl_posterior_keys`: 0 X_offset_,
    1 sigma_ / _bayes_v, 2 lambda_ / _bayes_ev), so an array that only
    starts at a held block's byte is a miss."""
    var nk = x_linear_keys()
    var call = MemberCall(held.plan.route, held.state)
    try:
        call.block = MEMBER_BLOCK_SCALARS
        _ = member_call(held.plan.member, MEMBER_OP_EXPORT, call)
        var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
        if _float(py_item(fields, nk[].k_alpha_)) != Float64(Float32(scalars[1])):
            return False
        call.block = XL_MEMBER_BLOCK_X_OFFSET
        _ = member_call(held.plan.member, MEMBER_OP_EXPORT, call)
        if (Int(py=classical_address(offset_source)) != call.dst.data
                or not member_held_object_extra(held, 0, offset_source, call.dst.data)):
            return False
        if ard:
            # threshold_lambda: the old door read it on every return_std call
            # (the kept columns, `xl_ard_kept_run`); the state reads its word
            # 8 (the fit's or the import's). A value set after the fit is a
            # miss, and the import takes the field's value (lane R2-LIN).
            if (len(held.plan.params) < 9
                    or _float(py_item(fields, nk[].k_threshold_lambda)) != held.plan.params[8]):
                return False
            call.block = XL_MEMBER_BLOCK_SIGMA
            _ = member_call(held.plan.member, MEMBER_OP_EXPORT, call)
            if call.dst.rows == 0:
                if Int(py=s_source.size) != 0:
                    return False
            elif (Int(py=classical_address(s_source)) != call.dst.data
                    or not member_held_object_extra(held, 1, s_source, call.dst.data)):
                return False
            call.block = XL_MEMBER_BLOCK_LAMBDA
            _ = member_call(held.plan.member, MEMBER_OP_EXPORT, call)
            var lambda_source = py_item(fields, nk[].k_lambda_)
            return (Int(py=classical_address(lambda_source)) == call.dst.data
                and member_held_object_extra(held, 2, lambda_source, call.dst.data))
        if _float(py_item(fields, nk[].k_lambda_)) != Float64(Float32(scalars[2])):
            return False
        call.block = XL_MEMBER_BLOCK_FACTOR
        _ = member_call(held.plan.member, MEMBER_OP_EXPORT, call)
        if (Int(py=classical_address(s_source)) != call.dst.data
                or not member_held_object_extra(held, 1, s_source, call.dst.data)):
            return False
        var ev = py_get(fields, nk[].k__bayes_ev)
        if ev is None:
            return False
        var ev_address = call.dst.data + 4 * call.dst.cols * call.dst.cols
        return Int(py=classical_address(ev)) == ev_address and member_held_object_extra(held, 2, ev, ev_address)
    except:
        # a field that is not an array, or a state without the block
        return False


def xl_bayes_public_predict_std(model: PythonObject, fields: PythonObject, source: PythonObject,
    stored_link: PythonObject, entries: XLinearOps, context: PythonObject) raises -> PythonObject:
    """BayesianRidge / ARDRegression `predict(X, return_std=True)` of a model
    fitted on its member: (mean, std), both (n,) float32, RUN by the held
    member state's PREDICT_STD (one call writes the mean through the same
    decision entry and the standard deviations through `xl_bayes_std_run`,
    GIL released). The old door's checks in its order (fitted, route, X,
    width, a posterior held); X's finite test stays deferred to the decision
    entry (MEMBER_X_UNTESTED)."""
    var nk = x_linear_keys()
    _xl_check_fitted(fields, model)
    xl_ops_require(entries)
    var x = _xl_matrix(source, _name(model), context)
    _xl_width(x.view(), fields, model)
    # the old door told ARD by its threshold field (one read, as before)
    var ard = py_get(fields, nk[].k_threshold_lambda) is not None
    var s_source = py_get(fields, nk[].k_sigma_ if ard else nk[].k__bayes_v)
    var offset_source = py_get(fields, nk[].k_X_offset_)
    if s_source is None or offset_source is None:
        raise Error("AttributeError: mojolearn " + _name(model) + ": this model holds no fitted posterior (fit it again)")
    var mean = admitted_vector(x.rows, "<f4", context)
    var std = admitted_vector(x.rows, "<f4", context)
    if x.rows == 0:
        return Python.tuple(mean, std)
    var link = _int(stored_link)
    var held: MemberHeldView
    try:
        held = _xl_regressor_hold(model, fields, link, entries, context)
        if not _xl_posterior_same(fields, held, ard, s_source, offset_source):
            held = _xl_regressor_import(model, fields, link, entries, context)
    except error:
        _xl_posterior_refuse(error^, model, fields, ard, s_source, offset_source, x.cols)
        return Python.tuple(mean, std)  # unreachable: the refusal always raises
    var call = MemberCall(held.plan.route, held.state)
    call.x = MemberMatrix(x.address, x.rows, x.cols)
    call.y = MemberMatrix(labels_address(mean), x.rows, 1)
    call.dst = MemberMatrix(labels_address(std), x.rows, 1)
    # XL_MEMBER_VIEWS_READ (lane R2-LIN): ARD's kept columns from the
    # published lambda_ view on this call, as the old door found them
    call.flags = (0 if x.finite else MEMBER_X_UNTESTED) | XL_MEMBER_VIEWS_READ
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(held.plan.member, MEMBER_OP_PREDICT_STD, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = ard
        _ = s_source
        _ = offset_source
        # THE SAFETY RULES 1 (lane R3-LIN): the keeper and every array named past the window on the raise edge too
        _ = x
        _ = held.keeper
        _ = mean
        _ = std
        _xl_posterior_refuse(error^, model, fields, ard, s_source, offset_source, x.cols)
    _ = x
    _ = held.keeper
    return Python.tuple(mean, std)


def _xl_posterior_refuse(var error: Error, model: PythonObject, fields: PythonObject, ard: Bool,
    s_source: PythonObject, offset_source: PythonObject, d: Int) raises:
    """FAILURE PATH ONLY (lane typed-core-L1 audit, 2026-12-04): the old
    door's posterior refusals of predict(return_std=True) in its order and
    words (`xl_bayes_predict_std` at f2ed0dbf1e): X_offset_, then lambda_
    (ARD) or the factor (BayesianRidge) against n_features_in_, then ARD's
    sigma_ against the kept features. The member's import and PREDICT_STD
    refuse the same faults in their own words (or as "holds no posterior");
    this restores the public ones. Nothing runs on success."""
    var nk = x_linear_keys()
    var name = _name(model)
    var sizes_read = True
    var offset_size = 0
    var other_size = 0
    var s_size = 0
    try:
        offset_size = Int(py=offset_source.size)
        s_size = Int(py=s_source.size)
        if ard:
            other_size = Int(py=py_item(fields, nk[].k_lambda_).size)
        else:
            var ev = py_get(fields, nk[].k__bayes_ev)
            other_size = d if ev is None else Int(py=ev.size)
    except:
        sizes_read = False
    if sizes_read:
        if offset_size != d:
            raise Error("ValueError: mojolearn " + name + ": X_offset_ does not match n_features_in_")
        if ard and other_size != d:
            raise Error("ValueError: mojolearn " + name + ": lambda_ does not match n_features_in_")
        if not ard and (other_size != d or s_size != d * d):
            raise Error("ValueError: mojolearn " + name + ": the posterior factor does not match n_features_in_")
    if String(error).endswith("member state's sigma_ does not match its kept features"):
        raise Error("ValueError: mojolearn " + name + ": sigma_ does not match the kept features")
    _xl_refuse_as_model(error^, model)


# ------------------------------------------------- RidgeClassifier (wave 4f)


def _xl_pair_keys(fields: PythonObject, first: PythonObject, second: PythonObject) -> List[Int]:
    """THE OBJECT KEY (lane HK, wave 5) of the two compared fields `first`
    and `second` (coef_ and intercept_ / offset_ / the thresholds): each
    field's data address and identity, each object read once, in that
    order; empty (a miss) when either is not an array, as the address
    form's -1."""
    var keys = List[Int](capacity=4)
    try:
        var a = py_item(fields, first)
        member_held_key(keys, a, Int(py=classical_address(a)))
        var b = py_item(fields, second)
        member_held_key(keys, b, Int(py=classical_address(b)))
    except:
        return List[Int]()
    return keys^


def _xl_classifier_pack_views(model: PythonObject, fields: PythonObject, context: PythonObject, plan: MemberPlan,
    state: Int, plan_key: PythonObject, classes: PythonObject, fit: Bool) raises -> PythonObject:
    """PACK AS VIEWS of a classifier state (kind 9): hand `state` to the
    estimator's held owner (one record write) and point `coef_` (T, d) and
    `intercept_` (T,) at views of its COEF / INTERCEPT blocks; `fit`: the old
    `xl_fit_ridge_classifier_pack` order (classes_, coef_, intercept_,
    n_features_in_; no `_link`, as the old pack).
    Returns the owner. Used by fit and by the hold's import fallback."""
    var nk = x_linear_keys()
    var call = MemberCall(plan.route, state)
    var coef_address = 0
    var outputs = 0
    var d = 0
    var intercept_address = 0
    try:
        call.block = MEMBER_BLOCK_COEF
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        coef_address = call.dst.data
        outputs = call.dst.rows
        d = call.dst.cols
        call.block = MEMBER_BLOCK_INTERCEPT
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        intercept_address = call.dst.data
    except error:
        member_free(plan, call)
        raise error^
    # THE BLOCK LIST of kind 9: coef_ -> COEF, intercept_ -> INTERCEPT (both
    # views, compared: the decision reads both); no scalar words. THE OBJECT
    # KEY (lane HK, wave 5): each by its data address AND its identity, given
    # once the views are published.
    var words = List[Float64]()
    # THE SAFETY RULES 4 (lane R3-LIN): the keep's one raise before its owner takes the state is its type
    # refusal; the state is still this call's then and is freed here (it leaked)
    var owner = PythonObject(None)
    try:
        owner = member_held_object_keep(model, plan_key, context, plan_key, plan, state, words^)
    except error:
        if not member_held_type_ready():
            member_free(plan, call)
        raise error^
    var coef = member_view_native_array(owner, coef_address, outputs, d, "<f4", context)
    var intercept = member_view_native_array(owner, intercept_address, outputs, 0, "<f4", context)
    if fit:
        py_setitem(fields, nk[].k_classes_, classes)
    py_setitem(fields, nk[].k_coef_, coef)
    py_setitem(fields, nk[].k_intercept_, intercept)
    var keys = List[Int](capacity=4)
    member_held_key(keys, coef, coef_address)
    member_held_key(keys, intercept, intercept_address)
    member_held_view_identify(owner, keys, List[Int]())
    if fit:
        # no `_link` in the fields (lane R2-LIN): the old classifier packs
        # wrote none and no classifier query reads it
        py_setitem(fields, nk[].k_n_features_in_, PythonObject(d))
    return owner


def xl_ridge_classifier_public_fit(model: PythonObject, args: PythonObject, entries: XLinearOps,
    context: PythonObject) raises -> PythonObject:
    """RidgeClassifier.fit(X, y, sample_weight): the old door's refusals in
    its order (positive, solver, alpha, the route, X, y's length, one class,
    the weights, class_weight), then the XLinear member's FIT (`_cls_fit`:
    `_ridge_run` over the int32 class codes, the same request) and PACK as
    views. A DeviceRows fold stays on the device (MEMBER_X_FOLD_GIVEN: the
    door's `_xl_fold_matrix` fold, its rows gathered by the fit entry); a
    class_weight is the door's own table (MEMBER_CW_GIVEN)."""
    var nk = x_linear_keys()
    var fields = py_fields(model)
    var name = _name(model)
    var words = _xl_ridge_classifier_words(model, fields)
    xl_ops_require(entries)
    # lane a8c: a CV fold stays on the device (x_linear_fit_fold)
    var x = _xl_fold_matrix(args[0], name, entries, context)
    var n = x.rows
    var d = x.cols
    var labels = classical_encode_labels(args[1], _xl_scope(entries, context))
    if labels.n != n:
        raise Error("mojolearn RidgeClassifier: X and y lengths differ")
    var k = len(labels.classes)
    if k < 2:
        raise Error("mojolearn RidgeClassifier: y has one class")
    var sample_weight = args[2]
    var w_keep = PythonObject(None)
    var w_addr = 0
    if sample_weight is not None:
        var w = admit_weight_words(sample_weight, n, context)
        w_keep = w.array
        w_addr = w.address
        _ = w^
    # the codes and their count are the door's own (encoded and refused
    # above): the member does not repeat the two checks
    var flags = MEMBER_CODES_ADMITTED
    var table = PythonObject(None)
    var class_weight = py_item(fields, nk[].k_class_weight)
    if class_weight is not None:
        # theirs: sample_weight * compute_sample_weight(class_weight, y),
        # 'balanced' from the unweighted class counts: the door's table
        var weights = xl_class_weights_unpack(class_weight, labels.classes, context)
        table = weights[0]
        flags |= MEMBER_CW_GIVEN | (MEMBER_CW_GIVEN_BALANCED if weights[1] else 0)
    var plan = _xl_public_plan(model, entries, context)
    plan.params = words^
    var view = x.view()
    var call = member_new(plan)
    if view.store.active():
        call.x = MemberMatrix(view.store.base_id, view.store.base_rows, d)
        call.x.home = MEMBER_HOME_DEVICE
        call.row_index = MemberMatrix(view.store.index_id, n, 1, MEMBER_I64)
        call.row_index.home = MEMBER_HOME_DEVICE
        flags |= MEMBER_X_FOLD_GIVEN
    else:
        call.x = MemberMatrix(x.address, n, d)
    call.y = MemberMatrix(labels_address(labels.codes), n, 1, MEMBER_I32)
    call.classes = k
    if w_addr != 0:
        call.weights = MemberMatrix(w_addr, n, 1)
    if table is not None:
        call.y_given = MemberMatrix(labels_address(table), k, 1)
    call.flags = flags
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        # THE SAFETY RULES 1 (lane R3-LIN): every object named after the window is named on the raise edge too,
        # so none is released inside it, without the GIL
        _ = x
        _ = w_keep
        _ = table
        _ = labels
        _ = fields
        member_free(plan, call)
        _xl_refuse_as_model(error^, model)
    _ = x
    _ = w_keep
    _ = table
    _ = _xl_classifier_pack_views(model, fields, context, plan, call.state, entries.owner, labels.classes, True)
    return model


def _xl_classifier_hold(model: PythonObject, fields: PythonObject, entries: XLinearOps,
    context: PythonObject) raises -> MemberHeldView:
    """UNPACK of THE VIEW HOLD of a classifier: the held state when `coef_`
    and `intercept_` are still its views; else (load, unpickle, clone, an
    assigned field) the fields imported ONCE into a new state, kept, and the
    two fields re-pointed to its views."""
    var nk = x_linear_keys()
    var held = member_held_object_view(model, entries.owner, context,
        _xl_pair_keys(fields, nk[].k_coef_, nk[].k_intercept_), List[Float64]())
    if held.published:
        return held^
    var plan = _xl_public_plan(model, entries, context)
    var state: Int
    if plan.family == MEMBER_FAMILY_SGD:
        # an SGDClassifier / Perceptron / PassiveAggressiveClassifier: the same
        # two views (coef_ (T, d), intercept_ (T,)) of its Sgd member state
        plan.params = _xl_sgd_import_words(fields, plan.kind)
        state = sgd_member_state(model, fields, context, PythonObject(None), plan, True)
    else:
        plan.params = _xl_import_words(model, fields, plan.kind, LINK_IDENTITY)
        state = xlinear_member_state(model, fields, context, PythonObject(None), plan, True)
    var owner = _xl_classifier_pack_views(model, fields, context, plan, state, entries.owner, PythonObject(None),
        False)
    held.plan = plan^
    held.state = state
    held.keeper = owner
    held.published = True
    return held^


def xl_classifier_public_query(model: PythonObject, fields: PythonObject, source: PythonObject, codes: Bool,
    entries: XLinearOps, context: PythonObject) raises -> PythonObject:
    """`decision_function(X)` (float32, (n,) for one decision row else
    (n, T)) or, with `codes`, `predict(X)` (the int32 class codes decoded
    over `classes_`) of a classifier fitted on its member, RUN by the held
    state. The old door's checks in its order (fitted, route, X, width); X's
    finite test stays deferred to the decision entry (MEMBER_X_UNTESTED)."""
    var nk = x_linear_keys()
    _xl_check_fitted(fields, model)
    xl_ops_require(entries)
    var x = _xl_matrix(source, _name(model), context)
    _xl_width(x.view(), fields, model)
    var held = _xl_classifier_hold(model, fields, entries, context)
    var call = MemberCall(held.plan.route, held.state)
    var result: PythonObject
    var operation = MEMBER_OP_PREDICT
    if codes:
        result = admitted_vector(x.rows, "<i4", context)
        call.dst = MemberMatrix(labels_address(result), x.rows, 1, MEMBER_I32)
    else:
        # the decision's width: the state's decision rows (the old door read
        # them from coef_ on every call; one export word here)
        call.block = MEMBER_BLOCK_COEF
        _ = member_call(held.plan.member, MEMBER_OP_EXPORT, call)
        var outputs = call.dst.rows
        call.block = 0
        result = admitted_array(Python.tuple(x.rows) if outputs == 1 else Python.tuple(x.rows, outputs), "<f4",
            context)
        call.dst = MemberMatrix(labels_address(result), x.rows, outputs)
        operation = MEMBER_OP_DECISION
    if x.rows > 0:
        call.x = MemberMatrix(x.address, x.rows, x.cols)
        # the decision reads the published coef_ / intercept_ views on this
        # call (lane R2-LIN: the old door built its block from them per call)
        call.flags = ((0 if x.finite else MEMBER_X_UNTESTED)
            | (SGD_MEMBER_VIEWS_READ if held.plan.family == MEMBER_FAMILY_SGD else XL_MEMBER_VIEWS_READ))
        var py = Python()
        try:
            with GILReleased(py):
                _ = member_call(held.plan.member, operation, call)
        except error:
            # THE SAFETY RULES 1 (lane R3-LIN): the keeper and every array named past the window on the raise edge
            _ = x
            _ = held.keeper
            _ = result
            _xl_refuse_as_model(error^, model)
    _ = x
    _ = held.keeper
    if codes:
        return classical_decode_labels(py_item(fields, nk[].k_classes_), result, _xl_scope(entries, context))
    return result


# ------------------------------------------------------------------- SGD
# The Sgd family's public doors (lane typed-core-L1 wave 4g): SGDRegressor,
# PassiveAggressiveRegressor, SGDClassifier, Perceptron,
# PassiveAggressiveClassifier and SGDOneClassSVM fit on their member
# (core/sgd_member.mojo: the same `xl_fit_run` / `xl_class_fit_run` request
# the door built), PACK as views, and predict through the held state. The
# classifiers' decision_function / predict are `xl_classifier_public_query`
# (their fit writes `_link`), the regressors' predict
# `xl_regressor_public_predict` (`_link` = XL_LINK_SGD_MEMBER).


def _xl_sgd_import_words(fields: PythonObject, kind: Int) raises -> List[Float64]:
    """The NEW words of a fitted Sgd model's import (no fit checks: the old
    predict made none): the kind, and SGDClassifier's probability word from
    its `loss` (read here, on the import only)."""
    var words = List[Float64](length=SGD_MEMBER_PARAMS, fill=0.0)
    words[0] = Float64(kind)
    if kind == SGD_MEMBER_CLASSIFIER:
        var loss = py_get(fields, x_linear_keys()[].k_loss)
        if loss is not None and _eq(loss, PythonObject("log_loss")):
            words[19] = 1.0
    return words^


def _xl_sgd_pack_views(model: PythonObject, fields: PythonObject, context: PythonObject, plan: MemberPlan,
    state: Int, plan_key: PythonObject, classes: PythonObject, fit: Bool) raises -> PythonObject:
    """PACK AS VIEWS of an Sgd state: hand `state` to the estimator's held
    owner (one record write) and point `coef_` ((T, d) for a classifier,
    else (d,)) and `intercept_` ((T,); SGDOneClassSVM `offset_` (1,)) at
    views of its COEF / INTERCEPT blocks; `fit`: the old
    `xl_fit_sgd_*_pack` order (classes_, n_iter_, t_, n_features_in_,
    fit_loop_, coef_, intercept_ / offset_), then a regressor's `_link` (the split mark;
    SGDOneClassSVM has none). Returns the owner. Used by fit and by the
    hold's import fallback (`fit` False: the two re-pointed fields only)."""
    var nk = x_linear_keys()
    var kind = plan.kind
    var classifier = kind >= SGD_MEMBER_CLASSIFIER and kind <= SGD_MEMBER_PA_CLASSIFIER
    var call = MemberCall(plan.route, state)
    var coef_address = 0
    var outputs = 0
    var d = 0
    var intercept_address = 0
    var n_iter = 0
    var t = 0.0
    var loop_iterations = 0
    var loop_ms = 0.0
    try:
        call.block = MEMBER_BLOCK_COEF
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        coef_address = call.dst.data
        outputs = call.dst.rows
        d = call.dst.cols
        call.block = MEMBER_BLOCK_INTERCEPT
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        intercept_address = call.dst.data
        if fit:
            call.block = MEMBER_BLOCK_SCALARS
            _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
            var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
            n_iter = Int(scalars[0])
            t = scalars[1]
            call.block = SGD_MEMBER_BLOCK_FIT_LOOP
            _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
            var loop = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
            loop_iterations = Int(loop[0])
            loop_ms = loop[1]
    except error:
        member_free(plan, call)
        raise error^
    # THE BLOCK LIST of the Sgd kinds: coef_ -> COEF, intercept_ (offset_)
    # -> INTERCEPT (both views, compared: every query reads both); no words.
    # THE OBJECT KEY (lane HK, wave 5): each by its data address AND its
    # identity, given once the views are published.
    var words = List[Float64]()
    # THE SAFETY RULES 4 (lane R3-LIN): the keep's one raise before its owner takes the state is its type
    # refusal; the state is still this call's then and is freed here (it leaked)
    var owner = PythonObject(None)
    try:
        owner = member_held_object_keep(model, plan_key, context, plan_key, plan, state, words^)
    except error:
        if not member_held_type_ready():
            member_free(plan, call)
        raise error^
    var coef = member_view_native_array(owner, coef_address, outputs if classifier else d, d if classifier else 0,
        "<f4", context)
    var intercept = member_view_native_array(owner, intercept_address, outputs, 0, "<f4", context)
    if fit:
        if classifier:
            py_setitem(fields, nk[].k_classes_, classes)
        py_setitem(fields, nk[].k_n_iter_, PythonObject(n_iter))
        py_setitem(fields, nk[].k_t_, PythonObject(t))
        py_setitem(fields, nk[].k_n_features_in_, PythonObject(d))
        # fit_loop_ (lane alm-linear): (epochs run, the epoch loop's
        # milliseconds); not archived (a loaded model has none)
        py_setitem(fields, nk[].k_fit_loop_, Python.tuple(PythonObject(loop_iterations), PythonObject(loop_ms)))
    py_setitem(fields, nk[].k_coef_, coef)
    var keys = List[Int](capacity=4)
    member_held_key(keys, coef, coef_address)
    member_held_key(keys, intercept, intercept_address)
    if kind == SGD_MEMBER_ONE_CLASS:
        py_setitem(fields, nk[].k_offset_, intercept)
    else:
        py_setitem(fields, nk[].k_intercept_, intercept)
    member_held_view_identify(owner, keys, List[Int]())
    if fit and kind != SGD_MEMBER_ONE_CLASS and not classifier:
        # the regressors' split mark (design item D3: the old door wrote no
        # `_link`); a classifier gets none (lane R2-LIN: the old pack wrote
        # none and no classifier query reads it)
        py_setitem(fields, nk[].k__link, PythonObject(XL_LINK_SGD_MEMBER))
    return owner


def xl_sgd_public_fit(model: PythonObject, args: PythonObject, kind: Int, entries: XLinearOps,
    context: PythonObject) raises -> PythonObject:
    """fit of the six Sgd classes (`kind`, core/sgd_member.mojo), in the old
    door's order: the kind's own refusals (`sgd_member_kind_refuse`), the
    route, X, y (a classifier's codes: `_xl_class_codes`, the old encode,
    length and one-class refusals), `_xl_sgd_build`'s checks and the words
    (`sgd_member_words`), the weights (`admit_weight_words`, as
    `_xl_with_weights`), a classifier's class-weight table (the door's own,
    MEMBER_CW_GIVEN), batch_size (`sgd_batch_refuse`), then the member's FIT
    with the GIL released (the same
    request; the member makes the one targets|weights join the door made)
    and PACK as views. Nothing is published before the fit returned."""
    var nk = x_linear_keys()
    var fields = py_fields(model)
    # THE OLD ORDER (lane R2-LIN; f2ed0dbf1e bindings/x_linear_sgd_unpack.mojo
    # `xl_fit_sgd_*_unpack` -> `_xl_sgd_build`): the kind's own refusals, the
    # route, X, y or the codes, then penalty / learning rate / eta0 / alpha /
    # the seed, the weights, the class-weight table, and batch_size last.
    sgd_member_kind_refuse(model, fields, kind, context)
    xl_ops_require(entries)
    var x = _xl_matrix(args[0], _name(model), context)
    var n = x.rows
    var classifier = kind >= SGD_MEMBER_CLASSIFIER and kind <= SGD_MEMBER_PA_CLASSIFIER
    var flags = 0
    var y_keep = PythonObject(None)
    var y_addr = 0
    var classes = PythonObject(None)
    var k = 0
    if classifier:
        var labels = _xl_class_codes(model, args[1], n, _xl_scope(entries, context))
        classes = labels.classes
        y_keep = labels.codes
        y_addr = labels_address(y_keep)  # y_keep (named after the fit) holds the codes the FIT reads
        k = len(labels.classes)
        flags = MEMBER_CODES_ADMITTED
    elif kind != SGD_MEMBER_ONE_CLASS:
        var y = _xl_vector(args[1], n, context)
        y_keep = y.array
        y_addr = y.address
        _ = y^
    var words = sgd_member_words(model, fields, kind, False, context, True, False)
    # scikit-learn's PassiveAggressive*.fit takes no sample_weight (its
    # arguments are (X, y))
    var w_keep = PythonObject(None)
    var w_addr = 0
    if kind != SGD_MEMBER_PA_REGRESSOR and kind != SGD_MEMBER_PA_CLASSIFIER and args[2] is not None:
        var w = admit_weight_words(args[2], n, context)
        w_keep = w.array
        w_addr = w.address
        _ = w^
    var table = PythonObject(None)
    if classifier:
        var class_weight = py_item(fields, nk[].k_class_weight)
        if class_weight is not None:
            var weights = xl_class_weights_unpack(class_weight, classes, context)
            table = weights[0]
            flags |= MEMBER_CW_GIVEN | (MEMBER_CW_GIVEN_BALANCED if weights[1] else 0)
    sgd_batch_refuse(model, py_item(fields, nk[].k_batch_size))
    var plan = _xl_public_plan(model, entries, context)
    plan.params = words^
    var call = member_new(plan)
    call.x = MemberMatrix(x.address, n, x.cols)
    if classifier:
        call.y = MemberMatrix(y_addr, n, 1, MEMBER_I32)
        call.classes = k
    elif y_addr != 0:
        call.y = MemberMatrix(y_addr, n, 1)
    if w_addr != 0:
        call.weights = MemberMatrix(w_addr, n, 1)
    if table is not None:
        call.y_given = MemberMatrix(labels_address(table), k, 1)
    call.flags = flags
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        # THE SAFETY RULES 1 (lane R3-LIN): every object named after the window is named on the raise edge too,
        # so none is released inside it, without the GIL
        _ = x
        _ = y_keep
        _ = w_keep
        _ = table
        _ = classes
        _ = fields
        member_free(plan, call)
        _xl_refuse_as_model(error^, model)
    _ = x
    _ = y_keep
    _ = w_keep
    _ = table
    _ = _xl_sgd_pack_views(model, fields, context, plan, call.state, entries.owner, classes, True)
    return model


def _xl_sgd_hold(model: PythonObject, fields: PythonObject, offset: Bool, entries: XLinearOps,
    context: PythonObject) raises -> MemberHeldView:
    """UNPACK of THE VIEW HOLD of an Sgd regressor (`offset` False) or
    SGDOneClassSVM (`offset`): the held state when `coef_` and `intercept_`
    (`offset_`) are still its views; else (load, unpickle, clone, an
    assigned field) the fields imported ONCE into a new state, kept, and the
    two fields re-pointed to its views."""
    var nk = x_linear_keys()
    var held = member_held_object_view(model, entries.owner, context,
        _xl_pair_keys(fields, nk[].k_coef_, nk[].k_offset_ if offset else nk[].k_intercept_), List[Float64]())
    if held.published:
        return held^
    var plan = _xl_public_plan(model, entries, context)
    plan.params = _xl_sgd_import_words(fields, plan.kind)
    var state = sgd_member_state(model, fields, context, PythonObject(None), plan, True)
    var owner = _xl_sgd_pack_views(model, fields, context, plan, state, entries.owner, PythonObject(None), False)
    held.plan = plan^
    held.state = state
    held.keeper = owner
    held.published = True
    return held^


def _xl_sgd_query(model: PythonObject, held: MemberHeldView, x: AdmittedX, operation: Int, dst: MemberMatrix,
    extra_flags: Int = 0) raises:
    """RUN of one held Sgd query over an admitted X (rows > 0) into `dst`,
    the GIL released; X's finite test deferred to the decision entry when
    the admission deferred it (MEMBER_X_UNTESTED)."""
    var call = MemberCall(held.plan.route, held.state)
    call.x = MemberMatrix(x.address, x.rows, x.cols)
    call.dst = dst
    # SGD_MEMBER_VIEWS_READ (lane R2-LIN): the decision reads the published
    # coef_ / intercept_ (offset_) views on this call, as the old door did
    call.flags = (0 if x.finite else MEMBER_X_UNTESTED) | extra_flags | SGD_MEMBER_VIEWS_READ
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(held.plan.member, operation, call)
    except error:
        _xl_refuse_as_model(error^, model)


def xl_one_class_public(model: PythonObject, operation: Int, source: PythonObject, entries: XLinearOps,
    context: PythonObject) raises -> PythonObject:
    """SGDOneClassSVM.decision_function (X @ coef - offset), score_samples
    (X @ coef) and (`operation` 2) predict (the codes -1 / +1 as int64),
    RUN by the held member state. The old door's checks in its order
    (fitted, route, X, width); `operation`: 0 decision, 1 score_samples,
    2 predict."""
    var fields = py_fields(model)
    _xl_check_fitted(fields, model)
    xl_ops_require(entries)
    var x = _xl_matrix(source, _name(model), context)
    _xl_width(x.view(), fields, model)
    var held = _xl_sgd_hold(model, fields, True, entries, context)
    if operation == 2:
        var codes = admitted_vector(x.rows, "<i4", context)
        if x.rows > 0:
            _xl_sgd_query(model, held, x, MEMBER_OP_PREDICT, MemberMatrix(labels_address(codes), x.rows, 1, MEMBER_I32))
        # the old PACK: the int32 codes as int64
        var wide = admitted_vector(x.rows, "<i8", context)
        labels_cast(labels_address(codes), "<i4", labels_address(wide), "<i8", x.rows, context)
        _ = codes  # the cast above reads the codes through their address: freed only after it
        _ = x
        _ = held.keeper
        return wide
    var scores = admitted_vector(x.rows, "<f4", context)
    if x.rows > 0:
        _xl_sgd_query(model, held, x, MEMBER_OP_DECISION if operation == 0 else MEMBER_OP_SCORE_SAMPLES,
            MemberMatrix(labels_address(scores), x.rows, 1))
    _ = x
    _ = held.keeper
    return scores


def xl_sgd_public_proba(model: PythonObject, source: PythonObject, entries: XLinearOps,
    context: PythonObject) raises -> PythonObject:
    """SGDClassifier.predict_proba (loss='log_loss'): the sigmoid scores,
    (n, 2) for two classes else (n, classes), RUN by the held member state
    (XL_OP_DECISION_ROWS, the same entry). The old door's checks in its
    order (the loss, fitted, route, X, width)."""
    var nk = x_linear_keys()
    var fields = py_fields(model)
    if not _eq(py_item(fields, nk[].k_loss), PythonObject("log_loss")):
        raise Error("AttributeError: probability estimates are not available for loss=" + _repr(py_item(fields, nk[].k_loss)))
    _xl_check_fitted(fields, model)
    xl_ops_require(entries)
    var x = _xl_matrix(source, _name(model), context)
    _xl_width(x.view(), fields, model)
    var held = _xl_classifier_hold(model, fields, entries, context)
    # the width: the state's decision rows (one export word; the old door read
    # them from coef_ on every call)
    var call = MemberCall(held.plan.route, held.state)
    call.block = MEMBER_BLOCK_COEF
    _ = member_call(held.plan.member, MEMBER_OP_EXPORT, call)
    var outputs = call.dst.rows
    var width = 2 if outputs == 1 else outputs
    var result = admitted_array(Python.tuple(x.rows, width), "<f4", context)
    if x.rows > 0:
        # the loss was read above on this call, as the old door read it: the
        # member serves the probabilities whatever loss the state was fitted
        # with (one int OR, no lookup)
        _xl_sgd_query(model, held, x, MEMBER_OP_PREDICT_PROBA, MemberMatrix(labels_address(result), x.rows, width),
            SGD_MEMBER_PROBA_ASKED)
    _ = x
    _ = held.keeper
    return result


# ================================================================ IsotonicRegression
# (lane typed-core-L1 wave 4h): fit, fit_transform, transform and predict on
# the XLinear member's kind 14 (core/xlinear_member.mojo `_isotonic_fit`,
# `_isotonic_into`: the same ALGO_ISOTONIC / ALGO_ISOTONIC_PREDICT requests the
# old door built). X_thresholds_ and y_thresholds_ ARE views of the state's
# joined knots (the THRESHOLDS block, [X | y]), so the predict reads them in
# place: the old door's per-call knots record (a prepared-registry lookup,
# slot reads and a 2k-word compare, or a join) is gone. The old door's
# bindings/x_linear_isotonic_unpack.mojo and _pack.mojo are deleted (code
# recoverable at this commit's parent).


def _xl_isotonic_pack_views(model: PythonObject, fields: PythonObject, context: PythonObject, plan: MemberPlan,
    state: Int, plan_key: PythonObject, fit: Bool) raises -> PythonObject:
    """PACK AS VIEWS of kind 14: hand `state` to the held owner and point
    X_thresholds_ / y_thresholds_ at views of its THRESHOLDS block; `fit`:
    the old `xl_isotonic_fit_pack`'s attributes in its order (increasing_,
    X_min_, X_max_, X_thresholds_, y_thresholds_, n_features_in_). The hold
    keeps the two view addresses and the words the transform reads (X_min_,
    X_max_, the out-of-bounds word)."""
    var nk = x_linear_keys()
    var call = MemberCall(plan.route, state)
    var rising = False
    var x_min = 0.0
    var x_max = 0.0
    var knots = 0
    var k = 0
    try:
        call.block = MEMBER_BLOCK_SCALARS
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
        rising = scalars[0] != 0.0
        x_min = scalars[1]
        x_max = scalars[2]
        call.block = XL_MEMBER_BLOCK_THRESHOLDS
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        knots = call.dst.data
        k = call.dst.cols
    except error:
        member_free(plan, call)
        raise error^
    # THE OBJECT KEY (lane HK, wave 5): both views by their data address AND
    # identity, given once they are published.
    var words: List[Float64] = [x_min, x_max, plan.params[6]]
    # THE SAFETY RULES 4 (lane R3-LIN): the keep's one raise before its owner takes the state is its type
    # refusal; the state is still this call's then and is freed here (it leaked)
    var owner = PythonObject(None)
    try:
        owner = member_held_object_keep(model, plan_key, context, plan_key, plan, state, words^)
    except error:
        if not member_held_type_ready():
            member_free(plan, call)
        raise error^
    var xs = member_view_native_array(owner, knots, k, 0, "<f4", context)
    var ys = member_view_native_array(owner, knots + 4 * k, k, 0, "<f4", context)
    if fit:
        py_setitem(fields, nk[].k_increasing_, PythonObject(rising))
        py_setitem(fields, nk[].k_X_min_, PythonObject(x_min))
        py_setitem(fields, nk[].k_X_max_, PythonObject(x_max))
    py_setitem(fields, nk[].k_X_thresholds_, xs)
    py_setitem(fields, nk[].k_y_thresholds_, ys)
    var keys = List[Int](capacity=4)
    member_held_key(keys, xs, knots)
    member_held_key(keys, ys, knots + 4 * k)
    member_held_view_identify(owner, keys, List[Int]())
    if fit:
        py_setitem(fields, nk[].k_n_features_in_, PythonObject(1))
    return owner


def _xl_isotonic_hold(model: PythonObject, fields: PythonObject, entries: XLinearOps,
    context: PythonObject) raises -> MemberHeldView:
    """THE VIEW HOLD of kind 14: the held state when X_thresholds_ and
    y_thresholds_ are still its views and X_min_, X_max_ and the current
    out_of_bounds its words (the fields the old transform read on every
    call); else the fields imported ONCE into a new state (its NEW words from
    the current out_of_bounds), kept, and the two views re-pointed."""
    var nk = x_linear_keys()
    var keys = _xl_pair_keys(fields, nk[].k_X_thresholds_, nk[].k_y_thresholds_)
    var words: List[Float64] = [_float(py_item(fields, nk[].k_X_min_)), _float(py_item(fields, nk[].k_X_max_)),
        _xl_isotonic_oob(fields)]
    var held = member_held_object_view(model, entries.owner, context, keys, words)
    if held.published:
        return held^
    var fresh = MemberHeldView()
    var plan = _xl_public_plan(model, entries, context)
    plan.params = _xl_isotonic_import_words(fields)
    var state = _xl_isotonic_state(fields, context, plan, True)
    var owner = _xl_isotonic_pack_views(model, fields, context, plan, state, entries.owner, False)
    fresh.plan = plan^
    fresh.state = state
    fresh.keeper = owner
    fresh.published = True
    return fresh^


def _xl_isotonic_query(model: PythonObject, held: MemberHeldView, t: AdmittedX,
    context: PythonObject) raises -> PythonObject:
    """RUN of one held transform over an admitted column into a new (n,)
    float32 vector, the GIL released (the predict entry tests the words, as
    the old door's did)."""
    var result = admitted_vector(t.rows, "<f4", context)
    if t.rows > 0:
        var call = MemberCall(held.plan.route, held.state)
        call.x = MemberMatrix(t.address, t.rows, 1)
        call.dst = MemberMatrix(labels_address(result), t.rows, 1)
        var py = Python()
        try:
            with GILReleased(py):
                _ = member_call(held.plan.member, MEMBER_OP_PREDICT, call)
        except error:
            _ = result  # THE SAFETY RULES 1 (lane R3-LIN): named past the window on the raise edge too
            _xl_refuse_as_model(error^, model)
    return result


def xl_isotonic_public_fit(model: PythonObject, args: PythonObject, transform: Bool, entries: XLinearOps,
    context: PythonObject) raises -> PythonObject:
    """IsotonicRegression.fit(X, y, sample_weight) and (`transform`)
    fit_transform: the old door's refusals in its order (out_of_bounds, the
    route, X, y, the weights); a NEW kind-14 state fitted with the GIL
    released, PACK as views; fit_transform then the held transform over the
    column the fit already admitted."""
    var fields = py_fields(model)
    _xl_isotonic_check(fields)
    xl_ops_require(entries)
    var x = _xl_column(args[0], "X", context)
    var y = _xl_vector(args[1], x.rows, context)
    var w_keep = PythonObject(None)
    var w_addr = 0
    if args[2] is not None:
        var w = admit_weight_words(args[2], x.rows, context)
        w_keep = w.array
        w_addr = w.address
        _ = w^
    var plan = _xl_public_plan(model, entries, context)
    plan.params = _xl_isotonic_param_words(fields)
    var call = member_new(plan)
    call.x = MemberMatrix(x.address, x.rows, 1)
    call.y = MemberMatrix(y.address, x.rows, 1)
    if w_addr != 0:
        call.weights = MemberMatrix(w_addr, x.rows, 1)
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        # THE SAFETY RULES 1 (lane R3-LIN): every object named after the window is named on the raise edge too,
        # so none is released inside it, without the GIL
        _ = x
        _ = y
        _ = w_keep
        _ = fields
        member_free(plan, call)
        _xl_refuse_as_model(error^, model)
    var owner = _xl_isotonic_pack_views(model, fields, context, plan, call.state, entries.owner, True)
    _ = y
    _ = w_keep
    if not transform:
        _ = x
        return model
    var held = MemberHeldView()
    held.plan = plan^
    held.state = call.state
    held.keeper = owner
    held.published = True
    var result = _xl_isotonic_query(model, held, x, context)
    _ = x
    _ = held.keeper
    return result


def xl_isotonic_public_transform(model: PythonObject, source: PythonObject, entries: XLinearOps,
    context: PythonObject) raises -> PythonObject:
    """IsotonicRegression.transform(T) / predict(T): the old door's checks
    in its order (fitted, the route, T), then the held state's transform."""
    var nk = x_linear_keys()
    var fields = py_fields(model)
    if not py_contains(fields, nk[].k_X_thresholds_):
        raise Error("RuntimeError: mojolearn IsotonicRegression: call fit first")
    xl_ops_require(entries)
    var t = _xl_column(source, "T", context)
    var held = _xl_isotonic_hold(model, fields, entries, context)
    var result = _xl_isotonic_query(model, held, t, context)
    _ = t
    _ = held.keeper
    return result


# ================================================================ LogisticRegressionCV
# (lane typed-core-L1 wave 4h): fit and predict_proba on the XLinear member's
# kind 13 (decision_function / predict / score since wave 4g). The fit keeps
# the old `xl_fit_logistic_cv_unpack`'s admissions and refusals in its order;
# a cv that is not None or an integer is split by the door's own
# `_xl_cv_splits` and passed as MEMBER_SPLITS_GIVEN (the door's fold-id / role
# RUNs on its helper table, in the member); a class_weight is the door's own
# table (MEMBER_CW_GIVEN); the codes are the door's (MEMBER_CODES_ADMITTED).
# coef_ and intercept_ ARE views, so the first query after a fit imports
# nothing. Old door's `xl_fit_logistic_cv_unpack` / `XlLogCvFit` /
# `xl_fit_logistic_cv_pack` / `xl_predict_proba_unpack` deleted (code
# recoverable at this commit's parent).


def xl_logistic_cv_public_fit(model: PythonObject, args: PythonObject, entries: XLinearOps,
    context: PythonObject) raises -> PythonObject:
    """LogisticRegressionCV.fit(X, y, sample_weight): the old door's
    refusals in its order (penalty, scoring/refit, solver, the route, X, the
    class codes (lengths, one class), the Cs grid, the cv's splits, the
    weights, class_weight); the member's FIT with the GIL released (the
    class-weight step, the stratified-fold check and the fit, one
    `xl_logcv_fit_run`, the same request); PACK as views in the old order
    (classes_, coef_, intercept_, Cs_, C_, n_iter_, scores_, n_features_in_,
    `_link`)."""
    var nk = x_linear_keys()
    var fields = py_fields(model)
    _xl_logistic_cv_refuse(fields)
    xl_ops_require(entries)
    var x = _xl_matrix(args[0], _name(model), context)
    var n = x.rows
    var d = x.cols
    var labels = _xl_class_codes(model, args[1], n, _xl_scope(entries, context))
    var k = len(labels.classes)
    var kp = 1 if k == 2 else k
    var cs = _xl_cs_grid(py_item(fields, nk[].k_Cs), context)
    var cv = py_item(fields, nk[].k_cv)
    var splits = PythonObject(None)
    var folds = 0
    if cv is None or _xl_is_int_cv(cv, context):
        folds = 5 if cv is None else _int(cv)
    else:
        splits = _xl_cv_splits(cv, args[0], args[1], context)
        folds = len(splits)
    # the fold-id / role RUNs and their refusals here, as the old door
    # (`_xl_cv_fold_ids_f32(splits, n, "LogisticRegressionCV")`; lane
    # R2-LIN, D1)
    var ids = List[Float32]()
    var roles = List[Float32]()
    if splits is not None:
        _xl_cv_fold_words(splits, n, "LogisticRegressionCV", context, ids, roles)
    var w_keep = PythonObject(None)
    var w_addr = 0
    if args[2] is not None:
        var w = admit_weight_words(args[2], n, context)
        w_keep = w.array
        w_addr = w.address
        _ = w^
    # the codes and their count are the door's own (encoded and refused above)
    var flags = MEMBER_CODES_ADMITTED
    var table = PythonObject(None)
    var class_weight = py_item(fields, nk[].k_class_weight)
    if class_weight is not None:
        var weights = xl_class_weights_unpack(class_weight, labels.classes, context)
        table = weights[0]
        flags |= MEMBER_CW_GIVEN | (MEMBER_CW_GIVEN_BALANCED if weights[1] else 0)
    var words: List[Float64] = [Float64(XL_MEMBER_LOGISTIC_CV), _intercept_word(fields),
        Float64(_int(py_item(fields, nk[].k_max_iter))), _float(py_item(fields, nk[].k_tol)), Float64(folds), 0.0,
        Float64(len(cs))]
    for i in range(len(cs)):  # driver-loop: over the Cs grid
        words.append(cs[i])
    var plan = _xl_public_plan(model, entries, context)
    plan.params = words^
    var call = member_new(plan)
    call.x = MemberMatrix(x.address, n, d)
    call.y = MemberMatrix(labels_address(labels.codes), n, 1, MEMBER_I32)
    call.classes = k
    if w_addr != 0:
        call.weights = MemberMatrix(w_addr, n, 1)
    if table is not None:
        call.y_given = MemberMatrix(labels_address(table), k, 1)
    call.flags = flags
    if splits is not None:
        _xl_folds_given(call, n, folds, ids, roles)
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        # THE SAFETY RULES 1 (lane R3-LIN): every object named after the window is named on the raise edge too,
        # so none is released inside it, without the GIL
        _ = splits
        _ = x
        _ = w_keep
        _ = table
        _ = labels
        _ = fields
        member_free(plan, call)
        _xl_refuse_as_model(error^, model)
    _ = len(ids)  # the FIT read the fold words through their addresses
    _ = len(roles)
    _ = splits
    _ = x
    _ = w_keep
    _ = table
    # PACK in the old order: classes_, then coef_ / intercept_ (views), then
    # Cs_, C_, n_iter_, scores_ (one (folds, Cs) copy per class label, as the
    # old pack sliced them), n_features_in_, `_link`
    try:
        py_setitem(fields, nk[].k_classes_, labels.classes)
    except error:
        # THE SAFETY RULES 4 (lane R3-LIN): no owner holds the new state yet
        member_free(plan, call)
        raise error^
    var state = call.state
    _ = _xl_classifier_pack_views(model, fields, context, plan, state, entries.owner, labels.classes, False)
    var view_call = MemberCall(plan.route, state)
    _xl_logistic_cv_pack(fields, context, plan, view_call, labels.classes, kp, k, 4)
    py_setitem(fields, nk[].k_n_features_in_, PythonObject(d))
    return model


def xl_logistic_cv_public_proba(model: PythonObject, source: PythonObject, entries: XLinearOps,
    context: PythonObject) raises -> PythonObject:
    """LogisticRegressionCV.predict_proba(X): the old door's checks in its
    order (fitted, the route, X, the width), then the held state's
    PREDICT_PROBA (XL_OP_DECISION_ROWS, ROWS_LRCV_PROBA, the same entry), X's
    finite test deferred to it as the old decision deferred it."""
    var fields = py_fields(model)
    _xl_check_fitted(fields, model)
    xl_ops_require(entries)
    var x = _xl_matrix(source, _name(model), context)
    _xl_width(x.view(), fields, model)
    var held = _xl_classifier_hold(model, fields, entries, context)
    # the width: the state's decision rows (one export word; the old door read
    # them from coef_ on every call)
    var call = MemberCall(held.plan.route, held.state)
    call.block = MEMBER_BLOCK_COEF
    _ = member_call(held.plan.member, MEMBER_OP_EXPORT, call)
    var outputs = call.dst.rows
    var width = 2 if outputs == 1 else outputs
    var result = admitted_array(Python.tuple(x.rows, width), "<f4", context)
    if x.rows > 0:
        var query = MemberCall(held.plan.route, held.state)
        query.x = MemberMatrix(x.address, x.rows, x.cols)
        query.dst = MemberMatrix(labels_address(result), x.rows, width)
        # XL_MEMBER_VIEWS_READ (lane R2-LIN): the published coef_ / intercept_
        query.flags = (0 if x.finite else MEMBER_X_UNTESTED) | XL_MEMBER_VIEWS_READ
        var py = Python()
        try:
            with GILReleased(py):
                _ = member_call(held.plan.member, MEMBER_OP_PREDICT_PROBA, query)
        except error:
            # THE SAFETY RULES 1 (lane R3-LIN): the keeper and every array named past the window on the raise edge
            _ = x
            _ = held.keeper
            _ = result
            _xl_refuse_as_model(error^, model)
    _ = x
    _ = held.keeper
    return result
