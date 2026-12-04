# SPDX-License-Identifier: Apache-2.0
# PACK of the cross-validated fits (RidgeCV, LassoCV, ElasticNetCV,
# LogisticRegressionCV): the float32 result words of their RUN
# (x_linear/door_run.mojo) become the fitted attributes (the names, types,
# shapes and order the Python wrote), one function per public operation and
# RidgeCV path; nothing is published before the fit returned. UNPACK is
# bindings/x_linear_cv_unpack.mojo.
from std.python import Python, PythonObject
from bindings.x_linear_common_unpack import _b, _xl_word, _xl_float, _xl_count, _xl_slice, _xl_reals
from bindings.x_linear_regressors_pack import _xl_set_linear
from bindings.x_linear_cv_unpack import XlEnetCvFit, XlLogCvFit
from bindings.py_balanced import py_call, py_setitem
from bindings.x_linear_keys_unpack import x_linear_keys


# ------------------------------------------------------------------ RidgeCV


# TOMBSTONE (lane typed-core-L1, wave 4d, 2026-12-04): `xl_fit_ridge_cv_pack` and
# `xl_fit_ridge_cv_kfold_pack` are deleted: RidgeCV's cv=None and k-fold fits
# publish views of the XLinear member state
# (providers/python/member_xlinear_boundary_door.mojo `_xl_regressor_pack_views`,
# same attributes in the same order, then `_link`; the singular refusal in the
# same words through `_xl_refuse_as_model`). Code recoverable at 419a8874a2.


# TOMBSTONE (lane typed-core-L1, wave 4e, 2026-12-04): `xl_ridge_singular_refuse`,
# `xl_ridge_cv_splits_finish` and `xl_fit_ridge_cv_splits_pack` are deleted:
# the split path's warnings are raised from the member's notices before a
# stop's refusal (`_xl_split_warnings`), the refusal in the same words
# (`_xl_refuse_as_model`), the attributes as views (`_xl_regressor_pack_views`).
# Code recoverable at 0ae4b69032.


# ------------------------------------------------------ LassoCV / ElasticNetCV


def _xl_enetcv_pack(fields: PythonObject, call: XlEnetCvFit, context: PythonObject) raises -> PythonObject:
    """`_enetcv_fit`, PACK: `coef_`, `intercept_`, `alpha_`, `n_iter_`,
    `alphas_`, `mse_path_` and `n_features_in_`; returns the l1_ratio grid
    entry nearest the best one."""
    var nk = x_linear_keys()
    var d = call.fit.request.d
    var L = call.count
    var grid = call.grid
    var folds = call.folds
    _xl_set_linear(fields, call.fit.result, d, context)
    py_setitem(fields, nk[].k_alpha_, _xl_float(call.fit.result, d + 1))
    var l1_best = Float64(_xl_word(call.fit.result, d + 2))
    py_setitem(fields, nk[].k_n_iter_, PythonObject(_xl_count(call.fit.result, d + 3)))
    var off = d + 4
    if L == 1:
        py_setitem(fields, nk[].k_alphas_, _xl_slice(call.fit.result, off, grid, Python.tuple(grid), context))
        py_setitem(fields, nk[].k_mse_path_, _xl_slice(call.fit.result, off + grid, grid * folds, Python.tuple(grid, folds), context))
    else:
        py_setitem(fields, nk[].k_alphas_, _xl_slice(call.fit.result, off, L * grid, Python.tuple(L, grid), context))
        py_setitem(fields, nk[].k_mse_path_, _xl_slice(call.fit.result, off + L * grid, L * grid * folds, Python.tuple(L, grid, folds), context))
    py_setitem(fields, nk[].k_n_features_in_, PythonObject(d))
    # the user's own value (the kernel carried it as float32): the first
    # entry nearest the returned one
    var pick = 0
    var gap = abs(Float64(py=call.ratios[0]) - l1_best)
    for i in range(1, L):  # driver-loop: over the l1_ratio grid
        var g = abs(Float64(py=call.ratios[i]) - l1_best)
        if g < gap:
            gap = g
            pick = i
    return call.ratios[pick]


def xl_fit_lasso_cv_pack(model: PythonObject, fields: PythonObject, call: XlEnetCvFit,
                         context: PythonObject) raises -> PythonObject:
    """LassoCV.fit: the fitted attributes of the path."""
    _ = _xl_enetcv_pack(fields, call, context)
    return model


def xl_fit_elastic_net_cv_pack(model: PythonObject, fields: PythonObject, call: XlEnetCvFit,
                               context: PythonObject) raises -> PythonObject:
    """ElasticNetCV.fit: the fitted attributes of the path, then
    `l1_ratio_` (the grid entry nearest the best one)."""
    var nk = x_linear_keys()
    var chosen = _xl_enetcv_pack(fields, call, context)
    py_setitem(fields, nk[].k_l1_ratio_, chosen)
    return model


# ---------------------------------------------------- LogisticRegressionCV


def xl_fit_logistic_cv_pack(model: PythonObject, fields: PythonObject, call: XlLogCvFit,
                            context: PythonObject) raises -> PythonObject:
    """LogisticRegressionCV.fit: `classes_`, `coef_` (kp, d), `intercept_`
    (kp,), `Cs_`, `C_` (the grid entry nearest the returned best C, per
    fitted problem), `n_iter_`, `scores_` (a (folds, Cs) table per class
    label) and `n_features_in_`."""
    var nk = x_linear_keys()
    var b = _b()
    var d = call.fit.request.d
    var kp = call.kp
    var folds = call.folds
    var nc = len(call.cs)
    py_setitem(fields, nk[].k_classes_, call.classes)
    py_setitem(fields, nk[].k_coef_, _xl_slice(call.fit.result, 0, kp * d, Python.tuple(kp, d), context))
    py_setitem(fields, nk[].k_intercept_, _xl_slice(call.fit.result, kp * d, kp, Python.tuple(kp), context))
    # the grid entry nearest the returned best C (the first on a tie)
    var best_word = Float64(_xl_word(call.fit.result, kp * d + kp))
    var pick = 0
    var gap = abs(call.cs[0] - best_word)
    for i in range(1, nc):  # driver-loop: over the Cs grid
        var g = abs(call.cs[i] - best_word)
        if g < gap:
            gap = g
            pick = i
    py_setitem(fields, nk[].k_Cs_, _xl_reals(call.cs))
    var chosen = Python.list()
    for c in range(kp):  # driver-loop: over the fitted problems (model structure)
        _ = py_call(chosen.append, PythonObject(call.cs[pick]))
    py_setitem(fields, nk[].k_C_, chosen)
    py_setitem(fields, nk[].k_n_iter_, PythonObject(_xl_count(call.fit.result, kp * d + kp + 1)))
    var off = kp * d + kp + 2
    var names = py_call(b.list, call.classes)
    var scores = Python.dict()
    var first = 1 if kp == 1 else 0
    for c in range(first, len(names)):  # driver-loop: over the class labels (one score table each)
        py_setitem(scores, names[c], _xl_slice(call.fit.result, off, folds * nc, Python.tuple(folds, nc), context))
    py_setitem(fields, nk[].k_scores_, scores)
    py_setitem(fields, nk[].k_n_features_in_, PythonObject(d))
    return model
