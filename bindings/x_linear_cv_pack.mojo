# SPDX-License-Identifier: Apache-2.0
# PACK of the cross-validated fits (RidgeCV, LassoCV, ElasticNetCV,
# LogisticRegressionCV): the float32 result words of their RUN
# (x_linear/door_run.mojo) become the fitted attributes (the names, types,
# shapes and order the Python wrote), one function per public operation and
# RidgeCV path; nothing is published before the fit returned. UNPACK is
# bindings/x_linear_cv_unpack.mojo.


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


# TOMBSTONE (lane typed-core-L1, wave 4e, 2026-12-04): `_xl_enetcv_pack`,
# `xl_fit_lasso_cv_pack` and `xl_fit_elastic_net_cv_pack` are deleted: the
# attributes are views of the XLinear member state (`_xl_regressor_pack_views`,
# same order; alphas_ / mse_path_ views of ALPHAS / MSE_PATH). Code recoverable
# at dab3070a13.


# ---------------------------------------------------- LogisticRegressionCV


# TOMBSTONE (lane typed-core-L1, wave 4h, 2026-12-04): `xl_fit_logistic_cv_pack`
# is deleted: LogisticRegressionCV's attributes are published by its public
# fit on the XLinear member (providers/python/member_xlinear_boundary_door.mojo
# `xl_logistic_cv_public_fit`: coef_ / intercept_ views, the rest in the same
# order). Code recoverable at the parent of this commit.
