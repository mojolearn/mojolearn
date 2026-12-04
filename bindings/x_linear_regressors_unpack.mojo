# SPDX-License-Identifier: Apache-2.0
# UNPACK of the plain regressors' fits (PoissonRegressor, GammaRegressor,
# TweedieRegressor, HuberRegressor, BayesianRidge, ARDRegression, Lars,
# LassoLars, QuantileRegressor; python/mojolearn/_expansion_linear.py): the
# refusals in the order and words the Python made them, X and y through
# the one admission, the checked weights, and the typed fit request
# (x_linear/door_run.mojo `XlFitRequest`: the route, the integer and float
# hyperparameters, the result words), one function per public operation.
# RUN (`xl_fit_run`, `xl_huber_fit_run`) holds no Python object; PACK is
# bindings/x_linear_regressors_pack.mojo.
from std.python import PythonObject
from bindings.x_linear_common_unpack import _float, _str, _eq
from bindings.x_linear_keys_unpack import x_linear_keys
from bindings.py_balanced import py_item


# TOMBSTONE (lane typed-core-L1, wave 4c, 2026-12-04): `XlHuberFit` and
# `xl_fit_huber_unpack` are deleted: HuberRegressor fits through the XLinear
# member (providers/python/member_xlinear_boundary_door.mojo
# `xl_huber_public_fit`, same refusals in the same order; core/xlinear_member.mojo
# `_fit` runs the same `xl_huber_fit_run` request and flags). Code recoverable at
# f2b535acaf.


def _xl_tweedie_link(fields: PythonObject) raises -> Int:
    """TweedieRegressor._link_code."""
    var nk = x_linear_keys()
    var p = _float(py_item(fields, nk[].k_power))
    if p < 0 or (p > 0 and p < 1):
        raise Error("mojolearn TweedieRegressor: power=" + _str(PythonObject(p)) + " is not implemented (power 0 or >= 1)")
    var link = py_item(fields, nk[].k_link)
    if _eq(link, PythonObject("auto")):
        return 0 if p == 0 else 1
    if _eq(link, PythonObject("identity")):
        if p != 0:
            raise Error("mojolearn TweedieRegressor: the identity link is implemented for power=0 only")
        return 0
    if _eq(link, PythonObject("log")):
        return 1
    raise Error("mojolearn TweedieRegressor: link must be 'auto', 'identity' or 'log'")


# TOMBSTONE (lane typed-core-L1, wave 4c, 2026-12-04): `xl_fit_glm_unpack` is
# deleted: PoissonRegressor / GammaRegressor / TweedieRegressor fit through the
# XLinear member (providers/python/member_xlinear_boundary_door.mojo
# `xl_glm_public_fit`, same refusals in the same order, same request words in
# core/xlinear_member.mojo `_fit`). Code recoverable at f2b535acaf.


# TOMBSTONE (lane typed-core-L1, wave 4d, 2026-12-04): `xl_fit_bayes_unpack` and
# `xl_fit_ard_unpack` are deleted: BayesianRidge / ARDRegression fit through the
# XLinear member (providers/python/member_xlinear_boundary_door.mojo
# `xl_bayes_public_fit` / `xl_ard_public_fit`, same refusals in the same order,
# same ALGO_BAYES / ALGO_ARD request words in core/xlinear_member.mojo `_plain_fit`).
# Code recoverable at 419a8874a2.


# TOMBSTONE (lane typed-core-L1, wave 4c, 2026-12-04): `xl_fit_lars_unpack` is
# deleted: Lars / LassoLars fit through the XLinear member
# (providers/python/member_xlinear_boundary_door.mojo `xl_lars_public_fit`, same
# refusals in the same order, same request words in core/xlinear_member.mojo
# `_plain_fit`). Code recoverable at f2b535acaf.


# TOMBSTONE (lane typed-core-L1, wave 4c, 2026-12-04): `xl_fit_quantile_unpack`
# is deleted: QuantileRegressor fits through the XLinear member
# (providers/python/member_xlinear_boundary_door.mojo `xl_quantile_public_fit`,
# same refusals in the same order, same request words in core/xlinear_member.mojo
# `_plain_fit`). Code recoverable at f2b535acaf.
