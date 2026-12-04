# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN of the accelerated failure time fitters' words (lane typed-core-L2, 2026-12-04; docs/plans/TYPED_CORE.md):
the decisions the door (bindings/survx_aft_door.mojo) made on the model kind, on typed values only.

    aft_kind_check       the kind code UNPACK read, refused outside AFT_WEIBULL .. AFT_LOGLOGISTIC
    aft_who              the fitter's name in refusals
    aft_location_name    lifelines' name of the location parameter group
    aft_ancillary_name   lifelines' name of the ancillary parameter group

No Python object.
"""
from survx.aft import AFT_WEIBULL, AFT_EXPONENTIAL, AFT_LOGNORMAL, AFT_LOGLOGISTIC


def aft_kind_check(kind: Int) raises -> Int:
    if kind < AFT_WEIBULL or kind > AFT_LOGLOGISTIC:
        raise Error("RuntimeError: unknown accelerated failure time model " + String(kind))
    return kind


def aft_who(kind: Int) -> String:
    if kind == AFT_WEIBULL:
        return "WeibullAFTFitter"
    if kind == AFT_EXPONENTIAL:
        return "ExponentialAFTFitter"
    if kind == AFT_LOGNORMAL:
        return "LogNormalAFTFitter"
    return "LogLogisticAFTFitter"


def aft_location_name(kind: Int) -> String:
    """lifelines' name of the location parameter group."""
    if kind == AFT_LOGNORMAL:
        return "mu_"
    if kind == AFT_LOGLOGISTIC:
        return "alpha_"
    return "lambda_"


def aft_ancillary_name(kind: Int) -> String:
    if kind == AFT_LOGNORMAL:
        return "sigma_"
    if kind == AFT_LOGLOGISTIC:
        return "beta_"
    return "rho_"
