# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN of RandomSurvivalForest's settings (lane typed-core-L2, 2026-12-04; docs/plans/TYPED_CORE.md): the decisions
the door (bindings/survx_rsf_door.mojo) made while it read `max_features`, on typed values only.

    rsf_features_word        a `max_features` word -> RSF_FEATURES_SQRT / RSF_FEATURES_LOG2, refused in words
    rsf_features_fraction    None (RSF_FEATURES_ALL), 'sqrt' or 'log2' -> the builder's fraction: 'sqrt' the
                             correctly rounded root, 'log2' the pinned `portable_log2_64` (the forms of
                             bindings/forest_config_run.mojo `forest_features_fraction`)
    rsf_features_count       an int count -> its fraction, refused outside [1, d]
    rsf_features_real        a float fraction, refused outside (0, 1]

Every expression is the one the door had, so no value changes. No Python object.
"""
from std.math import sqrt
from checks.numerics import portable_log2_64

comptime RSF_WHO = "mojolearn.survx.RandomSurvivalForest"

comptime RSF_FEATURES_ALL = 0
comptime RSF_FEATURES_SQRT = 1
comptime RSF_FEATURES_LOG2 = 2


def rsf_features_word(s: String) raises -> Int:
    if s == "sqrt":
        return RSF_FEATURES_SQRT
    if s == "log2":
        return RSF_FEATURES_LOG2
    raise Error("ValueError: " + RSF_WHO + ": max_features must be 'sqrt', 'log2', None, an int or a float in "
                + "(0, 1], got '" + s + "'")


def rsf_features_fraction(form: Int, d: Int) -> Float64:
    if form == RSF_FEATURES_SQRT:
        return sqrt(Float64(d)) / Float64(d)
    if form == RSF_FEATURES_LOG2:
        return portable_log2_64(Float64(max(2, d))) / Float64(d)
    return 1.0


def rsf_features_count(k: Int, d: Int) raises -> Float64:
    if k < 1 or k > d:
        raise Error("ValueError: " + RSF_WHO + ": max_features=" + String(k) + " is outside [1, " + String(d) + "]")
    return Float64(k) / Float64(d)


def rsf_features_real(x: Float64) raises -> Float64:
    if not (x > Float64(0) and x <= Float64(1)):
        raise Error("ValueError: " + RSF_WHO + ": max_features must be in (0, 1] as a float, got " + String(x))
    return x
