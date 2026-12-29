# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The conformal estimator wrappers' admission comparisons on typed words (lane L9m, wave 6): the two loops over
values that bindings/conformal_estimator_door.mojo ran in its UNPACK besides driving the wrapped estimator, MOVED
UNCHANGED here (the same loops, the same comparisons); the door calls them at the same points and raises the same
words. Every conformal computation of the wrappers (scores, quantiles, intervals, sets, folds, aggregation, the row
gathers and label codes) already runs in the typed requests of conformal/run.mojo and conformal/common.mojo /
conformal/cross.mojo. Python-free: addresses and counts only.

    conf_level_outside(levels, n)                  the first confidence level not strictly inside (0, 1), or -1
    conf_levels_changed(kept, n_kept, levels, n)   the confidence levels differ from the ones conformalize kept
    conf_classes_ascending(classes, k)             a classifier's classes_ are ascending and distinct
    conf_same(n, m, who, name, other)              two row counts that must agree
"""
from conformal.common import F64P


def conf_same(n: Int, m: Int, who: String, name: String, other: String) raises:
    """`name` has as many rows as `other`, or the refusal of the estimators and the functions alike."""
    if n != m:
        raise Error("ValueError: " + who + ": " + name + " has " + String(n) + " rows for " + String(m) + " in " + other)


def conf_level_outside(p: F64P, n: Int) -> Int:
    """The index of the first of the `n` confidence levels that is not strictly between 0 and 1 (NaN included), or
    -1. bindings/conformal_unpack.mojo `conf_levels`' check (MAPIE's rule)."""
    for l in range(n):  # small-loop(confidence levels: a handful)
        if not (p[unsafe_offset=l] > 0.0 and p[unsafe_offset=l] < 1.0):
            return l
    return -1


def conf_levels_changed(kept: F64P, n_kept: Int, levels: F64P, n: Int) -> Bool:
    """Whether the `n` confidence levels differ from the `n_kept` kept ones (count, then every value). The door's
    `same_levels` comparison."""
    var changed = n_kept != n
    if not changed:
        for l in range(n):  # small-loop(confidence levels)
            if kept[unsafe_offset=l] != levels[unsafe_offset=l]:
                changed = True
    return changed


def conf_classes_ascending(cp: F64P, k_classes: Int) -> Bool:
    """Whether the `k_classes` labels are strictly ascending (so distinct). The door's `class_codes_of` check."""
    for k in range(1, k_classes):  # small-loop(classes: a fitted classifier's few labels)
        if not (cp[unsafe_offset=k - 1] < cp[unsafe_offset=k]):
            return False
    return True
