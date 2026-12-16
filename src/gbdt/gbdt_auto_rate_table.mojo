# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CatBoost's automatic learning-rate coefficient rows, beside `gbdt_auto_rate` (gbdt/trees_gbdt_fit_run.mojo), which
turns one row into the rate.

Lane PYW (wave 6): moved unchanged from python/mojolearn/ensemble.py (`_GPU_AUTO_LEARNING_RATE`,
`_CPU_AUTO_LEARNING_RATE`, which the Python adapter held and handed to the fit door in its option tables), so the
coefficients a fit's result depends on live in the core and any adapter fits the same model. The same 80 literals,
copied as text and compared value by value with the old source; the lookup is the dict's: an exact key
(target text, use_best_model, boost_from_average), no row -> not found.

`TAutoLRParamsGuesser` (`libs/train_lib/options_helper.cpp:176-243`), the GPU rows (`:221-243`), keyed (target type,
use_best_model, boost_from_average) -> (DatasetSizeCoeff A, DatasetSizeConst B, IterCountCoeff C, IterCountConst D).
`GetTargetType` (`:179-192`) maps Logloss (and MultiLogloss / MultiCrossEntropy, absent here) to Logloss, MultiClass
to MultiClass, RMSE to RMSE and every other loss to Unknown, which has no row and keeps 0.03.

The CPU rows of the same table (`:196-219`) are not used to fit anything but the negative control: with
`MOJOLEARN_CATBOOST_DEFAULTS_SABOTAGE=1` AND `MOJOLEARN_HOST_ALLOW_SABOTAGE=1` the fit's automatic rate reads them
instead of the GPU learner's (`_sabotaged`, gbdt/trees_gbdt_fit_run.mojo); the tests check the formula against the
rate a CatBoost CPU install reports with their own copy of these rows (python/mojolearn/tests/
test_gbdt_catboost_defaults.py).

No Python import (tools/python_free_dirs.sh covers this directory). A row lookup is a handful of compares, once per
fit or per public call; nothing here runs in a loop over data.
"""


@fieldwise_init
struct GbdtAutoRateRow(Copyable, Movable):
    """One coefficient row (A, B, C, D) of the table, or `found` False where the table has no row for the key."""
    var found: Bool
    var a: Float64
    var b: Float64
    var c: Float64
    var d: Float64


def _row(a: Float64, b: Float64, c: Float64, d: Float64) -> GbdtAutoRateRow:
    return GbdtAutoRateRow(True, a, b, c, d)


def _no_row() -> GbdtAutoRateRow:
    return GbdtAutoRateRow(False, 0.0, 0.0, 0.0, 0.0)


def _key(target: String, use_best: Bool, bfa: Bool) -> Int:
    """The table key as one word: -1 for a target text with no rows (the dict held only these three texts)."""
    var t = -1
    if target == "Logloss":
        t = 0
    elif target == "MultiClass":
        t = 1
    elif target == "RMSE":
        t = 2
    if t < 0:
        return -1
    return t * 4 + (2 if use_best else 0) + (1 if bfa else 0)


def _gpu_row(k: Int) -> GbdtAutoRateRow:
    """The GPU rows (the old `_GPU_AUTO_LEARNING_RATE`), in the old order."""
    if k == _key("Logloss", True, True):
        return _row(0.04, -3.226, -0.488, 0.758)
    if k == _key("Logloss", False, True):
        return _row(0.427, -7.316, -0.907, 2.354)
    if k == _key("Logloss", True, False):
        return _row(-0.085, -2.055, -0.414, 0.427)
    if k == _key("Logloss", False, False):
        return _row(-0.055, -3.01, -0.896, 2.366)
    if k == _key("MultiClass", True, False):
        return _row(0.101, -2.95, -0.437, 1.136)
    if k == _key("MultiClass", False, False):
        return _row(0.204, -4.144, -0.833, 2.889)
    if k == _key("RMSE", True, True):
        return _row(0.108, -3.525, -0.285, 0.058)
    if k == _key("RMSE", False, True):
        return _row(0.131, -4.114, -0.597, 1.693)
    if k == _key("RMSE", True, False):
        return _row(0.051, -3.001, -0.449, 0.859)
    if k == _key("RMSE", False, False):
        return _row(0.047, -3.034, -0.591, 1.554)
    return _no_row()


def _cpu_row(k: Int) -> GbdtAutoRateRow:
    """The CPU rows (the old `_CPU_AUTO_LEARNING_RATE`), in the old order."""
    if k == _key("Logloss", True, True):
        return _row(0.246, -5.127, -0.451, 0.978)
    if k == _key("Logloss", False, True):
        return _row(0.408, -7.299, -0.928, 2.701)
    if k == _key("Logloss", True, False):
        return _row(0.247, -5.158, -0.435, 0.934)
    if k == _key("Logloss", False, False):
        return _row(0.427, -7.525, -0.917, 2.63)
    if k == _key("MultiClass", True, False):
        return _row(0.02, -2.364, -0.382, 0.924)
    if k == _key("MultiClass", False, False):
        return _row(0.051, -2.889, -0.845, 2.928)
    if k == _key("RMSE", True, True):
        return _row(0.157, -4.062, -0.61, 1.557)
    if k == _key("RMSE", False, True):
        return _row(0.158, -4.287, -0.813, 2.571)
    if k == _key("RMSE", True, False):
        return _row(0.189, -4.383, -0.623, 1.439)
    if k == _key("RMSE", False, False):
        return _row(0.178, -4.473, -0.76, 2.133)
    return _no_row()


def gbdt_auto_rate_row(cpu: Bool, target: String, use_best: Bool, bfa: Bool) -> GbdtAutoRateRow:
    """The row of the GPU table (`cpu` False) or the CPU table (`cpu` True) for (target, use_best_model,
    boost_from_average), as the dict lookup `table.get((target, use_best, bfa))` found it."""
    var k = _key(target, use_best, bfa)
    if k < 0:
        return _no_row()
    if cpu:
        return _cpu_row(k)
    return _gpu_row(k)
