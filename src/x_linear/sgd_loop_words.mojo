# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The SGD fit's result tail (SGDClassifier, SGDRegressor, Perceptron,
PassiveAggressiveClassifier / Regressor, SGDOneClassSVM and the SGD members
of a meta-estimator): the words after [coef (P*d) | intercept (P)].

lane alm-linear (ab-loop-mode, 2026-11-24): the fit reports its epoch loop
as `fit_loop_` (core/fit_loop_clock.mojo). The binding that runs the loop
(host column x_linear/sgd_host.mojo `sgd_fit`; device x_linear/device.mojo
`_sgd_mb_grid`, `_sgd_mb_ovr_grid`, `_sgd_ps_grid`) reads the clock twice
around the epoch loop and writes the loop's nanoseconds into two result
words, so the record crosses the descriptor call like every other fitted
word. The iterations are the n_iter word (epochs run, == `n_iter_`).

Tail layout, P problems of d weights:
  P*d + P      n_iter (epochs run, the largest over the problems)
  P*d + P + 1  status (0 ok, -1 non-finite)
  P*d + P + 2  loop nanoseconds >> 24
  P*d + P + 3  loop nanoseconds & (2^24 - 1)
Each nanosecond word is an integer below 2^24, exact in float32 (a loop up to
2^48 ns, about three days, is exact; longer clamps). Measurement plumbing
only: no computed word changes."""

from x_decomp.ops import FP
from core.fit_loop_clock import FitLoop

#: words after [coef | intercept]: n_iter, status, the two loop-time words
comptime SGD_RESULT_TAIL = 4
comptime _SGD_LOOP_SPLIT = 1 << 24


def sgd_result_words(problems: Int, d: Int, history_epochs: Int = 0, average: Bool = False) -> Int:
    """The SGD fit's result length: [coef | intercept | the tail], then, only when the fit keeps its history
    (store_history, lane w530-t11: the request's int word SGD_IP_HISTORY with `history_epochs` = max_iter), the
    history block `sgd_history_words(problems, history_epochs)`, then, only for an averaged fit (lane w698, the
    request's SGD_IP_AVG), the average block [averaged coef (P x d) | averaged intercept (P) | started (P)] (`sgd_avg_word`;
    started 1 when problem c's sample count reached the average's start, else 0 and its average words are the start's):
    [coef | intercept] stay the last iterate, the words every route already writes."""
    var base = problems * d + problems + SGD_RESULT_TAIL
    var hist = sgd_history_words(problems, history_epochs) if history_epochs > 0 else 0
    return base + hist + (problems * d + 2 * problems if average else 0)


def sgd_avg_word(problems: Int, d: Int, history_epochs: Int) -> Int:
    """The index of the average block (lane w698): after the tail and the history block (`history_epochs` 0: none)."""
    var hist = sgd_history_words(problems, history_epochs) if history_epochs > 0 else 0
    return problems * d + problems + SGD_RESULT_TAIL + hist


# THE FIT HISTORY'S WORDS (lane w530-t11, store_history; core/member_history.mojo): after the tail, one block per
# problem of 1 + max_iter words: [the epochs recorded, then each recorded epoch's mean objective, the value the
# epoch's stopping test compared]. Written by the epoch end of every route (host x_linear/sgd.mojo `sgd_one` /
# `sgd_mb_one`, device x_linear/sgd_end.mojo `sgd_mb_end_kernel` / `sgd_ps_end_kernel`) only when that test runs
# (tol not None), kept on the device and read with the result words in their one copy home: no read per epoch.
def sgd_history_words(problems: Int, epochs: Int) -> Int:
    """The history block's length: P blocks of [count | epochs values]."""
    return problems * (1 + max(epochs, 0))


def sgd_history_word(problems: Int, d: Int) -> Int:
    """The index of the history block (right after the tail)."""
    return problems * d + problems + SGD_RESULT_TAIL


def sgd_n_iter_word(problems: Int, d: Int) -> Int:
    """The index of the n_iter word (the status word follows it)."""
    return problems * d + problems


def sgd_loop_store(res: FP, problems: Int, d: Int, loop: FitLoop):
    """Write the loop's nanoseconds into the tail's two time words. Called
    once per fit after the loop's clock stopped (and, on the device, after
    the result's readback, which would otherwise overwrite them)."""
    var at = sgd_n_iter_word(problems, d) + 2
    var ns = max(loop.loop_ns, 0)
    var hi = min(ns >> 24, _SGD_LOOP_SPLIT - 1)
    res.unsafe_store(at, Float32(hi))
    res.unsafe_store(at + 1, Float32(ns & (_SGD_LOOP_SPLIT - 1)))


def sgd_fit_loop(res: FP, problems: Int, d: Int) -> FitLoop:
    """The fit's loop record from its result words: the epochs run (the
    n_iter word) and the loop's nanoseconds."""
    var it = sgd_n_iter_word(problems, d)
    var ns = Int(res.unsafe_load(it + 2)) * _SGD_LOOP_SPLIT + Int(res.unsafe_load(it + 3))
    return FitLoop(Int(res.unsafe_load(it)), ns, True)
