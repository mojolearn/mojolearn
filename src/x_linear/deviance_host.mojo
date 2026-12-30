# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""XL_OP_DEVIANCE on the CPU column: the bodies of x_linear/deviance.mojo, the leaves split across the host's workers (each
leaf its own fixed chain) and folded by the same tree as the device kernels' (x_linear/deviance_device.mojo): the same
eight words."""
from core.d64_words import D64, dw
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from x_decomp.ops import FP
from x_linear.deviance import (
    deviance_family, deviance_floor, deviance_leaf, deviance_mean_leaf, DEV_SQUARE, DEV_POISSON, DEV_GAMMA, DEV_POWER,
)
from x_linear.dispatch import decision_one, LINK_IDENTITY
from x_metrics.tail import ld64, st64
from x_metrics.wsum import wsum_blocks, wsum_fold_at, wsum_fold_units


def _fold(slots: FP, nb: Int):
    var stride = 1
    while stride < nb:  # driver-loop: over the levels of the leaves' tree fold (n / 256 additions in all)
        for t in range(wsum_fold_units(nb, stride)):  # small-loop(the level's slots)
            wsum_fold_at(t, slots, 0, stride, nb)
        stride *= 2


def _leaves[family: Int, log_link: Bool](eta: FP, y: FP, w: FP, weighted: Bool, n: Int, nb: Int, power: D64, means: FP,
                                         slots: FP):
    # a row's binary64 logarithms and exponentials: none, two, or four and a power's divisions
    var tasks = host_predict_task_count_work(nb, n * (16 if family == DEV_SQUARE else (256 if family == DEV_POWER else 128)))
    var chunk = host_predict_chunk(nb, tasks)

    def task(worker: Int) {imm chunk, imm nb, imm eta, imm y, imm w, imm weighted, imm n, imm power, imm means, imm slots}:
        for b in range(worker * chunk, min(nb, (worker + 1) * chunk)):  # this worker's leaves
            deviance_leaf[family, log_link](b, eta, y, w, weighted, n, power, means, slots)

    host_parallelize(task, tasks)


def _family[family: Int](log_link: Bool, eta: FP, y: FP, w: FP, weighted: Bool, n: Int, nb: Int, power: D64, means: FP,
                         slots: FP):
    if log_link:
        _leaves[family, True](eta, y, w, weighted, n, nb, power, means, slots)
    else:
        _leaves[family, False](eta, y, w, weighted, n, nb, power, means, slots)


def deviance_host(x: FP, wb: FP, y: FP, weights: Int, n: Int, d: Int, log_link: Bool, power: Float64, sums: FP):
    """The linear predictor of the rows (`decision_one`, identity link), the null model's mean, the two deviances: the
    four float64 sums into `sums` (eight words). `weights` the float32 row weights' address (0: none). n >= 1."""
    var nb = wsum_blocks(n)
    var weighted = weights != 0
    var w = FP(unsafe_from_address=weights if weighted else Int(y))  # read only where `weighted`
    # the n predictor words, then each stage's leaves
    var block = List[Float32](length=n + 8 * nb, fill=Float32(0))
    var eta = FP(unsafe_from_address=Int(block.unsafe_ptr()))
    var means = eta.unsafe_offset(n)
    var slots = means.unsafe_offset(4 * nb)
    var tasks = host_predict_task_count_work(n, 2 * n * max(d, 1))
    var chunk = host_predict_chunk(n, tasks)

    def rows(worker: Int) {imm chunk, imm n, imm x, imm wb, imm d, imm eta}:
        for i in range(worker * chunk, min(n, (worker + 1) * chunk)):  # this worker's rows
            eta.unsafe_store(i, decision_one(x, i, d, wb, 0, LINK_IDENTITY))

    host_parallelize(rows, tasks)
    var floor = deviance_floor(power)
    var sum_tasks = host_predict_task_count_work(nb, 8 * n)
    var sum_chunk = host_predict_chunk(nb, sum_tasks)

    def centre(worker: Int) {imm sum_chunk, imm nb, imm y, imm w, imm weighted, imm floor, imm n, imm means}:
        for b in range(worker * sum_chunk, min(nb, (worker + 1) * sum_chunk)):  # this worker's leaves
            deviance_mean_leaf(b, y, w, weighted, floor, n, means)

    host_parallelize(centre, sum_tasks)
    _fold(means, nb)
    var word = dw(power)
    var family = deviance_family(power)
    if family == DEV_SQUARE:
        _family[DEV_SQUARE](log_link, eta, y, w, weighted, n, nb, word, means, slots)
    elif family == DEV_POISSON:
        _family[DEV_POISSON](log_link, eta, y, w, weighted, n, nb, word, means, slots)
    elif family == DEV_GAMMA:
        _family[DEV_GAMMA](log_link, eta, y, w, weighted, n, nb, word, means, slots)
    else:
        _family[DEV_POWER](log_link, eta, y, w, weighted, n, nb, word, means, slots)
    _fold(slots, nb)
    st64(sums, 0, ld64(means, 0))
    st64(sums, 2, ld64(means, 2))
    st64(sums, 4, ld64(slots, 0))
    st64(sums, 6, ld64(slots, 2))
    _ = len(block)  # read and written through its address above
