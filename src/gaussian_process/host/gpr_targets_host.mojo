# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# SHIPS: compiled into a CPU host binding (bindings/mojolearn/host_surface.py names which); product, not only a check.
"""The host column of gaussian_process/gpr_targets.mojo (lane w708a): the same items (gpr_target_items.mojo), whole
blocks of them per host task; each word is one item's, so the split sets no bit. `scales`: the address of 2 T float32
words, the targets' standard deviations, then their means."""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from gaussian_process.gp_grad_items import gp_grad_blocks
from gaussian_process.gpc_items import gpc_fold_blocks
from gaussian_process.gpr_target_items import (
    gpr_targets_draw_item, gpr_targets_grad_part_item, gpr_targets_shift_item, gpr_targets_spread_item,
    gpr_targets_ydot_fin, gpr_targets_ydot_part_item,
)

comptime _P = MutPointer[Float32, MutAnyOrigin]


@always_inline
def _at(values: List[Float32]) -> _P:
    return _P(unsafe_from_address=Int(values.unsafe_ptr()))


def gpr_host_targets_scales(address: Int) raises -> _P:
    if address == 0:
        raise Error("gpr: a model of several targets needs its scales")
    return _P(unsafe_from_address=address)


def gpr_host_targets_ydots(y: List[Float32], dual: List[Float32], n: Int, targets: Int) -> List[Float32]:
    """y_t . alpha_t of every target."""
    var nb = gpc_fold_blocks(n)
    var parts = List[Float32](length=max(nb * targets, 1), fill=Float32(0.0))
    var values = List[Float32](length=targets, fill=Float32(0.0))
    var yp = _at(y)
    var ap = _at(dual)
    var pp = _at(parts)
    var count = nb * targets
    var tasks = host_predict_task_count_work(count, 2 * n * targets)  # one product a row and target
    var chunk = host_predict_chunk(count, tasks)

    def _parts(task: Int) {imm yp, imm ap, imm pp, imm n, imm nb, imm targets, imm count, imm chunk}:
        for k in range(task * chunk, min(task * chunk + chunk, count)):
            gpr_targets_ydot_part_item(k, yp, ap, n, nb, targets, pp)

    if tasks == 1:
        _parts(0)
    else:
        host_parallelize(_parts, tasks)
    for t in range(targets):  # small-loop(one word a target)
        values[t] = gpr_targets_ydot_fin(t, pp, nb)
    _ = parts^
    _ = len(y)
    _ = len(dual)
    return values^


def gpr_host_targets_grad_parts(dual: _P, kinv: _P, dk: _P, n: Int, free: Int, targets: Int, part: _P):
    """The gradient's row partials over every target, free x gp_grad_blocks(n) words of `part`."""
    var nb = gp_grad_blocks(n)
    var count = nb * free
    var tasks = host_predict_task_count_work(count, free * n * n * (2 * targets + 4))  # a cell: T products and two
    var chunk = host_predict_chunk(count, tasks)

    def _parts(task: Int) {imm dual, imm kinv, imm dk, imm n, imm nb, imm targets, imm part, imm count, imm chunk}:
        for k in range(task * chunk, min(task * chunk + chunk, count)):
            gpr_targets_grad_part_item(k, dual, kinv, dk, n, nb, targets, part)

    if tasks == 1:
        _parts(0)
    else:
        host_parallelize(_parts, tasks)


def gpr_host_targets_shift(values: List[Float32], dst: Int, scales: Int, rows: Int, targets: Int) raises:
    """The rows x T normalized means at their targets' scales, into the float32 words at `dst`."""
    var sp = gpr_host_targets_scales(scales)
    var vp = _at(values)
    var out_p = _P(unsafe_from_address=dst)
    var tasks = host_predict_task_count_work(rows, 4 * rows * targets)
    var chunk = host_predict_chunk(rows, tasks)

    def _rows(task: Int) {imm sp, imm vp, imm out_p, imm rows, imm targets, imm chunk}:
        for c in range(task * chunk * targets, min(task * chunk + chunk, rows) * targets):
            out_p.unsafe_store(c, vp.unsafe_load(c))
            gpr_targets_shift_item(c, out_p, sp, targets)

    if tasks == 1:
        _rows(0)
    else:
        host_parallelize(_rows, tasks)
    _ = len(values)


def gpr_host_targets_spread(values: List[Float32], dst: Int, scales: Int, cells: Int, targets: Int, mode: Int) raises:
    """`cells` normalized variances or covariances -> cells x T words at `dst`."""
    var sp = gpr_host_targets_scales(scales)
    var vp = _at(values)
    var out_p = _P(unsafe_from_address=dst)
    var tasks = host_predict_task_count_work(cells, 4 * cells * targets)
    var chunk = host_predict_chunk(cells, tasks)

    def _cells(task: Int) {imm sp, imm vp, imm out_p, imm cells, imm targets, imm mode, imm chunk}:
        for c in range(task * chunk * targets, min(task * chunk + chunk, cells) * targets):
            gpr_targets_spread_item(c, vp, out_p, sp, targets, mode)

    if tasks == 1:
        _cells(0)
    else:
        host_parallelize(_cells, tasks)
    _ = len(values)


def gpr_host_targets_draws(
    mean: List[Float32], lz: List[Float32], scales: Int, rows: Int, targets: Int, samples: Int
) raises -> List[Float32]:
    """rows x T x samples draws from the normalized means (rows x T) and L_C Z (rows x (T samples))."""
    var sp = gpr_host_targets_scales(scales)
    var width = targets * samples
    var draws = List[Float32](unsafe_uninit_length=rows * width)  # every word written below
    var mp = _at(mean)
    var zp = _at(lz)
    var out_p = _at(draws)
    var tasks = host_predict_task_count_work(rows, 8 * rows * width)
    var chunk = host_predict_chunk(rows, tasks)

    def _rows(task: Int) {imm sp, imm mp, imm zp, imm out_p, imm rows, imm targets, imm samples, imm width, imm chunk}:
        for c in range(task * chunk * width, min(task * chunk + chunk, rows) * width):
            gpr_targets_draw_item(c, mp, zp, out_p, sp, targets, samples)

    if tasks == 1:
        _rows(0)
    else:
        host_parallelize(_rows, tasks)
    _ = len(mean)
    _ = len(lz)
    return draws^
