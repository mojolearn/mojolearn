# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The host column of the Gaussian process kernels of gaussian_process/gp_leaf_cells.mojo (lane w737): the device
launches' cells (gaussian_process/checks/kernels.mojo `gp_leaf_kernel`, `gp_matern_nu_kernel`, `gp_pow_kernel`;
checks/kernel_gradient.mojo their gradients) over whole rows per core, one body for both columns.

Every function writes into storage its caller owns and keeps alive; whole output rows belong to one task."""
from checks.numerics import ftz, identical_mul
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from gaussian_process.gp_grad_items import gp_free_entries, gp_free_first
from core.matern_nu import gp_matern_nu_cell, gp_matern_nu_words
from gaussian_process.gp_leaf_cells import (
    GP_K_PAIRWISE, GP_LEAF_COUNT, gp_leaf_cell, gp_leaf_code, gp_leaf_grad_cell, gp_leaf_words,
    gp_matern_nu_grad, gp_pow_cell, gp_pow_grad_cell, gp_power_of,
)
from neighbors.impl.distance.detail.distance_cells import sqeuclidean_rows

comptime _P = MutPointer[Float32, MutAnyOrigin]


def _leaf_rows[CODE: Int, DIAG: Bool](dst: _P, x: _P, m: Int, y: _P, n: Int, d: Int, table: _P, degree: Float32):
    var words = gp_leaf_words[CODE](table)
    var power = gp_power_of(degree)
    # a cell: a fold over d features, then at most two transcendental functions of about 32 operations
    var tasks = host_predict_task_count_work(m, m * (1 if DIAG else n) * (2 * d + 64))
    var chunk = host_predict_chunk(m, tasks)

    def rows(task: Int) {imm dst, imm x, imm m, imm y, imm n, imm d, imm words, imm power, imm chunk}:
        for i in range(task * chunk, min(task * chunk + chunk, m)):
            comptime if DIAG:
                dst.unsafe_store(i, gp_leaf_cell[CODE](x, i, x, i, d, words, power))
            else:
                for j in range(n):
                    dst.unsafe_store(i * n + j, gp_leaf_cell[CODE](x, i, y, j, d, words, power))

    if tasks == 1:
        rows(0)
    else:
        host_parallelize(rows, tasks)


def _leaf_degree(kind: Int, table: _P) -> Float32:
    return table.unsafe_load(2) if kind == GP_K_PAIRWISE else Float32(0.0)


def gp_host_leaf_rows[DIAG: Bool = False](
    dst: _P, x: _P, m: Int, y: _P, n: Int, d: Int, kind: Int, param: Float32, table: _P
) raises:
    """`gp_leaf_launch`: a table leaf's m x n cells, or with DIAG the m cells k(x_i, x_i)."""
    var degree = _leaf_degree(kind, table)
    var code = gp_leaf_code(kind, param, gp_power_of(degree))
    comptime for c in range(GP_LEAF_COUNT):
        if code == c:
            _leaf_rows[c, DIAG](dst, x, m, y, n, d, table, degree)
            return
    raise Error("gp_kernel: a node of kind " + String(kind) + " has no leaf code " + String(code))


def _leaf_grad_rows[CODE: Int](
    g: _P, k: _P, x: _P, n: Int, d: Int, table: _P, degree: Float32, first: Int, count: Int
):
    var words = gp_leaf_words[CODE](table)
    var power = gp_power_of(degree)
    var less = gp_power_of(degree - Float32(1.0))
    var cells = n * n
    # a cell: the leaf's fold over d features, then at most three transcendental functions
    var tasks = host_predict_task_count_work(n, cells * (2 * d + 96))
    var chunk = host_predict_chunk(n, tasks)

    def rows(task: Int) {imm g, imm k, imm x, imm n, imm d, imm words, imm power, imm less, imm cells, imm first,
                         imm count, imm chunk}:
        for i in range(task * chunk, min(task * chunk + chunk, n)):
            for j in range(n):
                var at = i * n + j
                var pair = gp_leaf_grad_cell[CODE](x, i, x, j, d, words, power, less, ftz(k.unsafe_load(at)))
                for q in range(count):  # at most the leaf's two hyperparameters
                    g.unsafe_store(q * cells + at, pair[first + q])

    if tasks == 1:
        rows(0)
    else:
        host_parallelize(rows, tasks)


def gp_host_leaf_grad(
    g: _P, k: _P, x: _P, n: Int, d: Int, kind: Int, param: Float32, table: _P, ls_len: Int, flag: Int
) raises -> Int:
    """`gp_leaf_grad_launch`: the free hyperparameters' matrices from `g` on, the leaf's value at `k`; their count."""
    var count = gp_free_entries(kind, ls_len, flag)
    var degree = _leaf_degree(kind, table)
    var code = gp_leaf_code(kind, param, gp_power_of(degree))
    comptime for c in range(GP_LEAF_COUNT):
        if code == c:
            _leaf_grad_rows[c](g, k, x, n, d, table, degree, gp_free_first(flag), count)
            return count
    raise Error("gp_kernel_matrix_grad: a node of kind " + String(kind) + " has no leaf code " + String(code))


def gp_host_matern_nu_rows(dst: _P, xs: _P, m: Int, ys: _P, n: Int, d: Int, nu: Float32):
    """`gp_matern_nu_kernel` over rows already divided by the length scale."""
    var words = gp_matern_nu_words(nu)
    # a cell: a distance, a Bessel pair (a series or continued fraction of tens of terms), a root and an exponential
    var tasks = host_predict_task_count_work(m, m * n * (2 * d + 256))
    var chunk = host_predict_chunk(m, tasks)

    def rows(task: Int) {imm dst, imm xs, imm m, imm ys, imm n, imm d, imm words, imm chunk}:
        for i in range(task * chunk, min(task * chunk + chunk, m)):
            for j in range(n):
                dst.unsafe_store(i * n + j, gp_matern_nu_cell(ftz(sqeuclidean_rows(xs, i * d, ys, j * d, d)), words)[0])

    if tasks == 1:
        rows(0)
    else:
        host_parallelize(rows, tasks)


def gp_host_matern_nu_grad(g: _P, xs: _P, n: Int, d: Int, ls_len: Int, nu: Float32):
    """`gp_matern_nu_grad_kernel`'s length-scale gradients over the scaled rows, `ls_len` matrices from `g` on."""
    var words = gp_matern_nu_words(nu)
    var cells = n * n
    var tasks = host_predict_task_count_work(n, cells * (2 * d + 256 + 8 * ls_len))  # the cell above, one share a scale
    var chunk = host_predict_chunk(n, tasks)

    def rows(task: Int) {imm g, imm xs, imm n, imm d, imm ls_len, imm words, imm cells, imm chunk}:
        for i in range(task * chunk, min(task * chunk + chunk, n)):
            for j in range(n):
                var at = i * n + j
                var d2 = ftz(sqeuclidean_rows(xs, i * d, xs, j * d, d))
                var w = gp_matern_nu_cell(d2, words)[1]
                if ls_len == 1:
                    g.unsafe_store(at, w)
                    continue
                for f in range(d):
                    var diff = ftz(ftz(xs.unsafe_load(i * d + f)) - ftz(xs.unsafe_load(j * d + f)))
                    g.unsafe_store(f * cells + at, gp_matern_nu_grad(ftz(identical_mul(diff, diff)), d2, w))

    if tasks == 1:
        rows(0)
    else:
        host_parallelize(rows, tasks)


def _pow_rows[REAL: Bool](a: _P, rows: Int, width: Int, exponent: Float32):
    var power = gp_power_of(exponent)
    var tasks = host_predict_task_count_work(rows, rows * width * 32)  # a power: about one transcendental function
    var chunk = host_predict_chunk(rows, tasks)

    def body(task: Int) {imm a, imm rows, imm width, imm power, imm chunk}:
        for c in range(task * chunk * width, min(task * chunk + chunk, rows) * width):
            a.unsafe_store(c, gp_pow_cell[REAL](ftz(a.unsafe_load(c)), power))

    if tasks == 1:
        body(0)
    else:
        host_parallelize(body, tasks)


def gp_host_pow(a: _P, rows: Int, width: Int, exponent: Float32):
    """`gp_pow_launch`: `rows` x `width` values raised in place."""
    if gp_power_of(exponent).degree < 0:
        _pow_rows[True](a, rows, width, exponent)
    else:
        _pow_rows[False](a, rows, width, exponent)


def _pow_grad_rows[REAL: Bool](g: _P, k: _P, n: Int, count: Int, exponent: Float32):
    var less = gp_power_of(exponent - Float32(1.0))
    var cells = n * n
    var tasks = host_predict_task_count_work(n, count * cells * 32)  # one power a cell and hyperparameter
    var chunk = host_predict_chunk(n, tasks)

    def body(task: Int) {imm g, imm k, imm n, imm count, imm exponent, imm less, imm cells, imm chunk}:
        for q in range(count):  # the operand's free hyperparameters
            for c in range(task * chunk * n, min(task * chunk + chunk, n) * n):
                var at = q * cells + c
                g.unsafe_store(at, gp_pow_grad_cell[REAL](g.unsafe_load(at), k.unsafe_load(c), exponent, less))

    if tasks == 1:
        body(0)
    else:
        host_parallelize(body, tasks)


def gp_host_pow_grad(g: _P, k: _P, n: Int, count: Int, exponent: Float32):
    """`gp_pow_grad_launch`: the operand's `count` gradient matrices from `g` on, its value (not yet raised) at `k`."""
    if gp_power_of(exponent - Float32(1.0)).degree < 0:
        _pow_grad_rows[True](g, k, n, count, exponent)
    else:
        _pow_grad_rows[False](g, k, n, count, exponent)
