# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# SHIPS: compiled into the CPU column (the linalg host table's triangular solve, the Cholesky estimator's host solve).
"""THE TRIANGULAR SOLVE ON THE HOST (lane w530-t6, 2026-12-20): the one host driver of every dense triangular
substitution with many right-hand sides on the CPU column. `linalg.solve_triangular` (all four of SciPy's
lower / trans combinations, `unit_diagonal`), `linalg.cho_solve` and the `Cholesky` estimator's solve
(cholesky/host/chol_oracle.mojo `chol_host_solve`) call it; its arithmetic is cholesky/trsm_cell.mojo, the cell the
device kernels (cholesky/checks/trsm.mojo) call, in the device kernels' order, so the CPU column's words are the GPU
columns' words.

THE OPERAND. The triangular matrix T of the system T X = B is read in place through two strides: T[i, k] =
a[i * rs + k * cs]. A row-major lower L is (rs = n, cs = 1); its transpose L^T, which `Cholesky.solve`'s back solve
reads, is (rs = 1, cs = n): no transposed copy is ever made, on any combination.

THE ORDER (cholesky/trsm_cell.mojo): forward (T lower) rows ascending, back (T upper) rows descending, the inner sum
over the solved rows k ASCENDING in both; a unit diagonal skips the division (x_i = t, the device's division by an
exact 1.0, which returns t).

PARALLEL. Right-hand-side columns are independent (a column never reads another), so the columns are split across the
host's cores in groups of TRSM_HOST_W (`host_parallelize`; the task count from the work, so a small solve stays on the
calling thread), and inside a task TRSM_HOST_W columns ride one register (`trsm_term_lanes`: each lane is one column's
scalar step, statement for statement). Neither the split nor the lanes move a bit. A single right-hand side is one
dependent chain per row: serial by nature (each row needs every earlier row's answer).

Care: called once per solve; nothing allocated (the solve is in place over the caller's B).
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.host_simd_identical import ftz_v
from checks.numerics import ftz
from cholesky.trsm_cell import trsm_term, trsm_pivot, trsm_term_lanes, trsm_pivot_lanes

#: Right-hand sides per register (one lane each).
comptime TRSM_HOST_W = 8
#: Registers a task solves side by side, so a block's rows of B stay in cache while k walks.
comptime TRSM_HOST_TB = 8

comptime TrsmPtr = MutPointer[Float32, MutUntrackedOrigin]


@always_inline
def _trsm_cols[unit: Bool](a: TrsmPtr, rs: Int, cs: Int, b: TrsmPtr, n: Int, nrhs: Int, forward: Bool, c0: Int,
                           c1: Int):
    """Columns [c0, c1) of B (n x nrhs, row-major) overwritten by T^-1 B: whole TRSM_HOST_W groups in registers,
    the rest one column at a time (the same statements)."""
    comptime W = TRSM_HOST_W
    var whole_end = c0 + ((c1 - c0) // W) * W
    var jb = c0
    while jb < whole_end:
        var nv = min(TRSM_HOST_TB, (whole_end - jb) // W)
        for ii in range(n):
            var i = ii if forward else n - 1 - ii
            var d = a.unsafe_load(i * rs + i * cs)
            for v in range(nv):
                var col = jb + v * W
                var t = ftz_v[W](b.unsafe_load[width=W](i * nrhs + col))
                if forward:
                    for k in range(i):
                        t = trsm_term_lanes[W](a.unsafe_load(i * rs + k * cs), b.unsafe_load[width=W](k * nrhs + col), t)
                else:
                    for k in range(i + 1, n):
                        t = trsm_term_lanes[W](a.unsafe_load(i * rs + k * cs), b.unsafe_load[width=W](k * nrhs + col), t)
                comptime if unit:
                    b.unsafe_store(i * nrhs + col, t)
                else:
                    b.unsafe_store(i * nrhs + col, trsm_pivot_lanes[W](t, d))
        jb += nv * W
    for j in range(whole_end, c1):
        for ii in range(n):
            var i = ii if forward else n - 1 - ii
            var t = ftz(b.unsafe_load(i * nrhs + j))
            if forward:
                for k in range(i):
                    t = trsm_term(a.unsafe_load(i * rs + k * cs), b.unsafe_load(k * nrhs + j), t)
            else:
                for k in range(i + 1, n):
                    t = trsm_term(a.unsafe_load(i * rs + k * cs), b.unsafe_load(k * nrhs + j), t)
            comptime if unit:
                b.unsafe_store(i * nrhs + j, t)
            else:
                b.unsafe_store(i * nrhs + j, trsm_pivot(t, a.unsafe_load(i * rs + i * cs)))


def trsm_host[unit: Bool = False](a: TrsmPtr, rs: Int, cs: Int, b: TrsmPtr, n: Int, nrhs: Int, forward: Bool):
    """T X = B in place over B (n x nrhs, row-major), T[i, k] = a[i * rs + k * cs] triangular: lower (`forward`) or
    upper; `unit`: T's diagonal is taken as 1 and never read. The columns split across the host's cores."""
    if n <= 0 or nrhs <= 0:
        return
    comptime W = TRSM_HOST_W
    var groups = (nrhs + W - 1) // W
    var tasks = host_predict_task_count_work(groups, n * n * nrhs)
    var chunk = host_predict_chunk(groups, tasks)

    def _part(t: Int) {imm a, imm rs, imm cs, imm b, imm n, imm nrhs, imm forward, imm chunk}:
        var c0 = t * chunk * W
        var c1 = min((t + 1) * chunk * W, nrhs)
        if c0 < c1:
            _trsm_cols[unit](a, rs, cs, b, n, nrhs, forward, c0, c1)

    if tasks <= 1:
        _part(0)
    else:
        host_parallelize(_part, tasks)


def solve_triangular_host_run(a_address: Int, b_address: Int, x_address: Int, n: Int, nrhs: Int, lower: Bool,
                              trans: Bool, unit: Bool) raises:
    """`linalg.solve_triangular` on the CPU column (the linalg host table's LIN_OP_TRSM): X (the caller's n x nrhs
    float32 output) := T^-1 B with T = a (trans False) or a^T (trans True), a's `lower` triangle (else its upper)
    read in place, B copied into X once and solved there. T is lower when (lower and not trans) or (not lower and
    trans): the forward substitution; else the back substitution. Refusals are the entry's, before this."""
    var a = TrsmPtr(unsafe_from_address=a_address)
    var x = TrsmPtr(unsafe_from_address=x_address)
    var src = TrsmPtr(unsafe_from_address=b_address)
    var count = n * nrhs

    var tasks = host_predict_task_count_work(n, count)
    var chunk = host_predict_chunk(n, tasks)

    def _copy(t: Int) {imm src, imm x, imm nrhs, imm n, imm chunk}:
        var lo = t * chunk
        var hi = min(lo + chunk, n)
        for i in range(lo * nrhs, hi * nrhs):  # parallel: this task's rows of B
            x.unsafe_store(i, src.unsafe_load(i))

    if tasks <= 1:
        _copy(0)
    else:
        host_parallelize(_copy, tasks)
    var forward = lower != trans
    # T[i, k] = a[i, k] (rs n, cs 1), or a^T: a[k, i] (rs 1, cs n)
    var rs = 1 if trans else n
    var cs = n if trans else 1
    if unit:
        trsm_host[True](a, rs, cs, x, n, nrhs, forward)
    else:
        trsm_host[False](a, rs, cs, x, n, nrhs, forward)
