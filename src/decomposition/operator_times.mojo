# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A LINEAR OPERATOR'S PRODUCT INSIDE A float64 RUN (lane w1188, 2026-12-30): expm_multiply and onenormest take a LinearOperator
in the place of A (decomposition/sparse_work_run.mojo `WkWords.times`). An operator's products are float32 (operators/), and the
run's words float64, so a product here is: the block to float32, a row a vector; the operator's launches; and
q = w[0] (A p - w[1] p) in float64 from the float32 A p. The first and the last are one launch each.

One body for both columns, the same words. Nothing here waits; the buffers live as long as the value. State: none."""
from checks.numerics import ftz
from core.d64_words import dfma, dfrom_f32, dmul, dneg, dto_f32
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from core.launch_words import launch_tid as _gid
from core.neural_context import process_ctx
from decomposition.sparse_matrix64 import sp_tasks
from decomposition.structured_cells import StPtr
from decomposition.structured_run import StWords
from decomposition.tridiag_fn_run import TD_CTX_SLOT
from operators.device import OperatorDevice
from operators.host_run import OperatorHost
from operators.steps import OperatorPlan
from operators.words import OperatorView
from usermodel.arith import UF32P, ufp

comptime _TPB = 256


@always_inline
def _cell[JOIN: Bool](u: Int, n: Int, width: Int, single: UF32P, p: StPtr, q: StPtr, w: StPtr):
    """JOIN False: word u of the vectors, element u mod n of vector u / n. JOIN True: word u of q, row u / width of column
    u mod width."""
    comptime if JOIN:
        var r = u // width
        var c = u - r * width
        var held = dfrom_f32(single.unsafe_load(c * n + r))
        q[unsafe_offset=u] = dmul(w[unsafe_offset=0], dfma(dneg(w[unsafe_offset=1]), p[unsafe_offset=u], held))
    else:
        var c = u // n
        single.unsafe_store(u, ftz(dto_f32(p[unsafe_offset=(u - c * n) * width + c])))


def operator_times_kernel[JOIN: Bool](single: UF32P, p: StPtr, q: StPtr, w: StPtr, n: Int64, width: Int64, total: Int64):
    var u = _gid()
    if u < Int(total):
        _cell[JOIN](u, Int(n), Int(width), single, p, q, w)


struct OperatorTimes[DEVICE: Bool](Movable):
    """The product of an n x n operator, or of its transpose, with blocks of `width` columns, a row of the block after another."""
    var n: Int
    var width: Int
    var device: List[OperatorDevice]  # one, on the device column
    var host: List[OperatorHost]  # one, on the host
    var given: StWords[DType.float32, Self.DEVICE]
    var made: StWords[DType.float32, Self.DEVICE]

    def __init__(out self, a: OperatorView, turned: Bool, width: Int, who: String) raises:
        """On the device it waits once: the operator's words may go after the call."""
        self.n = a.rows
        self.width = width
        self.device = List[OperatorDevice]()
        self.host = List[OperatorHost]()
        self.given = StWords[DType.float32, Self.DEVICE](a.rows * width, 0, False)
        self.made = StWords[DType.float32, Self.DEVICE](a.rows * width, 0, False)
        comptime if Self.DEVICE:
            self.device.append(OperatorDevice(process_ctx[TD_CTX_SLOT](), OperatorPlan(a, turned, width, who)))
        else:
            self.host.append(OperatorHost(OperatorPlan(a, turned, width, who)))

    def _words[JOIN: Bool](mut self, single: UF32P, p: StPtr, q: StPtr, w: StPtr) raises:
        var n = self.n
        var width = self.width
        var total = n * width
        comptime if Self.DEVICE:
            process_ctx[TD_CTX_SLOT]().enqueue_function[operator_times_kernel[JOIN]](
                single, p, q, w, Int64(n), Int64(width), Int64(total), grid_dim=((total + _TPB - 1) // _TPB, 1, 1),
                block_dim=(_TPB, 1, 1))
        else:
            var tasks = sp_tasks(total, total)
            var chunk = host_predict_chunk(total, tasks)

            def task(k: Int) {imm n, imm width, imm single, imm p, imm q, imm w, imm total, imm chunk}:
                for u in range(k * chunk, min((k + 1) * chunk, total)):  # parallel: this task's words
                    _cell[JOIN](u, n, width, single, p, q, w)

            host_parallelize(task, tasks, total)

    def times(mut self, p: StPtr, q: StPtr, w: StPtr) raises:
        """q = w[0] (A p - w[1] p)."""
        var given = ufp(Int(self.given.at()))
        var made = ufp(Int(self.made.at()))
        self._words[False](given, p, q, w)
        comptime if Self.DEVICE:
            self.device[0].apply(self.width, given, made)
        else:
            self.host[0].apply(self.width, given, made)
        self._words[True](made, p, q, w)
