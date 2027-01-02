# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""AN OPERATOR'S PRODUCT ON THE HOST'S CORES (lane w1188, 2026-12-30): `OperatorHost`, operators/device.mojo's twin. Every
step is one split of its units (an element of a vector, a row, an element of a program's stage) over the cores, a task a
contiguous run of them, its work the step's own count of operations; the cells are operators/cells.mojo's and
spectral/spmv_order.mojo's, so the words are the device's. The leaves are read where the operator, or its plan, holds them. W as the
device's. State: none."""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from operators.cells import operator_formed, operator_join, operator_move, operator_program_cell
from operators.steps import OperatorColumn, OperatorPlan, OpPtr, OpStep, op_at, operator_run
from spectral.spmv_order import spmv_row
from usermodel.arith import UF32P, ufp

comptime _I32P = MutPointer[Int32, MutAnyOrigin]
#: the runner of an operator of float32 numbers
comptime OperatorHost = OperatorHostOf[DType.float32]


struct OperatorHostOf[WORD: DType](OperatorColumn, Movable):
    comptime W = Self.WORD

    var plan: OperatorPlan
    var words: List[Scalar[Self.WORD]]

    def __init__(out self, var plan: OperatorPlan) raises:
        if plan.wide != (Self.WORD == DType.uint64):
            raise Error("RuntimeError: mojolearn core: a linear operator's product in another dtype than its numbers'")
        self.words = List[Scalar[Self.WORD]](length=max(plan.words, 1), fill=Scalar[Self.WORD](0))
        var w = op_at[Self.WORD](Int(self.words.unsafe_ptr()))
        for i in range(len(plan.loads)):  # driver-loop: over the programs with arguments
            var g = plan.loads[i]
            var args = op_at[Self.WORD](g.address)
            var total = g.vectors * plan.most
            var d = w.unsafe_offset(g.at)
            var count = g.count
            var step = g.step

            def load(b: Int) {imm args, imm d, imm count, imm step}:
                for e in range(count):  # small-loop(args' numbers)
                    d.unsafe_store(b * step + e, args.unsafe_load(e))

            host_parallelize(load, total, total * count)
        self.plan = plan^

    def apply(mut self, k: Int, source: OpPtr[Self.W], answer: OpPtr[Self.W]) raises:
        """The k rows at `answer` are the operator times the k rows at `source`."""
        var steps = List[OpStep]()
        swap(steps, self.plan.steps)
        try:
            if self.plan.formed:  # (once a product, not a step)
                operator_run[True](self, steps, k, source, answer)
            else:
                operator_run[False](self, steps, k, source, answer)
        finally:
            swap(steps, self.plan.steps)

    def own(mut self, at: Int) -> OpPtr[Self.W]:
        return op_at[Self.WORD](Int(self.words.unsafe_ptr())).unsafe_offset(at)

    def move[KIND: Int](mut self, g: OpStep, k: Int, s: OpPtr[Self.W], d: OpPtr[Self.W]) raises:
        var total = g.vectors * k * g.count
        var v = op_at[Self.WORD](self.plan.leaves[g.leaf].values) if g.leaf >= 0 else s
        var count = g.count
        var alpha = g.factor[Self.WORD]()
        var first = g.first
        var many = g.many
        var d_step = g.dst.step
        var s_step = g.src.step
        var tasks = max(host_predict_task_count_work(total, total), 1)
        var chunk = host_predict_chunk(total, tasks)

        def part(t: Int) {imm s, imm d, imm v, imm count, imm alpha, imm first, imm many, imm d_step, imm s_step, imm total,
                          imm chunk}:
            var at = t * chunk
            var end = min(at + chunk, total)
            while at < end:  # this task's vectors
                var b = at // count
                var stop = min(end, (b + 1) * count)
                var to = d.unsafe_offset(b * d_step)
                var from_ = s.unsafe_offset(b * s_step)
                for i in range(at - b * count, stop - b * count):  # native data loop (this vector's elements)
                    operator_move[KIND](to, from_, v, alpha, first, many, i)
                at = stop

        host_parallelize(part, tasks)

    def matrix(mut self, g: OpStep, k: Int, s: OpPtr[Self.W], d: OpPtr[Self.W]) raises:
        var f = self.plan.leaves[g.leaf]
        var offsets = _I32P(unsafe_from_address=f.offsets)
        var columns = _I32P(unsafe_from_address=f.columns)
        var values = op_at[Self.WORD](f.values)
        var rows = g.count
        var total = g.vectors * k * rows
        var d_step = g.dst.step
        var s_step = g.src.step
        var tasks = max(host_predict_task_count_work(total, g.vectors * k * (f.entries + rows)), 1)
        var chunk = host_predict_chunk(total, tasks)

        def part(t: Int) {imm offsets, imm columns, imm values, imm s, imm d, imm rows, imm d_step, imm s_step, imm total,
                          imm chunk}:
            for u in range(t * chunk, min(t * chunk + chunk, total)):  # native data loop (this task's rows)
                var b = u // rows
                var r = u - b * rows
                d.unsafe_store(b * d_step + r, spmv_row(offsets, columns, values, s.unsafe_offset(b * s_step), r))

        host_parallelize(part, tasks)

    def join[KIND: Int](mut self, g: OpStep, k: Int, s: OpPtr[Self.W], o: OpPtr[Self.W], d: OpPtr[Self.W]) raises:
        comptime if Self.WORD == DType.float32:  # (operators/steps.mojo `OperatorColumn.join`)
            self._joined[KIND](g, k, rebind[UF32P](s), rebind[UF32P](o), rebind[UF32P](d))

    def _joined[KIND: Int](self, g: OpStep, k: Int, s: UF32P, o: UF32P, d: UF32P) raises:
        var f = self.plan.leaves[g.leaf]
        var offsets = _I32P(unsafe_from_address=f.offsets)
        var columns = _I32P(unsafe_from_address=f.columns)
        var values = ufp(f.values)
        var w = ufp(self.plan.leaves[g.beside].values) if g.beside >= 0 else o
        var alpha = g.alpha
        var rows = g.count
        var total = g.vectors * k * rows
        var s_step = g.src.step
        var o_step = g.other.step
        var d_step = g.dst.step
        var tasks = max(host_predict_task_count_work(total, g.vectors * k * (f.entries + 4 * rows)), 1)
        var chunk = host_predict_chunk(total, tasks)

        def part(t: Int) {imm offsets, imm columns, imm values, imm w, imm s, imm o, imm d, imm alpha, imm rows, imm s_step,
                          imm o_step, imm d_step, imm total, imm chunk}:
            for u in range(t * chunk, min(t * chunk + chunk, total)):  # native data loop (this task's rows)
                var v = u // rows
                var r = u - v * rows
                var from_ = s.unsafe_offset(v * s_step)
                operator_join[KIND](d.unsafe_offset(v * d_step), from_, o.unsafe_offset(v * o_step), w, alpha, r,
                                    spmv_row(offsets, columns, values, from_, r))

        host_parallelize(part, tasks)

    def formed[KIND: Int](mut self, g: OpStep, k: Int, s: OpPtr[Self.W], d: OpPtr[Self.W]) raises:
        var f = self.plan.leaves[g.leaf]
        var offsets = _I32P(unsafe_from_address=f.offsets)
        # (a table of diagonals has no columns: a pointer that is not read)
        var columns = _I32P(unsafe_from_address=f.columns if f.columns != 0 else f.offsets)
        var values = op_at[Self.WORD](f.values)
        var lines = f.rows
        var first = g.first
        var many = g.many
        var rows = g.count
        var total = g.vectors * k * rows
        var d_step = g.dst.step
        var s_step = g.src.step
        var tasks = max(host_predict_task_count_work(total, total * g.work), 1)
        var chunk = host_predict_chunk(total, tasks)

        def part(t: Int) {imm offsets, imm columns, imm values, imm s, imm d, imm lines, imm first, imm many, imm rows, imm d_step,
                          imm s_step, imm total, imm chunk}:
            for u in range(t * chunk, min(t * chunk + chunk, total)):  # native data loop (this task's rows)
                var v = u // rows
                var r = u - v * rows
                d.unsafe_store(v * d_step + r, operator_formed[KIND](offsets, columns, values, s.unsafe_offset(v * s_step), lines,
                                                                     first, many, r))

        host_parallelize(part, tasks)

    def program[KIND: Int](mut self, g: OpStep, k: Int, s: OpPtr[Self.W], d: OpPtr[Self.W]) raises:
        var total = g.vectors * k * g.count
        var plan = op_at[Self.WORD](self.plan.leaves[g.leaf].values) if g.leaf >= 0 else s
        var count = g.count
        var first = g.first
        var many = g.many
        var terms = g.terms
        var d_step = g.dst.step
        var s_step = g.src.step
        var tasks = max(host_predict_task_count_work(total, total * g.work), 1)
        var chunk = host_predict_chunk(total, tasks)

        def part(t: Int) {imm s, imm d, imm plan, imm count, imm first, imm many, imm terms, imm d_step, imm s_step,
                          imm total, imm chunk}:
            for u in range(t * chunk, min(t * chunk + chunk, total)):  # native data loop (this task's units)
                var b = u // count
                operator_program_cell[KIND, Self.WORD](d.unsafe_offset(b * d_step), s.unsafe_offset(b * s_step), plan, first, many,
                                            terms, u - b * count)

        host_parallelize(part, tasks)
