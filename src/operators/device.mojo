# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""AN OPERATOR'S PRODUCT ON THE DEVICE (lane w1188, 2026-12-30): `OperatorDevice` holds one plan (operators/steps.mojo), its
matrices, diagonals and programs uploaded once, and the words between its steps. A product is the plan's launches, one
thread a unit; nothing of it waits and no word crosses. The vectors are the caller's, on the same context.

THE WORD W (lane S10d): `OperatorDevice` is float32's runner, `OperatorDeviceOf[DType.uint64]` that of an operator of float64 numbers, by the
same kernels; a runner refuses a plan of the other word.

LIFETIMES. The struct owns every buffer its launches read and is named by its owner past the wait that ends them. The
host words the uploads read are waited for in the constructor. A kernel takes its buffers as pointer arguments."""
from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.device_lent import lent_words
from core.launch_words import launch_tid as _gid
from operators.cells import operator_formed, operator_join, operator_move, operator_program_cell
from operators.held import csr_turned, dense_csr
from operators.steps import OperatorColumn, OperatorPlan, OpPtr, OpStep, op_at, operator_run
from spectral.spmv_kernels import ID_SPMV_ROWS, _lanes_row, spmv_many_blocks, spmv_many_kernel, spmv_many_threads
from spectral.spmv_order import IDN_SPMV_LANES, SPMV_LANES, spmv_row
from usermodel.arith import UF32P

comptime _TPB = 256

#: the runner of an operator of float32 numbers
comptime OperatorDevice = OperatorDeviceOf[DType.float32]


@always_inline
def _blocks(count: Int) -> Int:
    return (count + _TPB - 1) // _TPB


def operator_move_kernel[KIND: Int, W: DType = DType.float32](
    d: OpPtr[W], s: OpPtr[W], v: OpPtr[W], alpha: Scalar[W], first: Int64, many: Int64, count: Int64, d_step: Int64, s_step: Int64, total: Int64,
):
    """Element t mod `count` of vector t / `count`."""
    var t = _gid()
    if t < Int(total):
        var b = t // Int(count)
        operator_move[KIND](d.unsafe_offset(b * Int(d_step)), s.unsafe_offset(b * Int(s_step)), v, alpha, Int(first),
                            Int(many), t - b * Int(count))


def operator_program_kernel[KIND: Int, W: DType](d: OpPtr[W], s: OpPtr[W], plan: OpPtr[W], first: Int64, many: Int64, terms: Int64,
                                                 count: Int64, d_step: Int64, s_step: Int64, total: Int64):
    var t = _gid()
    if t < Int(total):
        var b = t // Int(count)
        operator_program_cell[KIND, W](d.unsafe_offset(b * Int(d_step)), s.unsafe_offset(b * Int(s_step)), plan, Int(first),
                                       Int(many), Int(terms), t - b * Int(count))


def operator_join_kernel[KIND: Int](
    d: UF32P, s: UF32P, o: UF32P, w: UF32P, offsets: MutPointer[Int32, MutAnyOrigin], columns: MutPointer[Int32, MutAnyOrigin],
    values: UF32P, alpha: Float32, rows: Int64, total: Int64, s_step: Int64, o_step: Int64, d_step: Int64,
):
    """Row u mod `rows` of a join of vector u / `rows`, u < `total`: the row of the product as spectral/spmv_kernels.mojo
    `spmv_many_kernel` has it, by a thread a lane in `identical`, and its lane 0 the rest."""
    comptime if IDN_SPMV_LANES:
        var t = Int(thread_idx.x)
        var u = Int(block_idx.x) * ID_SPMV_ROWS + t // SPMV_LANES
        var live = u < Int(total)
        var v = u // Int(rows)
        var r = u - v * Int(rows)
        var from_ = s.unsafe_offset(v * Int(s_step))
        var product = _lanes_row(offsets, columns, values, from_, r, live)
        if live and t % SPMV_LANES == 0:
            operator_join[KIND](d.unsafe_offset(v * Int(d_step)), from_, o.unsafe_offset(v * Int(o_step)), w, alpha, r, product)
    else:
        var u = _gid()
        if u < Int(total):
            var v = u // Int(rows)
            var r = u - v * Int(rows)
            var from_ = s.unsafe_offset(v * Int(s_step))
            operator_join[KIND](d.unsafe_offset(v * Int(d_step)), from_, o.unsafe_offset(v * Int(o_step)), w, alpha, r,
                                spmv_row(offsets, columns, values, from_, r))


def operator_formed_kernel[KIND: Int, W: DType](
    d: OpPtr[W], s: OpPtr[W], offsets: MutPointer[Int32, MutAnyOrigin], columns: MutPointer[Int32, MutAnyOrigin], values: OpPtr[W],
    lines: Int64, first: Int64, many: Int64, count: Int64, d_step: Int64, s_step: Int64, total: Int64,
):
    """Row u mod `count` of a matrix in a form of its own times vector u / `count`, a thread a row."""
    var u = _gid()
    if u < Int(total):
        var v = u // Int(count)
        var r = u - v * Int(count)
        d.unsafe_store(v * Int(d_step) + r, operator_formed[KIND](offsets, columns, values, s.unsafe_offset(v * Int(s_step)),
                                                                  Int(lines), Int(first), Int(many), r))


def operator_load_kernel[W: DType](d: OpPtr[W], args: OpPtr[W], count: Int64, step: Int64, total: Int64):
    """A program's arguments into evaluation t / `count`."""
    var t = _gid()
    if t < Int(total):
        var b = t // Int(count)
        var i = t - b * Int(count)
        d.unsafe_store(b * Int(step) + i, args.unsafe_load(i))


@always_inline
def _ptr[W: DType, //](buffer: DeviceBuffer[W]) -> OpPtr[W]:
    """A buffer's words for a launch. Recast: a step's vectors and the runner's words may lie in one buffer, which a launch
    refuses as aliased mutable arguments."""
    return buffer.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()


struct OperatorDeviceOf[WORD: DType](OperatorColumn, Movable):
    comptime W = Self.WORD

    var ctx: DeviceContext
    var plan: OperatorPlan
    #: per leaf; one word each where the leaf has none
    var offsets: List[DeviceBuffer[DType.int32]]
    var columns: List[DeviceBuffer[DType.int32]]
    var values: List[DeviceBuffer[Self.WORD]]
    var words: DeviceBuffer[Self.WORD]

    def __init__(out self, ctx: DeviceContext, var plan: OperatorPlan) raises:
        """The leaves uploaded and the arguments loaded; waits once."""
        if plan.wide != (Self.WORD == DType.uint64):
            raise Error("RuntimeError: mojolearn core: a linear operator's product in another dtype than its numbers'")
        var offsets = List[DeviceBuffer[DType.int32]]()
        var columns = List[DeviceBuffer[DType.int32]]()
        var values = List[DeviceBuffer[Self.WORD]]()
        for i in range(len(plan.leaves)):  # driver-loop: over the operator's leaves
            var f = plan.leaves[i]
            if f.dense_cols > 0 or f.turned_from > 0:
                # (a dense matrix an operator holds on the device: its nonzeros, made here; a CSR there: its transpose)
                var starts = ctx.enqueue_create_buffer[DType.int32](1)
                var across = ctx.enqueue_create_buffer[DType.int32](1)
                var numbers = ctx.enqueue_create_buffer[Self.WORD](1)
                if f.turned_from > 0:
                    csr_turned(ctx, f.turned_from, f.rows, f.entries, f.offsets, f.columns, f.values, starts, across, numbers)
                else:
                    _ = dense_csr(ctx, f.values, f.rows, f.dense_cols, f.dense_turned, starts, across, numbers)
                offsets.append(starts^)
                columns.append(across^)
                values.append(numbers^)
                continue
            # (what lies on the device is read there: a view, whose owner keeps the words past the run; a leaf without rows or
            # entries has the address 0 or the count 0, and one word that is not read)
            offsets.append(lent_words[DType.int32](ctx, f.offsets, f.rows + 1, f.places_there))
            columns.append(lent_words[DType.int32](ctx, f.columns, f.entries if f.rows > 0 else 0, f.places_there))
            values.append(lent_words[Self.WORD](ctx, f.values, f.value_words, f.there))
        var words = ctx.enqueue_create_buffer[Self.WORD](max(plan.words, 1))
        var given = List[DeviceBuffer[Self.WORD]]()
        for i in range(len(plan.loads)):  # driver-loop: over the programs with arguments
            var g = plan.loads[i]
            var args = op_at[Self.WORD](g.address)  # (numbers on the device are read where they lie)
            if not g.there:
                given.append(ctx.enqueue_create_buffer[Self.WORD](g.count))
                ref mine = given[len(given) - 1]
                ctx.enqueue_copy(dst_buf=mine, src_ptr=MutPointer[Scalar[Self.WORD], MutUntrackedOrigin](unsafe_from_address=g.address))
                args = _ptr(mine)
            var total = g.count * g.vectors * plan.most
            ctx.enqueue_function[operator_load_kernel[Self.WORD]](
                _ptr(words).unsafe_offset(g.at), args, Int64(g.count), Int64(g.step), Int64(total),
                grid_dim=(_blocks(total), 1, 1), block_dim=(_TPB, 1, 1),
            )
        ctx.synchronize()  # the host words may go
        _ = len(given)  # read by the launches the wait ended
        self.ctx = ctx.copy()
        self.plan = plan^
        self.offsets = offsets^
        self.columns = columns^
        self.values = values^
        self.words = words^

    def apply(mut self, k: Int, source: OpPtr[Self.W], answer: OpPtr[Self.W]) raises:
        """The k rows at device `answer` are the operator times the k rows at device `source`: enqueued."""
        var steps = List[OpStep]()
        swap(steps, self.plan.steps)  # (the column is lent whole to the driver, its steps beside it: two moves of a list)
        try:
            if self.plan.formed:  # (once a product, not a step)
                operator_run[True](self, steps, k, source, answer)
            else:
                operator_run[False](self, steps, k, source, answer)
        finally:
            swap(steps, self.plan.steps)

    def own(mut self, at: Int) -> OpPtr[Self.W]:
        return _ptr(self.words).unsafe_offset(at)

    def move[KIND: Int](mut self, g: OpStep, k: Int, s: OpPtr[Self.W], d: OpPtr[Self.W]) raises:
        var total = g.vectors * k * g.count
        var v = _ptr(self.values[g.leaf]) if g.leaf >= 0 else s
        self.ctx.enqueue_function[operator_move_kernel[KIND, Self.WORD]](
            d, s, v, g.factor[Self.WORD](), Int64(g.first), Int64(g.many), Int64(g.count), Int64(g.dst.step), Int64(g.src.step),
            Int64(total), grid_dim=(_blocks(total), 1, 1), block_dim=(_TPB, 1, 1),
        )

    def matrix(mut self, g: OpStep, k: Int, s: OpPtr[Self.W], d: OpPtr[Self.W]) raises:
        var total = g.vectors * k * g.count
        self.ctx.enqueue_function[spmv_many_kernel[Self.WORD]](
            d, self.offsets[g.leaf].unsafe_ptr(), self.columns[g.leaf].unsafe_ptr(), self.values[g.leaf].unsafe_ptr(), s,
            Int64(g.count), Int64(total), Int64(g.src.step), Int64(g.dst.step),
            grid_dim=(spmv_many_blocks(total), 1, 1), block_dim=(spmv_many_threads(), 1, 1),
        )

    def join[KIND: Int](mut self, g: OpStep, k: Int, s: OpPtr[Self.W], o: OpPtr[Self.W], d: OpPtr[Self.W]) raises:
        comptime if Self.WORD == DType.float32:  # (operators/steps.mojo `OperatorColumn.join`)
            var total = g.vectors * k * g.count
            var w = _ptr(self.values[g.beside]) if g.beside >= 0 else o
            # (recast as `_ptr` says: a matrix and the weights are two leaves' buffers)
            self.ctx.enqueue_function[operator_join_kernel[KIND]](
                rebind[UF32P](d), rebind[UF32P](s), rebind[UF32P](o), rebind[UF32P](w), self.offsets[g.leaf].unsafe_ptr(),
                self.columns[g.leaf].unsafe_ptr(), rebind[UF32P](_ptr(self.values[g.leaf])),
                g.alpha, Int64(g.count), Int64(total), Int64(g.src.step), Int64(g.other.step), Int64(g.dst.step),
                grid_dim=(spmv_many_blocks(total), 1, 1), block_dim=(spmv_many_threads(), 1, 1),
            )

    def formed[KIND: Int](mut self, g: OpStep, k: Int, s: OpPtr[Self.W], d: OpPtr[Self.W]) raises:
        var total = g.vectors * k * g.count
        self.ctx.enqueue_function[operator_formed_kernel[KIND, Self.WORD]](
            d, s, self.offsets[g.leaf].unsafe_ptr(), self.columns[g.leaf].unsafe_ptr(), _ptr(self.values[g.leaf]),
            Int64(self.plan.leaves[g.leaf].rows), Int64(g.first), Int64(g.many), Int64(g.count), Int64(g.dst.step),
            Int64(g.src.step), Int64(total), grid_dim=(_blocks(total), 1, 1), block_dim=(_TPB, 1, 1),
        )

    def program[KIND: Int](mut self, g: OpStep, k: Int, s: OpPtr[Self.W], d: OpPtr[Self.W]) raises:
        var total = g.vectors * k * g.count
        var plan = _ptr(self.values[g.leaf]) if g.leaf >= 0 else s
        self.ctx.enqueue_function[operator_program_kernel[KIND, Self.WORD]](
            d, s, plan, Int64(g.first), Int64(g.many), Int64(g.terms), Int64(g.count), Int64(g.dst.step),
            Int64(g.src.step), Int64(total), grid_dim=(_blocks(total), 1, 1), block_dim=(_TPB, 1, 1),
        )
