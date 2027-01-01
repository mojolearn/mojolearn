# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""NEWTON'S METHOD FOR THE LOGISTIC AND THE SOFTMAX LOSS on the device: LogisticRegression's solver='newton-cg' and
'newton-cholesky' (the mathematics: newton_words.mojo, whose cells the CPU column, glm/host/qn_oracle.mojo
`host_min_newton`, runs too).

BUILT ON THE QUASI-NEWTON OBJECTIVE (glm_base.mojo `GLMWithData`): its evaluation, its two passes over X (so a sparse X,
a slot, sample weights and a plan of several devices are read as every other fit reads them), its line search and its
stopping tests. A product H v is `_forward` of v, one launch over the rows' second derivatives, `_backward`, and the
penalty's own term.

THE HESSIAN of 'newton-cholesky' is formed B columns of one class at a time as the X' dZ of C B targets: each target's
dZ is a row's second derivative times that column's value, and the tile kernels of the gradient (qn_tiled_multi.mojo;
a sparse X's blocks) make every word, so a word is the same chain and fold whatever B is. B is the most columns whose
targets are at most NEWTON_TARGETS: dZ then holds at most that many words a row. The system is solved by
glm/impl/gs_solve.mojo; one whose factor is not trusted in float32 (a singular Hessian: a free column without a penalty,
separated classes) takes the conjugate gradient direction for that step, on every column alike.

COST a Newton step: 'newton-cg' two passes over X and one wait a conjugate gradient step; 'newton-cholesky'
C (d + 1) / B products of C B targets and one wait. State: none."""
from std.memory import bitcast
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer

from checks.numerics import ftz, identical_mul_add
from core.column_stats import STATS_TPB
from core.fit_history import history_at
from core.lbfgs_words import LBFGSParam, OPT_MAX_ITERS_REACHED, OPT_SUCCESS, lbfgs_converged
from glm.impl.gs_solve import GsSolve
from glm.impl.qn.glm_base import GLMWithData, gemm_epilogue_kernel, qn_tile_sum_classes, qnt_tiles
from glm.impl.qn.glm_linear import nrm1_kernel
from glm.impl.qn.glm_softmax import softmax_row
from glm.impl.qn.newton_words import (
    NEWTON_CG_STEPS, newton_apply_row, newton_block_term, newton_curvature, newton_forcing,
)
from glm.impl.qn.qn_linesearch import ls_backtrack
from glm.impl.qn.qn_solvers import update_and_check
from glm.impl.qn.qn_tiled_multi import qntm_tiled_into
from glm.impl.qn.qn_tiled_rule import qntm_ws_floats
from glm.impl.qn.simple_mat.dense import (
    VEC_ELEM_TPB, ax, ax_inplace, axpy_inplace, copy_vec, dot_kernel, dot_self_kernel, ieee_step_f32,
)

comptime _P = MutPointer[Float32, MutAnyOrigin]

#: the most targets of one product of the Hessian (module note): a bound on dZ's words a row, not a shape rule
comptime NEWTON_TARGETS = 32


def _grid(items: Int) -> Int:
    return max(1, (items + VEC_ELEM_TPB - 1) // VEC_ELEM_TPB)


@always_inline
def _thread() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


# ---------------------------------------------------------------------------
# the rows' second derivatives
# ---------------------------------------------------------------------------


def newton_curvature_kernel(curv: _P, z: _P, sw: _P, classes: Int32, rows: Int32, weighted: Int32):
    """One thread a row: its scores' p (1 - p) times its weight at C == 1, else its probabilities (`softmax_row` with a
    label that no class has, whose dZ is p)."""
    var i = _thread()
    if i >= Int(rows):
        return
    var C = Int(classes)
    if C == 1:
        var p = newton_curvature(z.unsafe_load(i))
        curv.unsafe_store(i, ftz(p * sw.unsafe_load(i)) if weighted != 0 else p)
        return
    _ = softmax_row(z, i, C, Float32(-1.0))
    for c in range(C):
        curv.unsafe_store(c + C * i, z.unsafe_load(c + C * i))


def newton_apply_kernel(z: _P, curv: _P, sw: _P, classes: Int32, rows: Int32, weighted: Int32):
    """One thread a row: D_i of its scores (`newton_apply_row`)."""
    var i = _thread()
    if i >= Int(rows):
        return
    newton_apply_row(curv, z, i, Int(classes), sw.unsafe_load(i) if weighted != 0 else Float32(1.0))


# ---------------------------------------------------------------------------
# the Hessian (newton-cholesky)
# ---------------------------------------------------------------------------


def newton_select_kernel(select: _P, batch: Int32, cols: Int32, first: Int32):
    """The weights whose product with a sparse X is its columns first .. first + batch: select[b + B j] = [j == first + b]."""
    var q = _thread()
    var B = Int(batch)
    if q < B * Int(cols):
        var j = q // B
        select.unsafe_store(q, Float32(1.0) if j == Int(first) + q - j * B else Float32(0.0))


def newton_columns_kernel[SP: Bool](dz: _P, curv: _P, sw: _P, x: _P, rows: Int32, cols: Int32, classes: Int32,
                                    batch: Int32, first: Int32, which: Int32, bias: Float32, weighted: Int32):
    """dz[(c + C b) + C B r]: row r's second derivative in the classes (c, which) times its value in the column first + b
    (the column behind X's is the intercept's, of value `bias`; one further on is empty). A thread a (row, column).
    `x`: the rows of a dense X, or (SP) the columns' values already side by side, x[b + B r]."""
    var q = _thread()
    var B = Int(batch)
    var r = q // B
    if r >= Int(rows):
        return
    var b = q - r * B
    var D = Int(cols)
    var C = Int(classes)
    var j = Int(first) + b
    var value = Float32(0.0)
    if j < D:
        comptime if SP:
            value = x.unsafe_load(q)
        else:
            value = x.unsafe_load(r * D + j)
    elif j == D:
        value = bias
    var weight = sw.unsafe_load(r) if weighted != 0 else Float32(1.0)
    for c in range(C):
        dz.unsafe_store(c + C * q, newton_block_term(curv, r, C, c, Int(which), weight, value))


def newton_scatter_kernel(h: _P, g: _P, dims: Int32, classes: Int32, batch: Int32, first: Int32, which: Int32,
                          n_weights: Int32, l2: Float32):
    """The batch's words g[(c + C b) + C B i] into the Hessian's column of (which, first + b), row (c, i), the penalty on
    the diagonal of the words it covers. A word's row and column number is class + C feature, as in the weights."""
    var q = _thread()
    var C = Int(classes)
    var T = C * Int(batch)
    if q >= T * Int(dims):
        return
    var i = q // T
    var t = q - i * T
    var b = t // C
    var c = t - b * C
    var j = Int(first) + b
    if j >= Int(dims):
        return
    var side = C * Int(dims)
    var row = c + C * i
    var column = Int(which) + C * j
    var word = g.unsafe_load(q)
    if row == column and row < Int(n_weights):
        word = ftz(word + l2)
    h.unsafe_store(row * side + column, word)


def newton_free_kernel(t: _P, h: _P, dims: Int32, classes: Int32):
    """t[i]: the first diagonal word of feature i's block (newton_words.mojo THE FREE DIRECTION)."""
    var i = _thread()
    if i < Int(dims):
        var at = Int(classes) * i
        t.unsafe_store(i, h.unsafe_load(at * Int(classes) * Int(dims) + at))


def newton_shift_kernel(h: _P, t: _P, dims: Int32, classes: Int32, first: Int32):
    """t[i] added to the C x C block of every feature i from `first` on."""
    var q = _thread()
    var C = Int(classes)
    var i = Int(first) + q // (C * C)
    if i >= Int(dims):
        return
    var cell = q % (C * C)
    var at = (cell // C + C * i) * C * Int(dims) + cell % C + C * i
    h.unsafe_store(at, ftz(h.unsafe_load(at) + t.unsafe_load(i)))


struct NewtonHessian[SP: Bool](Movable):
    """The Hessian's buffers for one fit, and its forming and solving."""

    var batch: Int
    var h: DeviceBuffer[DType.float32]
    var dz: DeviceBuffer[DType.float32]
    var product: DeviceBuffer[DType.float32]
    var words: DeviceBuffer[DType.float32]
    var work: DeviceBuffer[DType.float32]
    var free: DeviceBuffer[DType.float32]
    #: (SP) the batch's columns of X and the weights that select them; one unread float for a dense X
    var columns: DeviceBuffer[DType.float32]
    var select: DeviceBuffer[DType.float32]
    var system: GsSolve

    def __init__(out self, ctx: DeviceContext, mut f: GLMWithData[Self.SP], settle: Bool = True) raises:
        """`settle` False (several members' fits, as `GLMWithData`'s): the caller waits."""
        var dims = f.dims
        var rows = f.n_rows
        self.batch = min(max(NEWTON_TARGETS // dims.C, 1), dims.dims)
        var targets = dims.C * self.batch
        self.h = ctx.enqueue_create_buffer[DType.float32](dims.n_param * dims.n_param)
        self.dz = ctx.enqueue_create_buffer[DType.float32](targets * rows)
        self.product = ctx.enqueue_create_buffer[DType.float32](targets * dims.D)
        self.words = ctx.enqueue_create_buffer[DType.float32](targets * dims.dims)
        self.free = ctx.enqueue_create_buffer[DType.float32](dims.dims)
        var work = targets * qnt_tiles(rows)
        var columns = 1
        var select = 1
        comptime if Self.SP:
            work = max(work, f.sparse.value().work_floats(targets))
            columns = self.batch * rows
            select = self.batch * dims.D
        else:
            work = max(work, qntm_ws_floats(rows, targets * dims.D))
        self.work = ctx.enqueue_create_buffer[DType.float32](work)
        self.columns = ctx.enqueue_create_buffer[DType.float32](columns)
        self.select = ctx.enqueue_create_buffer[DType.float32](select)
        self.system = GsSolve(ctx, dims.n_param)
        if settle:
            ctx.synchronize()

    def form(mut self, ctx: DeviceContext, mut f: GLMWithData[Self.SP], mut curv: DeviceBuffer[DType.float32]) raises:
        """H at the point `curv` was taken at. Enqueued."""
        var dims = f.dims
        var rows = f.n_rows
        var B = self.batch
        var targets = dims.C * B
        var cells = targets * dims.D
        var weighted = Int32(1) if f.weighted else Int32(0)
        var first = 0
        while first < dims.dims:  # driver-loop: over the batches of the Hessian's columns
            comptime if Self.SP:
                ctx.enqueue_function[newton_select_kernel](
                    self.select.unsafe_ptr(), Int32(B), Int32(dims.D), Int32(first),
                    grid_dim=(_grid(B * dims.D), 1, 1), block_dim=(VEC_ELEM_TPB, 1, 1),
                )
                f.sparse.value().forward(ctx, self.columns, self.select, B)
            for which in range(dims.C):  # driver-loop: over the classes of the Hessian's columns
                comptime if Self.SP:
                    ctx.enqueue_function[newton_columns_kernel[True]](
                        self.dz.unsafe_ptr(), curv.unsafe_ptr(), f.sw.unsafe_ptr(), self.columns.unsafe_ptr(),
                        Int32(rows), Int32(dims.D), Int32(dims.C), Int32(B), Int32(first), Int32(which),
                        dims.bias_scale, weighted,
                        grid_dim=(_grid(rows * B), 1, 1), block_dim=(VEC_ELEM_TPB, 1, 1),
                    )
                    f.sparse.value().gradient(ctx, self.product, self.dz, self.work, targets)
                else:
                    ctx.enqueue_function[newton_columns_kernel[False]](
                        self.dz.unsafe_ptr(), curv.unsafe_ptr(), f.sw.unsafe_ptr(), f.x.unsafe_ptr(),
                        Int32(rows), Int32(dims.D), Int32(dims.C), Int32(B), Int32(first), Int32(which),
                        dims.bias_scale, weighted,
                        grid_dim=(_grid(rows * B), 1, 1), block_dim=(VEC_ELEM_TPB, 1, 1),
                    )
                    qntm_tiled_into(ctx, self.product, f.x, self.dz, self.work, rows, dims.D, targets)
                ctx.enqueue_function[gemm_epilogue_kernel](
                    self.words.unsafe_ptr(), self.product.unsafe_ptr(), Int32(cells), Float32(1.0 / Float64(rows)), Int32(0),
                    grid_dim=(_grid(cells), 1, 1), block_dim=(VEC_ELEM_TPB, 1, 1),
                )
                if dims.fit_intercept:
                    qn_tile_sum_classes(
                        ctx, (self.words.unsafe_ptr().unsafe_offset(cells)).unsafe_origin_cast[MutAnyOrigin](),
                        self.dz.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), self.work, rows, targets,
                        dims.bias_ratio(rows), False,
                    )
                ctx.enqueue_function[newton_scatter_kernel](
                    self.h.unsafe_ptr(), self.words.unsafe_ptr(), Int32(dims.dims), Int32(dims.C), Int32(B), Int32(first),
                    Int32(which), Int32(dims.n_weights), f.l2,
                    grid_dim=(_grid(targets * dims.dims), 1, 1), block_dim=(VEC_ELEM_TPB, 1, 1),
                )
            first += B

    def direction(mut self, ctx: DeviceContext, mut f: GLMWithData[Self.SP], mut curv: DeviceBuffer[DType.float32],
                  mut grad: DeviceBuffer[DType.float32], mut drt: DeviceBuffer[DType.float32]) raises -> Bool:
        """drt = -H^-1 grad, enqueued; False when H's factor is not trusted. One wait, between its two halves (lane
        w1443: `queued` and `solved`, inlined, which the fits of several members, qn_members_newton.mojo, call
        themselves with one wait for them all)."""
        self.queued(ctx, f, curv, grad)
        ctx.synchronize()
        return self.solved(ctx, f.dims.n_param, drt)

    @always_inline
    def queued(mut self, ctx: DeviceContext, mut f: GLMWithData[Self.SP], mut curv: DeviceBuffer[DType.float32],
               mut grad: DeviceBuffer[DType.float32]) raises:
        """The Hessian, its factor and the factor's verdict on its way home: enqueued, NO wait."""
        self.form(ctx, f, curv)
        var dims = f.dims
        var first = 0 if f.l2 == Float32(0.0) else dims.n_weights // dims.C
        if dims.C > 1 and first < dims.dims:
            ctx.enqueue_function[newton_free_kernel](
                self.free.unsafe_ptr(), self.h.unsafe_ptr(), Int32(dims.dims), Int32(dims.C),
                grid_dim=(_grid(dims.dims), 1, 1), block_dim=(VEC_ELEM_TPB, 1, 1),
            )
            ctx.enqueue_function[newton_shift_kernel](
                self.h.unsafe_ptr(), self.free.unsafe_ptr(), Int32(dims.dims), Int32(dims.C), Int32(first),
                grid_dim=(_grid((dims.dims - first) * dims.C * dims.C), 1, 1), block_dim=(VEC_ELEM_TPB, 1, 1),
            )
        self.system.factor(ctx, self.h, grad, Float32(0.0))

    @always_inline
    def solved(mut self, ctx: DeviceContext, n: Int, mut drt: DeviceBuffer[DType.float32]) raises -> Bool:
        """After the wait that ends `queued`'s launches: drt = -H^-1 grad, enqueued; False, with `drt` untouched, when the
        factor is not trusted."""
        if not self.system.trusted():
            return False
        self.system.back(ctx, drt)
        ax_inplace(ctx, drt, Float32(-1.0), n)
        return True


# ---------------------------------------------------------------------------
# the conjugate gradients
# ---------------------------------------------------------------------------


def newton_turn_kernel(p: _P, r: _P, n: Int32, beta: Float32):
    """p = beta p - r."""
    var i = _thread()
    if i < Int(n):
        p.unsafe_store(i, ftz(identical_mul_add(beta, p.unsafe_load(i), -r.unsafe_load(i))))


@always_inline
def _bends(bend: Float32) -> Bool:
    """bend > 0, a NaN is not: by the word, one test on the device and the host."""
    var word = bitcast[DType.int32](bend)
    return word > 0 and word <= 0x7F800000


def newton_move_kernel(drt: _P, r: _P, p: _P, hp: _P, bend_at: _P, n: Int32, rr: Float32):
    """drt = length p + drt and r = length hp + r, length = rr / bend (the host's quotient, `ieee_step_f32`: both are
    flushed reductions); nothing where the product bends no way, which the host reads after."""
    var i = _thread()
    if i >= Int(n):
        return
    var bend = bend_at.unsafe_load(0)
    if not _bends(bend):
        return
    var length = ieee_step_f32(rr, bend)
    drt.unsafe_store(i, ftz(identical_mul_add(length, p.unsafe_load(i), drt.unsafe_load(i))))
    r.unsafe_store(i, ftz(identical_mul_add(length, hp.unsafe_load(i), r.unsafe_load(i))))


struct NewtonCG(Movable):
    """The conjugate gradients' vectors for one fit."""

    var r: DeviceBuffer[DType.float32]
    var p: DeviceBuffer[DType.float32]
    var hp: DeviceBuffer[DType.float32]
    #: r'r, |r|_1, p'Hp; the last two viewed once a fit
    var slots: DeviceBuffer[DType.float32]
    var size_at: DeviceBuffer[DType.float32]
    var bend_at: DeviceBuffer[DType.float32]
    var stage: HostBuffer[DType.float32]
    #: the r'r of the step in hand and the |r|_1 that is small enough (host words, `started`)
    var rr: Float32
    var enough: Float32

    def __init__(out self, ctx: DeviceContext, n: Int, settle: Bool = True) raises:
        """`settle` False (several members' fits, as `GLMWithData`'s): the caller waits."""
        self.rr = Float32(0.0)
        self.enough = Float32(0.0)
        self.r = ctx.enqueue_create_buffer[DType.float32](n)
        self.p = ctx.enqueue_create_buffer[DType.float32](n)
        self.hp = ctx.enqueue_create_buffer[DType.float32](n)
        var slots = ctx.enqueue_create_buffer[DType.float32](3)
        self.size_at = slots.create_sub_buffer[DType.float32](1, 1)
        self.bend_at = slots.create_sub_buffer[DType.float32](2, 1)
        self.slots = slots^
        self.stage = ctx.enqueue_create_host_buffer[DType.float32](3)
        if settle:
            ctx.synchronize()

    @always_inline
    def _sizes(mut self, ctx: DeviceContext, n: Int) raises:
        """r'r and |r|_1 of the r just queued into the stage's first two words, and the p'Hp queued before them into the
        third (`read_scalars` of the whole buffer): enqueued, NO wait."""
        ctx.enqueue_function[dot_self_kernel](  # small-launch(n: parameter count n_param): the coefficient vector, never rows
            self.slots.unsafe_ptr(), self.r.unsafe_ptr(), Int32(n), grid_dim=(1, 1, 1), block_dim=(STATS_TPB, 1, 1),
        )
        ctx.enqueue_function[nrm1_kernel](  # small-launch(n: parameter count n_param): the coefficient vector, never rows
            self.size_at.unsafe_ptr(), self.r.unsafe_ptr(), Int32(n), grid_dim=(1, 1, 1), block_dim=(STATS_TPB, 1, 1),
        )
        ctx.enqueue_copy(dst_ptr=self.stage.unsafe_ptr(), src_buf=self.slots)

    def direction[SP: Bool, //](mut self, ctx: DeviceContext, mut f: GLMWithData[SP], mut curv: DeviceBuffer[DType.float32],
                                mut grad: DeviceBuffer[DType.float32], mut drt: DeviceBuffer[DType.float32]) raises:
        """drt: the conjugate gradients' answer to H drt = -grad (module note of newton_words.mojo), or -grad when H has
        no curvature along it to float32. One wait a step, between the step's two halves (lane w1443: `start`, `started`,
        `step`, `stepped`, inlined, which the fits of several members, qn_members_newton.mojo, call themselves with one
        wait for them all)."""
        self.start(ctx, f.dims.n_param, grad, drt)
        ctx.synchronize()
        self.started()
        for step in range(NEWTON_CG_STEPS):  # driver-loop: over the conjugate gradient steps
            self.step(ctx, f, curv, drt)
            ctx.synchronize()
            if self.stepped(ctx, step, f.dims.n_param, grad, drt):
                return

    @always_inline
    def start(mut self, ctx: DeviceContext, n: Int, mut grad: DeviceBuffer[DType.float32],
              mut drt: DeviceBuffer[DType.float32]) raises:
        """r = grad, p = -grad, drt = 0 and the sizes of r on their way home: enqueued, NO wait."""
        copy_vec(ctx, self.r, grad)
        ax(ctx, self.p, Float32(-1.0), grad, n)
        ctx.enqueue_memset(drt, Float32(0.0))
        self._sizes(ctx, n)

    @always_inline
    def started(mut self):
        """After the wait that ends `start`'s launches: two host words."""
        self.rr = self.stage.unsafe_ptr().unsafe_load(0)
        self.enough = newton_forcing(self.stage.unsafe_ptr().unsafe_load(1))

    @always_inline
    def step[SP: Bool, //](mut self, ctx: DeviceContext, mut f: GLMWithData[SP], mut curv: DeviceBuffer[DType.float32],
                           mut drt: DeviceBuffer[DType.float32]) raises:
        """One conjugate gradient step and its sizes on their way home: enqueued, NO wait."""
        var dims = f.dims
        var n = dims.n_param
        var weighted = Int32(1) if f.weighted else Int32(0)
        f._forward(ctx, self.p)
        ctx.enqueue_function[newton_apply_kernel](
            f.z.unsafe_ptr(), curv.unsafe_ptr(), f.sw.unsafe_ptr(), Int32(dims.C), Int32(f.n_rows), weighted,
            grid_dim=(_grid(f.n_rows), 1, 1), block_dim=(VEC_ELEM_TPB, 1, 1),
        )
        f._backward(ctx, self.hp, True)
        if f.l2 != Float32(0.0):
            axpy_inplace(ctx, self.hp, f.l2, self.p, dims.n_weights)
        ctx.enqueue_function[dot_kernel](  # small-launch(n: parameter count n_param): the coefficient vector, never rows
            self.bend_at.unsafe_ptr(), self.p.unsafe_ptr(), self.hp.unsafe_ptr(), Int32(n),
            grid_dim=(1, 1, 1), block_dim=(STATS_TPB, 1, 1),
        )
        # the move reads the bend where it lies and is no move where the host is about to stop on it
        ctx.enqueue_function[newton_move_kernel](
            drt.unsafe_ptr(), self.r.unsafe_ptr(), self.p.unsafe_ptr(), self.hp.unsafe_ptr(),
            self.bend_at.unsafe_ptr(), Int32(n), self.rr, grid_dim=(_grid(n), 1, 1), block_dim=(VEC_ELEM_TPB, 1, 1),
        )
        self._sizes(ctx, n)

    @always_inline
    def stepped(mut self, ctx: DeviceContext, step: Int, n: Int, mut grad: DeviceBuffer[DType.float32],
                mut drt: DeviceBuffer[DType.float32]) raises -> Bool:
        """After the wait that ends the launches of `step` number `step`: True where drt is the answer, else the next p
        is enqueued."""
        if not _bends(self.stage.unsafe_ptr().unsafe_load(2)):
            if step == 0:
                ax(ctx, drt, Float32(-1.0), grad, n)
            return True
        if self.stage.unsafe_ptr().unsafe_load(1) <= self.enough:
            return True
        var next_rr = self.stage.unsafe_ptr().unsafe_load(0)
        ctx.enqueue_function[newton_turn_kernel](
            self.p.unsafe_ptr(), self.r.unsafe_ptr(), Int32(n), next_rr / self.rr,
            grid_dim=(_grid(n), 1, 1), block_dim=(VEC_ELEM_TPB, 1, 1),
        )
        self.rr = next_rr
        return False


# ---------------------------------------------------------------------------
# the solver
# ---------------------------------------------------------------------------


@always_inline
def newton_curvature_queued[SP: Bool, //](ctx: DeviceContext, mut f: GLMWithData[SP], mut x: DeviceBuffer[DType.float32],
                                          mut curv: DeviceBuffer[DType.float32]) raises:
    """The rows' second derivatives at `x` into `curv`: enqueued, NO wait (`min_newton` and a member of several)."""
    f._forward(ctx, x)
    ctx.enqueue_function[newton_curvature_kernel](
        curv.unsafe_ptr(), f.z.unsafe_ptr(), f.sw.unsafe_ptr(), Int32(f.dims.C), Int32(f.n_rows),
        Int32(1) if f.weighted else Int32(0),
        grid_dim=(_grid(f.n_rows), 1, 1), block_dim=(VEC_ELEM_TPB, 1, 1),
    )


def min_newton[SP: Bool, //](
    ctx: DeviceContext,
    param: LBFGSParam,
    mut f: GLMWithData[SP],
    mut x: DeviceBuffer[DType.float32],
    mut fx: Float32,
    mut k: Int,
    exact: Bool,
    history: Int,
) raises -> Int:
    """`x` holds the start and the answer, `fx` the objective there, `k` the Newton steps taken; returns the solvers'
    return code. `exact`: 'newton-cholesky'. `history`: the state's core FitHistory (store_history), 0 for none: the row
    of `min_lbfgs` a step."""
    if param.check_param() != 0:
        raise Error("Newton: invalid parameter (check_param code " + String(param.check_param()) + ")")
    var n = f.dims.n_param
    var xp = ctx.enqueue_create_buffer[DType.float32](n)
    var grad = ctx.enqueue_create_buffer[DType.float32](n)
    var gradp = ctx.enqueue_create_buffer[DType.float32](n)
    var drt = ctx.enqueue_create_buffer[DType.float32](n)
    var curv = ctx.enqueue_create_buffer[DType.float32](f.dims.C * f.n_rows)
    var scalar = ctx.enqueue_create_buffer[DType.float32](4)
    var stage = ctx.enqueue_create_host_buffer[DType.float32](4)
    var steps = NewtonCG(ctx, n)
    var hessian = Optional[NewtonHessian[SP]]()
    if exact:
        hessian = Optional[NewtonHessian[SP]](NewtonHessian[SP](ctx, f))
    var fx_hist = List[Float32](length=max(param.past, 0), fill=Float32(0.0))

    k = 0
    fx = f.evaluate(ctx, x, grad)
    var gnorm = f.grad_norm(ctx, grad)
    if param.past > 0:
        fx_hist[0] = fx
    var retcode = OPT_MAX_ITERS_REACHED
    if lbfgs_converged(param, 0, fx, gnorm, fx_hist):
        retcode = OPT_SUCCESS
    else:
        while k < param.max_iterations:  # driver-loop: over the Newton steps
            k += 1
            copy_vec(ctx, xp, x)
            copy_vec(ctx, gradp, grad)
            var fxp = fx
            newton_curvature_queued(ctx, f, x, curv)
            var solved = False
            if exact:
                solved = hessian.value().direction(ctx, f, curv, grad, drt)
            if not solved:
                steps.direction(ctx, f, curv, grad, drt)
            var step = Float32(1.0)
            var ls_iters = 0
            var fresh = False
            var lsret = ls_backtrack(
                ctx, param, f, fx, x, grad, step, drt, xp, n, scalar, ls_iters, stage, fresh, gradp, False,
            )
            gnorm = f.grad_norm(ctx, grad)
            var stop = update_and_check(
                ctx, param, k, lsret, fx, fxp, gnorm, x, xp, grad, gradp, fx_hist, retcode,
            )
            if history != 0:  # one compare a Newton step, beside its passes over X
                history_at(history)[].add(Float64(fx), Float64(gnorm), Float64(step), Float64(ls_iters))
            if stop:
                break
    ctx.synchronize()  # past every launch that reads the buffers named below
    _ = len(xp)
    _ = len(grad)
    _ = len(gradp)
    _ = len(drt)
    _ = len(curv)
    _ = len(scalar)
    _ = stage.unsafe_ptr()
    _ = len(steps.hp)
    _ = hessian^
    return retcode
