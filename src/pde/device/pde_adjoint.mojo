# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DISCRETE ADJOINTS OF heat, advection AND wave ON THE DEVICE (lane w1187, 2026-12-30; the bodies are pde/pde_rates.mojo's,
the host column pde/host/pde_adjoint_host.mojo, the same sequence of the same bodies). `pde_pull_device` answers, for the loss's
gradient `grad` in the field after the steps, its gradients in u0 (and v0), in the rate of every axis at every point, and in the
boundary value.

THE STATES. A pull at step n reads the forward's u_n, so the states are walked backward: every k-th one is kept on the first pass
(k: `PdeRequest.states`, the stride every solver's node has, autograd/solver_node.mojo: the caller's checkpoint_every, else
the least whole number whose square reaches the step count), and the k between two kept ones are made again when
their turn comes, by the solver's own step (`_advance`), word for word. At most S / k + k + 2 fields of states are held (the wave,
whose step reads two, keeps pairs), and the forward runs less than twice. Nothing here grows with the step count but that.
WHAT READS A STATE is the rates' gradient alone: the gradient in the start field goes back by the steps' transposes, which
read the coefficient and the adjoint (pde/pde_rates.mojo: each pull's `dst`). So where the rates' gradient is not asked
(u0_only; lane w1224) no state is kept and no step is made again: the pulls run as they are, handed one field for the state,
and the planes they add into are cleared before they are answered. The start field's gradient is the same words.
  explicit heat, upwind, Lax-Wendroff   the transpose of the step
  implicit heat, 'cg'                   the implicit function theorem: one more solve with the same operator, symmetric but for the
                                        trapezoid's weights of the mirrored boundary, on the incoming gradient
  implicit heat, 'jacobi'               the transpose of each sweep, over the sweeps' own iterates (iterations + 1 fields)
  wave                                  the leapfrog's transpose, itself a leapfrog, on three fields
One upload, one download, the loops over steps and sweeps the method's own; the scalar is the family's reduction tree.
THE WORD W of the call (lane w1465; pde/pde_plan.mojo A FLOAT64 CALL), as the solvers': chosen once (`pde_pull_device`)."""
from max.gpu.host import DeviceBuffer, DeviceContext
from autograd.solver_node import SolverStates
from core.launch_words import launch_tid as _gid
from core.neural_context import process_ctx
from core.session_queue import FFT_CTX_SLOT
from core.width_words import unum
from pde.pde_body import PdeWords, PDE_BC_DIRICHLET, PDE_BC_NEUMANN, PDE_RED_SUM, PDE_TERM_VALUE
from pde.pde_plan import (
    PdeRequest, PdeStepOf, PDE_OP_HEAT_BACKWARD, PDE_OP_ADVECTION_BACKWARD, PDE_OP_WAVE_BACKWARD, PDE_HEAT_EXPLICIT, PDE_HEAT_JACOBI,
    PDE_ADV_UPWIND, PDE_GRAD_BIT, PC_R0, PC_G, PC_INV_DIAG, PC_HR0, PC_NU0, PC_H0, PC_Q0, PC_K01, PC_K02, PC_K12, PC_S0,
    PC_HS0, PC_DT,
)
from pde.pde_rates import (
    pde_edge_take_point, pde_weigh_point, pde_heat_pull_point, pde_jacobi_share_point, pde_jacobi_pull_point, pde_sum_point,
    pde_upwind_pull_point, pde_lax_wendroff_pull_point, pde_wave_pull_point, pde_scale_point,
)
from pde.device.pde_device import (
    PDE_TPB, PDE_SCALARS, pde_copy_kernel, pde_fill_kernel, pde_heat_kernel, pde_jacobi_kernel, pde_upwind_kernel,
    pde_lax_wendroff_kernel, pde_wave_start_kernel, pde_leapfrog_kernel, _grid, _blocks, _p, _input, _answer, _download,
    _reduce1, _coefficient, _velocity, _implicit_step, _marked, _refused,
)
from pde.pde_run import pde_signed
from pde.device.pde_varied import (
    pde_coefficient_look_kernel,
    pde_grid_of, pde_heat_varied_kernel, pde_varied_jacobi_kernel, pde_upwind_varied_kernel, pde_wave_varied_start_kernel,
    pde_leapfrog_varied_kernel,
)


# ---------------------------------------------------------------- the point kernels


def pde_edge_take_kernel[W: DType](lam: PdeWords[W], taken: PdeWords[W], total: Int32, n0: Int32, n1: Int32, n2: Int32,
                                   first: Int32, bc: Int32):
    var j = _gid()
    if j >= Int(total):
        return
    pde_edge_take_point(lam, taken, j, pde_grid_of(n0, n1, n2, first, bc))


def pde_weigh_kernel[W: DType](v: PdeWords[W], dst: PdeWords[W], total: Int32, n0: Int32, n1: Int32, n2: Int32, first: Int32,
                               bc: Int32, inverse: Int32):
    var j = _gid()
    if j >= Int(total):
        return
    pde_weigh_point(v, dst, j, pde_grid_of(n0, n1, n2, first, bc), inverse != 0)


def pde_sum_kernel[W: DType](a: PdeWords[W], dst: PdeWords[W], total: Int32):
    var j = _gid()
    if j >= Int(total):
        return
    pde_sum_point(a, dst, j)


def pde_scale_kernel[W: DType](src: PdeWords[W], dst: PdeWords[W], total: Int32, factor: Scalar[W]):
    var j = _gid()
    if j >= Int(total):
        return
    pde_scale_point(src, dst, j, factor)


def pde_heat_pull_kernel[varied: Bool, W: DType](u: PdeWords[W], k: PdeWords[W], lam: PdeWords[W], dst: PdeWords[W],
                                                 rate: PdeWords[W], total: Int32, n0: Int32, n1: Int32, n2: Int32, first: Int32,
                                                 bc: Int32, h0: Scalar[W], h1: Scalar[W], h2: Scalar[W]):
    var j = _gid()
    if j >= Int(total):
        return
    pde_heat_pull_point[varied](u, k, lam, dst, rate, j, pde_grid_of(n0, n1, n2, first, bc), h0, h1, h2)


def pde_jacobi_share_kernel[varied: Bool, W: DType](mu: PdeWords[W], k: PdeWords[W], share: PdeWords[W], kept: PdeWords[W],
                                                    total: Int32, n0: Int32, n1: Int32, n2: Int32, first: Int32, bc: Int32,
                                                    inv_diag: Scalar[W], h0: Scalar[W], h1: Scalar[W], h2: Scalar[W]):
    var j = _gid()
    if j >= Int(total):
        return
    pde_jacobi_share_point[varied](mu, k, share, kept, j, pde_grid_of(n0, n1, n2, first, bc), inv_diag, h0, h1, h2)


def pde_jacobi_pull_kernel[varied: Bool, W: DType](x: PdeWords[W], y: PdeWords[W], k: PdeWords[W], share: PdeWords[W],
                                                   dst: PdeWords[W], rate: PdeWords[W], total: Int32, n0: Int32, n1: Int32,
                                                   n2: Int32, first: Int32, bc: Int32, h0: Scalar[W], h1: Scalar[W],
                                                   h2: Scalar[W]):
    var j = _gid()
    if j >= Int(total):
        return
    pde_jacobi_pull_point[varied](x, y, k, share, dst, rate, j, pde_grid_of(n0, n1, n2, first, bc), h0, h1, h2)


def pde_upwind_pull_kernel[varied: Bool, W: DType](u: PdeWords[W], k: PdeWords[W], lam: PdeWords[W], dst: PdeWords[W],
                                                   rate: PdeWords[W], total: Int32, n0: Int32, n1: Int32, n2: Int32,
                                                   first: Int32, bc: Int32, plane: Int32, nu0: Scalar[W], nu1: Scalar[W],
                                                   nu2: Scalar[W]):
    var j = _gid()
    if j >= Int(total):
        return
    pde_upwind_pull_point[varied](u, k, lam, dst, rate, j, pde_grid_of(n0, n1, n2, first, bc), Int(plane), nu0, nu1, nu2)


def pde_lax_wendroff_pull_kernel[W: DType](u: PdeWords[W], lam: PdeWords[W], dst: PdeWords[W], rate: PdeWords[W], total: Int32,
                                           n0: Int32, n1: Int32, n2: Int32, first: Int32, bc: Int32, nu0: Scalar[W],
                                           nu1: Scalar[W], nu2: Scalar[W], h0: Scalar[W], h1: Scalar[W], h2: Scalar[W],
                                           q0: Scalar[W], q1: Scalar[W], q2: Scalar[W], k01: Scalar[W], k02: Scalar[W],
                                           k12: Scalar[W]):
    var j = _gid()
    if j >= Int(total):
        return
    pde_lax_wendroff_pull_point(u, lam, dst, rate, j, pde_grid_of(n0, n1, n2, first, bc), nu0, nu1, nu2, h0, h1, h2, q0, q1,
                                q2, k01, k02, k12)


def pde_wave_pull_kernel[varied: Bool, start: Bool, W: DType](u: PdeWords[W], k: PdeWords[W], lam: PdeWords[W], old: PdeWords[W],
                                                              dst: PdeWords[W], rate: PdeWords[W], total: Int32, n0: Int32,
                                                              n1: Int32, n2: Int32, first: Int32, bc: Int32, s0: Scalar[W],
                                                              s1: Scalar[W], s2: Scalar[W]):
    var j = _gid()
    if j >= Int(total):
        return
    pde_wave_pull_point[varied, start](u, k, lam, old, dst, rate, j, pde_grid_of(n0, n1, n2, first, bc), s0, s1, s2)


# ---------------------------------------------------------------- the run


struct _Pull[W: DType](Movable):
    """The buffers of one backward, in the word W of the call, and its launches' numbers."""
    var states: DeviceBuffer[Self.W]   # the fields made again: u_(c-1), u_c, .., u_(c+k)
    var kept: DeviceBuffer[Self.W]     # the kept fields (the wave: each with the one before it)
    var lam: DeviceBuffer[Self.W]      # three fields the adjoint is made in, then (the wave) v0's gradient
    var rate: DeviceBuffer[Self.W]     # a plane an axis
    var taken: DeviceBuffer[Self.W]    # the held edges' gradient, a field
    var coefficient: DeviceBuffer[Self.W]
    var velocity: DeviceBuffer[Self.W]
    var work: DeviceBuffer[Self.W]     # the implicit step's four fields
    var sweeps: DeviceBuffer[Self.W]   # Jacobi's iterates, then its share and right-hand side
    var scalars: DeviceBuffer[Self.W]
    var l1: DeviceBuffer[Self.W]
    var l2: DeviceBuffer[Self.W]
    var mark: DeviceBuffer[Self.W]     # the word the look at a coefficient field leaves
    var s: PdeStepOf[Self.W]                  # the request's numbers, read once
    var n: Int
    var grid: Int
    var total: Int32
    var n0: Int32
    var n1: Int32
    var n2: Int32
    var first: Int32
    var bc: Int32
    var walks: Bool                           # False: no state of the forward is read (`PdeRequest.states`)

    def __init__(out self, ctx: DeviceContext, r: PdeRequest, varied: Bool, held: SolverStates) raises:
        var n = r.size()
        var waves = r.op == PDE_OP_WAVE_BACKWARD
        var solves = r.op == PDE_OP_HEAT_BACKWARD and r.scheme != PDE_HEAT_EXPLICIT
        var sweeps = solves and r.scheme == PDE_HEAT_JACOBI
        self.walks = held.walks
        self.states = ctx.enqueue_create_buffer[Self.W](held.window() * n)
        self.kept = ctx.enqueue_create_buffer[Self.W](held.kept() * n)
        self.lam = ctx.enqueue_create_buffer[Self.W]((4 if waves else 3) * n)
        self.rate = ctx.enqueue_create_buffer[Self.W](r.rank * n)
        self.taken = ctx.enqueue_create_buffer[Self.W](n)
        if varied:
            self.coefficient = _coefficient[Self.W](ctx, r)
        else:
            self.coefficient = ctx.enqueue_create_buffer[Self.W](1)  # (never read: a compile-time word)
        if waves:
            self.velocity = _velocity[Self.W](ctx, r, n)
        else:
            self.velocity = ctx.enqueue_create_buffer[Self.W](1)
        self.work = ctx.enqueue_create_buffer[Self.W](4 * n if solves else 1)
        self.sweeps = ctx.enqueue_create_buffer[Self.W]((r.iters + 3) * n if sweeps else 1)
        self.scalars = ctx.enqueue_create_buffer[Self.W](PDE_SCALARS)
        self.l1 = ctx.enqueue_create_buffer[Self.W](_blocks(n))
        self.l2 = ctx.enqueue_create_buffer[Self.W](_blocks(n))
        if varied:
            self.mark = _marked[Self.W](ctx)
        else:
            self.mark = ctx.enqueue_create_buffer[Self.W](1)  # (never read)
        self.s = r.step[Self.W]()
        self.n = n
        self.grid = _grid(n)
        self.total = Int32(n)
        self.n0 = Int32(r.n0)
        self.n1 = Int32(r.n1)
        self.n2 = Int32(r.n2)
        self.first = Int32(r.first())
        self.bc = Int32(r.bc)

    def state(mut self, m: Int) -> PdeWords[Self.W]:
        """State u_(c + m) of the segment that starts at step c (m from -1). Where no state is read (`walks` False) every
        m names the one field the transposed steps are handed: the start field's copy, whose words reach the rates'
        planes alone, which are cleared before they are answered."""
        return _p(self.states).unsafe_offset(((m + 1) if self.walks else 1) * self.n)

    def adjoint(mut self, which: Int) -> PdeWords[Self.W]:
        return _p(self.lam).unsafe_offset(which * self.n)


def _copy[W: DType, //](ctx: DeviceContext, n: Int, src: PdeWords[W], dst: PdeWords[W]) raises:
    ctx.enqueue_function[pde_copy_kernel[W]](src, dst, Int32(n), grid_dim=(_grid(n), 1, 1), block_dim=(PDE_TPB, 1, 1))


def _zeros[W: DType, //](ctx: DeviceContext, n: Int, dst: PdeWords[W]) raises:
    ctx.enqueue_function[pde_fill_kernel[W]](dst, Int32(n), unum[W, 0.0](), grid_dim=(_grid(n), 1, 1), block_dim=(PDE_TPB, 1, 1))


def _take_edges[W: DType, //](ctx: DeviceContext, w: _Pull[W], lam: PdeWords[W], taken: PdeWords[W]) raises:
    """The held edges' gradient out of `lam` (no launch under another boundary)."""
    if w.s.bc != PDE_BC_DIRICHLET:
        return
    ctx.enqueue_function[pde_edge_take_kernel[W]](
        lam, taken, w.total, w.n0, w.n1, w.n2, w.first, w.bc, grid_dim=(w.grid, 1, 1), block_dim=(PDE_TPB, 1, 1),
    )


def _weigh[W: DType, //](ctx: DeviceContext, w: _Pull[W], v: PdeWords[W], dst: PdeWords[W], inverse: Bool) raises:
    ctx.enqueue_function[pde_weigh_kernel[W]](
        v, dst, w.total, w.n0, w.n1, w.n2, w.first, w.bc, Int32(1 if inverse else 0),
        grid_dim=(w.grid, 1, 1), block_dim=(PDE_TPB, 1, 1),
    )


def _solve[W: DType, //, varied: Bool](ctx: DeviceContext, r: PdeRequest, mut w: _Pull[W], rhs: PdeWords[W], dst: PdeWords[W],
                                       g: Scalar[W]) raises:
    """One implicit step from `rhs` with the held value g, into `dst`."""
    var x = _p(w.work)
    var y = x.unsafe_offset(w.n)
    var p = x.unsafe_offset(2 * w.n)
    var q = x.unsafe_offset(3 * w.n)
    var k = _p(w.coefficient)
    var numbers = w.s
    _implicit_step[varied, False](ctx, r, numbers, k, k, rhs, x, y, p, q, _p(w.scalars), _p(w.l1), _p(w.l2), g)
    _copy(ctx, w.n, x, dst)


def _advance[W: DType, //, varied: Bool](ctx: DeviceContext, r: PdeRequest, mut w: _Pull[W], step: Int, m: Int) raises:
    """State m + 1 of the segment from state m (the wave: and m - 1): step number `step` of the solver, its own kernels."""
    var src = w.state(m)
    var dst = w.state(m + 1)
    var k = _p(w.coefficient)
    var s = w.s
    var g = s.coef[PC_G]
    if s.op == PDE_OP_HEAT_BACKWARD:
        if s.scheme != PDE_HEAT_EXPLICIT:
            _solve[varied](ctx, r, w, src, dst, g)
            return
        comptime if varied:
            ctx.enqueue_function[pde_heat_varied_kernel[W]](
                src, k, dst, w.total, w.n0, w.n1, w.n2, w.first, w.bc, g, s.coef[PC_HR0], s.coef[PC_HR0 + 1],
                s.coef[PC_HR0 + 2], grid_dim=(w.grid, 1, 1), block_dim=(PDE_TPB, 1, 1),
            )
        else:
            ctx.enqueue_function[pde_heat_kernel[W]](
                src, dst, w.total, w.n0, w.n1, w.n2, w.first, w.bc, g, s.coef[PC_R0], s.coef[PC_R0 + 1], s.coef[PC_R0 + 2],
                grid_dim=(w.grid, 1, 1), block_dim=(PDE_TPB, 1, 1),
            )
    elif s.op == PDE_OP_ADVECTION_BACKWARD:
        comptime if varied:
            ctx.enqueue_function[pde_upwind_varied_kernel[W]](
                src, k, dst, w.total, w.n0, w.n1, w.n2, w.first, w.bc, g, Int32(s.plane), s.coef[PC_NU0],
                s.coef[PC_NU0 + 1], s.coef[PC_NU0 + 2], grid_dim=(w.grid, 1, 1), block_dim=(PDE_TPB, 1, 1),
            )
        else:
            if s.scheme == PDE_ADV_UPWIND:
                ctx.enqueue_function[pde_upwind_kernel[W]](
                    src, dst, w.total, w.n0, w.n1, w.n2, w.first, w.bc, g, s.coef[PC_NU0], s.coef[PC_NU0 + 1],
                    s.coef[PC_NU0 + 2], grid_dim=(w.grid, 1, 1), block_dim=(PDE_TPB, 1, 1),
                )
            else:
                ctx.enqueue_function[pde_lax_wendroff_kernel[W]](
                    src, dst, w.total, w.n0, w.n1, w.n2, w.first, w.bc, g, s.coef[PC_H0], s.coef[PC_H0 + 1],
                    s.coef[PC_H0 + 2], s.coef[PC_Q0], s.coef[PC_Q0 + 1], s.coef[PC_Q0 + 2], s.coef[PC_K01], s.coef[PC_K02],
                    s.coef[PC_K12], grid_dim=(w.grid, 1, 1), block_dim=(PDE_TPB, 1, 1),
                )
    elif step == 0:
        comptime if varied:
            ctx.enqueue_function[pde_wave_varied_start_kernel[W]](
                src, _p(w.velocity), k, dst, w.total, w.n0, w.n1, w.n2, w.first, w.bc, g, s.coef[PC_DT], s.coef[PC_HS0],
                s.coef[PC_HS0 + 1], s.coef[PC_HS0 + 2], grid_dim=(w.grid, 1, 1), block_dim=(PDE_TPB, 1, 1),
            )
        else:
            ctx.enqueue_function[pde_wave_start_kernel[W]](
                src, _p(w.velocity), dst, w.total, w.n0, w.n1, w.n2, w.first, w.bc, g, s.coef[PC_DT], s.coef[PC_HS0],
                s.coef[PC_HS0 + 1], s.coef[PC_HS0 + 2], grid_dim=(w.grid, 1, 1), block_dim=(PDE_TPB, 1, 1),
            )
    else:
        comptime if varied:
            ctx.enqueue_function[pde_leapfrog_varied_kernel[W]](
                w.state(m - 1), src, k, dst, w.total, w.n0, w.n1, w.n2, w.first, w.bc, g, s.coef[PC_S0], s.coef[PC_S0 + 1],
                s.coef[PC_S0 + 2], grid_dim=(w.grid, 1, 1), block_dim=(PDE_TPB, 1, 1),
            )
        else:
            ctx.enqueue_function[pde_leapfrog_kernel[W]](
                w.state(m - 1), src, dst, w.total, w.n0, w.n1, w.n2, w.first, w.bc, g, s.coef[PC_S0], s.coef[PC_S0 + 1],
                s.coef[PC_S0 + 2], grid_dim=(w.grid, 1, 1), block_dim=(PDE_TPB, 1, 1),
            )


def _pull_sweeps[W: DType, //, varied: Bool](ctx: DeviceContext, mut w: _Pull[W], m: Int, at: Int) raises:
    """The transpose of one Jacobi step from state m: its sweeps again, every iterate kept, then each one's transpose. The
    adjoint is field `at` before and after."""
    var k = _p(w.coefficient)
    var b = w.state(m)
    var x = _p(w.sweeps)
    var iters = w.s.iters
    var share = x.unsafe_offset((iters + 1) * w.n)
    var rhs = x.unsafe_offset((iters + 2) * w.n)
    var g = w.s.coef[PC_G]
    var inv_diag = w.s.coef[PC_INV_DIAG]
    var c0 = w.s.coef[PC_R0]
    var c1 = w.s.coef[PC_R0 + 1]
    var c2 = w.s.coef[PC_R0 + 2]
    var h0 = w.s.coef[PC_HR0]
    var h1 = w.s.coef[PC_HR0 + 1]
    var h2 = w.s.coef[PC_HR0 + 2]
    # (lane w1224: the iterates feed the rates' gradient alone, pde/pde_rates.mojo `pde_jacobi_pull_point`; where it is not
    # asked the sweeps are not run again, and the pulls read the iterates' fields as `_pull` cleared them)
    var sweeps_made = iters if w.walks else 0
    if w.walks:
        _copy(ctx, w.n, b, x)
    for q in range(sweeps_made):  # driver-loop: over the fixed Jacobi sweeps
        var before = x.unsafe_offset(q * w.n)
        var after = x.unsafe_offset((q + 1) * w.n)
        comptime if varied:
            ctx.enqueue_function[pde_varied_jacobi_kernel[W]](
                b, before, k, after, w.total, w.n0, w.n1, w.n2, w.first, w.bc, g, h0, h1, h2,
                grid_dim=(w.grid, 1, 1), block_dim=(PDE_TPB, 1, 1),
            )
        else:
            ctx.enqueue_function[pde_jacobi_kernel[W]](
                b, before, after, w.total, w.n0, w.n1, w.n2, w.first, w.bc, g, inv_diag, c0, c1, c2,
                grid_dim=(w.grid, 1, 1), block_dim=(PDE_TPB, 1, 1),
            )
    _zeros(ctx, w.n, rhs)
    var lam = w.adjoint(at)
    var taken = _p(w.taken)
    for back in range(iters):  # driver-loop: over the sweeps, the last first
        var q = iters - 1 - back
        _take_edges(ctx, w, lam, taken)
        ctx.enqueue_function[pde_jacobi_share_kernel[varied, W]](
            lam, k, share, rhs, w.total, w.n0, w.n1, w.n2, w.first, w.bc, inv_diag, h0, h1, h2,
            grid_dim=(w.grid, 1, 1), block_dim=(PDE_TPB, 1, 1),
        )
        ctx.enqueue_function[pde_jacobi_pull_kernel[varied, W]](
            x.unsafe_offset(q * w.n), x.unsafe_offset((q + 1) * w.n), k, share, lam, _p(w.rate), w.total, w.n0, w.n1, w.n2,
            w.first, w.bc, h0, h1, h2, grid_dim=(w.grid, 1, 1), block_dim=(PDE_TPB, 1, 1),
        )
    # (the first iterate is the right-hand side itself)
    ctx.enqueue_function[pde_sum_kernel[W]](rhs, lam, w.total, grid_dim=(w.grid, 1, 1), block_dim=(PDE_TPB, 1, 1))


def _pull_step[W: DType, //, varied: Bool](ctx: DeviceContext, r: PdeRequest, mut w: _Pull[W], step: Int, m: Int, mut at: Int) raises:
    """The adjoint of step `step`, from state m of the segment: field `at` of the three holds the gradient in the state after it,
    and on return names the gradient in the state before it. The wave: the field after `at` (of the three, in a ring) holds
    the gradient two states on, whose words the next one takes."""
    var k = _p(w.coefficient)
    var rate = _p(w.rate)
    var taken = _p(w.taken)
    var lam = w.adjoint(at)
    var then = (at + 2) % 3
    var dst = w.adjoint(then)
    var s = w.s
    if s.op == PDE_OP_WAVE_BACKWARD:
        var old = w.adjoint((at + 1) % 3)
        _take_edges(ctx, w, lam, taken)
        if step == 0:
            # u_1 = u_0 + dt v0 + ..: v0 gets dt times the gradient in u_1
            var of_v = w.adjoint(3)
            ctx.enqueue_function[pde_scale_kernel[W]](
                lam, of_v, w.total, s.coef[PC_DT], grid_dim=(w.grid, 1, 1), block_dim=(PDE_TPB, 1, 1),
            )
            ctx.enqueue_function[pde_wave_pull_kernel[varied, True, W]](
                w.state(m), k, lam, old, dst, rate, w.total, w.n0, w.n1, w.n2, w.first, w.bc, s.coef[PC_HS0],
                s.coef[PC_HS0 + 1], s.coef[PC_HS0 + 2], grid_dim=(w.grid, 1, 1), block_dim=(PDE_TPB, 1, 1),
            )
        else:
            ctx.enqueue_function[pde_wave_pull_kernel[varied, False, W]](
                w.state(m), k, lam, old, dst, rate, w.total, w.n0, w.n1, w.n2, w.first, w.bc, s.coef[PC_S0],
                s.coef[PC_S0 + 1], s.coef[PC_S0 + 2], grid_dim=(w.grid, 1, 1), block_dim=(PDE_TPB, 1, 1),
            )
        at = then
        return
    if s.op == PDE_OP_HEAT_BACKWARD and s.scheme == PDE_HEAT_JACOBI:
        _pull_sweeps[varied](ctx, w, m, at)
        return
    _take_edges(ctx, w, lam, taken)
    if s.op == PDE_OP_HEAT_BACKWARD:
        var u = w.state(m)
        var solved = lam
        var spare = dst
        if s.scheme != PDE_HEAT_EXPLICIT:
            # A' w = lam: A is symmetric in the trapezoid's weights T, so w = T A^-1 T^-1 lam; and the rates' gradient is
            # read at the state the step answered
            u = w.state(m + 1)
            solved = w.adjoint(then)
            spare = w.adjoint((at + 1) % 3)
            if s.bc == PDE_BC_NEUMANN:
                _weigh(ctx, w, lam, spare, True)
                _solve[varied](ctx, r, w, spare, lam, unum[W, 0.0]())
                _weigh(ctx, w, lam, solved, False)
            else:
                _solve[varied](ctx, r, w, lam, solved, unum[W, 0.0]())
        ctx.enqueue_function[pde_heat_pull_kernel[varied, W]](
            u, k, solved, spare, rate, w.total, w.n0, w.n1, w.n2, w.first, w.bc, s.coef[PC_HR0], s.coef[PC_HR0 + 1],
            s.coef[PC_HR0 + 2], grid_dim=(w.grid, 1, 1), block_dim=(PDE_TPB, 1, 1),
        )
        if s.scheme != PDE_HEAT_EXPLICIT:
            _take_edges(ctx, w, spare, taken)  # (what the held value gets through its neighbours' rows)
    elif varied or s.scheme == PDE_ADV_UPWIND:
        ctx.enqueue_function[pde_upwind_pull_kernel[varied, W]](
            w.state(m), k, lam, dst, rate, w.total, w.n0, w.n1, w.n2, w.first, w.bc, Int32(s.plane), s.coef[PC_NU0],
            s.coef[PC_NU0 + 1], s.coef[PC_NU0 + 2], grid_dim=(w.grid, 1, 1), block_dim=(PDE_TPB, 1, 1),
        )
    else:
        ctx.enqueue_function[pde_lax_wendroff_pull_kernel[W]](
            w.state(m), lam, dst, rate, w.total, w.n0, w.n1, w.n2, w.first, w.bc, s.coef[PC_NU0], s.coef[PC_NU0 + 1],
            s.coef[PC_NU0 + 2], s.coef[PC_H0], s.coef[PC_H0 + 1], s.coef[PC_H0 + 2], s.coef[PC_Q0], s.coef[PC_Q0 + 1],
            s.coef[PC_Q0 + 2], s.coef[PC_K01], s.coef[PC_K02], s.coef[PC_K12],
            grid_dim=(w.grid, 1, 1), block_dim=(PDE_TPB, 1, 1),
        )
    at = then


def _pull[varied: Bool, W: DType](ctx: DeviceContext, r: PdeRequest) raises:
    """The whole backward (module note THE STATES)."""
    var n = r.size()
    var waves = r.op == PDE_OP_WAVE_BACKWARD
    # (lane w1224: the kept states, the window made again and the segments are the one arithmetic of every solver's node,
    # autograd/solver_node.mojo `SolverStates`; this function and the host's each derived their own. `walks` False: the
    # rates' gradient is not asked, and a step's transpose reads no state of the forward: none is kept, none made again)
    var held = r.states()
    var walks = held.walks
    var stride = held.stride()
    var segments = held.segments()
    var w = _Pull[W](ctx, r, varied, held)
    var width = held.width
    if waves and r.in1 == 0:
        _zeros(ctx, n, _p(w.velocity))
    for a in range(r.rank):  # driver-loop: over the grid's axes (a launch counts its points in an Int32)
        _zeros(ctx, n, _p(w.rate).unsafe_offset(a * n))
    _zeros(ctx, n, _p(w.taken))
    if not walks and r.op == PDE_OP_HEAT_BACKWARD and r.scheme == PDE_HEAT_JACOBI:
        for q in range(r.iters + 1):  # driver-loop: over the iterates' fields, once a call (`_pull_sweeps` runs none)
            _zeros(ctx, n, _p(w.sweeps).unsafe_offset(q * n))
    if waves:
        _zeros(ctx, n, w.adjoint(1))  # the gradient past the last state
        _zeros(ctx, n, w.adjoint(3))  # v0's, where no step reads it
    var u0 = _input[W](ctx, r, 0, r.in0, n)
    var grad = _input[W](ctx, r, PDE_GRAD_BIT, r.grad, n)
    comptime if varied:
        if r.steps > 0:  # (the look at the field, which a backward of one explicit step reads in no forward step)
            ctx.enqueue_function[pde_coefficient_look_kernel[W]](
                _p(w.coefficient), _p(w.mark), w.total, Int32(r.planes), Int32(r.plane()), Int32(1 if pde_signed(r.op) else 0),
                grid_dim=(w.grid, 1, 1), block_dim=(PDE_TPB, 1, 1),
            )
    _copy(ctx, n, _p(u0), _p(w.kept))
    _copy(ctx, n, _p(grad), w.adjoint(0))
    # the first pass: the state every `stride` steps, up to the last segment's start
    _copy(ctx, n, _p(u0), w.state(0))
    for segment in range(1, segments):  # driver-loop: over the kept states
        for m in range(stride):  # driver-loop: over the segment's steps
            _advance[varied](ctx, r, w, (segment - 1) * stride + m, m)
        var slot = _p(w.kept).unsafe_offset(segment * width * n)
        if waves:  # (the one before it first: a stride of 1 has it where the next state goes)
            _copy(ctx, n, w.state(stride - 1), slot.unsafe_offset(n))
        _copy(ctx, n, w.state(stride), slot)
        _copy(ctx, n, slot, w.state(0))
        if waves:
            _copy(ctx, n, slot.unsafe_offset(n), w.state(-1))
    var solves = r.op == PDE_OP_HEAT_BACKWARD and r.scheme != PDE_HEAT_EXPLICIT and r.scheme != PDE_HEAT_JACOBI
    var at = 0
    for back in range(segments):  # driver-loop: over the segments, the last first
        var segment = segments - 1 - back
        var c = segment * stride
        var count = min(r.steps, c + stride) - c
        if back > 0:
            var slot = _p(w.kept).unsafe_offset(segment * width * n)
            _copy(ctx, n, slot, w.state(0))
            if waves and segment > 0:
                _copy(ctx, n, slot.unsafe_offset(n), w.state(-1))
        # (the last state of a segment is read by the solve's rates alone)
        if walks:
            for m in range(count if solves else count - 1):  # driver-loop: over the segment's steps
                _advance[varied](ctx, r, w, c + m, m)
        for left in range(count):  # driver-loop: over the segment's steps, the last first
            var m = count - 1 - left
            _pull_step[varied](ctx, r, w, c + m, m, at)
    if not walks:  # (the planes hold what the pulls made of the one handed field: not the rates' gradient, which is not asked)
        for a in range(r.rank):  # driver-loop: over the grid's axes
            _zeros(ctx, n, _p(w.rate).unsafe_offset(a * n))
    _reduce1(ctx, _p(w.taken), n, PDE_TERM_VALUE, PDE_RED_SUM, _p(w.scalars), 0, _p(w.l1), _p(w.l2), r, unum[W, 0.0]())
    comptime if varied:
        _refused(ctx, r, w.mark)
    # the answers: field `at`, v0's field, the rates' planes, the one word
    var of_u0 = w.lam.create_sub_buffer[W](at * n, n)
    _answer(ctx, r, of_u0, n, r.out0)
    if waves:
        var of_v0 = w.lam.create_sub_buffer[W](3 * n, n)
        _answer(ctx, r, of_v0, n, r.out1)
        _ = of_v0^
    _answer(ctx, r, w.rate, r.rank * n, r.out2)
    var of_edge = w.scalars.create_sub_buffer[W](0, 1)
    _download(ctx, of_edge, 1, r.out_t)
    _ = of_u0^
    _ = of_edge^
    _ = u0^
    _ = grad^
    _ = w^


def pde_pull_device(r: PdeRequest) raises:
    """RUN of a backward operation on the device (module note); the coefficient's kind and the call's word are decided here, once."""
    var ctx = process_ctx[FFT_CTX_SLOT]()
    if r.wide:
        if r.coefficient != 0:
            _pull[True, DType.uint64](ctx, r)
        else:
            _pull[False, DType.uint64](ctx, r)
    elif r.coefficient != 0:
        _pull[True, DType.float32](ctx, r)
    else:
        _pull[False, DType.float32](ctx, r)
