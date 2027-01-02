# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DISCRETE ADJOINTS OF heat, advection AND wave ON THE HOST (lane w1187, 2026-12-30): the same sequence of the same bodies
(pde/pde_rates.mojo) as pde/device/pde_adjoint.mojo, whose module note says what is run and which states are kept. The forward's
steps are the solvers' own (pde/host/pde_host.mojo `host_*_step`). Every step is split across the host's cores in the family's
chunks of points; the loops over steps and sweeps are the method's own order. Over the call's word W (lane w1465), as the device's."""
from core.host_parallel import host_parallelize
from core.width_words import unum
from autograd.solver_node import SolverStates
from pde.pde_body import PdeWords, PDE_BC_DIRICHLET, PDE_BC_NEUMANN, PDE_RED_SUM, PDE_TERM_VALUE, pde_fill_point
from pde.pde_plan import (
    PdeRequest, PdeStepOf, PDE_OP_HEAT_BACKWARD, PDE_OP_ADVECTION_BACKWARD, PDE_OP_WAVE_BACKWARD, PDE_HEAT_EXPLICIT, PDE_HEAT_JACOBI,
    PDE_ADV_UPWIND, PC_G, PC_INV_DIAG, PC_HR0, PC_NU0, PC_H0, PC_Q0, PC_K01, PC_K02, PC_K12, PC_S0, PC_HS0, PC_DT,
)
from pde.pde_rates import (
    pde_edge_take_point, pde_weigh_point, pde_heat_pull_point, pde_jacobi_share_point, pde_jacobi_pull_point, pde_sum_point,
    pde_upwind_pull_point, pde_lax_wendroff_pull_point, pde_wave_pull_point, pde_scale_point,
)
from pde.host.pde_host import (
    PDE_HOST_CHUNK, pde_chunks, pde_host_reduce, _ptr, _list_ptr, _host_copy, host_grid, host_coefficient, host_heat_step,
    host_jacobi_sweep, host_implicit_step, host_upwind_step, host_lax_wendroff_step, host_wave_start, host_leapfrog_step,
    host_coefficient_look,
)
from pde.pde_run import pde_refuse_coefficient


# ---------------------------------------------------------------- the point loops


def _take_edges[W: DType, //](r: PdeStepOf[W], lam: PdeWords[W], taken: PdeWords[W]):
    """The held edges' gradient out of `lam` (nothing under another boundary)."""
    if r.bc != PDE_BC_DIRICHLET:
        return
    var n = r.n
    var gr = host_grid(r)

    def task(c: Int) {imm lam, imm taken, imm n, imm gr}:
        var hi = min(n, (c + 1) * PDE_HOST_CHUNK)
        for j in range(c * PDE_HOST_CHUNK, hi):  # the task's points
            pde_edge_take_point(lam, taken, j, gr)

    host_parallelize(task, pde_chunks(n), 8 * n)


def _weigh[W: DType, //](r: PdeStepOf[W], v: PdeWords[W], dst: PdeWords[W], inverse: Bool):
    var n = r.n
    var gr = host_grid(r)

    def task(c: Int) {imm v, imm dst, imm n, imm gr, imm inverse}:
        var hi = min(n, (c + 1) * PDE_HOST_CHUNK)
        for j in range(c * PDE_HOST_CHUNK, hi):  # the task's points
            pde_weigh_point(v, dst, j, gr, inverse)

    host_parallelize(task, pde_chunks(n), 8 * n)


def _sum[W: DType, //](a: PdeWords[W], dst: PdeWords[W], n: Int):
    def task(c: Int) {imm a, imm dst, imm n}:
        var hi = min(n, (c + 1) * PDE_HOST_CHUNK)
        for j in range(c * PDE_HOST_CHUNK, hi):  # the task's points
            pde_sum_point(a, dst, j)

    host_parallelize(task, pde_chunks(n), 2 * n)


def _clear[W: DType, //](dst: PdeWords[W], n: Int):
    """n zeros."""
    def task(c: Int) {imm dst, imm n}:
        var hi = min(n, (c + 1) * PDE_HOST_CHUNK)
        for j in range(c * PDE_HOST_CHUNK, hi):  # the task's points
            pde_fill_point(dst, j, unum[W, 0.0]())

    host_parallelize(task, pde_chunks(n), n)


def _scale[W: DType, //](src: PdeWords[W], dst: PdeWords[W], n: Int, factor: Scalar[W]):
    def task(c: Int) {imm src, imm dst, imm n, imm factor}:
        var hi = min(n, (c + 1) * PDE_HOST_CHUNK)
        for j in range(c * PDE_HOST_CHUNK, hi):  # the task's points
            pde_scale_point(src, dst, j, factor)

    host_parallelize(task, pde_chunks(n), 2 * n)


def _heat_pull[W: DType, //, varied: Bool](r: PdeStepOf[W], u: PdeWords[W], k: PdeWords[W], lam: PdeWords[W], dst: PdeWords[W],
                                           rate: PdeWords[W]):
    var n = r.n
    var gr = host_grid(r)
    var h0 = r.coef[PC_HR0]
    var h1 = r.coef[PC_HR0 + 1]
    var h2 = r.coef[PC_HR0 + 2]

    def task(c: Int) {imm u, imm k, imm lam, imm dst, imm rate, imm n, imm gr, imm h0, imm h1, imm h2}:
        var hi = min(n, (c + 1) * PDE_HOST_CHUNK)
        for j in range(c * PDE_HOST_CHUNK, hi):  # the task's points
            pde_heat_pull_point[varied](u, k, lam, dst, rate, j, gr, h0, h1, h2)

    host_parallelize(task, pde_chunks(n), 128 * n)


def _jacobi_share[W: DType, //, varied: Bool](r: PdeStepOf[W], mu: PdeWords[W], k: PdeWords[W], share: PdeWords[W],
                                              kept: PdeWords[W]):
    var n = r.n
    var gr = host_grid(r)
    var inv_diag = r.coef[PC_INV_DIAG]
    var h0 = r.coef[PC_HR0]
    var h1 = r.coef[PC_HR0 + 1]
    var h2 = r.coef[PC_HR0 + 2]

    def task(c: Int) {imm mu, imm k, imm share, imm kept, imm n, imm gr, imm inv_diag, imm h0, imm h1, imm h2}:
        var hi = min(n, (c + 1) * PDE_HOST_CHUNK)
        for j in range(c * PDE_HOST_CHUNK, hi):  # the task's points
            pde_jacobi_share_point[varied](mu, k, share, kept, j, gr, inv_diag, h0, h1, h2)

    host_parallelize(task, pde_chunks(n), 32 * n)


def _jacobi_pull[W: DType, //, varied: Bool](r: PdeStepOf[W], x: PdeWords[W], y: PdeWords[W], k: PdeWords[W], share: PdeWords[W],
                                             dst: PdeWords[W], rate: PdeWords[W]):
    var n = r.n
    var gr = host_grid(r)
    var h0 = r.coef[PC_HR0]
    var h1 = r.coef[PC_HR0 + 1]
    var h2 = r.coef[PC_HR0 + 2]

    def task(c: Int) {imm x, imm y, imm k, imm share, imm dst, imm rate, imm n, imm gr, imm h0, imm h1, imm h2}:
        var hi = min(n, (c + 1) * PDE_HOST_CHUNK)
        for j in range(c * PDE_HOST_CHUNK, hi):  # the task's points
            pde_jacobi_pull_point[varied](x, y, k, share, dst, rate, j, gr, h0, h1, h2)

    host_parallelize(task, pde_chunks(n), 128 * n)


def _upwind_pull[W: DType, //, varied: Bool](r: PdeStepOf[W], u: PdeWords[W], k: PdeWords[W], lam: PdeWords[W], dst: PdeWords[W],
                                             rate: PdeWords[W]):
    var n = r.n
    var gr = host_grid(r)
    var plane = r.plane
    var nu0 = r.coef[PC_NU0]
    var nu1 = r.coef[PC_NU0 + 1]
    var nu2 = r.coef[PC_NU0 + 2]

    def task(c: Int) {imm u, imm k, imm lam, imm dst, imm rate, imm n, imm gr, imm plane, imm nu0, imm nu1, imm nu2}:
        var hi = min(n, (c + 1) * PDE_HOST_CHUNK)
        for j in range(c * PDE_HOST_CHUNK, hi):  # the task's points
            pde_upwind_pull_point[varied](u, k, lam, dst, rate, j, gr, plane, nu0, nu1, nu2)

    host_parallelize(task, pde_chunks(n), 64 * n)


def _lax_wendroff_pull[W: DType, //](r: PdeStepOf[W], u: PdeWords[W], lam: PdeWords[W], dst: PdeWords[W], rate: PdeWords[W]):
    var n = r.n
    var gr = host_grid(r)
    var nu0 = r.coef[PC_NU0]
    var nu1 = r.coef[PC_NU0 + 1]
    var nu2 = r.coef[PC_NU0 + 2]
    var h0 = r.coef[PC_H0]
    var h1 = r.coef[PC_H0 + 1]
    var h2 = r.coef[PC_H0 + 2]
    var q0 = r.coef[PC_Q0]
    var q1 = r.coef[PC_Q0 + 1]
    var q2 = r.coef[PC_Q0 + 2]
    var k01 = r.coef[PC_K01]
    var k02 = r.coef[PC_K02]
    var k12 = r.coef[PC_K12]

    def task(c: Int) {imm u, imm lam, imm dst, imm rate, imm n, imm gr, imm nu0, imm nu1, imm nu2, imm h0, imm h1, imm h2,
                      imm q0, imm q1, imm q2, imm k01, imm k02, imm k12}:
        var hi = min(n, (c + 1) * PDE_HOST_CHUNK)
        for j in range(c * PDE_HOST_CHUNK, hi):  # the task's points
            pde_lax_wendroff_pull_point(u, lam, dst, rate, j, gr, nu0, nu1, nu2, h0, h1, h2, q0, q1, q2, k01, k02, k12)

    host_parallelize(task, pde_chunks(n), 256 * n)


def _wave_pull[W: DType, //, varied: Bool, start: Bool](r: PdeStepOf[W], u: PdeWords[W], k: PdeWords[W], lam: PdeWords[W],
                                                        old: PdeWords[W], dst: PdeWords[W], rate: PdeWords[W]):
    var n = r.n
    var gr = host_grid(r)
    var at = PC_HS0 if start else PC_S0
    var s0 = r.coef[at]
    var s1 = r.coef[at + 1]
    var s2 = r.coef[at + 2]

    def task(c: Int) {imm u, imm k, imm lam, imm old, imm dst, imm rate, imm n, imm gr, imm s0, imm s1, imm s2}:
        var hi = min(n, (c + 1) * PDE_HOST_CHUNK)
        for j in range(c * PDE_HOST_CHUNK, hi):  # the task's points
            pde_wave_pull_point[varied, start](u, k, lam, old, dst, rate, j, gr, s0, s1, s2)

    host_parallelize(task, pde_chunks(n), 128 * n)


# ---------------------------------------------------------------- the run


struct _Pull[W: DType](Movable):
    """The words of one backward (pde/device/pde_adjoint.mojo `_Pull`: the same fields)."""
    var states: List[Scalar[Self.W]]
    var kept: List[Scalar[Self.W]]
    var lam: List[Scalar[Self.W]]
    var taken: List[Scalar[Self.W]]
    var velocity: List[Scalar[Self.W]]
    var work: List[Scalar[Self.W]]
    var sweeps: List[Scalar[Self.W]]
    var n: Int
    var walks: Bool  # False: no state of the forward is read (pde/pde_plan.mojo `PdeRequest.states`)

    def __init__(out self, r: PdeRequest, held: SolverStates):
        var n = r.size()
        var waves = r.op == PDE_OP_WAVE_BACKWARD
        var solves = r.op == PDE_OP_HEAT_BACKWARD and r.scheme != PDE_HEAT_EXPLICIT
        var sweeps = solves and r.scheme == PDE_HEAT_JACOBI
        self.walks = held.walks
        var none = unum[Self.W, 0.0]()
        self.states = List[Scalar[Self.W]](length=held.window() * n, fill=none)
        self.kept = List[Scalar[Self.W]](length=held.kept() * n, fill=none)
        self.lam = List[Scalar[Self.W]](length=3 * n, fill=none)
        self.taken = List[Scalar[Self.W]](length=n, fill=none)
        self.velocity = List[Scalar[Self.W]](length=n if waves and r.in1 == 0 else 1, fill=none)
        self.work = List[Scalar[Self.W]](length=4 * n if solves else 1, fill=none)
        self.sweeps = List[Scalar[Self.W]](length=(r.iters + 3) * n if sweeps else 1, fill=none)
        self.n = n

    def state(mut self, m: Int) -> PdeWords[Self.W]:
        """State u_(c + m) of the segment that starts at step c (m from -1); where no state is read, the one field the
        transposed steps are handed (pde/device/pde_adjoint.mojo `_Pull.state`)."""
        return _list_ptr(self.states).unsafe_offset(((m + 1) if self.walks else 1) * self.n)

    def adjoint(mut self, which: Int) -> PdeWords[Self.W]:
        return _list_ptr(self.lam).unsafe_offset(which * self.n)


def _solve[W: DType, //, varied: Bool](r: PdeStepOf[W], k: PdeWords[W], mut w: _Pull[W], rhs: PdeWords[W], dst: PdeWords[W],
                                       g: Scalar[W]):
    """One implicit step from `rhs` with the held value g, into `dst`."""
    var x = _list_ptr(w.work)
    var y = x.unsafe_offset(w.n)
    var p = x.unsafe_offset(2 * w.n)
    var q = x.unsafe_offset(3 * w.n)
    host_implicit_step[varied, False](r, k, k, rhs, x, y, p, q, g)
    _host_copy(x, dst, w.n)


def _advance[W: DType, //, varied: Bool](r: PdeStepOf[W], k: PdeWords[W], vel: PdeWords[W], mut w: _Pull[W], step: Int, m: Int):
    """State m + 1 of the segment from state m (the wave: and m - 1): step number `step` of the solver."""
    var src = w.state(m)
    var dst = w.state(m + 1)
    if r.op == PDE_OP_HEAT_BACKWARD:
        if r.scheme != PDE_HEAT_EXPLICIT:
            _solve[varied](r, k, w, src, dst, r.coef[PC_G])
        else:
            host_heat_step[varied, False](r, k, k, src, dst)
    elif r.op == PDE_OP_ADVECTION_BACKWARD:
        if r.scheme == PDE_ADV_UPWIND:
            host_upwind_step[varied, False](r, k, k, 0, src, dst)
        else:
            host_lax_wendroff_step(r, src, dst)
    elif step == 0:
        host_wave_start[varied, False](r, k, k, src, vel, dst)
    else:
        var before = w.state(m - 1)
        host_leapfrog_step[varied](r, k, before, src, dst)


def _pull_sweeps[W: DType, //, varied: Bool](r: PdeStepOf[W], k: PdeWords[W], mut w: _Pull[W], rate: PdeWords[W], m: Int, at: Int):
    """The transpose of one Jacobi step from state m; the adjoint is field `at` before and after."""
    var n = w.n
    var b = w.state(m)
    var x = _list_ptr(w.sweeps)
    var share = x.unsafe_offset((r.iters + 1) * n)
    var rhs = x.unsafe_offset((r.iters + 2) * n)
    # (lane w1224: the iterates feed the rates' gradient alone; where it is not asked the sweeps are not run again and the
    # pulls read the iterates' words as they were made, zeros: pde/device/pde_adjoint.mojo `_pull_sweeps`)
    var sweeps_made = r.iters if w.walks else 0
    if w.walks:
        _host_copy(b, x, n)
    for q in range(sweeps_made):  # driver-loop: over the fixed Jacobi sweeps
        host_jacobi_sweep[varied, False](r, k, k, b, x.unsafe_offset(q * n), x.unsafe_offset((q + 1) * n), r.coef[PC_G])
    _clear(rhs, n)
    var lam = w.adjoint(at)
    var taken = _list_ptr(w.taken)
    for back in range(r.iters):  # driver-loop: over the sweeps, the last first
        var q = r.iters - 1 - back
        _take_edges(r, lam, taken)
        _jacobi_share[varied](r, lam, k, share, rhs)
        _jacobi_pull[varied](r, x.unsafe_offset(q * n), x.unsafe_offset((q + 1) * n), k, share, lam, rate)
    # (the first iterate is the right-hand side itself)
    _sum(rhs, lam, n)


def _pull_step[W: DType, //, varied: Bool](r: PdeStepOf[W], k: PdeWords[W], mut w: _Pull[W], rate: PdeWords[W], of_v: PdeWords[W],
                                           step: Int, m: Int, mut at: Int):
    """The adjoint of step `step`, from state m of the segment (pde/device/pde_adjoint.mojo `_pull_step`: the same fields in
    the same ring)."""
    var taken = _list_ptr(w.taken)
    var lam = w.adjoint(at)
    var then = (at + 2) % 3
    var dst = w.adjoint(then)
    var u = w.state(m)
    if r.op == PDE_OP_WAVE_BACKWARD:
        var old = w.adjoint((at + 1) % 3)
        _take_edges(r, lam, taken)
        if step == 0:
            _scale(lam, of_v, w.n, r.coef[PC_DT])  # u_1 = u_0 + dt v0 + ..
            _wave_pull[varied, True](r, u, k, lam, old, dst, rate)
        else:
            _wave_pull[varied, False](r, u, k, lam, old, dst, rate)
        at = then
        return
    if r.op == PDE_OP_HEAT_BACKWARD and r.scheme == PDE_HEAT_JACOBI:
        _pull_sweeps[varied](r, k, w, rate, m, at)
        return
    _take_edges(r, lam, taken)
    if r.op == PDE_OP_HEAT_BACKWARD and r.scheme == PDE_HEAT_EXPLICIT:
        _heat_pull[varied](r, u, k, lam, dst, rate)
    elif r.op == PDE_OP_HEAT_BACKWARD:
        # A' w = lam by w = T A^-1 T^-1 lam; the rates' gradient is read at the state the step answered
        var spare = w.adjoint((at + 1) % 3)
        if r.bc == PDE_BC_NEUMANN:
            _weigh(r, lam, spare, True)
            _solve[varied](r, k, w, spare, lam, unum[W, 0.0]())
            _weigh(r, lam, dst, False)
        else:
            _solve[varied](r, k, w, lam, dst, unum[W, 0.0]())
        var after = w.state(m + 1)
        _heat_pull[varied](r, after, k, dst, spare, rate)
        _take_edges(r, spare, taken)  # (what the held value gets through its neighbours' rows)
    elif r.scheme == PDE_ADV_UPWIND:
        _upwind_pull[varied](r, u, k, lam, dst, rate)
    else:
        _lax_wendroff_pull(r, u, lam, dst, rate)
    at = then


def _pull[varied: Bool, W: DType](r: PdeRequest) raises:
    """The whole backward (pde/device/pde_adjoint.mojo THE STATES)."""
    var n = r.size()
    var waves = r.op == PDE_OP_WAVE_BACKWARD
    # (lane w1224: the one arithmetic of every solver's node, autograd/solver_node.mojo; the device's `_pull` says the rest)
    var held = r.states()
    var walks = held.walks
    var stride = held.stride()
    var segments = held.segments()
    var w = _Pull[W](r, held)
    var width = held.width
    var u0 = _ptr[W](r.in0)
    var k = host_coefficient(r, u0)
    var now = r.step[W]()
    comptime if varied:
        if r.steps > 0:  # (the look at the field, which a backward of one explicit step reads in no forward step)
            var marks = List[Scalar[W]](length=1, fill=unum[W, 0.0]())
            host_coefficient_look(now, k, _list_ptr(marks), r.planes)
            pde_refuse_coefficient(marks[0], r.op)
            _ = len(marks)
    var vel = _list_ptr(w.velocity)
    if r.in1 != 0:
        vel = _ptr[W](r.in1)
    # the rates' planes and v0's gradient are made in the answer's own words, which start at 0
    var rate = _ptr[W](r.out2)
    for a in range(r.rank):  # driver-loop: over the grid's axes
        _clear(rate.unsafe_offset(a * n), n)
    var of_v = rate
    if waves:
        of_v = _ptr[W](r.out1)
        _clear(of_v, n)
    var kept = _list_ptr(w.kept)
    _host_copy(u0, kept, n)
    _host_copy(_ptr[W](r.grad), w.adjoint(0), n)
    # the first pass: the state every `stride` steps, up to the last segment's start
    _host_copy(u0, w.state(0), n)
    for segment in range(1, segments):  # driver-loop: over the kept states
        for m in range(stride):  # driver-loop: over the segment's steps
            _advance[varied](now, k, vel, w, (segment - 1) * stride + m, m)
        var slot = kept.unsafe_offset(segment * width * n)
        if waves:  # (the one before it first: a stride of 1 has it where the next state goes)
            _host_copy(w.state(stride - 1), slot.unsafe_offset(n), n)
        _host_copy(w.state(stride), slot, n)
        _host_copy(slot, w.state(0), n)
        if waves:
            _host_copy(slot.unsafe_offset(n), w.state(-1), n)
    var solves = r.op == PDE_OP_HEAT_BACKWARD and r.scheme != PDE_HEAT_EXPLICIT and r.scheme != PDE_HEAT_JACOBI
    var at = 0
    for back in range(segments):  # driver-loop: over the segments, the last first
        var segment = segments - 1 - back
        var c = segment * stride
        var count = min(r.steps, c + stride) - c
        if back > 0:
            var slot = kept.unsafe_offset(segment * width * n)
            _host_copy(slot, w.state(0), n)
            if waves and segment > 0:
                _host_copy(slot.unsafe_offset(n), w.state(-1), n)
        # (the last state of a segment is read by the solve's rates alone)
        if walks:
            for m in range(count if solves else count - 1):  # driver-loop: over the segment's steps
                _advance[varied](now, k, vel, w, c + m, m)
        for left in range(count):  # driver-loop: over the segment's steps, the last first
            var m = count - 1 - left
            _pull_step[varied](now, k, w, rate, of_v, c + m, m, at)
    if not walks:  # (the planes hold what the pulls made of the one handed field: not the rates' gradient, which is not asked)
        for a in range(r.rank):  # driver-loop: over the grid's axes
            _clear(rate.unsafe_offset(a * n), n)
    var taken = _list_ptr(w.taken)
    var gr = host_grid(now)
    var of_edge = _ptr[W](r.out_t)
    of_edge[unsafe_offset=0] = pde_host_reduce(PDE_TERM_VALUE, PDE_RED_SUM, taken, taken, n, gr.n0, gr.n1, gr.n2, gr.first, gr.bc,
                                               unum[W, 0.0]())
    _host_copy(w.adjoint(at), _ptr[W](r.out0), n)
    _ = w^


def pde_pull_host(r: PdeRequest) raises:
    """RUN of a backward operation on the host column; the coefficient's kind and the call's word are decided here, once."""
    if r.wide:
        if r.coefficient != 0:
            _pull[True, DType.uint64](r)
        else:
            _pull[False, DType.uint64](r)
    elif r.coefficient != 0:
        _pull[True, DType.float32](r)
    else:
        _pull[False, DType.float32](r)
