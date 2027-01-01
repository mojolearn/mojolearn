# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The typed request of the PDE family (lane nf-pde, 2026-12-01): what RUN reads, on either column.

ONE REQUEST, TWO COLUMNS. The door (bindings/pde_door.mojo) admits the arguments and buffers and writes PDE_WORDS
Int64 words: the operation, the grid, the boundary code, the step and iteration counts, the scheme, the addresses
of up to three inputs and four outputs (memory the door owns for the call), and PDE_COEFS float32 coefficients made
HERE, once, on the host (`pde_request_*` below). Every coefficient a kernel multiplies by is one of these words, so
the device column and the host column read the same words whichever image runs the call. A coefficient is formed
in float64 from the caller's parameters by products and quotients only (no sum a compiler could contract into a
fused multiply-add) and rounded once to float32; the few float32 sums (`diag`) use the pinned flushed adds. No
Python object, no module state.

The words: [0] op, [1] rank, [2..4] n0 n1 n2 (the 3-D grid with leading ones), [5] bc, [6] steps, [7] iterations,
[8] scheme, [9..11] the inputs, [12..14] the outputs, [15] the time output (one float32 word), [16] the
marks of the arrays on the device (lane w912: bit k input k, PDE_STAYS the output fields; 0 for a call of host arrays),
[17] the coefficient field (0: none) and [18] how many planes of the grid it holds (1: one for every axis, or one an axis),
[19] the gradient a backward operation starts from, [20] its stored states' distance in steps (lane w1187; lane w1224: plus
PDE_STATE_ONLY where the gradients in the start fields and the boundary value alone are asked), [21..36] the
coefficients as float32 bits.

A FLOAT64 CALL (lane S10b; `PdeRequest.wide`, the mark PDE_WIDE of [16]): every field and the time are float64, and [21..36] hold the
coefficients as float64 bits, formed as above and not rounded (`diag` by float64 adds). Of the stepping solvers; the backward
operations and the spectral solvers are float32's.

THE BACKWARD OPERATIONS (lane w1187; pde/pde_rates.mojo): the request of the solver they differentiate, with [19] and [20]; the
outputs are the gradients of u0 and v0 ([12], [13]), of the rates ([14], one plane an axis) and of the boundary value ([15]).
"""
from std.memory import bitcast
from checks.numerics import ftz, identical_div
from core.d64_words import D64_ONE, D64_ZERO, dadd, ddiv, dw
from autograd.solver_node import SolverStates, solver_keep, SOLVER_DEFAULT_ROOT, SOLVER_ASKS_STATE, SOLVER_ASKS_PARAMETERS

#: word [20] of a backward's request beside its stride (lane w1224): the rates' gradient is not asked (`PdeRequest.asks`
#: without SOLVER_ASKS_PARAMETERS). Above every stride a request can hold, so the word's layout and count stay
comptime PDE_STATE_ONLY = 1 << 40

comptime PDE_OP_HEAT = 1
comptime PDE_OP_ADVECTION = 2
comptime PDE_OP_WAVE = 3
comptime PDE_OP_SHALLOW_WATER = 4
comptime PDE_OP_POISSON_SPECTRAL = 5
comptime PDE_OP_HEAT_SPECTRAL = 6
comptime PDE_OP_BURGERS_SPECTRAL = 7
#: the discrete adjoints of the first three (lane w1187)
comptime PDE_OP_HEAT_BACKWARD = 8
comptime PDE_OP_ADVECTION_BACKWARD = 9
comptime PDE_OP_WAVE_BACKWARD = 10

comptime PDE_HEAT_EXPLICIT = 0
comptime PDE_HEAT_JACOBI = 1
comptime PDE_HEAT_CG = 2

comptime PDE_ADV_UPWIND = 0
comptime PDE_ADV_LAX_WENDROFF = 1

comptime PDE_SW_FIXED = 0
comptime PDE_SW_ADAPTIVE = 1

comptime PDE_HEAD_WORDS = 21
#: the mark of `there` that says the output fields are device memory
comptime PDE_STAYS = 8
#: the bits of `there` the coefficient field and the incoming gradient have (0 .. 2 are the fields')
comptime PDE_COEFFICIENT_BIT = 4
comptime PDE_GRAD_BIT = 5
#: the mark in the request's words alone that says the call is float64 (`PdeRequest.wide`)
comptime PDE_WIDE = 1 << 6
comptime PDE_COEFS = 16
comptime PDE_WORDS = PDE_HEAD_WORDS + PDE_COEFS

# The coefficient slots, per operation.
# heat: r_a = D dt / dx_a^2, the boundary value, diag = 1 + 2 sum r_a, 1 / diag, r_a / 2 (a face between two cells takes half of
# each one's rate: read with a coefficient field and by the backward)
comptime PC_R0 = 0
comptime PC_G = 3
comptime PC_DIAG = 4
comptime PC_INV_DIAG = 5
comptime PC_HR0 = 6
# advection: nu_a = c_a dt / dx_a, g, h_a = nu_a / 2, q_a = nu_a^2 / 2, k_ab = nu_a nu_b / 4
comptime PC_NU0 = 0
comptime PC_H0 = 4
comptime PC_Q0 = 7
comptime PC_K01 = 10
comptime PC_K02 = 11
comptime PC_K12 = 12
# wave: s_a = (c dt / dx_a)^2, g, hs_a = s_a / 2, dt
comptime PC_S0 = 0
comptime PC_HS0 = 4
comptime PC_DT = 7
# shallow water: g, g / 2, dx, dy, dt (fixed), cfl (adaptive), min(dx, dy)
comptime PC_GRAV = 0
comptime PC_HALF_G = 1
comptime PC_DX = 2
comptime PC_DY = 3
comptime PC_SW_DT = 4
comptime PC_CFL = 5
comptime PC_DMIN = 6
# spectral: kf_a = 2 pi / L_a, D t (heat), dt / 2 and nu dt (Burgers)
comptime PC_KF0 = 0
comptime PC_DT_TOTAL = 3
comptime PC_HALF_DT = 4
comptime PC_NU_DT = 5

comptime _TWO_PI: Float64 = 6.283185307179586476925286766559


#: of a float32 call
comptime PdeStep = PdeStepOf[DType.float32]


@fieldwise_init
struct PdeStepOf[W: DType](ImplicitlyCopyable, Movable):
    """The numbers of a request its steps read, as one value: made once a call, before the first step (`PdeRequest.step`), so that
    no step goes back to the request's list."""
    var op: Int
    var scheme: Int
    var iters: Int
    var n0: Int
    var n1: Int
    var n2: Int
    var first: Int
    var bc: Int
    var n: Int
    var plane: Int
    var coef: SIMD[Self.W, PDE_COEFS]


struct PdeRequest(Copyable, Movable):
    """One call's request (module docstring)."""
    var op: Int
    var rank: Int
    var n0: Int
    var n1: Int
    var n2: Int
    var bc: Int
    var steps: Int
    var iters: Int
    var scheme: Int
    var in0: Int
    var in1: Int
    var in2: Int
    var out0: Int
    var out1: Int
    var out2: Int
    var out_t: Int
    var there: Int
    var coefficient: Int
    var planes: Int
    var grad: Int
    var every: Int
    #: which gradients a backward is asked for (autograd/solver_node.mojo SOLVER_ASKS_*): both, or the start fields' and
    #: the boundary value's alone, which read no state of the forward
    var asks: Int
    #: the call is float64: its coefficients are `coef64`'s, and `coef` is read by nothing (`number`)
    var wide: Bool
    var coef: List[Float32]
    var coef64: List[UInt64]

    def __init__(out self, op: Int, dims: List[Int], wide: Bool = False):
        """A request of `op` over the grid `dims` (rank 1 to 3; the door has checked the rank)."""
        self.wide = wide
        self.coef64 = List[UInt64](length=PDE_COEFS if wide else 0, fill=UInt64(0))
        self.op = op
        self.rank = len(dims)
        self.n0 = 1
        self.n1 = 1
        self.n2 = 1
        if self.rank == 3:
            self.n0 = dims[0]
        if self.rank >= 2:
            self.n1 = dims[self.rank - 2]
        if self.rank >= 1:
            self.n2 = dims[self.rank - 1]
        self.bc = 0
        self.steps = 0
        self.iters = 0
        self.scheme = 0
        self.in0 = 0
        self.in1 = 0
        self.in2 = 0
        self.out0 = 0
        self.out1 = 0
        self.out2 = 0
        self.out_t = 0
        self.there = 0
        self.coefficient = 0
        self.planes = 0
        self.grad = 0
        self.every = 0
        self.asks = SOLVER_ASKS_STATE | SOLVER_ASKS_PARAMETERS
        self.coef =List[Float32](length=PDE_COEFS, fill=Float32(0))

    def first(self) -> Int:
        """The first active axis of the 3-D grid."""
        return 3 - self.rank

    def size(self) -> Int:
        return self.n0 * self.n1 * self.n2

    def plane(self) -> Int:
        """How far apart two axes' planes of the coefficient field lie: 0 where one plane serves every axis."""
        return self.size() if self.planes > 1 else 0

    def number[W: DType](self, slot: Int) -> Scalar[W]:
        """Coefficient `slot` in the call's word (W is float64's exactly where the request is `wide`: `pde_run_device`)."""
        comptime if W == DType.uint64:
            return rebind[Scalar[W]](self.coef64[slot])
        else:
            return rebind[Scalar[W]](self.coef[slot])

    def put(mut self, slot: Int, v: Float64):
        """Coefficient `slot`, rounded once to the call's word."""
        if self.wide:
            self.coef64[slot] = dw(v)
        else:
            self.coef[slot] = _f32(v)

    def step[W: DType = DType.float32](self) -> PdeStepOf[W]:
        """The numbers the steps read (`PdeStepOf`). Once a call."""
        var coef = SIMD[W, PDE_COEFS](0)
        for k in range(PDE_COEFS):  # small-loop(the coefficient slots, once a call)
            coef[k] = self.number[W](k)
        return PdeStepOf[W](self.op, self.scheme, self.iters, self.n0, self.n1, self.n2, self.first(), self.bc, self.size(),
                       self.plane(), coef)

    def states(self) -> SolverStates:
        """What a backward keeps of the forward's states and makes again (lane w1224: the one arithmetic of every solver's
        node, autograd/solver_node.mojo; it replaces this request's own stride rule and the two columns' segment counts).
        The stride is `every`, the caller's, else the root rule: S steps kept every k-th hold S / k + k states at once,
        least at the least k whose square reaches S, for one more forward solve; under nine steps every state is kept
        and none is made again. A rule of memory alone: the gradients are the same words for every stride. Where the
        rates' gradient is not asked no state is kept at all (`asks`). The wave keeps pairs; the window holds two fields
        beside the segment's (the state before it and the one after its last step). Once a call."""
        var walks = (self.asks & SOLVER_ASKS_PARAMETERS) != 0
        return SolverStates(self.steps, solver_keep(self.steps, self.every, SOLVER_DEFAULT_ROOT),
                            2 if self.op == PDE_OP_WAVE_BACKWARD else 1, 2, walks)

    def extent(self, axis: Int) -> Int:
        if axis == 2:
            return self.n2
        if axis == 1:
            return self.n1
        return self.n0

    def dims(self) -> List[Int]:
        """The grid's own shape (its active axes)."""
        var d = List[Int]()
        for a in range(self.first(), 3):  # driver-loop: over the grid's axes
            d.append(self.extent(a))
        return d^

    def words(self) -> List[Int64]:
        var w = List[Int64]()
        w.append(Int64(self.op))
        w.append(Int64(self.rank))
        w.append(Int64(self.n0))
        w.append(Int64(self.n1))
        w.append(Int64(self.n2))
        w.append(Int64(self.bc))
        w.append(Int64(self.steps))
        w.append(Int64(self.iters))
        w.append(Int64(self.scheme))
        w.append(Int64(self.in0))
        w.append(Int64(self.in1))
        w.append(Int64(self.in2))
        w.append(Int64(self.out0))
        w.append(Int64(self.out1))
        w.append(Int64(self.out2))
        w.append(Int64(self.out_t))
        w.append(Int64(self.there | (PDE_WIDE if self.wide else 0)))
        w.append(Int64(self.coefficient))
        w.append(Int64(self.planes))
        w.append(Int64(self.grad))
        w.append(Int64(self.every + (0 if (self.asks & SOLVER_ASKS_PARAMETERS) != 0 else PDE_STATE_ONLY)))
        for k in range(PDE_COEFS):  # driver-loop: over the coefficient slots
            w.append(bitcast[DType.int64](self.coef64[k]) if self.wide else Int64(Int(bitcast[DType.uint32](self.coef[k]))))
        return w^


def _word(addr: Int, i: Int) -> Int:
    var p = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=addr)
    return Int(p[unsafe_offset=i])


def pde_request_read(addr: Int, count: Int) raises -> PdeRequest:
    """The request at `addr` (the door's words, alive for the call), its invariants checked again."""
    if count != PDE_WORDS:
        raise Error("RuntimeError: pde request: " + String(count) + " words, expected " + String(PDE_WORDS))
    var rank = _word(addr, 1)
    if rank < 1 or rank > 3:
        raise Error("RuntimeError: pde request: rank " + String(rank))
    var dims = List[Int]()
    for a in range(3 - rank, 3):  # driver-loop: over the grid's axes
        var n = _word(addr, 2 + a)
        if n < 1:
            raise Error("RuntimeError: pde request: an empty axis")
        dims.append(n)
    var r = PdeRequest(_word(addr, 0), dims, (_word(addr, 16) & PDE_WIDE) != 0)
    if r.op < PDE_OP_HEAT or r.op > PDE_OP_WAVE_BACKWARD:
        raise Error("RuntimeError: pde request: unknown operation " + String(r.op))
    r.bc = _word(addr, 5)
    r.steps = _word(addr, 6)
    r.iters = _word(addr, 7)
    r.scheme = _word(addr, 8)
    r.in0 = _word(addr, 9)
    r.in1 = _word(addr, 10)
    r.in2 = _word(addr, 11)
    r.out0 = _word(addr, 12)
    r.out1 = _word(addr, 13)
    r.out2 = _word(addr, 14)
    r.out_t = _word(addr, 15)
    r.there = _word(addr, 16) & ~PDE_WIDE
    if r.wide and r.op > PDE_OP_SHALLOW_WATER:
        raise Error("RuntimeError: pde request: a float64 call of an operation that is float32's")
    r.coefficient = _word(addr, 17)
    r.planes = _word(addr, 18)
    r.grad = _word(addr, 19)
    r.every = _word(addr, 20)
    if r.every >= PDE_STATE_ONLY:  # (lane w1224: the start fields' and the boundary value's gradients alone)
        r.every -= PDE_STATE_ONLY
        r.asks = SOLVER_ASKS_STATE
    if r.steps < 0 or r.iters < 0 or r.in0 == 0 or r.out0 == 0 or r.every < 0:
        raise Error("RuntimeError: pde request: a negative count or a missing buffer")
    if r.op >= PDE_OP_HEAT_BACKWARD and (r.grad == 0 or r.out2 == 0 or r.out_t == 0):
        raise Error("RuntimeError: pde request: a backward without its gradient or an output")
    for k in range(PDE_COEFS):  # driver-loop: over the coefficient slots
        if r.wide:
            r.coef64[k] = bitcast[DType.uint64](Int64(_word(addr, PDE_HEAD_WORDS + k)))
        else:
            r.coef[k] = bitcast[DType.float32](UInt32(_word(addr, PDE_HEAD_WORDS + k)))
    return r^


# ---------------------------------------------------------------- the coefficients, once per call on the host


def _f32(v: Float64) -> Float32:
    return Float32(v)


def pde_request_heat(mut r: PdeRequest, diffusivity: Float64, dt: Float64, dx: List[Float64], g: Float64):
    """r_a = D dt / dx_a^2 (float64 products and one quotient, rounded once), the boundary value, and
    diag = 1 + 2 sum r_a as flushed float32 adds over the active axes in axis order, then 1 / diag (one correctly
    rounded division). Of a float64 call each is a float64, the sums and the quotient core/d64_words.mojo's."""
    var first = r.first()
    r.put(PC_G, g)
    if r.wide:
        var total = D64_ZERO
        for a in range(first, 3):  # driver-loop: over the grid's axes
            var h = dx[a - first]
            var ra = (diffusivity * dt) / (h * h)
            r.put(PC_R0 + a, ra)
            r.put(PC_HR0 + a, ra * 0.5)
            total = dadd(total, dw(ra))
        r.coef64[PC_DIAG] = dadd(D64_ONE, dadd(total, total))
        r.coef64[PC_INV_DIAG] = ddiv(D64_ONE, r.coef64[PC_DIAG])
        return
    var s = Float32(0)
    for a in range(first, 3):  # driver-loop: over the grid's axes
        var h = dx[a - first]
        var ra = _f32((diffusivity * dt) / (h * h))
        r.coef[PC_R0 + a] = ra
        r.coef[PC_HR0 + a] = ftz(ra * Float32(0.5))
        s = ftz(s + ra)
    var diag = ftz(Float32(1) + ftz(s + s))
    r.coef[PC_DIAG] = diag
    r.coef[PC_INV_DIAG] = identical_div(Float32(1), diag)


def pde_request_advection(mut r: PdeRequest, velocity: List[Float64], dt: Float64, dx: List[Float64],
                          g: Float64):
    """nu_a = c_a dt / dx_a, h_a = nu_a / 2, q_a = nu_a^2 / 2 and k_ab = nu_a nu_b / 4, each from the float64 nu_a
    by products only and rounded once."""
    var first = r.first()
    var nu = List[Float64](length=3, fill=0.0)
    for a in range(first, 3):  # driver-loop: over the grid's axes
        nu[a] = (velocity[a - first] * dt) / dx[a - first]
        r.put(PC_NU0 + a, nu[a])
        r.put(PC_H0 + a, nu[a] * 0.5)
        r.put(PC_Q0 + a, (nu[a] * nu[a]) * 0.5)
    r.put(PC_G, g)
    r.put(PC_K01, (nu[0] * nu[1]) * 0.25)
    r.put(PC_K02, (nu[0] * nu[2]) * 0.25)
    r.put(PC_K12, (nu[1] * nu[2]) * 0.25)


def pde_request_wave(mut r: PdeRequest, speed: Float64, dt: Float64, dx: List[Float64], g: Float64):
    """s_a = (c dt / dx_a)^2 and s_a / 2, from float64 products, rounded once; dt as float32."""
    var first = r.first()
    for a in range(first, 3):  # driver-loop: over the grid's axes
        var cd = (speed * dt) / dx[a - first]
        r.put(PC_S0 + a, cd * cd)
        r.put(PC_HS0 + a, (cd * cd) * 0.5)
    r.put(PC_G, g)
    r.put(PC_DT, dt)


def pde_request_shallow_water(mut r: PdeRequest, grav: Float64, dx: Float64, dy: Float64, dt: Float64,
                              cfl: Float64):
    r.put(PC_GRAV, grav)
    r.put(PC_HALF_G, grav * 0.5)
    r.put(PC_DX, dx)
    r.put(PC_DY, dy)
    r.put(PC_SW_DT, dt)
    r.put(PC_CFL, cfl)
    r.put(PC_DMIN, dx if dx < dy else dy)


def pde_request_spectral(mut r: PdeRequest, length: List[Float64]):
    """kf_a = 2 pi / L_a, one quotient rounded once."""
    var first = r.first()
    for a in range(first, 3):  # driver-loop: over the grid's axes
        r.coef[PC_KF0 + a] = _f32(_TWO_PI / length[a - first])


def pde_request_heat_spectral(mut r: PdeRequest, length: List[Float64], diffusivity: Float64, t: Float64):
    pde_request_spectral(r, length)
    r.coef[PC_DT_TOTAL] = _f32(diffusivity * t)


def pde_request_burgers(mut r: PdeRequest, length: Float64, viscosity: Float64, dt: Float64):
    """The 1-D grid: kf = 2 pi / L in slot PC_KF0 + 2 (its one active axis), dt / 2 and nu dt."""
    r.coef[PC_KF0 + 2] = _f32(_TWO_PI / length)
    r.coef[PC_HALF_DT] = _f32(dt * 0.5)
    r.coef[PC_NU_DT] = _f32(viscosity * dt)
