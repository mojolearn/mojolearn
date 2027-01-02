# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN of `mojolearn.pde` (lane typed-core-L2, 2026-12-04; the contract is docs/plans/TYPED_CORE.md): every decision
the door (bindings/pde_door.mojo) made while it read the arguments, on typed values only.

    pde_finite / pde_positive / pde_nonnegative   the value refusals of a number UNPACK read (Float64)
    pde_count                                     the lower bound of a count UNPACK read (Int)
    pde_bc_code / pde_sw_bc_code                  a boundary word -> its code (PDE_BC_*, PDE_SW_*)
    pde_heat_scheme / pde_adv_scheme              a method or scheme word -> its code (PDE_HEAT_*, PDE_ADV_*)
    pde_check_shape                               the field-shape refusals (rank, points per axis, point count)
    pde_run_here                                  the route: this image, or the selected image's `pde_native_api_v1`
    pde_<op>_plan                                 the request of one operation (pde/pde_plan.mojo `pde_request_*`)

The door calls each check at the place its old reader made it, so a call with several bad arguments is refused for
the same one, in the same words, as before. The native checks (pde/checks/pde_suite.mojo) build their requests with
the same `pde_<op>_plan` functions. No Python object, no module state.
"""
from core.same_ints import same_ints
from core.tensor_view import shape_text
from pde.pde_body import (
    PDE_BC_PERIODIC, PDE_BC_DIRICHLET, PDE_BC_NEUMANN, PDE_SW_PERIODIC, PDE_SW_WALL, PDE_SW_EXTRAP,
)
from pde.pde_plan import (
    PdeRequest, PDE_OP_HEAT, PDE_OP_ADVECTION, PDE_OP_WAVE, PDE_OP_SHALLOW_WATER, PDE_OP_POISSON_SPECTRAL,
    PDE_OP_HEAT_SPECTRAL, PDE_OP_BURGERS_SPECTRAL, PDE_HEAT_EXPLICIT, PDE_HEAT_JACOBI, PDE_HEAT_CG, PDE_ADV_UPWIND,
    PDE_ADV_LAX_WENDROFF, PDE_SW_FIXED, PDE_SW_ADAPTIVE, pde_request_heat, pde_request_advection, pde_request_wave,
    pde_request_shallow_water, pde_request_spectral, pde_request_heat_spectral, pde_request_burgers,
    PDE_OP_HEAT_BACKWARD, PDE_OP_ADVECTION_BACKWARD, PDE_OP_WAVE_BACKWARD,
)

#: The largest point count of one field (every index is an Int32 kernel argument).
comptime PDE_MAX_POINTS = 1 << 30


def pde_where(fname: String) -> String:
    return "mojolearn.pde." + fname + ": "


def pde_op_name(op: Int) -> String:
    if op == PDE_OP_HEAT:
        return "heat"
    if op == PDE_OP_ADVECTION:
        return "advection"
    if op == PDE_OP_WAVE:
        return "wave"
    if op == PDE_OP_SHALLOW_WATER:
        return "shallow_water"
    if op == PDE_OP_POISSON_SPECTRAL:
        return "spectral_poisson"
    if op == PDE_OP_HEAT_SPECTRAL:
        return "spectral_heat"
    if op == PDE_OP_BURGERS_SPECTRAL:
        return "spectral_burgers"
    if op == PDE_OP_HEAT_BACKWARD:
        return "heat_backward"
    if op == PDE_OP_ADVECTION_BACKWARD:
        return "advection_backward"
    if op == PDE_OP_WAVE_BACKWARD:
        return "wave_backward"
    return "unknown"


# ---------------------------------------------------------------- the value refusals


def pde_finite(v: Float64, name: String, fname: String) raises -> Float64:
    if not (v - v == 0.0):  # NaN and the infinities (inf - inf is NaN)
        raise Error("ValueError: " + pde_where(fname) + name + " must be finite, got " + String(v))
    return v


def pde_positive(v: Float64, name: String, fname: String) raises -> Float64:
    """A finite number above zero (`v` already passed `pde_finite`)."""
    if not (v > 0.0):
        raise Error("ValueError: " + pde_where(fname) + name + " must be > 0, got " + String(v))
    return v


def pde_nonnegative(v: Float64, name: String, fname: String) raises -> Float64:
    """A finite number of at least zero (`v` already passed `pde_finite`)."""
    if v < 0.0:
        raise Error("ValueError: " + pde_where(fname) + name + " must be >= 0, got " + String(v))
    return v


def pde_count(n: Int, name: String, fname: String, minimum: Int) raises -> Int:
    if n < minimum:
        raise Error("ValueError: " + pde_where(fname) + name + " must be >= " + String(minimum) + ", got " + String(n))
    return n


# ---------------------------------------------------------------- the words -> codes


def pde_bc_code(s: String, fname: String) raises -> Int:
    if s == "periodic":
        return PDE_BC_PERIODIC
    if s == "dirichlet":
        return PDE_BC_DIRICHLET
    if s == "neumann":
        return PDE_BC_NEUMANN
    raise Error("ValueError: " + pde_where(fname) + "bc must be 'periodic', 'dirichlet' or 'neumann', got '" + s + "'")


def pde_sw_bc_code(s: String, fname: String) raises -> Int:
    if s == "periodic":
        return PDE_SW_PERIODIC
    if s == "wall":
        return PDE_SW_WALL
    if s == "extrap":
        return PDE_SW_EXTRAP
    raise Error("ValueError: " + pde_where(fname) + "bc must be 'periodic', 'wall' or 'extrap', got '" + s + "'")


def pde_heat_scheme(m: String, fname: String) raises -> Int:
    if m == "explicit":
        return PDE_HEAT_EXPLICIT
    if m == "jacobi":
        return PDE_HEAT_JACOBI
    if m == "cg":
        return PDE_HEAT_CG
    raise Error("ValueError: " + pde_where(fname) + "method must be 'explicit', 'jacobi' or 'cg', got '" + m + "'")


def pde_adv_scheme(sname: String, fname: String) raises -> Int:
    if sname == "upwind":
        return PDE_ADV_UPWIND
    if sname == "lax-wendroff":
        return PDE_ADV_LAX_WENDROFF
    raise Error("ValueError: " + pde_where(fname) + "scheme must be 'upwind' or 'lax-wendroff', got '" + sname + "'")


# ---------------------------------------------------------------- the field shapes


def pde_check_shape(shape: List[Int], name: String, fname: String, min_points: Int, max_rank: Int) raises:
    """A field of rank 1 .. max_rank with at least `min_points` points on every axis and at most PDE_MAX_POINTS."""
    var rank = len(shape)
    if rank < 1 or rank > max_rank:
        raise Error("ValueError: " + pde_where(fname) + name + " must have 1 to " + String(max_rank)
                    + " axes, got shape " + shape_text(shape))
    var count = 1
    for i in range(rank):  # driver-loop: over the field's axes
        if shape[i] < min_points:
            raise Error("ValueError: " + pde_where(fname) + name + " needs at least " + String(min_points)
                        + " points on every axis, got shape " + shape_text(shape))
        count *= shape[i]
    if count > PDE_MAX_POINTS:
        raise Error("ValueError: " + pde_where(fname) + name + " has more than 2**30 points")


def pde_check_like(shape: List[Int], field: List[Int], name: String, fname: String) raises:
    """An array of the field's own shape (v0, a coefficient, an incoming gradient)."""
    if not same_ints(shape, field):
        raise Error("ValueError: " + pde_where(fname) + name + " has shape " + shape_text(shape) + "; u0 has shape "
                    + shape_text(field))


def pde_planes(shape: List[Int], field: List[Int], fname: String, per_axis: Bool) raises -> Int:
    """How many planes of the grid a coefficient field holds: 1 of the field's shape, or (`per_axis`) one an axis, the axes'
    first."""
    var rank = len(field)
    if per_axis and len(shape) == rank + 1 and shape[0] == rank:
        var same = True
        for i in range(rank):  # small-loop(the field's axes)
            same = same and shape[i + 1] == field[i]
        if same:
            return rank
    if not same_ints(shape, field):
        raise Error("ValueError: " + pde_where(fname) + "coefficient has shape " + shape_text(shape) + "; it takes the shape of u0, "
                    + shape_text(field) + (", or one such field for each axis" if per_axis else ""))
    return 1


def pde_signed(op: Int) -> Bool:
    """Whether the coefficient field of `op` may be negative: a velocity's may, a diffusivity's and a speed's are >= 0 as the
    numbers they multiply are."""
    return op == PDE_OP_ADVECTION or op == PDE_OP_ADVECTION_BACKWARD


def pde_refuse_coefficient[W: DType, //](found: Scalar[W], op: Int) raises:
    """The refusal of a coefficient field, from the word a run's look at it left (pde/pde_rates.mojo `pde_coefficient_look`)."""
    if found != Scalar[W](0):  # (0 or the word 1, whose bits are not 0 in either width)
        raise Error("ValueError: " + pde_where(pde_op_name(op)) + "every value of coefficient must be finite"
                    + ("" if pde_signed(op) else " and >= 0"))


# ---------------------------------------------------------------- the route


@always_inline
def pde_run_here(host_beside: Bool, own_mode: Bool) -> Bool:
    """This image runs the call when the call's device is the installation's (no CPU image beside a GPU set) and
    the call's numeric mode is this image's; else the selected image's typed table `pde_native_api_v1` does."""
    return not host_beside and own_mode


# ---------------------------------------------------------------- the requests (one per operation)


def pde_heat_plan(shape: List[Int], diffusivity: Float64, dt: Float64, steps: Int, dx: List[Float64], bc: Int,
                  g: Float64, scheme: Int, iters: Int, wide: Bool = False) -> PdeRequest:
    """`wide`, here and below: the call is float64 (pde/pde_plan.mojo A FLOAT64 CALL)."""
    var r = PdeRequest(PDE_OP_HEAT, shape, wide)
    r.bc = bc
    r.steps = steps
    r.iters = iters
    r.scheme = scheme
    pde_request_heat(r, diffusivity, dt, dx, g)
    return r^


def pde_advection_plan(shape: List[Int], velocity: List[Float64], dt: Float64, steps: Int, dx: List[Float64],
                       bc: Int, g: Float64, scheme: Int, wide: Bool = False) -> PdeRequest:
    var r = PdeRequest(PDE_OP_ADVECTION, shape, wide)
    r.bc = bc
    r.steps = steps
    r.scheme = scheme
    pde_request_advection(r, velocity, dt, dx, g)
    return r^


def pde_wave_plan(shape: List[Int], speed: Float64, dt: Float64, steps: Int, dx: List[Float64], bc: Int,
                  g: Float64, wide: Bool = False) -> PdeRequest:
    var r = PdeRequest(PDE_OP_WAVE, shape, wide)
    r.bc = bc
    r.steps = steps
    pde_request_wave(r, speed, dt, dx, g)
    return r^


def pde_shallow_water_plan(shape: List[Int], adaptive: Bool, dt: Float64, cfl: Float64, steps: Int, dx: Float64,
                           dy: Float64, grav: Float64, bc: Int, wide: Bool = False) -> PdeRequest:
    """`adaptive` (dt not given) takes the CFL step; `dt` is then 0."""
    var r = PdeRequest(PDE_OP_SHALLOW_WATER, shape, wide)
    r.bc = bc
    r.steps = steps
    r.scheme = PDE_SW_ADAPTIVE if adaptive else PDE_SW_FIXED
    pde_request_shallow_water(r, grav, dx, dy, dt, cfl)
    return r^


def pde_spectral_plan(op: Int, shape: List[Int], length: List[Float64], diffusivity: Float64,
                      t: Float64, wide: Bool = False) -> PdeRequest:
    """spectral_poisson (`diffusivity`, `t` unused) or spectral_heat."""
    var r = PdeRequest(op, shape, wide)
    if op == PDE_OP_HEAT_SPECTRAL:
        pde_request_heat_spectral(r, length, diffusivity, t)
    else:
        pde_request_spectral(r, length)
    return r^


def pde_burgers_plan(shape: List[Int], steps: Int, length: Float64, viscosity: Float64, dt: Float64, wide: Bool = False) -> PdeRequest:
    var r = PdeRequest(PDE_OP_BURGERS_SPECTRAL, shape, wide)
    r.steps = steps
    pde_request_burgers(r, length, viscosity, dt)
    return r^
