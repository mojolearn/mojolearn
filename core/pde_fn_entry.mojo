# SPDX-License-Identifier: Apache-2.0
"""THE PDE FAMILY'S TYPED FUNCTION ENTRY (lane P3-F5 FN-SCI, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 4.4 "a RUN
the door sequences"): the work bindings/pde_door.mojo does between its UNPACK and the table "mojolearn.pde.v1", as
typed Mojo the generic C function call (core/function_call.mojo) reaches through core/function_rows_f5.mojo.
Python-free. Every decision is the door's own core body, CALLED, never copied (pde/pde_run.mojo: the value refusals,
the boundary / method / scheme codes, the field-shape refusals, the `pde_<op>_plan` requests); the door keeps its
UNPACK / PACK until the Python pass, which switches its job building to this file's `pde_fn_run`.

OPERATIONS: the door's PDE_OP_* codes (pde/pde_plan.mojo; PDE_FN_OPERATIONS).

THE C FORM (core/schema/functions/pde.json): a finite-difference or spectral field is a row-major rank-3 array whose
LEADING axes of extent 1 are dropped (a 1-D field of n points is given (1, 1, n), a 2-D field (1, ny, nx)): the
field the door reads is the same words in the same order; the output has the caller's input shape. The
shallow-water fields are (ny, nx); the Burgers field is a vector. A per-axis value (dx, velocity, length) is one
number for every axis or a tuple of one number per axis (the door's `_per_axis`).

THE REQUEST (descriptor; all words borrowed for the call):
  addresses (PDE_FN_ADDRESSES): 0 1 2 the fields (u0 / f / h, v0 / hu, hv; float32 row-major), 3 4 5 the field
    outputs, 6 the shallow-water time (one float32), 7 the column's pde table (the route row's companion:
    pde/host/native_entry.mojo `pde_host_native_v1` or pde/native_entry.mojo `pde_native_v1`), 8 9 the lent per-axis
    tuples A and B (float64), 10 11 the lent texts (bc; method / scheme)
  ints (PDE_FN_INTS): 0..2 field 0's axes, 3..5 field 1's, 6 7 field 2's, 8 steps, 9 iterations, 10 11 the tuples'
    counts (0: a number was given, in floats 3 / 4), 12 13 the texts' byte counts, 14..17 the outputs' capacities
  floats (PDE_FN_FLOATS): 0 diffusivity / speed / viscosity, 1 dt, 2 bc_value, 3 4 the per-axis numbers A and B, 5
    shallow-water dt given (1.0) or None (0.0), 6 cfl, 7 dx, 8 dy, 9 grav, 10 t (spectral_heat), 11 length (Burgers)

CARE: once per call: the door's checks over a handful of words, one request, one table call. Nothing per point here.
State: none."""
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_call, native_descriptor_report
from core.tensor_view import shape_text
from core.fn_f5_shared import f5_lent_text, f5_companion, f5_ints, f5_floats, F5IntPtr, F5FloatPtr
from pde.native_abi import PDE_OP_RUN_WORDS
from pde.pde_plan import (
    PdeRequest, PDE_OP_HEAT, PDE_OP_ADVECTION, PDE_OP_WAVE, PDE_OP_SHALLOW_WATER, PDE_OP_POISSON_SPECTRAL,
    PDE_OP_HEAT_SPECTRAL, PDE_OP_BURGERS_SPECTRAL,
)
from pde.pde_run import (
    pde_where, pde_op_name, pde_finite, pde_positive, pde_nonnegative, pde_count, pde_bc_code, pde_sw_bc_code,
    pde_heat_scheme, pde_adv_scheme, pde_check_shape, pde_same_shape, pde_heat_plan, pde_advection_plan,
    pde_wave_plan, pde_shallow_water_plan, pde_spectral_plan, pde_burgers_plan,
)

comptime PDE_FN_ABI = "mojolearn.pde.functions.v1"
comptime PDE_FN_OPERATION_COUNT = 8
comptime PDE_FN_ADDRESSES = 12
comptime PDE_FN_INTS = 18
comptime PDE_FN_FLOATS = 12
comptime PDE_FN_OPERATIONS = "1 heat -;2 advection -;3 wave -;4 shallow_water -;5 spectral_poisson -;6 spectral_heat -;7 spectral_burgers -"

comptime _A_OUT = 3
comptime _A_T = 6
comptime _A_TABLE = 7
comptime _A_TUPLE_A = 8
comptime _A_TUPLE_B = 9
comptime _A_TEXT0 = 10
comptime _A_TEXT1 = 11
comptime _I_STEPS = 8
comptime _I_ITERS = 9
comptime _I_COUNT_A = 10
comptime _I_COUNT_B = 11
comptime _I_TEXT0 = 12
comptime _I_TEXT1 = 13
comptime _I_CAP = 14
comptime _F_COEF = 0
comptime _F_DT = 1
comptime _F_BC_VALUE = 2
comptime _F_NUMBER_A = 3
comptime _F_NUMBER_B = 4
comptime _F_DT_GIVEN = 5
comptime _F_CFL = 6
comptime _F_DX = 7
comptime _F_DY = 8
comptime _F_GRAV = 9
comptime _F_T = 10
comptime _F_LENGTH = 11

#: The fewest points per axis a finite-difference grid takes (the door's `_FD_MIN_POINTS`).
comptime _FD_MIN_POINTS = 3


def _field(q: F5IntPtr, base: Int) -> List[Int]:
    """A rank-3 field's shape with its leading extent-1 axes dropped (module note, THE C FORM)."""
    var shape = List[Int]()
    var started = False
    for k in range(3):  # small-loop(three axes)
        if not started and k < 2 and q[base + k] == 1:
            continue
        started = True
        shape.append(q[base + k])
    return shape^


def _per_axis(address: Int, count: Int, number: Float64, rank: Int, name: String, fname: String,
              positive: Bool) raises -> List[Float64]:
    """The door's `_per_axis`: one number for every axis, or one per axis (a lent tuple of `count` float64)."""
    var dst = List[Float64]()
    if count > 0:
        if count != rank:
            raise Error("ValueError: " + pde_where(fname) + name + " has " + String(count) + " entries; the field has "
                        + String(rank) + " axes")
        var src = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=address)
        for i in range(rank):  # small-loop(the field's axes)
            var v = pde_finite(src[i], name, fname)
            dst.append(pde_positive(v, name, fname) if positive else v)
        return dst^
    var v = pde_finite(number, name, fname)
    if positive:
        v = pde_positive(v, name, fname)
    for _ in range(rank):  # small-loop(the field's axes)
        dst.append(v)
    return dst^


def _positive(v: Float64, name: String, fname: String) raises -> Float64:
    return pde_positive(pde_finite(v, name, fname), name, fname)


def _nonnegative(v: Float64, name: String, fname: String) raises -> Float64:
    return pde_nonnegative(pde_finite(v, name, fname), name, fname)


def _count_of(shape: List[Int]) -> Int:
    var n = 1
    for k in range(len(shape)):  # small-loop(at most three axes)
        n *= shape[k]
    return n


def _capacity(q: F5IntPtr, o: Int, need: Int, fname: String) raises:
    if q[_I_CAP + o] < need:
        raise Error("RuntimeError: " + pde_where(fname) + "output " + String(o) + " holds " + String(q[_I_CAP + o])
                    + " words, the run writes " + String(need))


def _run(a: F5IntPtr, r: PdeRequest) raises:
    """RUN on this column's table: operation PDE_OP_RUN_WORDS over the request words (the door's
    `x_pde_run_elsewhere` form, which every column's table serves)."""
    var words = r.words()
    var table = f5_companion(a[_A_TABLE])
    _ = native_descriptor_call(table, PDE_OP_RUN_WORDS, [Int(words.unsafe_ptr())], [len(words)], List[Float64]())
    _ = len(words)


def _single(r: PdeRequest, a: F5IntPtr, q: F5IntPtr, shape: List[Int], fname: String) raises -> PdeRequest:
    """One field in, one field out (the door's `r.in0` / `r.out0`)."""
    var req = r.copy()
    req.in0 = a[0]
    req.out0 = a[_A_OUT]
    _capacity(q, 0, _count_of(shape), fname)
    return req^


def pde_fn_run(operation: Int, aa: Int, pp: Int, ff: Int) raises:
    """ONE public pde function (a PDE_OP_* code) over the request's words (module note), in the door's order of
    reads (bindings/pde_door.mojo `_heat` .. `_burgers`)."""
    var a = f5_ints(aa)
    var q = f5_ints(pp)
    var f = f5_floats(ff)
    if operation == PDE_OP_HEAT:
        var fname = String("heat")
        var shape = _field(q, 0)
        pde_check_shape(shape, "u0", fname, _FD_MIN_POINTS, 3)
        var rank = len(shape)
        var diffusivity = _nonnegative(f[_F_COEF], "diffusivity", fname)
        var dt = _positive(f[_F_DT], "dt", fname)
        var steps = pde_count(q[_I_STEPS], "steps", fname, 0)
        var dx = _per_axis(a[_A_TUPLE_A], q[_I_COUNT_A], f[_F_NUMBER_A], rank, "dx", fname, True)
        var bc = pde_bc_code(f5_lent_text(a[_A_TEXT0], q[_I_TEXT0]), fname)
        var g = pde_finite(f[_F_BC_VALUE], "bc_value", fname)
        var scheme = pde_heat_scheme(f5_lent_text(a[_A_TEXT1], q[_I_TEXT1]), fname)
        var iters = pde_count(q[_I_ITERS], "iterations", fname, 1)
        _run(a, _single(pde_heat_plan(shape, diffusivity, dt, steps, dx, bc, g, scheme, iters), a, q, shape, fname))
    elif operation == PDE_OP_ADVECTION:
        var fname = String("advection")
        var shape = _field(q, 0)
        pde_check_shape(shape, "u0", fname, _FD_MIN_POINTS, 3)
        var rank = len(shape)
        var velocity = _per_axis(a[_A_TUPLE_A], q[_I_COUNT_A], f[_F_NUMBER_A], rank, "velocity", fname, False)
        var dt = _positive(f[_F_DT], "dt", fname)
        var steps = pde_count(q[_I_STEPS], "steps", fname, 0)
        var dx = _per_axis(a[_A_TUPLE_B], q[_I_COUNT_B], f[_F_NUMBER_B], rank, "dx", fname, True)
        var bc = pde_bc_code(f5_lent_text(a[_A_TEXT0], q[_I_TEXT0]), fname)
        var g = pde_finite(f[_F_BC_VALUE], "bc_value", fname)
        var scheme = pde_adv_scheme(f5_lent_text(a[_A_TEXT1], q[_I_TEXT1]), fname)
        _run(a, _single(pde_advection_plan(shape, velocity, dt, steps, dx, bc, g, scheme), a, q, shape, fname))
    elif operation == PDE_OP_WAVE:
        var fname = String("wave")
        var shape = _field(q, 0)
        pde_check_shape(shape, "u0", fname, _FD_MIN_POINTS, 3)
        var rank = len(shape)
        var speed = _nonnegative(f[_F_COEF], "speed", fname)
        var dt = _positive(f[_F_DT], "dt", fname)
        var steps = pde_count(q[_I_STEPS], "steps", fname, 0)
        var dx = _per_axis(a[_A_TUPLE_A], q[_I_COUNT_A], f[_F_NUMBER_A], rank, "dx", fname, True)
        var bc = pde_bc_code(f5_lent_text(a[_A_TEXT0], q[_I_TEXT0]), fname)
        var g = pde_finite(f[_F_BC_VALUE], "bc_value", fname)
        var r = _single(pde_wave_plan(shape, speed, dt, steps, dx, bc, g), a, q, shape, fname)
        if a[1] != 0:
            var v = _field(q, 3)
            pde_check_shape(v, "v0", fname, _FD_MIN_POINTS, 3)
            if not pde_same_shape(v, shape):
                raise Error("ValueError: " + pde_where(fname) + "v0 has shape " + shape_text(v) + "; u0 has shape "
                            + shape_text(shape))
            r.in1 = a[1]
        _run(a, r)
    elif operation == PDE_OP_SHALLOW_WATER:
        var fname = String("shallow_water")
        var h: List[Int] = [q[0], q[1]]
        pde_check_shape(h, "h", fname, 2, 2)
        var hu: List[Int] = [q[3], q[4]]
        pde_check_shape(hu, "hu", fname, 2, 2)
        var hv: List[Int] = [q[6], q[7]]
        pde_check_shape(hv, "hv", fname, 2, 2)
        if not pde_same_shape(hu, h) or not pde_same_shape(hv, h):
            raise Error("ValueError: " + pde_where(fname) + "h, hu and hv must have one shape, got "
                        + shape_text(h) + ", " + shape_text(hu) + " and " + shape_text(hv))
        var adaptive = f[_F_DT_GIVEN] == 0.0
        var dt = 0.0 if adaptive else _positive(f[_F_DT], "dt", fname)
        var cfl = _positive(f[_F_CFL], "cfl", fname)
        var steps = pde_count(q[_I_STEPS], "steps", fname, 0)
        var dx = _positive(f[_F_DX], "dx", fname)
        var dy = _positive(f[_F_DY], "dy", fname)
        var grav = _positive(f[_F_GRAV], "grav", fname)
        var bc = pde_sw_bc_code(f5_lent_text(a[_A_TEXT0], q[_I_TEXT0]), fname)
        var r = pde_shallow_water_plan(h, adaptive, dt, cfl, steps, dx, dy, grav, bc)
        var n = _count_of(h)
        for o in range(3):  # small-loop(the three field outputs)
            _capacity(q, o, n, fname)
        _capacity(q, 3, 1, fname)
        r.in0 = a[0]
        r.in1 = a[1]
        r.in2 = a[2]
        r.out0 = a[_A_OUT]
        r.out1 = a[_A_OUT + 1]
        r.out2 = a[_A_OUT + 2]
        r.out_t = a[_A_T]
        _run(a, r)
    elif operation == PDE_OP_POISSON_SPECTRAL or operation == PDE_OP_HEAT_SPECTRAL:
        var fname = pde_op_name(operation)
        var heat = operation == PDE_OP_HEAT_SPECTRAL
        var shape = _field(q, 0)
        pde_check_shape(shape, String("u0") if heat else String("f"), fname, 1, 3)
        var rank = len(shape)
        var length = _per_axis(a[_A_TUPLE_A], q[_I_COUNT_A], f[_F_NUMBER_A], rank, "length", fname, True)
        var diffusivity = 0.0
        var t = 0.0
        if heat:
            diffusivity = _nonnegative(f[_F_COEF], "diffusivity", fname)
            t = _nonnegative(f[_F_T], "t", fname)
        _run(a, _single(pde_spectral_plan(operation, shape, length, diffusivity, t), a, q, shape, fname))
    elif operation == PDE_OP_BURGERS_SPECTRAL:
        var fname = String("spectral_burgers")
        var shape = List[Int](length=1, fill=q[0])
        pde_check_shape(shape, "u0", fname, 2, 1)
        var steps = pde_count(q[_I_STEPS], "steps", fname, 0)
        # the door's order of the reads: steps, length, viscosity, dt
        var length = _positive(f[_F_LENGTH], "length", fname)
        var viscosity = _nonnegative(f[_F_COEF], "viscosity", fname)
        var dt = _positive(f[_F_DT], "dt", fname)
        _run(a, _single(pde_burgers_plan(shape, steps, length, viscosity, dt), a, q, shape, fname))
    else:
        raise Error("RuntimeError: mojolearn.pde: unknown operation " + String(operation))


def pde_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != PDE_FN_ADDRESSES or np != PDE_FN_INTS or nf != PDE_FN_FLOATS
                or not aa or not pp or not ff or not result):
            raise Error("RuntimeError: pde function entry: the request layout differs")
        pde_fn_run(operation, aa, pp, ff)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
