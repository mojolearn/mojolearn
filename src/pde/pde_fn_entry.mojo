# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PDE FAMILY'S TYPED FUNCTION ENTRY (lane P3-F5 FN-SCI, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 4.4 "a RUN
the door sequences"): the work bindings/pde_door.mojo does between its UNPACK and the table "mojolearn.pde.v1", and
its PACK, as typed Mojo the generic C function call (core/function_call.mojo) reaches through
astro/function_rows_astro.mojo. Python-free. Every decision is the door's own core body, CALLED, never copied
(pde/pde_run.mojo: the value refusals, the boundary / method / scheme codes, the field-shape refusals, the
`pde_<op>_plan` requests); the door keeps its UNPACK / PACK until the Python pass, which switches its job building
to this file's `pde_fn_run`.

OPERATIONS: the door's PDE_OP_* codes (pde/pde_plan.mojo; PDE_FN_OPERATIONS).

THE C FORM (core/schema/functions/pde.json; audit-p3-f5): every field is an array of ANY rank, given in the caller's
own shape (the ABI 9 ranked form: its rank and extents reach this entry as ints, "rank_pack" / "extents_pack"); the
door's `pde_check_shape` refuses a rank or an axis in Python's words (a 1-D field is (n,), a 2-D field (ny, nx): the
rank is the caller's, never inferred from an extent of 1). The entry MINTS the RESULT (audit-p3-f3b SN2): the field
`u` of the input's shape (float32, as the door's `admitted_unfilled`), or for shallow_water the fields h, hu, hv
and `t`, a float64 scalar (Python's float of the float32 time the kernel writes: the door's PACK). A per-axis value
(dx, velocity, length) is one number for every axis or a tuple of one number per axis (the door's `_per_axis`); which
form was given is a word the schema writes from the value's KIND (a number or a sequence), never from its contents.

THE REQUEST (descriptor; all words borrowed for the call):
  addresses (PDE_FN_ADDRESSES): 0 1 2 the fields (u0 / f / h, v0 / hu, hv; float32 row-major), 3 the column's pde
    table (the route row's companion: pde/host/native_entry.mojo `pde_host_native_v1` or pde/native_entry.mojo
    `pde_native_v1`), 4 5 the lent per-axis tuples A and B (float64), 6 7 the lent texts (bc; method / scheme)
  ints (PDE_FN_INTS): 0 1 2 the fields' ranks, 3..10 field 0's extents, 11..18 field 1's, 19..26 field 2's, 27 steps,
    28 iterations, 29 30 the tuples' element counts, 31 32 the texts' byte counts, 33 34 tuple A / B given (1) or a
    number (0), 35 shallow_water's dt given (1) or None (0) (the schema's `none_flag_word`),
    36 .. 38 the fields' dtypes, read for DEVICE_ARRAY_BIT alone (lane w912: a field a session lends on the device; the
    output fields then stay there); a backward's (lane w1187): 39 the incoming gradient's rank, 40..47 its extents, 48 its
    dtype, 49 checkpoint_every (-1: None), 35 u0_only (lane w1224; 1: the start fields' and the boundary value's gradients alone);
    50 dtype (0 None, 1 float32, 2 float64)
  A FLOAT64 CALL (lanes S10b, S10c, w1465; pde/pde_plan.mojo): every solver and every backward. The fields come as float32 or float64 and
  are turned to the call's word where they lie, once, before the run (`_run_in`).
  field 2 of heat, advection and wave is their coefficient field; address 8 a backward's incoming gradient
  floats (PDE_FN_FLOATS): 0 diffusivity / speed / viscosity, 1 dt, 2 bc_value, 3 4 the per-axis numbers A and B, 5
    cfl, 6 dx, 7 dy, 8 grav, 9 t (spectral_heat), 10 length (Burgers)

CARE: once per call: the door's checks over a handful of words, the output buffers at their real size (the door
allocates them too), one request, one table call. Nothing per point here. State: none."""
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_call, native_descriptor_report
from core.device_lent import LentAnswers
from core.device_write import on_device
from core.member_dtypes import MEMBER_F32, MEMBER_F64
from core.result_store import ResultArray
from core.tensor_view import shape_text
from core.fn_f5_shared import (
    f5_lent_text, f5_companion, f5_ints, f5_floats, F5IntPtr, F5FloatPtr, f5_rank_shape, f5_field, f5_addr, f5_mint,
    f5_count, f5_fill,
)
from pde.native_abi import PDE_OP_RUN_WORDS
from core.same_ints import same_ints
from pde.pde_plan import (
    PdeRequest, PDE_OP_HEAT, PDE_OP_ADVECTION, PDE_OP_WAVE, PDE_OP_SHALLOW_WATER, PDE_OP_POISSON_SPECTRAL,
    PDE_OP_HEAT_SPECTRAL, PDE_OP_BURGERS_SPECTRAL, PDE_STAYS, PDE_OP_HEAT_BACKWARD, PDE_OP_ADVECTION_BACKWARD,
    PDE_OP_WAVE_BACKWARD, PDE_COEFFICIENT_BIT, PDE_GRAD_BIT, PDE_ADV_UPWIND,
)
from autograd.solver_node import SOLVER_ASKS_STATE
from optimize.ivp_lent import StepperGiven
from optimize.stepper_call import STEPPER_FLOAT64
from pde.pde_run import (
    pde_where, pde_op_name, pde_finite, pde_positive, pde_nonnegative, pde_count, pde_bc_code, pde_sw_bc_code,
    pde_heat_scheme, pde_adv_scheme, pde_check_shape, pde_check_like, pde_planes, pde_heat_plan, pde_advection_plan,
    pde_wave_plan, pde_shallow_water_plan, pde_spectral_plan, pde_burgers_plan,
)

comptime PDE_FN_ABI = "mojolearn.pde.functions.v1"
comptime PDE_FN_OPERATION_COUNT = 11
comptime PDE_FN_ADDRESSES = 9
comptime PDE_FN_INTS = 51
comptime PDE_FN_FLOATS = 11
comptime PDE_FN_OPERATIONS = "1 heat -;2 advection -;3 wave -;4 shallow_water -;5 spectral_poisson -;6 spectral_heat -;7 spectral_burgers -;8 heat_backward -;9 advection_backward -;10 wave_backward -"

comptime _A_COEFFICIENT = 2
comptime _A_GRAD = 8
comptime _I_GRAD_RANK = 39
comptime _I_GRAD_EXTENTS = 40
comptime _I_GRAD_DTYPE = 48
comptime _I_EVERY = 49
comptime _I_WORD = 50
#: a backward's u0_only (lane w1224; 1: True). The word is shallow_water's `_I_DT_GIVEN`, which no backward's request takes.
#: ZERO WHEN UNSET, by reading the request's one writer: the core packs it (core/function_call.mojo, "5. the request":
#: `schema_words_staged_on`), from words it makes as zeros (core/member_schema.mojo `_layout`: fill=0.0) and with every
#: parameter, given or default, packed; and the schema's row packs this word on every call (false: 0)
comptime _I_STATE_ONLY = 35
comptime _A_TABLE = 3
comptime _A_TUPLE_A = 4
comptime _A_TUPLE_B = 5
comptime _A_TEXT0 = 6
comptime _A_TEXT1 = 7
comptime _I_RANK = 0
comptime _I_EXTENTS = 3
comptime _I_STEPS = 27
comptime _I_ITERS = 28
comptime _I_COUNT_A = 29
comptime _I_COUNT_B = 30
comptime _I_TEXT0 = 31
comptime _I_TEXT1 = 32
comptime _I_TUPLE_A = 33
comptime _I_TUPLE_B = 34
comptime _I_DT_GIVEN = 35
comptime _I_DTYPE = 36
comptime _F_COEF = 0
comptime _F_DT = 1
comptime _F_BC_VALUE = 2
comptime _F_NUMBER_A = 3
comptime _F_NUMBER_B = 4
comptime _F_CFL = 5
comptime _F_DX = 6
comptime _F_DY = 7
comptime _F_GRAV = 8
comptime _F_T = 9
comptime _F_LENGTH = 10

#: The fewest points per axis a finite-difference grid takes (the door's `_FD_MIN_POINTS`).
comptime _FD_MIN_POINTS = 3


def _field(q: F5IntPtr, k: Int) raises -> List[Int]:
    """Field k's shape as the caller gave it (its rank and extents: module note, THE C FORM)."""
    return f5_rank_shape(q, _I_RANK + k, _I_EXTENTS + 8 * k)


def _per_axis(address: Int, given: Bool, count: Int, number: Float64, rank: Int, name: String, fname: String,
              positive: Bool) raises -> List[Float64]:
    """The door's `_per_axis`: one number for every axis, or a tuple of `rank` numbers (a lent float64 list of
    `count`; `given` is the schema's form word, from the value's kind)."""
    var dst = List[Float64]()
    if given:
        if count != rank:
            raise Error("ValueError: " + pde_where(fname) + name + " has " + String(count) + " entries; the field has "
                        + String(rank) + " axes")
        var src = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=address)
        for i in range(rank):  # small-loop(the field's axes)
            var v = pde_finite(src[unsafe_offset=i], name, fname)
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


def _run(a: F5IntPtr, r: PdeRequest) raises:
    """RUN on this column's table: operation PDE_OP_RUN_WORDS over the request words (the door's
    `x_pde_run_elsewhere` form, which every column's table serves)."""
    var words = r.words()
    var table = f5_companion(a[unsafe_offset=_A_TABLE])
    _ = native_descriptor_call(table, PDE_OP_RUN_WORDS, [Int(words.unsafe_ptr())], [len(words)], List[Float64]())
    _ = len(words)


def _run_in[W: DType](a: F5IntPtr, q: F5IntPtr, mut r: PdeRequest) raises:
    """`_run` of a solver, or of a backward, its fields and incoming gradient in the call's word W: each as it is, or a copy made where it lies."""
    var n = r.size()
    var first = StepperGiven[W](r.in0, n, q[unsafe_offset=_I_DTYPE])
    var second = StepperGiven[W](r.in1, n, q[unsafe_offset=_I_DTYPE + 1])
    var last = r.in2 if r.op == PDE_OP_SHALLOW_WATER else r.coefficient
    var third = StepperGiven[W](last, n * max(r.planes, 1), q[unsafe_offset=_I_DTYPE + 2])
    var incoming = StepperGiven[W](r.grad, n, q[unsafe_offset=_I_GRAD_DTYPE])  # (a solver's request has none: 0)
    r.in0 = first.address
    r.in1 = second.address
    r.grad = incoming.address
    if r.op == PDE_OP_SHALLOW_WATER:
        r.in2 = third.address
    else:
        r.coefficient = third.address
    _run(a, r)
    _ = first^  # the copies, read by the run, which waited
    _ = second^
    _ = third^
    _ = incoming^


def _run_steps(a: F5IntPtr, q: F5IntPtr, mut r: PdeRequest) raises:
    if r.wide:
        _run_in[DType.uint64](a, q, r)
    else:
        _run_in[DType.float32](a, q, r)


def _marks(q: F5IntPtr) -> Int:
    """The request's `there` word (pde/pde_plan.mojo): a bit for each field a session lends on the device, and PDE_STAYS
    where one is: the answers then stay there."""
    var there = 0
    for k in range(3):  # small-loop(the request's three fields)
        if on_device(q[unsafe_offset=_I_DTYPE + k]):
            there |= PDE_STAYS | (1 << k)
    return there


def _single(var r: PdeRequest, a: F5IntPtr, q: F5IntPtr, shape: List[Int], result: Int) raises:
    """One field in, one field out of the input's shape (the door's `r.in0` / `_output`), minted after the run; `r.there` is the
    caller's."""
    var fields = List[ResultArray]()
    var dtype = MEMBER_F64 if r.wide else MEMBER_F32
    r.in0 = a[unsafe_offset=0]
    if r.there != 0:
        var answers = LentAnswers(True)
        r.out0 = answers.make(String("u"), dtype, shape, (8 if r.wide else 4) * f5_count(shape), 0)
        _run_steps(a, q, r)
        answers.give_into(fields)
        f5_mint(fields^, result)
        return
    fields.append(f5_field(String("u"), dtype, shape, False))
    r.out0 = f5_addr(fields[0])
    _run_steps(a, q, r)
    f5_mint(fields^, result)


def _with_coefficient(mut r: PdeRequest, a: F5IntPtr, q: F5IntPtr, shape: List[Int], fname: String, per_axis: Bool) raises:
    """The coefficient field of heat, advection and wave (field 2 of the request), where one is given: one compare for a call
    without one."""
    if a[unsafe_offset=_A_COEFFICIENT] != 0:
        r.planes = pde_planes(_field(q, 2), shape, fname, per_axis)
        r.coefficient = a[unsafe_offset=_A_COEFFICIENT]


def _finished(var r: PdeRequest, operation: Int, a: F5IntPtr, q: F5IntPtr, shape: List[Int], fname: String, result: Int) raises:
    """The run of a finite-difference solver's request, or of its backward."""
    if r.coefficient != 0 and on_device(q[unsafe_offset=_I_DTYPE + 2]):
        r.there |= PDE_STAYS | (1 << PDE_COEFFICIENT_BIT)
    for k in range(2):  # small-loop(u0 and v0)
        if on_device(q[unsafe_offset=_I_DTYPE + k]):
            r.there |= PDE_STAYS | (1 << k)
    if operation < PDE_OP_HEAT_BACKWARD:
        _single(r^, a, q, shape, result)
        return
    r.op = operation
    r.in0 = a[unsafe_offset=0]
    r.grad = a[unsafe_offset=_A_GRAD]
    pde_check_like(f5_rank_shape(q, _I_GRAD_RANK, _I_GRAD_EXTENTS), shape, "grad", fname)
    if on_device(q[unsafe_offset=_I_GRAD_DTYPE]):
        r.there |= PDE_STAYS | (1 << PDE_GRAD_BIT)
    if q[unsafe_offset=_I_EVERY] != -1:  # (-1: None, the root rule of pde/pde_plan.mojo `PdeRequest.states`)
        r.every = pde_count(q[unsafe_offset=_I_EVERY], "checkpoint_every", fname, 1)
    if q[unsafe_offset=_I_STATE_ONLY] == 1:
        # lane w1224, u0_only=True: the gradients in the start fields and in the boundary value alone. They read no state
        # of the forward (pde/device/pde_adjoint.mojo WHAT READS A STATE), so none is kept and no step is made again; the
        # rates' gradient is answered as zeros. What the rule of heat, advection and wave asks where no coefficient's
        # gradient is wanted (pde/rules_linear_steps.mojo `_by_rates`)
        r.asks = SOLVER_ASKS_STATE
    var waves = operation == PDE_OP_WAVE_BACKWARD
    var by_axis: List[Int] = [len(shape)]
    for k in range(len(shape)):  # small-loop(the field's axes)
        by_axis.append(shape[k])
    var wide = r.wide
    var dtype = MEMBER_F64 if wide else MEMBER_F32
    var bytes = (8 if wide else 4) * f5_count(shape)
    var fields = List[ResultArray]()
    var answers = LentAnswers(r.there != 0)
    if answers.there:
        r.out0 = answers.make(String("u0_grad"), dtype, shape, bytes, 0)
        if waves:
            r.out1 = answers.make(String("v0_grad"), dtype, shape, bytes, 0)
        r.out2 = answers.make(String("rate_grad"), dtype, by_axis, bytes * len(shape), 0)
    else:
        fields.append(f5_field(String("u0_grad"), dtype, shape, False))
        if waves:
            fields.append(f5_field(String("v0_grad"), dtype, shape, False))
            r.out1 = f5_addr(fields[1])
        fields.append(f5_field(String("rate_grad"), dtype, by_axis, False))
        r.out0 = f5_addr(fields[0])
        r.out2 = f5_addr(fields[len(fields) - 1])
    var edge32 = List[Float32](length=1, fill=Float32(0))
    var edge64 = List[Float64](length=1, fill=0.0)  # a float64 call's
    r.out_t = Int(edge64.unsafe_ptr()) if wide else Int(edge32.unsafe_ptr())
    _run_steps(a, q, r)
    var edge = f5_field(String("bc_value_grad"), MEMBER_F64, List[Int](), True)  # (a host number on either column)
    f5_fill(edge, [edge64[0] if wide else Float64(edge32[0])])
    _ = len(edge32) + len(edge64)
    fields.append(edge^)
    answers.give_into(fields)
    f5_mint(fields^, result)


def pde_fn_run(operation: Int, aa: Int, pp: Int, ff: Int, result: Int) raises:
    """ONE public pde function (a PDE_OP_* code) over the request's words (module note), in the door's order of
    reads (bindings/pde_door.mojo `_heat` .. `_burgers`); the RESULT's handle into `result`."""
    var a = f5_ints(aa)
    var q = f5_ints(pp)
    var f = f5_floats(ff)
    var wide = q[unsafe_offset=_I_WORD] == STEPPER_FLOAT64
    if operation == PDE_OP_HEAT or operation == PDE_OP_HEAT_BACKWARD:
        var fname = pde_op_name(operation)
        var shape = _field(q, 0)
        pde_check_shape(shape, "u0", fname, _FD_MIN_POINTS, 3)
        var rank = len(shape)
        var diffusivity = _nonnegative(f[unsafe_offset=_F_COEF], "diffusivity", fname)
        var dt = _positive(f[unsafe_offset=_F_DT], "dt", fname)
        var steps = pde_count(q[unsafe_offset=_I_STEPS], "steps", fname, 0)
        var dx = _per_axis(a[unsafe_offset=_A_TUPLE_A], q[unsafe_offset=_I_TUPLE_A] != 0, q[unsafe_offset=_I_COUNT_A], f[unsafe_offset=_F_NUMBER_A], rank, "dx", fname,
                           True)
        var bc = pde_bc_code(f5_lent_text(a[unsafe_offset=_A_TEXT0], q[unsafe_offset=_I_TEXT0]), fname)
        var g = pde_finite(f[unsafe_offset=_F_BC_VALUE], "bc_value", fname)
        var scheme = pde_heat_scheme(f5_lent_text(a[unsafe_offset=_A_TEXT1], q[unsafe_offset=_I_TEXT1]), fname)
        var iters = pde_count(q[unsafe_offset=_I_ITERS], "iterations", fname, 1)
        var r = pde_heat_plan(shape, diffusivity, dt, steps, dx, bc, g, scheme, iters, wide)
        _with_coefficient(r, a, q, shape, fname, False)
        _finished(r^, operation, a, q, shape, fname, result)
    elif operation == PDE_OP_ADVECTION or operation == PDE_OP_ADVECTION_BACKWARD:
        var fname = pde_op_name(operation)
        var shape = _field(q, 0)
        pde_check_shape(shape, "u0", fname, _FD_MIN_POINTS, 3)
        var rank = len(shape)
        var velocity = _per_axis(a[unsafe_offset=_A_TUPLE_A], q[unsafe_offset=_I_TUPLE_A] != 0, q[unsafe_offset=_I_COUNT_A], f[unsafe_offset=_F_NUMBER_A], rank,
                                 "velocity", fname, False)
        var dt = _positive(f[unsafe_offset=_F_DT], "dt", fname)
        var steps = pde_count(q[unsafe_offset=_I_STEPS], "steps", fname, 0)
        var dx = _per_axis(a[unsafe_offset=_A_TUPLE_B], q[unsafe_offset=_I_TUPLE_B] != 0, q[unsafe_offset=_I_COUNT_B], f[unsafe_offset=_F_NUMBER_B], rank, "dx", fname,
                           True)
        var bc = pde_bc_code(f5_lent_text(a[unsafe_offset=_A_TEXT0], q[unsafe_offset=_I_TEXT0]), fname)
        var g = pde_finite(f[unsafe_offset=_F_BC_VALUE], "bc_value", fname)
        var scheme = pde_adv_scheme(f5_lent_text(a[unsafe_offset=_A_TEXT1], q[unsafe_offset=_I_TEXT1]), fname)
        var r = pde_advection_plan(shape, velocity, dt, steps, dx, bc, g, scheme, wide)
        _with_coefficient(r, a, q, shape, fname, True)
        if r.coefficient != 0 and scheme != PDE_ADV_UPWIND:
            # (u_tt = c (c u_x)_x, not c^2 u_xx, where c varies: another step, not this one with a field in it)
            raise Error("ValueError: " + pde_where(fname) + "a coefficient field takes scheme='upwind': the Lax-Wendroff step here is "
                        + "that of a constant velocity, without the terms in the velocity's own differences")
        _finished(r^, operation, a, q, shape, fname, result)
    elif operation == PDE_OP_WAVE or operation == PDE_OP_WAVE_BACKWARD:
        var fname = pde_op_name(operation)
        var shape = _field(q, 0)
        pde_check_shape(shape, "u0", fname, _FD_MIN_POINTS, 3)
        var rank = len(shape)
        var speed = _nonnegative(f[unsafe_offset=_F_COEF], "speed", fname)
        var dt = _positive(f[unsafe_offset=_F_DT], "dt", fname)
        var steps = pde_count(q[unsafe_offset=_I_STEPS], "steps", fname, 0)
        var dx = _per_axis(a[unsafe_offset=_A_TUPLE_A], q[unsafe_offset=_I_TUPLE_A] != 0, q[unsafe_offset=_I_COUNT_A], f[unsafe_offset=_F_NUMBER_A], rank, "dx", fname,
                           True)
        var bc = pde_bc_code(f5_lent_text(a[unsafe_offset=_A_TEXT0], q[unsafe_offset=_I_TEXT0]), fname)
        var g = pde_finite(f[unsafe_offset=_F_BC_VALUE], "bc_value", fname)
        var r = pde_wave_plan(shape, speed, dt, steps, dx, bc, g, wide)
        if a[unsafe_offset=1] != 0:
            var v = _field(q, 1)
            pde_check_shape(v, "v0", fname, _FD_MIN_POINTS, 3)
            pde_check_like(v, shape, "v0", fname)
            r.in1 = a[unsafe_offset=1]
        _with_coefficient(r, a, q, shape, fname, False)
        _finished(r^, operation, a, q, shape, fname, result)
    elif operation == PDE_OP_SHALLOW_WATER:
        var fname = String("shallow_water")
        # the door's order: h admitted (1 to 2 axes), h is 2-D, hu and hv admitted, one shape
        var h = _field(q, 0)
        pde_check_shape(h, "h", fname, 2, 2)
        if len(h) != 2:
            raise Error("ValueError: " + pde_where(fname) + "h must be a 2-D field (ny, nx), got shape "
                        + shape_text(h))
        var hu = _field(q, 1)
        pde_check_shape(hu, "hu", fname, 2, 2)
        var hv = _field(q, 2)
        pde_check_shape(hv, "hv", fname, 2, 2)
        if not same_ints(hu, h) or not same_ints(hv, h):
            raise Error("ValueError: " + pde_where(fname) + "h, hu and hv must have one shape, got "
                        + shape_text(h) + ", " + shape_text(hu) + " and " + shape_text(hv))
        var adaptive = q[unsafe_offset=_I_DT_GIVEN] == 0
        var dt = 0.0 if adaptive else _positive(f[unsafe_offset=_F_DT], "dt", fname)
        var cfl = _positive(f[unsafe_offset=_F_CFL], "cfl", fname)
        var steps = pde_count(q[unsafe_offset=_I_STEPS], "steps", fname, 0)
        var dx = _positive(f[unsafe_offset=_F_DX], "dx", fname)
        var dy = _positive(f[unsafe_offset=_F_DY], "dy", fname)
        var grav = _positive(f[unsafe_offset=_F_GRAV], "grav", fname)
        var bc = pde_sw_bc_code(f5_lent_text(a[unsafe_offset=_A_TEXT0], q[unsafe_offset=_I_TEXT0]), fname)
        var r = pde_shallow_water_plan(h, adaptive, dt, cfl, steps, dx, dy, grav, bc, wide)
        r.in0 = a[unsafe_offset=0]
        r.in1 = a[unsafe_offset=1]
        r.in2 = a[unsafe_offset=2]
        r.there = _marks(q)
        var fields = List[ResultArray]()
        var answers = LentAnswers(r.there != 0)
        var dtype = MEMBER_F64 if wide else MEMBER_F32
        if answers.there:
            var bytes = (8 if wide else 4) * f5_count(h)
            r.out0 = answers.make(String("h"), dtype, h, bytes, 0)
            r.out1 = answers.make(String("hu"), dtype, h, bytes, 0)
            r.out2 = answers.make(String("hv"), dtype, h, bytes, 0)
        else:
            fields.append(f5_field(String("h"), dtype, h, False))
            fields.append(f5_field(String("hu"), dtype, h, False))
            fields.append(f5_field(String("hv"), dtype, h, False))
            r.out0 = f5_addr(fields[0])
            r.out1 = f5_addr(fields[1])
            r.out2 = f5_addr(fields[2])
        var t32 = List[Float32](length=1, fill=Float32(0))
        var t64 = List[Float64](length=1, fill=0.0)  # a float64 call's
        r.out_t = Int(t64.unsafe_ptr()) if wide else Int(t32.unsafe_ptr())
        _run_steps(a, q, r)
        # PACK: Python's float of the time in the call's word (the door's `Float64(tp[0])`), a host number on either column
        var time = f5_field(String("t"), MEMBER_F64, List[Int](), True)
        f5_fill(time, [t64[0] if wide else Float64(t32[0])])
        _ = len(t32) + len(t64)
        fields.append(time^)
        answers.give_into(fields)
        f5_mint(fields^, result)
    elif operation == PDE_OP_POISSON_SPECTRAL or operation == PDE_OP_HEAT_SPECTRAL:
        var fname = pde_op_name(operation)
        var heat = operation == PDE_OP_HEAT_SPECTRAL
        var shape = _field(q, 0)
        pde_check_shape(shape, String("u0") if heat else String("f"), fname, 1, 3)
        var rank = len(shape)
        var length = _per_axis(a[unsafe_offset=_A_TUPLE_A], q[unsafe_offset=_I_TUPLE_A] != 0, q[unsafe_offset=_I_COUNT_A], f[unsafe_offset=_F_NUMBER_A], rank, "length",
                               fname, True)
        var diffusivity = 0.0
        var t = 0.0
        if heat:
            diffusivity = _nonnegative(f[unsafe_offset=_F_COEF], "diffusivity", fname)
            t = _nonnegative(f[unsafe_offset=_F_T], "t", fname)
        var r = pde_spectral_plan(operation, shape, length, diffusivity, t, wide)
        r.there = _marks(q)
        _single(r^, a, q, shape, result)
    elif operation == PDE_OP_BURGERS_SPECTRAL:
        var fname = String("spectral_burgers")
        var shape = _field(q, 0)
        pde_check_shape(shape, "u0", fname, 2, 1)
        var steps = pde_count(q[unsafe_offset=_I_STEPS], "steps", fname, 0)
        # the door's order of the reads: steps, length, viscosity, dt
        var length = _positive(f[unsafe_offset=_F_LENGTH], "length", fname)
        var viscosity = _nonnegative(f[unsafe_offset=_F_COEF], "viscosity", fname)
        var dt = _positive(f[unsafe_offset=_F_DT], "dt", fname)
        var r = pde_burgers_plan(shape, steps, length, viscosity, dt, wide)
        r.there = _marks(q)
        _single(r^, a, q, shape, result)
    else:
        raise Error("RuntimeError: mojolearn.pde: unknown operation " + String(operation))


def pde_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != PDE_FN_ADDRESSES or np != PDE_FN_INTS or nf != PDE_FN_FLOATS
                or not aa or not pp or not ff or not result):
            raise Error("RuntimeError: pde function entry: the request layout differs")
        # the entry mints the RESULT and writes its handle into `result` (audit-p3-f3b SN2 "entry_result")
        pde_fn_run(operation, aa, pp, ff, result)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
