# SPDX-License-Identifier: Apache-2.0
"""THE ASTRO FAMILY'S TYPED FUNCTION ENTRY (lane P3-F5 FN-SCI, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 4.4 "a
RUN the door sequences"): the work bindings/astro_door.mojo does between its UNPACK and the table
"mojolearn.astro.v1", as typed Mojo the generic C function call (core/function_call.mojo) reaches through the route
row of core/function_rows_f5.mojo. Python-free. Every decision is the door's own core body, CALLED, never copied
(astro/astro_run.mojo: the item plan and broadcast strides, the output and trajectory shapes, the header words, the
Euler sequence, the method and force codes, every range refusal; astro/orbit.mojo `astro_times_check`); the door
keeps its UNPACK / PACK until the Python pass, which switches its RUN part to this file's `astro_fn_run`.

OPERATIONS: the door's AS_DOOR_* codes (1 quaternion_multiply .. 28 ballistic_trajectory; ASTRO_FN_OPERATIONS).

THE C FORM (core/schema/functions/astro.json): every input is an array argument (a Python int or float is a
one-element vector); an input of item width 1 is a vector of items, of width w an (items, w) matrix, a rotation
matrix an (items, 3, 3) array; an input given with ONE item is broadcast to every item (the door's rule); outputs
are (items,), (items, w), (items, 3, 3) or (bodies, T, 3). A caller holding a grid of items flattens its leading axes
(row-major: the same items in the same order); the door's output grid shape is Python's.

THE REQUEST (descriptor; all words borrowed for the call; the generic call keeps the buffers):
  addresses (ASTRO_FN_ADDRESSES): 0..5 the inputs (float32, row-major), 6..11 the outputs (float32), 12 the
    column's astro table (the route row's companion: astro/host/native.mojo or astro/native.mojo `astro_native_v1`),
    13 the first lent text (seq, method), 14 the second (force_model)
  ints (ASTRO_FN_INTS): 0..5 each input's rows, 6..11 each input's second axis, 12 the third axis of a rank-3
    input, 13 scalar_first, 14 inverse, 15 degrees / deg, 16 max_iter / newton_iterations / max_steps, 17 18 the
    lent texts' byte counts, 19..24 the outputs' capacities (float32 words)
  floats (ASTRO_FN_FLOATS): 0..15 the table's F_* words as the door fills them (astro/plan.mojo), 16 dt given
    (1.0) or None (0.0), 17 first_step given / None

CARE: once per call: the door's plan over at most six input shapes, one header, one table call; the times check is
the door's one pass over T. Nothing per item here. State: none (two libraries in one process share nothing)."""
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_call, native_descriptor_report
from core.fn_f5_shared import f5_lent_text, f5_shape_text, f5_companion, f5_ints, f5_floats, F5IntPtr, F5FloatPtr
from astro.plan import (
    ASTRO_OP_QUAT_MULTIPLY, ASTRO_OP_QUAT_ROTATE, ASTRO_OP_QUAT_SLERP, ASTRO_OP_QUAT_TO_MATRIX,
    ASTRO_OP_MATRIX_TO_QUAT, ASTRO_OP_QUAT_TO_EULER, ASTRO_OP_EULER_TO_QUAT, ASTRO_OP_GEODETIC_TO_ECEF,
    ASTRO_OP_ECEF_TO_GEODETIC, ASTRO_OP_TO_LOCAL, ASTRO_OP_FROM_LOCAL, ASTRO_OP_ECI_ROTATE, ASTRO_OP_EARTH_ROTATION,
    ASTRO_OP_HAVERSINE, ASTRO_OP_VINCENTY_INVERSE, ASTRO_OP_VINCENTY_DIRECT, ASTRO_OP_KEPLER_TO_STATE,
    ASTRO_OP_STATE_TO_KEPLER, ASTRO_OP_KEPLER_PROPAGATE, OW_SF, OW_INVERSE, OW_DEG, OW_IN_KIND, OW_OUT_KIND,
    OW_MAXIT, OW_FORCE, F_PARAM, F_MU, F_J2, F_REQ, F_BC, F_RHO0, F_H0, F_HSCALE, F_OMEGA, F_G, F_DT, F_RTOL, F_ATOL,
    F_MAXSTEP, F_FIRST, F_T0, ASTRO_FORCE_BALLISTIC,
)
from astro.orbit import astro_times_check
from astro.astro_run import (
    ASTRO_MAX_ELEMENTS, AstroPlan, astro_where, astro_positive, astro_count, astro_plan, astro_out_shape,
    astro_trajectory_shape, astro_blank, astro_floats, astro_words, astro_orbit_words, astro_euler_seq,
    astro_euler_check_three, astro_vincenty_check_iter, astro_kepler_check_iter, astro_method, astro_force,
    astro_fixed_step, astro_check_atol, astro_max_steps_word, astro_check_drag, astro_check_fixed_span,
)

comptime ASTRO_FN_ABI = "mojolearn.astro.functions.v1"
comptime ASTRO_FN_OPERATION_COUNT = 29
comptime ASTRO_FN_ADDRESSES = 15
comptime ASTRO_FN_INTS = 25
comptime ASTRO_FN_FLOATS = 18
#: The operation list a tool reads (the door's AS_DOOR_* codes; 0 is not an operation).
comptime ASTRO_FN_OPERATIONS = "1 quaternion_multiply -;2 quaternion_rotate -;3 quaternion_slerp -;4 quaternion_to_matrix -;5 matrix_to_quaternion -;6 quaternion_to_euler -;7 euler_to_quaternion -;8 geodetic2ecef -;9 ecef2geodetic -;10 ecef2enu -;11 ecef2ned -;12 geodetic2enu -;13 geodetic2ned -;14 enu2ecef -;15 ned2ecef -;16 enu2geodetic -;17 ned2geodetic -;18 eci_to_ecef -;19 ecef_to_eci -;20 earth_rotation_angle -;21 haversine_distance radius;22 vincenty_inverse tol;23 vincenty_direct tol;24 kepler_to_state mu;25 state_to_kepler mu;26 kepler_propagate mu;27 propagate_orbits -;28 ballistic_trajectory -"

# the request's slots (module note)
comptime _A_OUT = 6
comptime _A_TABLE = 12
comptime _A_TEXT0 = 13
comptime _A_TEXT1 = 14
comptime _I_COLS = 6
comptime _I_THIRD = 12
comptime _I_SF = 13
comptime _I_INVERSE = 14
comptime _I_DEG = 15
comptime _I_ITER = 16
comptime _I_TEXT0 = 17
comptime _I_TEXT1 = 18
comptime _I_CAP = 19
comptime _F_DT_GIVEN = 16
comptime _F_FIRST_GIVEN = 17

#: an input's form in the C request: a vector of items, an (items, w) matrix, an (items, 3, 3) array
comptime _VEC = 1
comptime _MAT = 2
comptime _VOL = 3


@fieldwise_init
struct _AstroCall(Movable):
    """One call's door work: its name (the refusals' `where`), the table operation, the inputs' names, C forms
    and item widths, the outputs' item widths (a trajectory: -1), the operation's own words."""
    var name: String
    var op: Int
    var names: List[String]
    var forms: List[Int]
    var widths: List[Int]
    var outs: List[Int]


def _shape(q: F5IntPtr, k: Int, form: Int) -> List[Int]:
    """Input k's shape as the door's admission sees it (module note, THE C FORM)."""
    var shape = List[Int](length=1, fill=q[k])
    if form == _MAT or form == _VOL:
        shape.append(q[_I_COLS + k])
    if form == _VOL:
        shape.append(q[_I_THIRD])
    return shape^


def _admit_shapes(q: F5IntPtr, call: _AstroCall, where: String) raises -> List[List[Int]]:
    """Each input's shape, refused as the door's `_admit` refuses it (empty; more elements than the kernels index),
    in the inputs' order."""
    var shapes = List[List[Int]]()
    for k in range(len(call.names)):  # small-loop(at most six inputs)
        var shape = _shape(q, k, call.forms[k])
        var n = astro_count(shape)
        if n == 0:
            raise Error("ValueError: " + where + ": " + call.names[k] + " is empty, shape " + f5_shape_text(shape))
        if n > ASTRO_MAX_ELEMENTS:
            raise Error("ValueError: " + where + ": " + call.names[k] + " has " + String(n) + " elements; at most "
                        + String(ASTRO_MAX_ELEMENTS) + " are supported")
        shapes.append(shape^)
    return shapes^


def _capacity(q: F5IntPtr, o: Int, shape: List[Int], where: String) raises:
    """Output o's buffer holds the door's output shape (the generic call sized it by the items; an operation whose
    items differ from every input's rows, one-axis Euler angles given as a matrix, is refused before here)."""
    var need = astro_count(shape)
    if q[_I_CAP + o] < need:
        raise Error("RuntimeError: " + where + ": output " + String(o) + " holds " + String(q[_I_CAP + o])
                    + " words, the call writes " + String(need))


def _run(a: F5IntPtr, q: F5IntPtr, call: _AstroCall, plan: AstroPlan, var p: List[Int], f: List[Float64],
         where: String) raises:
    """The door's `_run`: the table of this column (the route row's companion) with the inputs' and outputs'
    addresses, the header over the operation's words, the float words. The kernel's refusal propagates unchanged."""
    var addresses = List[Int]()
    for k in range(len(call.names)):  # small-loop(at most six inputs)
        addresses.append(a[k])
    var words: List[Int]
    if call.outs[0] < 0:
        var t_count = q[2]
        var shape = astro_trajectory_shape(plan, t_count, where)
        _capacity(q, 0, shape, where)
        _capacity(q, 1, shape, where)
        addresses.append(a[_A_OUT])
        addresses.append(a[_A_OUT + 1])
        words = astro_orbit_words(p^, plan, t_count, call.op != ASTRO_OP_KEPLER_PROPAGATE)
    else:
        for o in range(len(call.outs)):  # small-loop(at most six outputs)
            _capacity(q, o, astro_out_shape(plan, call.outs[o], where), where)
            addresses.append(a[_A_OUT + o])
        words = astro_words(p^, plan, call.outs)
    var table = f5_companion(a[_A_TABLE])
    _ = native_descriptor_call(table, call.op, addresses, words, f)
    _ = len(addresses)
    _ = len(words)


def _plan(q: F5IntPtr, call: _AstroCall, where: String) raises -> AstroPlan:
    """The inputs admitted (`_admit_shapes`), then the door's item plan (`astro_plan`: broadcast strides and its
    "has k items where the others have n" refusal)."""
    var shapes = _admit_shapes(q, call, where)
    return astro_plan(shapes, call.widths, call.names, where)


def _orbit_plan(q: F5IntPtr, full: _AstroCall, where: String) raises -> AstroPlan:
    """A propagation's inputs admitted in the door's order (r0, v0, then the times), then the item plan of r0 and v0
    (the times are shared by every body: stride 0, `astro_orbit_words`)."""
    var shapes = _admit_shapes(q, full, where)
    var bodies = List[List[Int]]()
    bodies.append(shapes[0].copy())
    bodies.append(shapes[1].copy())
    return astro_plan(bodies, [3, 3], _names("r0", "v0"), where)


def _names(var a: String, var b: String) -> List[String]:
    var out = List[String]()
    out.append(a^)
    out.append(b^)
    return out^


def _flag(q: F5IntPtr, slot: Int) -> Int:
    return 1 if q[slot] != 0 else 0


def _call(var name: String, op: Int, var names: List[String], var forms: List[Int], var widths: List[Int],
          var outs: List[Int]) -> _AstroCall:
    return _AstroCall(name^, op, names^, forms^, widths^, outs^)


def _local_names(operation: Int) -> List[String]:
    """The local-frame functions' first three names (the door's xyz / llh / enu / ned lists)."""
    var out = List[String]()
    if operation == 10 or operation == 11:
        out = [String("x"), String("y"), String("z")]
    elif operation == 12 or operation == 13:
        out = [String("lat"), String("lon"), String("h")]
    elif operation == 14 or operation == 16:
        out = [String("e1"), String("n1"), String("u1")]
    else:
        out = [String("n"), String("e"), String("d")]
    out.append(String("lat0"))
    out.append(String("lon0"))
    out.append(String("h0"))
    return out^


def _local_name(operation: Int) -> String:
    if operation == 10:
        return String("ecef2enu")
    if operation == 11:
        return String("ecef2ned")
    if operation == 12:
        return String("geodetic2enu")
    if operation == 13:
        return String("geodetic2ned")
    if operation == 14:
        return String("enu2ecef")
    if operation == 15:
        return String("ned2ecef")
    if operation == 16:
        return String("enu2geodetic")
    return String("ned2geodetic")


def _attitude(operation: Int, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr) raises:
    """1 .. 7: the door's `_quat_multiply` .. `_euler_to_quat`, in their order."""
    var p = astro_blank()
    var call: _AstroCall
    if operation == 1:
        call = _call("quaternion_multiply", ASTRO_OP_QUAT_MULTIPLY, _names("p", "q"), [_MAT, _MAT], [4, 4], [4])
    elif operation == 2:
        call = _call("quaternion_rotate", ASTRO_OP_QUAT_ROTATE, _names("q", "vectors"), [_MAT, _MAT], [4, 3], [3])
        p[OW_INVERSE] = _flag(q, _I_INVERSE)
    elif operation == 3:
        var names = _names("q0", "q1")
        names.append(String("t"))
        call = _call("quaternion_slerp", ASTRO_OP_QUAT_SLERP, names^, [_MAT, _MAT, _VEC], [4, 4, 1], [4])
    elif operation == 4:
        call = _call("quaternion_to_matrix", ASTRO_OP_QUAT_TO_MATRIX, [String("q")], [_MAT], [4], [9])
    elif operation == 5:
        call = _call("matrix_to_quaternion", ASTRO_OP_MATRIX_TO_QUAT, [String("matrix")], [_VOL], [9], [4])
    elif operation == 6:
        var where = astro_where("quaternion_to_euler")
        var nax = astro_euler_seq(f5_lent_text(a[_A_TEXT0], q[_I_TEXT0]), where, p)
        astro_euler_check_three(nax, where)
        p[OW_DEG] = _flag(q, _I_DEG)
        call = _call("quaternion_to_euler", ASTRO_OP_QUAT_TO_EULER, [String("q")], [_MAT], [4], [3])
    else:
        var where = astro_where("euler_to_quaternion")
        var nax = astro_euler_seq(f5_lent_text(a[_A_TEXT0], q[_I_TEXT0]), where, p)
        p[OW_DEG] = _flag(q, _I_DEG)
        # the C form of `angles`: an (items, len(seq)) matrix, or a vector of items for one axis ("[n] or [n,k]",
        # a vector read as k = 1). One axis given as a wider matrix has more items than rows: Python reads every
        # element as an item, the C call's outputs are sized by the rows, so that form is refused in words.
        if nax == 1 and q[_I_COLS] != 1:
            raise Error("ValueError: " + where + ": angles of a one-axis seq are given to the C library as a vector"
                        + " (or an (items, 1) matrix), got shape " + f5_shape_text(_shape(q, 0, _MAT)))
        call = _call("euler_to_quaternion", ASTRO_OP_EULER_TO_QUAT, [String("angles")],
                     [_VEC if nax == 1 else _MAT], [nax], [4])
    p[OW_SF] = _flag(q, _I_SF)
    var where = astro_where(call.name)
    var plan = _plan(q, call, where)
    _run(a, q, call, plan, p^, astro_floats(), where)


def _frames(operation: Int, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr) raises:
    """8 .. 20: the door's `_three_in_three_out`, `_local`, `_eci`, `_era` (ell is refused by the schema, as the
    door's `_ell`, before any array)."""
    var p = astro_blank()
    var call: _AstroCall
    if operation == 8 or operation == 9:
        var names: List[String] = [String("lat"), String("lon"), String("alt")]
        if operation == 9:
            names = [String("x"), String("y"), String("z")]
        p[OW_DEG] = _flag(q, _I_DEG)
        call = _call("geodetic2ecef" if operation == 8 else "ecef2geodetic",
                     ASTRO_OP_GEODETIC_TO_ECEF if operation == 8 else ASTRO_OP_ECEF_TO_GEODETIC, names^,
                     [_VEC, _VEC, _VEC], [1, 1, 1], [1, 1, 1])
    elif operation >= 10 and operation <= 17:
        p[OW_DEG] = _flag(q, _I_DEG)
        # (in_kind, out_kind) of the door's dispatch: to local 10-13, from local 14-17
        var to_local = operation <= 13
        p[OW_IN_KIND] = 1 if (operation == 12 or operation == 13 or operation == 15 or operation == 17) else 0
        p[OW_OUT_KIND] = 1 if (operation == 11 or operation == 13 or operation == 16 or operation == 17) else 0
        call = _call(_local_name(operation), ASTRO_OP_TO_LOCAL if to_local else ASTRO_OP_FROM_LOCAL,
                     _local_names(operation), [_VEC, _VEC, _VEC, _VEC, _VEC, _VEC], [1, 1, 1, 1, 1, 1], [1, 1, 1])
    elif operation == 18 or operation == 19:
        p[OW_OUT_KIND] = 1 if operation == 18 else 0
        call = _call("eci_to_ecef" if operation == 18 else "ecef_to_eci", ASTRO_OP_ECI_ROTATE,
                     [String("x"), String("y"), String("z"), String("era")], [_VEC, _VEC, _VEC, _VEC], [1, 1, 1, 1],
                     [1, 1, 1])
    else:
        call = _call("earth_rotation_angle", ASTRO_OP_EARTH_ROTATION, _names("jd_day", "jd_fraction"), [_VEC, _VEC],
                     [1, 1], [1])
    var where = astro_where(call.name)
    var plan = _plan(q, call, where)
    _run(a, q, call, plan, p^, astro_floats(), where)


def _geodesy_kepler(operation: Int, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr) raises:
    """21 .. 26: the door's `_haversine`, `_vincenty`, `_kepler_to_state`, `_state_to_kepler`, `_kepler_propagate`:
    the range refusals first (`astro_positive`, the iteration checks), as the door makes them before the arrays."""
    var p = astro_blank()
    var fl = astro_floats()
    var call: _AstroCall
    if operation == 21:
        var where = astro_where("haversine_distance")
        fl[F_PARAM] = astro_positive(f[F_PARAM], "radius", where)
        p[OW_DEG] = _flag(q, _I_DEG)
        call = _call("haversine_distance", ASTRO_OP_HAVERSINE,
                     [String("lat1"), String("lon1"), String("lat2"), String("lon2")], [_VEC, _VEC, _VEC, _VEC],
                     [1, 1, 1, 1], [1])
    elif operation == 22 or operation == 23:
        var inverse = operation == 22
        var name = String("vincenty_inverse") if inverse else String("vincenty_direct")
        var where = astro_where(name)
        p[OW_DEG] = _flag(q, _I_DEG)
        fl[F_PARAM] = astro_positive(f[F_PARAM], "tol", where)
        p[OW_MAXIT] = astro_vincenty_check_iter(q[_I_ITER], where)
        var names: List[String] = [String("lat1"), String("lon1"), String("lat2"), String("lon2")]
        if not inverse:
            names = [String("lat1"), String("lon1"), String("azimuth1"), String("distance")]
        call = _call(name^, ASTRO_OP_VINCENTY_INVERSE if inverse else ASTRO_OP_VINCENTY_DIRECT, names^,
                     [_VEC, _VEC, _VEC, _VEC], [1, 1, 1, 1], [1, 1, 1])
    elif operation == 24:
        var where = astro_where("kepler_to_state")
        fl[F_PARAM] = astro_positive(f[F_PARAM], "mu", where)
        p[OW_DEG] = _flag(q, _I_DEG)
        call = _call("kepler_to_state", ASTRO_OP_KEPLER_TO_STATE,
                     [String("a"), String("ecc"), String("inc"), String("raan"), String("argp"), String("nu")],
                     [_VEC, _VEC, _VEC, _VEC, _VEC, _VEC], [1, 1, 1, 1, 1, 1], [3, 3])
    elif operation == 25:
        var where = astro_where("state_to_kepler")
        fl[F_PARAM] = astro_positive(f[F_PARAM], "mu", where)
        p[OW_DEG] = _flag(q, _I_DEG)
        call = _call("state_to_kepler", ASTRO_OP_STATE_TO_KEPLER, _names("r", "v"), [_MAT, _MAT], [3, 3],
                     [1, 1, 1, 1, 1, 1])
    else:
        var where = astro_where("kepler_propagate")
        fl[F_PARAM] = astro_positive(f[F_PARAM], "mu", where)
        p[OW_MAXIT] = astro_kepler_check_iter(q[_I_ITER], where)
        # r0, v0 give the items; t (input 2, a vector: the door's `_times` rank rule holds by the C form) the times
        var full = _call("kepler_propagate", ASTRO_OP_KEPLER_PROPAGATE, [String("r0"), String("v0"), String("t")],
                         [_MAT, _MAT, _VEC], [3, 3, 1], [-1])
        _run(a, q, full, _orbit_plan(q, full, where), p^, fl, where)
        return
    var where = astro_where(call.name)
    var plan = _plan(q, call, where)
    _run(a, q, call, plan, p^, fl, where)


def _propagate(ballistic: Bool, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr) raises:
    """27, 28: the door's `_propagate`, in its order: the method, the force model, t0, dt (given exactly when the
    method takes a fixed step), rtol, atol, max_step, first_step, max_steps, the model's floats, the drag rule, then
    r0, v0, t_eval, the times check and the fixed-step span."""
    var where = astro_where("ballistic_trajectory" if ballistic else "propagate_orbits")
    var method = f5_lent_text(a[_A_TEXT0], q[_I_TEXT0])
    var op = astro_method(method, where)
    var p = astro_blank()
    var fl = astro_floats()
    var force = ASTRO_FORCE_BALLISTIC
    if not ballistic:
        force = astro_force(f5_lent_text(a[_A_TEXT1], q[_I_TEXT1]), where)
    p[OW_FORCE] = force
    fl[F_T0] = f[F_T0]
    var fixed = astro_fixed_step(op)
    if fixed:
        if f[_F_DT_GIVEN] == 0.0:
            raise Error("ValueError: " + where + ": method '" + method + "' takes a fixed step: give dt")
        fl[F_DT] = astro_positive(f[F_DT], "dt", where)
    elif f[_F_DT_GIVEN] != 0.0:
        raise Error("ValueError: " + where + ": dt is the fixed-step methods' step; 'RK45' chooses its own"
                    + " (use max_step or first_step)")
    fl[F_RTOL] = astro_positive(f[F_RTOL], "rtol", where)
    fl[F_ATOL] = f[F_ATOL]
    astro_check_atol(fl[F_ATOL], where)
    fl[F_MAXSTEP] = astro_positive(f[F_MAXSTEP], "max_step", where)
    if f[_F_FIRST_GIVEN] != 0.0:
        fl[F_FIRST] = astro_positive(f[F_FIRST], "first_step", where)
    p[OW_MAXIT] = astro_max_steps_word(q[_I_ITER], where)
    if ballistic:
        fl[F_G] = f[F_G]
        fl[F_BC] = f[F_BC]
        fl[F_RHO0] = f[F_RHO0]
        fl[F_H0] = f[F_H0]
        fl[F_HSCALE] = astro_positive(f[F_HSCALE], "scale_height", where)
    else:
        fl[F_MU] = astro_positive(f[F_MU], "mu", where)
        fl[F_J2] = f[F_J2]
        fl[F_REQ] = astro_positive(f[F_REQ], "r_eq", where)
        fl[F_BC] = f[F_BC]
        fl[F_RHO0] = f[F_RHO0]
        fl[F_H0] = f[F_H0]
        fl[F_HSCALE] = astro_positive(f[F_HSCALE], "scale_height", where)
        fl[F_OMEGA] = f[F_OMEGA]
    astro_check_drag(force, op, ballistic, fl[F_BC], where)
    var name = String("ballistic_trajectory") if ballistic else String("propagate_orbits")
    var full = _call(name^, op, [String("r0"), String("v0"), String("t_eval")], [_MAT, _MAT, _VEC], [3, 3, 1], [-1])
    var plan = _orbit_plan(q, full, where)
    var t_count = q[2]
    astro_times_check(a[2], t_count, fl[F_T0])
    if fixed:
        astro_check_fixed_span(a[2], t_count, fl[F_T0], fl[F_DT], where)
    _run(a, q, full, plan, p^, fl, where)


def astro_fn_run(operation: Int, aa: Int, pp: Int, ff: Int) raises:
    """ONE public astro function (an AS_DOOR_* code) over the request's words (module note). The body the C path
    runs, and the one the door's RUN part switches to in the Python pass."""
    var a = f5_ints(aa)
    var q = f5_ints(pp)
    var f = f5_floats(ff)
    if operation >= 1 and operation <= 7:
        _attitude(operation, a, q, f)
    elif operation >= 8 and operation <= 20:
        _frames(operation, a, q, f)
    elif operation >= 21 and operation <= 26:
        _geodesy_kepler(operation, a, q, f)
    elif operation == 27 or operation == 28:
        _propagate(operation == 28, a, q, f)
    else:
        raise Error("RuntimeError: mojolearn.astro: unknown operation " + String(operation))


def astro_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != ASTRO_FN_ADDRESSES or np != ASTRO_FN_INTS or nf != ASTRO_FN_FLOATS
                or not aa or not pp or not ff or not result):
            raise Error("RuntimeError: astro function entry: the request layout differs")
        astro_fn_run(operation, aa, pp, ff)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
