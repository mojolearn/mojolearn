# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ASTRO FAMILY'S TYPED FUNCTION ENTRY (lane P3-F5 FN-SCI, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 4.4 "a
RUN the door sequences"): the work bindings/astro_door.mojo does between its UNPACK and the table
"mojolearn.astro.v1", as typed Mojo the generic C function call (core/function_call.mojo) reaches through the route
row of astro/function_rows_astro.mojo. Python-free. Every decision is the door's own core body, CALLED, never copied
(astro/astro_run.mojo: the item plan and broadcast strides, the output and trajectory shapes, the header words, the
Euler sequence, the method and force codes, every range refusal; astro/orbit.mojo `astro_times_check`); the door
keeps its UNPACK / PACK until the Python pass, which switches its RUN part to this file's `astro_fn_run`.

OPERATIONS: the door's AS_DOOR_* codes (1 quaternion_multiply .. 28 ballistic_trajectory; ASTRO_FN_OPERATIONS).

THE C FORM (core/schema/functions/astro.json; audit-p3-f5): every input is an array argument of ANY rank, exactly as
Python takes it (the ABI 9 ranked form: its rank and extents reach this entry as ints, audit-p3-f3b SN1 "rank_pack" /
"extents_pack"); a Python int or float is a rank-0 array. The door's `astro_plan` reads the caller's shapes (width 1:
every element an item; width w: the last axis is w; a rotation matrix: the last two axes (3, 3); one item broadcast).
The outputs are the fields of a RESULT this entry mints (audit-p3-f3b SN2 "entry_result") in Python's shapes
(`astro_out_shape`: the item grid of the first full input plus the width, (4,) for one quaternion, (1,) for an
all-scalar width-1 call, as the door returns; `astro_trajectory_shape`: (bodies..., T, 3)); a Python tuple is its
fields in order.

THE REQUEST (descriptor; all words borrowed for the call; the generic call keeps the buffers):
  addresses (ASTRO_FN_ADDRESSES): 0..5 the inputs (float32, row-major), 6 the column's astro table (the route row's
    companion: astro/host/native.mojo or astro/native.mojo `astro_native_v1`), 7 the first lent text (seq, method) or the
    frames' ell, two float64 numbers, 8 the second (force_model)
  ints (ASTRO_FN_INTS): 0..5 each input's rank, 6 + 8k input k's extents (8 words), 54 scalar_first, 55 inverse,
    56 degrees / deg, 57 max_iter / newton_iterations / max_steps (the frames: ell is given), 58 59 the lent texts' byte
    counts (the frames: 58 the count of ell's numbers), 60 + k input k's
    dtype word (float32, core/device_write.mojo DEVICE_ARRAY_BIT where it is lent on the device; a propagation's
    t_eval is then checked there: astro/times_lent.mojo)
  the constants of the orbits' forces (lane w1227), each an array of any shape or a number, None (address 0) its default:
    constant k (mu, j2, r_eq, ballistic_coefficient, rho0, h0, scale_height, omega, g: astro/plan.mojo F_MU + k) at address
    9 + k, its rank int 66 + 10 k, its extents the 8 after it, its dtype word the next. One number of the host is the float
    word F_MU + k; anything else is read by each body where it lies (astro/astro_run.mojo `AstroConstants`)
  floats (ASTRO_FN_FLOATS): 0..15 the table's F_* words as the door fills them (astro/plan.mojo), 16 dt given
    (1.0) or None (0.0), 17 first_step given / None (the union forms of the schema: chosen by the value being None,
    never by a value)
  result: the handle of the RESULT minted here

CARE: once per call: the door's plan over at most six input shapes, one header, the output buffers at their real
size (the door's `admitted_unfilled`; the kernel writes every word), one table call, one RESULT; the times check is
the door's one pass over T. Nothing per item here. State: none (two libraries in one process share nothing)."""
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_call, native_descriptor_report
from core.device_result import DeviceAnswer
from core.device_write import on_device
from core.member_dtypes import MEMBER_F32
from core.result_store import ResultArray
from core.session_context import sequence_ctx
from core.fn_f5_shared import (
    f5_lent_text, f5_shape_text, f5_companion, f5_ints, f5_floats, F5IntPtr, F5FloatPtr, f5_rank_shape, f5_field,
    f5_addr, f5_mint, f5_singles,
)
from astro.plan import (
    ASTRO_OP_QUAT_MULTIPLY, ASTRO_OP_QUAT_ROTATE, ASTRO_OP_QUAT_SLERP, ASTRO_OP_QUAT_TO_MATRIX,
    ASTRO_OP_MATRIX_TO_QUAT, ASTRO_OP_QUAT_TO_EULER, ASTRO_OP_EULER_TO_QUAT, ASTRO_OP_GEODETIC_TO_ECEF,
    ASTRO_OP_ECEF_TO_GEODETIC, ASTRO_OP_TO_LOCAL, ASTRO_OP_FROM_LOCAL, ASTRO_OP_ECI_ROTATE, ASTRO_OP_EARTH_ROTATION,
    ASTRO_OP_HAVERSINE, ASTRO_OP_VINCENTY_INVERSE, ASTRO_OP_VINCENTY_DIRECT, ASTRO_OP_KEPLER_TO_STATE,
    ASTRO_OP_STATE_TO_KEPLER, ASTRO_OP_KEPLER_PROPAGATE, W_LENT, OW_SF, OW_INVERSE, OW_DEG, OW_IN_KIND, OW_OUT_KIND,
    OW_MAXIT, OW_FORCE, F_PARAM, F_MU, F_J2, F_REQ, F_BC, F_RHO0, F_H0, F_HSCALE, F_OMEGA, F_G, F_DT, F_RTOL, F_ATOL,
    F_MAXSTEP, F_FIRST, F_T0, ASTRO_FORCE_BALLISTIC, ASTRO_GIVEN_SHIFT, F_ELL, astro_is_ivs,
)
from astro.orbit import astro_times_check
from astro.orbit_ivs import orbit_ivs_floats
from astro.times_lent import times_check_there
from astro.astro_run import (
    ASTRO_MAX_ELEMENTS, AstroConstants, AstroPlan, astro_where, astro_positive, astro_count, astro_plan_bodies, astro_out_shape,
    astro_trajectory_shape, astro_blank, astro_floats, astro_words, astro_orbit_words, astro_euler_seq,
    astro_euler_check_three, astro_vincenty_check_iter, astro_kepler_check_iter, astro_check_times_rank,
    astro_method, astro_scratch, astro_force, astro_fixed_step, astro_check_atol, astro_max_steps_word, astro_check_drag,
    astro_check_fixed_span,
)

comptime ASTRO_FN_ABI = "mojolearn.astro.functions.v1"
comptime ASTRO_FN_OPERATION_COUNT = 29
comptime ASTRO_FN_ADDRESSES = 18
comptime ASTRO_FN_INTS = 156
comptime ASTRO_FN_FLOATS = 18
#: The operation list a tool reads (the door's AS_DOOR_* codes; 0 is not an operation).
comptime ASTRO_FN_OPERATIONS = "1 quaternion_multiply -;2 quaternion_rotate -;3 quaternion_slerp -;4 quaternion_to_matrix -;5 matrix_to_quaternion -;6 quaternion_to_euler -;7 euler_to_quaternion -;8 geodetic2ecef -;9 ecef2geodetic -;10 ecef2enu -;11 ecef2ned -;12 geodetic2enu -;13 geodetic2ned -;14 enu2ecef -;15 ned2ecef -;16 enu2geodetic -;17 ned2geodetic -;18 eci_to_ecef -;19 ecef_to_eci -;20 earth_rotation_angle -;21 haversine_distance radius;22 vincenty_inverse tol;23 vincenty_direct tol;24 kepler_to_state mu;25 state_to_kepler mu;26 kepler_propagate mu;27 propagate_orbits -;28 ballistic_trajectory -"

# the request's slots (module note)
comptime _A_TABLE = 6
comptime _A_TEXT0 = 7
comptime _A_TEXT1 = 8
#: the frames' `ell` (operations 8 .. 17, which lend no text and count nothing): its numbers, whether it is given, their count
comptime _A_ELL = 7
comptime _I_ELL = 57
comptime _I_ELL_COUNT = 58
comptime _I_RANK = 0
comptime _I_EXTENTS = 6
comptime _EXTENT_WORDS = 8
comptime _I_SF = 54
comptime _I_INVERSE = 55
comptime _I_DEG = 56
comptime _I_ITER = 57
comptime _I_TEXT0 = 58
comptime _I_TEXT1 = 59
comptime _I_DTYPE = 60  # .. 65: each input's dtype word (lane w891)
comptime _A_CONSTANTS = 9  # .. 17: each constant's address
comptime _I_CONSTANTS = 66  # .. 155: each constant's rank, extents and dtype word
comptime _CONSTANT_WORDS = 10
comptime _F_DT_GIVEN = 16
comptime _F_FIRST_GIVEN = 17
#: the constants' defaults (mojolearn.astro's GM_EARTH, J2_EARTH, R_EARTH, OMEGA_EARTH)
comptime _GM_EARTH = 398600441800000.0
comptime _J2_EARTH = 0.00108262668
comptime _R_EARTH = 6378137.0
comptime _OMEGA_EARTH = 7.292115e-05


@fieldwise_init
struct _AstroCall(Movable):
    """One call's door work: its name (the refusals' `where`), the table operation, the inputs' names and item
    widths, the outputs' item widths (a trajectory: -1) and their RESULT field names (Python's tuple order); and the
    constants it gives as arrays (none for most calls)."""
    var name: String
    var op: Int
    var names: List[String]
    var widths: List[Int]
    var outs: List[Int]
    var out_names: List[String]
    var constants: AstroConstants


def _shape(q: F5IntPtr, k: Int) raises -> List[Int]:
    """Input k's shape as the caller gave it (its rank and extents: never inferred from a value)."""
    return f5_rank_shape(q, _I_RANK + k, _I_EXTENTS + _EXTENT_WORDS * k)


def _admit_shapes(q: F5IntPtr, call: _AstroCall, where: String) raises -> List[List[Int]]:
    """Each input's shape, refused as the door's `_admit` refuses it (empty; more elements than the kernels index),
    in the inputs' order."""
    var shapes = List[List[Int]]()
    for k in range(len(call.names)):  # small-loop(at most six inputs)
        var shape = _shape(q, k)
        var n = astro_count(shape)
        if n == 0:
            raise Error("ValueError: " + where + ": " + call.names[k] + " is empty, shape " + f5_shape_text(shape))
        if n > ASTRO_MAX_ELEMENTS:
            raise Error("ValueError: " + where + ": " + call.names[k] + " has " + String(n) + " elements; at most "
                        + String(ASTRO_MAX_ELEMENTS) + " are supported")
        shapes.append(shape^)
    return shapes^


def _constant(a: F5IntPtr, q: F5IntPtr, code: Int, name: String, default: Float64, above: Bool, where: String,
              mut fl: List[Float64], mut c: AstroConstants) raises:
    """Constant `code` of a force (module note): its float word where the call gives one number of the host, or none (`above`:
    refused unless above 0); else an array of the call, whose values each body's own code looks at (NaN rows: one body's
    constant spoils no other body's answer, as SciPy's laws answer NaN where a scale of an array is not above 0 and sgp4's
    array call answers NaN for a satellite that fails)."""
    var address = a[unsafe_offset=_A_CONSTANTS + code]
    if address == 0:
        fl[code] = default
        return
    var at = _I_CONSTANTS + _CONSTANT_WORDS * code
    var shape = f5_rank_shape(q, at, at + 1)
    var n = astro_count(shape)
    if n == 0:
        raise Error("ValueError: " + where + ": " + name + " is empty, shape " + f5_shape_text(shape))
    if n > ASTRO_MAX_ELEMENTS:
        raise Error("ValueError: " + where + ": " + name + " has " + String(n) + " elements; at most "
                    + String(ASTRO_MAX_ELEMENTS) + " are supported")
    var there = on_device(q[unsafe_offset=at + _CONSTANT_WORDS - 1])
    if n > 1 or there:
        c.take(code, name, address, shape, there)
        return
    var x = f5_singles(address)[unsafe_offset=0]
    fl[code] = Float64(astro_positive(x, name, where) if above else x)


def _run(a: F5IntPtr, q: F5IntPtr, call: _AstroCall, plan: AstroPlan, var p: List[Int], f: List[Float64],
         where: String, result: Int) raises:
    """The door's `_out` / `_trajectory` and `_run`: the outputs allocated in Python's shapes, the table of this
    column (the route row's companion) with the inputs' and outputs' addresses, the header over the operation's
    words, the float words; then the RESULT. The kernel's refusal propagates unchanged (nothing is minted)."""
    var addresses = List[Int]()
    var lent = 0  # lane w891: the inputs that lie on the device (core/device_lent.mojo); the outputs then stay there
    for k in range(len(call.names)):  # small-loop(at most six inputs)
        addresses.append(a[unsafe_offset=k])
        if on_device(q[unsafe_offset=_I_DTYPE + k]):
            lent |= 1 << k
    var stay = lent != 0 or call.constants.lent != 0
    var shapes = List[List[Int]]()
    var words: List[Int]
    if call.outs[0] < 0:
        var t_count = astro_count(_shape(q, 2))
        var shape = astro_trajectory_shape(plan, t_count, where)
        for _ in range(2):  # small-loop(r and v)
            shapes.append(shape.copy())
        words = astro_orbit_words(p^, plan, t_count, astro_scratch(call.op))
    else:
        for o in range(len(call.outs)):  # small-loop(at most six outputs)
            shapes.append(astro_out_shape(plan, call.outs[o], where))
        words = astro_words(p^, plan, call.outs)
    var fields = List[ResultArray]()
    var there = List[DeviceAnswer]()
    for o in range(len(shapes)):  # small-loop(at most six outputs)
        if stay:
            there.append(DeviceAnswer(sequence_ctx(), 4 * astro_count(shapes[o])))
            addresses.append(there[o].address)
            words[W_LENT] |= 1 << (len(call.names) + o)
        else:
            fields.append(f5_field(call.out_names[o].copy(), MEMBER_F32, shapes[o], False))
            addresses.append(f5_addr(fields[o]))
    words[W_LENT] |= lent
    if call.constants.given != 0:
        addresses.extend(call.constants.addresses.copy())
        call.constants.write(words, plan.n)
    var table = f5_companion(a[unsafe_offset=_A_TABLE])
    _ = native_descriptor_call(table, call.op, addresses, words, f)
    _ = len(addresses)
    _ = len(words)
    for o in range(len(there)):  # small-loop(at most six outputs)
        fields.append(there[o].field(call.out_names[o].copy(), MEMBER_F32, shapes[o]))
    f5_mint(fields^, result)


def _plan(q: F5IntPtr, mut call: _AstroCall, where: String) raises -> AstroPlan:
    """The inputs admitted (`_admit_shapes`), then the door's item plan (`astro_plan`: broadcast strides and its
    "has k items where the others have n" and width refusals), the constants given as arrays among them."""
    var shapes = _admit_shapes(q, call, where)
    return astro_plan_bodies(shapes, call.widths, call.names, call.constants, where)


def _orbit_plan(q: F5IntPtr, mut full: _AstroCall, what: String, where: String) raises -> AstroPlan:
    """A propagation's inputs admitted in the door's order (r0, v0, then the times and their one-axis rule
    `astro_check_times_rank`), then the item plan of r0, v0 and the constants given as arrays (the times are shared by
    every body: stride 0, `astro_orbit_words`)."""
    var shapes = _admit_shapes(q, full, where)
    astro_check_times_rank(len(shapes[2]), what, where)
    var bodies = List[List[Int]]()
    bodies.append(shapes[0].copy())
    bodies.append(shapes[1].copy())
    return astro_plan_bodies(bodies, [3, 3], _names("r0", "v0"), full.constants, where)


def _names(var a: String, var b: String) -> List[String]:
    var out = List[String]()
    out.append(a^)
    out.append(b^)
    return out^


def _three(var a: String, var b: String, var c: String) -> List[String]:
    var out = _names(a^, b^)
    out.append(c^)
    return out^


def _flag(q: F5IntPtr, slot: Int) -> Int:
    return 1 if q[unsafe_offset=slot] != 0 else 0


def _call(var name: String, op: Int, var names: List[String], var widths: List[Int], var outs: List[Int],
          var out_names: List[String]) -> _AstroCall:
    return _AstroCall(name^, op, names^, widths^, outs^, out_names^, AstroConstants())


def _local_names(operation: Int) -> List[String]:
    """The local-frame functions' input names as the door's refusals spell them (its xyz / llh / enu / ned lists)."""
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


def _local_outs(operation: Int) -> List[String]:
    """The local-frame functions' tuple fields (Python's return names)."""
    if operation == 10 or operation == 12:
        return _three("e", "n", "u")
    if operation == 11 or operation == 13:
        return _three("n", "e", "d")
    if operation == 14 or operation == 15:
        return _three("x", "y", "z")
    return _three("lat", "lon", "alt")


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


def _attitude(operation: Int, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """1 .. 7: the door's `_quat_multiply` .. `_euler_to_quat`, in their order."""
    var p = astro_blank()
    var call: _AstroCall
    if operation == 1:
        call = _call("quaternion_multiply", ASTRO_OP_QUAT_MULTIPLY, _names("p", "q"), [4, 4], [4],
                     [String("product")])
    elif operation == 2:
        call = _call("quaternion_rotate", ASTRO_OP_QUAT_ROTATE, _names("q", "vectors"), [4, 3], [3],
                     [String("rotated")])
        p[OW_INVERSE] = _flag(q, _I_INVERSE)
    elif operation == 3:
        call = _call("quaternion_slerp", ASTRO_OP_QUAT_SLERP, _three("q0", "q1", "t"), [4, 4, 1], [4],
                     [String("rotation")])
    elif operation == 4:
        call = _call("quaternion_to_matrix", ASTRO_OP_QUAT_TO_MATRIX, [String("q")], [4], [9], [String("matrix")])
    elif operation == 5:
        call = _call("matrix_to_quaternion", ASTRO_OP_MATRIX_TO_QUAT, [String("matrix")], [9], [4],
                     [String("quaternion")])
    elif operation == 6:
        var where = astro_where("quaternion_to_euler")
        var nax = astro_euler_seq(f5_lent_text(a[unsafe_offset=_A_TEXT0], q[unsafe_offset=_I_TEXT0]), where, p)
        astro_euler_check_three(nax, where)
        p[OW_DEG] = _flag(q, _I_DEG)
        call = _call("quaternion_to_euler", ASTRO_OP_QUAT_TO_EULER, [String("q")], [4], [3], [String("angles")])
    else:
        var where = astro_where("euler_to_quaternion")
        var nax = astro_euler_seq(f5_lent_text(a[unsafe_offset=_A_TEXT0], q[unsafe_offset=_I_TEXT0]), where, p)
        p[OW_DEG] = _flag(q, _I_DEG)
        # angles of any shape (the door's plan: width len(seq); one axis: every element an item)
        call = _call("euler_to_quaternion", ASTRO_OP_EULER_TO_QUAT, [String("angles")], [nax], [4],
                     [String("quaternion")])
    p[OW_SF] = _flag(q, _I_SF)
    var where = astro_where(call.name)
    var plan = _plan(q, call, where)
    _run(a, q, call, plan, p^, astro_floats(), where, result)


def _ellipse_words(a: F5IntPtr, q: F5IntPtr, where: String, mut words: List[Float64]) raises -> Int:
    """`ell`: None, WGS-84, whose words the kernels hold: 0; or its two axes in metres: their six words (astro/geodesy.mojo
    `Ellipse`) formed in float64, and what the table's operation is raised by."""
    if q[unsafe_offset=_I_ELL] == 0:
        return 0
    var count = q[unsafe_offset=_I_ELL_COUNT]
    if count != 2:
        raise Error("ValueError: " + where + ": ell is a pair of numbers, the semi-major and the semi-minor axis, got "
                    + String(count) + " numbers")
    var given = f5_floats(a[unsafe_offset=_A_ELL])
    var major = given[unsafe_offset=0]
    var minor = given[unsafe_offset=1]
    if not (minor > 0.0) or not (major >= minor) or not (major <= 1e30):
        raise Error("ValueError: " + where + ": ell needs a semi-major axis at least as long as the semi-minor one, both above 0 "
                    + "and finite, got (" + String(major) + ", " + String(minor) + ")")
    var f = (major - minor) / major
    var e2 = f * (2.0 - f)
    words[F_ELL] = major
    words[F_ELL + 1] = minor
    words[F_ELL + 2] = e2
    words[F_ELL + 3] = e2 / (1.0 - e2)
    words[F_ELL + 4] = 1.0 - e2
    words[F_ELL + 5] = 1.0 - f
    return ASTRO_GIVEN_SHIFT


def _frames(operation: Int, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """8 .. 20: the door's `_three_in_three_out`, `_local`, `_eci`, `_era`."""
    var p = astro_blank()
    var call: _AstroCall
    if operation == 8 or operation == 9:
        var names = _three("lat", "lon", "alt")
        var outs = _three("x", "y", "z")
        if operation == 9:
            names = _three("x", "y", "z")
            outs = _three("lat", "lon", "alt")
        p[OW_DEG] = _flag(q, _I_DEG)
        call = _call("geodetic2ecef" if operation == 8 else "ecef2geodetic",
                     ASTRO_OP_GEODETIC_TO_ECEF if operation == 8 else ASTRO_OP_ECEF_TO_GEODETIC, names^,
                     [1, 1, 1], [1, 1, 1], outs^)
    elif operation >= 10 and operation <= 17:
        p[OW_DEG] = _flag(q, _I_DEG)
        # (in_kind, out_kind) of the door's dispatch: to local 10-13, from local 14-17
        var to_local = operation <= 13
        p[OW_IN_KIND] = 1 if (operation == 12 or operation == 13 or operation == 15 or operation == 17) else 0
        p[OW_OUT_KIND] = 1 if (operation == 11 or operation == 13 or operation == 16 or operation == 17) else 0
        call = _call(_local_name(operation), ASTRO_OP_TO_LOCAL if to_local else ASTRO_OP_FROM_LOCAL,
                     _local_names(operation), [1, 1, 1, 1, 1, 1], [1, 1, 1], _local_outs(operation))
    elif operation == 18 or operation == 19:
        p[OW_OUT_KIND] = 1 if operation == 18 else 0
        var names = _three("x", "y", "z")
        names.append(String("era"))
        call = _call("eci_to_ecef" if operation == 18 else "ecef_to_eci", ASTRO_OP_ECI_ROTATE, names^,
                     [1, 1, 1, 1], [1, 1, 1], _three("x", "y", "z"))
    else:
        call = _call("earth_rotation_angle", ASTRO_OP_EARTH_ROTATION, _names("jd_day", "jd_fraction"), [1, 1], [1],
                     [String("era")])
    var where = astro_where(call.name)
    var words = astro_floats()
    if operation <= 17:
        call.op += _ellipse_words(a, q, where, words)
    var plan = _plan(q, call, where)
    _run(a, q, call, plan, p^, words, where, result)


def _geodesy_kepler(operation: Int, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """21 .. 26: the door's `_haversine`, `_vincenty`, `_kepler_to_state`, `_state_to_kepler`, `_kepler_propagate`:
    the range refusals first (`astro_positive`, the iteration checks), as the door makes them before the arrays."""
    var p = astro_blank()
    var fl = astro_floats()
    var call: _AstroCall
    if operation == 21:
        var where = astro_where("haversine_distance")
        fl[F_PARAM] = astro_positive(f[unsafe_offset=F_PARAM], "radius", where)
        p[OW_DEG] = _flag(q, _I_DEG)
        var names = _names("lat1", "lon1")
        names.append(String("lat2"))
        names.append(String("lon2"))
        call = _call("haversine_distance", ASTRO_OP_HAVERSINE, names^, [1, 1, 1, 1], [1], [String("distance")])
    elif operation == 22 or operation == 23:
        var inverse = operation == 22
        var name = String("vincenty_inverse") if inverse else String("vincenty_direct")
        var where = astro_where(name)
        p[OW_DEG] = _flag(q, _I_DEG)
        fl[F_PARAM] = astro_positive(f[unsafe_offset=F_PARAM], "tol", where)
        p[OW_MAXIT] = astro_vincenty_check_iter(q[unsafe_offset=_I_ITER], where)
        var names: List[String] = [String("lat1"), String("lon1"), String("lat2"), String("lon2")]
        var outs = _three("distance", "azimuth1", "azimuth2")
        if not inverse:
            names = [String("lat1"), String("lon1"), String("azimuth1"), String("distance")]
            outs = _three("lat2", "lon2", "azimuth2")
        call = _call(name^, ASTRO_OP_VINCENTY_INVERSE if inverse else ASTRO_OP_VINCENTY_DIRECT, names^,
                     [1, 1, 1, 1], [1, 1, 1], outs^)
    elif operation == 24:
        var where = astro_where("kepler_to_state")
        p[OW_DEG] = _flag(q, _I_DEG)
        call = _call("kepler_to_state", ASTRO_OP_KEPLER_TO_STATE,
                     [String("a"), String("ecc"), String("inc"), String("raan"), String("argp"), String("nu")],
                     [1, 1, 1, 1, 1, 1], [3, 3], _names("r", "v"))
        _constant(a, q, F_MU, String("mu"), _GM_EARTH, True, where, fl, call.constants)
    elif operation == 25:
        var where = astro_where("state_to_kepler")
        p[OW_DEG] = _flag(q, _I_DEG)
        call = _call("state_to_kepler", ASTRO_OP_STATE_TO_KEPLER, _names("r", "v"), [3, 3], [1, 1, 1, 1, 1, 1],
                     [String("a"), String("ecc"), String("inc"), String("raan"), String("argp"), String("nu")])
        _constant(a, q, F_MU, String("mu"), _GM_EARTH, True, where, fl, call.constants)
    else:
        var where = astro_where("kepler_propagate")
        # r0, v0 give the bodies; t (input 2) the times, one axis (the door's `_times` rank rule)
        var full = _call("kepler_propagate", ASTRO_OP_KEPLER_PROPAGATE, _three("r0", "v0", "t"), [3, 3, 1], [-1],
                         _names("r", "v"))
        _constant(a, q, F_MU, String("mu"), _GM_EARTH, True, where, fl, full.constants)
        p[OW_MAXIT] = astro_kepler_check_iter(q[unsafe_offset=_I_ITER], where)
        var plan = _orbit_plan(q, full, "t", where)
        _run(a, q, full, plan, p^, fl, where, result)
        return
    var where = astro_where(call.name)
    var plan = _plan(q, call, where)
    _run(a, q, call, plan, p^, fl, where, result)


def _propagate(ballistic: Bool, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """27, 28: the door's `_propagate`, in its order: the method, the force model, t0, dt (given exactly when the
    method takes a fixed step), rtol, atol, max_step, first_step, max_steps, the model's floats, the drag rule, then
    r0, v0, t_eval (one axis), the times check and the fixed-step span."""
    var where = astro_where("ballistic_trajectory" if ballistic else "propagate_orbits")
    var method = f5_lent_text(a[unsafe_offset=_A_TEXT0], q[unsafe_offset=_I_TEXT0])
    var op = astro_method(method, where)
    var p = astro_blank()
    var fl = astro_floats()
    var force = ASTRO_FORCE_BALLISTIC
    if not ballistic:
        force = astro_force(f5_lent_text(a[unsafe_offset=_A_TEXT1], q[unsafe_offset=_I_TEXT1]), where)
    p[OW_FORCE] = force
    fl[F_T0] = f[unsafe_offset=F_T0]
    var fixed = astro_fixed_step(op)
    # dt / first_step: given-words written by the schema's union form from the value being None (never a value)
    if fixed:
        if f[unsafe_offset=_F_DT_GIVEN] == 0.0:
            raise Error("ValueError: " + where + ": method '" + method + "' takes a fixed step: give dt")
        fl[F_DT] = astro_positive(f[unsafe_offset=F_DT], "dt", where)
    elif f[unsafe_offset=_F_DT_GIVEN] != 0.0:
        raise Error("ValueError: " + where + ": dt is the fixed-step methods' step; '" + method + "' chooses its own"
                    + " (use max_step or first_step)")
    fl[F_RTOL] = astro_positive(f[unsafe_offset=F_RTOL], "rtol", where)
    fl[F_ATOL] = f[unsafe_offset=F_ATOL]
    astro_check_atol(fl[F_ATOL], where)
    fl[F_MAXSTEP] = astro_positive(f[unsafe_offset=F_MAXSTEP], "max_step", where)
    if f[unsafe_offset=_F_FIRST_GIVEN] != 0.0:
        fl[F_FIRST] = astro_positive(f[unsafe_offset=F_FIRST], "first_step", where)
    p[OW_MAXIT] = astro_max_steps_word(q[unsafe_offset=_I_ITER], where)
    # the force's constants, in the order of their float words (each array's address follows the one before)
    var name = String("ballistic_trajectory") if ballistic else String("propagate_orbits")
    var full = _call(name^, op, _three("r0", "v0", "t_eval"), [3, 3, 1], [-1], _names("r", "v"))
    if not ballistic:
        _constant(a, q, F_MU, String("mu"), _GM_EARTH, True, where, fl, full.constants)
        _constant(a, q, F_J2, String("j2"), _J2_EARTH, False, where, fl, full.constants)
        _constant(a, q, F_REQ, String("r_eq"), _R_EARTH, True, where, fl, full.constants)
    _constant(a, q, F_BC, String("ballistic_coefficient"), 0.0, False, where, fl, full.constants)
    _constant(a, q, F_RHO0, String("rho0"), 1.225, False, where, fl, full.constants)
    _constant(a, q, F_H0, String("h0"), 0.0, False, where, fl, full.constants)
    _constant(a, q, F_HSCALE, String("scale_height"), 8500.0, True, where, fl, full.constants)
    if ballistic:
        _constant(a, q, F_G, String("g"), 9.80665, False, where, fl, full.constants)
    else:
        _constant(a, q, F_OMEGA, String("omega"), _OMEGA_EARTH, False, where, fl, full.constants)
    # (coefficients given as an array: some body may have drag)
    var coefficient = 1.0 if (full.constants.given >> F_BC) & 1 != 0 else fl[F_BC]
    astro_check_drag(force, op, ballistic, coefficient, where)
    var plan = _orbit_plan(q, full, "t_eval", where)
    var t_count = astro_count(_shape(q, 2))
    var last: Float32  # the last output time
    if on_device(q[unsafe_offset=_I_DTYPE + 2]):
        last = times_check_there(a[unsafe_offset=2], t_count, fl[F_T0])
    else:
        astro_times_check(a[unsafe_offset=2], t_count, fl[F_T0])
        last = f5_singles(a[unsafe_offset=2])[unsafe_offset=t_count - 1]
    if fixed:
        astro_check_fixed_span(last, fl[F_T0], fl[F_DT], where)
    elif astro_is_ivs(op):  # the method's coefficients, and LSODA's scale of the times
        orbit_ivs_floats(op, fl, Float64(last))
    _run(a, q, full, plan, p^, fl, where, result)


def astro_fn_run(operation: Int, aa: Int, pp: Int, ff: Int, result: Int) raises:
    """ONE public astro function (an AS_DOOR_* code) over the request's words (module note); its RESULT's handle
    into `result`. The body the C path runs, and the one the door's RUN part switches to in the Python pass."""
    var a = f5_ints(aa)
    var q = f5_ints(pp)
    var f = f5_floats(ff)
    if operation >= 1 and operation <= 7:
        _attitude(operation, a, q, f, result)
    elif operation >= 8 and operation <= 20:
        _frames(operation, a, q, f, result)
    elif operation >= 21 and operation <= 26:
        _geodesy_kepler(operation, a, q, f, result)
    elif operation == 27 or operation == 28:
        _propagate(operation == 28, a, q, f, result)
    else:
        raise Error("RuntimeError: mojolearn.astro: unknown operation " + String(operation))


def astro_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != ASTRO_FN_ADDRESSES or np != ASTRO_FN_INTS or nf != ASTRO_FN_FLOATS
                or not aa or not pp or not ff or not result):
            raise Error("RuntimeError: astro function entry: the request layout differs")
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        astro_fn_run(operation, aa, pp, ff, result)  # writes the minted RESULT's handle (f5_mint)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
