# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE DOOR OF python/mojolearn/astro.py (lane nf-orbit, 2026-12-01): every public function of `mojolearn.astro` is
# ONE native call, `x_astro_call(op, args, context)`, compiled into both astro bindings (`_mojolearn_x_astro`,
# `_mojolearn_x_astro_host`; the form of bindings/x_image_door.mojo). astro.py connects the entry once, at import,
# and passes an operation code (`AS_DOOR_*` below, literals there). The codes belong to this door alone: no
# existing dispatch chain reads them, so no existing call makes one more compare.
#
# UNPACK / RUN / PACK. Each function admits its Python arguments (every array through the one admission path,
# bindings/admitted_input_unpack.mojo, as C-order float32 words; a Python int or float as a one-word input; every
# option through exact scalar admission, `host_inference_scalar`), makes the references' refusals, works out the
# item count, each input's stride (an input given once is broadcast to every item) and the operation's words, and
# hands them to the binding's typed table "mojolearn.astro.v1" (astro/plan.mojo) with the GIL released (RUN holds no
# Python object). The results are new float32 `mojolearn.Array`s the kernels fill in full (PACK). No Python
# callback, no Python arithmetic on data.
#
# Reference semantics (the docstrings of python/mojolearn/astro.py say the same to users):
#   quaternion_*, *_euler  scipy.spatial.transform.Rotation: (x, y, z, w) unless scalar_first; as_matrix,
#       from_matrix, as_euler / from_euler sequences (1..3 axes, 'xyz' extrinsic, 'XYZ' intrinsic, consecutive axes
#       different; as_euler takes exactly 3), degrees; quaternions normalised before use (but not by
#       quaternion_multiply, the bare product).
#   geodetic2ecef ... ned2geodetic  pymap3d's names and argument order, deg=True by default; ell=None only (WGS-84).
#   vincenty_inverse / vincenty_direct  Vincenty (1975) on WGS-84: (distance, forward azimuth at 1, forward azimuth
#       at 2) and (lat2, lon2, forward azimuth at 2).
#   propagate_orbits  scipy.integrate.solve_ivp's t_eval, rtol, atol, max_step, first_step for 'RK45'.
# Every output is float32: FIXED.
# Defines read here: none.
from std.python import Python, PythonObject
from std.python._cpython import PyObjectPtr
from bindings.py_c_entry import c_entry_args
from bindings.py_error_raise import native_error_raise, ERR_TYPE, ERR_RUNTIME, ERR_IMPORT, ERR_NOT_IMPLEMENTED
from bindings.py_balanced import py_get, py_type
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.classical_arrays_door import classical_is_array
from bindings.classical_pandas_door import classical_admit_value
from bindings.admitted_input_unpack import (
    AdmittedBuf, AdmittedTypedPin, admitted_typed_once, admitted_typed_c, admitted_unfilled, admitted_shape_tuple,
    classical_view,
)
from bindings.admitted_input_run import _typed_kind
from bindings.host_inference_scalars_door import host_inference_scalar
from bindings.py_scalars import builtin_types
from bindings.native_loaded_module_door import native_loaded_module
from bindings.family_common_unpack import family_repr, family_type_name, family_is_str
from bindings.linalg_keys_unpack import linalg_keys
from core.function_device import FunctionDevice, function_device_default
from providers.python.function_device_boundary_door import function_device_admit
from providers.python.estimator_binding_pyapi_door import estimator_binding_device
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_connect_once, neural_descriptor_execute
from astro.plan import (
    ASTRO_NATIVE_ABI_NAME, ASTRO_OPERATIONS, ASTRO_OP_QUAT_MULTIPLY, ASTRO_OP_QUAT_ROTATE, ASTRO_OP_QUAT_SLERP,
    ASTRO_OP_QUAT_TO_MATRIX, ASTRO_OP_MATRIX_TO_QUAT, ASTRO_OP_QUAT_TO_EULER, ASTRO_OP_EULER_TO_QUAT,
    ASTRO_OP_GEODETIC_TO_ECEF, ASTRO_OP_ECEF_TO_GEODETIC, ASTRO_OP_TO_LOCAL, ASTRO_OP_FROM_LOCAL,
    ASTRO_OP_ECI_ROTATE, ASTRO_OP_EARTH_ROTATION, ASTRO_OP_HAVERSINE, ASTRO_OP_VINCENTY_INVERSE,
    ASTRO_OP_VINCENTY_DIRECT, ASTRO_OP_KEPLER_TO_STATE, ASTRO_OP_STATE_TO_KEPLER, ASTRO_OP_KEPLER_PROPAGATE,
    ASTRO_OP_PROPAGATE_RK4, ASTRO_OP_PROPAGATE_RK45, ASTRO_OP_PROPAGATE_LEAPFROG, ASTRO_OP_PROPAGATE_YOSHIDA4,
    W_N, W_NIN, W_NOUT, W_NSCR, W_CNT, W_STR, W_LEN, OW_SF, OW_INVERSE, OW_AXI, OW_AXJ, OW_AXK, OW_EXTRINSIC, OW_DEG,
    OW_NAXES, OW_IN_KIND, OW_OUT_KIND, OW_MAXIT, OW_T, OW_FORCE, F_LEN, F_PARAM, F_MU, F_J2, F_REQ, F_BC, F_RHO0,
    F_H0, F_HSCALE, F_OMEGA, F_G, F_DT, F_RTOL, F_ATOL, F_MAXSTEP, F_FIRST, F_T0, ASTRO_WS, ASTRO_FORCE_TWO_BODY,
    ASTRO_FORCE_J2, ASTRO_FORCE_DRAG, ASTRO_FORCE_J2_DRAG, ASTRO_FORCE_BALLISTIC,
)
from astro.orbit import astro_times_check
from astro.astro_run import (
    ASTRO_MAX_ELEMENTS, AstroPlan, astro_where, astro_scalar_word, astro_positive, astro_count, astro_plan,
    astro_out_shape, astro_trajectory_shape, astro_blank, astro_floats, astro_words, astro_orbit_words,
    astro_euler_seq, astro_euler_check_three, astro_vincenty_check_iter, astro_kepler_check_iter,
    astro_check_times_rank, astro_method, astro_force, astro_fixed_step, astro_check_atol, astro_max_steps_word,
    astro_check_drag, astro_check_fixed_span,
)

# The operation codes python/mojolearn/astro.py passes (literals there, in this order).
comptime AS_DOOR_QUAT_MULTIPLY = 1
comptime AS_DOOR_QUAT_ROTATE = 2
comptime AS_DOOR_QUAT_SLERP = 3
comptime AS_DOOR_QUAT_TO_MATRIX = 4
comptime AS_DOOR_MATRIX_TO_QUAT = 5
comptime AS_DOOR_QUAT_TO_EULER = 6
comptime AS_DOOR_EULER_TO_QUAT = 7
comptime AS_DOOR_GEODETIC2ECEF = 8
comptime AS_DOOR_ECEF2GEODETIC = 9
comptime AS_DOOR_ECEF2ENU = 10
comptime AS_DOOR_ECEF2NED = 11
comptime AS_DOOR_GEODETIC2ENU = 12
comptime AS_DOOR_GEODETIC2NED = 13
comptime AS_DOOR_ENU2ECEF = 14
comptime AS_DOOR_NED2ECEF = 15
comptime AS_DOOR_ENU2GEODETIC = 16
comptime AS_DOOR_NED2GEODETIC = 17
comptime AS_DOOR_ECI_TO_ECEF = 18
comptime AS_DOOR_ECEF_TO_ECI = 19
comptime AS_DOOR_EARTH_ROTATION_ANGLE = 20
comptime AS_DOOR_HAVERSINE = 21
comptime AS_DOOR_VINCENTY_INVERSE = 22
comptime AS_DOOR_VINCENTY_DIRECT = 23
comptime AS_DOOR_KEPLER_TO_STATE = 24
comptime AS_DOOR_STATE_TO_KEPLER = 25
comptime AS_DOOR_KEPLER_PROPAGATE = 26
comptime AS_DOOR_PROPAGATE_ORBITS = 27
comptime AS_DOOR_BALLISTIC_TRAJECTORY = 28

#: The astro binding and its table's factory entry (bindings/_mojolearn_x_astro.mojo).
comptime AS_BINDING = "_mojolearn_x_astro"
#: Both columns exist (the device image and its host twin), so device="cpu" beside a GPU set runs the host image.
comptime AS_HAS_GPU = True
comptime AS_HAS_CPU = True
#: The kernels index with 32-bit words: an input or output of more elements is refused by name.
comptime AS_MAX_ELEMENTS = ASTRO_MAX_ELEMENTS


# ---------------------------------------------------------------------------------------------------- scalars


def _as_int(v: PythonObject, what: String, where: String, context: PythonObject) raises -> Int:
    var b = builtin_types()
    if py_type(v) is b[].t_bool or py_type(v) is b[].t_float or family_is_str(v) or v is None:
        raise Error("TypeError: " + where + ": " + what + " must be an int, got " + family_type_name(v))
    host_inference_scalar(v, context)
    return Int(py=v)


def _as_real(v: PythonObject, what: String, where: String, context: PythonObject) raises -> Float64:
    var b = builtin_types()
    if py_type(v) is b[].t_bool or family_is_str(v) or v is None:
        raise Error("TypeError: " + where + ": " + what + " must be a real number, got " + family_type_name(v))
    host_inference_scalar(v, context)
    return Float64(py=v)


def _as_flag(v: PythonObject, what: String, where: String, context: PythonObject) raises -> Bool:
    if v is None or family_is_str(v):
        raise Error("TypeError: " + where + ": " + what + " must be True or False, got " + family_type_name(v))
    host_inference_scalar(v, context, True)
    return Bool(py=v)


def _as_str(v: PythonObject, what: String, where: String) raises -> String:
    if not family_is_str(v):
        raise Error("TypeError: " + where + ": " + what + " must be a string, got " + family_type_name(v))
    return String(py=v)


def _ell(v: PythonObject, where: String) raises:
    """pymap3d's `ell`: only None (WGS-84) is supported."""
    if v is not None:
        raise Error("NotImplementedError: " + where + ": only the WGS-84 ellipsoid is supported; pass ell=None")


# ---------------------------------------------------------------------------------------------------- arrays


def _admit(source: PythonObject, what: String, where: String, context: PythonObject) raises -> AdmittedBuf:
    """One input as C-order float32 words (borrowed when it already is). A Python int or float is a one-word input
    of shape () (broadcast to every item); an array has at least one element."""
    var b = builtin_types()
    var cls = py_type(source)
    if cls is b[].t_float or cls is b[].t_int:
        var one = admitted_unfilled(List[Int](length=1, fill=1), "<f4", context)
        MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=one.addr)[0] = astro_scalar_word(Float64(py=source))
        one.shape = List[Int]()
        return one^
    if cls is b[].t_bool or family_is_str(source) or source is None:
        raise Error("TypeError: " + where + ": " + what + " must be a number or an array, got "
                    + family_type_name(source))
    var nk = linalg_keys()
    classical_admit_value(source, context)
    var value = source
    if not classical_is_array(value, context) and py_type(value) is not py_get(context, nk[].k_ndarray):
        value = classical_view(value, context, what)
    var pin = AdmittedTypedPin()
    var view = admitted_typed_once(value, context, pin, True)
    var n = view.count()
    if n == 0:
        raise Error("ValueError: " + where + ": " + what + " is empty, shape "
                    + family_repr(admitted_shape_tuple(view.shape)))
    if n > AS_MAX_ELEMENTS:
        raise Error("ValueError: " + where + ": " + what + " has " + String(n) + " elements; at most "
                    + String(AS_MAX_ELEMENTS) + " are supported")
    var item = 0
    if _typed_kind(view, item) < 0:
        raise Error("TypeError: " + where + ": " + what + " must be a numeric array")
    return admitted_typed_c(view, pin^, "<f4", what, context)


def _out(plan: AstroPlan, w: Int, where: String, context: PythonObject) raises -> AdmittedBuf:
    """A new float32 output of RUN's shape (`astro_out_shape`)."""
    return admitted_unfilled(astro_out_shape(plan, w, where), "<f4", context)


# ---------------------------------------------------------------------------------------------------- RUN


def _provider(args: PythonObject, where: String, context: PythonObject) raises -> PythonObject:
    """The astro table of the binding this call runs on: the last argument is `device`, the one before it
    `numeric_mode` (read once, after every refusal of the call's own arguments)."""
    var last = len(args) - 1
    var device = function_device_default()
    if args[last] is not None:
        device = function_device_admit(args[last], where, AS_HAS_GPU, AS_HAS_CPU, context,
                                       native_loaded_module("builtins"))
    var binding = estimator_binding_device(device, args[last - 1], AS_BINDING, context, True)
    return neural_descriptor_connect_once(binding, "astro_native_api_v1", ASTRO_NATIVE_ABI_NAME, ASTRO_OPERATIONS)


def _run(args: PythonObject, where: String, context: PythonObject, op: Int, addresses: List[Int], ints: List[Int],
         floats: List[Float64]) raises:
    """One operation of the table with the GIL released; the kernel's own refusal propagates unchanged."""
    var provider = _provider(args, where, context)
    _ = neural_descriptor_execute(provider, op, addresses, ints, floats)


# ---------------------------------------------------------------------------------------------------- attitude


def _sf(v: PythonObject, where: String, context: PythonObject) raises -> Int:
    return 1 if _as_flag(v, "scalar_first", where, context) else 0


def _quat_multiply(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args: slot, p, q, scalar_first, numeric_mode, device."""
    var where = astro_where("quaternion_multiply")
    var x0 = _admit(args[1], "p", where, context)
    var x1 = _admit(args[2], "q", where, context)
    var plan = astro_plan([x0.shape.copy(), x1.shape.copy()], [4, 4], [String("p"), String("q")], where)
    var p = astro_blank()
    p[OW_SF] = _sf(args[3], where, context)
    var y = _out(plan, 4, where, context)
    _run(args, where, context, ASTRO_OP_QUAT_MULTIPLY, [x0.addr, x1.addr, y.addr], astro_words(p^, plan, [4]), astro_floats())
    _ = x0^
    _ = x1^
    return y.keep


def _quat_rotate(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args: slot, q, vectors, inverse, scalar_first, numeric_mode, device."""
    var where = astro_where("quaternion_rotate")
    var x0 = _admit(args[1], "q", where, context)
    var x1 = _admit(args[2], "vectors", where, context)
    var plan = astro_plan([x0.shape.copy(), x1.shape.copy()], [4, 3], [String("q"), String("vectors")], where)
    var p = astro_blank()
    p[OW_INVERSE] = 1 if _as_flag(args[3], "inverse", where, context) else 0
    p[OW_SF] = _sf(args[4], where, context)
    var y = _out(plan, 3, where, context)
    _run(args, where, context, ASTRO_OP_QUAT_ROTATE, [x0.addr, x1.addr, y.addr], astro_words(p^, plan, [3]), astro_floats())
    _ = x0^
    _ = x1^
    return y.keep


def _quat_slerp(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args: slot, q0, q1, t, scalar_first, numeric_mode, device."""
    var where = astro_where("quaternion_slerp")
    var x0 = _admit(args[1], "q0", where, context)
    var x1 = _admit(args[2], "q1", where, context)
    var x2 = _admit(args[3], "t", where, context)
    var plan = astro_plan([x0.shape.copy(), x1.shape.copy(), x2.shape.copy()], [4, 4, 1],
                     [String("q0"), String("q1"), String("t")], where)
    var p = astro_blank()
    p[OW_SF] = _sf(args[4], where, context)
    var y = _out(plan, 4, where, context)
    _run(args, where, context, ASTRO_OP_QUAT_SLERP, [x0.addr, x1.addr, x2.addr, y.addr], astro_words(p^, plan, [4]),
         astro_floats())
    _ = x0^
    _ = x1^
    _ = x2^
    return y.keep


def _quat_to_matrix(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args: slot, q, scalar_first, numeric_mode, device."""
    var where = astro_where("quaternion_to_matrix")
    var x0 = _admit(args[1], "q", where, context)
    var plan = astro_plan([x0.shape.copy()], [4], [String("q")], where)
    var p = astro_blank()
    p[OW_SF] = _sf(args[2], where, context)
    var y = _out(plan, 9, where, context)
    _run(args, where, context, ASTRO_OP_QUAT_TO_MATRIX, [x0.addr, y.addr], astro_words(p^, plan, [9]), astro_floats())
    _ = x0^
    return y.keep


def _matrix_to_quat(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args: slot, matrix, scalar_first, numeric_mode, device."""
    var where = astro_where("matrix_to_quaternion")
    var x0 = _admit(args[1], "matrix", where, context)
    var plan = astro_plan([x0.shape.copy()], [9], [String("matrix")], where)
    var p = astro_blank()
    p[OW_SF] = _sf(args[2], where, context)
    var y = _out(plan, 4, where, context)
    _run(args, where, context, ASTRO_OP_MATRIX_TO_QUAT, [x0.addr, y.addr], astro_words(p^, plan, [4]), astro_floats())
    _ = x0^
    return y.keep


def _euler_seq(v: PythonObject, where: String, mut p: List[Int]) raises -> Int:
    """`seq` read as a string (UNPACK); its rules and words are RUN's `astro_euler_seq`."""
    return astro_euler_seq(_as_str(v, "seq", where), where, p)


def _quat_to_euler(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args: slot, q, seq, degrees, scalar_first, numeric_mode, device."""
    var where = astro_where("quaternion_to_euler")
    var p = astro_blank()
    var nax = _euler_seq(args[2], where, p)
    astro_euler_check_three(nax, where)
    p[OW_DEG] = 1 if _as_flag(args[3], "degrees", where, context) else 0
    p[OW_SF] = _sf(args[4], where, context)
    var x0 = _admit(args[1], "q", where, context)
    var plan = astro_plan([x0.shape.copy()], [4], [String("q")], where)
    var y = _out(plan, 3, where, context)
    _run(args, where, context, ASTRO_OP_QUAT_TO_EULER, [x0.addr, y.addr], astro_words(p^, plan, [3]), astro_floats())
    _ = x0^
    return y.keep


def _euler_to_quat(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args: slot, seq, angles, degrees, scalar_first, numeric_mode, device."""
    var where = astro_where("euler_to_quaternion")
    var p = astro_blank()
    var nax = _euler_seq(args[1], where, p)
    p[OW_DEG] = 1 if _as_flag(args[3], "degrees", where, context) else 0
    p[OW_SF] = _sf(args[4], where, context)
    var x0 = _admit(args[2], "angles", where, context)
    var plan = astro_plan([x0.shape.copy()], [nax], [String("angles")], where)
    var y = _out(plan, 4, where, context)
    _run(args, where, context, ASTRO_OP_EULER_TO_QUAT, [x0.addr, y.addr], astro_words(p^, plan, [4]), astro_floats())
    _ = x0^
    return y.keep


# ---------------------------------------------------------------------------------------------------- frames


def _three_in_three_out(args: PythonObject, context: PythonObject, name: String, op: Int, names: List[String],
                        var p: List[Int], degrees_at: Int, ell_at: Int) raises -> PythonObject:
    """geodetic2ecef, ecef2geodetic: args slot, a, b, c, ell, deg, numeric_mode, device."""
    var where = astro_where(name)
    _ell(args[ell_at], where)
    p[OW_DEG] = 1 if _as_flag(args[degrees_at], "deg", where, context) else 0
    var x0 = _admit(args[1], names[0], where, context)
    var x1 = _admit(args[2], names[1], where, context)
    var x2 = _admit(args[3], names[2], where, context)
    var plan = astro_plan([x0.shape.copy(), x1.shape.copy(), x2.shape.copy()], [1, 1, 1], names, where)
    var y0 = _out(plan, 1, where, context)
    var y1 = _out(plan, 1, where, context)
    var y2 = _out(plan, 1, where, context)
    _run(args, where, context, op, [x0.addr, x1.addr, x2.addr, y0.addr, y1.addr, y2.addr],
         astro_words(p^, plan, [1, 1, 1]), astro_floats())
    _ = x0^
    _ = x1^
    _ = x2^
    return Python.tuple(y0.keep, y1.keep, y2.keep)


def _local(args: PythonObject, context: PythonObject, name: String, op: Int, names: List[String], in_kind: Int,
           out_kind: Int) raises -> PythonObject:
    """The eight local-frame functions: args slot, a, b, c, lat0, lon0, h0, ell, deg, numeric_mode, device."""
    var where = astro_where(name)
    _ell(args[7], where)
    var p = astro_blank()
    p[OW_DEG] = 1 if _as_flag(args[8], "deg", where, context) else 0
    p[OW_IN_KIND] = in_kind
    p[OW_OUT_KIND] = out_kind
    var x0 = _admit(args[1], names[0], where, context)
    var x1 = _admit(args[2], names[1], where, context)
    var x2 = _admit(args[3], names[2], where, context)
    var x3 = _admit(args[4], "lat0", where, context)
    var x4 = _admit(args[5], "lon0", where, context)
    var x5 = _admit(args[6], "h0", where, context)
    var all_names = names.copy()
    all_names.append(String("lat0"))
    all_names.append(String("lon0"))
    all_names.append(String("h0"))
    var plan = astro_plan([x0.shape.copy(), x1.shape.copy(), x2.shape.copy(), x3.shape.copy(), x4.shape.copy(),
                      x5.shape.copy()], [1, 1, 1, 1, 1, 1], all_names, where)
    var y0 = _out(plan, 1, where, context)
    var y1 = _out(plan, 1, where, context)
    var y2 = _out(plan, 1, where, context)
    _run(args, where, context, op, [x0.addr, x1.addr, x2.addr, x3.addr, x4.addr, x5.addr, y0.addr, y1.addr, y2.addr],
         astro_words(p^, plan, [1, 1, 1]), astro_floats())
    _ = x0^
    _ = x1^
    _ = x2^
    _ = x3^
    _ = x4^
    _ = x5^
    return Python.tuple(y0.keep, y1.keep, y2.keep)


def _eci(args: PythonObject, context: PythonObject, to_ecef: Bool) raises -> PythonObject:
    """args: slot, x, y, z, era, numeric_mode, device."""
    var where = astro_where("eci_to_ecef" if to_ecef else "ecef_to_eci")
    var p = astro_blank()
    p[OW_OUT_KIND] = 1 if to_ecef else 0
    var x0 = _admit(args[1], "x", where, context)
    var x1 = _admit(args[2], "y", where, context)
    var x2 = _admit(args[3], "z", where, context)
    var x3 = _admit(args[4], "era", where, context)
    var plan = astro_plan([x0.shape.copy(), x1.shape.copy(), x2.shape.copy(), x3.shape.copy()], [1, 1, 1, 1],
                     [String("x"), String("y"), String("z"), String("era")], where)
    var y0 = _out(plan, 1, where, context)
    var y1 = _out(plan, 1, where, context)
    var y2 = _out(plan, 1, where, context)
    _run(args, where, context, ASTRO_OP_ECI_ROTATE, [x0.addr, x1.addr, x2.addr, x3.addr, y0.addr, y1.addr, y2.addr],
         astro_words(p^, plan, [1, 1, 1]), astro_floats())
    _ = x0^
    _ = x1^
    _ = x2^
    _ = x3^
    return Python.tuple(y0.keep, y1.keep, y2.keep)


def _era(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args: slot, jd_day, jd_fraction, numeric_mode, device."""
    var where = astro_where("earth_rotation_angle")
    var x0 = _admit(args[1], "jd_day", where, context)
    var x1 = _admit(args[2], "jd_fraction", where, context)
    var plan = astro_plan([x0.shape.copy(), x1.shape.copy()], [1, 1], [String("jd_day"), String("jd_fraction")], where)
    var y = _out(plan, 1, where, context)
    _run(args, where, context, ASTRO_OP_EARTH_ROTATION, [x0.addr, x1.addr, y.addr], astro_words(astro_blank(), plan, [1]),
         astro_floats())
    _ = x0^
    _ = x1^
    return y.keep


# ---------------------------------------------------------------------------------------------------- geodesy


def _haversine(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args: slot, lat1, lon1, lat2, lon2, radius, deg, numeric_mode, device."""
    var where = astro_where("haversine_distance")
    var f = astro_floats()
    f[F_PARAM] = astro_positive(_as_real(args[5], "radius", where, context), "radius", where)
    var p = astro_blank()
    p[OW_DEG] = 1 if _as_flag(args[6], "deg", where, context) else 0
    var x0 = _admit(args[1], "lat1", where, context)
    var x1 = _admit(args[2], "lon1", where, context)
    var x2 = _admit(args[3], "lat2", where, context)
    var x3 = _admit(args[4], "lon2", where, context)
    var plan = astro_plan([x0.shape.copy(), x1.shape.copy(), x2.shape.copy(), x3.shape.copy()], [1, 1, 1, 1],
                     [String("lat1"), String("lon1"), String("lat2"), String("lon2")], where)
    var y = _out(plan, 1, where, context)
    _run(args, where, context, ASTRO_OP_HAVERSINE, [x0.addr, x1.addr, x2.addr, x3.addr, y.addr],
         astro_words(p^, plan, [1]), f)
    _ = x0^
    _ = x1^
    _ = x2^
    _ = x3^
    return y.keep


def _vincenty(args: PythonObject, context: PythonObject, inverse: Bool) raises -> PythonObject:
    """inverse args: slot, lat1, lon1, lat2, lon2, deg, tol, max_iter, numeric_mode, device.
    direct args: slot, lat1, lon1, azimuth1, distance, deg, tol, max_iter, numeric_mode, device."""
    var where = astro_where("vincenty_inverse" if inverse else "vincenty_direct")
    var p = astro_blank()
    p[OW_DEG] = 1 if _as_flag(args[5], "deg", where, context) else 0
    var f = astro_floats()
    f[F_PARAM] = astro_positive(_as_real(args[6], "tol", where, context), "tol", where)
    p[OW_MAXIT] = astro_vincenty_check_iter(_as_int(args[7], "max_iter", where, context), where)
    var names: List[String] = [String("lat1"), String("lon1"), String("lat2"), String("lon2")]
    if not inverse:
        names = [String("lat1"), String("lon1"), String("azimuth1"), String("distance")]
    var x0 = _admit(args[1], names[0], where, context)
    var x1 = _admit(args[2], names[1], where, context)
    var x2 = _admit(args[3], names[2], where, context)
    var x3 = _admit(args[4], names[3], where, context)
    var plan = astro_plan([x0.shape.copy(), x1.shape.copy(), x2.shape.copy(), x3.shape.copy()], [1, 1, 1, 1], names,
                     where)
    var y0 = _out(plan, 1, where, context)
    var y1 = _out(plan, 1, where, context)
    var y2 = _out(plan, 1, where, context)
    _run(args, where, context, ASTRO_OP_VINCENTY_INVERSE if inverse else ASTRO_OP_VINCENTY_DIRECT,
         [x0.addr, x1.addr, x2.addr, x3.addr, y0.addr, y1.addr, y2.addr], astro_words(p^, plan, [1, 1, 1]), f)
    _ = x0^
    _ = x1^
    _ = x2^
    _ = x3^
    return Python.tuple(y0.keep, y1.keep, y2.keep)


# ---------------------------------------------------------------------------------------------------- Kepler


def _kepler_to_state(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args: slot, a, ecc, inc, raan, argp, nu, mu, deg, numeric_mode, device."""
    var where = astro_where("kepler_to_state")
    var f = astro_floats()
    f[F_PARAM] = astro_positive(_as_real(args[7], "mu", where, context), "mu", where)
    var p = astro_blank()
    p[OW_DEG] = 1 if _as_flag(args[8], "deg", where, context) else 0
    var x0 = _admit(args[1], "a", where, context)
    var x1 = _admit(args[2], "ecc", where, context)
    var x2 = _admit(args[3], "inc", where, context)
    var x3 = _admit(args[4], "raan", where, context)
    var x4 = _admit(args[5], "argp", where, context)
    var x5 = _admit(args[6], "nu", where, context)
    var plan = astro_plan([x0.shape.copy(), x1.shape.copy(), x2.shape.copy(), x3.shape.copy(), x4.shape.copy(),
                      x5.shape.copy()], [1, 1, 1, 1, 1, 1],
                     [String("a"), String("ecc"), String("inc"), String("raan"), String("argp"), String("nu")], where)
    var y0 = _out(plan, 3, where, context)
    var y1 = _out(plan, 3, where, context)
    _run(args, where, context, ASTRO_OP_KEPLER_TO_STATE,
         [x0.addr, x1.addr, x2.addr, x3.addr, x4.addr, x5.addr, y0.addr, y1.addr], astro_words(p^, plan, [3, 3]), f)
    _ = x0^
    _ = x1^
    _ = x2^
    _ = x3^
    _ = x4^
    _ = x5^
    return Python.tuple(y0.keep, y1.keep)


def _state_to_kepler(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args: slot, r, v, mu, deg, numeric_mode, device."""
    var where = astro_where("state_to_kepler")
    var f = astro_floats()
    f[F_PARAM] = astro_positive(_as_real(args[3], "mu", where, context), "mu", where)
    var p = astro_blank()
    p[OW_DEG] = 1 if _as_flag(args[4], "deg", where, context) else 0
    var x0 = _admit(args[1], "r", where, context)
    var x1 = _admit(args[2], "v", where, context)
    var plan = astro_plan([x0.shape.copy(), x1.shape.copy()], [3, 3], [String("r"), String("v")], where)
    var y0 = _out(plan, 1, where, context)
    var y1 = _out(plan, 1, where, context)
    var y2 = _out(plan, 1, where, context)
    var y3 = _out(plan, 1, where, context)
    var y4 = _out(plan, 1, where, context)
    var y5 = _out(plan, 1, where, context)
    _run(args, where, context, ASTRO_OP_STATE_TO_KEPLER,
         [x0.addr, x1.addr, y0.addr, y1.addr, y2.addr, y3.addr, y4.addr, y5.addr],
         astro_words(p^, plan, [1, 1, 1, 1, 1, 1]), f)
    _ = x0^
    _ = x1^
    return Python.tuple(y0.keep, y1.keep, y2.keep, y3.keep, y4.keep, y5.keep)


# ---------------------------------------------------------------------------------------------------- propagation


def _times(source: PythonObject, what: String, where: String, context: PythonObject) raises -> AdmittedBuf:
    """The output times: one axis (a single number is one time)."""
    var x = _admit(source, what, where, context)
    astro_check_times_rank(len(x.shape), what, where)
    return x^


def _trajectory(plan: AstroPlan, t_count: Int, where: String, context: PythonObject) raises -> AdmittedBuf:
    """A new (bodies..., T, 3) float32 output of RUN's shape (`astro_trajectory_shape`)."""
    return admitted_unfilled(astro_trajectory_shape(plan, t_count, where), "<f4", context)


def _kepler_propagate(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args: slot, r0, v0, t, mu, newton_iterations, numeric_mode, device."""
    var where = astro_where("kepler_propagate")
    var f = astro_floats()
    f[F_PARAM] = astro_positive(_as_real(args[4], "mu", where, context), "mu", where)
    var p = astro_blank()
    p[OW_MAXIT] = astro_kepler_check_iter(_as_int(args[5], "newton_iterations", where, context), where)
    var x0 = _admit(args[1], "r0", where, context)
    var x1 = _admit(args[2], "v0", where, context)
    var x2 = _times(args[3], "t", where, context)
    var plan = astro_plan([x0.shape.copy(), x1.shape.copy()], [3, 3], [String("r0"), String("v0")], where)
    var t_count = astro_count(x2.shape)
    var y0 = _trajectory(plan, t_count, where, context)
    var y1 = _trajectory(plan, t_count, where, context)
    _run(args, where, context, ASTRO_OP_KEPLER_PROPAGATE, [x0.addr, x1.addr, x2.addr, y0.addr, y1.addr],
         astro_orbit_words(p^, plan, t_count, False), f)
    _ = x0^
    _ = x1^
    _ = x2^
    return Python.tuple(y0.keep, y1.keep)


def _method(v: PythonObject, where: String) raises -> Int:
    return astro_method(_as_str(v, "method", where), where)


def _force(v: PythonObject, where: String) raises -> Int:
    return astro_force(_as_str(v, "force_model", where), where)


def _propagate(args: PythonObject, context: PythonObject, ballistic: Bool) raises -> PythonObject:
    """propagate_orbits args: slot, r0, v0, t_eval, method, force_model, t0, dt, rtol, atol, max_step, first_step,
    max_steps, mu, j2, r_eq, ballistic_coefficient, rho0, h0, scale_height, omega, numeric_mode, device.
    ballistic_trajectory args: slot, r0, v0, t_eval, method, t0, dt, rtol, atol, max_step, first_step, max_steps, g,
    ballistic_coefficient, rho0, h0, scale_height, numeric_mode, device."""
    var where = astro_where("ballistic_trajectory" if ballistic else "propagate_orbits")
    var op = _method(args[4], where)
    var p = astro_blank()
    var f = astro_floats()
    var at = 5
    var force = ASTRO_FORCE_BALLISTIC
    if not ballistic:
        force = _force(args[5], where)
        at = 6
    p[OW_FORCE] = force
    var t0 = _as_real(args[at], "t0", where, context)
    f[F_T0] = t0
    var fixed = astro_fixed_step(op)
    if fixed:
        if args[at + 1] is None:
            raise Error("ValueError: " + where + ": method '" + _as_str(args[4], "method", where)
                        + "' takes a fixed step: give dt")
        f[F_DT] = astro_positive(_as_real(args[at + 1], "dt", where, context), "dt", where)
    elif args[at + 1] is not None:
        raise Error("ValueError: " + where + ": dt is the fixed-step methods' step; 'RK45' chooses its own"
                    + " (use max_step or first_step)")
    f[F_RTOL] = astro_positive(_as_real(args[at + 2], "rtol", where, context), "rtol", where)
    f[F_ATOL] = _as_real(args[at + 3], "atol", where, context)
    astro_check_atol(f[F_ATOL], where)
    f[F_MAXSTEP] = astro_positive(_as_real(args[at + 4], "max_step", where, context), "max_step", where)
    if args[at + 5] is not None:
        f[F_FIRST] = astro_positive(_as_real(args[at + 5], "first_step", where, context), "first_step", where)
    p[OW_MAXIT] = astro_max_steps_word(_as_int(args[at + 6], "max_steps", where, context), where)
    if ballistic:
        f[F_G] = _as_real(args[12], "g", where, context)
        f[F_BC] = _as_real(args[13], "ballistic_coefficient", where, context)
        f[F_RHO0] = _as_real(args[14], "rho0", where, context)
        f[F_H0] = _as_real(args[15], "h0", where, context)
        f[F_HSCALE] = astro_positive(_as_real(args[16], "scale_height", where, context), "scale_height", where)
    else:
        f[F_MU] = astro_positive(_as_real(args[13], "mu", where, context), "mu", where)
        f[F_J2] = _as_real(args[14], "j2", where, context)
        f[F_REQ] = astro_positive(_as_real(args[15], "r_eq", where, context), "r_eq", where)
        f[F_BC] = _as_real(args[16], "ballistic_coefficient", where, context)
        f[F_RHO0] = _as_real(args[17], "rho0", where, context)
        f[F_H0] = _as_real(args[18], "h0", where, context)
        f[F_HSCALE] = astro_positive(_as_real(args[19], "scale_height", where, context), "scale_height", where)
        f[F_OMEGA] = _as_real(args[20], "omega", where, context)
    astro_check_drag(force, op, ballistic, f[F_BC], where)
    var x0 = _admit(args[1], "r0", where, context)
    var x1 = _admit(args[2], "v0", where, context)
    var x2 = _times(args[3], "t_eval", where, context)
    var plan = astro_plan([x0.shape.copy(), x1.shape.copy()], [3, 3], [String("r0"), String("v0")], where)
    var t_count = astro_count(x2.shape)
    astro_times_check(x2.addr, t_count, t0)
    if fixed:
        astro_check_fixed_span(x2.addr, t_count, t0, f[F_DT], where)
    var y0 = _trajectory(plan, t_count, where, context)
    var y1 = _trajectory(plan, t_count, where, context)
    _run(args, where, context, op, [x0.addr, x1.addr, x2.addr, y0.addr, y1.addr],
         astro_orbit_words(p^, plan, t_count, True), f)
    _ = x0^
    _ = x1^
    _ = x2^
    return Python.tuple(y0.keep, y1.keep)


# ---------------------------------------------------------------------------------------------------- dispatch


def x_astro_operation(operation: Int, var args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`operation` is an `AS_DOOR_*` code; `args` the public function's arguments in its signature's order, after a
    leading None (slot 0, unused), its last two items `numeric_mode` and `device`."""
    classical_connect_numpy(context)
    if operation == AS_DOOR_QUAT_MULTIPLY:
        return _quat_multiply(args, context)
    if operation == AS_DOOR_QUAT_ROTATE:
        return _quat_rotate(args, context)
    if operation == AS_DOOR_QUAT_SLERP:
        return _quat_slerp(args, context)
    if operation == AS_DOOR_QUAT_TO_MATRIX:
        return _quat_to_matrix(args, context)
    if operation == AS_DOOR_MATRIX_TO_QUAT:
        return _matrix_to_quat(args, context)
    if operation == AS_DOOR_QUAT_TO_EULER:
        return _quat_to_euler(args, context)
    if operation == AS_DOOR_EULER_TO_QUAT:
        return _euler_to_quat(args, context)
    if operation == AS_DOOR_GEODETIC2ECEF:
        return _three_in_three_out(args, context, "geodetic2ecef", ASTRO_OP_GEODETIC_TO_ECEF,
                                   [String("lat"), String("lon"), String("alt")], astro_blank(), 5, 4)
    if operation == AS_DOOR_ECEF2GEODETIC:
        return _three_in_three_out(args, context, "ecef2geodetic", ASTRO_OP_ECEF_TO_GEODETIC,
                                   [String("x"), String("y"), String("z")], astro_blank(), 5, 4)
    var xyz: List[String] = [String("x"), String("y"), String("z")]
    var llh: List[String] = [String("lat"), String("lon"), String("h")]
    var enu: List[String] = [String("e1"), String("n1"), String("u1")]
    var ned: List[String] = [String("n"), String("e"), String("d")]
    if operation == AS_DOOR_ECEF2ENU:
        return _local(args, context, "ecef2enu", ASTRO_OP_TO_LOCAL, xyz, 0, 0)
    if operation == AS_DOOR_ECEF2NED:
        return _local(args, context, "ecef2ned", ASTRO_OP_TO_LOCAL, xyz, 0, 1)
    if operation == AS_DOOR_GEODETIC2ENU:
        return _local(args, context, "geodetic2enu", ASTRO_OP_TO_LOCAL, llh, 1, 0)
    if operation == AS_DOOR_GEODETIC2NED:
        return _local(args, context, "geodetic2ned", ASTRO_OP_TO_LOCAL, llh, 1, 1)
    if operation == AS_DOOR_ENU2ECEF:
        return _local(args, context, "enu2ecef", ASTRO_OP_FROM_LOCAL, enu, 0, 0)
    if operation == AS_DOOR_NED2ECEF:
        return _local(args, context, "ned2ecef", ASTRO_OP_FROM_LOCAL, ned, 1, 0)
    if operation == AS_DOOR_ENU2GEODETIC:
        return _local(args, context, "enu2geodetic", ASTRO_OP_FROM_LOCAL, enu, 0, 1)
    if operation == AS_DOOR_NED2GEODETIC:
        return _local(args, context, "ned2geodetic", ASTRO_OP_FROM_LOCAL, ned, 1, 1)
    if operation == AS_DOOR_ECI_TO_ECEF:
        return _eci(args, context, True)
    if operation == AS_DOOR_ECEF_TO_ECI:
        return _eci(args, context, False)
    if operation == AS_DOOR_EARTH_ROTATION_ANGLE:
        return _era(args, context)
    if operation == AS_DOOR_HAVERSINE:
        return _haversine(args, context)
    if operation == AS_DOOR_VINCENTY_INVERSE:
        return _vincenty(args, context, True)
    if operation == AS_DOOR_VINCENTY_DIRECT:
        return _vincenty(args, context, False)
    if operation == AS_DOOR_KEPLER_TO_STATE:
        return _kepler_to_state(args, context)
    if operation == AS_DOOR_STATE_TO_KEPLER:
        return _state_to_kepler(args, context)
    if operation == AS_DOOR_KEPLER_PROPAGATE:
        return _kepler_propagate(args, context)
    if operation == AS_DOOR_PROPAGATE_ORBITS:
        return _propagate(args, context, False)
    if operation == AS_DOOR_BALLISTIC_TRAJECTORY:
        return _propagate(args, context, True)
    raise Error("RuntimeError: mojolearn.astro: unknown operation " + String(operation))


def x_astro_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    """`x_astro_call(op, args, context)`: the public functions' one native call."""
    try:
        var call = c_entry_args(args_ptr, 3, "TypeError: x_astro_call takes (op, args, context)")
        var op = Int(py=call[0])
        var result = x_astro_operation(op, call[1], call[2])
        return result.steal_data()
    except error:
        # The family's ladder (bindings/x_image_door.mojo's mapping): these classes, else ValueError.
        return native_error_raise(error, ERR_TYPE | ERR_RUNTIME | ERR_IMPORT | ERR_NOT_IMPLEMENTED)
