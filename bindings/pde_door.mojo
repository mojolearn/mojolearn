# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The door of `mojolearn.pde` (lane nf-pde, 2026-12-01): ONE native call per public function.

`x_pde_call(op, args, context)` is the C entry of both PDE bindings (`_mojolearn_x_pde`, `_mojolearn_x_pde_host`,
each `x_pde_c` there); python/mojolearn/pde.py connects the selected tier's entry once, at import, and every public
function is one call of it with an operation code (`PDE_OP_*` of pde/pde_plan.mojo, the Python module's literals)
and its arguments as given. The entry is `x_pde_prepare` (UNPACK, this file), RUN, then `x_pde_finish` (PACK, this
file):

UNPACK (this file, the only place a Python object is read): the argument words (refused in words: a negative
count, a non-finite or non-positive step, an unknown boundary or scheme name, a field of the wrong rank or too few
points), the input fields (float32 C-order: a float32 C-contiguous array is read without a copy, any other real
dtype is converted once, natively; a complex field is refused), the `device` word and from it the image that runs
the work; the request words and their coefficients are made here (pde/pde_plan.mojo `pde_request_*`), once.
RUN is typed Mojo only, the GIL released: in the image this entry belongs to when the call's device and numeric
mode select it, else through the selected image's `x_pde_run(words, count)` (an explicit device="cpu" beside a
GPU set, or another numeric mode than this image's).
PACK returns the new float32 Array(s): one field, or for the shallow-water solver the tuple (h, hu, hv, t).

The operation codes belong to this door alone: no existing dispatch chain reads them.
"""
from std.memory import bitcast
from std.python import Python, PythonObject
from std.python._cpython import PyObjectPtr
from std.python.bindings import ExceptionType, raise_python_exception
from bindings.native_error_class import error_without_class
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_call, py_type
from bindings.py_attr import py_attr
from bindings.tensor_view import base_format, shape_text
from bindings.admitted_input_unpack import (
    AdmittedBuf, AdmittedTypedPin, admit_view, admitted_typed_c, admitted_unfilled,
)
from bindings.admitted_input_run import admitted_view_kind
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from providers.python.function_device_boundary_door import function_device_admit
from providers.python.estimator_binding_pyapi_door import estimator_binding_device, _selected_mode
from pde.pde_body import (
    PDE_BC_PERIODIC, PDE_BC_DIRICHLET, PDE_BC_NEUMANN, PDE_SW_PERIODIC, PDE_SW_WALL, PDE_SW_EXTRAP,
)
from pde.pde_plan import (
    PdeRequest, PDE_OP_HEAT, PDE_OP_ADVECTION, PDE_OP_WAVE, PDE_OP_SHALLOW_WATER, PDE_OP_POISSON_SPECTRAL,
    PDE_OP_HEAT_SPECTRAL, PDE_OP_BURGERS_SPECTRAL, PDE_HEAT_EXPLICIT, PDE_HEAT_JACOBI, PDE_HEAT_CG, PDE_ADV_UPWIND,
    PDE_ADV_LAX_WENDROFF, PDE_SW_FIXED, PDE_SW_ADAPTIVE, pde_request_heat, pde_request_advection, pde_request_wave,
    pde_request_shallow_water, pde_request_spectral, pde_request_heat_spectral, pde_request_burgers,
)

#: The binding name the image of a call is selected under (python/mojolearn/pde.py connects it at import).
comptime _PDE_BINDING = "_mojolearn_x_pde"

comptime _OWN_MODE = "identical" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "fast"

#: The fewest points per axis a finite-difference grid takes (a node and its two neighbours).
comptime _FD_MIN_POINTS = 3

#: The largest point count of one field (every index is an Int32 kernel argument).
comptime _MAX_POINTS = 1 << 30


def _b() raises -> PythonObject:
    return native_loaded_module("builtins")


def _op_name(op: Int) -> String:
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
    return "unknown"


# ---------------------------------------------------------------- the argument words


def _where(fname: String) -> String:
    return "mojolearn.pde." + fname + ": "


def _float(value: PythonObject, name: String, fname: String) raises -> Float64:
    """`float(value)`, refused in words for a non-number or a non-finite value."""
    var b = _b()
    if py_type(value) is b.bool:
        raise Error("TypeError: " + _where(fname) + name + " must be a number, not bool")
    var v: Float64
    try:
        v = Float64(py=py_call(b.float, value))
    except:
        raise Error("TypeError: " + _where(fname) + name + " must be a number, got " + String(py_call(b.repr, value)))
    if not (v - v == 0.0):  # NaN and the infinities (inf - inf is NaN)
        raise Error("ValueError: " + _where(fname) + name + " must be finite, got " + String(v))
    return v


def _positive(value: PythonObject, name: String, fname: String) raises -> Float64:
    var v = _float(value, name, fname)
    if not (v > 0.0):
        raise Error("ValueError: " + _where(fname) + name + " must be > 0, got " + String(v))
    return v


def _nonnegative(value: PythonObject, name: String, fname: String) raises -> Float64:
    var v = _float(value, name, fname)
    if v < 0.0:
        raise Error("ValueError: " + _where(fname) + name + " must be >= 0, got " + String(v))
    return v


def _count(value: PythonObject, name: String, fname: String, minimum: Int) raises -> Int:
    """`operator.index(value)` of at least `minimum`, refused in words (a bool is not a count)."""
    var b = _b()
    if py_type(value) is b.bool:
        raise Error("TypeError: " + _where(fname) + name + " must be an integer, not bool")
    var n: Int
    try:
        n = Int(py=py_call(native_loaded_module("operator").index, value))
    except:
        raise Error("TypeError: " + _where(fname) + name + " must be an integer, got "
                    + String(py_call(b.repr, value)))
    if n < minimum:
        raise Error("ValueError: " + _where(fname) + name + " must be >= " + String(minimum) + ", got " + String(n))
    return n


def _per_axis(value: PythonObject, rank: Int, name: String, fname: String, positive: Bool) raises -> List[Float64]:
    """One number for every axis, or a tuple or list of `rank` numbers (axis order)."""
    var b = _b()
    var y_out = List[Float64]()
    var cls = py_type(value)
    if cls is b.tuple or cls is b.list:
        if len(value) != rank:
            raise Error("ValueError: " + _where(fname) + name + " has " + String(len(value))
                        + " entries; the field has " + String(rank) + " axes")
        for i in range(rank):  # driver-loop: over the field's axes
            y_out.append(_positive(value[i], name, fname) if positive else _float(value[i], name, fname))
        return y_out^
    var v = _positive(value, name, fname) if positive else _float(value, name, fname)
    for _ in range(rank):  # driver-loop: over the field's axes
        y_out.append(v)
    return y_out^


def _word(value: PythonObject, name: String, fname: String) raises -> String:
    var b = _b()
    if py_type(value) is not b.str:
        raise Error("TypeError: " + _where(fname) + name + " must be a string, got " + String(py_call(b.repr, value)))
    return String(py=value)


def _bc(value: PythonObject, fname: String) raises -> Int:
    var s = _word(value, "bc", fname)
    if s == "periodic":
        return PDE_BC_PERIODIC
    if s == "dirichlet":
        return PDE_BC_DIRICHLET
    if s == "neumann":
        return PDE_BC_NEUMANN
    raise Error("ValueError: " + _where(fname) + "bc must be 'periodic', 'dirichlet' or 'neumann', got '" + s + "'")


def _sw_bc(value: PythonObject, fname: String) raises -> Int:
    var s = _word(value, "bc", fname)
    if s == "periodic":
        return PDE_SW_PERIODIC
    if s == "wall":
        return PDE_SW_WALL
    if s == "extrap":
        return PDE_SW_EXTRAP
    raise Error("ValueError: " + _where(fname) + "bc must be 'periodic', 'wall' or 'extrap', got '" + s + "'")


# ---------------------------------------------------------------- the fields


def _field(source: PythonObject, name: String, fname: String, context: PythonObject, min_points: Int,
           max_rank: Int) raises -> AdmittedBuf:
    """A real field of rank 1 .. max_rank with at least `min_points` points on every axis, as float32 C-order
    words: borrowed when it already is, else converted once."""
    var hold = AdmittedTypedPin()
    var view = admit_view(source, name, context, hold)
    if base_format(view.fmt).startswith("Z") or (view.is_array and view.dtype.startswith("<c")):
        raise Error("TypeError: " + _where(fname) + name + " is complex; the solvers take real float32 fields")
    var rank = len(view.shape)
    if rank < 1 or rank > max_rank:
        raise Error("ValueError: " + _where(fname) + name + " must have 1 to " + String(max_rank)
                    + " axes, got shape " + shape_text(view.shape))
    var count = 1
    for i in range(rank):  # driver-loop: over the field's axes
        if view.shape[i] < min_points:
            raise Error("ValueError: " + _where(fname) + name + " needs at least " + String(min_points)
                        + " points on every axis, got shape " + shape_text(view.shape))
        count *= view.shape[i]
    if count > _MAX_POINTS:
        raise Error("ValueError: " + _where(fname) + name + " has more than 2**30 points")
    _ = admitted_view_kind(view, name)  # a numeric buffer, refused in words otherwise
    return admitted_typed_c(view, hold^, "<f4", name, context)


def _same_shape(a: List[Int], b: List[Int]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # driver-loop: over the axes
        if a[i] != b[i]:
            return False
    return True


# ---------------------------------------------------------------- the job (UNPACK's product, RUN's input)


struct PdeJob(Movable):
    """One public call between UNPACK and PACK: the request words RUN reads, where RUN runs (`run_here`, else
    `image`'s `x_pde_run`), the admitted inputs and the outputs kept alive across RUN."""
    var op: Int
    var words: List[Int64]
    var run_here: Bool
    var image: PythonObject
    var in0: Optional[AdmittedBuf]
    var in1: Optional[AdmittedBuf]
    var in2: Optional[AdmittedBuf]
    var out0: PythonObject
    var out1: PythonObject
    var out2: PythonObject
    var out_t: PythonObject
    var t_addr: Int

    def __init__(out self, op: Int):
        self.op = op
        self.words = List[Int64]()
        self.run_here = True
        self.image = PythonObject(None)
        self.in0 = None
        self.in1 = None
        self.in2 = None
        self.out0 = PythonObject(None)
        self.out1 = PythonObject(None)
        self.out2 = PythonObject(None)
        self.out_t = PythonObject(None)
        self.t_addr = 0

    def words_addr(self) -> Int:
        return Int(self.words.unsafe_ptr())


def _route(device_word: PythonObject, fname: String, context: PythonObject, mut job: PdeJob) raises:
    """UNPACK of `device`, once per call: this image (no Python call) when the call's device is the installation's
    and its numeric mode is this image's; else the compiled image that runs it."""
    var b = _b()
    var device = function_device_admit(device_word, "mojolearn.pde." + fname, True, True, context, b)
    if not device.host_beside and _selected_mode(b, PythonObject(None), context) == _OWN_MODE:
        job.run_here = True
        return
    job.run_here = False
    job.image = estimator_binding_device(device, PythonObject(None), _PDE_BINDING, context)


def x_pde_run_elsewhere(job: PdeJob) raises:
    """RUN in another image: its typed entry over the request words (it releases the GIL)."""
    var failure = py_call(py_attr(job.image, "x_pde_run"), PythonObject(job.words_addr()), PythonObject(len(job.words)))
    if failure is not None:
        raise Error(String(py=failure))


def _output(shape: List[Int], context: PythonObject, mut keep: PythonObject) raises -> Int:
    """A new float32 Array of `shape` the run fills in full; its address."""
    var buf = admitted_unfilled(shape, "<f4", context)
    keep = buf.keep
    return buf.addr


def _finish_request(var r: PdeRequest, mut job: PdeJob):
    job.words = r.words()


# ---------------------------------------------------------------- the operations


def _heat(args: PythonObject, context: PythonObject) raises -> PdeJob:
    """args = (u0, diffusivity, dt, steps, dx, bc, bc_value, method, iterations, device)."""
    var fname = String("heat")
    if len(args) != 10:
        raise Error("TypeError: mojolearn.pde.heat takes (u0, diffusivity, dt, steps, dx, bc, bc_value, method, "
                    + "iterations, device)")
    var job = PdeJob(PDE_OP_HEAT)
    _route(args[9], fname, context, job)
    var u = _field(args[0], "u0", fname, context, _FD_MIN_POINTS, 3)
    var rank = len(u.shape)
    var diffusivity = _nonnegative(args[1], "diffusivity", fname)
    var dt = _positive(args[2], "dt", fname)
    var steps = _count(args[3], "steps", fname, 0)
    var dx = _per_axis(args[4], rank, "dx", fname, True)
    var bc = _bc(args[5], fname)
    var g = _float(args[6], "bc_value", fname)
    var m = _word(args[7], "method", fname)
    var scheme: Int
    if m == "explicit":
        scheme = PDE_HEAT_EXPLICIT
    elif m == "jacobi":
        scheme = PDE_HEAT_JACOBI
    elif m == "cg":
        scheme = PDE_HEAT_CG
    else:
        raise Error("ValueError: " + _where(fname) + "method must be 'explicit', 'jacobi' or 'cg', got '" + m + "'")
    var iters = _count(args[8], "iterations", fname, 1)
    var r = PdeRequest(PDE_OP_HEAT, u.shape)
    r.bc = bc
    r.steps = steps
    r.iters = iters
    r.scheme = scheme
    pde_request_heat(r, diffusivity, dt, dx, g)
    r.in0 = u.addr
    r.out0 = _output(u.shape, context, job.out0)
    job.in0 = Optional[AdmittedBuf](u^)
    _finish_request(r^, job)
    return job^


def _advection(args: PythonObject, context: PythonObject) raises -> PdeJob:
    """args = (u0, velocity, dt, steps, dx, bc, bc_value, scheme, device)."""
    var fname = String("advection")
    if len(args) != 9:
        raise Error("TypeError: mojolearn.pde.advection takes (u0, velocity, dt, steps, dx, bc, bc_value, scheme, "
                    + "device)")
    var job = PdeJob(PDE_OP_ADVECTION)
    _route(args[8], fname, context, job)
    var u = _field(args[0], "u0", fname, context, _FD_MIN_POINTS, 3)
    var rank = len(u.shape)
    var velocity = _per_axis(args[1], rank, "velocity", fname, False)
    var dt = _positive(args[2], "dt", fname)
    var steps = _count(args[3], "steps", fname, 0)
    var dx = _per_axis(args[4], rank, "dx", fname, True)
    var bc = _bc(args[5], fname)
    var g = _float(args[6], "bc_value", fname)
    var sname = _word(args[7], "scheme", fname)
    var scheme: Int
    if sname == "upwind":
        scheme = PDE_ADV_UPWIND
    elif sname == "lax-wendroff":
        scheme = PDE_ADV_LAX_WENDROFF
    else:
        raise Error("ValueError: " + _where(fname) + "scheme must be 'upwind' or 'lax-wendroff', got '" + sname + "'")
    var r = PdeRequest(PDE_OP_ADVECTION, u.shape)
    r.bc = bc
    r.steps = steps
    r.scheme = scheme
    pde_request_advection(r, velocity, dt, dx, g)
    r.in0 = u.addr
    r.out0 = _output(u.shape, context, job.out0)
    job.in0 = Optional[AdmittedBuf](u^)
    _finish_request(r^, job)
    return job^


def _wave(args: PythonObject, context: PythonObject) raises -> PdeJob:
    """args = (u0, speed, dt, steps, dx, v0, bc, bc_value, device)."""
    var fname = String("wave")
    if len(args) != 9:
        raise Error("TypeError: mojolearn.pde.wave takes (u0, speed, dt, steps, dx, v0, bc, bc_value, device)")
    var job = PdeJob(PDE_OP_WAVE)
    _route(args[8], fname, context, job)
    var u = _field(args[0], "u0", fname, context, _FD_MIN_POINTS, 3)
    var rank = len(u.shape)
    var speed = _nonnegative(args[1], "speed", fname)
    var dt = _positive(args[2], "dt", fname)
    var steps = _count(args[3], "steps", fname, 0)
    var dx = _per_axis(args[4], rank, "dx", fname, True)
    var bc = _bc(args[6], fname)
    var g = _float(args[7], "bc_value", fname)
    var r = PdeRequest(PDE_OP_WAVE, u.shape)
    r.bc = bc
    r.steps = steps
    pde_request_wave(r, speed, dt, dx, g)
    r.in0 = u.addr
    if args[5] is not None:
        var v = _field(args[5], "v0", fname, context, _FD_MIN_POINTS, 3)
        if not _same_shape(v.shape, u.shape):
            raise Error("ValueError: " + _where(fname) + "v0 has shape " + shape_text(v.shape) + "; u0 has shape "
                        + shape_text(u.shape))
        r.in1 = v.addr
        job.in1 = Optional[AdmittedBuf](v^)
    r.out0 = _output(u.shape, context, job.out0)
    job.in0 = Optional[AdmittedBuf](u^)
    _finish_request(r^, job)
    return job^


def _shallow_water(args: PythonObject, context: PythonObject) raises -> PdeJob:
    """args = (h, hu, hv, dt, cfl, steps, dx, dy, grav, bc, device); dt None takes the adaptive step."""
    var fname = String("shallow_water")
    if len(args) != 11:
        raise Error("TypeError: mojolearn.pde.shallow_water takes (h, hu, hv, dt, cfl, steps, dx, dy, grav, bc, "
                    + "device)")
    var job = PdeJob(PDE_OP_SHALLOW_WATER)
    _route(args[10], fname, context, job)
    var h = _field(args[0], "h", fname, context, 2, 2)
    if len(h.shape) != 2:
        raise Error("ValueError: " + _where(fname) + "h must be a 2-D field (ny, nx), got shape "
                    + shape_text(h.shape))
    var hu = _field(args[1], "hu", fname, context, 2, 2)
    var hv = _field(args[2], "hv", fname, context, 2, 2)
    if not _same_shape(hu.shape, h.shape) or not _same_shape(hv.shape, h.shape):
        raise Error("ValueError: " + _where(fname) + "h, hu and hv must have one shape, got "
                    + shape_text(h.shape) + ", " + shape_text(hu.shape) + " and " + shape_text(hv.shape))
    var adaptive = args[3] is None
    var dt = 0.0 if adaptive else _positive(args[3], "dt", fname)
    var cfl = _positive(args[4], "cfl", fname)
    var steps = _count(args[5], "steps", fname, 0)
    var dx = _positive(args[6], "dx", fname)
    var dy = _positive(args[7], "dy", fname)
    var grav = _positive(args[8], "grav", fname)
    var bc = _sw_bc(args[9], fname)
    var r = PdeRequest(PDE_OP_SHALLOW_WATER, h.shape)
    r.bc = bc
    r.steps = steps
    r.scheme = PDE_SW_ADAPTIVE if adaptive else PDE_SW_FIXED
    pde_request_shallow_water(r, grav, dx, dy, dt, cfl)
    r.in0 = h.addr
    r.in1 = hu.addr
    r.in2 = hv.addr
    r.out0 = _output(h.shape, context, job.out0)
    r.out1 = _output(h.shape, context, job.out1)
    r.out2 = _output(h.shape, context, job.out2)
    var one: List[Int] = [1]
    r.out_t = _output(one, context, job.out_t)
    job.t_addr = r.out_t
    job.in0 = Optional[AdmittedBuf](h^)
    job.in1 = Optional[AdmittedBuf](hu^)
    job.in2 = Optional[AdmittedBuf](hv^)
    _finish_request(r^, job)
    return job^


def _spectral(op: Int, args: PythonObject, context: PythonObject) raises -> PdeJob:
    """spectral_poisson: args = (f, length, device); spectral_heat: args = (u0, diffusivity, t, length, device)."""
    var fname = _op_name(op)
    var heat = op == PDE_OP_HEAT_SPECTRAL
    if len(args) != (5 if heat else 3):
        var shape = String(" takes (u0, diffusivity, t, length, device)") if heat else String(
            " takes (f, length, device)")
        raise Error("TypeError: mojolearn.pde." + fname + shape)
    var job = PdeJob(op)
    _route(args[4 if heat else 2], fname, context, job)
    var u = _field(args[0], String("u0") if heat else String("f"), fname, context, 1, 3)
    var rank = len(u.shape)
    var length = _per_axis(args[3 if heat else 1], rank, "length", fname, True)
    var r = PdeRequest(op, u.shape)
    if heat:
        pde_request_heat_spectral(r, length, _nonnegative(args[1], "diffusivity", fname),
                                  _nonnegative(args[2], "t", fname))
    else:
        pde_request_spectral(r, length)
    r.in0 = u.addr
    r.out0 = _output(u.shape, context, job.out0)
    job.in0 = Optional[AdmittedBuf](u^)
    _finish_request(r^, job)
    return job^


def _burgers(args: PythonObject, context: PythonObject) raises -> PdeJob:
    """args = (u0, viscosity, dt, steps, length, device)."""
    var fname = String("spectral_burgers")
    if len(args) != 6:
        raise Error("TypeError: mojolearn.pde.spectral_burgers takes (u0, viscosity, dt, steps, length, device)")
    var job = PdeJob(PDE_OP_BURGERS_SPECTRAL)
    _route(args[5], fname, context, job)
    var u = _field(args[0], "u0", fname, context, 2, 1)
    var r = PdeRequest(PDE_OP_BURGERS_SPECTRAL, u.shape)
    r.steps = _count(args[3], "steps", fname, 0)
    pde_request_burgers(r, _positive(args[4], "length", fname), _nonnegative(args[1], "viscosity", fname),
                        _positive(args[2], "dt", fname))
    r.in0 = u.addr
    r.out0 = _output(u.shape, context, job.out0)
    job.in0 = Optional[AdmittedBuf](u^)
    _finish_request(r^, job)
    return job^


def x_pde_prepare(call: PythonObject) raises -> PdeJob:
    """UNPACK of `x_pde_call(op, args, context)`: the job of one public call."""
    if len(call) != 3:
        raise Error("TypeError: x_pde_call takes (op, args, context)")
    var op = Int(py=call[0])
    var args = call[1]
    var context = call[2]
    # NumPy's types join the shared context's admission tuples on the first call after NumPy is loaded (the same
    # call the FFT and image doors make)
    classical_connect_numpy(context)
    if op == PDE_OP_HEAT:
        return _heat(args, context)
    if op == PDE_OP_ADVECTION:
        return _advection(args, context)
    if op == PDE_OP_WAVE:
        return _wave(args, context)
    if op == PDE_OP_SHALLOW_WATER:
        return _shallow_water(args, context)
    if op == PDE_OP_POISSON_SPECTRAL or op == PDE_OP_HEAT_SPECTRAL:
        return _spectral(op, args, context)
    if op == PDE_OP_BURGERS_SPECTRAL:
        return _burgers(args, context)
    raise Error("RuntimeError: mojolearn.pde: unknown operation " + String(op))


def x_pde_finish(var job: PdeJob) raises -> PythonObject:
    """PACK: the call's result; the buffers RUN read are released here, after it."""
    if job.op == PDE_OP_SHALLOW_WATER:
        var tp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=job.t_addr)
        var t = Float64(tp[0])
        var result = Python.tuple(job.out0, job.out1, job.out2, PythonObject(t))
        _ = job^
        return result
    var single = job.out0
    _ = job^
    return single


def x_pde_python_error(error: Error) -> PyObjectPtr:
    var message = String(error)
    if message.startswith("TypeError:"):
        return raise_python_exception(error_without_class(error, "TypeError"), ExceptionType.TypeError)
    if message.startswith("RuntimeError:"):
        return raise_python_exception(error_without_class(error, "RuntimeError"), ExceptionType("PyExc_RuntimeError"))
    if message.startswith("ImportError:"):
        return raise_python_exception(error_without_class(error, "ImportError"), ExceptionType("PyExc_ImportError"))
    return raise_python_exception(error_without_class(error, "ValueError"), ExceptionType.ValueError)
