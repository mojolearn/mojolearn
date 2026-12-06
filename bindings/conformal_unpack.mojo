# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""UNPACK and PACK helpers every conformal door shares (lane nf-conformal, 2026-12-01): admitted float64 vectors and
matrices refused when not finite, the confidence levels, the option words, the seed, the `device` rule and the
result Arrays. Python objects live only here and in the doors; RUN (conformal/) takes pointers and counts.
No module state."""
from std.python import Python, PythonObject
from bindings.py_balanced import py_call, py_type
from bindings.native_loaded_module_door import native_loaded_module
from bindings.classical_arrays_door import classical_address, classical_input, classical_dtype_str, classical_c_order
from bindings.admitted_family_door import admit_family_f64
from bindings.family_common_array_pack import _xc_array
from bindings.x_cluster_out_pyapi_pack import _py_array
from bindings.function_device_boundary_door import function_device_admit
from core.function_device import FunctionDevice
from core.host_finite_scan import host_all_finite_f64
from conformal.common import F64P, U8P, I32P, CONFORMAL_MAX_ROWS, first_bad_code, first_not_positive
from conformal.door_run import conf_level_outside
from bindings.py_scalars import builtin_types
from bindings.boundary_read_door import read_index

#: The conformal family runs on the host cores and on the device from one set of bodies (conformal/words.mojo; lane
#: cov-nf-c-gpu-conformal, 2026-12-01): None runs on the installation's device (the GPU when there is one), "gpu" on
#: the GPU, "cpu" on the host cores (bindings/conformal_column_door.mojo `conf_image`).
comptime _CONF_HAS_GPU = True
comptime _CONF_HAS_CPU = True


struct ConfVec(Movable):
    """One admitted float64 input: the array whose words are read (kept alive by the caller through the run), its
    address, its rows and columns (1 for a vector), whether it was a scalar and whether it was admitted as a
    matrix."""
    var array: PythonObject
    var address: Int
    var n: Int
    var cols: Int
    var scalar: Bool
    var matrix: Bool

    def __init__(out self, array: PythonObject, address: Int, n: Int, cols: Int, scalar: Bool, matrix: Bool):
        self.array = array
        self.address = address
        self.n = n
        self.cols = cols
        self.scalar = scalar
        self.matrix = matrix

    def ptr(self) -> F64P:
        return F64P(unsafe_from_address=self.address)


def conf_none() -> ConfVec:
    """An absent optional input (address 0)."""
    return ConfVec(PythonObject(None), 0, 0, 1, False, False)


def _admit(source: PythonObject, who: String, name: String, context: PythonObject) raises -> PythonObject:
    var view = classical_input(source, context, name)
    return admit_family_f64(view, name, context)


def conf_vec(source: PythonObject, who: String, name: String, context: PythonObject,
             scalar_ok: Bool = False) raises -> ConfVec:
    """`source` as float64 words: one-dimensional (or an (n, 1) column; a scalar where `scalar_ok`), refused when
    any word is NaN or infinite."""
    var arr = _admit(source, who, name, context)
    var nd = Int(py=arr.ndim)
    var rows = 1
    var cols = 1
    if nd >= 1:
        rows = Int(py=arr.shape[0])
    if nd == 2:
        cols = Int(py=arr.shape[1])
    if (nd == 0 and not scalar_ok) or nd > 2 or cols != 1:
        raise Error("ValueError: " + who + ": " + name + " must be one-dimensional")
    if rows >= CONFORMAL_MAX_ROWS:
        raise Error("ValueError: " + who + ": " + name + " has more than 2**31 - 1 rows")
    var address = Int(py=classical_address(arr))
    if not host_all_finite_f64(F64P(unsafe_from_address=address), rows):
        raise Error("ValueError: " + who + ": " + name + " must be finite (NaN or infinity found)")
    return ConfVec(arr, address, rows, 1, nd == 0, False)


def conf_mat(source: PythonObject, who: String, name: String, context: PythonObject) raises -> ConfVec:
    """`source` as a two-dimensional float64 matrix (C order), refused when any word is NaN or infinite."""
    var arr = _admit(source, who, name, context)
    if Int(py=arr.ndim) != 2:
        raise Error("ValueError: " + who + ": " + name + " must be two-dimensional")
    var rows = Int(py=arr.shape[0])
    var cols = Int(py=arr.shape[1])
    if rows >= CONFORMAL_MAX_ROWS or cols < 1:
        raise Error("ValueError: " + who + ": " + name + " must have between 1 and 2**31 - 1 rows and at least one"
                    + " column")
    var address = Int(py=classical_address(arr))
    if not host_all_finite_f64(F64P(unsafe_from_address=address), rows * cols):
        raise Error("ValueError: " + who + ": " + name + " must be finite (NaN or infinity found)")
    return ConfVec(arr, address, rows, cols, False, True)


def conf_same(v: ConfVec, n: Int, who: String, name: String, other: String) raises:
    if v.n != n:
        raise Error("ValueError: " + who + ": " + name + " has " + String(v.n) + " rows for " + String(n) + " in "
                    + other)


def conf_levels(value: PythonObject, who: String, context: PythonObject) raises -> ConfVec:
    """`confidence_level`: a float or a sequence of floats, each strictly between 0 and 1 (MAPIE's rule)."""
    var levels = conf_vec(value, who, "confidence_level", context, True)
    if levels.n < 1:
        raise Error("ValueError: " + who + ": confidence_level must hold at least one level")
    var p = levels.ptr()
    # RUN: conformal/door_run.mojo `conf_level_outside` (this check, moved there unchanged, lane L9m wave 6)
    var bad = conf_level_outside(p, levels.n)
    if bad >= 0:
        raise Error("ValueError: " + who + ": confidence_level must be strictly between 0 and 1, got "
                    + String(p[bad]))
    return levels^


def conf_level_one(value: PythonObject, who: String, context: PythonObject) raises -> Float64:
    """A single confidence level (conformalized quantile regression and adaptive conformal inference: their models
    and updates are built for one level)."""
    var levels = conf_levels(value, who, context)
    if levels.n != 1 or not levels.scalar:
        raise Error("ValueError: " + who + ": confidence_level must be one float")
    # The word is read while `levels` still holds the admitted array: `ptr()` is an untracked address, so in
    # `return levels.ptr()[0]` the call was the last use of `levels`, Mojo freed it (and a scalar's freshly
    # converted float64 array with it) before the load, and the level read freed memory (AGENTS.md part 6: a buffer
    # a pointer still reads is named again after its last use).
    var level = levels.ptr()[0]
    _ = levels^
    return level


def conf_float(value: PythonObject, who: String, name: String) raises -> Float64:
    var b = builtin_types()
    if py_type(value) is b[].t_bool or py_type(value) is b[].t_str:
        raise Error("TypeError: " + who + ": " + name + " must be a number")
    var x = Float64(py=py_call(b[].t_float, value))
    if not (x - x == 0.0):  # NaN and the infinities give NaN here
        raise Error("ValueError: " + who + ": " + name + " must be finite")
    return x


def conf_int(value: PythonObject, who: String, name: String) raises -> Int:
    """An integer (a Python int or any integer with __index__, such as a NumPy integer); a bool is refused."""
    var b = builtin_types()
    if py_type(value) is b[].t_bool or py_type(value) is b[].t_float or py_type(value) is b[].t_str:
        raise Error("TypeError: " + who + ": " + name + " must be an integer")
    try:
        return Int(py=py_call(native_loaded_module("operator").index, value))
    except:
        raise Error("TypeError: " + who + ": " + name + " must be an integer")


def conf_flag(value: PythonObject, who: String, name: String) raises -> Bool:
    var b = builtin_types()
    if py_type(value) is not b[].t_bool:
        raise Error("TypeError: " + who + ": " + name + " must be True or False")
    return value is PythonObject(True)


def conf_choice(value: PythonObject, who: String, name: String, options: List[String]) raises -> Int:
    """The index of the option word `value` names; anything else is refused naming the options."""
    var b = native_loaded_module("builtins")
    if py_type(value) is b.str:
        var text = String(value)
        for i in range(len(options)):  # small-loop(option words)
            if text == options[i]:
                return i
    var listed = String("")
    for i in range(len(options)):  # small-loop(option words)
        listed += ("'" if i == 0 else ", '") + options[i] + "'"
    raise Error("ValueError: " + who + ": " + name + " must be one of " + listed + ", got "
                + String(py_call(b.repr, value)))


def conf_seed(random_state: PythonObject, who: String) raises -> UInt64:
    """`random_state`: a non-negative int is the seed; None draws eight bytes from the operating system (as
    scikit-learn's splitters do; give an int for a repeatable result)."""
    var b = native_loaded_module("builtins")
    var state = random_state
    if state is None:
        state = py_call(b.int.from_bytes, py_call(native_loaded_module("os").urandom, PythonObject(8)),
                        PythonObject("little"))
    if py_type(state) is b.bool:
        raise Error("TypeError: " + who + ": random_state must be None or a non-negative int")
    var s = 0
    if Bool(py=py_call(b.isinstance, state, b.int)):
        # The low 63 bits of the seed: os.urandom's draw is masked to them; a caller's int must fit (scikit-learn
        # takes seeds up to 2**32 - 1).
        if random_state is None:
            state = state & PythonObject(0x7FFFFFFFFFFFFFFF)
        s = Int(py=state)
    else:
        # A NumPy integer (np.int64(42)) is an integer seed, as scikit-learn's check_random_state takes any
        # numbers.Integral: read by `operator.index` (bindings/boundary_read_door.mojo read_index, the integer
        # parameter admission other doors use), once per call. A float, a str or a NumPy RandomState is refused in
        # the same words. Lane tfix2-misc: test_conformal_cross::test_folds (np.int64(42)) was refused.
        try:
            s = read_index(state)
        except:
            raise Error("TypeError: " + who + ": random_state must be None or a non-negative int")
    if s < 0:
        raise Error("ValueError: " + who + ": random_state must be None or a non-negative int")
    return UInt64(s)


def conf_device(word: PythonObject, who: String, context: PythonObject) raises:
    """The `device` rule, admission only (a call that computes nothing of its own, such as a wrapper's fit or
    predict): None, "gpu" (refused on a CPU-only installation) and "cpu"."""
    _ = function_device_admit(word, who, _CONF_HAS_GPU, _CONF_HAS_CPU, context, native_loaded_module("builtins"))


def conf_device_admit(word: PythonObject, who: String, context: PythonObject) raises -> FunctionDevice:
    """The admitted device of a call that computes (bindings/conformal_column_door.mojo `conf_image` reads it)."""
    return function_device_admit(word, who, _CONF_HAS_GPU, _CONF_HAS_CPU, context, native_loaded_module("builtins"))


def conf_codes(v: ConfVec, k_classes: Int, who: String, name: String) raises:
    """Class codes: every word an integer in [0, K) (one scan across the cores; the refusal names the first bad
    row)."""
    var bad = first_bad_code(v.ptr(), v.n, k_classes)
    if bad >= 0:
        raise Error("ValueError: " + who + ": " + name + " must hold class indices 0 .. " + String(k_classes - 1)
                    + " (the columns of the probabilities); row " + String(bad) + " holds " + String(v.ptr()[bad]))


def conf_positive(v: ConfVec, who: String, name: String) raises:
    """Every word > 0 (one scan across the cores)."""
    var bad = first_not_positive(v.ptr(), v.n)
    if bad >= 0:
        raise Error("ValueError: " + who + ": " + name + " must be positive (row " + String(bad) + " holds "
                    + String(v.ptr()[bad]) + ")")


# ---------------------------------------------------------------- PACK


def conf_f64_out(values: List[Float64], shape: PythonObject, context: PythonObject) raises -> PythonObject:
    """A float64 Array of `shape` holding `values` (one memcpy into an `array.array`, which becomes its store)."""
    var flat = _py_array(native_loaded_module("array"), "d", values.unsafe_ptr().bitcast[UInt8](), len(values) * 8)
    return _xc_array(flat, shape, "<f8", "d", context)


def conf_u8_out(values: List[UInt8], shape: PythonObject, context: PythonObject) raises -> PythonObject:
    """A uint8 Array (0 or 1) of `shape` holding `values`."""
    var flat = _py_array(native_loaded_module("array"), "B", values.unsafe_ptr().bitcast[UInt8](), len(values))
    return _xc_array(flat, shape, "<u1", "B", context)


def conf_i32_out(values: List[Int32], shape: PythonObject, context: PythonObject) raises -> PythonObject:
    """An int32 Array of `shape` holding `values`."""
    var flat = _py_array(native_loaded_module("array"), "i", values.unsafe_ptr().bitcast[UInt8](), len(values) * 4)
    return _xc_array(flat, shape, "<i4", "i", context)


def conf_shape3(a: Int, b: Int, c: Int) raises -> PythonObject:
    return Python.tuple(a, b, c)


# ---------------------------------------------------------------- intervals and sets given back


struct ConfBlock(Movable):
    """An admitted three-dimensional result given back (intervals (n, 2, L) or sets (n, K, L)): the array, its
    address and its three extents. A two-dimensional input is read as L = 1."""
    var array: PythonObject
    var address: Int
    var n: Int
    var mid: Int
    var levels: Int

    def __init__(out self, array: PythonObject, address: Int, n: Int, mid: Int, levels: Int):
        self.array = array
        self.address = address
        self.n = n
        self.mid = mid
        self.levels = levels


def conf_block(source: PythonObject, who: String, name: String, typestr: String, context: PythonObject) raises -> ConfBlock:
    """`source` of rank 2 or 3 in C order with dtype `typestr` ("<f8" for intervals; "<u1" or "|b1" for sets, both
    one byte of 0 or 1): read in place, never cast (the arrays this family returns already are)."""
    var view = classical_input(source, context, name)
    var nd = Int(py=view.ndim)
    if nd != 2 and nd != 3:
        raise Error("ValueError: " + who + ": " + name + " must have two or three dimensions")
    var dtype = classical_dtype_str(view, context)
    var byte_set = typestr == "<u1" and (dtype == "<u1" or dtype == "|u1" or dtype == "|b1")
    if (dtype != typestr and not byte_set) or not classical_c_order(view, context):
        raise Error("TypeError: " + who + ": " + name + " must be a C-contiguous " + typestr + " array (as this"
                    + " module returns it); convert with numpy.ascontiguousarray(" + name + ", dtype='"
                    + ("float64" if typestr == "<f8" else "uint8") + "')")
    var n = Int(py=view.shape[0])
    var mid = Int(py=view.shape[1])
    var levels = Int(py=view.shape[2]) if nd == 3 else 1
    if n < 1 or mid < 1 or levels < 1:
        raise Error("ValueError: " + who + ": " + name + " is empty")
    var address = Int(py=classical_address(view))
    if typestr == "<f8":
        if mid != 2:
            raise Error("ValueError: " + who + ": " + name + " must have shape (n_samples, 2) or (n_samples, 2,"
                        + " n_confidence_levels)")
        if not host_all_finite_f64(F64P(unsafe_from_address=address), n * 2 * levels):
            # an infinite end is a valid interval (too few conformalization rows); a NaN is not
            var p = F64P(unsafe_from_address=address)
            for i in range(n * 2 * levels):  # metadata: the slow path of a block holding infinities
                if not (p[i] == p[i]):
                    raise Error("ValueError: " + who + ": " + name + " must not hold NaN")
    return ConfBlock(view, address, n, mid, levels)
