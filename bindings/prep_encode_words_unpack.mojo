# SPDX-License-Identifier: Apache-2.0
"""The encode door's shared parameter checks (`_truth`, `_is_str`, `_is_float`, `_is_nan_value`, `_real_like`,
`_float`), SimpleImputer's `missing_values` and median-route reads (`_missing_mark`, `_qselect`), the run
capabilities of an operation (`enc_caps`) and the family bit IDN_STATS_BLOCKED, moved unchanged from
bindings/prep_encode_native_door.mojo (lane pyout-w4g-L6). A leaf: it imports no preprocessing door and no member
boundary, so the Prep member admission leaf (providers/python/member_prep_route_unpack.mojo) and the public adapters
the encode door calls import them without a module cycle (AGENTS.md part 6). The encode door imports them back."""
from std.python import Python, PythonObject
from bindings.scaler_door_unpack import _ptr, _input
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_call, py_get, py_type
from bindings.prep_stateless_words_unpack import _int_like, _repr
from bindings.classical_arrays_door import classical_address, classical_c_order
from core.host_finite_scan import host_all_finite_f32
from bindings.py_scalars import builtin_types
from bindings.py_typed_call import py_call_typed
from bindings.prep_entry_cache_unpack import prep_entry_text
from bindings.prep_owner_route_unpack import prep_route_caps
from bindings.x_prep_native_owner_door import xprep_caps
from bindings.x_prep_native_owner_run import XprepCaps


# x_prep_idn_fam bit 1: IDN_STATS_BLOCKED.
comptime IDN_STATS_BLOCKED = 1


def enc_caps(model: PythonObject, entries: PythonObject) raises -> XprepCaps:
    """The run capabilities of an estimator's operation, once per operation
    at UNPACK: from its device route when the route holds this selection
    (one record read, one pointer compare), else read from `entries` by name
    (`xprep_caps`). These are the reads `EncProg.run(entries, context, model)`
    makes; an operation that takes them here runs with `run_caps`, and its
    typed stage builder gets `has_out` as the plain `region` value."""
    var caps = prep_route_caps(model, entries)
    if caps.held:
        return caps
    return xprep_caps(entries)


def _truth(value: PythonObject) raises -> Bool:
    return Bool(py=py_call(builtin_types()[].t_bool, value))


def _is_str(value: PythonObject) raises -> Bool:
    var b = native_loaded_module("builtins")
    return Bool(py=py_call(b.isinstance, value, b.str))


def _is_float(value: PythonObject) raises -> Bool:
    var b = native_loaded_module("builtins")
    return Bool(py=py_call(b.isinstance, value, b.float))


def _is_nan_value(value: PythonObject) raises -> Bool:
    # `_is_nan_value`: a Python float (or subclass) that is NaN.
    if not _is_float(value):
        return False
    var v = Float64(py=value)
    return v != v


def _real_like(value: PythonObject, context: PythonObject) raises -> Bool:
    # numbers.Real without its Python __instancecheck__: Python ints, bools
    # and floats, and NumPy integer and floating scalars when connected.
    var b = native_loaded_module("builtins")
    if Bool(py=py_call(b.isinstance, value, b.int)) or Bool(py=py_call(b.isinstance, value, b.float)):
        return True
    var integer = py_get(context, "integer")
    if integer is not None and Bool(py=py_call(b.isinstance, value, integer)):
        return True
    var floats = py_get(context, "float_types")
    return floats is not None and Bool(py=py_call(b.isinstance, value, floats))


def _float(value: PythonObject) raises -> Float64:
    return Float64(py=py_call_typed(builtin_types()[].t_float, value))


def _missing_mark(missing: PythonObject) raises -> Tuple[Bool, Float64]:
    # UNPACK of `missing_values`: (a numeric value is marked NaN, the value);
    # nothing is marked for None or NaN.
    if missing is None or _is_nan_value(missing):
        return (False, 0.0)
    return (True, _float(missing))


def _qselect(mode: PythonObject, entries: PythonObject, context: PythonObject) raises -> Bool:
    # `_prep2_qselect(mode, 1)`: MOJOLEARN_X_PREP_FAST_QSELECT=1 (read at
    # import) on the FAST tier of a Metal device binding.
    if not Bool(py=context["prep_encode_qselect"]):
        return False
    var text = py_call(builtin_types()[].t_str, mode)
    if String(py_call(py_call(text.strip).lower)) != "fast":
        return False
    if py_get(entries, "x_prep_host_column") is not None:
        return False
    return prep_entry_text(entries, "x_prep_vendor") == "metal"  # read once per binding


comptime _KB_F32P = MutPointer[Float32, MutUntrackedOrigin]


# Lane pyout-w4h-L6: moved unchanged from bindings/prep_encode_native_door.mojo (`_seed64`, KbinsSample,
# `kbins_sample_words`, `_kbins_strategy`, `_kbins_finite`) so the KBinsDiscretizer adapter and the Prep admission
# leaf import them without a module cycle; the encode door imports them back.
def _seed64(value: PythonObject) raises -> Tuple[Int, Int]:
    # (0 if None else int(value)) & 0xFFFFFFFFFFFFFFFF as its (low, high) words.
    var b = builtin_types()
    var seed = PythonObject(0) if value is None else py_call_typed(b[].t_int, value)
    var mask = PythonObject(0xFFFFFFFF)
    var lo = Int(py=py_call(b[].t_int.__dict__["__and__"], seed, mask))
    var hi = Int(py=py_call(b[].t_int.__dict__["__and__"], py_call(b[].t_int.__dict__["__rshift__"], seed, PythonObject(32)), mask))
    return (lo, hi)


@fieldwise_init
struct KbinsSample(ImplicitlyCopyable, Movable):
    """KBinsDiscretizer's subsample settings as words: `rows` (-1: None),
    the uint64 seed's low / high 32-bit words, and `rng`: random_state is a
    numpy RandomState (its draws are its own Python methods: refused at the
    draw, in the words the door's int() gave)."""
    var rows: Int
    var lo: Int
    var hi: Int
    var rng: Bool


def kbins_sample_words(fields: PythonObject, context: PythonObject) raises -> KbinsSample:
    """UNPACK of `subsample` and `random_state` (lane mf-ens6), one body for
    the door's `_kbins_fit` and the member's admission. scikit-learn refuses a
    subsample that is not an integer >= 1 and a random_state that is not None,
    an integer or a RandomState (sklearn/preprocessing/_discretization.py
    KBinsDiscretizer._parameter_constraints: "subsample":
    [Interval(Integral, 1, None, closed="left"), None], "random_state":
    ["random_state"]): refused here in its InvalidParameterError words."""
    var b = builtin_types()
    var subsample = fields["subsample"]
    if subsample is None:
        return KbinsSample(-1, 0, 0, False)
    if not _int_like(subsample, context) or Int(py=py_call_typed(b[].t_int, subsample)) < 1:
        raise Error("ValueError: The 'subsample' parameter of KBinsDiscretizer must be an int in the range "
                    + "[1, inf) or None. Got " + _repr(subsample) + " instead.")
    var rows = Int(py=py_call_typed(b[].t_int, subsample))
    var state = fields["random_state"]
    if state is not None and not _int_like(state, context):
        if String(py=py_type(state).__name__) == "RandomState":
            return KbinsSample(rows, 0, 0, True)
        raise Error("ValueError: The 'random_state' parameter of KBinsDiscretizer must be an int in the range "
                    + "[0, 4294967295], an instance of 'numpy.random.mtrand.RandomState' or None. Got "
                    + _repr(state) + " instead.")
    var seed = _seed64(state)
    return KbinsSample(rows, seed[0], seed[1], False)


def _kbins_strategy(fields: PythonObject) raises -> Int:
    var strategy = fields["strategy"]
    var name = String(strategy) if _is_str(strategy) else String("")
    if name == "uniform":
        return 0
    if name == "kmeans":
        return 3
    if name == "quantile":
        var method = fields["quantile_method"]
        var text = String(method) if _is_str(method) else String("")
        if text == "averaged_inverted_cdf":
            return 1
        if text == "linear":
            return 2
        if text == "inverted_cdf":
            return 4
        if text == "closest_observation":
            return 5
        if text == "interpolated_inverted_cdf":
            return 6
        if text == "hazen":
            return 7
        if text == "weibull":
            return 8
        if text == "median_unbiased":
            return 9
        if text == "normal_unbiased":
            return 10
        raise Error("mojolearn: invalid quantile_method " + _repr(method))
    raise Error("mojolearn: invalid strategy " + _repr(strategy))


def _kbins_finite(values: PythonObject) raises:
    """scikit-learn's check_array for KBinsDiscretizer: X with a NaN or an
    infinity is refused before any program runs. `values` is xprep_values'
    tuple; a host value (kind 0) is the C-order float32 (rows, columns)
    buffer the program uploads, scanned once here (the input admission scan
    the family doors share). A DeviceRows selection (kind 1) stays on the
    device; its base was admitted by the model-selection door."""
    if Int(py=values[0]) != 0:
        return
    var count = Int(py=values[3]) * Int(py=values[4])
    if not host_all_finite_f32(_KB_F32P(unsafe_from_address=Int(py=classical_address(values[1]))), count):
        raise Error("Input X contains NaN or infinity (KBinsDiscretizer).")


def kbins_i64_values(value: PythonObject, context: PythonObject) raises -> List[Int]:
    # A fitted int64 vector's values (`n_bins_.tolist()`): the encode door's `_i64_values`, moved unchanged (lane
    # pyout-w4i-L6; its one caller, `_kbins_inverse`, is the KBinsDiscretizer adapter's now).
    if String(value.dtype) != "<i8" or Int(py=value.ndim) != 1 or not classical_c_order(value, context):
        raise Error("TypeError: a fitted int64 vector must remain a contiguous int64 Array")
    var count = Int(py=value.size)
    var source = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(py=classical_address(value)))
    var out = List[Int]()
    for i in range(count):  # driver-loop: over a fitted per-column vector
        out.append(Int(source[i]))
    return out^

# ---------------------------------------------------------------- moved from the encode door (lane pyout-w4i-L6)
# `_user_values`, `_f32`, `_spline_fused`, `_extrapolation`, `_spline_checks`, `_knot_rows`: moved unchanged from
# bindings/prep_encode_native_door.mojo (the door imports them back), so the SplineTransformer admission leaf and
# adapter the door calls import them without a module cycle.


def _user_values(value: PythonObject, context: PythonObject) raises -> PythonObject:
    # A user list argument's values as a Python list (`v.tolist()` for an
    # array type, a mojolearn Array read as its float32 words).
    var b = native_loaded_module("builtins")
    if py_type(value) is context["array_class"]:
        var out = Python.list()
        if Int(py=value.size) == 0:
            return out
        var flat = _input(value, 1, False, context)
        var source = _ptr(flat)
        _ = flat  # keep the Python object alive through the native call above
        for i in range(Int(py=flat.size)):  # driver-loop: over one user category or drop list
            _ = py_call(out.append, PythonObject(Float64(source[i])))
            _ = flat  # keep the Python object alive through the native call above
        return out
    if Bool(py=py_call(b.hasattr, value, "tolist")):
        return py_call(b.list, py_call(value.tolist))
    return py_call(b.list, value)


def _f32(value: PythonObject) raises -> Float32:
    # array.array("f", [float(v)])[0]
    return Float32(_float(value))


def _spline_fused(mode: PythonObject, entries: PythonObject) raises -> Bool:
    # `_spline_fused`: the FAST Apple build with -D MOJOLEARN_SPLINE_FAST_FUSED
    # (it alone exports x_prep_spline_fused).
    var text = py_call(builtin_types()[].t_str, mode)
    if String(py_call(py_call(text.strip).lower)) != "fast":
        return False
    return py_get(entries, "x_prep_spline_fused") is not None


def _extrapolation(value: PythonObject) raises -> Int:
    # `SplineTransformer._EXTRAP`.
    if _is_str(value):
        var text = String(value)
        if text == "constant":
            return 0
        if text == "continue" or text == "error":
            return 1
        if text == "linear":
            return 2
        if text == "periodic":
            return 3
    raise Error("mojolearn: invalid extrapolation " + _repr(value))


def _spline_checks(fields: PythonObject) raises:
    """The parameter refusals `_fit` raised before converting X."""
    _ = _extrapolation(fields["extrapolation"])
    var missing = fields["handle_missing"]
    if not (_is_str(missing) and (String(missing) == "error" or String(missing) == "zeros")):
        raise Error("mojolearn: invalid handle_missing " + _repr(missing))
    var order = fields["order"]
    if not (_is_str(order) and (String(order) == "C" or String(order) == "F")):
        raise Error("mojolearn: invalid order " + _repr(order))
    if _truth(fields["sparse_output"]):
        raise Error("NotImplementedError: mojolearn: SplineTransformer sparse_output is not implemented "
                    + "(there is no sparse Array)")
    var k = Int(py=py_call_typed(builtin_types()[].t_int, fields["degree"]))
    if k < 0 or k > 7:
        raise Error("mojolearn: SplineTransformer needs 0 <= degree <= 7")


def _knot_rows(knots: PythonObject, context: PythonObject) raises -> PythonObject:
    # The user knots argument's rows, each a Python list of numbers.
    var b = builtin_types()
    if py_type(knots) is context["array_class"] and Int(py=knots.ndim) == 2:
        var rows = Python.list()
        var r = Int(py=knots.shape[0])
        var c = Int(py=knots.shape[1])
        if r * c == 0:
            for _ in range(r):  # driver-loop: over the user knots rows
                _ = py_call(rows.append, Python.list())
            return rows
        var flat = _input(knots, 2, False, context)
        var source = _ptr(flat)
        _ = flat  # keep the Python object alive through the native call above
        for i in range(r):  # driver-loop: over the user knots rows
            var row = Python.list()
            for j in range(c):  # driver-loop: over one user knots row
                _ = py_call(row.append, PythonObject(Float64(source[i * c + j])))
                _ = flat  # keep the Python object alive through the native call above
            _ = py_call(rows.append, row)
        return rows
    var outer = _user_values(knots, context)
    var rows = Python.list()
    for i in range(len(outer)):  # driver-loop: over the user knots rows
        _ = py_call(rows.append, _user_values(outer[i], context))
    return rows
