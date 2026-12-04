# SPDX-License-Identifier: Apache-2.0
# The native owner of python/mojolearn/_expansion_decomp.py's MinCovDet and
# EllipticEnvelope: fit, score, mahalanobis, get_precision, score_samples,
# decision_function, predict and fit_predict are each one call into mcd_c.
# The owner runs the steps the Python shells ran (fast_mcd's one-feature
# shortcut or the one `x_decomp_mcd` call, correct_covariance,
# reweight_covariance, `_pinvh`, `_mahal`, `_slogdet`, the offset's order
# statistics) through bindings/decomp_kit_native.mojo: the same x_decomp
# entries with the same words in the same order, so the bits are unchanged.
# fit_predict labels the X the fit converted and uploaded (one of each).
#
# The fitted location and precision are read back from `location_` and the
# private `_precision` (kept also when store_precision=False, for
# get_precision), the values the Python shell held as device matrices.
from std.python import Python, PythonObject
from bindings.py_c_entry import c_entry_args
from bindings.native_loaded_module_door import native_loaded_module
from std.python._cpython import PyObjectPtr
from std.python.bindings import ExceptionType, raise_python_exception
from bindings.py_error_raise import (
    native_error_raise, ERR_PENDING, ERR_TYPE, ERR_NOT_IMPLEMENTED, ERR_ATTRIBUTE, ERR_IMPORT, ERR_RUNTIME,
)
from bindings.native_error_class import error_without_class
from bindings.py_balanced import py_call, py_type, py_get, py_fields, py_setitem, py_contains
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.classical_labels_door import classical_accuracy_routed, labels_shape_of
from bindings.labels_descriptor_boundary_door import labels_scope
from bindings.admitted_input_unpack import classical_view
from bindings.classical_arrays_door import classical_address, classical_wrap_array
from bindings.admitted_input_unpack import admit_x
from bindings.decomp_public_lifecycle_unpack import decomp_public_begin
from bindings.decomp_public_lifecycle_pack import decomp_public_finish
from x_decomp.decomp_public_lifecycle_run import decomp_public_method
from bindings.public_lifecycle_owner_door import lifecycle_end
from bindings.decomp_kit_native_door import (
    DecompDoor, decomp_float, decomp_int, decomp_seed, decomp_seed_word, decomp_mode, decomp_entries, decomp_entries_routed, decomp_kit_device_operation, decomp_kit_numeric_mode_used, decomp_is_a,
    decomp_kit_unpack, decomp_kit_publish, decomp_kit_out_shape, decomp_door_borrow, decomp_door_input,
    decomp_door_resident_hit, decomp_door_resident_input,
)
from bindings.decomp_kit_run import DKit, DK_SCALE, DK_ADDS
from bindings.mcd_run import (
    McdFit, mcd_fit_run, mcd_labels_run, mcd_score_run, mcd_mahal, mcd_check_samples, mcd_support_size,
    mcd_check_contamination, mcd_labels_i32, MCD_FRACTION_NONE, MCD_FRACTION_FLOAT, MCD_FRACTION_OTHER,
)
from bindings.py_scalars import builtin_types
from std.python._cpython import GILReleased
from std.memory import unsafe_memcpy
from bindings.mcd_keys_unpack import (
    mcd_keys,
    MCD_OPN_FIT,
    MCD_OPN_FIT_PREDICT,
    MCD_OPN_GET_PRECISION,
    MCD_OPN_SCORE,
    MCD_OPN_MAHALANOBIS,
    MCD_OPN_SCORE_SAMPLES,
    MCD_OPN_DECISION_FUNCTION,
    MCD_OPN_PREDICT,
    MCD_OPN_ELLIPTIC_SCORE,
    MCD_OPN_DEVICE_SET,
    MCD_OPN_VENDOR_USED, MCD_OPN_NUMERIC_MODE_USED,
)
from bindings.py_keys import py_op_code
from bindings.py_balanced import py_item

#: The classes this door's errors raise (its ladder before typed-core-L6: these, ZeroDivisionError, else ValueError).
comptime _MCD_ERRORS = ERR_PENDING | ERR_TYPE | ERR_NOT_IMPLEMENTED | ERR_ATTRIBUTE | ERR_IMPORT | ERR_RUNTIME


def _name(model: PythonObject) raises -> String:
    return String(py=py_type(model).__name__)


def _fitted(mut door: DecompDoor, mut kit: DKit, fields: PythonObject, name: String, rows: Int, rank: Int,
            context: PythonObject) raises -> Int:
    # UNPACK a fitted float32 Array (location_ (p,) as 1 x p, _precision p x p). `rank` is the field's own rank (1
    # for location_, 2 for _precision), never derived from `rows`: with one feature _precision is (1, 1), and
    # `1 if rows == 1 else 2` asked it to be 1-D, so every MinCovDet / EllipticEnvelope query of a one-column fit
    # refused ("_precision must be 1-D, got 2-D shape (1, 1)"; lane edge-hunt-classical).
    var hit = decomp_door_resident_hit(door, kit, fields[name], name)  # frozen and resident: no re-admission
    if hit >= 0:
        return hit
    var array = admit_x(fields[name], rank, name, context)
    var size = Int(py=array.size)
    # On a query its device copy is kept across calls (the model's record).
    var held = decomp_door_resident_input(door, kit, fields[name], name, array, Int(py=classical_address(array)),
                                          array, rows, size // rows)
    if held >= 0:
        return held
    return decomp_door_borrow(door, kit, array, rows, size // rows)


def _typed(n: Int, typestr: String, code: String, item: Int, context: PythonObject) raises -> PythonObject:
    var nk = mcd_keys()
    # A zero-filled (n,) Array of a fixed small dtype.
    var output = py_item(context, nk[].k_output_context)
    var store = py_call(py_item(output, nk[].k_array_type), PythonObject(code), py_call(py_item(output, nk[].k_native_bytes_type), n * item))
    return classical_wrap_array(store, Python.tuple(n), typestr, "C", output)


def _support_pack(support: List[UInt8], n: Int, context: PythonObject) raises -> PythonObject:
    # PACK: the support words as the public '<u1' (n,) Array.
    var out = _typed(n, "<u1", "B", 1, context)
    if n:
        unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(py=out._addr)),
                      src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(support.unsafe_ptr())), count=n)
        _ = out  # keep the Python object alive through the copy above
    return out


def _labels_pack(mut kit: DKit, chosen: Int, rows: Int, context: PythonObject) raises -> PythonObject:
    # PACK EllipticEnvelope.predict: the +1 / -1 float32 matrix as int32 labels.
    var labels = _typed(rows, "<i4", "i", 4, context)
    # RUN: the exact +1 / -1 cast (mcd_labels_i32); PACK only owns the Array it lands in.
    mcd_labels_i32(kit, chosen, MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(py=labels._addr)), rows)
    _ = labels  # keep the Python object alive through the native call above
    return labels


def _check_fitted(model: PythonObject, fields: PythonObject) raises:
    var nk = mcd_keys()
    if not py_contains(fields, nk[].k__precision):
        raise Error("RuntimeError: " + _name(model) + " is not fitted; call fit first")


def mcd_fit(model: PythonObject, args: PythonObject, envelope: Bool, predict: Bool,
            context: PythonObject) raises -> PythonObject:
    var nk = mcd_keys()
    # `MinCovDet.fit` (and fit_predict): one UNPACK, one RUN, one PACK.
    var bt = builtin_types()
    var fields = py_fields(model)
    var mode = decomp_mode(py_item(fields, nk[].k_numeric_mode), context)
    py_setitem(fields, nk[].k_numeric_mode_, mode)
    var entries = decomp_entries_routed(model, fields, mode, context)
    var door = DecompDoor(entries, py_item(context, nk[].k_output_context))
    var kit = decomp_kit_unpack(entries)
    try:
        # UNPACK: X, the seed, h and the options.
        var x = decomp_door_input(door, kit, args[0], "X", context)
        var n = kit.nrows(x)
        var p = kit.ncols(x)
        mcd_check_samples(n, p)  # RUN: the sample-count refusal
        var seed = decomp_seed(py_item(fields, nk[].k_random_state))
        py_setitem(fields, nk[].k__seed, seed)
        py_setitem(fields, nk[].k__draws, PythonObject(0))
        # UNPACK support_fraction as a typed word; RUN decides h (`mcd_support_size`). Python's own
        # `int(fraction * n)` stays only where RUN cannot give its answer (another object type, a non-finite product).
        var fraction = py_item(fields, nk[].k_support_fraction)
        var kind = MCD_FRACTION_NONE
        var fraction_word = Float64(0.0)
        if fraction is not None:
            kind = MCD_FRACTION_OTHER
            if py_type(fraction) is bt[].t_float:
                kind = MCD_FRACTION_FLOAT
                fraction_word = Float64(py=fraction)
        var h = mcd_support_size(n, p, kind, fraction_word)
        if h < 0:
            h = decomp_int(fraction * PythonObject(n))
        var seed_word = decomp_seed_word(seed)
        var assume_centered = Bool(py=py_item(fields, nk[].k_assume_centered))
        var contamination = decomp_float(py_item(fields, nk[].k_contamination)) if envelope else 0.0
        # RUN: fast_mcd, the corrections, the precision, the distances (and
        # fit_predict's labels over the fit's own distances: predict(X) on the
        # X the fit converted computes exactly these mahalanobis words again).
        var fit = McdFit()
        var chosen = -1
        var py = Python()
        with GILReleased(py):
            fit = mcd_fit_run(kit, x, h, seed_word, assume_centered, envelope, contamination)
            if predict:
                chosen = mcd_labels_run(kit, fit.dist, fit.offset)
        # PACK: the fitted fields, once.
        py_setitem(fields, nk[].k_raw_location_, decomp_kit_out_shape(door, kit, fit.raw_loc, Python.tuple(p)))
        py_setitem(fields, nk[].k_raw_covariance_, decomp_kit_publish(door, kit, fit.raw_cov))
        py_setitem(fields, nk[].k_raw_support_, _support_pack(fit.raw_support, n, context))
        py_setitem(fields, nk[].k_location_, decomp_kit_out_shape(door, kit, fit.loc, Python.tuple(p)))
        py_setitem(fields, nk[].k_covariance_, decomp_kit_publish(door, kit, fit.cov))
        var stored = decomp_kit_publish(door, kit, fit.precision)
        py_setitem(fields, nk[].k__precision, stored)
        py_setitem(fields, nk[].k_precision_, stored if Bool(py=py_item(fields, nk[].k_store_precision)) else PythonObject(None))
        py_setitem(fields, nk[].k_support_, _support_pack(fit.support, n, context))
        py_setitem(fields, nk[].k_dist_, decomp_kit_out_shape(door, kit, fit.dist, Python.tuple(n)))
        py_setitem(fields, nk[].k_n_features_in_, PythonObject(p))
        if envelope:
            py_setitem(fields, nk[].k_offset_, PythonObject(fit.offset))
        if not predict:
            return model
        return _labels_pack(kit, chosen, n, context)
    finally:
        kit.close()
        door.keep_alive()  # the borrowed owners outlive every RUN read


def mcd_operation(model: PythonObject, operation: Int, args: PythonObject, envelope: Bool,
                  context: PythonObject) raises -> PythonObject:
    var nk = mcd_keys()
    # `envelope`: the model is an EllipticEnvelope, resolved once in mcd_c
    # and passed down (N345; it was asked twice per call).
    var fields = py_fields(model)
    if operation == MCD_OPN_FIT or operation == MCD_OPN_FIT_PREDICT:
        if envelope:
            # RUN checks an exact float's range (mcd_check_contamination); any other object keeps Python's own
            # `0 < c <= 0.5` (an int, a NumPy scalar or a Decimal compares as it did).
            var c = py_item(fields, nk[].k_contamination)
            if py_type(c) is builtin_types()[].t_float:
                mcd_check_contamination(Float64(py=c))
            else:
                var op = native_loaded_module("operator")
                if not (Bool(py=py_call(op.lt, PythonObject(0), c)) and Bool(py=py_call(op.le, c, PythonObject(0.5)))):
                    raise Error("contamination must be in (0, 0.5]")
        return mcd_fit(model, args, envelope, operation == MCD_OPN_FIT_PREDICT, context)
    _check_fitted(model, fields)
    var entries = decomp_entries_routed(model, fields, py_get(fields, nk[].k_numeric_mode_), context)
    var door = DecompDoor(entries, py_item(context, nk[].k_output_context))
    var kit = decomp_kit_unpack(entries)
    try:
        if operation == MCD_OPN_GET_PRECISION:
            var p = Int(py=py_item(fields, nk[].k__precision).shape[0])
            return decomp_kit_publish(door, kit, _fitted(door, kit, fields, "_precision", p, 2, context))
        # A query: the fitted location and precision stay on the device across calls.
        door.owner = model
        # UNPACK: X, then the fitted location and precision (and offset_).
        var x = decomp_door_input(door, kit, args[0], "X", context)
        var p = kit.ncols(x)
        var loc = _fitted(door, kit, fields, "location_", 1, 1, context)
        var precision = _fitted(door, kit, fields, "_precision", p, 2, context)
        var py = Python()
        if operation == MCD_OPN_SCORE:
            var value = Float64(0.0)
            with GILReleased(py):
                value = mcd_score_run(kit, x, loc, precision)
            return PythonObject(value)
        if operation == MCD_OPN_MAHALANOBIS or operation == MCD_OPN_SCORE_SAMPLES:
            var out = -1
            with GILReleased(py):
                out = mcd_mahal(kit, x, loc, precision)
                if operation == MCD_OPN_SCORE_SAMPLES:
                    out = kit.ew(DK_SCALE, out, scalar=-1.0)
            return decomp_kit_out_shape(door, kit, out, Python.tuple(kit.nrows(out)))
        if operation == MCD_OPN_DECISION_FUNCTION or operation == MCD_OPN_PREDICT:
            var offset = Float64(py=py_item(fields, nk[].k_offset_))
            var out = -1
            var rows = 0
            with GILReleased(py):
                var d = mcd_mahal(kit, x, loc, precision)
                rows = kit.nrows(d)
                if operation == MCD_OPN_PREDICT:
                    out = mcd_labels_run(kit, d, offset)
                else:
                    var negated = kit.ew(DK_SCALE, d, scalar=-1.0)
                    out = kit.ew(DK_ADDS, negated, scalar=-offset)
            if operation == MCD_OPN_PREDICT:
                return _labels_pack(kit, out, rows, context)
            return decomp_kit_out_shape(door, kit, out, Python.tuple(rows))
        raise Error("unknown native MinCovDet operation")
    finally:
        kit.close()
        door.keep_alive()  # the borrowed owners outlive every RUN read


def elliptic_score(model: PythonObject, args: PythonObject, envelope: Bool, context: PythonObject) raises -> PythonObject:
    """EllipticEnvelope.score: the native predict, then the (weighted) match
    fraction of the x_metrics accuracy program in the fitted mode, the
    prediction handed straight to it (`accuracy_fraction`)."""
    var nk = mcd_keys()
    var prediction = mcd_operation(model, MCD_OPN_PREDICT, Python.tuple(args[0]), envelope, context)
    var n = labels_shape_of(prediction, context)[0]
    var y = args[1]
    var sample_weight = args[2]
    # `len(y)`: the row count from the shape (an Array's slots, a buffer's
    # shape, a list's length).
    var y_shape = labels_shape_of(y, context)
    if len(y_shape) == 0 or y_shape[0] != n:
        raise Error("y and X have different numbers of rows")
    if sample_weight is not None:
        var view = classical_view(sample_weight, context, "sample_weight")
        if Int(py=view.ndim) != 1:
            raise Error("mojolearn: sample_weight must be 1-D, got " + String(Int(py=view.ndim)) + "-D")
        if Int(py=view.shape[0]) != n:
            raise Error("sample_weight and X have different numbers of rows")
    # The accuracy step runs on the estimator's device: the entries its route
    # names (the predict above resolved them; this is a route hit) hold the
    # CPU metrics image when they are the CPU image beside a device set
    # (python/mojolearn/_native_decomp_kit_bridge.py `x_metrics_entries`);
    # the device image's entries hold none and the process's metrics image of
    # the fitted mode runs. No device read, no vendor compare.
    var fields = py_fields(model)
    var mode = py_item(fields, nk[].k_numeric_mode_)
    var metrics = py_get(decomp_entries_routed(model, fields, mode, context), "x_metrics_entries")
    if metrics is not None and py_type(metrics) is py_type(PythonObject("")):
        raise Error(String(py=metrics))
    try:
        # The label steps (encode, union, codes) on the estimator's device too:
        # the CPU label scope of a device="cpu" estimator beside a GPU set,
        # `context` otherwise (labels_scope: one route read, a hit here).
        return PythonObject(classical_accuracy_routed(y, prediction, sample_weight, mode, metrics,
                                                      labels_scope(model, context)))
    except error:
        if String(error).startswith("ZeroDivisionError"):
            raise Error("ZeroDivisionError: Weights sum to zero, can't be normalized")
        raise error^


def mcd_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    try:
        var call = c_entry_args(args_ptr, 4, "TypeError: mcd_native_call requires model, operation, arguments and connected context")
        var b = native_loaded_module("builtins")
        if py_type(call[1]) is not b.str or py_type(call[2]) is not b.tuple or py_type(call[3]) is not b.dict:
            raise Error("TypeError: native MinCovDet requires an operation, an argument tuple and its context")
        var context = call[3]
        classical_connect_numpy(context)
        var model = call[0]
        var nk = mcd_keys()
        var operation = py_op_code(nk[].ops, call[1])
        var args = call[2]
        var kind = String("")
        var envelope = decomp_is_a(model, py_item(context, nk[].k_elliptic_envelope_class))
        if envelope:
            kind = "outlier_detector"  # float64 scores for callers outside the package
        # The public method's name comes from the decomposition table, which
        # still reads the name (the decomp family's own conversion owns it).
        var method = decomp_public_method(String(py=call[1]))
        var depth = decomp_public_begin(model, method, args, True, True, context)
        var result = PythonObject(None)
        try:
            if operation >= MCD_OPN_DEVICE_SET:
                # device_set, vendor_used and (lane mode-readback-2)
                # numeric_mode_used are the three highest codes: one compare
                # for every other operation (it was two).
                if operation == MCD_OPN_NUMERIC_MODE_USED:
                    result = decomp_kit_numeric_mode_used(model, context)
                else:
                    result = decomp_kit_device_operation(model, operation == MCD_OPN_DEVICE_SET, args, context)
            elif operation == MCD_OPN_ELLIPTIC_SCORE:
                result = elliptic_score(model, args, envelope, context)
            else:
                result = mcd_operation(model, operation, args, envelope, context)
        finally:
            lifecycle_end(model, method, depth)
        result = decomp_public_finish(model, method, args, result, kind, context)
        return result.steal_data()
    except error:
        # The one ladder (bindings/py_error_raise.mojo) with this door's classes; ZeroDivisionError (elliptic_score's
        # weights) is this family's own class, tested first as before (prefixes are disjoint).
        if String(error).startswith("ZeroDivisionError:"):
            return raise_python_exception(error_without_class(error, "ZeroDivisionError"), ExceptionType("PyExc_ZeroDivisionError"))
        return native_error_raise(error, _MCD_ERRORS)
