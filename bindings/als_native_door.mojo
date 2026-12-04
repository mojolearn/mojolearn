# SPDX-License-Identifier: Apache-2.0
# The native owner of python/mojolearn/_expansion_decomp.py's
# AlternatingLeastSquares: fit, recommend and similar_items are each one call
# into als_c. The owner runs the steps the Python shell ran (the confidence
# scale, the Philox factor draws, the one `x_decomp_als_fit` sweep call, the
# score row and the top-N order of `_topn`) through
# bindings/decomp_kit_native.mojo: the same x_decomp entries with the same
# words in the same order, so the bits are unchanged.
#
# Typed core (lane typed-core-L3, 2026-12-04; docs/plans/TYPED_CORE.md): UNPACK reads typed words through the held
# keys (bindings/als_keys_unpack.mojo, from tools/keys_tables/als.keys) and the operation code; every decision
# (the cg_steps and N refusals, the row checks, the skip row of recommend) is a RUN function in
# bindings/als_run.mojo; the error classes are the one ladder (bindings/py_error_raise.mojo).
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from bindings.decomp_scalar_compare_unpack import decomp_equal_admitted
from std.python._cpython import PyObjectPtr
from std.memory import unsafe_memcpy
from bindings.py_balanced import py_call, py_type, py_get, py_item, py_fields, py_setitem, py_contains, _is_exact_dict
from bindings.py_keys import py_op_code
from bindings.py_c_entry import c_entry_args
from bindings.py_error_raise import (
    native_error_raise, ERR_PENDING, ERR_TYPE, ERR_NOT_IMPLEMENTED, ERR_ATTRIBUTE, ERR_IMPORT, ERR_RUNTIME,
)
from bindings.als_keys_unpack import (
    als_keys, AlsKeys, ALS_OPN_FIT, ALS_OPN_RECOMMEND, ALS_OPN_SIMILAR_ITEMS, ALS_OPN_VENDOR_USED,
    ALS_OPN_NUMERIC_MODE_USED,
)
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.classical_arrays_door import classical_address, classical_wrap_array
from bindings.decomp_public_lifecycle_unpack import decomp_public_begin
from bindings.decomp_public_lifecycle_pack import decomp_public_finish
from x_decomp.decomp_public_lifecycle_run import decomp_public_method
from bindings.public_lifecycle_owner_door import lifecycle_end
from bindings.decomp_kit_native_door import (
    DecompF32, DecompDoor, decomp_float, decomp_int, decomp_seed, decomp_seed_word, decomp_mode, decomp_entries_routed,
    decomp_input, decomp_resident_drop, decomp_kit_unpack, decomp_kit_publish, decomp_kit_out_shape,
    decomp_door_borrow, decomp_door_input, decomp_door_resident_hit, decomp_door_resident_input,
    decomp_door_resident_derived, decomp_door_resident_keep, decomp_kit_device_operation, decomp_kit_numeric_mode_used,
)
from bindings.decomp_kit_run import DKit
from bindings.als_run import (
    AlsFitWords, AlsTop, als_fit_run, als_recommend_run, als_unit_run, als_similar_run, als_fit_check_cg,
    als_count_refused, als_row_check, als_recommend_skip_row,
)
from core.fit_loop_clock import FitLoop
from core.decomp_native_impl import decomp_f32_to_i32
from std.python._cpython import GILReleased
from bindings.py_lists import py_list_f64


#: The resident record name of the unit-normalised item factors (N325).
comptime _ALS_UNIT = "item_factors.unit"
comptime _KEYS = UnsafePointer[AlsKeys, MutUntrackedOrigin]
#: The classes this door's errors raise (its ladder before the conversion: these, else ValueError).
comptime _ALS_ERRORS = ERR_PENDING | ERR_TYPE | ERR_NOT_IMPLEMENTED | ERR_ATTRIBUTE | ERR_IMPORT | ERR_RUNTIME


def _fitted(mut door: DecompDoor, mut kit: DKit, source: PythonObject, name: String,
            context: PythonObject) raises -> Int:
    # UNPACK a fitted factor matrix (row N325): on a query its device copy is
    # kept across calls in the model's record (decomp_door_resident_input),
    # so recommend / similar_items do not upload the whole factors per call;
    # a frozen hit skips the re-admission. Same words, same routes (added as
    # a host matrix, as a borrowed input), so no bit change. Any other
    # storage (a caller-assigned ndarray) is admitted and uploaded per call.
    var hit = decomp_door_resident_hit(door, kit, source, name)
    if hit >= 0:
        return hit
    var array = decomp_input(source, name, context)
    var rows = Int(py=array.shape[0])
    var cols = Int(py=array.shape[1])
    var held = decomp_door_resident_input(door, kit, source, name, array, Int(py=classical_address(array)), array,
                                          rows, cols)
    if held >= 0:
        return held
    return decomp_door_borrow(door, kit, array, rows, cols)


def _typed(n: Int, typestr: String, code: String, item: Int, context: PythonObject, nk: _KEYS) raises -> PythonObject:
    var output = py_item(context, nk[].k_output_context)
    var store = py_call(py_item(output, nk[].k_array_type), PythonObject(code),
                        py_call(py_item(output, nk[].k_native_bytes_type), n * item))
    return classical_wrap_array(store, Python.tuple(n), typestr, "C", output)


def als_fit(model: PythonObject, args: PythonObject, context: PythonObject, nk: _KEYS) raises -> PythonObject:
    var fields = py_fields(model)
    # New factors replace the old: their device copies go now (N325).
    decomp_resident_drop(model)
    var mode = decomp_mode(py_item(fields, nk[].k_numeric_mode), context)
    py_setitem(fields, nk[].k_numeric_mode_, mode)
    # UNPACK: the image, user_items and every option, once. The entries are
    # the ESTIMATOR'S: the x_decomp image of its device, held by its route
    # (bindings/decomp_kit_native_door.mojo `decomp_entries_routed`); a hit
    # reads no mode word, no table and no device.
    var entries = decomp_entries_routed(model, fields, mode, context)
    var door = DecompDoor(entries, py_item(context, nk[].k_output_context))
    var kit = decomp_kit_unpack(entries)
    try:
        var r = decomp_door_input(door, kit, args[0], "user_items", context)
        # The unit verdict is Python's `alpha == 1.0` on the caller's value (PyObject_RichCompareBool, the truth of
        # what operator.eq answered before), and `float(alpha)` is read only off the
        # unit path: exactly the old door (an alpha whose float() raises or warns is never converted when it equals
        # 1.0; tc-audit-L3 restored this after the typed-core lane had made float(alpha) unconditional).
        var alpha = py_item(fields, nk[].k_alpha)
        var unit = decomp_equal_admitted(alpha, PythonObject(1.0))
        var scale = 1.0
        if not unit:
            scale = decomp_float(alpha)
        var seed = decomp_seed_word(decomp_seed(py_item(fields, nk[].k_random_state)))
        var f = decomp_int(py_item(fields, nk[].k_factors))
        var use_cg = Bool(py=py_item(fields, nk[].k_use_cg))
        var cg_steps = decomp_int(py_item(fields, nk[].k_cg_steps))
        als_fit_check_cg(use_cg, cg_steps)
        var words = AlsFitWords(unit, scale, seed, f, use_cg, cg_steps, decomp_int(py_item(fields, nk[].k_iterations)),
                                Bool(py=py_item(fields, nk[].k_calculate_training_loss)),
                                decomp_float(py_item(fields, nk[].k_regularization)))
        # RUN: the draws and the one sweep call, the GIL released.
        var losses = List[Float64]()
        var loop = FitLoop.empty()
        var user_m = -1
        var item_m = -1
        var py = Python()
        with GILReleased(py):
            var factors = als_fit_run(kit, r, words, losses, loop)
            user_m = factors[0]
            item_m = factors[1]
        # PACK: the losses as one list, the factors as fresh Arrays, published once.
        if words.loss:
            py_setitem(fields, nk[].k_training_loss_, py_list_f64(losses))
        var users = decomp_kit_publish(door, kit, user_m)
        var items = decomp_kit_publish(door, kit, item_m)
        py_setitem(fields, nk[].k_user_factors, users)
        py_setitem(fields, nk[].k_item_factors, items)
        py_setitem(fields, nk[].k_user_factors_, users)
        py_setitem(fields, nk[].k_item_factors_, items)
        # `fit_loop_`: (sweeps, the sweep loop's milliseconds), Mojo values packed once per fit
        py_setitem(fields, nk[].k_fit_loop_, Python.tuple(PythonObject(loop.iterations), PythonObject(loop.milliseconds())))
        return model
    finally:
        kit.close()
        door.keep_alive()  # the borrowed owners outlive every RUN read


def _topn_pack(mut door: DecompDoor, mut kit: DKit, top: AlsTop, context: PythonObject, nk: _KEYS) raises -> PythonObject:
    # PACK `_topn`: (ids int32, scores float32).
    var c = top.count
    if top.ids >= 0:
        var labels = _typed(c, "<i4", "i", 4, context, nk)
        decomp_f32_to_i32(kit.ptr(top.ids), MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(py=labels._addr)), c)
        _ = labels  # keep the Python object alive through the native call above
        return Python.tuple(labels, decomp_kit_out_shape(door, kit, top.values, Python.tuple(c)))
    var labels = _typed(c, "<i4", "i", 4, context, nk)
    var scores = _typed(c, "<f4", "f", 4, context, nk)
    if c:
        unsafe_memcpy(dest=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(py=labels._addr)),
               src=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=kit.iaddr(top.order)), count=c)
        _ = labels  # keep the Python object alive through the native call above
        unsafe_memcpy(dest=DecompF32(unsafe_from_address=Int(py=scores._addr)), src=kit.ptr(top.values), count=c)
        _ = scores  # keep the Python object alive through the native call above
    return Python.tuple(labels, scores)


def als_query(model: PythonObject, op: Int, args: PythonObject, context: PythonObject, nk: _KEYS) raises -> PythonObject:
    var fields = py_fields(model)
    if not py_contains(fields, nk[].k_user_factors):
        raise Error("RuntimeError: AlternatingLeastSquares is not fitted; call fit first")
    var entries = decomp_entries_routed(model, fields, py_get(fields, nk[].k_numeric_mode_), context)
    var door = DecompDoor(entries, py_item(context, nk[].k_output_context))
    # The fitted model of this query: its factors stay on the device (N325).
    door.owner = model
    var kit = decomp_kit_unpack(entries)
    try:
        var py = Python()
        if op == ALS_OPN_RECOMMEND:
            # args: (userid, user_items, N, filter_already_liked_items)
            var users = _fitted(door, kit, py_item(fields, nk[].k_user_factors), "user_factors", context)
            var items = _fitted(door, kit, py_item(fields, nk[].k_item_factors), "item_factors", context)
            var userid = decomp_int(args[0])
            als_row_check(kit, users, userid)
            var count = decomp_int(args[2])
            if als_count_refused(count):
                raise Error("recommend: N must be non-negative, got " + String(py=py_call(builtin_types()[].t_str, args[2])))
            var r = -1
            var skip_row = 0
            if Bool(py=args[3]) and args[1] is not None:
                r = decomp_door_input(door, kit, args[1], "user_items", context)
                skip_row = als_recommend_skip_row(kit, r, items, userid)
            var top = AlsTop(0, -1, -1, -1)
            with GILReleased(py):
                top = als_recommend_run(kit, users, items, userid, count, r, skip_row)
            return _topn_pack(door, kit, top, context, nk)
        if op == ALS_OPN_SIMILAR_ITEMS:
            # args: (itemid, N)
            var source = py_item(fields, nk[].k_item_factors)
            # The unit-normalised item factors depend on item_factors alone:
            # computed by the first similar_items of a fitted state and kept on
            # the device for the next (decomp_door_resident_keep), the same
            # words the same steps would compute again (N325).
            var unit = decomp_door_resident_derived(door, kit, source, _ALS_UNIT)
            var y = -1
            if unit < 0:
                y = _fitted(door, kit, source, "item_factors", context)
            var itemid = decomp_int(args[0])
            als_row_check(kit, unit if unit >= 0 else y, itemid)
            var count = decomp_int(args[1])
            if als_count_refused(count):
                raise Error("similar_items: N must be non-negative, got " + String(py=py_call(builtin_types()[].t_str, args[1])))
            var computed = unit < 0
            var top = AlsTop(0, -1, -1, -1)
            with GILReleased(py):
                if computed:
                    unit = als_unit_run(kit, y)
                top = als_similar_run(kit, unit, itemid, count)
            if computed:
                _ = decomp_door_resident_keep(door, kit, source, _ALS_UNIT, unit)
            return _topn_pack(door, kit, top, context, nk)
        raise Error("unknown native AlternatingLeastSquares operation")
    finally:
        kit.close()
        door.keep_alive()  # the borrowed owners outlive every RUN read


def als_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    try:
        var call = c_entry_args(args_ptr, 4,
                                "TypeError: als_native_call requires model, operation, arguments and connected context")
        var bt = builtin_types()
        # `call` is this entry's own argument tuple, an exact tuple, so its type is the `tuple` the old check read
        # from builtins; the context is an exact dict as before.
        if py_type(call[1]) is not bt[].t_str or py_type(call[2]) is not py_type(call) or not _is_exact_dict(call[3]):
            raise Error("TypeError: native AlternatingLeastSquares requires an operation, an argument tuple and its context")
        var context = call[3]
        classical_connect_numpy(context)
        var nk = als_keys()
        var op = py_op_code(nk[].ops, call[1])
        var model = call[0]
        var args = call[2]
        if op == ALS_OPN_VENDOR_USED:
            # Metadata, no input: the vendor of the image the estimator's
            # route names (`cpu` for a device="cpu" estimator), as PLS.
            return decomp_kit_device_operation(model, False, args, context).steal_data()
        # user_items is the estimator's own interaction matrix (dense or
        # sparse), not a feature table: no X refusals or width checks
        var method = decomp_public_method(String(py=call[1]))
        var depth = decomp_public_begin(model, method, args, False, True, context)
        var result = PythonObject(None)
        try:
            if op == ALS_OPN_FIT:
                result = als_fit(model, args, context, nk)
            elif op == ALS_OPN_NUMERIC_MODE_USED:
                # lane mode-readback-2: the tier of the x_decomp image the
                # route names, as vendor_used reads it (method "" above: no
                # lifecycle step). One integer compare per query, in no loop.
                result = decomp_kit_numeric_mode_used(model, context)
            else:
                result = als_query(model, op, args, context, nk)
        finally:
            lifecycle_end(model, method, depth)
        result = decomp_public_finish(model, method, args, result, "", context)
        return result.steal_data()
    except error:
        return native_error_raise(error, _ALS_ERRORS)
