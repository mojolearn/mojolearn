# SPDX-License-Identifier: Apache-2.0
# The native owner of bindings/mojolearn/_expansion_decomp.py's dense linear
# algebra functions: randomized_svd, solve, lstsq, lu_factor and lu_solve are
# each one call into linalg_decomp_c. randomized_svd is one compiled driver
# (x_decomp/randomized_svd_owner.mojo); the others run the steps the Python
# functions ran (solve's gesv entry or
# lu_factor + lu_solve with their resident, refinement and host routes)
# through bindings/decomp_kit_native.mojo: the same x_decomp entries with the
# same words in the same order, so the bits are unchanged.
# The PACK half of the former `bindings/linalg_decomp_native.mojo` (fence-flip-2 split, 2026-11-12);
# the UNPACK half is `bindings/linalg_decomp_native_unpack.mojo`.
from std.python import Python, PythonObject
from bindings.native_loaded_module_door import native_loaded_module
from std.python._cpython import PyObjectPtr
from std.memory import unsafe_memcpy
from bindings.py_balanced import py_call, py_type, py_get, py_setitem, py_setattr, py_contains, _is_exact_dict
from bindings.py_scalars import builtin_types
from bindings.py_c_entry import c_entry_args
from bindings.py_error_raise import (
    native_error_raise, ERR_PENDING, ERR_TYPE, ERR_NOT_IMPLEMENTED, ERR_ATTRIBUTE, ERR_IMPORT, ERR_RUNTIME,
)
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.classical_arrays_door import classical_address, classical_wrap_array, classical_typed
from bindings.native_array_storage_door import native_array_unfilled
from bindings.admitted_input_unpack import admit_x
from bindings.host_sparse_native_door import host_sparse_format
from bindings.classical_validate_unpack import classical_view
from core.decomp_native_impl import decomp_piv_valid
from bindings.decomp_kit_native_door import (
    DecompDoor, DecompF32, decomp_int, decomp_float, decomp_seed, decomp_seed_word, decomp_mode, decomp_entries,
    decomp_input, decomp_freeze_array, decomp_kit_unpack, decomp_kit_publish, decomp_kit_out_shape,
    decomp_door_borrow, decomp_door_input,
)
from core.decomp_kit_run import DKit, DK_HAS_S_FLAGS, DK_HAS_QFIX_FLAGS, DK_HAS_IDN_FLAGS
from core.linalg_decomp_run import (
    LstsqOut, ld_rsvd_run, ld_gesv_run, ld_dev_lu_factor_run, ld_device_buffers, ld_resident_solve_run,
    ld_lu_solve_run, ld_lstsq_run,
)
from std.python._cpython import GILReleased
# THE DEVICE-WORK LOCK (audit-device-lock; core/device_work_lock.mojo): door-level, inside every GIL release here
from bindings.py_device_work_released import DeviceWorkReleased


# TOMBSTONE: randomized_svd's per-step DecompKit sequence (`_rsvd_direct_input`, `_rsvd_core`, `_flip_u` in the process-default kit; about 40 py_calls into x_decomp per call) and `_same_mode` deleted 2026-11-08 by lane a3-admit-decomp-prep-metrics; code recoverable at f7d10d2b09.
# Restore: experiments/removed/A3_ADMISSION_HELPERS.patch. Now one driver,
# x_decomp/randomized_svd_owner.mojo (`x_decomp_randomized_svd`).


from bindings.linalg_decomp_native_unpack import (
    _decomp_module,
    _f32_input,
    _is_vector,
    _matrix,
    _pivots,
    _pivots_i32,
    _rhs,
    _singular_warning,
    ld_device,
    ld_entries,
)
from core.function_device import FunctionDevice, function_device_default
from bindings.linalg_keys_unpack import (
    linalg_keys, LINALG_OPN_RANDOMIZED_SVD, LINALG_OPN_SOLVE, LINALG_OPN_LSTSQ, LINALG_OPN_LU_FACTOR,
    LINALG_OPN_LU_SOLVE,
)
from bindings.py_keys import py_op_code
from bindings.py_balanced import py_item
from bindings.linalg_dev_arrays_unpack import lin_train_device, lin_is_device_array
from bindings.linalg_decomp_dev_door import (
    solve_dev_call, lstsq_dev_call, randomized_svd_dev_call, rsvd_params, lu_factor_dev_call, lu_solve_dev_call,
    lu_pair_items, lu_pair_on_device, _device_buffer, _lu_pair,
)


def randomized_svd_call(args: PythonObject, device: FunctionDevice, context: PythonObject) raises -> PythonObject:
    var nk = linalg_keys()
    # args: (M, n_components, n_oversamples, n_iter, power_iteration_normalizer,
    # transpose, flip_sign, random_state, numeric_mode)
    # ONE compiled call (x_decomp/randomized_svd_owner.mojo): the sketch, the
    # power iterations, the small SVD and svd_flip run in the selected
    # mode's binding on resident matrices; M is admitted once here (the one
    # admission path: borrowed when C float32, else one parallel cast) and
    # uploaded once by the driver.
    var entries = ld_entries(device, args[8], context)
    # RSVD_FAST_DEVSCAN (x_decomp/s_linalg_fast.mojo, `x_decomp_s_flags` bit
    # 1; the FAST + Apple default, rab15: istella 490.1 -> 435.1 ms; deleted
    # 2026-11-08 by lane a3, restored 2026-11-09 by lane
    # r1-restore-measured-winners): M's finite test runs on its device copy
    # inside the one call, not as a host pass over M here.
    # The route word comes from the image's table (XD_S_FLAGS; the host
    # image answers 0, as a binding without `x_decomp_s_flags` read).
    var kit = decomp_kit_unpack(entries)
    var devscan = (kit.flags(DK_HAS_S_FLAGS) & 1) != 0
    var array = decomp_input(args[0], "M", context, defer_finite=devscan)
    var rows = Int(py=array.shape[0])
    var cols = Int(py=array.shape[1])
    # the option words: one body with the device form (bindings/linalg_decomp_dev_door.mojo `rsvd_params`)
    var params = rsvd_params(args, rows, cols, devscan)
    var kc = params[2]
    var output = py_item(context, nk[].k_output_context)
    var u = classical_typed(Python.tuple(rows, kc), "<f4", output)
    var s = classical_typed(Python.tuple(kc), "<f4", output)
    var vt = classical_typed(Python.tuple(kc, cols), "<f4", output)
    # XD_RANDOMIZED_SVD (was the Python entry x_decomp_randomized_svd); the four pool-id words stay -1 (lane
    # vdf-linalg7: they are the device form's)
    var addresses: List[Int] = [Int(py=classical_address(array)), Int(py=classical_address(u)),
                                Int(py=classical_address(s)), Int(py=classical_address(vt))]
    var py = Python()
    try:
        with DeviceWorkReleased():
            ld_rsvd_run(kit, addresses, params)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = s
        _ = u
        _ = vt
        _ = array
        raise released_error^
    _ = array  # keep the Python object alive through the native call above
    _ = u
    _ = s
    _ = vt
    return Python.tuple(u, s, vt)


def _typed(shape: PythonObject, typestr: String, code: String, item: Int, context: PythonObject) raises -> PythonObject:
    var nk = linalg_keys()
    # Every caller hands this Array to one native writer that writes every
    # item before anything reads it (the device LU's factor, pivot and info
    # downloads, the resident solve's X download, the pivot memcpy), or
    # raises and drops it; a zero-item Array has nothing to write.
    # Lane fb3-band (2026-11-17): the store is unfilled. It was
    # array(code, bytes(count * item)): a zero-filled bytes object (one pass
    # and its page faults) copied into a second allocation (another pass and
    # its faults) before the download overwrote all of it, where 0.8.55's
    # `_empty` cost neither; lu_factor on an 8192 x 8192 system (268 MB of
    # factor) went 381 -> 465 ms on the L40S full board. The cost is per
    # output byte, so it holds at every n (4096 and 16384 the same way).
    var output = py_item(context, nk[].k_output_context)
    var count = 1
    for k in range(len(shape)):  # driver-loop: over array rank metadata
        count *= Int(py=shape[k])
    var store = native_array_unfilled(code, count)
    return classical_wrap_array(store, shape, typestr, "C", output)


def _resident_solve(mut kit: DKit, da: Int, dlu: Int, dp: Int, n: Int, b: PythonObject, refine: Bool,
                    context: PythonObject) raises -> PythonObject:
    # `_lu_solve_resident`: UNPACK b, RUN B up, the solve on the device
    # factor, X down, PACK the Array X was written into (None for an empty
    # system: the host route answers it).
    var vec = _is_vector(b)
    var array: PythonObject
    var rows: Int
    var nrhs: Int
    if vec:
        var view = classical_view(b, context, "b")
        var nd = Int(py=view.ndim)
        if nd != 1:
            raise Error("mojolearn: b must be 1-D, got " + String(nd) + "-D shape "
                        + String(py=py_call(native_loaded_module("builtins").repr, view.shape)))
        rows = Int(py=view.shape[0])
        if rows != n:
            raise Error("b has " + String(rows) + " rows, the factorization has " + String(n))
        nrhs = 1
        if n == 0:
            return PythonObject(None)
        try:
            array = admit_x(view, 1, "b", context, admitted=True)
        except error:
            if String(error) == "Input b contains NaN or infinity":
                raise Error("b: input must be finite; NaN/inf are unsupported")
            raise Error(String(error))
    else:
        array = decomp_input(b, "b", context)
        rows = Int(py=array.shape[0])
        if rows != n:
            raise Error("b has " + String(rows) + " rows, the factorization has " + String(n))
        nrhs = Int(py=array.shape[1])
    var out = _typed(Python.tuple(n) if vec else Python.tuple(n, nrhs), "<f4", "f", 4, context)
    var b_address = Int(py=classical_address(array))
    var out_address = Int(py=out._addr)
    var py = Python()
    try:
        with DeviceWorkReleased():
            ld_resident_solve_run(kit, b_address, out_address, da, dlu, dp, n, nrhs, refine)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = out
        _ = array
        raise released_error^
    _ = array  # keep the Python object alive through the native call above
    _ = out  # keep the Python object alive through the native call above
    return out


def solve_call(args: PythonObject, device: FunctionDevice, context: PythonObject) raises -> PythonObject:
    var nk = linalg_keys()
    # args: (a, b, numeric_mode)
    var entries = ld_entries(device, args[2], context)
    var door = DecompDoor(entries, py_item(context, nk[].k_output_context))
    var kit = decomp_kit_unpack(entries)
    try:
        var a_source = args[0]
        var b = args[1]
        var py = Python()
        if (kit.flags(DK_HAS_IDN_FLAGS) & 2) != 0:
            # gesv: one entry, the factor and pivots resident.
            var a = _matrix(door, kit, a_source, "a", context)
            var n = kit.nrows(a)
            if n != kit.ncols(a):
                raise Error("expected a square matrix, got " + String(n) + " x " + String(kit.ncols(a)))
            var vec = _is_vector(b)
            var bm = _rhs(door, kit, b, vec, context)
            if kit.nrows(bm) != n:
                raise Error("b has " + String(kit.nrows(bm)) + " rows, the factorization has " + String(n))
            var x = -1
            var singular = 0
            try:
                with DeviceWorkReleased():
                    var solved = ld_gesv_run(kit, a, bm)
                    x = solved[0]
                    singular = solved[1]
            except released_error:
                # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
                _ = door
                _ = a_source
                _ = b
                raise released_error^
            if singular != 0:
                _singular_warning(singular, 2)
            return decomp_kit_out_shape(door, kit, x, Python.tuple(n)) if vec else decomp_kit_publish(door, kit, x)
        # lu_factor(a), then lu_solve(pair, b)
        var sf = kit.flags(DK_HAS_S_FLAGS)
        var qf = kit.flags(DK_HAS_QFIX_FLAGS)
        var lu_array: PythonObject
        var piv_array: PythonObject
        var qfix_a = -1
        var resident = False
        var da = -1
        var dlu = -1
        var dp = -1
        if (((sf & 4) != 0 and (qf & 4) != 0) or (sf & 8) != 0) and host_sparse_format(a_source).byte_length() == 0:
            # `_lu_factor_resident`: A up once, the factor on the device, LU and piv down.
            var array = decomp_input(a_source, "a", context)
            var n = Int(py=array.shape[0])
            if n != Int(py=array.shape[1]):
                raise Error("expected a square matrix, got " + String(n) + " x " + String(Int(py=array.shape[1])))
            lu_array = _typed(Python.tuple(n, n), "<f4", "f", 4, context)
            piv_array = _typed(Python.tuple(n), "<i4", "i", 4, context)
            var info = _typed(Python.tuple(1), "<f4", "f", 4, context)
            var a_address = Int(py=classical_address(array))
            var lu_address = Int(py=lu_array._addr)
            var piv_address = Int(py=piv_array._addr)
            var info_address = Int(py=info._addr)
            var rc = 0
            try:
                with DeviceWorkReleased():
                    var buffers = ld_device_buffers(kit, n)
                    da = buffers[0]
                    dlu = buffers[1]
                    dp = buffers[2]
                    rc = ld_dev_lu_factor_run(kit, a_address, lu_address, piv_address, info_address, da, dlu, dp, n)
            except released_error:
                # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
                _ = door
                _ = info
                _ = array
                _ = lu_array
                _ = piv_array
                _ = a_source
                _ = b
                raise released_error^
            _ = array  # keep the Python object alive through the native call above
            if rc < 0:
                raise Error("a: input must be finite; NaN/inf are unsupported")
            var singular = Int(DecompF32(unsafe_from_address=info_address)[0])
            _ = info  # keep the Python object alive through the native call above
            if singular != 0:
                _singular_warning(singular, 3)
            else:
                resident = True
        else:
            var a = _matrix(door, kit, a_source, "a", context)
            var n = kit.nrows(a)
            if n != kit.ncols(a):
                raise Error("expected a square matrix, got " + String(n) + " x " + String(kit.ncols(a)))
            var lu = -1
            var piv = -1
            var info = 0
            try:
                with DeviceWorkReleased():
                    var factor = kit.lu(a)
                    lu = factor[0]
                    piv = factor[1]
                    info = factor[2]
            except released_error:
                # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
                _ = door
                _ = b
                raise released_error^
            if info != 0:
                _singular_warning(info, 2)
            lu_array = decomp_kit_publish(door, kit, lu)
            piv_array = _typed(Python.tuple(n), "<i4", "i", 4, context)
            if n:
                unsafe_memcpy(dest=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(py=piv_array._addr)),
                       src=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=kit.iaddr(piv)), count=n)
            if info == 0 and (qf & 4) != 0:
                qfix_a = a
        # lu_solve (trans 0)
        if resident and (sf & 12) != 0:
            var n = Int(py=lu_array.shape[0])
            var solved = _resident_solve(kit, da, dlu, dp, n, b, (sf & 4) != 0, context)
            if solved is not None:
                return solved
        var l = _matrix(door, kit, lu_array, "lu", context)
        var n = kit.nrows(l)
        var piv = _pivots(piv_array, context)
        var piv_address = Int(py=classical_address(piv))
        if Int(py=piv.size) != n or not decomp_piv_valid(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=piv_address), n):
            raise Error("piv must hold one row index in [0, n) per row")
        door.keep(piv)
        var vec = _is_vector(b)
        var bm = _rhs(door, kit, b, vec, context)
        if kit.nrows(bm) != n:
            raise Error("b has " + String(kit.nrows(bm)) + " rows, the factorization has " + String(n))
        var refine = qfix_a >= 0 and kit.nrows(qfix_a) == n and kit.ncols(qfix_a) == n and (qf & 4) != 0
        var x = -1
        try:
            with DeviceWorkReleased():
                x = ld_lu_solve_run(kit, l, piv_address, bm, 0, qfix_a if refine else -1)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = door
            raise released_error^
        return decomp_kit_out_shape(door, kit, x, Python.tuple(n)) if vec else decomp_kit_publish(door, kit, x)
    finally:
        kit.close()
        door.keep_alive()  # the borrowed owners outlive every RUN read


comptime LINALG_F32_EPS = 1.1920928955078125e-07


def lstsq_call(args: PythonObject, device: FunctionDevice, context: PythonObject) raises -> PythonObject:
    var nk = linalg_keys()
    # args: (a, b, rcond, numeric_mode): one UNPACK, one RUN, one PACK.
    var entries = ld_entries(device, args[3], context)
    var door = DecompDoor(entries, py_item(context, nk[].k_output_context))
    var kit = decomp_kit_unpack(entries)
    try:
        var b = args[1]
        var vec = _is_vector(b)
        var a_array = _f32_input(args[0], "a", 2, context)
        var m = Int(py=a_array.shape[0])
        var nn = Int(py=a_array.shape[1])
        var b_array = _f32_input(b, "b", 1 if vec else 2, context)
        var nrhs = 1 if vec else Int(py=b_array.shape[1])
        if Int(py=b_array.shape[0]) != m:
            raise Error("Incompatible dimensions")
        var rcond = LINALG_F32_EPS * Float64(max(m, nn)) if args[2] is None else decomp_float(args[2])
        var a = decomp_door_borrow(door, kit, a_array, m, nn)
        var bm = decomp_door_borrow(door, kit, b_array, m, nrhs)
        var out = LstsqOut(-1, -1, 0, -1)
        var py = Python()
        try:
            with DeviceWorkReleased():
                out = ld_lstsq_run(kit, a, bm, rcond)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = door
            raise released_error^
        var resid = _typed(Python.tuple(0), "<f4", "f", 4, context)
        if out.resid >= 0:
            resid = decomp_kit_out_shape(door, kit, out.resid, Python.tuple(nrhs))
        var solution = decomp_kit_out_shape(door, kit, out.x, Python.tuple(nn)) if vec else decomp_kit_publish(door, kit, out.x)
        return Python.tuple(solution, resid, out.rank, decomp_kit_out_shape(door, kit, out.s, Python.tuple(kit.ncols(out.s))))
    finally:
        kit.close()
        door.keep_alive()  # the borrowed owners outlive every RUN read


# ---------------------------------------------------------------- lu_factor / lu_solve
# The public `lu_factor(a)` and `lu_solve((lu, piv), b)`: the steps the
# Python functions ran (`_lu_factor_resident` / `_lu_solve_resident` on the
# device route, `_Kit.lu` / `_Kit.lu_solve` with LU_QFIX's refinement on the
# host route) through the same x_decomp entries with the same words in the
# same order, so the bits are unchanged. The pair keeps the Python
# `_expansion_decomp._LUPair` (a tuple; `_dev` holds the device A, LU and
# piv as `_DevBuf`s that return to the pool when the pair dies; `_qfix_a`
# this call's float32 copy of A).


# `_device_buffer`, `_lu_pair` and the pair's unpacking (`lu_pair_items`) live in bindings/linalg_decomp_dev_door.mojo
# (lane vdf-tail-b): the device operand's lu_factor / lu_solve build and read the same pair.


def lu_factor_call(args: PythonObject, device: FunctionDevice, context: PythonObject) raises -> PythonObject:
    var nk = linalg_keys()
    # args: (a, numeric_mode)
    var entries = ld_entries(device, args[1], context)
    var door = DecompDoor(entries, py_item(context, nk[].k_output_context))
    var kit = decomp_kit_unpack(entries)
    try:
        var a_source = args[0]
        var py = Python()
        var sf = kit.flags(DK_HAS_S_FLAGS)
        var routed = ((sf & 4) != 0 and (kit.flags(DK_HAS_QFIX_FLAGS) & 4) != 0) or (sf & 8) != 0
        if routed and host_sparse_format(a_source).byte_length() == 0:
            # LU_FAST_RESIDENT (s_flags bit 4, FAST + Apple default) or
            # IDN_LU_RESIDENT_PAIR (bit 8, IDENTICAL default): `_lu_factor_resident`,
            # A up once, the factor on the device, LU and piv down; A, LU and
            # piv stay on the device in the returned pair for lu_solve.
            var array = decomp_input(a_source, "a", context)
            var n = Int(py=array.shape[0])
            if n != Int(py=array.shape[1]):
                raise Error("expected a square matrix, got " + String(n) + " x " + String(Int(py=array.shape[1])))
            var module = _decomp_module(args[1], context)
            var da = _device_buffer(kit, module, n * n, context)
            var dlu = _device_buffer(kit, module, n * n, context)
            var dp = _device_buffer(kit, module, n, context)
            var lu_array = _typed(Python.tuple(n, n), "<f4", "f", 4, context)
            var piv_array = _typed(Python.tuple(n), "<i4", "i", 4, context)
            var info = _typed(Python.tuple(1), "<f4", "f", 4, context)
            var a_address = Int(py=classical_address(array))
            var lu_address = Int(py=lu_array._addr)
            var piv_address = Int(py=piv_array._addr)
            var info_address = Int(py=info._addr)
            var ids: List[Int] = [Int(py=da.id), Int(py=dlu.id), Int(py=dp.id)]
            var rc = 0
            try:
                with DeviceWorkReleased():
                    rc = ld_dev_lu_factor_run(kit, a_address, lu_address, piv_address, info_address, ids[0], ids[1],
                                              ids[2], n)
            except released_error:
                # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
                _ = dp
                _ = dlu
                _ = lu_array
                _ = door
                _ = info
                _ = array
                _ = a_source
                _ = piv_array
                _ = da
                raise released_error^
            _ = array  # keep the Python object alive through the native call above
            if rc < 0:
                raise Error("a: input must be finite; NaN/inf are unsupported")
            var singular = Int(DecompF32(unsafe_from_address=info_address)[0])
            _ = info  # keep the Python object alive through the native call above
            if singular != 0:
                # the device buffers return to the pool with their holders
                _singular_warning(singular, 2)
                return Python.tuple(lu_array, piv_array)
            # Hazard class A (p3 brief): lu_solve serves the device factor
            # while the pair holds these same objects, so they are read-only
            # (an in-place edit raises instead of diverging from the device
            # words; a pair rebuilt from edited copies misses by identity).
            decomp_freeze_array(lu_array)
            decomp_freeze_array(piv_array)
            return _lu_pair(lu_array, piv_array, PythonObject(None),
                            Python.tuple(da, dlu, dp, lu_array, piv_array), context)
        var a = _matrix(door, kit, a_source, "a", context)
        var n = kit.nrows(a)
        if n != kit.ncols(a):
            raise Error("expected a square matrix, got " + String(n) + " x " + String(kit.ncols(a)))
        var lu = -1
        var piv = -1
        var info = 0
        try:
            with DeviceWorkReleased():
                var factor = kit.lu(a)
                lu = factor[0]
                piv = factor[1]
                info = factor[2]
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = door
            raise released_error^
        if info != 0:
            _singular_warning(info, 2)
        var lu_array = decomp_kit_publish(door, kit, lu)
        var piv_array = _typed(Python.tuple(n), "<i4", "i", 4, context)
        if n:
            unsafe_memcpy(dest=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(py=piv_array._addr)),
                   src=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=kit.iaddr(piv)), count=n)
            _ = piv_array  # keep the Python object alive through the native call above
        if info == 0 and (kit.flags(DK_HAS_QFIX_FLAGS) & 4) != 0:
            # LU_QFIX (FAST default; -D MOJOLEARN_LU_QOLD off): the pair
            # carries this call's own float32 copy of A so lu_solve can refine
            return _lu_pair(lu_array, piv_array, decomp_kit_publish(door, kit, a), PythonObject(None), context)
        return Python.tuple(lu_array, piv_array)
    finally:
        kit.close()
        door.keep_alive()  # the borrowed owners outlive every RUN read


def lu_solve_call(args: PythonObject, device: FunctionDevice, context: PythonObject) raises -> PythonObject:
    var nk = linalg_keys()
    # args: (lu_and_piv, b, trans, numeric_mode)
    var bi = native_loaded_module("builtins")
    var trans = args[2]
    if not py_contains(Python.tuple(0, 1, 2), trans):
        raise Error("trans must be 0, 1 or 2")
    var pair = args[0]
    var items = lu_pair_items(pair)
    var lu = items[0]
    var piv = items[1]
    var entries = ld_entries(device, args[3], context)
    var door = DecompDoor(entries, py_item(context, nk[].k_output_context))
    var kit = decomp_kit_unpack(entries)
    try:
        var transposed = Bool(py=py_call(bi.bool, trans))
        var dev = py_call(bi.getattr, pair, PythonObject("_dev"), PythonObject(None))
        var sf = kit.flags(DK_HAS_S_FLAGS)
        if (dev is not None and not transposed and lu is dev[3] and piv is dev[4]
                and (sf & 12) != 0):
            # LU_FAST_RESIDENT (bit 4, refinement) or IDN_LU_RESIDENT_PAIR
            # (bit 8, no refinement): the pair's device factor (the pair's
            # holders own the buffers; `dev` is named below past the solve)
            var n = Int(py=lu.shape[0])
            var solved = _resident_solve(kit, Int(py=dev[0].id), Int(py=dev[1].id), Int(py=dev[2].id), n, args[1],
                                         (sf & 4) != 0, context)
            _ = dev  # keep the pair's device holders alive through the solve above
            if solved is not None:
                return solved
        var l = _matrix(door, kit, lu, "lu", context)
        var n = kit.nrows(l)
        var pa = _pivots_i32(piv, context)
        if Int(py=pa.size) != n or not decomp_piv_valid(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(py=pa._addr)), n):
            raise Error("piv must hold one row index in [0, n) per row")
        _ = pa  # keep the Python object alive through the native call above
        var b = args[1]
        var vec = _is_vector(b)
        var bm = _rhs(door, kit, b, vec, context)
        if kit.nrows(bm) != n:
            raise Error("b has " + String(kit.nrows(bm)) + " rows, the factorization has " + String(n))
        door.keep(pa)
        var piv_address = Int(py=pa._addr)
        var a0 = py_call(bi.getattr, pair, PythonObject("_qfix_a"), PythonObject(None))
        var am = -1
        if (a0 is not None and not transposed and Int(py=a0.shape[0]) == n and Int(py=a0.shape[1]) == n
                and (kit.flags(DK_HAS_QFIX_FLAGS) & 4) != 0):
            # LU_QFIX: one refinement step, x += LU^-1 (B - A x), on the
            # pair's own float32 copy of A (borrowed as it is)
            am = decomp_door_borrow(door, kit, a0, n, n)
        var x = -1
        var py = Python()
        try:
            with DeviceWorkReleased():
                x = ld_lu_solve_run(kit, l, piv_address, bm, 1 if transposed else 0, am)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = door
            raise released_error^
        return decomp_kit_out_shape(door, kit, x, Python.tuple(n)) if vec else decomp_kit_publish(door, kit, x)
    finally:
        kit.close()
        door.keep_alive()  # the borrowed owners outlive every RUN read


def _ld_public_name(operation: Int) -> String:
    """The public name a `device=` refusal of `operation` leads with."""
    if operation == LINALG_OPN_RANDOMIZED_SVD:
        return "mojolearn.randomized_svd"
    if operation == LINALG_OPN_SOLVE:
        return "mojolearn.solve"
    if operation == LINALG_OPN_LSTSQ:
        return "mojolearn.lstsq"
    if operation == LINALG_OPN_LU_FACTOR:
        return "mojolearn.lu_factor"
    return "mojolearn.lu_solve"


def linalg_decomp_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    try:
        var call = c_entry_args(args_ptr, 4, "TypeError: linalg_decomp_native_call requires model, operation, arguments and connected context")
        var bt = builtin_types()
        # `call` is this entry's own argument tuple, an exact tuple, so its type is the `tuple` the old check read
        # from builtins; the context is an exact dict as before.
        if py_type(call[1]) is not bt[].t_str or py_type(call[2]) is not py_type(call) or not _is_exact_dict(call[3]):
            raise Error("TypeError: native linear algebra requires an operation, an argument tuple and its context")
        var context = call[3]
        classical_connect_numpy(context)
        var nk = linalg_keys()
        var operation = py_op_code(nk[].ops, call[1])
        var result = PythonObject(None)
        # lane vdf-linalg: `device` is the last item of every public tuple,
        # read once here before any work (None: one identity compare). The
        # positional reads of each call below stop before it.
        var args = call[2]
        var device = function_device_default()
        var item = args[len(args) - 1]
        if item is not None:
            device = ld_device(item, _ld_public_name(operation), context)
        # lane vdf-linalg7: a TrainDeviceArray operand is read in place (bindings/linalg_decomp_dev_door.mojo); one
        # dictionary read and, for the three functions that take one, an identity compare or two per call.
        # lane vdf-tail-b: lu_factor's a, and lu_solve's b or the (lu, piv) pair's lu (a tuple's first item, read only
        # for an exact tuple or lu_factor's pair: no Python hook runs), one or two identity compares more.
        var held = lin_train_device(context)
        var on_device = False
        if held is not None:
            if operation == LINALG_OPN_RANDOMIZED_SVD or operation == LINALG_OPN_LU_FACTOR:
                on_device = lin_is_device_array(args[0], held)
            elif operation == LINALG_OPN_SOLVE or operation == LINALG_OPN_LSTSQ:
                on_device = lin_is_device_array(args[0], held) or lin_is_device_array(args[1], held)
            elif operation == LINALG_OPN_LU_SOLVE:
                on_device = lin_is_device_array(args[1], held) or lu_pair_on_device(args[0], held, context)
        if on_device:
            if operation == LINALG_OPN_RANDOMIZED_SVD:
                result = randomized_svd_dev_call(args, device, held, context)
            elif operation == LINALG_OPN_SOLVE:
                result = solve_dev_call(args, device, held, context)
            elif operation == LINALG_OPN_LSTSQ:
                result = lstsq_dev_call(args, device, held, context)
            elif operation == LINALG_OPN_LU_FACTOR:
                result = lu_factor_dev_call(args, device, held, context)
            else:
                result = lu_solve_dev_call(args, device, held, context)
        elif operation == LINALG_OPN_RANDOMIZED_SVD:
            result = randomized_svd_call(args, device, context)
        elif operation == LINALG_OPN_SOLVE:
            result = solve_call(args, device, context)
        elif operation == LINALG_OPN_LSTSQ:
            result = lstsq_call(args, device, context)
        elif operation == LINALG_OPN_LU_FACTOR:
            result = lu_factor_call(args, device, context)
        elif operation == LINALG_OPN_LU_SOLVE:
            result = lu_solve_call(args, device, context)
        else:
            raise Error("unknown native linear algebra operation")
        return result.steal_data()
    except error:
        # The family's ladder before the conversion: these classes, else ValueError.
        return native_error_raise(error, ERR_PENDING | ERR_TYPE | ERR_NOT_IMPLEMENTED | ERR_ATTRIBUTE | ERR_IMPORT
                                  | ERR_RUNTIME)
