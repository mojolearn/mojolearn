# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Linalg engine operations carried by the shared native descriptor transport.
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report
from checks.numerics import GLOBAL_NUMERIC_MODE
from gemm.contract import GEMM_NUMERICAL_PROFILE_VERSION, LOWBIT_PROFILE_VERSION, INT15_PROFILE_VERSION
from gemm.stack_axes import stack_request_axes
from gemm.linalg_native import gemm_stack_native, gemm_native, gemm_bf16_native, gemm_int8_native, quantize_int8_native, dequantize_int8_native, gemm_int15_native, quantize_int15_native, dequantize_int15_native, to_bf16_native, from_bf16_native, from_f16_native
from gemm.linalg_dev_arrays import (
    gemm_dev_native, to_bf16_dev_native, from_bf16_dev_native, quantize_int8_dev_native, dequantize_int8_dev_native,
    gemm_bf16_dev_native, gemm_int8_dev_native, quantize_int15_dev_native, dequantize_int15_dev_native,
    gemm_int15_dev_native, from_f16_dev_native, svdvals_dev_native, qr_r_dev_native,
    copy_dev_native,
)
from core.shared_slot import SharedSlot
from core.hostptr import f32_ptr, read_f32
from x_decomp.linalg_door_impl import qr_r_device_into, svdvals_device_at_into
from std.memory import bitcast
# lane w530-t6: the Cholesky estimator's device body (one with the GP route) and the triangular solve's device driver
from cholesky.estimator import (
    CholeskyFactor, cholesky_factor_run, cholesky_solve_run, cholesky_profile_jitter, solve_triangular_device,
)

from gemm.linalg_native_abi import LINALG_NATIVE_ABI_NAME  # the leaf (moved unchanged, split-stack-linalg)
comptime LINALG_NATIVE_OPERATION_COUNT = 40  # lane w705b: 39 gemm_stack; lane typed-core-L8 wave 4e: 30 svdvals, 31 qr_r (host addresses); wave 4f: 32-34 Cholesky (host image; every column since lane w530-t6); lane XG-A wave 7b: 35-37 two-phase load / on loaded / free; lane w530-t6: 38 trsm (linalg.solve_triangular)


def linalg_native_operation(op: Int, a: List[Int], p: List[Int]) raises -> Int:
    if op == 0:
        if len(a) != 3:
            raise Error("linalg native ABI: invalid gemm address count")
        return gemm_native(a[0], a[1], a[2], p)
    if op == 1:
        if len(a) != 3:
            raise Error("linalg native ABI: invalid gemm_bf16 address count")
        return gemm_bf16_native(a[0], a[1], a[2], p)
    if op == 2:
        if len(a) != 5:
            raise Error("linalg native ABI: invalid gemm_int8 address count")
        return gemm_int8_native(a[0], a[1], a[2], a[3], a[4], p)
    if op == 3:
        if len(a) != 3:
            raise Error("linalg native ABI: invalid quantize_int8 address count")
        return quantize_int8_native(a[0], a[1], a[2], p)
    if op == 4:
        if len(a) != 3:
            raise Error("linalg native ABI: invalid dequantize_int8 address count")
        return dequantize_int8_native(a[0], a[1], a[2], p)
    if op == 5:
        if len(a) != 7:
            raise Error("linalg native ABI: invalid gemm_int15 address count")
        return gemm_int15_native(a, p)
    if op == 6:
        if len(a) != 4:
            raise Error("linalg native ABI: invalid quantize_int15 address count")
        return quantize_int15_native(a, p)
    if op == 7:
        if len(a) != 4:
            raise Error("linalg native ABI: invalid dequantize_int15 address count")
        return dequantize_int15_native(a, p)
    if op == 8:
        if len(a) != 2:
            raise Error("linalg native ABI: invalid to_bf16 address count")
        return to_bf16_native(a[0], a[1], p)
    if op == 9:
        if len(a) != 2:
            raise Error("linalg native ABI: invalid from_bf16 address count")
        return from_bf16_native(a[0], a[1], p)
    if op == 10:
        if len(a) != 2:
            raise Error("linalg native ABI: invalid from_f16 address count")
        return from_f16_native(a[0], a[1], p)
    if op == 11:
        if len(a) != 0 or len(p) != 0:
            raise Error("linalg native ABI: metadata takes no descriptors")
        return GLOBAL_NUMERIC_MODE
    if op == 12:
        if len(a) != 0 or len(p) != 0:
            raise Error("linalg native ABI: metadata takes no descriptors")
        return GEMM_NUMERICAL_PROFILE_VERSION
    if op == 13:
        if len(a) != 0 or len(p) != 0:
            raise Error("linalg native ABI: metadata takes no descriptors")
        return LOWBIT_PROFILE_VERSION
    if op == 14:
        if len(a) != 0 or len(p) != 0:
            raise Error("linalg native ABI: metadata takes no descriptors")
        return INT15_PROFILE_VERSION
    # Operation 15 is retired: `gemm_fused` (the Apple fast epilogue arm, MOJOLEARN_AFN_GEMM_EPILOGUE, refused in every
    # build) was deleted 2026-12-16 (recoverable at 83a4028f3c); the number is not reused and falls to "unknown".
    if op == 16:
        # lane vdf-linalg4 (2026-11-24): `matmul` on training device arrays; the three words are pool handles
        # (gemm/linalg_dev_arrays.mojo), read and written in place.
        if len(a) != 3:
            raise Error("linalg native ABI: invalid gemm_dev handle count")
        return gemm_dev_native(a[0], a[1], a[2], p)
    if op == 17 or op == 18:
        if len(a) != 2:
            raise Error("linalg native ABI: invalid bf16 conversion handle count")
        return to_bf16_dev_native(a[0], a[1], p) if op == 17 else from_bf16_dev_native(a[0], a[1], p)
    if op == 19 or op == 20:
        if len(a) != 3:
            raise Error("linalg native ABI: invalid int8 conversion handle count")
        return quantize_int8_dev_native(a[0], a[1], a[2], p) if op == 19 else dequantize_int8_dev_native(a[0], a[1], a[2], p)
    if op == 21:
        if len(a) != 3:
            raise Error("linalg native ABI: invalid gemm_bf16_dev handle count")
        return gemm_bf16_dev_native(a[0], a[1], a[2], p)
    if op == 22:
        if len(a) != 5:
            raise Error("linalg native ABI: invalid gemm_int8_dev handle count")
        return gemm_int8_dev_native(a[0], a[1], a[2], a[3], a[4], p)
    if op == 23:
        # lane vdf-linalg5 (2026-11-24): the fifteen-bit trio and from_f16 on training device arrays; handles in the
        # host-address entries' order.
        if len(a) != 4:
            raise Error("linalg native ABI: invalid quantize_int15_dev handle count")
        return quantize_int15_dev_native(a, p)
    if op == 24:
        if len(a) != 4:
            raise Error("linalg native ABI: invalid dequantize_int15_dev handle count")
        return dequantize_int15_dev_native(a, p)
    if op == 25:
        if len(a) != 7:
            raise Error("linalg native ABI: invalid gemm_int15_dev handle count")
        return gemm_int15_dev_native(a, p)
    if op == 26:
        if len(a) != 2:
            raise Error("linalg native ABI: invalid from_f16_dev handle count")
        return from_f16_dev_native(a[0], a[1], p)
    if op == 27:
        # lane vdf-linalg5: svdvals and qr(mode='r') (tall) on training device arrays: handles (a, result).
        if len(a) != 2:
            raise Error("linalg native ABI: invalid svdvals_dev handle count")
        return svdvals_dev_native(a[0], a[1], p)
    if op == 28:
        if len(a) != 2:
            raise Error("linalg native ABI: invalid qr_r_dev handle count")
        return qr_r_dev_native(a[0], a[1], p)
    if op == 29:
        # lane vdf-linalg6: a device array's words into a fresh one: handles (src, dst), params (words,).
        if len(a) != 2:
            raise Error("linalg native ABI: invalid copy_dev handle count")
        return copy_dev_native(a[0], a[1], p)
    if op == 30 or op == 31:
        return linalg_decomp_host_address(op, a, p)
    if op >= 32 and op <= 34:
        # lane w530-t6 (2026-12-20): the Cholesky factor, solve and profile ridge on a GPU column, for linalg.cholesky,
        # cho_factor and cho_solve (gemm/linalg_fn_entry.mojo). ONE body with the Cholesky estimator's device route
        # (the GP table's GP_CHOL_*, gaussian_process/gp_native_device.mojo): cholesky/estimator.mojo
        # `cholesky_factor_run` / `cholesky_solve_run`, the same words in the host table's layout.
        return linalg_chol_device_address(op, a, p)
    if op >= 35 and op <= 37:
        return linalg_loaded_device_address(op, a, p)
    if op == 38:
        # lane w530-t6: linalg.solve_triangular (the host table's layout; cholesky/estimator.mojo
        # `solve_triangular_device`, the estimator solve's kernels)
        if len(a) != 3 or len(p) != 5:
            raise Error("linalg native ABI: trsm takes 3 addresses (a, b, x) and 5 params (n, nrhs, lower, trans, unit)")
        _chol_extent(p[0], p[1])
        solve_triangular_device(a[0], a[1], a[2], p[0], p[1], p[2] != 0, p[3] != 0, p[4] != 0)
        return 0
    if op == 39:
        # lane w705b: linalg.matmul of a stack (gemm/stack_axes.mojo has the layout, on both columns)
        var axes = stack_request_axes(a, p)
        return gemm_stack_native(a[0], a[1], a[2], p[0], p[1], p[2], p[3], axes)
    raise Error("linalg native ABI: unknown operation")


def _chol_extent(n: Int, nrhs: Int) raises:
    """The host table's range refusal of the solves (gemm/host/linalg_dispatch.mojo `_chol_solve_extent`), its words."""
    if n < 1 or n > 46340 or nrhs < 1 or nrhs > 1073741824 // n:
        raise Error("cholesky_solve: n must be in [1, 46340] and nrhs in [1, 2^30 / n], got n=" + String(n)
                    + " nrhs=" + String(nrhs))


def linalg_chol_device_address(op: Int, a: List[Int], p: List[Int]) raises -> Int:
    """Ops 32 factor, 33 solve, 34 profile jitter on a GPU column (lane w530-t6), in the host table's layout
    (gemm/host/linalg_dispatch.mojo `linalg_chol_host_address`: floats as binary64 bit patterns). 32: addresses (a,
    l_out, scalars_out), params (n, jitter bits); returns info. 33: addresses (l, b, x_out), params (n, nrhs, info,
    nb, logdet bits, jitter bits); returns 0. 34: address (one float64 word), no params; returns 0. Once per call."""
    if op == 34:
        if len(a) != 1 or len(p) != 0 or a[0] == 0:
            raise Error("linalg native ABI: cholesky_profile_jitter takes one float64 word")
        MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=a[0]).unsafe_store(0, Float64(cholesky_profile_jitter()))
        return 0
    if len(a) != 3:
        raise Error("linalg native ABI: invalid " + ("cholesky_factor" if op == 32 else "cholesky_solve") + " address count")
    if op == 32:
        if len(p) != 2 and len(p) != 3:
            raise Error("cholesky_factor: params must contain 2 values (n, jitter) and an optional check_finite, got "
                        + String(len(p)))
        var n = p[0]
        if n < 1 or n > 46340:
            raise Error("cholesky_factor: n must be in [1, 46340] so n * n cells stay addressable, got " + String(n))
        var source = read_f32(a[0], n * n)
        var info = cholesky_factor_run(source, n, Float32(bitcast[DType.float64](Int64(p[1]))), f32_ptr(a[1]),
                                       MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=a[2]),
                                       len(p) < 3 or p[2] != 0)  # p[2]: SciPy's check_finite (audit w530-t6a)
        _ = source^
        return info
    if len(p) != 6 and len(p) != 7:
        raise Error("cholesky_solve: params must contain 6 values (n, nrhs, info, nb, logdet, jitter) and an optional "
                    + "check_finite, got "
                    + String(len(p)))
    var n = p[0]
    var nrhs = p[1]
    _chol_extent(n, nrhs)
    var l = read_f32(a[0], n * n)
    var b = read_f32(a[1], n * nrhs)
    var factor = CholeskyFactor(l^, n, p[2], Float32(bitcast[DType.float64](Int64(p[4]))), p[3],
                                Float32(bitcast[DType.float64](Int64(p[5]))))
    cholesky_solve_run(factor, b, nrhs, f32_ptr(a[2]), len(p) < 7 or p[6] != 0)  # p[6]: check_finite (audit w530-t6a)
    _ = factor^
    _ = b^
    return 0


def linalg_loaded_device_address(op: Int, a: List[Int], p: List[Int]) raises -> Int:
    """Ops 35 load, 36 on loaded, 37 free (lane XG-A, wave 7b; the host image's `linalg_loaded_host_address` has
    the layouts). This image's qr(mode='r') export made its operand copy with the GIL released already, so its load
    copies nothing: 35 writes handle 0, 36 runs op 31 itself over the caller's addresses (the copy inside the
    caller's release, as before), 37 has nothing to free. The Cholesky solve (33) is refused as ops 32-34 are."""
    if op == 37:
        if len(a) != 1 or len(p) != 0:
            raise Error("linalg native ABI: invalid free address count")
        return 0
    if len(p) < 1 or (p[0] != 31 and p[0] != 33):
        raise Error("linalg native ABI: the two-phase operations take qr_r (31) or cholesky_solve (33)")
    if p[0] == 33:
        raise Error("RuntimeError: mojolearn Cholesky: the device linalg image has no Cholesky entries")
    var words = List[Int](capacity=len(p))
    for i in range(1, len(p)):  # small-loop(qr_r's two parameter words)
        words.append(p[i])
    if op == 35:
        if len(a) != 3 or a[2] == 0:
            raise Error("linalg native ABI: invalid load address count")
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=a[2])[] = 0
        return 0
    if len(a) != 3:
        raise Error("linalg native ABI: invalid qr_r address count")
    var addresses: List[Int] = [a[1], a[2]]
    return linalg_decomp_host_address(31, addresses, words)


def linalg_decomp_host_address(op: Int, a: List[Int], p: List[Int]) raises -> Int:
    """Ops 30 svdvals and 31 qr(mode='r') on HOST addresses (lane typed-core-L8 wave 4e): the bodies of
    bindings/_mojolearn_linalg.mojo `svdvals_binding` / `qr_r_binding` (the same kernels, the same order), so the door
    (bindings/linalg_ops_decomp_door.mojo) calls the typed table, not a by-name entry with boxed words. Addresses
    (a, out); params svdvals (n_rows, n_cols[, wide]), qr_r (n_rows, n_cols). Returns n_cols. The table call runs
    with the GIL released (the qr_r operand's owned copy too: the binding made it under the GIL)."""
    if len(a) != 2:
        raise Error("linalg native ABI: invalid " + ("svdvals" if op == 30 else "qr_r") + " address count")
    if op == 30:
        if len(p) != 2 and len(p) != 3:
            raise Error("svdvals: params must contain 2 or 3 values (n_rows, n_cols[, wide]), got " + String(len(p)))
        var wide = len(p) == 3 and p[2] != 0
        svdvals_device_at_into(a[0], p[0], p[1], wide, f32_ptr(a[1]))
        return p[1]
    if len(p) != 2:
        raise Error("qr_r: params must contain 2 values (n_rows, n_cols), got " + String(len(p)))
    var operand = read_f32(a[0], max(0, p[0] * p[1]))
    qr_r_device_into(operand, p[0], p[1], f32_ptr(a[1]))
    _ = operand^
    return p[1]


def linalg_native_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                     result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if result == 0 or nf != 0:
            raise Error("linalg native ABI: invalid result or scalar span")
        var a = native_descriptor_words(aa, na)
        var p = native_descriptor_words(pp, np)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[0] = linalg_native_operation(op, a, p)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct LinalgNativeTable(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(LINALG_NATIVE_ABI_NAME)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(linalg_native_v1)


comptime LINALG_NATIVE_TABLE = SharedSlot[LinalgNativeTable, ("MojolearnLinalgNativeTableIdenticalV3" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnLinalgNativeTableFastV3")]
