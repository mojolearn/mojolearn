# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Linalg engine operations carried by the shared native descriptor transport.
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report
from checks.numerics import GLOBAL_NUMERIC_MODE
from gemm.contract import GEMM_NUMERICAL_PROFILE_VERSION, LOWBIT_PROFILE_VERSION, INT15_PROFILE_VERSION
from gemm.host.linalg_native import gemm_native, gemm_bf16_native, gemm_int8_native, quantize_int8_native, dequantize_int8_native, gemm_int15_native, quantize_int15_native, dequantize_int15_native, to_bf16_native, from_bf16_native, from_f16_native
from gemm.host.gemm_stack_host import gemm_stack_host_run
from gemm.host.mx_host import mx_pack_native, mx_unpack_native  # lane w946
from gemm.stack_axes import stack_request_axes
from core.shared_slot import SharedSlot
from core.hostptr import f32_ptr, read_f32
from x_decomp.linalg_host_impl import qr_r_host_run, svdvals_host_at_run, cholesky_factor_host_run, cholesky_solve_host_run
from cholesky.host.chol_oracle import CholHostFactor, chol_host_jitter_pinned
from cholesky.host.trsm_host import solve_triangular_host_run
from core.hostptr import f64_ptr
from std.memory import bitcast, alloc

from gemm.linalg_native_abi import LINALG_NATIVE_ABI_NAME  # the leaf (moved unchanged, split-stack-linalg)
comptime LINALG_NATIVE_OPERATION_COUNT = 42  # lane w946: 40, 41 block-scaled FP8 / FP4; lane w705b: 39 gemm_stack; lane typed-core-L8 wave 4e: 30 svdvals, 31 qr_r (host addresses); wave 4f: 32-34 Cholesky (host image); lane XG-A wave 7b: 35-37 two-phase load / on loaded / free; lane w530-t6: 38 trsm (linalg.solve_triangular)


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
    # Operation 15 is retired: `gemm_fused` (the Apple fast epilogue arm, refused in every build) was deleted
    # 2026-12-16 (recoverable at 83a4028f3c); the number is not reused and falls to "unknown".
    if op == 30 or op == 31:
        return linalg_decomp_host_address(op, a, p)
    if op >= 32 and op <= 34:
        return linalg_chol_host_address(op, a, p)
    if op >= 35 and op <= 37:
        return linalg_loaded_host_address(op, a, p)
    if op == 38:
        return linalg_trsm_address(a, p)
    if op == 39:
        # lane w705b: linalg.matmul of a stack (gemm/stack_axes.mojo has the layout, on both columns)
        var axes = stack_request_axes(a, p)
        gemm_stack_host_run(f32_ptr(a[0]), f32_ptr(a[1]), f32_ptr(a[2]), p[0], p[1], p[2], p[3], axes)
        return 0
    if op == 40:
        return mx_pack_native(a, p)  # lane w946: the layouts of 40 and 41 are x_decomp/linalg_ops_lowbit_run.mojo's
    if op == 41:
        return mx_unpack_native(a, p)
    if op >= 16 and op <= 29:
        # lane vdf-linalg4: the training device-array operations exist on the GPU sets only (no device array
        # exists in a CPU process; device="cpu" with one is refused in the door before this).
        raise Error("RuntimeError: mojolearn.linalg: training device arrays need a GPU installation")
    raise Error("linalg native ABI: unknown operation")


def linalg_decomp_host_address(op: Int, a: List[Int], p: List[Int]) raises -> Int:
    """Ops 30 svdvals and 31 qr(mode='r') (lane typed-core-L8 wave 4e): the bodies of
    bindings/_mojolearn_linalg_host.mojo `svdvals_binding` / `qr_r_binding` (the same kernels, the same order).
    Addresses (a, out); params svdvals (n_rows, n_cols[, wide]), qr_r (n_rows, n_cols). Returns n_cols."""
    if len(a) != 2:
        raise Error("linalg native ABI: invalid " + ("svdvals" if op == 30 else "qr_r") + " address count")
    if op == 30:
        if len(p) != 2 and len(p) != 3:
            raise Error("svdvals: params must contain 2 or 3 values (n_rows, n_cols[, wide]), got " + String(len(p)))
        var wide = len(p) == 3 and p[2] != 0
        svdvals_host_at_run(a[0], p[0], p[1], wide, f32_ptr(a[1]))
        return p[1]
    if len(p) != 2:
        raise Error("qr_r: params must contain 2 values (n_rows, n_cols), got " + String(len(p)))
    var operand = read_f32(a[0], p[0] * p[1])
    qr_r_host_run(operand, p[0], p[1], f32_ptr(a[1]))
    _ = operand^
    return p[1]


def linalg_trsm_address(a: List[Int], p: List[Int]) raises -> Int:
    """Op 38 (lane w530-t6): linalg.solve_triangular's substitution on host addresses. Addresses (a, b, x_out),
    params (n, nrhs, lower, trans, unit_diagonal); returns 0. The CPU column's body (the GPU column's table calls
    cholesky/estimator.mojo `solve_triangular_device` with the same words and the same range refusal). The entry made
    every user-facing refusal before this."""
    if len(a) != 3 or len(p) != 5:
        raise Error("linalg native ABI: trsm takes 3 addresses (a, b, x) and 5 params (n, nrhs, lower, trans, unit)")
    var n = p[0]
    var nrhs = p[1]
    _chol_solve_extent(n, nrhs)
    solve_triangular_host_run(a[0], a[1], a[2], n, nrhs, p[2] != 0, p[3] != 0, p[4] != 0)
    return 0


def _f64_word(word: Int) -> Float64:
    """A binary64 value carried as its bit pattern in the integer span."""
    return bitcast[DType.float64](Int64(word))


def linalg_chol_host_address(op: Int, a: List[Int], p: List[Int]) raises -> Int:
    """Ops 32 factor, 33 solve, 34 profile jitter (lane typed-core-L8 wave 4f): the bodies of
    bindings/_mojolearn_linalg_host.mojo's former `cholesky_factor_binding` / `cholesky_solve_binding` /
    `cholesky_profile_jitter_binding` (the same kernels, the same refusals, the same order). Floats cross as
    binary64 bit patterns. 32: addresses (a, l_out, scalars_out), params (n, jitter bits); returns info.
    33: addresses (l, b, x_out), params (n, nrhs, info, nb, logdet bits, jitter bits); returns 0.
    34: address (one float64 word, written), no params; returns 0."""
    if op == 34:
        if len(a) != 1 or len(p) != 0 or a[0] == 0:
            raise Error("linalg native ABI: cholesky_profile_jitter takes one float64 word")
        f64_ptr(a[0]).unsafe_store(0, Float64(chol_host_jitter_pinned()))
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
        # p[2] (linalg.cholesky / cho_factor only, audit w530-t6a): SciPy's check_finite; 0 skips the finite scan
        var info = cholesky_factor_host_run(source, n, Float32(_f64_word(p[1])), f32_ptr(a[1]), f64_ptr(a[2]),
                                            len(p) < 3 or p[2] != 0)
        _ = source^
        return info
    if len(p) != 6 and len(p) != 7:
        raise Error("cholesky_solve: params must contain 6 values (n, nrhs, info, nb, logdet, jitter) and an optional "
                    + "check_finite, got "
                    + String(len(p)))
    var n = p[0]
    var nrhs = p[1]
    _chol_solve_extent(n, nrhs)
    var l = read_f32(a[0], n * n)
    var b = read_f32(a[1], n * nrhs)
    var factor = CholHostFactor(l^, n, p[2], Float32(_f64_word(p[4])), p[3], Float32(_f64_word(p[5])))
    # p[6] (linalg.cho_solve only, audit w530-t6a): SciPy's check_finite; 0 skips the right-hand side's NaN scan
    cholesky_solve_host_run(factor, b, n, nrhs, f32_ptr(a[2]), len(p) < 7 or p[6] != 0)
    _ = factor^
    _ = b^
    return 0


struct LinLoaded(Movable):
    """The copies of one two-phase call (op 35): qr_r's operand, or the Cholesky solve's L and B (float32)."""
    var first: List[Float32]
    var second: List[Float32]

    def __init__(out self, var first: List[Float32], var second: List[Float32]):
        self.first = first^
        self.second = second^


comptime LinLoadedPtr = MutPointer[LinLoaded, MutUntrackedOrigin]


def _chol_solve_extent(n: Int, nrhs: Int) raises:
    """Op 33's range refusal, before its copies (the former export's words)."""
    if n < 1 or n > 46340 or nrhs < 1 or nrhs > 1073741824 // n:
        raise Error("cholesky_solve: n must be in [1, 46340] and nrhs in [1, 2^30 / n], got n=" + String(n)
                    + " nrhs=" + String(nrhs))


def linalg_loaded_host_address(op: Int, a: List[Int], p: List[Int]) raises -> Int:
    """Ops 35 load, 36 on loaded, 37 free (lane XG-A, wave 7b; the GIL-window decision, option (a)): the two-phase
    form of 31 qr(mode='r') and 33 cholesky_solve, whose by-name exports copied their inputs with the GIL HELD and
    computed released. 35, called with the GIL held: addresses (first, second, handle out), params (target 31 or 33,
    then the target's own params: qr_r (n_rows, n_cols); cholesky_solve (n, nrhs)): the target's checks before its
    copies and the copies, in its order and sizes, into a `LinLoaded` this image allocates; the handle written;
    returns 0. 36, released: addresses (handle, then the target's own addresses), params (target, then the target's
    own params): the rest of the target over the copies; returns what the target returns. 37: address (handle),
    no params: the copies and the handle released (0: nothing); returns 0."""
    if op == 37:
        if len(a) != 1 or len(p) != 0:
            raise Error("linalg native ABI: invalid free address count")
        if a[0] != 0:
            var slot = LinLoadedPtr(unsafe_from_address=a[0])
            slot.unsafe_deinit_pointee()
            slot.free()
        return 0
    if len(p) < 1 or (p[0] != 31 and p[0] != 33):
        raise Error("linalg native ABI: the two-phase operations take qr_r (31) or cholesky_solve (33)")
    var target = p[0]
    var words = List[Int](capacity=len(p))
    for i in range(1, len(p)):  # small-loop(the target's parameter words, at most 6)
        words.append(p[i])
    if op == 35:
        if len(a) != 3 or a[2] == 0:
            raise Error("linalg native ABI: invalid load address count")
        if len(words) != 2:
            if target == 31:
                raise Error("qr_r: params must contain 2 values (n_rows, n_cols), got " + String(len(words)))
            raise Error("linalg native ABI: cholesky_solve's load takes (n, nrhs)")
        if target == 31:
            # op 31's copy (the former export's `read_f32(a, n_rows * n_cols)`, made with the GIL held)
            var operand = read_f32(a[0], words[0] * words[1])
            var slot = alloc[LinLoaded](1)
            slot.unsafe_write(LinLoaded(operand^, List[Float32]()))
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=a[2])[] = Int(slot)
            return 0
        # op 33's range refusal, then its two copies
        _chol_solve_extent(words[0], words[1])
        var l = read_f32(a[0], words[0] * words[0])
        var b = read_f32(a[1], words[0] * words[1])
        var held = alloc[LinLoaded](1)
        held.unsafe_write(LinLoaded(l^, b^))
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=a[2])[] = Int(held)
        return 0
    # op 36
    if len(a) < 1 or a[0] == 0:
        raise Error("linalg native ABI: null load handle")
    var loaded = LinLoadedPtr(unsafe_from_address=a[0])
    if target == 31:
        if len(a) != 3:
            raise Error("linalg native ABI: invalid qr_r address count")
        if len(words) != 2:
            raise Error("qr_r: params must contain 2 values (n_rows, n_cols), got " + String(len(words)))
        qr_r_host_run(loaded[].first, words[0], words[1], f32_ptr(a[2]))
        return words[1]
    if len(a) != 4:
        raise Error("linalg native ABI: invalid cholesky_solve address count")
    if len(words) != 6:
        raise Error("cholesky_solve: params must contain 6 values (n, nrhs, info, nb, logdet, jitter), got "
                    + String(len(words)))
    var n = words[0]
    var nrhs = words[1]
    # (op 35 made op 33's range refusal before its copies; not repeated)
    # L moves into the factor as op 33's copy does (the handle keeps empty Lists for op 37)
    var l = List[Float32]()
    var b = List[Float32]()
    swap(l, loaded[].first)
    swap(b, loaded[].second)
    var factor = CholHostFactor(l^, n, words[2], Float32(_f64_word(words[4])), words[3], Float32(_f64_word(words[5])))
    cholesky_solve_host_run(factor, b, n, nrhs, f32_ptr(a[3]))
    _ = factor^
    _ = b^
    return 0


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


comptime LINALG_NATIVE_TABLE = SharedSlot[LinalgNativeTable, ("MojolearnLinalgHostNativeTableIdenticalV3" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnLinalgHostNativeTableFastV3")]
