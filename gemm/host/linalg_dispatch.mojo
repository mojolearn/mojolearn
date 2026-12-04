# SPDX-License-Identifier: Apache-2.0
# Linalg engine operations carried by the shared native descriptor transport.
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report
from checks.numerics import GLOBAL_NUMERIC_MODE
from gemm.contract import GEMM_NUMERICAL_PROFILE_VERSION, LOWBIT_PROFILE_VERSION, INT15_PROFILE_VERSION
from gemm.host.linalg_native import gemm_native, gemm_bf16_native, gemm_int8_native, quantize_int8_native, dequantize_int8_native, gemm_int15_native, quantize_int15_native, dequantize_int15_native, to_bf16_native, from_bf16_native, from_f16_native
from gemm.host.linalg_fused_run import gemm_fused_native
from core.shared_slot import SharedSlot
from core.hostptr import f32_ptr, read_f32
from decomposition.linalg_host_impl import qr_r_host_run, svdvals_host_at_run

comptime LINALG_NATIVE_ABI_NAME = "mojolearn.linalg.v1"
comptime LINALG_NATIVE_OPERATION_COUNT = 32  # lane typed-core-L8 wave 4e: 30 svdvals, 31 qr_r (host addresses)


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
    if op == 15:
        # lane dw-decomp (2026-11-21): `gemm_fused` (the Apple fast epilogue
        # arm, MOJOLEARN_AFN_GEMM_EPILOGUE) joins the table, so the public door
        # calls no Python entry. A build without the arm refuses it in words.
        if len(a) != 5:
            raise Error("linalg native ABI: invalid gemm_fused address count")
        return gemm_fused_native(a, p)
    if op == 30 or op == 31:
        return linalg_decomp_host_address(op, a, p)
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
