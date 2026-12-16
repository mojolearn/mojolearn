# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The words both the half-precision plan (autograd/amp_half.mojo) and its fast-only kernels (autograd/amp_half_fast.mojo)
read: the node's flag bits, the 16-bit encodings and the pointer types. A leaf: it imports the rounding and the column
constants only, so neither of the two files imports the other at module level."""
from std.memory import bitcast

from autograd.amp_ops import AMP_OFF, AMP_BFLOAT16, amp_round_bits
from checks.kernel_matrix import COLUMN_AMD, TARGET_COLUMN

#: The bfloat16 half product is not built on the AMD column: MAX 26.7's `linalg.matmul` over bfloat16 operands
#: instantiates a gemv whose dot (`llvm.amdgcn.fdot2.f32.bf16`) the gfx942 back end cannot select (the compiler
#: aborts: "Cannot select: intrinsic %llvm.amdgcn.fdot2.f32.bf16", release build cpc1-0019, 2026-12-16). Until
#: Modular's kernel builds there, autocast='bfloat16' on AMD takes the first lane's path (autograd/amp.mojo: the
#: same rounded values in float32 words on the float32 kernels); float16 keeps the half kernels.
comptime AMP_HALF_BF16 = TARGET_COLUMN != COLUMN_AMD


@always_inline
def amp_half_kind_here(kind: Int) -> Bool:
    """True when autocast dtype `kind` runs on the half kernels of this build (AMP_HALF_BF16)."""
    comptime if AMP_HALF_BF16:
        return kind != AMP_OFF
    else:
        return kind != AMP_OFF and kind != AMP_BFLOAT16

#: the custom tape tag of a half Linear (beside autograd/amp.mojo AMP_ROUND_TAG 0x414D50)
comptime AMP_HALF_TAG = 0x414D51

#: saved.i4's bits (the node's form)
comptime AMP_HALF_BIAS = 1
comptime AMP_HALF_RELU = 2
comptime AMP_HALF_OUT = 4      # the output is a 16-bit image
comptime AMP_HALF_IN = 8       # the input is a 16-bit image (a half producer's output)
comptime AMP_HALF_XGRAD = 16   # the input wants a gradient

#: a weight image starts on a 256-byte boundary (128 halves): the matrix unit's operand loads are aligned
comptime AMP_HALF_ALIGN = 128

comptime _TPB = 256
comptime _F32P = MutPointer[Float32, MutAnyOrigin]
comptime _U16P = MutPointer[UInt16, MutAnyOrigin]


@always_inline
def amp_half_bits(v: Float32, kind: Int) -> UInt16:
    """The 16-bit encoding of v rounded to autocast's dtype `kind` (amp_round_bits' rounding)."""
    var r = amp_round_bits(bitcast[DType.uint32](v), kind)
    if kind == AMP_BFLOAT16:
        return UInt16(r >> UInt32(16))
    # r holds a binary16 value exactly: its conversion is exact
    return bitcast[DType.uint16](bitcast[DType.float32](r).cast[DType.float16]())


@always_inline
def amp_half_value(b: UInt16, kind: Int) -> Float32:
    """The float32 value of 16-bit encoding b of dtype `kind` (exact)."""
    if kind == AMP_BFLOAT16:
        return bitcast[DType.float32](UInt32(b) << UInt32(16))
    return bitcast[DType.float16](b).cast[DType.float32]()


@always_inline
def amp_halves_words(halves: Int) -> Int:
    """float32 words holding `halves` 16-bit values (at least one)."""
    return max((halves + 1) // 2, 1)
