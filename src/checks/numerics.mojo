# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""What may vary between backends, and what may not."""

from std.sys.compile import is_defined
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.package_profile import identical_mode_enabled
# The numeric seams below read the rows of the mode policy table, never the
# mode as a whole: `not ROW_X` is the constant `GLOBAL_NUMERIC_MODE ==
# NUMERIC_IDENTICAL` in an identical build and in the legacy fast build, so
# each seam compiles the arm it always did (checks/mode_policy.mojo).
from checks.mode_policy import ROW_CONTRACT_FREE, ROW_FLUSH_OFF, ROW_VENDOR_MATH



def _checked_numeric_mode() -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration"
    comptime if identical_mode_enabled():
        return NUMERIC_IDENTICAL
    return NUMERIC_FAST


comptime GLOBAL_NUMERIC_MODE = _checked_numeric_mode()


comptime PIN_DETERMINISM = GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL

comptime PIN_CROSS_VENDOR = GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL


def numeric_mode_name() -> String:
    """The build's tier, for every banner that prints one."""
    comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
        return String("IDENTICAL")
    return String("FAST")


comptime NUMERIC_FAST = 0

comptime NUMERIC_IDENTICAL = 1


@fieldwise_init
struct NumericMode(Copyable, Movable):
    """The mode, plus the resolved value of every numeric row."""

    var mode: Int

    @staticmethod
    def default() -> Self:
        """Return the distribution's default numeric mode."""
        # (was `GLOBAL_NUMERIC_MODE if NATIVE_PACKAGE else NUMERIC_FAST`; NATIVE_PACKAGE was always False outside the
        # deleted native Mojo package, so every build answered NUMERIC_FAST here, as it still does)
        return Self(NUMERIC_FAST)

    def deterministic_flush(self) -> Bool:
        """NUMERIC ROW."""
        return PIN_DETERMINISM

    def fixed_replication(self) -> Bool:
        """NUMERIC ROW, and it LOOKS like a scheduling row, which is the whole reason this file exists."""
        return self.mode == NUMERIC_IDENTICAL

    def free_block_shape(self) -> Bool:
        """SCHEDULING ROW."""
        return True




from std.memory import bitcast
from std.sys import llvm_intrinsic
from std.sys._assembly import inlined_assembly
from std.sys.info import is_amd_gpu, is_apple_gpu, is_nvidia_gpu


# NVIDIA rounding-mode PTX arithmetic, one place for every caller
# (lane nvvm-intrinsics-ptx, 2026-11-12). The LLVM inside Mojo 1.2 no longer
# knows `llvm.nvvm.mul.rn.{f,ftz.f,d}` ("could not find LLVM intrinsic"), so
# these emit the same PTX instructions those intrinsics lowered to, as inline
# assembly on f32 (`f`) / f64 (`d`) registers. Same instruction, same bits.
# The `.rn` modifier is what keeps ptxas from fusing a product into a
# neighbouring add (PTX ISA, `mul`/`fma`); the identity guards depend on it,
# never on LLVM's fp-contraction setting. Call only in code compiled for an
# NVIDIA GPU (every caller sits under an `is_nvidia_gpu()` or NVIDIA-only
# comptime branch).
# TOMBSTONE: MOJOLEARN_IDN_NV_MUL_RN_ASM_OLD (NOISE: NV L40S A/B nvc-ab-20261124T070727Z-69dac2, 30 cells, median 1.01, 0.83..1.11) deleted 2026-11-24 by lane/ab-outcome-1; code recoverable at d81b6ba708.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_IDN_NV_MUL_RN_ASM_OLD.ab-outcome-1.patch


@always_inline
def nv_fma_rn_f32(a: Float32, b: Float32, c: Float32) -> Float32:
    """PTX `fma.rn.f32` (`a*b + c`, one rounding)."""
    return inlined_assembly[
        "fma.rn.f32 $0, $1, $2, $3;", Float32, constraints="=f,f,f,f", has_side_effect=False
    ](a, b, c)


# SCHEDULABLE NVIDIA PRODUCTS (lane fix-nv-mul-rn-via-fma, 2026-11-14, owed
# row `fix-nv-mul-rn-via-fma`). 0.8.55 (0e4de0f46e) spelled the pinned
# product and the hardware flush as the LLVM intrinsics
# `llvm.nvvm.mul.rn.f` / `.d` / `.ftz.f`, which LLVM schedules like any
# arithmetic. Mojo 1.2 dropped them and 62a6577b39 (2026-11-12) moved every
# site to `mul.rn` inline asm (deleted 2026-11-24), which LLVM cannot schedule, hoist or combine
# around: one opaque block per cell per feature in the distance tile, per
# step in the GEMM and attention chains, per `ftz` and per `identical_mul`
# in every NVIDIA identical kernel. NV-only regression on record (L40S,
# AMD flat): hdbscan taxi fit 423 (0.8.55) -> 552 ms (4c2340386abc).
# The kernels spell the same IEEE results with the fma intrinsics that
# Mojo 1.2 still knows (the asm B arm is gone, see the TOMBSTONE below).
# Why the bits are the same, every word:
#   mul.rn(a, b) == fma.rn(a, b, -0.0): fma forms the EXACT product and
#     adds -0.0, which leaves every nonzero exact value unchanged, then
#     rounds once: RN(a*b), the multiply's result, including overflow and
#     gradual underflow (neither form flushes). An exact zero product keeps
#     its sign: +0 + -0 = +0 and -0 + -0 = -0 under round-to-nearest (a +0.0
#     addend would turn -0 into +0, so the addend must be -0.0). Inf stays
#     inf; 0*inf and NaN inputs give NaN in both (NaN payloads are refused
#     by the contract, IDENTITY_PATHS row 39).
#   mul.rn.ftz(x, 1.0) == fma.rn.ftz(x, 1.0, -0.0): a subnormal x is
#     flushed to its signed zero on input in both, and that zero plus -0.0
#     keeps the sign as above; a normal x times one is exact, so there is
#     no rounding at all and the fma.ftz smallest-normal boundary (it flushes
#     a tiny EXACT result before rounding; see pinned_distance_tile `_rt_step`)
#     cannot arise: the exact result is x itself, never a tiny inexact value.
#     Only the by-one form is equivalent; a general `mul.rn.ftz(a, b)` is not
#     rewritten.
#   f64: as f32, `fma.rn.d` with a -0.0 addend.
# The `.rn` intrinsics keep the product out of contraction exactly as
# 0.8.55's `mul.rn` intrinsics did (LLVM may canonicalize either to the same
# unflagged `fmul`).
# WRONG for the products (w73-signal / w73a-signal, 2026-12-14): that unflagged `fmul` IS contracted by the
# NVPTX backend; the products are asm `mul.rn` again (below). Only the flush by one keeps this spelling.
# -0.0 is built from its bit pattern (a local bitcast, folded by LLVM to the
# constant) so no literal handling can drop the sign.
# TOMBSTONE: MOJOLEARN_IDN_NV_MUL_RN_ASM_OLD (NOISE: NV L40S A/B nvc-ab-20261124T070727Z-69dac2, 30 cells, median 1.01, 0.83..1.11) deleted 2026-11-24 by lane/ab-outcome-1; code recoverable at d81b6ba708.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_IDN_NV_MUL_RN_ASM_OLD.ab-outcome-1.patch


# THE PRODUCTS ARE WITHDRAWN FROM THE BLOCK ABOVE (audit lane w73a-signal, 2026-12-14): the fma spelling of a
# pinned product is not contraction-proof, for float32 exactly as for float64 (the float64 note below has the
# mechanism and the evidence, GPU job nvc1-0003 signal_check). The only type asymmetry in LLVM's NVPTX intrinsic
# combine is the ftz condition: `nvvm.fma.rn.d` becomes `llvm.fma.f64` under any ftz setting, `nvvm.fma.rn.f`
# becomes `llvm.fma.f32` when the kernel's float32 denormal mode is IEEE, which ours is (identical NVIDIA PTX
# carries plain `mul.f32` / `add.f32` with no `.ftz`; tools/ops/ptx_contract.py rewrites them to `.rn`). Then
# `fma(a, b, -0.0)` folds to `fmul` and the NVPTX backend fuses it with the add it feeds. The float32 column held
# so far only where the product is flushed before the add (`ftz(identical_mul(...))`: the flush intrinsic sits
# between the product and the add); a bare pinned product into an add (gbdt pair_logit_group's `fv_local +
# identical_mul(...)`, a GPU kernel; IDENTITY_PATHS "a bare a*b+c is a defect") may fuse on NVIDIA alone. So the
# float32 product is PTX `mul.rn.f32` as inline assembly too, 62a6577b39's helper word for word. The flush by
# one keeps its fma spelling: `nvvm.fma.rn.ftz.f` is mapped to the generic fma only in an ftz kernel (ours are
# not), so it stays the PTX `fma.rn.ftz.f32` instruction, and `x * 1` is exact (nothing to fuse). Cost: the
# MOJOLEARN_IDN_NV_MUL_RN_ASM_OLD A/B timed these asm products as NOISE (L40S, 30 cells, median 1.01); the GEMM,
# attention and distance chains do not call this helper (their steps are `nv_fma_rn_f32` and the flush by one).
# Bits change on the NVIDIA column only, onto the host column's words, wherever a product used to fuse.
@always_inline
def nv_mul_rn_kernel_f32(a: Float32, b: Float32) -> Float32:
    """PTX `mul.rn.f32` (one rounding, never fused into a neighbouring add); see above."""
    return inlined_assembly[
        "mul.rn.f32 $0, $1, $2;", Float32, constraints="=f,f,f", has_side_effect=False
    ](a, b)


# THE FLOAT64 PRODUCT IS PTX `mul.rn.f64` ITSELF (lane w73-signal, 2026-12-14). The schedulable
# `llvm.nvvm.fma.rn.d(a, b, -0.0)` spelling did not hold the pin: LLVM's NVPTX intrinsic combine maps
# `nvvm.fma.rn.d` to the generic `llvm.fma.f64` (no rounding-mode or ftz meaning to keep), and InstCombine
# folds `fma(x, y, -0.0)` to a plain `fmul x, y`; with fusion allowed on the GPU target that `fmul` is selected
# as `mul.f64` (no `.rn`) and fused with its neighbouring `fadd` / `fsub` into one `fma` (by LLVM's DAG combine
# or by ptxas). The f64 body of a sum of two products (core/d64_words.mojo `dadd(dmul, dmul)`, every `cw_mul` /
# `cw_abs2` in signal/design_words.mojo) then rounded once on NVIDIA and twice on the host: GPU job nvc1-0003
# signal_check, cheby1 bandpass, the bilinear step's `cw_div` (the real part rr - ii and the divisor
# re^2 + im^2) gave one pole pair's real part one ulp below the host's (digital zpk words 22 and 26, sos word
# 12), while the analog zpk matched. Inline assembly is opaque to both rewrites and `.rn` is never fused by
# ptxas, so the product rounds by itself on NVIDIA as `pinned_mul_f64` does on the host (arithmetic fence),
# AMD (`v_mul_f64` asm) and Apple (soft binary64). Cost: the removed MOJOLEARN_IDN_NV_MUL_RN_ASM_OLD A/B timed
# this asm form (with the f32 ones) as NOISE (30 cells, median 1.01); the f32 product is asm too (above).
# Bits change on the NVIDIA column only, onto the host column's words.
@always_inline
def nv_mul_rn_kernel_f64(a: Float64, b: Float64) -> Float64:
    """PTX `mul.rn.f64` (one rounding, never fused into a neighbouring add); see above."""
    return inlined_assembly[
        "mul.rn.f64 $0, $1, $2;", Float64, constraints="=d,d,d", has_side_effect=False
    ](a, b)


@always_inline
def nv_flush_by_one_kernel(x: Float32) -> Float32:
    """The hardware flush `mul.rn.ftz.f32 x, 1.0` as `fma.rn.ftz.f32(x, 1.0, -0.0)`, schedulable; see above."""
    var neg_zero = bitcast[DType.float32](UInt32(0x80000000))
    return llvm_intrinsic["llvm.nvvm.fma.rn.ftz.f", Float32, has_side_effect=False](
        x, Float32(1.0), neg_zero
    )


def ftz(x: Float32) -> Float32:
    """IDENTITY_PATHS row 10's construction: the denormal policy.

    lane/amd-step-time (2026-09-24): in code compiled FOR an AMD GPU the
    same function is spelled as one `v_cmp_class_f32` (mask 0x90, the two
    subnormal classes) and a select of the signed zero, the spelling the GEMM
    seam already ships on AMD (`gemm_identical._ftz_class`, 2026-09-18). It
    returns the same word for every input: a subnormal becomes its signed
    zero, everything else is returned unchanged. Host code and every other
    target keep the integer spelling. MEASURED on an MI300X at the T3 shape:
    lean B4 step 0.896 -> 0.819 s, optimizer step 57.5 -> 52.6 s, the replay
    of steps 101..103 PASS against the H100 chain and 10 identity lanes
    IDENTICAL. `-D MOJOLEARN_FTZ_NO_CLASS=1` is the revert arm."""
    comptime if not ROW_FLUSH_OFF and not is_defined["MOJOLEARN_FTZ_NO_CLASS"]() and is_amd_gpu():
        var subnormal = llvm_intrinsic[
            "llvm.amdgcn.class.f32", Bool, has_side_effect=False
        ](x, Int32(0x90))
        var zero = bitcast[DType.float32](bitcast[DType.uint32](x) & UInt32(0x80000000))
        return zero if subnormal else x
    # ONE Apple spelling (lane/apple2-merged, 2026-09-28): cluster-apple2's
    # floating comparison. ann-apple2's one-exponent-test integer spelling
    # (bc3c22c03) claimed the same word for every input and is gone, so the
    # Apple column has one ftz, not two. `-D MOJOLEARN_FTZ_FCMP_OFF=1` (or
    # ann's old `-D MOJOLEARN_FTZ_TWO_TEST`) restores the integer spelling
    # below.
    comptime if not ROW_FLUSH_OFF and not is_defined["MOJOLEARN_FTZ_FCMP_OFF"]() and not is_defined["MOJOLEARN_FTZ_TWO_TEST"]() and is_apple_gpu():
        # lane cluster-apple2 (2026-09-28), in code compiled FOR an Apple GPU:
        # `|x| < FLT_MIN` holds exactly for the subnormals and the two zeros
        # (a zero maps to itself), never for a normal, an infinity or a NaN,
        # so the select returns the same word for every input as the integer
        # spelling below. Measured on m4pro-b (1790608687723), digests equal:
        # KMeans 1M x 28 k 1024 1.732 -> 1.500 s, GaussianMixture 1M taxi
        # 2.959 -> 2.871 s (E-step 1115 -> 1044 ms). SHARED: every family's
        # Apple IDENTICAL kernels take it.
        var sz = bitcast[DType.float32](bitcast[DType.uint32](x) & UInt32(0x80000000))
        return sz if abs(x) < Float32(1.17549435082228750797e-38) else x
    # THE HARDWARE FLUSH (lane/neural-net-experiment, 2026-09-30, the S16
    # pass), in code compiled FOR an NVIDIA GPU: `mul.rn.ftz.f32 x, 1.0`.
    # The GEMM seam has spelled its own flush this way since DEVIATION 2706
    # (`gemm_identical._fold_flush[True]`, `_tuned_step`): a binary32 times
    # one is exact, so the instruction's only effect is the `.ftz` flush of
    # a subnormal RESULT to its signed zero, which is this function's
    # definition; a zero keeps its sign, an infinity is unchanged. One
    # instruction where the integer spelling below is six, on every flush
    # of every IDENTICAL kernel on the column (the Mamba-3 backward chains
    # flush twice a step). `tools/probe_ftz_hw.mojo` compares the two
    # spellings over ALL 2^32 words on the device. The one word class the
    # hardware may not return unchanged is a NaN with a payload (the
    # arithmetic unit may return the canonical NaN): the identity contract
    # refuses NaN payloads at every seam that could see one (row 39), and a
    # NaN in a training step is a failed step whatever its payload.
    # `-D MOJOLEARN_FTZ_HW_OFF=1` restores the integer spelling for the A/B.
    # A NaN IS RETURNED UNCHANGED (lane fix-xvendor-conflicts, 2026-10-03):
    # the multiply returns NVIDIA's canonical NaN 0x7FFFFFFF for every NaN,
    # so every output that stores the one quiet NaN word 0x7FC00000 through
    # `ftz` read 0x7FFFFFFF on NVIDIA alone (the 0.8.36 reference
    # recording: x-prep-score-edges, x-prep-select-kbest and
    # x-prep-inverse-transforms, NVIDIA against AMD, Apple and the host).
    # The select keeps the input word for a NaN, so this spelling returns the
    # integer spelling's word for all 2^32 inputs.
    comptime if not ROW_FLUSH_OFF and not is_defined["MOJOLEARN_FTZ_HW_OFF"]() and is_nvidia_gpu():
        # lane fix-nv-mul-rn-via-fma: the same flush as a schedulable fma
        # see nv_flush_by_one_kernel.
        var y = nv_flush_by_one_kernel(x)
        return x if y != y else y
    comptime if not ROW_FLUSH_OFF:
        var b = bitcast[DType.uint32](x)
        if (b & UInt32(0x7F800000)) == UInt32(0) and (
            b & UInt32(0x007FFFFF)
        ) != UInt32(0):
            return bitcast[DType.float32](b & UInt32(0x80000000))
    return x


def identical_mul_add(a: Float32, b: Float32, c: Float32) -> Float32:
    """IDENTITY_PATHS row 9's construction: the contraction pin."""
    comptime if not ROW_CONTRACT_FREE:
        return _fma_f32(a, b, c)
    return a * b + c


def _fma_f32(a: Float32, b: Float32, c: Float32) -> Float32:
    from std.math import fma

    return fma(a, b, c)


def identical_mul(a: Float32, b: Float32) -> Float32:
    """DEVIATION 826 (2026-08-24): the OTHER half of row 9's contraction pin, and it belongs beside `identical_mul_add` rather than in three other directories.

    Under IDENTICAL it is `pinned_mul_f32`. It used to be `fma(a, b, -0.0)`,
    which LLVM folds into a plain contractable product that a following add
    then fused with (lane/pinned-mul-contract-free, 2026-09-26)."""
    comptime if not ROW_CONTRACT_FREE:
        return pinned_mul_f32(a, b)
    return a * b


def identical_mul64(a: Float64, b: Float64) -> Float64:
    """`identical_mul`'s float64 twin: `pinned_mul_f64` under IDENTICAL, `a * b` otherwise."""
    comptime if not ROW_CONTRACT_FREE:
        return pinned_mul_f64(a, b)
    return a * b


# THE PINNED PRODUCT (IDENTITY_PATHS row 9, lane/pinned-mul-contract-free,
# 2026-09-26). `pinned_mul_f32(a, b)` / `pinned_mul_f64(a, b)` are the
# correctly rounded product `a*b`, bit for bit, as a value no code generator
# can fuse into a neighboring add or subtract, whatever contraction mode the
# build uses. `fma(a, b, -0.0)` is NOT that: LLVM folds it to `fmul contract`
# and the backend then fuses that fmul with the add it feeds. The spelling is
# per target, each one checked in that target's own output (the probes:
# ~/mojolearn-evidence/pinned-mul-contract-free/probes/):
#   host CPU (arm64, x86-64): `llvm.arithmetic.fence(a * b)`; the fence is a
#     no-op in the machine code and a wall to contraction (arm64 `fmul`+`fadd`,
#     x86-64-v3 `vmulss`+`vaddss`). It also stops the vectorizer where a pinned
#     product sits in a loop: a host speed cost, never a bit.
#   AMD GPU: the instruction itself, `v_mul_f32` / `v_mul_f64` as inline asm
#     on VGPRs. The fence was the first spelling and gfx942 codegen refused it
#     on a uniform value ("illegal VGPR to SGPR copy", a row-norm kernel).
#   NVIDIA: PTX `mul.rn` as inline asm (`nv_mul_rn_kernel_f32` / `nv_mul_rn_kernel_f64` above; the
#     fma.rn(a, b, -0.0) spelling of 2026-11-14 was folded and fused, 2026-12-14). A fenced `fmul`
#     reaches PTX as a plain `mul.f32`, which ptxas may still fuse with an
#     `add.f32`; the `.rn` modifier forbids that (PTX ISA, `mul`).
#   Apple GPU: `llvm.fma(a, b, -0.0)` called WITHOUT fast-math flags; LLVM
#     folds it to an fmul without `contract`, which the Metal compiler does
#     not fuse (measured on an M4: 0 of 65536 fused, `a*b + c` 65506). The
#     Metal compiler service crashes on `llvm.arithmetic.fence`.
@always_inline
def pinned_mul_f32(a: Float32, b: Float32) -> Float32:
    """`a*b`, correctly rounded, never fused into a neighbor. See above."""
    comptime if is_nvidia_gpu():
        # PTX `mul.rn` inline asm (w73-signal / w73a-signal); see nv_mul_rn_kernel_f32.
        return nv_mul_rn_kernel_f32(a, b)
    elif is_amd_gpu():
        return inlined_assembly[
            "v_mul_f32 $0, $1, $2", Float32, constraints="=v,v,v", has_side_effect=False
        ](a, b)
    elif is_apple_gpu():
        return llvm_intrinsic["llvm.fma.f32", Float32, has_side_effect=False](
            a, b, Float32(-0.0)
        )
    else:
        return llvm_intrinsic[
            "llvm.arithmetic.fence.f32", Float32, has_side_effect=False
        ](a * b)


@always_inline
def pinned_mul_f64(a: Float64, b: Float64) -> Float64:
    """`pinned_mul_f32`'s float64 twin (no Apple GPU arm: Metal has no float64)."""
    comptime if is_nvidia_gpu():
        # PTX `mul.rn` inline asm (w73-signal / w73a-signal); see nv_mul_rn_kernel_f64.
        return nv_mul_rn_kernel_f64(a, b)
    elif is_amd_gpu():
        return inlined_assembly[
            "v_mul_f64 $0, $1, $2", Float64, constraints="=v,v,v", has_side_effect=False
        ](a, b)
    elif is_apple_gpu():
        return llvm_intrinsic["llvm.fma.f64", Float64, has_side_effect=False](
            a, b, Float64(-0.0)
        )
    else:
        return llvm_intrinsic[
            "llvm.arithmetic.fence.f64", Float64, has_side_effect=False
        ](a * b)




def portable_expf(x: Float32) -> Float32:
    """`expf` as one arithmetic."""
    from std.math import floor
    from std.memory import bitcast

    if x != x:  # NaN propagates untouched
        return x
    if x > Float32(88.722835):
        return bitcast[DType.float32](UInt32(0x7F800000))  # +inf
    if x < Float32(-87.33655):
        return Float32(0.0)

    # ONE rounding, written out: `x * log2(e) + 0.5` is what every default
    # (contract=fast) build fused this pair into, so the explicit fma keeps
    # those bits and makes them independent of the contraction mode
    # (lane/explicit-fma-contract-proof, 2026-09-26).
    var t = _fma_f32(x, Float32(1.4426950408889634), Float32(0.5))
    var zf = floor(t)  # exact
    # Int32, not Int: |zf| <= 129 here, and a 64-bit integer is emulated on
    # Apple's GPU (lane/apple-identical-neural, 2026-09-27; same values).
    var k = Int32(zf)
    var r = _fma_f32(zf, Float32(-0.693359375), x)
    r = _fma_f32(zf, Float32(2.12194440e-4), r)

    var q = Float32(1.9875691500e-4)
    q = _fma_f32(q, r, Float32(1.3981999507e-3))
    q = _fma_f32(q, r, Float32(8.3334519073e-3))
    q = _fma_f32(q, r, Float32(4.1665795894e-2))
    q = _fma_f32(q, r, Float32(1.6666665459e-1))
    q = _fma_f32(q, r, Float32(5.0000001201e-1))
    var r2 = r * r
    var y = _fma_f32(q, r2, r)
    y = y + Float32(1.0)

    var k1 = k >> 1
    var k2 = k - k1
    y = y * bitcast[DType.float32](UInt32((k1 + 127) << 23))
    # Pinned: every `portable_expf(..) + 1` caller (sigmoid, silu, tanh,
    # softplus) had this exact power-of-two scaling fused into its add by the
    # default build (lane/pinned-mul-contract-free, 2026-09-26).
    y = pinned_mul_f32(y, bitcast[DType.float32](UInt32((k2 + 127) << 23)))
    if y < Float32(1.1754943508222875e-38):
        return Float32(0.0)
    return y


def portable_logf(x_in: Float32) -> Float32:
    """`logf` as one arithmetic."""
    from std.memory import bitcast

    var x = x_in
    if x != x:
        return x
    if abs(x) < Float32(1.1754943508222875e-38):
        x = Float32(0.0)
    if x == Float32(0.0):
        return bitcast[DType.float32](UInt32(0xFF800000))  # -inf
    if x < Float32(0.0):
        return bitcast[DType.float32](UInt32(0x7FC00000))  # quiet NaN
    if x == bitcast[DType.float32](UInt32(0x7F800000)):
        return x  # +inf

    var bits = rebind[UInt32](x.to_bits())
    var e = Int((bits >> 23) & UInt32(0xFF)) - 126
    var m = bitcast[DType.float32](
        (bits & UInt32(0x007FFFFF)) | UInt32(0x3F000000)
    )
    if m < Float32(0.7071067811865476):
        e -= 1
        m = m + m
    var t = m - Float32(1.0)
    return _cephes_logf_core(t, e)


def _cephes_logf_core(t: Float32, e: Int) -> Float32:
    """The Cephes logf mantissa polynomial and exponent re-entry, ONE source for two callers: `portable_logf` (t = m - 1 on [sqrt(1/2), sqrt(2)), e the unbiased exponent) and `portable_log1pf`'s small-x branch (t = x itself, e = 0, DEVIATION 742)."""
    var z = t * t

    var p = Float32(7.0376836292e-2)
    p = _fma_f32(p, t, Float32(-1.1514610310e-1))
    p = _fma_f32(p, t, Float32(1.1676998740e-1))
    p = _fma_f32(p, t, Float32(-1.2420140846e-1))
    p = _fma_f32(p, t, Float32(1.4249322787e-1))
    p = _fma_f32(p, t, Float32(-1.6668057665e-1))
    p = _fma_f32(p, t, Float32(2.0000714765e-1))
    p = _fma_f32(p, t, Float32(-2.4999993993e-1))
    p = _fma_f32(p, t, Float32(3.3333331174e-1))

    var tz = t * z
    # Pinned (audit w96a-numerics, 2026-12-14, contraction census): `tz * p` is the addend of the fma chain that ends
    # in `t + y`; a backend that fuses through an fma chain (LLVM's fadd(fma(a, b, fma(c, d, x*q)), g) fold) would
    # round it once. No census site shows it fused today, so the words do not move; the pin keeps it no compiler's
    # choice. `tz = t * z` only feeds this product.
    var y = pinned_mul_f32(tz, p)
    var ef = Float32(e)  # exact, |e| <= 150
    y = _fma_f32(ef, Float32(-2.12194440e-4), y)
    y = _fma_f32(Float32(-0.5), z, y)
    var r = t + y
    r = _fma_f32(ef, Float32(0.693359375), r)
    return r


def identical_exp(x: Float32) -> Float32:
    """Row 12's seam call."""
    comptime if not ROW_VENDOR_MATH:
        return portable_expf(x)
    from std.math import exp

    return exp(x)


def identical_log(x: Float32) -> Float32:
    """Row 12's seam call, `log` side."""
    comptime if not ROW_VENDOR_MATH:
        return portable_logf(x)
    from std.math import log

    return log(x)




# MOJOLEARN_NUMERICS_FAST_SQRT_COMPTIME_STEP: PROMOTED 2026-11-18 (lane fx-verdicts). The comptime candidate step is the
# one form on every vendor and the host column (the run-time `for k in range(4)` chain, its old path, is deleted:
# tombstone below). Evidence, NVIDIA L40S, wheel d652a4b0a1 and its B set, base and arm back to back
# in one job, one run per arm: A/B ab2 (host c6dd9ebea3e3, 36 cells): digests and quality equal on all 36; arm/base
# geomean 0.973; hdbscan taxi fit 561 -> 450 ms (0.80), knn taxi 32.99 -> 27.76 (0.84), knn-reg taxi 18.94 -> 16.16
# (0.85), ann-refine taxi 28.08 -> 24.40 (0.87), knn-clf taxi 19.64 -> 17.27 (0.88), knn taxi 300,000 rows (neighbour
# shape) 25.74 -> 22.52 (0.87), knn istella 0.93, hdbscan istella 0.95, gpr taxi 0.92, the tree, ALS, STL, ARIMA and
# KDE rows 0.97-1.04; one cell slower: rbf-sampler istella fit 59.88 -> 78.66 ms (1.31; taxi 1.00), whose sqrt work is
# one d x n_components / 2 Box-Muller launch and two host scalars (RE-TIME OWED, one cell). Earlier ab1 (host
# 37f71a6102af, 8 cells, digests equal): bisecting-kmeans istella infer 0.67, randomized-svd taxi 0.89, others
# 0.94-1.00. The function is vendor neutral (no vendor branch): the same code on every column, bits unchanged.
# Limits: NVIDIA only (AGENTS.md part 8); knn covtype (non-board) not run.
# TOMBSTONE: MOJOLEARN_NUMERICS_FAST_SQRT_COMPTIME_STEP_OFF (removed: decided A/B, the comptime step won ab2 2026-11-18
# NVIDIA L40S c6dd9ebea3e3, digests equal on 36 cells, geomean 0.973) deleted 2026-11-23 by lane/ab-prep-neural; code
# recoverable at 4d76a9e16e.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_NUMERICS_FAST_SQRT_COMPTIME_STEP_OFF.patch; record in docs/TOMBSTONES.md.


def portable_sqrtf(x_in: Float32) -> Float32:
    """`sqrtf` as one arithmetic, correctly rounded."""
    from std.memory import bitcast

    var x = x_in
    if x != x:
        return x
    if abs(x) < Float32(1.1754943508222875e-38):
        return Float32(0.0)  # +-0 and subnormals, either sign
    if x < Float32(0.0):
        return bitcast[DType.float32](UInt32(0x7FC00000))
    if x == bitcast[DType.float32](UInt32(0x7F800000)):
        return x
    var scaled_down = False
    if x < bitcast[DType.float32](UInt32(0x0F800000)):  # 2^-96
        x = x * bitcast[DType.float32](UInt32(0x5F800000))  # 2^64
        scaled_down = True
    var bits = rebind[UInt32](x.to_bits())
    var y = bitcast[DType.float32]((bits >> 1) + UInt32(0x1FBD1DF5))
    # Pinned halvings: the default build fused each `0.5 * s` into the next
    # step's `y + x / y` (exact in this range, so the same bits, but a
    # contraction choice all the same; lane/pinned-mul-contract-free).
    y = pinned_mul_f32(Float32(0.5), y + x / y)
    y = pinned_mul_f32(Float32(0.5), y + x / y)
    y = pinned_mul_f32(Float32(0.5), y + x / y)
    var yb = rebind[UInt32](y.to_bits())
    var best = y
    var r_best = abs(_fma_f32(-y, y, x))
    # Default since 2026-11-18 (MOJOLEARN_NUMERICS_FAST_SQRT_COMPTIME_STEP promoted, lane sqrt-comptime-step
    # 2026-11-16; A/B numbers beside the tombstone above; the _OFF loop is deleted). The old run-time
    # `for k in range(4)` with its `k == 0 ...` chain (deleted) was lowered to selects by Mojo 1.0 and to a rotated compare-and-branch loop by Mojo 1.2
    # (pinned_distance_register_tile_kernel, 32 inlined sqrts per thread: 81 -> 119 registers, sm_89 warps per
    # SM 20 -> 16; ~/mojolearn-evidence/kernel-attribution-20261116/ATTRIBUTION.md). Here the candidate offset
    # is a compile-time constant per step (k = 0, 1, 2, 3 -> -1, +1, -2, +2, the same order), so there is no
    # run-time `k` to branch on. Same candidates, same order, same integer add/sub on yb (UInt32 wrap
    # identical), same bitcast, same `abs(_fma_f32(-c, c, x))`, same strict `<` and the same two updates:
    # the result bits were identical to the deleted loop for every input, on every vendor and the host column.
    comptime for k in range(4):
        comptime delta = UInt32(k // 2 + 1)
        var cb: UInt32
        comptime if k % 2 == 0:
            cb = yb - delta
        else:
            cb = yb + delta
        var c = bitcast[DType.float32](cb)
        var r = abs(_fma_f32(-c, c, x))
        var take = r < r_best
        best = c if take else best
        r_best = r if take else r_best
    if scaled_down:
        best = best * bitcast[DType.float32](UInt32(0x2F800000))  # 2^-32
    return best


def portable_cosf(x_in: Float32) -> Float32:
    """`cosf` as one arithmetic: Cephes single-precision cosf over the Cody-Waite reduction's domain |x| < 8192."""
    from std.memory import bitcast

    if x_in != x_in or abs(x_in) == bitcast[DType.float32](UInt32(0x7F800000)):
        return bitcast[DType.float32](UInt32(0x7FC00000))
    return _cephes_sincosf_core(abs(x_in), Float32(1.0), True)


def _cephes_sincosf_core(
    x_abs: Float32, sign_in: Float32, is_cos: Bool
) -> Float32:
    """Cephes single-precision `sinf`/`cosf` from `single/sinf.c`: the octant computation, the three-part Cody-Waite pi/4 reduction and BOTH polynomials, ONE source for two callers (`portable_cosf`, and `portable_sinf` from DEVIATION 820)."""
    from std.math import floor

    var x = x_abs
    var j = Int(floor(x * Float32(1.27323954473516)))
    var yj = Float32(j)
    if (j & 1) != 0:
        j += 1
        yj = yj + Float32(1.0)
    j = j & 7
    x = _fma_f32(yj, Float32(-0.78515625), x)
    x = _fma_f32(yj, Float32(-2.4187564849853515625e-4), x)
    x = _fma_f32(yj, Float32(-3.77489497744594108e-8), x)
    var sign = sign_in
    if j > 3:
        j -= 4
        sign = -sign
    if is_cos and j > 1:
        sign = -sign
    var z = x * x
    var use_sin_poly = j == 1 or j == 2
    if not is_cos:
        use_sin_poly = not use_sin_poly
    var y: Float32
    if use_sin_poly:
        var p = Float32(-1.9515295891e-4)
        p = _fma_f32(p, z, Float32(8.3321608736e-3))
        p = _fma_f32(p, z, Float32(-1.6666654611e-1))
        y = _fma_f32(x * z, p, x)
    else:
        var p = Float32(2.443315711809948e-5)
        p = _fma_f32(p, z, Float32(-1.388731625493765e-3))
        p = _fma_f32(p, z, Float32(4.166664568298827e-2))
        y = _fma_f32(z * z, p, _fma_f32(Float32(-0.5), z, Float32(1.0)))
    return sign * y


def portable_powf(x: Float32, p: Float32) -> Float32:
    """`powf(x, p)` for x > 0 as `exp(p * log(x))` through the two row-12 functions -- the Bayesian bootstrap's `tmp ** bagging_temperature` (`gbdt/gpu_util/kernel/bootstrap.mojo`) is the consumer, and its `tmp` is `-log(u + 1e-20) > 0`."""
    from std.memory import bitcast

    if p == Float32(0.0):
        return Float32(1.0)
    if x != x or p != p:
        return bitcast[DType.float32](UInt32(0x7FC00000))
    if x < Float32(0.0):
        return bitcast[DType.float32](UInt32(0x7FC00000))
    if x == Float32(0.0):
        if p > Float32(0.0):
            return Float32(0.0)
        return bitcast[DType.float32](UInt32(0x7F800000))
    return portable_expf(p * portable_logf(x))


@always_inline
def _pmul64[pinned: Bool](a: Float64, b: Float64) -> Float64:
    """The products of `portable_exp64` / `portable_log64` / `portable_log2_64` / `portable_pow64`. `pinned` (the
    default of those functions, the `identical` tier): `pinned_mul_f64`, unless the build's contraction row is free
    (`identical_mul64`'s rule: never in an identical build). `pinned=False` (the `fast` device forms of
    core/d64_words_fast.mojo): the plain product, free to contract, as those forms ran before 2026-12-14 (audit
    w96a-numerics: the fast route must not pay the identity pins; its bits are free)."""
    comptime if pinned and not ROW_CONTRACT_FREE:
        return pinned_mul_f64(a, b)
    else:
        return a * b


def portable_exp64[pinned: Bool = True](x: Float64) -> Float64:
    """Host and NVIDIA / AMD device (explicit fma and pinned products only; Metal has no float64, so never in an Apple kernel: there `sf64_exp`): `exp` for Float64 as one arithmetic, for the PROBABILITY LINKS -- the sigmoid/softmax CatBoost computes in double (`eval_processing.h:186-226`) and this implementation's `one_vs_all_probabilities` / `multiclass_probabilities` / the Python wrapper's Logloss sigmoid mirror."""
    from std.math import floor, fma
    from std.memory import bitcast

    if x != x:
        return x
    if x > 709.782712893384:
        return bitcast[DType.float64](UInt64(0x7FF0000000000000))  # +inf
    # Below here e^x rounds to 0; from -708.4 down to it the answer is a subnormal, which the second of the two scalings below rounds
    # once. (Lane w867: the bound was -708.3964185322641, so every value from 4.9e-324 to 2.2e-308 was answered as 0, the laws'
    # densities and tails among them. No operation is added: the same one compare.)
    if x < -745.13321910194110842:
        return Float64(0.0)
    # one rounding, as the default contract=fast build fused it (portable_expf's note)
    var k = floor(fma(x, 1.4426950408889634, 0.5))
    var r = fma(k, -6.93145751953125e-1, x)
    r = fma(k, -1.42860682030941723212e-6, r)
    # EVERY PRODUCT PINNED (contraction census, lane w96-numerics, 2026-12-14; box job cpc1-0018). The bare
    # `px * r` fed `qx - px` and the final power-of-two scalings fed every caller's `exp(..) + c`: the x86-64 /
    # arm64 compiler could fuse them (host sites glmm_eval, nlme_free_*, cox_*, AftSteps.sums, PlattHost.value, the
    # seq_wide float64 closures), so the host column's exp rested on the compiler while the device twin
    # (core/d64_words.mojo `_dev_exp64`, now this function) pinned every product. This is that sequence of
    # correctly rounded operations, operation for operation, on every column. (libMojolearnMath's `mojolearn_exp`,
    # tools/ops/portable_math/portable_math.c, is NOT this function: its first step `x*log2e + 0.5` rounds twice.)
    # Bits change on the host column (onto the device columns' words).
    var xx = _pmul64[pinned](r, r)
    var px = fma(1.26177193074810590878e-4, xx, 3.02994407707441961300e-2)
    px = fma(px, xx, 9.99999999999999999910e-1)
    px = _pmul64[pinned](px, r)
    var qx = fma(3.00198505138664455042e-6, xx, 2.52448340349684104192e-3)
    qx = fma(qx, xx, 2.27265548208155028766e-1)
    qx = fma(qx, xx, 2.00000000000000000009e0)
    var y = px / (qx - px)
    y = fma(2.0, y, 1.0)
    var ki = Int(k)
    var k1 = ki >> 1
    var k2 = ki - k1
    y = _pmul64[pinned](y, bitcast[DType.float64](UInt64(k1 + 1023) << 52))
    y = _pmul64[pinned](y, bitcast[DType.float64](UInt64(k2 + 1023) << 52))
    return y


def identical_exp64(x: Float64) -> Float64:
    """The probability links' seam call (host): IDENTICAL routes through `portable_exp64`, FAST is the host stdlib verbatim."""
    comptime if not ROW_VENDOR_MATH:
        return portable_exp64(x)
    from std.math import exp

    return exp(x)


def portable_log64[pinned: Bool = True](x_in: Float64) -> Float64:
    """`log` for Float64 on the host and on NVIDIA / AMD devices (explicit fma, IEEE division and bit work only; Metal has no float64, so never in an Apple kernel) as one arithmetic, the sibling of `portable_exp64` for the same reason (each host libm rounds double log differently in the last bit)."""
    from std.math import fma
    from std.memory import bitcast

    var x = x_in
    if x != x:
        return x
    if x == Float64(0.0):
        return bitcast[DType.float64](UInt64(0xFFF0000000000000))  # -inf
    if x < Float64(0.0):
        return bitcast[DType.float64](UInt64(0x7FF8000000000000))  # nan
    var bits = bitcast[DType.uint64](x)
    if bits == UInt64(0x7FF0000000000000):
        return x  # +inf
    # EVERY PRODUCT PINNED (contraction census, lane w96-numerics, 2026-12-14): `xm * xm` fed `z + c`, and
    # `xm * (z*r / sq)` / `xm * (z*pp / qq)` fed the fma-then-add tail (LLVM folds `fma(a, b, x*q) + c` into
    # `fma(a, b, fma(x, q, c))`), so the host column rested on the compiler's fusion while the device twin
    # (core/d64_words.mojo `_dev_log64`, now this function) pinned every product. Same operations, same order, same
    # constants as that twin and as libMojolearnMath's `mojolearn_log` (built -ffp-contract=off, every product
    # rounded alone). Bits change on the host column (onto the device columns' words).
    var e = 0
    if (bits >> 52) == UInt64(0):
        x = _pmul64[pinned](x, 18014398509481984.0)
        bits = bitcast[DType.uint64](x)
        e = -54
    e += Int((bits >> 52) & UInt64(0x7FF)) - 1022
    var m = bitcast[DType.float64]((bits & UInt64(0x000FFFFFFFFFFFFF)) | UInt64(0x3FE0000000000000))
    comptime SQRTH = 0.70710678118654752440
    var z: Float64
    var y: Float64
    var xm: Float64
    if e > 2 or e < -2:
        if m < SQRTH:
            e -= 1
            z = m - 0.5
            y = fma(0.5, z, 0.5)
        else:
            z = m - 0.5
            z = z - 0.5
            y = fma(0.5, m, 0.5)
        xm = z / y
        z = _pmul64[pinned](xm, xm)
        var r = fma(-7.89580278884799154124e-1, z, 1.63866645699558079767e1)
        r = fma(r, z, -6.41409952958715622951e1)
        var sq = z + -3.56722798256324312549e1
        sq = fma(sq, z, 3.12093766372244180303e2)
        sq = fma(sq, z, -7.69691943550460008604e2)
        z = _pmul64[pinned](xm, _pmul64[pinned](z, r) / sq)
        var ye = Float64(e)
        z = fma(ye, -2.121944400546905827679e-4, z)
        z = z + xm
        z = fma(ye, 0.693359375, z)
        return z
    if m < SQRTH:
        e -= 1
        xm = fma(2.0, m, -1.0)
    else:
        xm = m - 1.0
    z = _pmul64[pinned](xm, xm)
    var pp = fma(1.01875663804580931796e-4, xm, 4.97494994976747001425e-1)
    pp = fma(pp, xm, 4.70579119878881725854e0)
    pp = fma(pp, xm, 1.44989225341610930846e1)
    pp = fma(pp, xm, 1.79368678507819816313e1)
    pp = fma(pp, xm, 7.70838733755885391666e0)
    var qq = xm + 1.12873587189167450590e1
    qq = fma(qq, xm, 4.52279145837532221105e1)
    qq = fma(qq, xm, 8.29875266912776603211e1)
    qq = fma(qq, xm, 7.11544750618563894466e1)
    qq = fma(qq, xm, 2.31251620126765340583e1)
    y = _pmul64[pinned](xm, _pmul64[pinned](z, pp) / qq)
    var ye2 = Float64(e)
    y = fma(ye2, -2.121944400546905827679e-4, y)
    y = fma(z, -0.5, y)
    z = xm + y
    z = fma(ye2, 0.693359375, z)
    return z


def identical_log64(x: Float64) -> Float64:
    """The host double-log seam call: IDENTICAL routes through `portable_log64`, FAST is the host stdlib verbatim (the `identical_exp64` contract)."""
    comptime if not ROW_VENDOR_MATH:
        return portable_log64(x)
    from std.math import log

    return log(x)


def portable_log2_64(x_in: Float64) -> Float64:
    """HOST-ONLY (no float64 on device): `log2` for Float64 as one arithmetic. DEVIATION 2260 (2026-09-08). `portable_log64`'s argument reduction and BOTH of its Cephes rational approximations VERBATIM (same fma spellings, same association), with `log2.c`'s re-entry in place of `log.c`'s: the fraction's log is scaled by `LOG2EA = log2(e) - 1` and re-added to itself, so the exponent enters as an exact integer and `portable_log2_64(2^k) == k` bit for bit -- the property RF's `max_features='log2'` truncation (`randomforest.mojo::compute_max_features_log2`, `builder.cuh:240`) stands on. Replaces the host libm `log2` there, the one foreign call that IDENTITY_PATHS row 18 could not pin. Accuracy claim: within 2 ulp of the host libm on [2, 4096] (gated in `ensemble/checks/predict_check.mojo` beside the truncation rule); the full-range 2^18-hashed-input gate is `check-portable-log2-64`, including all 2098 representable powers of two, branch-boundary neighbors and special values. Its recorded output hash is host-agreement evidence only after independent host runs."""
    from std.math import fma
    from std.memory import bitcast

    var x = x_in
    if x != x:
        return x
    if x == Float64(0.0):
        return bitcast[DType.float64](UInt64(0xFFF0000000000000))  # -inf
    if x < Float64(0.0):
        return bitcast[DType.float64](UInt64(0x7FF8000000000000))  # nan
    var bits = bitcast[DType.uint64](x)
    if bits == UInt64(0x7FF0000000000000):
        return x  # +inf
    var e = 0
    # EVERY PRODUCT PINNED (contraction census, lane w96-numerics, 2026-12-14): `portable_log64`'s products, pinned
    # the same way, and `y * LOG2EA` (it fed the fma-then-add tail). Same words as libMojolearnMath's
    # `mojolearn_log2` (contraction off); the host column no longer rests on the compiler's fusion. Bits change on
    # the host column wherever a product used to fuse.
    if (bits >> 52) == UInt64(0):
        x = pinned_mul_f64(x, 18014398509481984.0)
        bits = bitcast[DType.uint64](x)
        e = -54
    e += Int((bits >> 52) & UInt64(0x7FF)) - 1022
    var m = bitcast[DType.float64]((bits & UInt64(0x000FFFFFFFFFFFFF)) | UInt64(0x3FE0000000000000))
    comptime SQRTH = 0.70710678118654752440
    # `log2.c`'s LOG2EA = log2(e) - 1, split off so the exponent's integer
    # part is added exactly and only the fraction's log is scaled.
    comptime LOG2EA = 0.44269504088896340735992
    var z: Float64
    var y: Float64
    var xm: Float64
    if e > 2 or e < -2:
        # `log2.c:154-186` -- log(x) = z + z^3 R(z)/S(z), z = 2(m-1)/(m+1)
        if m < SQRTH:
            e -= 1
            z = m - 0.5
            y = fma(0.5, z, 0.5)
        else:
            z = m - 0.5
            z = z - 0.5
            y = fma(0.5, m, 0.5)
        xm = z / y
        z = pinned_mul_f64(xm, xm)
        var r = fma(-7.89580278884799154124e-1, z, 1.63866645699558079767e1)
        r = fma(r, z, -6.41409952958715622951e1)
        var sq = z + -3.56722798256324312549e1
        sq = fma(sq, z, 3.12093766372244180303e2)
        sq = fma(sq, z, -7.69691943550460008604e2)
        y = pinned_mul_f64(xm, pinned_mul_f64(z, r) / sq)
    else:
        # `log2.c:190-215` -- log(1+xm) = xm - xm^2/2 + xm^3 P(xm)/Q(xm)
        if m < SQRTH:
            e -= 1
            xm = fma(2.0, m, -1.0)
        else:
            xm = m - 1.0
        z = pinned_mul_f64(xm, xm)
        var pp = fma(1.01875663804580931796e-4, xm, 4.97494994976747001425e-1)
        pp = fma(pp, xm, 4.70579119878881725854e0)
        pp = fma(pp, xm, 1.44989225341610930846e1)
        pp = fma(pp, xm, 1.79368678507819816313e1)
        pp = fma(pp, xm, 7.70838733755885391666e0)
        var qq = xm + 1.12873587189167450590e1
        qq = fma(qq, xm, 4.52279145837532221105e1)
        qq = fma(qq, xm, 8.29875266912776603211e1)
        qq = fma(qq, xm, 7.11544750618563894466e1)
        qq = fma(qq, xm, 2.31251620126765340583e1)
        y = pinned_mul_f64(xm, pinned_mul_f64(z, pp) / qq)
        y = fma(z, -0.5, y)
    # `log2.c:217-224` -- multiply the fraction's log by log2(e) as
    # (1 + LOG2EA), then add the base-2 exponent as an exact integer:
    #     z = y*LOG2EA; z += x*LOG2EA; z += y; z += x; z += e;
    # At a power of two xm == y == 0, so the result is exactly `e`.
    var out = pinned_mul_f64(y, LOG2EA)
    out = fma(xm, LOG2EA, out)
    out = out + y
    out = out + xm
    out = out + Float64(e)
    return out


def identical_log2_64(x: Float64) -> Float64:
    """Host log2 seam: only IDENTICAL selects the portable arithmetic."""
    comptime if not ROW_VENDOR_MATH:
        return portable_log2_64(x)
    from std.math import log2

    return log2(x)


def portable_pow64[pinned: Bool = True](x: Float64, p: Float64) -> Float64:
    """HOST-ONLY binary64 real power with pinned portable log/exp arithmetic.

    This is an exp(p*log(abs(x))) approximation, NOT a correctly rounded or
    tight-ULP pow implementation. Its finite accuracy is measured separately
    against libm; cross-host identity requires matching independent captures.
    NaNs are canonicalized except x**0 and 1**p, which return 1. Negative
    finite bases require integer exponents; parity is determined from bits,
    never a potentially overflowing integer conversion. Signed zero and
    infinities follow real pow special cases. Subnormal inputs are retained;
    subnormal outputs use a LOCAL scaled-exp reconstruction, leaving the
    existing portable_exp64 flush contract unchanged for all other consumers.
    """
    from std.math import fma
    from std.memory import bitcast

    comptime SIGN = UInt64(0x8000000000000000)
    comptime ABS = UInt64(0x7FFFFFFFFFFFFFFF)
    comptime INF = UInt64(0x7FF0000000000000)
    comptime ONE = UInt64(0x3FF0000000000000)
    comptime NAN = UInt64(0x7FF8000000000000)
    var xb = bitcast[DType.uint64](x)
    var pb = bitcast[DType.uint64](p)
    var axb = xb & ABS
    var apb = pb & ABS
    if apb == 0 or xb == ONE:
        return Float64(1)
    if axb > INF or apb > INF:
        return bitcast[DType.float64](NAN)
    if apb == INF:
        if axb == ONE:
            return Float64(1)
        if (axb > ONE) == (p > Float64(0)):
            return bitcast[DType.float64](INF)
        return Float64(0)

    # Finite exponent classification, including |p| >= 2**53 (all even).
    var integral = False
    var odd = False
    var pe = Int((apb >> 52) & UInt64(0x7FF)) - 1023
    if pe >= 0:
        if pe > 52:
            integral = True
        else:
            var fraction = 52 - pe
            var significand = (apb & UInt64(0x000FFFFFFFFFFFFF)) | (UInt64(1) << 52)
            integral = (significand & ((UInt64(1) << UInt64(fraction)) - UInt64(1))) == 0
            odd = integral and ((significand >> UInt64(fraction)) & UInt64(1)) != 0
    var sign = SIGN if (xb & SIGN) != 0 and odd else UInt64(0)
    if axb == 0:
        return bitcast[DType.float64](sign | (INF if p < Float64(0) else UInt64(0)))
    if axb == INF:
        return bitcast[DType.float64](sign | (INF if p > Float64(0) else UInt64(0)))
    if (xb & SIGN) != 0 and not integral:
        return bitcast[DType.float64](NAN)
    if p == Float64(1):
        return x
    if p == Float64(-1):
        return Float64(1) / x
    if p == Float64(2):
        # pinned (lane w96-numerics, 2026-12-14): an inlined `x * x` would otherwise fuse into the caller's add
        return _pmul64[pinned](x, x)

    # Integer powers of binary powers are exact, including overflow and
    # subnormal ties. This also avoids exp(log(2)*1024) rounding below inf.
    var binary_power = (axb & UInt64(0x000FFFFFFFFFFFFF)) == 0
    var xe = Int(axb >> 52) - 1023
    if axb < (UInt64(1) << 52) and (axb & (axb - UInt64(1))) == 0:
        binary_power = True
        var shifted_bits = axb
        xe = -1074
        while shifted_bits > 1:
            shifted_bits >>= 1
            xe += 1
    if integral and binary_power:
        var exponent = p * Float64(xe)
        if exponent > Float64(1023):
            return bitcast[DType.float64](sign | INF)
        if exponent < Float64(-1074):
            return bitcast[DType.float64](sign)
        var e = Int(exponent)
        var result_bits = UInt64(e + 1023) << 52 if e >= -1022 else UInt64(1) << UInt64(e + 1074)
        return bitcast[DType.float64](sign | result_bits)

    var ax = bitcast[DType.float64](axb)
    # pinned (lane w96-numerics, 2026-12-14): `power` is the addend of the scaled branch's fma chain
    var power = _pmul64[pinned](p, portable_log64[pinned](ax))
    var magnitude: Float64
    if power < Float64(-708):
        if power < Float64(-746):
            magnitude = Float64(0)
        else:
            # exp(power + 512*ln(2)) * 2**-512. Both exp's argument
            # and result are normal; only the final IEEE multiply may be
            # subnormal. Split ln(2) preserves the existing exp reduction.
            var shifted = fma(Float64(512), Float64(6.93145751953125e-1), power)
            shifted = fma(Float64(512), Float64(1.42860682030941723212e-6), shifted)
            magnitude = _pmul64[pinned](portable_exp64[pinned](shifted), bitcast[DType.float64](UInt64(511) << 52))
    else:
        magnitude = portable_exp64[pinned](power)
    return bitcast[DType.float64](bitcast[DType.uint64](magnitude) | sign)


def identical_pow64(x: Float64, p: Float64) -> Float64:
    """Host pow seam: IDENTICAL portable; other modes keep std.math.pow."""
    comptime if not ROW_VENDOR_MATH:
        return portable_pow64(x, p)
    from std.math import pow

    return pow(x, p)


def identical_sqrt(x: Float32) -> Float32:
    """Row 10's sqrt seam call: IDENTICAL routes through `portable_sqrtf` (one arithmetic, correctly rounded, the same bits on the approximate- sqrt column too); FAST is the stdlib's device path verbatim."""
    comptime if not ROW_VENDOR_MATH:
        return portable_sqrtf(x)
    from std.math import sqrt

    return sqrt(x)


def identical_cos(x: Float32) -> Float32:
    """Row 12's `cos` seam call (Box-Muller). Same two-arm contract."""
    comptime if not ROW_VENDOR_MATH:
        return portable_cosf(x)
    from std.math import cos

    return cos(x)


def identical_pow(x: Float32, p: Float32) -> Float32:
    """Row 12's `pow` seam call (Bayesian bootstrap temperature)."""
    comptime if not ROW_VENDOR_MATH:
        return portable_powf(x, p)
    return x**p




@always_inline
def ftz_nonneg(x: Float32) -> Float32:
    """`ftz` for a value that is +0, positive or NaN (a square, a sum of
    squares from +0, a quotient of such values; lane ann-apple2): the words
    below 0x00800000 are +0 and the positive subnormals, which `ftz` sends to
    +0; every other such word it returns unchanged. One unsigned compare
    instead of `ftz`'s two tests. The same word as `ftz` for every such input
    (a negative subnormal, the one word where the two differ, cannot be
    one). FAST: the identity, as `ftz`. (Moved here unchanged from
    x_ann/tsne_core.mojo `ts_ftz_nonneg` by audit w530-t3a, 2026-12-20, so the
    one distance body, neighbors/impl/distance/detail/distance_cells.mojo
    `l2_unexp_core[NONNEG=True]`, can spell the ANN kernels' flush.)"""
    comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
        if bitcast[DType.uint32](x) < UInt32(0x00800000):
            return Float32(0.0)
    return x


def ftz_simd[w: Int](x: SIMD[DType.float32, w]) -> SIMD[DType.float32, w]:
    """`ftz`, lane by lane."""
    comptime if not ROW_FLUSH_OFF:
        var out = x
        comptime for i in range(w):
            out[i] = ftz(x[i])
        return out
    return x


@always_inline
def identical_mul_add_simd[
    w: Int
](
    a: SIMD[DType.float32, w],
    b: SIMD[DType.float32, w],
    c: SIMD[DType.float32, w],
) -> SIMD[DType.float32, w]:
    """`identical_mul_add`, lane by lane: ONE rounding under IDENTICAL, the naive chain under FAST."""
    comptime if not ROW_CONTRACT_FREE:
        return _fma_f32_simd[w](a, b, c)
    return a * b + c


@always_inline
def _fma_f32_simd[
    w: Int
](
    a: SIMD[DType.float32, w],
    b: SIMD[DType.float32, w],
    c: SIMD[DType.float32, w],
) -> SIMD[DType.float32, w]:
    from std.math import fma

    return fma(a, b, c)




def _ftz_always(x: Float32) -> Float32:
    """Row 10's flush, UNCONDITIONAL and BY BITS: the portable_* functions below bake the policy in so their bits do not depend on the build mode (the same choice `portable_expf`/`portable_logf` made inline)."""
    from std.memory import bitcast

    var b = rebind[UInt32](x.to_bits())
    if (b & UInt32(0x7F800000)) == UInt32(0):
        return bitcast[DType.float32](b & UInt32(0x80000000))
    return x


def portable_divf(a: Float32, b: Float32) -> Float32:
    """DEVIATION 740: `a / b` under row 10's flush model -- operands flushed to signed zero, ONE hardware division (correctly rounded on every column measured: Apple normal class 0 wrong over 2^20 pairs in `check-division`; the H100/MI325X `check-ieee-arith` div arms 0 wrong), result flushed."""
    return _ftz_always(_ftz_always(a) / _ftz_always(b))


def portable_rsqrtf(x_in: Float32) -> Float32:
    """DEVIATION 741, pin (a): `1 / portable_sqrtf(x)`."""
    from std.memory import bitcast

    var x = _ftz_always(x_in)  # BEFORE the sign test: Metal compares flush
    if x != x:
        return x
    if x < Float32(0.0):
        return bitcast[DType.float32](UInt32(0x7FC00000))
    var s = portable_sqrtf(x)
    if s == Float32(0.0):
        return bitcast[DType.float32](UInt32(0x7F800000))  # +inf
    if s == bitcast[DType.float32](UInt32(0x7F800000)):
        return Float32(0.0)
    return portable_divf(Float32(1.0), s)


def portable_log1pf(x_in: Float32) -> Float32:
    """DEVIATION 742: `log1pf` as one arithmetic."""
    from std.memory import bitcast

    var x = _ftz_always(x_in)
    if x != x:
        return x
    if x == Float32(0.0):
        return x
    if x == bitcast[DType.float32](UInt32(0x7F800000)):
        return x
    if x < Float32(-1.0):
        return bitcast[DType.float32](UInt32(0x7FC00000))
    if x == Float32(-1.0):
        return bitcast[DType.float32](UInt32(0xFF800000))  # -inf
    if x >= bitcast[DType.float32](UInt32(0xBE95F61A)) and x <= bitcast[
        DType.float32
    ](UInt32(0x3ED413CD)):
        return _cephes_logf_core(x, 0)
    return portable_logf(x + Float32(1.0))


@always_inline
def _logistic_divisor(x: Float32) -> Float32:
    """`1 + portable_expf(-x)`, what the logistic function and silu both divide by (x not a NaN)."""
    var e = portable_expf(-x)
    return e + Float32(1.0)


def portable_sigmoidf(x: Float32) -> Float32:
    """DEVIATION 743: `1 / (1 + portable_expf(-x))` through `portable_divf`."""
    if x != x:
        return x
    return portable_divf(Float32(1.0), _logistic_divisor(x))


def portable_siluf(x: Float32) -> Float32:
    """DEVIATION 744: the reference's `x / (1 + portable_expf(-x))`, one division through `portable_divf` (NOT x * sigmoid(x))."""
    if x != x:
        return x
    return portable_divf(x, _logistic_divisor(x))


def portable_softplusf(x: Float32) -> Float32:
    """DEVIATION 745: `x <= 20 ?"""
    if x <= Float32(20.0):
        return portable_log1pf(portable_expf(x))
    return x


def identical_div(a: Float32, b: Float32) -> Float32:
    """Row 49's seam: IDENTICAL routes through `portable_divf` (the flush model around one correctly rounded division); FAST is plain `/`."""
    comptime if not ROW_VENDOR_MATH:
        return portable_divf(a, b)
    return a / b


def identical_rsqrt(x: Float32) -> Float32:
    """Row 50's seam: IDENTICAL is `portable_rsqrtf`; FAST is the reference's own spelling `1 / sqrt(x)` through the stdlib sqrt (the vendor's sqrt -- approximate on NVIDIA, DEVIATION 258), never the rsqrt intrinsic."""
    comptime if not ROW_VENDOR_MATH:
        return portable_rsqrtf(x)
    from std.math import sqrt

    return Float32(1.0) / sqrt(x)


def identical_log1p(x: Float32) -> Float32:
    """Row 51's seam: IDENTICAL is `portable_log1pf`; FAST is too since 2026-09-27 (it was `log(1 + x)` through the stdlib log -- Triton 3's own spelling of the same thing (mamba_ssm/ops/triton/softplus.py:11) -- and NOT `std.math.log1p`, because that one lowers the Float32 case THROUGH FLOAT64 (`air.convert.f.f64.f.f32` ..."""
    comptime if not ROW_VENDOR_MATH:
        return portable_log1pf(x)
    # FAST (lane neural, 2026-09-27): `log(1 + x)` rounds `1 + x` first and
    # loses up to 2^-24 / |x| relative (5.5e-5 at x = exp(-7), which put the
    # Mamba-3 k_last corpus arm outside the torch-FP32 tolerance under FAST).
    # FAST may reorder, never lose accuracy against the reference, so it
    # takes the accurate log1p too.
    return portable_log1pf(x)


def identical_sigmoid(x: Float32) -> Float32:
    """Row 52's seam: IDENTICAL is `portable_sigmoidf`; FAST is `1 / (1 + exp(-x))` through the stdlib exp."""
    comptime if not ROW_VENDOR_MATH:
        return portable_sigmoidf(x)
    from std.math import exp

    return Float32(1.0) / (Float32(1.0) + exp(-x))


def identical_silu(x: Float32) -> Float32:
    """Row 53's seam: IDENTICAL is `portable_siluf`; FAST is the reference's `x / (1 + exp(-x))` through the stdlib exp."""
    comptime if not ROW_VENDOR_MATH:
        return portable_siluf(x)
    from std.math import exp

    return x / (Float32(1.0) + exp(-x))


def identical_softplus(x: Float32) -> Float32:
    """Row 54's seam: IDENTICAL is `portable_softplusf`; FAST is torch's `log1p(exp(x))` (stdlib exp) since 2026-09-27; it was the reference's guard around Triton 3's `log(exp(x) + 1)` through the stdlib (not `log1p`: see `identical_log1p` for why it cannot be)."""
    comptime if not ROW_VENDOR_MATH:
        return portable_softplusf(x)
    # FAST (lane neural, 2026-09-27): torch's `log1p(exp(x))` with the stdlib
    # exp. The former `log(exp(x) + 1)` (Triton 3's spelling) lost up to
    # 5.5e-5 relative for x near -7 (see `identical_log1p`).
    from std.math import exp

    if x <= Float32(20.0):
        return portable_log1pf(exp(x))
    return x


# nn-activations begin
# THE ACTIVATION BODIES (lane nn-activations, 2026-11-23): one body each for the forward word and the
# vector-Jacobian word of leaky_relu, elu, hardsigmoid, hardswish, mish and prelu, beside silu, softplus and
# gelu above. Every caller runs these and nothing else: the import family's elementwise kinds
# (autograd/import_ops.mojo imp_unary_value / imp_unary_vjp_value and the PReLU binary kind), hence the
# Sequential layers 48 .. 53 (autograd/nn_activations.mojo), on the host column and every device. Each word
# is a function of its own input word: no order to declare, the same bits on every executor. Products are
# `identical_mul` and every result is flushed (`ftz`), as sequence/ops.mojo's `mul` / `add` / `sub` are, so
# the import kinds' words are the words they had before the bodies moved here.


@always_inline
def _act_mul(a: Float32, b: Float32) -> Float32:
    return ftz(identical_mul(a, b))


@always_inline
def identical_leaky_relu(x: Float32, slope: Float32) -> Float32:
    """`x` for x >= 0, else `slope * x` (PyTorch's LeakyReLU; PReLU with its learned slope)."""
    if x >= Float32(0):
        return x
    return _act_mul(slope, x)


@always_inline
def identical_leaky_relu_vjp(g: Float32, x: Float32, slope: Float32) -> Float32:
    """The input gradient of `identical_leaky_relu`: g for x > 0, else g * slope (PyTorch's rule at 0)."""
    if x > Float32(0):
        return g
    return _act_mul(g, slope)


@always_inline
def identical_prelu_weight_vjp(g: Float32, x: Float32) -> Float32:
    """One term of PReLU's slope gradient at an element: 0 for x > 0, else g * x (the terms of a shared or
    per-channel slope are then added in the broadcast fold's fixed order)."""
    if x > Float32(0):
        return Float32(0)
    return _act_mul(g, x)


@always_inline
def identical_elu(x: Float32, alpha: Float32) -> Float32:
    """`x` for x >= 0, else `alpha * (exp(x) - 1)` (PyTorch's ELU)."""
    if x >= Float32(0):
        return x
    return _act_mul(alpha, ftz(ftz(identical_exp(x)) - Float32(1)))


@always_inline
def identical_elu_vjp(g: Float32, x: Float32, alpha: Float32) -> Float32:
    """The input gradient of `identical_elu`: g for x > 0, else g * alpha * exp(x)."""
    if x > Float32(0):
        return g
    return _act_mul(g, _act_mul(alpha, ftz(identical_exp(x))))


@always_inline
def identical_hardsigmoid(x: Float32, a: Float32, b: Float32) -> Float32:
    """`clamp(a x + b, 0, 1)`; PyTorch's Hardsigmoid is a = 1/6, b = 1/2 (relu6(x + 3) / 6)."""
    return ftz(identical_clamp(ftz(_act_mul(a, x) + b), Float32(0), Float32(1)))


@always_inline
def identical_hardsigmoid_vjp(g: Float32, x: Float32, a: Float32, b: Float32) -> Float32:
    """g * a strictly inside the ramp (0 < a x + b < 1), else 0."""
    var v = ftz(_act_mul(a, x) + b)
    if v > Float32(0) and v < Float32(1):
        return _act_mul(g, a)
    return Float32(0)


@always_inline
def identical_hardswish(x: Float32, a: Float32, b: Float32) -> Float32:
    """`x * clamp(a x + b, 0, 1)`; PyTorch's Hardswish is a = 1/6, b = 1/2 (x relu6(x + 3) / 6)."""
    return _act_mul(x, ftz(identical_clamp(ftz(_act_mul(a, x) + b), Float32(0), Float32(1))))


@always_inline
def identical_hardswish_vjp(g: Float32, x: Float32, a: Float32, b: Float32) -> Float32:
    """g * (h + a x) inside the ramp, with h = clamp(a x + b, 0, 1) ((2 x + 3) / 6 for PyTorch's a, b), else g * h."""
    var v = ftz(_act_mul(a, x) + b)
    var h = ftz(identical_clamp(v, Float32(0), Float32(1)))
    if v > Float32(0) and v < Float32(1):
        return _act_mul(g, ftz(h + _act_mul(x, a)))
    return _act_mul(g, h)


@always_inline
def identical_mish_inner(x: Float32) -> Float32:
    """`tanh(softplus(x))`: what mish multiplies its input by, and what its derivative is written in."""
    return ftz(identical_tanh(ftz(identical_softplus(x))))


@always_inline
def identical_mish(x: Float32) -> Float32:
    """`x * tanh(softplus(x))` (PyTorch's Mish; softplus with its threshold 20)."""
    return _act_mul(x, identical_mish_inner(x))


@always_inline
def identical_mish_vjp_from(g: Float32, x: Float32, t: Float32) -> Float32:
    """`identical_mish_vjp` given t = `identical_mish_inner(x)`."""
    var s = ftz(identical_sigmoid(x))
    var one_minus = ftz(Float32(1) - _act_mul(t, t))
    return _act_mul(g, ftz(t + _act_mul(_act_mul(x, s), one_minus)))


@always_inline
def identical_mish_vjp(g: Float32, x: Float32) -> Float32:
    """g * (t + x sigmoid(x) (1 - t^2)) with t = tanh(softplus(x)), PyTorch's mish_backward."""
    return identical_mish_vjp_from(g, x, identical_mish_inner(x))
# nn-activations end


# THE FORWARD'S INTERMEDIATE, KEPT (lane w1194, 2026-12-30; the proof word for word: ~/mojolearn-evidence/w1194/
# backward_reuse.md). silu, the tanh gelu and mish each compute, on the way to their value, a word their derivative is
# written in. `identical_<f>_divisor` / `_inner` is that word, `identical_<f>_from` the value made from it, and
# `identical_<f>_vjp_from` the derivative made from it, so a forward that stores the word (autograd/kept_ops.mojo) spares
# the backward one transcendental a word. The exact gelu is not here: its value takes erf(x / sqrt 2) and its derivative
# erf(x * (1 / sqrt 2)), two different words (x = sqrt 2: 1 and 1 - 2^-24).
@always_inline
def identical_silu_divisor(x: Float32) -> Float32:
    """`1 + exp(-x)`, silu's divisor and the logistic function's; x itself where x is a NaN."""
    if x != x:
        return x
    comptime if not ROW_VENDOR_MATH:
        return _logistic_divisor(x)
    from std.math import exp

    return Float32(1.0) + exp(-x)


@always_inline
def identical_silu_from(x: Float32, d: Float32) -> Float32:
    """`identical_silu(x)` given d = `identical_silu_divisor(x)`."""
    if x != x:
        return x
    return identical_div(x, d)


@always_inline
def identical_sigmoid_from(x: Float32, d: Float32) -> Float32:
    """`identical_sigmoid(x)` given d = `identical_silu_divisor(x)`."""
    if x != x:
        return x
    return identical_div(Float32(1.0), d)


@always_inline
def identical_silu_vjp_from(g: Float32, x: Float32, s: Float32) -> Float32:
    """The input gradient of silu, g * s (1 + x (1 - s)), given s = the logistic function of x, flushed."""
    return _act_mul(g, _act_mul(s, ftz(Float32(1) + _act_mul(x, ftz(Float32(1) - s)))))




comptime GELU_SQRT2_BITS: UInt32 = 0x3FB504F3

comptime GELU_TANH_SCALE_BITS: UInt32 = 0x3F4C422A

comptime GELU_TANH_COEF_BITS: UInt32 = 0x3D372713

comptime TANH_SAT_BITS: UInt32 = 0x42317218

comptime NEG_MAXLOGF_BITS: UInt32 = 0xC2B17218


def portable_sinf(x_in: Float32) -> Float32:
    """DEVIATION 820: `sinf` as one arithmetic, Cephes single-precision `sinf` (`cephes/single/sinf.c`) through `_cephes_sincosf_core` -- the SAME reduction and the SAME two polynomials `portable_cosf` already uses and is already certified on."""
    from std.memory import bitcast

    if x_in != x_in or abs(x_in) == bitcast[DType.float32](UInt32(0x7F800000)):
        return bitcast[DType.float32](UInt32(0x7FC00000))
    var x = _ftz_always(x_in)
    var sign = Float32(1.0)
    if (rebind[UInt32](x.to_bits()) & UInt32(0x80000000)) != UInt32(0):
        sign = Float32(-1.0)
    return _cephes_sincosf_core(abs(x), sign, False)


def portable_tanhf(x_in: Float32) -> Float32:
    """DEVIATION 821: `tanhf` as one arithmetic, Cephes single-precision `tanhf` (`cephes/single/tanhf.c`) verbatim in structure."""
    from std.memory import bitcast

    var xx = _ftz_always(x_in)
    if xx != xx:
        return xx
    if xx == Float32(0.0):
        return xx  # +-0 -> +-0; Cephes loses the sign here, see above
    var x = abs(xx)
    if x > bitcast[DType.float32](TANH_SAT_BITS):
        if xx < Float32(0.0):
            return Float32(-1.0)
        return Float32(1.0)
    if x >= Float32(0.625):
        var e = portable_expf(x + x)
        var d = e + Float32(1.0)
        var q = portable_divf(Float32(2.0), d)
        var z = Float32(1.0) - q
        if xx < Float32(0.0):
            return -z
        return z
    var zs = x * x
    var p = Float32(-5.70498872745e-3)
    p = _fma_f32(p, zs, Float32(2.06390887954e-2))
    p = _fma_f32(p, zs, Float32(-5.37397155531e-2))
    p = _fma_f32(p, zs, Float32(1.33314422036e-1))
    p = _fma_f32(p, zs, Float32(-3.33332819422e-1))
    var pz = p * zs
    return _fma_f32(pz, xx, xx)


def _cephes_erfcf_ge1(a: Float32) -> Float32:
    """The Cephes `erfcf` body (`cephes/single/ndtrf.c`) for |a| >= 1 ONLY."""
    from std.memory import bitcast

    var x = abs(a)
    var aa = x * x
    var z = -aa
    if z < bitcast[DType.float32](NEG_MAXLOGF_BITS):
        if a < Float32(0.0):
            return Float32(2.0)
        return Float32(0.0)
    z = portable_expf(z)
    var q = portable_divf(Float32(1.0), x)
    var y = q * q
    var p: Float32
    if x < Float32(2.0):
        p = Float32(2.326819970068386e-2)
        p = _fma_f32(p, y, Float32(-1.387039388740657e-1))
        p = _fma_f32(p, y, Float32(3.687424674597105e-1))
        p = _fma_f32(p, y, Float32(-5.824733027278666e-1))
        p = _fma_f32(p, y, Float32(6.210004621745983e-1))
        p = _fma_f32(p, y, Float32(-4.944515323274145e-1))
        p = _fma_f32(p, y, Float32(3.404879937665872e-1))
        p = _fma_f32(p, y, Float32(-2.741127028184656e-1))
        p = _fma_f32(p, y, Float32(5.638259427386472e-1))
    else:
        p = Float32(-10.47766399936249)
        p = _fma_f32(p, y, Float32(12.97719955372516))
        p = _fma_f32(p, y, Float32(-7.495518717768503))
        p = _fma_f32(p, y, Float32(2.921019019210786))
        p = _fma_f32(p, y, Float32(-1.015265279202700))
        p = _fma_f32(p, y, Float32(4.218463358204948e-1))
        p = _fma_f32(p, y, Float32(-2.820767439740514e-1))
        p = _fma_f32(p, y, Float32(5.641895067754075e-1))
    var t = _ftz_always(z * q)
    # Pinned (audit w96a-numerics, 2026-12-14, contraction census): `t * p` feeds `2 - r` here and every caller's
    # `1 - erfc` / `0.5 * erfc`; only the bit-test flush stood between them, and a backend that proves the flush a no-op
    # could fuse across it. No census site shows it fused today (the words do not move); now no compiler's choice.
    var r = _ftz_always(pinned_mul_f32(t, p))
    if a < Float32(0.0):
        r = Float32(2.0) - r
    return r


def portable_erff(x_in: Float32) -> Float32:
    """DEVIATION 822: `erff` as one arithmetic, Cephes single-precision `erff` (`cephes/single/ndtrf.c`) verbatim in structure."""
    var x = _ftz_always(x_in)
    if x != x:
        return x
    if abs(x) > Float32(1.0):
        return Float32(1.0) - _cephes_erfcf_ge1(x)
    var z = x * x
    var p = Float32(7.853861353153693e-5)
    p = _fma_f32(p, z, Float32(-8.010193625184903e-4))
    p = _fma_f32(p, z, Float32(5.188327685732524e-3))
    p = _fma_f32(p, z, Float32(-2.685381193529856e-2))
    p = _fma_f32(p, z, Float32(1.128358514861418e-1))
    p = _fma_f32(p, z, Float32(-3.761262582423300e-1))
    p = _fma_f32(p, z, Float32(1.128379165726710))
    # Pinned: a caller's `1 + erf` (the exact gelu) sits across this branch's
    # join from the product; no build fuses it today (the PTX of every gelu
    # kernel keeps `mul.f32` then `add.f32`), and the pin keeps it that way
    # for ptxas and for any future inlining (lane/pinned-mul-contract-free).
    return pinned_mul_f32(x, p)


def portable_gelu_erf(x_in: Float32) -> Float32:
    """DEVIATION 823: the EXACT gelu, `input * 0.5 * (1.0 + torch.erf(input / math.sqrt(2.0)))`, which is `GELUActivation._gelu_python` at activations.py:85-86 verbatim."""
    from std.memory import bitcast

    var x = _ftz_always(x_in)
    if x != x:
        return x
    var s2 = bitcast[DType.float32](GELU_SQRT2_BITS)
    var e = portable_erff(portable_divf(x, s2))
    var s = Float32(1.0) + e
    var h = _ftz_always(x * Float32(0.5))
    return _ftz_always(h * s)


def portable_gelu_tanh(x_in: Float32) -> Float32:
    """DEVIATION 824: the TANH gelu, `input * 0.5 * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))`, which is `GELUTanh._gelu_tanh_python` at activations.py:47-48 verbatim, and the same arithmetic as `NewGELUActivation.forward` at :65 (the factor is written on the other side of `input`, which is the same bits)."""
    var x = _ftz_always(x_in)
    if x != x:
        return x
    return _gelu_tanh_value(x, _gelu_tanh_inner(x))


@always_inline
def _gelu_tanh_inner(x: Float32) -> Float32:
    """`portable_gelu_tanh`'s tanh word (x flushed, not a NaN)."""
    from std.memory import bitcast

    var c3 = bitcast[DType.float32](GELU_TANH_COEF_BITS)
    var kk = bitcast[DType.float32](GELU_TANH_SCALE_BITS)
    var x2 = _ftz_always(x * x)
    var x3 = _ftz_always(x2 * x)
    var cx = _ftz_always(c3 * x3)
    var inner = _ftz_always(x + cx)
    var arg = _ftz_always(kk * inner)
    return portable_tanhf(arg)


@always_inline
def _gelu_tanh_value(x: Float32, t: Float32) -> Float32:
    """`portable_gelu_tanh`'s value from its tanh word t (x flushed, not a NaN)."""
    var s = Float32(1.0) + t
    var h = _ftz_always(x * Float32(0.5))
    return _ftz_always(h * s)


def _total_order_key(v: Float32) -> UInt32:
    """DEVIATION 204's map, the SECOND copy in this tree and deliberately not a second DESIGN: a float as an unsigned key whose INTEGER order is the float's order."""
    var b = rebind[UInt32](v.to_bits())
    if (b & UInt32(0x80000000)) != UInt32(0):
        return ~b
    return b | UInt32(0x80000000)


def portable_fmaxf(a_in: Float32, b_in: Float32) -> Float32:
    """DEVIATION 825: an elementwise maximum whose result does not depend on the argument order, the vendor, or the fold shape."""
    from std.memory import bitcast

    if a_in != a_in or b_in != b_in:
        return bitcast[DType.float32](UInt32(0x7FC00000))
    var a = _ftz_always(a_in)
    var b = _ftz_always(b_in)
    if _total_order_key(b) > _total_order_key(a):
        return b
    return a


def identical_sin(x: Float32) -> Float32:
    """Row 12's `sin` seam call (RoPE)."""
    comptime if not ROW_VENDOR_MATH:
        return portable_sinf(x)
    from std.math import sin

    return sin(x)


def identical_tanh(x: Float32) -> Float32:
    """DEVIATION 821's seam: IDENTICAL is `portable_tanhf`; FAST is `std.math.tanh`, the stdlib's device path verbatim."""
    comptime if not ROW_VENDOR_MATH:
        return portable_tanhf(x)
    from std.math import tanh

    return tanh(x)


def identical_erf(x: Float32) -> Float32:
    """DEVIATION 822's seam: IDENTICAL is `portable_erff`; FAST is `std.math.erf`, the stdlib's device path verbatim."""
    comptime if not ROW_VENDOR_MATH:
        return portable_erff(x)
    from std.math import erf

    return erf(x)


# ---------------------------------------------------------------------------
# DEVIATION 5410 (IDENTITY_PATHS row 220, lane prep, 2026-09-28): the normal
# CDF and its inverse, one construction for every caller.
#
# `identical_ndtri(p)` is Wichura's AS 241 PPND7 (about 7 significant
# digits, the float32 member of the family SciPy's float64 `ndtri` is also a
# rational approximation from) and `identical_ndtr(x)` is
# `0.5 * (1 + erf(x / sqrt 2))` through `portable_erff`. Every operation is a
# seam this file already certifies, each rounded on its own and flushed:
# `_nd_mul` is `identical_mul` (row 9, never fused into the add after it),
# `_nd_div` is `identical_div` (row 49), `identical_log` / `identical_sqrt`
# (rows 12 / 10), the adds are one IEEE add each. So under IDENTICAL the bits
# are a pure function of the input on every vendor and on the host, and under
# FAST the same sequence runs through the stdlib's ops (there is no faster
# spelling of either function to hand FAST).
#
# The edges are values, never computed: a NaN in is the canonical quiet NaN
# out (row 39 FACT 2), `ndtri(0) = -inf`, `ndtri(1) = +inf`, `ndtri(p)` of p
# outside [0, 1] is the canonical NaN (SciPy's `ndtri` returns nan there
# too), `ndtr(-inf) = 0`, `ndtr(+inf) = 1`. A subnormal p is flushed first
# (row 10) and so reads as 0. Inside (0, 1) these are exactly the functions
# x_prep/iterative.mojo shipped as `_ppnd7` / `_phi` (sample_posterior), moved
# here unchanged so BCa (resample/checks/intervals.mojo) and the imputer read
# ONE construction. Its accuracy against a float64 oracle (PPND16 refined by
# Newton on erfc) is measured, bounded and hashed by `pixi run check-native-gpu ndtri_check`
# (checks/ndtri_check.mojo), host and device, bit for bit.
# ---------------------------------------------------------------------------


@always_inline
def _nd_add(a: Float32, b: Float32) -> Float32:
    return ftz(ftz(a) + ftz(b))


@always_inline
def _nd_sub(a: Float32, b: Float32) -> Float32:
    return ftz(ftz(a) - ftz(b))


@always_inline
def _nd_mul(a: Float32, b: Float32) -> Float32:
    return ftz(identical_mul(ftz(a), ftz(b)))


@always_inline
def _nd_div(a: Float32, b: Float32) -> Float32:
    return ftz(identical_div(ftz(a), ftz(b)))


@always_inline
def _nd_nan() -> Float32:
    from std.memory import bitcast

    return bitcast[DType.float32](UInt32(0x7FC00000))


@always_inline
def _nd_inf() -> Float32:
    from std.memory import bitcast

    return bitcast[DType.float32](UInt32(0x7F800000))


def identical_erfc(x_in: Float32) -> Float32:
    """The complementary error function in float32, Cephes `erfcf` (cephes/single/ndtrf.c): `1 - erf(x)` below
    |x| = 1, where erfc is at least 0.157 and the subtraction loses nothing, and `_cephes_erfcf_ge1` (the same file's
    continued-fraction arm, the body `portable_erff` takes there) at and above, so the upper tail keeps its own
    digits (erfc(10) = 2.1e-45 is not 1 - 1 = 0). 0 at +inf, 2 at -inf, NaN canonical. ONE body (lane w530-t1,
    2026-12-20): `special.erfc` on float32, `identical_ndtr`, and the copies it replaced (x_prep/transform.mojo
    `norm_cdf`, mcrisk/arith.mojo `mc_ncdf_lower`). There is no faster spelling to hand FAST."""
    var x = ftz(x_in)
    if x != x:
        return _nd_nan()
    if abs(x) < Float32(1):
        return _nd_sub(Float32(1), ftz(portable_erff(x)))
    return ftz(_cephes_erfcf_ge1(x))


def identical_ndtr(x: Float32) -> Float32:
    """DEVIATION 5410: the standard normal CDF, `0.5 * erfc(-x / sqrt 2)` (Cephes `ndtrf`'s construction, through
    `identical_erfc`), so the lower tail keeps its own digits (ndtr(-10) = 7.6e-24, not 0.5 * (1 - 1)); +-inf exact,
    NaN canonical. Lane w530-t1 (2026-12-20, BITS CHANGE for every caller where |x| >= sqrt 2, every column
    together): was `0.5 * (1 + erf(x / sqrt 2))`, which cancelled in the lower tail; below |x| = sqrt 2 the words are
    the old ones (erf is odd: 1 - erf(-v) is 1 + erf(v))."""
    if x != x:
        return _nd_nan()
    if x == _nd_inf():
        return Float32(1)
    if x == -_nd_inf():
        return Float32(0)
    return _nd_mul(Float32(0.5), identical_erfc(_nd_mul(-ftz(x), Float32(0.70710677))))


def identical_ndtri(p_in: Float32) -> Float32:
    """DEVIATION 5410: the standard normal quantile, Wichura's AS 241 PPND7.
    0 -> -inf, 1 -> +inf, NaN or outside [0, 1] -> the canonical NaN."""
    var pr = ftz(p_in)
    if pr != pr or pr < Float32(0) or pr > Float32(1):
        return _nd_nan()
    if pr == Float32(0):
        return -_nd_inf()
    if pr == Float32(1):
        return _nd_inf()
    var q = _nd_sub(pr, Float32(0.5))
    if abs(q) <= Float32(0.425):
        var r = _nd_sub(Float32(0.180625), _nd_mul(q, q))
        var num = _nd_add(_nd_mul(_nd_add(_nd_mul(_nd_add(_nd_mul(Float32(59.10937472), r), Float32(159.29113202)), r), Float32(50.434271938)), r), Float32(3.3871327179))
        var den = _nd_add(_nd_mul(_nd_add(_nd_mul(_nd_add(_nd_mul(Float32(67.1875636), r), Float32(78.757757664)), r), Float32(17.895169469)), r), Float32(1))
        return _nd_div(_nd_mul(q, num), den)
    var r = pr if q < Float32(0) else _nd_sub(Float32(1), pr)
    r = ftz(identical_sqrt(ftz(-ftz(identical_log(ftz(r))))))
    var v: Float32
    if r <= Float32(5):
        r = _nd_sub(r, Float32(1.6))
        var num = _nd_add(_nd_mul(_nd_add(_nd_mul(_nd_add(_nd_mul(Float32(0.17023821103), r), Float32(1.3067284816)), r), Float32(2.75681539)), r), Float32(1.4234372777))
        var den = _nd_add(_nd_mul(_nd_add(_nd_mul(Float32(0.12021132975), r), Float32(0.7370016425)), r), Float32(1))
        v = _nd_div(num, den)
    else:
        r = _nd_sub(r, Float32(5))
        var num = _nd_add(_nd_mul(_nd_add(_nd_mul(_nd_add(_nd_mul(Float32(0.017337203997), r), Float32(0.42868294337)), r), Float32(3.081226386)), r), Float32(6.657905115))
        var den = _nd_add(_nd_mul(_nd_add(_nd_mul(Float32(0.012258202635), r), Float32(0.24197894225)), r), Float32(1))
        v = _nd_div(num, den)
    return -v if q < Float32(0) else v


def identical_gelu_erf(x: Float32) -> Float32:
    """DEVIATION 823's seam, the EXACT gelu: IDENTICAL is `portable_gelu_erf`; FAST is the reference's own spelling `x * 0.5 * (1 + erf(x / sqrt(2)))` through the stdlib erf, with the same pinned float32 divisor."""
    comptime if not ROW_VENDOR_MATH:
        return portable_gelu_erf(x)
    from std.math import erf
    from std.memory import bitcast

    var s2 = bitcast[DType.float32](GELU_SQRT2_BITS)
    return x * Float32(0.5) * (Float32(1.0) + erf(x / s2))


def identical_gelu_tanh(x: Float32) -> Float32:
    """DEVIATION 824's seam, the TANH gelu: IDENTICAL is `portable_gelu_tanh`; FAST is the reference's own spelling `x * 0.5 * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))` through the stdlib tanh, with the same pinned float32 constants and the same unfused association."""
    comptime if not ROW_VENDOR_MATH:
        return portable_gelu_tanh(x)
    from std.math import tanh
    from std.memory import bitcast

    var c3 = bitcast[DType.float32](GELU_TANH_COEF_BITS)
    var kk = bitcast[DType.float32](GELU_TANH_SCALE_BITS)
    return (
        x
        * Float32(0.5)
        * (Float32(1.0) + tanh(kk * (x + c3 * (x * x * x))))
    )


# (THE FORWARD'S INTERMEDIATE, KEPT: the note above `identical_silu_divisor`; the tanh gelu's part)
comptime GELU_TANH_COEF3 = Float32(0.134145)  # 3 * 0.044715, the derivative of the cubic term


@always_inline
def identical_gelu_tanh_inner(x_in: Float32) -> Float32:
    """`tanh(sqrt(2/pi) (x + 0.044715 x^3))`, the tanh word of `identical_gelu_tanh`; x itself where x is a NaN."""
    var x = _ftz_always(x_in)
    if x != x:
        return x
    comptime if not ROW_VENDOR_MATH:
        return _gelu_tanh_inner(x)
    from std.math import tanh
    from std.memory import bitcast

    var c3 = bitcast[DType.float32](GELU_TANH_COEF_BITS)
    var kk = bitcast[DType.float32](GELU_TANH_SCALE_BITS)
    return tanh(kk * (x + c3 * (x * x * x)))


@always_inline
def identical_gelu_tanh_from(x_in: Float32, t: Float32) -> Float32:
    """`identical_gelu_tanh(x)` given t = `identical_gelu_tanh_inner(x)`."""
    var x = _ftz_always(x_in)
    if x != x:
        return x
    return _gelu_tanh_value(x, t)


@always_inline
def identical_gelu_tanh_vjp_from(g: Float32, x: Float32, t: Float32) -> Float32:
    """The input gradient of the tanh gelu given t = `identical_gelu_tanh_inner(x)`:
    g * ((1 + t) / 2 + x / 2 (1 - t^2) sqrt(2/pi) (1 + 0.134145 x^2))."""
    from std.memory import bitcast

    var kk = bitcast[DType.float32](GELU_TANH_SCALE_BITS)
    var x2 = _act_mul(x, x)
    var left = _act_mul(Float32(0.5), ftz(Float32(1) + t))
    var du = _act_mul(kk, ftz(Float32(1) + _act_mul(GELU_TANH_COEF3, x2)))
    var right = _act_mul(_act_mul(_act_mul(Float32(0.5), x), ftz(Float32(1) - _act_mul(t, t))), du)
    return _act_mul(g, ftz(left + right))


def identical_fmax(a: Float32, b: Float32) -> Float32:
    """DEVIATION 825's seam (softmax's row maximum): IDENTICAL is `portable_fmaxf` (the total-order selection, NaN canonicalized, operands and result flushed); FAST is the stdlib `max`, whose signed-zero and NaN answers are the vendor's own choice."""
    comptime if not ROW_VENDOR_MATH:
        return portable_fmaxf(a, b)
    from std.math import max

    return max(a, b)


def portable_clampf(x_in: Float32, lo_in: Float32, hi_in: Float32) -> Float32:
    """DEVIATION 788 (the mamba2 lane's dt seam, `mamba/IDENTICAL_MAMBA2_CONTRACT.md` seam S9): a clamp whose result does not depend on the vendor, the argument order of a hardware min/max, or a compiler's constant-fold of one -- the ONE new primitive that profile needs."""
    from std.memory import bitcast

    if x_in != x_in or lo_in != lo_in or hi_in != hi_in:
        return bitcast[DType.float32](UInt32(0x7FC00000))
    var x = _ftz_always(x_in)
    var lo = _ftz_always(lo_in)
    var hi = _ftz_always(hi_in)
    var v = x
    if _total_order_key(lo) > _total_order_key(v):
        v = lo
    if _total_order_key(hi) < _total_order_key(v):
        v = hi
    return v


def identical_clamp(x: Float32, lo: Float32, hi: Float32) -> Float32:
    """DEVIATION 788's seam (mamba2 S9, `dt = clamp(softplus(dt_raw + bias), lo, hi)`): IDENTICAL is `portable_clampf` (total-order value-pick, NaN canonicalized, operands flushed); FAST is the reference's own spelling `min(max(x, lo), hi)` through the stdlib min/max, whose signed-zero and NaN answers are the vendor's own choice -- FAST's contract is..."""
    comptime if not ROW_VENDOR_MATH:
        return portable_clampf(x, lo, hi)
    from std.math import max, min

    return min(max(x, lo), hi)


# ===========================================================================
# LOW-BIT STORAGE SEAMS (lane/identical-lowbit-inference, 2026-09-17)
# ===========================================================================
# DEVIATION 2900 to 2905. The bf16 and int8 profiles of
# `gemm/IDENTICAL_LOWBIT_CONTRACT.md` are built from these six helpers and
# from nothing else, and the oracle in `gemm/host/gemm_lowbit_oracle.mojo`
# imports them rather than spelling them a second time. Every one is a
# bit-level construction: no conversion here trusts a backend's `cast`,
# because a cast's rounding at a tie is a codegen decision on Metal and a
# documented one on CUDA, and the contract needs it to be neither.


def bf16_bits_to_f32(bits: UInt16) -> Float32:
    """DEVIATION 2900: the exact widening. A bf16 is the top half of a
    float32, so this is a shift and cannot round. Contract L-1."""
    return bitcast[DType.float32](UInt32(bits) << UInt32(16))


def f32_to_bf16_bits_rne(x_in: Float32) -> UInt16:
    """DEVIATION 2901: the narrowing seam, round to nearest even on the
    discarded 16 bits. Contract L-2.

    A NaN narrows to the one quiet NaN word 0x7FC0 (c10::BFloat16's
    round_to_nearest_even, PyTorch's CPU cast, and core/nan_canon.mojo's
    bfloat16 word; lane w641a: it kept the sign and top payload bits, while
    autograd's AMP rounding, a second copy of this body now deleted, wrote
    0x7FC0), so a NaN never narrows to an infinity. An overflow rounds up into the infinity
    encoding, which is what round-to-nearest means at the top of the range.
    A float32 subnormal rounds to its nearest bf16 (a bf16 subnormal or the
    signed zero), as PyTorch's `Tensor.to(torch.bfloat16)` rounds it: the
    rule is integer arithmetic on the bits, the same words on every column
    with no flush-to-zero dependency. Lane w641 (T3 of
    docs/plans/SCIPY_NUMPY_ALIGNMENT_2026-12-21.md, decision D5: ONE bf16
    rounding, the fast build's): the identical build flushed the input
    first (`ftz`), so linalg.to_bf16 and the removed linalg_fast.to_bf16
    answered two words for every subnormal; bf16 has float32's exponent
    range, so the flush threw away values the format holds. Bits change for
    subnormal inputs only, on every column together.
    """
    var b = bitcast[DType.uint32](x_in)
    if (b & UInt32(0x7F800000)) == UInt32(0x7F800000) and (
        b & UInt32(0x007FFFFF)
    ) != UInt32(0):
        return UInt16(0x7FC0)
    var lsb = (b >> UInt32(16)) & UInt32(1)
    var rounded = b + UInt32(0x7FFF) + lsb
    return UInt16(rounded >> UInt32(16))


#: `1.5 * 2^23`. Adding and subtracting it rounds a float32 of magnitude at
#: most `2^22` to an integer under the default rounding mode, and nothing
#: else: no multiply, so contraction has nothing to fuse, and no operation
#: below the smallest normal.
comptime RNE_MAGIC_F32 = Float32(12582912.0)


def f32_round_half_even(x: Float32) -> Float32:
    """DEVIATION 2902: round to the nearest integer, ties to even, for
    `|x| <= 2^22`. Contract L-4. Spelled with the magic constant rather than
    a library `round`, whose tie rule is the library's."""
    if x >= Float32(0.0):
        return (x + RNE_MAGIC_F32) - RNE_MAGIC_F32
    return (x - RNE_MAGIC_F32) + RNE_MAGIC_F32


def pow2_f32(e: Int) -> Float32:
    """DEVIATION 2903: `2^e` as a float32 built from its exponent field.
    Above 127 it is the infinity; below -126 it is `+0.0`, because the
    contract has no subnormal scales (contract L-3)."""
    if e > 127:
        return bitcast[DType.float32](UInt32(0x7F800000))
    if e < -126:
        return Float32(0.0)
    return bitcast[DType.float32](UInt32(e + 127) << UInt32(23))


def f32_exponent(x: Float32) -> Int:
    """`floor(log2 |x|)` for a normal `x`, read off the exponent field.
    Zero and every subnormal answer -127."""
    var b = bitcast[DType.uint32](x)
    return Int((b >> UInt32(23)) & UInt32(0xFF)) - 127


def i32_to_f32_pinned(v: Int32) -> Float32:
    """DEVIATION 2904: the integer accumulator as a float32, contract L-5.

    Exact below `2^24` and rounded to nearest even above it, spelled as two
    exact conversions (a 20-bit high part and a 12-bit low part, each below
    `2^24`), one exact scaling by `2^12`, and ONE float32 addition, so the
    only rounding is the addition's and that one is IEEE's. A backend's own
    int-to-float instruction rounds the same way on every vendor this tree
    ships to, and this spelling is what makes that a construction rather
    than a survey."""
    from std.math import fma

    var neg = v < Int32(0)
    var wide = Int64(v)
    if neg:
        wide = -wide
    var mag = UInt32(wide)
    var hi = Float32(Int(mag >> UInt32(12)))
    var lo = Float32(Int(mag & UInt32(0xFFF)))
    # CONTRACTION CENSUS (lane w96-numerics, 2026-12-14; cpc1-0018 site gemm_int8_mma_tune via gemm/int8_seams.mojo):
    # hi < 2^20 is an integer, so hi * 2^12 is exact and fused or not rounds the same exact sum once; the explicit
    # fma (numerics_int15 `i64_to_f32_pinned`'s form) is the same word on every column and no compiler's choice.
    var r = fma(hi, Float32(4096.0), lo)
    if neg:
        return -r
    return r


#: The quantizer scales a row so its largest magnitude lands in `[64, 128)`:
#: one exponent below the int8 ceiling, which keeps `rne(x * 2^-e)` at most
#: 128 and the clamp below a one-sided event.
comptime INT8_TARGET_EXPONENT = 6


def int8_row_exponent(absmax: Float32) -> Int:
    """DEVIATION 2905: the power-of-two scale of a row, contract L-3.
    `e = floor(log2 absmax) - 6`, so `absmax * 2^-e` is in `[64, 128)`.
    An all-zero row (absmax `0`, after the flush) takes `e = 0`."""
    var a = ftz(absmax)
    if a == Float32(0.0) or a != a:
        return 0
    return f32_exponent(a) - INT8_TARGET_EXPONENT


# The int8 code and dequantization seams (contract L-4, L-6) live in gemm/int8_seams.mojo
# (`quantize_int8_value`, `dequant_int8_pinned`; lane oracle-G3 moved and fixed them, 2026-12-04;
# lane oracle-G3b deleted the old copies here).
