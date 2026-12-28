# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RAFT's PCG generator and its uint64 Lemire draw, and the weighted-bootstrap row draw, one body for the device
kernels (ensemble/decisiontree/batched_levelalgo/quantiles.mojo, ensemble/weighted_bootstrap_device.mojo) and the
host column (ensemble/host/rf_oracle.mojo, which restated them until lane one-body, 2026-12-02). Moved out of
quantiles.mojo unchanged. Integer arithmetic only; no GPU import, so the host column imports this file.

Lane one-body-2 (2026-12-02): ExtraTrees' keyed draws (`extratrees/checks/pcg_rng.mojo`, its builder kernels and
host checks) held a third copy of the generator and of `wmul_64bit`; they use this one now. The three-argument
constructor and `next_i32` / `next_i64` / `next_float` / `next_double` came with them (RAFT `rng_device.cuh:569-572`
and `:619-651`). Its `wmul_64bit` was RAFT's portable carry-counting arm, the same exact 128-bit product as the one
below.

Lane cleanup-e (2026-12-02): `PCGenerator` conforms to `U32Stream`, so its uint32 bounded draw is
core/lemire_draw.mojo's one body (GPU-free, like this file)."""

from core.lemire_draw import U32Stream


@always_inline
def wmul_64bit(a: UInt64, b: UInt64) -> Tuple[UInt64, UInt64]:
    """`raft::wmul_64bit` (`util/integer_utils.hpp:207-233`), returning
    `(hi, lo)`.

    THEIR FILE HAS TWO IMPLEMENTATIONS AND ONLY ONE OF THEM RUNS ON THE
    DEVICE. Under `__CUDA_ARCH__` (`:209-211`) it is two PTX
    instructions:

        asm("mul.hi.u64 %0, %1, %2;" : "=l"(res_hi) : "l"(a), "l"(b));
        asm("mul.lo.u64 %0, %1, %2;" : "=l"(res_lo) : "l"(a), "l"(b));

    i.e. the exact 128-bit product. The `#else` arm (`:213-233`) is a
    32x32 decomposition with explicit carry counting, compiled only for
    the host. `sampleOwnedColumnsKernel` is device code, so THE PATH
    THEIR DISPATCH TAKES IS THE ASM ONE, and what is implemented here is
    that: the exact 128-bit product, by the standard decomposition
    (Mojo has no 128-bit integer and no PTX on Metal). The `#else` arm
    computes the same function, so this agrees with both.
    """
    var a_lo = a & UInt64(0xFFFFFFFF)
    var a_hi = a >> 32
    var b_lo = b & UInt64(0xFFFFFFFF)
    var b_hi = b >> 32

    var t0 = a_lo * b_lo
    var t1 = a_hi * b_lo
    var t2 = a_lo * b_hi
    var t3 = a_hi * b_hi

    var mid = (t0 >> 32) + (t1 & UInt64(0xFFFFFFFF)) + (t2 & UInt64(0xFFFFFFFF))
    var lo = (t0 & UInt64(0xFFFFFFFF)) | (mid << 32)
    var hi = t3 + (t1 >> 32) + (t2 >> 32) + (mid >> 32)
    return (hi, lo)


struct PCGenerator(Copyable, Movable, U32Stream):
    """`raft::random::PCGenerator`, `rng_device.cuh:546-683`.

    Transcribed constant for constant and shift for shift. This is the
    highest-risk construct in the file: `sampleOwnedColumnsKernel` turns
    one 64-bit draw into one row index, so ONE WRONG BIT HERE MOVES A
    ROW, and a moved row moves a quantile, and a moved quantile moves
    every split threshold that uses it. There is no downstream check
    that would notice.

    Its verification is therefore not left to the pipeline check:
    `quantiles_check.mojo` compares draw for draw against RAFT's own
    source compiled by clang++ as a host oracle, in the manner of
    `tools/permutation_oracle/`.
    """

    var pcg_state: UInt64
    var inc: UInt64

    @always_inline
    def __init__(out self, seed: UInt64, subsequence: UInt64, offset: UInt64):
        """RAFT's three-argument public constructor (`rng_device.cuh:569-572`), which is `_init_pcg` (below)."""
        self.pcg_state = UInt64(0)
        self.inc = (subsequence << 1) | UInt64(1)
        _ = self.next_u32()
        self.pcg_state += seed
        _ = self.next_u32()
        self.skipahead(offset)

    @staticmethod
    @always_inline
    def init_pcg(seed: UInt64, subsequence: UInt64, offset: UInt64) -> Self:
        """`_init_pcg` (`rng_device.cuh:671-680`).

        Reached through the three-argument public ctor (`:569-572`) --
        which is the one `quantiles.cuh:63` calls:

            raft::random::PCGenerator gen(seed, uint64_t(sample_idx),
                                          uint64_t(0));

        NOT the `DeviceState` ctor at `:557`, so there is no
        `base_subsequence` in play. Their body:

            pcg_state = uint64_t(0);
            inc       = (subsequence << 1u) | 1u;
            uint32_t discard;
            next(discard);
            pcg_state += seed;
            next(discard);
            skipahead(offset);

        `next(uint32_t&)` resolves to `next_u32` (`:659`), so the two
        discards are 32-bit draws, not 64-bit ones. Getting that
        overload wrong doubles the warm-up and silently reseeds the
        whole forest.
        """
        return Self(seed, subsequence, offset)

    @always_inline
    def skipahead(mut self, offset_in: UInt64):
        """`skipahead` (`rng_device.cuh:576-592`), Brown's arbitrary
        stride. `quantiles.cuh:63` passes `offset = 0`, so the `while`
        body never runs and the tail reduces to
        `pcg_state = pcg_state * 1 + 0`. Kept whole because it is theirs
        and because a nonzero offset must not become a silent no-op.
        """
        var g = UInt64(1)
        var h = UInt64(6364136223846793005)
        var c = UInt64(0)
        var f = self.inc
        var offset = offset_in
        while offset != UInt64(0):
            if (offset & UInt64(1)) != UInt64(0):
                g = g * h
                c = c * h + f
            f = f * (h + UInt64(1))
            h = h * h
            offset >>= 1
        self.pcg_state = self.pcg_state * g + c

    @always_inline
    def next_u32(mut self) -> UInt32:
        """`next_u32` (`rng_device.cuh:599-608`).

            uint64_t oldstate   = pcg_state;
            pcg_state           = oldstate * 6364136223846793005ULL + inc;
            uint32_t xorshifted = ((oldstate >> 18u) ^ oldstate) >> 27u;
            uint32_t rot        = oldstate >> 59u;
            ret = (xorshifted >> rot) | (xorshifted << ((-rot) & 31));

        Two truncations are load-bearing and are written out rather than
        left to a coincidence of widths: `xorshifted` and `rot` are
        assigned into `uint32_t` from 64-bit expressions, so the high
        halves are DISCARDED before the rotate. `(-rot) & 31` is unary
        minus on an unsigned, i.e. `2^32 - rot` wrapped, and at
        `rot == 0` it yields 0 -- which is what stops the C++ from being
        a shift by 32.
        """
        var oldstate = self.pcg_state
        self.pcg_state = oldstate * UInt64(6364136223846793005) + self.inc
        var xorshifted = UInt32(
            (((oldstate >> 18) ^ oldstate) >> 27) & UInt64(0xFFFFFFFF)
        )
        var rot = UInt32((oldstate >> 59) & UInt64(0xFFFFFFFF))
        return (xorshifted >> rot) | (
            xorshifted << ((~rot + UInt32(1)) & UInt32(31))
        )

    @always_inline
    def next_u64(mut self) -> UInt64:
        """`next_u64` (`rng_device.cuh:609-617`), low word FIRST.

            a = next_u32(); b = next_u32();
            ret = uint64_t(a) | (uint64_t(b) << 32);

        Swapping the two calls is a different generator that passes
        every distributional test.
        """
        var a = self.next_u32()
        var b = self.next_u32()
        return UInt64(a) | (UInt64(b) << 32)

    @always_inline
    def next_i32(mut self) -> Int32:
        """`rng_device.cuh:619-626`. Sign bit cleared, not shifted away."""
        var val = self.next_u32()
        return (val & 0x7FFFFFFF).cast[DType.int32]()

    @always_inline
    def next_i64(mut self) -> Int64:
        """`rng_device.cuh:628-635`."""
        var val = self.next_u64()
        return (val & 0x7FFFFFFFFFFFFFFF).cast[DType.int64]()

    @always_inline
    def next_float(mut self) -> Float32:
        """`rng_device.cuh:637-643`, uniform in [0, 1): 24 bits divided by 2**24. NOT the `x * 2.3283064e-10`
        multiply a from-memory PCG would reach for, and NOT `>> 9 | 0x3f800000`."""
        var val = self.next_u32() >> 8
        return val.cast[DType.float32]() / Float32(1 << 24)

    @always_inline
    def next_double(mut self) -> Float64:
        """`rng_device.cuh:645-651`, uniform in [0, 1): 53 bits over 2**53."""
        var val = self.next_u64() >> 11
        return val.cast[DType.float64]() / Float64(1 << 53)


@always_inline
def custom_next_uniform_int_u64(
    mut gen: PCGenerator, start: UInt64, diff: UInt64
) -> UInt64:
    """`raft::random::custom_next` for
    `UniformIntDistParams<OutType, uint64_t>`, `rng_device.cuh:208-231`.

    THE uint64 OVERLOAD, not the uint32 one at `:184-206`, because
    `quantiles.cuh:59` declares

        raft::random::UniformIntDistParams<std::uint64_t, std::uint64_t>

    and it is the SECOND template argument that selects between them.
    The two differ in more than width: the uint32 arm keeps `m` as a
    single `uint64_t` and returns `m >> 32`, the uint64 arm needs a
    128-bit product and returns its high half.

        uint64_t x = 0;  gen.next(x);
        uint64_t s = params.diff;
        wmul_64bit(m_hi, m_lo, x, s);
        if (m_lo < s) {
          uint64_t t = (-s) % s;          // (2^64 - s) mod s
          while (m_lo < t) { gen.next(x); wmul_64bit(m_hi, m_lo, x, s); }
        }
        *val = OutType(m_hi) + params.start;

    This is Lemire's nearly-divisionless bounded draw. `params.end` is
    set by their caller (`quantiles.cuh:61`) and NEVER READ by this
    function -- only `diff` and `start` are.

    THE REJECTION LOOP IS UNREACHABLE AT THEIR CALL SITE, and that is
    worth writing down rather than discovering later: `s` is
    `global_rows`, so `t = 2^64 mod s`, which for any row count that
    fits in memory is under `s` and the loop is entered with probability
    `t / 2^64 < 3e-17`. It is implemented anyway, and the check reaches
    it directly with `diff = 2^63 + 1` where the rejection rate is about
    one half -- an unreached branch is an unchecked branch even when the
    reason it is unreached is arithmetic.
    """
    var x = gen.next_u64()
    var s = diff
    var m = wmul_64bit(x, s)
    var m_hi = m[0]
    var m_lo = m[1]
    if m_lo < s:
        var t = (~s + UInt64(1)) % s
        while m_lo < t:
            x = gen.next_u64()
            var mm = wmul_64bit(x, s)
            m_hi = mm[0]
            m_lo = mm[1]
    return m_hi + start



@always_inline
def weight_quantum(bits: UInt32, max_bits: UInt32) -> UInt64:
    """The integer weight of a non-negative Float32 given by its bit
    pattern, on the scale that puts the largest weight (`max_bits`, sign
    cleared) in [2^30, 2^31). Zero stays zero; any other weight is at
    least 1. The one body of the device's integer CDF
    (ensemble/weighted_bootstrap_device.mojo) and the host column's
    (ensemble/host/rf_oracle.mojo `host_weight_qcdf`)."""
    if (bits & UInt32(0x7FFFFFFF)) == UInt32(0):
        return UInt64(0)
    var e = Int((bits >> 23) & UInt32(0xFF))
    var sig = UInt64(Int(bits & UInt32(0x7FFFFF)))
    if e == 0:
        # subnormal: the exponent of e == 1, no hidden bit
        e = 1
    else:
        sig = sig | UInt64(0x800000)
    var em = Int((max_bits >> 23) & UInt32(0xFF))
    if em == 0:
        em = 1
    var d = e - em + 7
    var q = UInt64(0)
    if d >= 0:
        q = sig << UInt64(d)
    elif d > -24:
        q = sig >> UInt64(-d)
    if q == UInt64(0):
        q = UInt64(1)
    return q


@always_inline
def wb_draw_row(cdf: MutPointer[UInt64, MutAnyOrigin], n_rows: Int, seed: UInt64, sub: UInt64) -> Int32:
    """One weighted-bootstrap row: an integer in [0, total) from the PCG stream (seed, subsequence `sub`), then
    `upper_bound` over the integer CDF -- the first row whose cumulative quantum is STRICTLY GREATER than the draw,
    clamped to the last row. The one body of `weighted_bootstrap_rows_kernel` and the host column
    (ensemble/host/rf_oracle.mojo)."""
    var total = cdf.unsafe_load(n_rows - 1)
    var gen = PCGenerator.init_pcg(seed, sub, UInt64(0))
    var u = custom_next_uniform_int_u64(gen, UInt64(0), total)
    var lo = 0
    var hi = n_rows
    while lo < hi:  # small-loop(log2 n_rows: a binary search)
        var mid = (lo + hi) // 2
        if cdf.unsafe_load(mid) <= u:
            lo = mid + 1
        else:
            hi = mid
    if lo > n_rows - 1:
        lo = n_rows - 1
    return Int32(lo)
