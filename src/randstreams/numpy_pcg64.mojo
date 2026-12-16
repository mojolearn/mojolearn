# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""NUMPY'S `default_rng(seed)` STREAM, BIT FOR BIT, ON THE HOST (lane recipe-core, 2026-12-07; Andrew: "YES GO IN
CORE"): what the recipe's built-in data generators draw (bindings/mojolearn/_verify_recipe.py `generate`:
`np.random.default_rng(seed)`, then `standard_normal` and `integers`), so a recipe's data bytes are the same whether
NumPy or the core makes them. This is NOT the RANDSTREAM family's own generator (randstreams/stream.mojo: Philox4x32-10,
the counter layout every device kernel reads); it is NumPy's sequential PCG64 stream, which a recipe names by its seed
and which no kernel reads. Host only, serial by nature: one stream is one recurrence (state k+1 is a function of state
k), and the recipe's arrays are a few thousand values made once per verify.

THE ALGORITHMS (NumPy 1.17+ / 2.x, numpy/random; each piece below names its source):
  * SeedSequence (bit_generator.pyx, M. E. O'Neill's seed_seq_fe): the seed's 32-bit words (`_int_to_uint32_array`:
    0 is [0]), mixed into a pool of 4 words by `hashmix` / `mix` (INIT_A, MULT_A, MIX_MULT_L, MIX_MULT_R, XSHIFT 16),
    then `generate_state(4, uint64)`: 8 words by INIT_B / MULT_B, read as 4 little-endian uint64.
  * PCG64 (pcg64.h / pcg64.c `pcg64_set_seed`): state = (val[0] << 64) | val[1], inc = (val[2] << 64) | val[3];
    `pcg_setseq_128_srandom_r`: state 0, inc (inc << 1) | 1, step, state += seed, step. A draw steps
    `state = state * 0x2360ED051FC65DA44385DF649FCCF645 + inc` (mod 2^128), then XSL-RR: rotr64(hi ^ lo, hi >> 58).
  * next_uint32 (pcg64.h `pcg64_next32`): the low half of a 64-bit draw, its high half kept for the next call
    (`has_uint32`), a stash every 32-bit draw shares and no 64-bit draw touches. next_double: (next64 >> 11) * 2^-53.
  * standard_normal (distributions.c `random_standard_normal`): the 256-level ziggurat over next_uint64 (idx = r &
    0xff, sign = bit 8, rabs = the next 52 bits; x = rabs * wi[idx]; accept when rabs < ki[idx]; the tail (idx 0):
    xx = -inv_r * log1p(-U), yy = -log1p(-U) until yy + yy > xx * xx; the wedge: (fi[idx-1] - fi[idx]) * U + fi[idx]
    < exp(-0.5 x x)). The tables ki / wi / fi are NumPy's own words (ziggurat_constants.h), GENERATED into
    randstreams/numpy_ziggurat_tables.mojo by tools/ops/gen_numpy_ziggurat.py, which reads them out of the installed
    NumPy and proves them by drawing (never typed by hand).
  * integers(low, high, size) of int64 (_bounded_integers.pyx `_rand_int64`, distributions.c
    `random_bounded_uint64_fill`, use_masked False): rng = high - low - 1; 0: low; rng < 2^32 - 1: Lemire's bounded
    32-bit draw on next_uint32 (`buffered_bounded_lemire_uint32`); 2^32 - 1: next_uint32; else the 64-bit Lemire draw on
    next_uint64 (`bounded_lemire_uint64`), 2^64 - 1: next_uint64.
Floating steps: the ziggurat's product rabs * wi is exact-rounded once; the wedge's (a - b) * U + c is a product then an
add (no fusion: `pinned_mul_f64`, as NumPy's C evaluates it); log1p and exp are the owned binary64 forms
(core/tails64.mojo `log1p64`, checks/numerics.mojo `identical_exp64`; lane mathlint, 2026-12-09), not the machine's
libm that NumPy's `npy_log1p` / `exp` call: every column's host draws the same words, and they differ from a libm
only in the last place, where a tail draw's value (a float32 array after the recipe's cast) almost never moves.

CARE: nothing here is on a product path. A stream is made once per recipe (one table build) and draws a few thousand
values; no allocation per draw.
"""
from std.memory import bitcast
from checks.numerics import pinned_mul_f64, identical_exp64
# lane mathlint (2026-12-09): the ziggurat's tail and wedge take the owned binary64 log1p / exp (core/tails64.mojo
# log1p64, checks/numerics.mojo identical_exp64), not the machine's libm, so every column's host draws the same words
# (a recipe record of other data is refused by recipe_run_entry `check_against`). They match NumPy's libm except in
# the last place of a rare tail draw, which the recipe's float32 arrays round away almost always.
from core.tails64 import log1p64
from randstreams.numpy_ziggurat_tables import numpy_zig_ki, numpy_zig_wi_bits, numpy_zig_fi_bits

# SeedSequence (bit_generator.pyx)
comptime _INIT_A: UInt32 = 0x43B0D7E5
comptime _MULT_A: UInt32 = 0x931E8875
comptime _INIT_B: UInt32 = 0x8B51F9DD
comptime _MULT_B: UInt32 = 0x58F38DED
comptime _MIX_MULT_L: UInt32 = 0xCA01F9DD
comptime _MIX_MULT_R: UInt32 = 0x4973F715
comptime _XSHIFT: UInt32 = 16
comptime _POOL = 4
# PCG64's multiplier (PCG_DEFAULT_MULTIPLIER_128), high and low halves
comptime _MULT_HI: UInt64 = 0x2360ED051FC65DA4
comptime _MULT_LO: UInt64 = 0x4385DF649FCCF645
# the ziggurat's tail (distributions.h ziggurat_nor_r, ziggurat_nor_inv_r)
comptime NUMPY_ZIG_R: Float64 = 3.6541528853610087963519472518
comptime NUMPY_ZIG_INV_R: Float64 = 0.27366123732975827203338247596
comptime _TWO_M53: Float64 = 1.0 / 9007199254740992.0


@always_inline
def _hashmix(value: UInt32, mut hash_const: UInt32) -> UInt32:
    var v = value ^ hash_const
    hash_const = hash_const * _MULT_A
    v = v * hash_const
    return v ^ (v >> _XSHIFT)


@always_inline
def _mix(x: UInt32, y: UInt32) -> UInt32:
    var result = _MIX_MULT_L * x - _MIX_MULT_R * y
    return result ^ (result >> _XSHIFT)


def numpy_seed_words(seed: UInt64) -> List[UInt32]:
    """`_int_to_uint32_array(seed)`: its 32-bit words, least significant first; 0 is [0]."""
    var words = List[UInt32]()
    if seed == 0:
        words.append(UInt32(0))
        return words^
    var n = seed
    while n > 0:  # small-loop(at most two words)
        words.append(UInt32(n & 0xFFFFFFFF))
        n = n >> 32
    return words^


def numpy_seed_state(entropy: List[UInt32]) -> List[UInt64]:
    """SeedSequence(entropy).generate_state(4, np.uint64): the pool mixed from `entropy` (no spawn key), then 8 words
    read as 4 little-endian uint64."""
    var pool = List[UInt32](length=_POOL, fill=UInt32(0))
    var hash_const = _INIT_A
    for i in range(_POOL):  # small-loop(the pool's four words)
        pool[i] = _hashmix(entropy[i] if i < len(entropy) else UInt32(0), hash_const)
    for i_src in range(_POOL):  # small-loop(the pool's words, each mixed into the others)
        for i_dst in range(_POOL):  # small-loop(the pool's words)
            if i_src != i_dst:
                pool[i_dst] = _mix(pool[i_dst], _hashmix(pool[i_src], hash_const))
    for i_src in range(_POOL, len(entropy)):  # small-loop(entropy words beyond the pool)
        for i_dst in range(_POOL):  # small-loop(the pool's words)
            pool[i_dst] = _mix(pool[i_dst], _hashmix(entropy[i_src], hash_const))
    var state = List[UInt32](length=8, fill=UInt32(0))
    var hb = _INIT_B
    for i_dst in range(8):  # small-loop(the eight output words)
        var v = pool[i_dst % _POOL] ^ hb
        hb = hb * _MULT_B
        v = v * hb
        state[i_dst] = v ^ (v >> _XSHIFT)
    var out = List[UInt64](length=4, fill=UInt64(0))
    for k in range(4):  # small-loop(four uint64 words)
        out[k] = UInt64(state[2 * k]) | (UInt64(state[2 * k + 1]) << 32)
    return out^


@always_inline
def _mul_wide(a: UInt64, b: UInt64) -> Tuple[UInt64, UInt64]:
    """The 128-bit product a * b as (high, low), from four exact 32 x 32 -> 64 products."""
    comptime M: UInt64 = 0xFFFFFFFF
    var a_lo = a & M
    var a_hi = a >> 32
    var b_lo = b & M
    var b_hi = b >> 32
    var p0 = a_lo * b_lo
    var p1 = a_lo * b_hi
    var p2 = a_hi * b_lo
    var p3 = a_hi * b_hi
    var mid = (p0 >> 32) + (p1 & M) + (p2 & M)
    var lo = (p0 & M) | (mid << 32)
    var hi = p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32)
    return (hi, lo)


struct NumpyRng(Movable):
    """`np.random.default_rng(seed)`: PCG64 seeded through SeedSequence, its 32-bit stash, and the ziggurat tables
    (built once per stream)."""
    var hi: UInt64
    var lo: UInt64
    var inc_hi: UInt64
    var inc_lo: UInt64
    var has_uint32: Bool
    var uinteger: UInt32
    var ki: List[UInt64]
    var wi: List[Float64]
    var fi: List[Float64]

    def __init__(out self, seed: UInt64):
        var val = numpy_seed_state(numpy_seed_words(seed))
        # pcg64_set_seed: seed = (val[0] << 64) | val[1], inc = (val[2] << 64) | val[3]; srandom_r
        self.inc_hi = (val[2] << 1) | (val[3] >> 63)
        self.inc_lo = (val[3] << 1) | UInt64(1)
        self.hi = UInt64(0)
        self.lo = UInt64(0)
        self.has_uint32 = False
        self.uinteger = UInt32(0)
        self.ki = numpy_zig_ki()
        var wb = numpy_zig_wi_bits()
        var fb = numpy_zig_fi_bits()
        self.wi = List[Float64](capacity=len(wb))
        self.fi = List[Float64](capacity=len(fb))
        for i in range(len(wb)):  # small-loop(256 table words, once per stream)
            self.wi.append(bitcast[DType.float64](wb[i]))
        for i in range(len(fb)):  # small-loop(256 table words, once per stream)
            self.fi.append(bitcast[DType.float64](fb[i]))
        self._step()
        var lo = self.lo + val[1]
        var carry = UInt64(1) if lo < self.lo else UInt64(0)
        self.hi = self.hi + val[0] + carry
        self.lo = lo
        self._step()

    @always_inline
    def _step(mut self):
        """state = state * MULT + inc (mod 2^128)."""
        var wide = _mul_wide(self.lo, _MULT_LO)
        var hi = wide[0] + self.lo * _MULT_HI + self.hi * _MULT_LO
        var lo = wide[1] + self.inc_lo
        var carry = UInt64(1) if lo < wide[1] else UInt64(0)
        self.hi = hi + self.inc_hi + carry
        self.lo = lo

    def next64(mut self) -> UInt64:
        """pcg64_random_r: step, then XSL-RR of the new state."""
        self._step()
        var v = self.hi ^ self.lo
        var rot = self.hi >> 58
        return (v >> rot) | (v << ((UInt64(64) - rot) & UInt64(63)))

    def next32(mut self) -> UInt32:
        """pcg64_next32: the stashed high half, else the low half of a new draw (its high half stashed)."""
        if self.has_uint32:
            self.has_uint32 = False
            return self.uinteger
        var nxt = self.next64()
        self.has_uint32 = True
        self.uinteger = UInt32(nxt >> 32)
        return UInt32(nxt & 0xFFFFFFFF)

    def next_double(mut self) -> Float64:
        return Float64(self.next64() >> 11) * _TWO_M53

    def standard_normal(mut self) -> Float64:
        """random_standard_normal: the ziggurat (module note)."""
        while True:  # the ziggurat's rejection: 99.3% of draws return on the first pass
            var r = self.next64()
            var idx = Int(r & 0xFF)
            r = r >> 8
            var sign = r & 1
            var rabs = (r >> 1) & 0x000FFFFFFFFFFFFF
            var x = Float64(rabs) * self.wi[idx]
            if (sign & 1) != 0:
                x = -x
            if rabs < self.ki[idx]:
                return x
            if idx == 0:
                while True:  # the tail's rejection
                    # audit w95a-census-ab (2026-12-14, contraction census site recipe_data::_gen_sequence): the
                    # tail's product is pinned, so `NUMPY_ZIG_R + xx` below is a rounded product then the add on
                    # every column (NumPy's C), never an fma the backend chose. Bits change (tail draws only).
                    var xx = pinned_mul_f64(-NUMPY_ZIG_INV_R, log1p64(-self.next_double()))
                    var yy = -log1p64(-self.next_double())
                    if yy + yy > pinned_mul_f64(xx, xx):
                        if ((rabs >> 8) & 1) != 0:
                            return -(NUMPY_ZIG_R + xx)
                        return NUMPY_ZIG_R + xx
            else:
                var u = self.next_double()
                var lhs = pinned_mul_f64(self.fi[idx - 1] - self.fi[idx], u) + self.fi[idx]
                if lhs < identical_exp64(pinned_mul_f64(-0.5 * x, x)):
                    return x

    def fill_standard_normal(mut self, mut dst: List[Float64], n: Int):
        """`standard_normal(n)` appended to dst, in order."""
        for _ in range(n):  # serial by nature: one stream, draw after draw
            dst.append(self.standard_normal())

    def bounded(mut self, rng: UInt64) -> UInt64:
        """One draw in [0, rng] (random_bounded_uint64_fill's body, use_masked False; the caller adds `off`)."""
        if rng == 0:
            return UInt64(0)
        if rng <= 0xFFFFFFFF:
            if rng == 0xFFFFFFFF:
                return UInt64(self.next32())
            var r32 = UInt32(rng)
            var excl = r32 + UInt32(1)
            var m = UInt64(self.next32()) * UInt64(excl)
            var leftover = UInt32(m & 0xFFFFFFFF)
            if leftover < excl:
                var threshold = (UInt32(0xFFFFFFFF) - r32) % excl
                while leftover < threshold:  # Lemire's rejection (rare)
                    m = UInt64(self.next32()) * UInt64(excl)
                    leftover = UInt32(m & 0xFFFFFFFF)
            return m >> 32
        if rng == 0xFFFFFFFFFFFFFFFF:
            return self.next64()
        var excl64 = rng + 1
        var wide = _mul_wide(self.next64(), excl64)
        if wide[1] < excl64:
            var threshold64 = (UInt64(0xFFFFFFFFFFFFFFFF) - rng) % excl64
            while wide[1] < threshold64:  # Lemire's rejection (rare)
                wide = _mul_wide(self.next64(), excl64)
        return wide[0]

    def integers(mut self, low: Int, high: Int) raises -> Int:
        """One `integers(low, high)` of int64 (high exclusive), refused as NumPy refuses an empty range."""
        if high <= low:
            raise Error("ValueError: low >= high")
        var off = UInt64(low) if low >= 0 else UInt64(0) - UInt64(-low)
        var span = UInt64(high - low - 1)
        return Int(Int64(off + self.bounded(span)))
