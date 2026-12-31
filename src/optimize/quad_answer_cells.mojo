# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ANSWERS OF tanhsinh, nsum, fixed_quad AND qmc_quad WHERE A SESSION ON A DEVICE KEEPS THEM (lane w1318): the last
arithmetic of each function, which optimize/quad_fn_entry.mojo and optimize/quad_elementwise.mojo make on the host from the
words a round brings home, made on the column by the same operations in the same order, so the words are the same ones. The
driver copies them into the RESULT's own device words (optimize/quad_column.mojo `take_device`). Launched for such a call
alone; one function a launch (optimize/quad_cells.mojo `quad_cell`).

Python-free; no allocation, no module state."""
from std.memory import bitcast
from core.d64_words import (
    D64, D64_INF, D64_NAN, D64_ZERO, dabs, dadd, ddiv, dexp, dfrom_int, dlog, dlt, dmul, dneg, dsqrt, dsub,
)
from optimize.quad_words import SUM_WORDS, TSS_GOES_ON, QuadArgs

comptime _PW = MutPointer[UInt64, MutAnyOrigin]

#: 2^-23, the rounding of a float32 value (optimize/points_asked_cells.mojo PA_UNIT), and its logarithm as the entry's `_stated` has it
comptime _UNIT = UInt64(0x3E80000000000000)
comptime _LOG_UNIT = bitcast[DType.uint64](Float64(15.942385152878742))
comptime _PI = bitcast[DType.uint64](Float64(3.141592653589793))

#: QC_ANSWER_NUMBERS' i7: what the least error of an answer is
comptime QA_AS_FOUND = 0
comptime QA_ROUNDED = 1      # the program calls the library, whose values are float32 numbers
comptime QA_ROUNDED_LOG = 2  # and they are logarithms

#: QC_ANSWER_WHOLES' i5: which whole number of an element
comptime QA_COUNT = 0        # a count, as it is
comptime QA_STATUS = 1       # tanhsinh's status: the word, its sign turned; TSS_GOES_ON, at the last level, is -2
comptime QA_LEVEL = 2        # the last level taken, from the estimates made; -1: none
comptime QA_SIGNED = 3       # nsum's status: the word, its sign turned


@always_inline
def answer_numbers_unit(u: Int, a: QuadArgs, w: _PW):
    """QC_ANSWER_NUMBERS. i0 the elements' states, i1 their stride, i2 the answers: i3 values, then i3 errors; i4, i5 the two
    words of a state, i6 the word that says the limits fall (the value is then turned; -1: none does), i7 QA_*."""
    var st = w.unsafe_offset(a.i0 + u * a.i1)
    var value = st[unsafe_offset=a.i4]
    if a.i6 >= 0:
        if st[unsafe_offset=a.i6] != UInt64(0):
            value = dneg(value)
    var error = st[unsafe_offset=a.i5]
    if a.i7 != QA_AS_FOUND:
        var least = dmul(_UNIT, dabs(value))
        if a.i7 == QA_ROUNDED_LOG:
            least = dsub(value, _LOG_UNIT)
        if dlt(error, least):
            error = least
    w[unsafe_offset=a.i2 + u] = value
    w[unsafe_offset=a.i2 + a.i3 + u] = error


@always_inline
def _whole(word: UInt64, form: Int, least: Int) -> Int:
    var v = Int(word)
    if form == QA_STATUS:
        return -2 if v == TSS_GOES_ON else -v
    if form == QA_LEVEL:
        return least + v - 1 if v > 0 else -1
    return -v if form == QA_SIGNED else v


@always_inline
def answer_wholes_unit(u: Int, a: QuadArgs, w: _PW):
    """QC_ANSWER_WHOLES. Elements 2 u and 2 u + 1 of i3: word i4 of each state (i0, i1) as an int32, the first in the low half
    of word u of the answers at i2; i5 QA_*, i6 the first level."""
    var word = UInt64(0)
    for k in range(2):  # small-loop(a word's two numbers)
        var e = 2 * u + k
        if e < a.i3:
            var v = _whole(w[unsafe_offset=a.i0 + e * a.i1 + a.i4], a.i5, a.i6)
            word |= (Int64(v).cast[DType.uint64]() & UInt64(0xFFFFFFFF)) << UInt64(32 * k)
    w[unsafe_offset=a.i2 + u] = word


@always_inline
def answer_scaled_unit(u: Int, a: QuadArgs, w: _PW):
    """QC_ANSWER_SCALED. i0 the sums, SUM_WORDS an output, i1 the word that holds half the range, i2 the answers."""
    w[unsafe_offset=a.i2 + u] = dmul(w[unsafe_offset=a.i0 + SUM_WORDS * u], w[unsafe_offset=a.i1])


@always_inline
def _estimate(k: Int, a: QuadArgs, w: _PW) -> D64:
    """Estimate k's mean value, or (i4) its logarithm: its values were taken over their largest."""
    var v = ddiv(w[unsafe_offset=a.i0 + SUM_WORDS * k], dfrom_int(a.i3))
    if a.i4 != 0:
        v = dadd(dlog(v), w[unsafe_offset=a.i5 + k])
    return v


@always_inline
def answer_qmc_unit(u: Int, a: QuadArgs, w: _PW):
    """QC_ANSWER_QMC, one unit a call: the mean of i1 estimates (at most QUAD_RUN: one run of a sum) and its standard error, in
    the order the entry adds them in (optimize/quad_fn_entry.mojo `_qmc_quad`). i0 the sums, i3 the points of an estimate, i4
    whether the answers are logarithms, i5 the estimates' largest values then, i6 the word that holds the volume, i7 whether
    the integral is negative; at i2 the integral, its imaginary part (a negative one's logarithm) and the error."""
    var peak: D64 = D64_ZERO
    if a.i4 != 0:  # the largest estimate's logarithm is taken out, and put back into the two answers
        peak = _estimate(0, a, w)
        for k in range(1, a.i1):  # one run of the estimates
            var v = _estimate(k, a, w)
            if dlt(peak, v):
                peak = v
        if not dlt(dabs(peak), D64_INF):
            peak = D64_ZERO
    var volume = w[unsafe_offset=a.i6]
    var mean: D64 = D64_ZERO
    var spread: D64 = D64_ZERO
    for second in range(2):  # small-loop(the mean, then the squares around it)
        for k in range(a.i1):  # one run of the estimates
            var v = _estimate(k, a, w)
            if a.i4 != 0:
                v = dexp(dsub(v, peak))
            v = dmul(v, volume)
            if second == 0:
                mean = dadd(mean, v)
            else:
                var apart = dsub(v, mean)
                spread = dadd(spread, dmul(apart, apart))
        if second == 0:
            mean = ddiv(mean, dfrom_int(a.i1))
    var error: D64 = D64_NAN  # (one estimate has no spread)
    if a.i1 > 1:
        error = dsqrt(ddiv(ddiv(spread, dfrom_int(a.i1 - 1)), dfrom_int(a.i1)))
    var dst = w.unsafe_offset(a.i2)
    dst[unsafe_offset=1] = D64_ZERO
    if a.i4 != 0:
        dst[unsafe_offset=0] = dadd(dlog(mean), peak)
        dst[unsafe_offset=1] = _PI
        dst[unsafe_offset=2] = dadd(dlog(error), peak)
    else:
        dst[unsafe_offset=0] = dneg(mean) if a.i7 != 0 else mean
        dst[unsafe_offset=2] = error
