# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHICH FORMAT CAN HOLD WHICH TENSOR (differentiate.precision_plan and hold_formats): the cells of both, one body on every column. Everything here is whole
numbers of a float32's own words and 64-bit words (core/d64_words.mojo), so a plan is the same on every device.

THE FORMATS and their scales are linalg's own (core/schema/functions/linalg_fp8.json, linalg's int8 and int4): a scale is the largest power of two not above
the largest magnitude that shares it, over the format's largest power of two, and never under the format's floor. A number is then at most HALF THE SPACING of
the format's numbers around it from the one that is kept, or, past the format's largest number, its distance to that one: the bound
tools/ops/format_record.py holds the kernels to. 0 is held exactly.

THE PLAN'S TABLE, a row a tensor and a column a format: sum over the tensor's numbers of |slope| times that bound: to first order the most the answer can move.

THE STAGES (each a launch, or a host loop over the same units):
  PC_BLOCK    the largest magnitude of 32 neighbours of a row (MXFP8's and MXFP4's scale)
  PC_ROW      of a row, from its blocks' (INT8, INT4)        PC_TENSOR  of a tensor, from its rows' (FP16, FP8, FP4)
  PC_ERROR    a block's sum in one format                    PC_CHUNK, PC_TOTAL  the blocks' sums added 64 at a time, then a tensor's
  PC_HOLD     hold_formats: a number in its tensor's format
CARE: a unit reads at most 64 words of the stage before. No state."""
from std.memory import bitcast
from core.cast_in import f64_to_f32_bits
from core.d64_words import D64, D64_ZERO, dabs, dadd, dfrom_f32, dfrom_int, dlt, dmul, dsub
from differentiate.words import PF, PI, PW

#: the formats, in the order of their codes
comptime PF_FP32 = 0
comptime PF_BF16 = 1
comptime PF_FP16 = 2
comptime PF_FP8 = 3
comptime PF_MXFP8 = 4
comptime PF_INT8 = 5
comptime PF_FP4 = 6
comptime PF_MXFP4 = 7
comptime PF_INT4 = 8
comptime PC_FORMATS = 9

comptime PC_BLOCK = 0
comptime PC_ROW = 1
comptime PC_TENSOR = 2
comptime PC_ERROR = 3
comptime PC_CHUNK = 4
comptime PC_TOTAL = 5
comptime PC_HOLD = 6

#: numbers that share a scale of MXFP8 and MXFP4, and block sums one unit adds
comptime PC_WIDE = 32
comptime PC_SHARE = 64

# the layout's words (`spec`): four counts, then by tensor (and one past the last) where its numbers, rows, blocks and chunks begin, its columns, its format
comptime PC_T = 0
comptime PC_B = 1
comptime PC_R = 2
comptime PC_C = 3
comptime PC_HEAD = 4
comptime PC_OFF = 0
comptime PC_ROWS = 1
comptime PC_BLOCKS = 2
comptime PC_CHUNKS = 3
comptime PC_COLS = 4
comptime PC_KEPT = 5
comptime PC_PARTS = 6

comptime _D64_NAN = UInt64(0x7FF8000000000000)
comptime _INFINITE = 0x7F800000


@always_inline
def pc_at(spec: PI, part: Int, t: Int) -> Int:
    return Int(spec[unsafe_offset=PC_HEAD + part * (Int(spec[unsafe_offset=PC_T]) + 1) + t])


@always_inline
def _tensor_of(spec: PI, part: Int, u: Int) -> Int:
    """The tensor that holds unit u of `part`: the last one that begins at u or before."""
    var low = 0
    var high = Int(spec[unsafe_offset=PC_T]) - 1
    while low < high:  # small-loop(halvings of the tensors)
        var middle = (low + high + 1) // 2
        if pc_at(spec, part, middle) <= u:
            low = middle
        else:
            high = middle - 1
    return low


@always_inline
def _digits(f: Int) -> Int:
    """Fraction bits; an integer's are its bits but the sign."""
    if f == PF_BF16:
        return 7
    if f == PF_FP16:
        return 10
    if f == PF_FP8 or f == PF_MXFP8:
        return 3
    if f == PF_INT8:
        return 6
    return 2 if f == PF_INT4 else 1


@always_inline
def _top(f: Int) -> Int:
    """The exponent of the largest power of two."""
    if f == PF_FP16:
        return 15
    if f == PF_FP8 or f == PF_MXFP8:
        return 8
    return 6 if f == PF_INT8 else 2


@always_inline
def _least(f: Int) -> Int:
    """The exponent under which the spacing no longer shrinks: an integer's is its top."""
    if f == PF_BF16:
        return -126
    if f == PF_FP16:
        return -14
    if f == PF_FP8 or f == PF_MXFP8:
        return -6
    if f == PF_INT8:
        return 6
    return 2 if f == PF_INT4 else 0


@always_inline
def _largest(f: Int) -> Int:
    """The largest number at a scale of 1, a whole one (bfloat16's is past every use here: 0)."""
    if f == PF_FP16:
        return 65504
    if f == PF_FP8 or f == PF_MXFP8:
        return 448
    if f == PF_INT8:
        return 127
    if f == PF_INT4:
        return 7
    return 6 if f == PF_FP4 or f == PF_MXFP4 else 0


@always_inline
def _power(k: Int) -> D64:
    """2^k, k from -1022 to 1023."""
    return UInt64(k + 1023) << 52


@always_inline
def _exponent(bits: Int) -> Int:
    """Of a magnitude's word that is not 0: the exponent of the largest power of two not above it, a subnormal number's too."""
    var e = bits >> 23
    if e > 0:
        return e - 127
    var m = bits
    var at = 0
    if m >= 1 << 16:
        m >>= 16
        at += 16
    if m >= 1 << 8:
        m >>= 8
        at += 8
    if m >= 1 << 4:
        m >>= 4
        at += 4
    if m >= 1 << 2:
        m >>= 2
        at += 2
    if m >= 2:
        at += 1
    return at - 149


@always_inline
def _scale(f: Int, most: Int) -> Int:
    """The scale's exponent for the largest magnitude's word `most`, not 0."""
    if f == PF_BF16:
        return 0
    var e = _exponent(most) - _top(f)
    if f == PF_FP16:
        return max(e, -125)
    return e if f == PF_INT8 or f == PF_INT4 else max(e, -127)


@always_inline
def _step(f: Int, bits: Int, scale: Int) -> Int:
    """The exponent of the spacing of the format's numbers around a magnitude."""
    return max(_exponent(bits) - scale, _least(f)) - _digits(f) + scale


@always_inline
def _shared(spec: PI, marks: PI, f: Int, t: Int, row: Int, block: Int) -> Int:
    """The word of the largest magnitude that shares a scale with the numbers of `block`."""
    var blocks = Int(spec[unsafe_offset=PC_B])
    if f == PF_MXFP8 or f == PF_MXFP4:
        return Int(marks[unsafe_offset=block])
    if f == PF_INT8 or f == PF_INT4:
        return Int(marks[unsafe_offset=blocks + row])
    return Int(marks[unsafe_offset=blocks + Int(spec[unsafe_offset=PC_R]) + t])


@always_inline
def _magnitude(x: Float32) -> Int:
    return Int(bitcast[DType.uint32](x) & UInt32(0x7FFFFFFF))


@always_inline
def _bound(f: Int, x: Float32, scale: Int) -> D64:
    """How far x may be from the number that is kept (module note)."""
    var bits = _magnitude(x)
    if bits == 0:
        return D64_ZERO
    var half = _power(_step(f, bits, scale) - 1)
    var largest = _largest(f)
    if largest > 0:
        var past = dsub(dabs(dfrom_f32(x)), dmul(dfrom_int(largest), _power(scale)))
        if dlt(half, past):
            half = past
    if f == PF_INT8 or f == PF_INT4:
        half = dadd(half, _power(-126))  # (an integer format takes a number below float32's least normal one for 0)
    return half


@always_inline
def _kept(f: Int, x: Float32, scale: Int) -> Float32:
    """The format's number nearest x, ties to the even one."""
    var bits = _magnitude(x)
    var e = bits >> 23
    var m = bits if e == 0 else (bits & 0x7FFFFF) | 0x800000
    var unit = -149 if e == 0 else e - 150  # x is m 2^unit
    var step = _step(f, bits, scale)
    var drop = step - unit
    var made = dabs(dfrom_f32(x))
    if drop > 0:
        var whole = 0
        if drop < 26:
            whole = m >> drop
            var rest = m - (whole << drop)
            var middle = 1 << (drop - 1)
            if rest > middle or (rest == middle and whole & 1 == 1):
                whole += 1
        made = dmul(dfrom_int(whole), _power(step)) if whole > 0 else D64_ZERO
    var largest = _largest(f)
    if largest > 0:
        var most = dmul(dfrom_int(largest), _power(scale))
        if dlt(most, made):
            made = most
    var word = f64_to_f32_bits(made) | (bitcast[DType.uint32](x) & UInt32(0x80000000))
    return bitcast[DType.float32](word)


@always_inline
def pc_hold_tensor(f: Int, x: PF, rows: Int, cols: Int):
    """A whole tensor in format f, in its place, in one thread (differentiate/program_nodes.mojo): the numbers of PC_HOLD."""
    if f == PF_FP32:
        return
    var wide = rows * cols  # the numbers that share a scale
    var line = wide         # and the row they are cut from
    if f == PF_INT8 or f == PF_INT4:
        wide = cols
        line = cols
    elif f == PF_MXFP8 or f == PF_MXFP4:
        wide = PC_WIDE
        line = cols
    for first in range(0, rows * cols, line):  # the rows
        for at in range(first, first + line, wide):  # the numbers that share a scale
            var last = min(at + wide, first + line)
            var most = 0
            for k in range(at, last):  # one scale's numbers
                most = max(most, _magnitude(x[unsafe_offset=k]))
            if most == 0 or most >= _INFINITE:
                continue
            var scale = _scale(f, most)
            for k in range(at, last):  # one scale's numbers
                if _magnitude(x[unsafe_offset=k]) > 0:
                    x[unsafe_offset=k] = _kept(f, x[unsafe_offset=k], scale)


@always_inline
def pc_unit[STAGE: Int](u: Int, spec: PI, values: PF, slopes: PF, marks: PI, sums: PW, dst: PF):
    """Unit u of a stage (module note)."""
    var blocks = Int(spec[unsafe_offset=PC_B])
    var rows = Int(spec[unsafe_offset=PC_R])
    comptime if STAGE == PC_BLOCK:
        var t = _tensor_of(spec, PC_BLOCKS, u)
        var cols = pc_at(spec, PC_COLS, t)
        var each = (cols + PC_WIDE - 1) // PC_WIDE
        var here = u - pc_at(spec, PC_BLOCKS, t)
        var row = here // each
        var first = (here - row * each) * PC_WIDE
        var at = pc_at(spec, PC_OFF, t) + row * cols + first
        var most = 0
        for j in range(min(PC_WIDE, cols - first)):  # small-loop(one block's numbers)
            most = max(most, _magnitude(values[unsafe_offset=at + j]))
        marks[unsafe_offset=u] = Int32(most)
    elif STAGE == PC_ROW:
        var t = _tensor_of(spec, PC_ROWS, u)
        var each = (pc_at(spec, PC_COLS, t) + PC_WIDE - 1) // PC_WIDE
        var first = pc_at(spec, PC_BLOCKS, t) + (u - pc_at(spec, PC_ROWS, t)) * each
        var most = 0
        for j in range(each):  # one row's blocks
            most = max(most, Int(marks[unsafe_offset=first + j]))
        marks[unsafe_offset=blocks + u] = Int32(most)
    elif STAGE == PC_TENSOR:
        var most = 0
        for r in range(pc_at(spec, PC_ROWS, u), pc_at(spec, PC_ROWS, u + 1)):  # one tensor's rows
            most = max(most, Int(marks[unsafe_offset=blocks + r]))
        marks[unsafe_offset=blocks + rows + u] = Int32(most)
    elif STAGE == PC_ERROR:
        var block = u // PC_FORMATS
        var f = u - block * PC_FORMATS
        var t = _tensor_of(spec, PC_BLOCKS, block)
        var cols = pc_at(spec, PC_COLS, t)
        var each = (cols + PC_WIDE - 1) // PC_WIDE
        var here = block - pc_at(spec, PC_BLOCKS, t)
        var row = here // each
        var first = (here - row * each) * PC_WIDE
        var at = pc_at(spec, PC_OFF, t) + row * cols + first
        var most = _shared(spec, marks, f, t, pc_at(spec, PC_ROWS, t) + row, block)
        var total = D64_ZERO
        var some = f != PF_FP32 and most > 0 and most < _INFINITE
        var scale = _scale(f, most) if some else 0
        for j in range(min(PC_WIDE, cols - first)):  # small-loop(one block's numbers)
            var slope = slopes[unsafe_offset=at + j]
            if _magnitude(slope) >= _INFINITE or _magnitude(values[unsafe_offset=at + j]) >= _INFINITE:
                total = _D64_NAN  # (the entry refuses it in words)
                break
            if some:
                total = dadd(total, dmul(dabs(dfrom_f32(slope)), _bound(f, values[unsafe_offset=at + j], scale)))
        sums[unsafe_offset=u] = total
    elif STAGE == PC_CHUNK or STAGE == PC_TOTAL:
        # (the two folds: of a tensor's blocks by PC_SHARE, and of its chunks)
        var chunk = u // PC_FORMATS
        var f = u - chunk * PC_FORMATS
        var source = 0
        var dst_at = blocks * PC_FORMATS + u
        var first: Int
        var last: Int
        comptime if STAGE == PC_CHUNK:
            var t = _tensor_of(spec, PC_CHUNKS, chunk)
            first = pc_at(spec, PC_BLOCKS, t) + (chunk - pc_at(spec, PC_CHUNKS, t)) * PC_SHARE
            last = min(first + PC_SHARE, pc_at(spec, PC_BLOCKS, t + 1))
        else:
            source = blocks * PC_FORMATS
            dst_at += Int(spec[unsafe_offset=PC_C]) * PC_FORMATS
            first = pc_at(spec, PC_CHUNKS, chunk)
            last = pc_at(spec, PC_CHUNKS, chunk + 1)
        var total = D64_ZERO
        for k in range(first, last):  # one unit's sums
            total = dadd(total, sums[unsafe_offset=source + k * PC_FORMATS + f])
        sums[unsafe_offset=dst_at] = total
    else:
        var t = _tensor_of(spec, PC_OFF, u)
        var f = pc_at(spec, PC_KEPT, t)
        var x = values[unsafe_offset=u]
        var cols = pc_at(spec, PC_COLS, t)
        var here = u - pc_at(spec, PC_OFF, t)
        var row = here // cols
        var block = pc_at(spec, PC_BLOCKS, t) + row * ((cols + PC_WIDE - 1) // PC_WIDE) + (here - row * cols) // PC_WIDE
        var most = _shared(spec, marks, f, t, pc_at(spec, PC_ROWS, t) + row, block)
        if f != PF_FP32 and _magnitude(x) > 0 and most < _INFINITE:
            x = _kept(f, x, _scale(f, most))
        dst[unsafe_offset=u] = x
