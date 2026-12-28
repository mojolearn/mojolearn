# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""FIXED-WIDTH TEXTS (lane w711): a language's array of texts in cells of one width (NumPy's '<U5' UCS4 and 'S5' bytes
arrays), described by a `mojolearn_column` of kind MOJOLEARN_COLUMN_FIXED_TEXT (capi/mojolearn_core.h), made the core's
UTF-8 texts in one place for every language. Trailing NULs are padding, as NumPy reads them.

  text_fixed_open     the description read and refused in words (its kind, its count, its cells' size)
  text_fixed_column   the texts as a TEXT COLUMN owned by the core (core/text_column.mojo's layout): count + 1 int64
                      offsets, then the bytes, in ONE List[Int64] (`SchemaValue.exact`)
  text_fixed_values   the texts as NUL-ended values back to back into the caller's buffer (the TEXT dtype's form)

Before (python_capi `_numpy_texts_value`, `_text_in`): NumPy encoded every cell to the LONGEST one's width, measured,
summed and gathered them (four passes, three padded temporaries), or every cell became a Python str, joined and encoded.

PARALLEL: values are independent. Two passes over the cells, the values split across the host's cores: each task
measures its values' UTF-8 bytes, one running sum over the tasks places them, then each task encodes into its own
bytes. Two closures; no scratch but one word per task. Once per array a caller gives. State: none. No device code."""
from std.memory import unsafe_memcpy
from core.category_map import _ucs4_to_utf8, ucs4_at
from core.checked_size import checked_mul
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.text_column import TEXT_COLUMN_MAX
from core.text_utf8 import text_utf8_first_invalid

comptime _TF_U8P = MutPointer[UInt8, MutUntrackedOrigin]
comptime _TF_U32P = MutPointer[UInt32, MutUntrackedOrigin]
comptime _TF_I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _TF_IntP = MutPointer[Int, MutUntrackedOrigin]

#: the column kind and its two flags as core/admission_table.mojo TABLE_COLUMN_FIXED_TEXT / TABLE_FIXED_* state them
#: (restated: that module is the whole table admission; `mojolearn_text_values` asserts them equal at compile time)
comptime TEXT_FIXED_KIND = 3
comptime TEXT_FIXED_UCS4 = 1
comptime TEXT_FIXED_SWAPPED = 2


struct TextFixed(Copyable, Movable):
    """An admitted fixed-width text array: value k is the cell at `base + k * stride`, `itemsize` bytes (`wide`: UCS4
    characters, `swapped` when they are not in this machine's byte order; else bytes)."""

    var base: Int
    var itemsize: Int
    var stride: Int
    var count: Int
    var wide: Bool
    var swapped: Bool

    def __init__(out self, base: Int, itemsize: Int, stride: Int, count: Int, wide: Bool, swapped: Bool):
        self.base = base
        self.itemsize = itemsize
        self.stride = stride
        self.count = count
        self.wide = wide
        self.swapped = swapped


def text_fixed_open(desc: Int, what: String) raises -> TextFixed:
    """The `mojolearn_column` at `desc` as a fixed-width text array, refused in `what`'s words. Reads its words only."""
    if desc == 0:
        raise Error("ValueError: " + what + ": the description of a fixed-width text array must not be NULL")
    var w = _TF_I64P(unsafe_from_address=desc)
    if Int(w[unsafe_offset=0]) != TEXT_FIXED_KIND:
        raise Error("TypeError: " + what + " is a column of kind " + String(Int(w[unsafe_offset=0]))
            + "; a fixed-width text array is MOJOLEARN_COLUMN_FIXED_TEXT")
    var count = Int(w[unsafe_offset=2])
    var flags = Int(w[unsafe_offset=3])
    var base = Int(w[unsafe_offset=4])
    var itemsize = Int(w[unsafe_offset=8])
    var stride = Int(w[unsafe_offset=9])
    var wide = (flags & TEXT_FIXED_UCS4) != 0
    if count < 0 or count > TEXT_COLUMN_MAX:
        raise Error("ValueError: " + what + " is a text array of " + String(count) + " values (0 .. "
            + String(TEXT_COLUMN_MAX) + ")")
    if itemsize < 0 or (wide and itemsize % 4 != 0) or (count > 0 and itemsize > 0 and base == 0):
        raise Error("ValueError: " + what + " is a fixed-width text array of " + String(itemsize)
            + "-byte cells at address " + String(base))
    # THE BOUND of every read below: cell k < count is the `itemsize` bytes at base + k * stride, an array of any step, a
    # reversed one's negative included. The last cell's offset, its address and the bytes to write cannot wrap; the
    # cells are then read freely
    var reach = checked_mul(count, stride if stride >= 0 else -stride, "a fixed-width text array's offsets")
    _ = checked_mul(count, itemsize + 1, "a fixed-width text array's bytes")
    if count > 0 and itemsize > 0 and (base < 0 or (stride < 0 and reach + stride > base)
                                       or (stride >= 0 and reach > Int.MAX - itemsize - base)):
        raise Error("ValueError: " + what + " is a fixed-width text array of " + String(count) + " cells "
            + String(stride) + " bytes apart from address " + String(base) + ", which leaves the address space")
    return TextFixed(base, itemsize, stride, count, wide, wide and (flags & TEXT_FIXED_SWAPPED) != 0)


@always_inline
def _cell_units[wide: Bool](at: Int, width: Int) -> Int:
    """The characters (`wide`) or bytes of the cell at `at`, its trailing NUL padding dropped."""
    var length = width
    comptime if wide:
        var cp = _TF_U32P(unsafe_from_address=at)
        while length > 0 and cp[unsafe_offset=length - 1] == 0:
            length -= 1
    else:
        var bp = _TF_U8P(unsafe_from_address=at)
        while length > 0 and bp[unsafe_offset=length - 1] == 0:
            length -= 1
    return length


@always_inline
def _measure_rows[wide: Bool, swapped: Bool](lo: Int, hi: Int, f: TextFixed, terminated: Bool, mut nul: Int) -> Int:
    """The UTF-8 bytes of values lo .. hi - 1. `nul`: the first of them holding a NUL inside it, looked for only when
    the values are to be NUL-ended (left as it is when none does)."""
    var width = f.itemsize // 4 if wide else f.itemsize
    var total = 0
    for k in range(lo, hi):  # this task's values
        var at = f.base + k * f.stride
        var units = _cell_units[wide](at, width)
        total += units
        comptime if wide:
            var cp = _TF_U32P(unsafe_from_address=at)
            for i in range(units):  # this value's characters: the bytes past the first of each
                var c = ucs4_at[swapped](cp, i)
                total += Int(c >= 0x80) + Int(c >= 0x800) + Int(c >= 0x10000)
                if c == 0 and terminated and nul < 0:
                    nul = k
        else:
            if terminated and nul < 0:
                var bp = _TF_U8P(unsafe_from_address=at)
                for i in range(units):  # this value's bytes
                    if bp[unsafe_offset=i] == 0:
                        nul = k
                        break
    return total


@always_inline
def _write_rows[wide: Bool, swapped: Bool](lo: Int, hi: Int, f: TextFixed, terminated: Bool, dst: Int, start: Int,
                                           offsets: Int, mut bad: Int):
    """Values lo .. hi - 1 encoded from `dst + start` on, each followed by a NUL when `terminated`; with `offsets` (not
    0), offsets[k + 1] is value k's end. `bad`: the first value that is no text (left as it is when none is)."""
    var width = f.itemsize // 4 if wide else f.itemsize
    var at_byte = start
    for k in range(lo, hi):  # this task's values
        var at = f.base + k * f.stride
        var units = _cell_units[wide](at, width)
        var out_p = _TF_U8P(unsafe_from_address=dst + at_byte)
        comptime if wide:
            var valid = True
            at_byte += _ucs4_to_utf8[swapped](at, units, out_p, valid)
            if not valid:
                bad = k
                return
        else:
            if units > 0:
                unsafe_memcpy(dest=out_p, src=_TF_U8P(unsafe_from_address=at), count=units)
                if text_utf8_first_invalid(at, units) >= 0:
                    bad = k
                    return
            at_byte += units
        if terminated:
            _TF_U8P(unsafe_from_address=dst + at_byte)[unsafe_offset=0] = 0
            at_byte += 1
        if offsets != 0:
            _TF_I64P(unsafe_from_address=offsets)[unsafe_offset=k + 1] = Int64(at_byte)


def _tasks(f: TextFixed) -> Int:
    return max(host_predict_task_count_work(f.count, f.count * (f.itemsize + 1)), 1)


def _measure(f: TextFixed, terminated: Bool, tasks: Int, chunk: Int, mut starts: List[Int], what: String) raises:
    """`starts[t]` the first byte of task t's values, `starts[tasks]` the bytes in all."""
    starts = List[Int](length=tasks + 1, fill=0)
    var nuls = List[Int](length=tasks, fill=-1)
    var sp = _TF_IntP(unsafe_from_address=Int(starts.unsafe_ptr()))
    var np = _TF_IntP(unsafe_from_address=Int(nuls.unsafe_ptr()))

    def measure(t: Int) {imm f, imm terminated, imm chunk, imm sp, imm np}:
        var lo = min(t * chunk, f.count)
        var hi = min(lo + chunk, f.count)
        var nul = -1
        if f.swapped:
            sp[unsafe_offset=t + 1] = _measure_rows[True, True](lo, hi, f, terminated, nul)
        elif f.wide:
            sp[unsafe_offset=t + 1] = _measure_rows[True, False](lo, hi, f, terminated, nul)
        else:
            sp[unsafe_offset=t + 1] = _measure_rows[False, False](lo, hi, f, terminated, nul)
        if terminated:
            sp[unsafe_offset=t + 1] += hi - lo
        np[unsafe_offset=t] = nul

    host_parallelize(measure, tasks)
    _ = len(starts)
    for t in range(tasks):  # small-loop(the tasks: one per core at most)
        if nuls[t] >= 0:
            raise Error("ValueError: " + what + " holds a text value with a NUL character (value " + String(nuls[t])
                + "), which a text passed to the core cannot carry (the core ends each text value at its NUL, so it "
                + "would be read as two values)")
        starts[t + 1] += starts[t]


def _write(f: TextFixed, terminated: Bool, tasks: Int, chunk: Int, starts: List[Int], dst: Int, offsets: Int,
           what: String) raises:
    var bads = List[Int](length=tasks, fill=-1)
    var bp = _TF_IntP(unsafe_from_address=Int(bads.unsafe_ptr()))

    def write(t: Int) {imm f, imm terminated, imm chunk, imm starts, imm bp, imm dst, imm offsets}:
        var lo = min(t * chunk, f.count)
        var hi = min(lo + chunk, f.count)
        var bad = -1
        if f.swapped:
            _write_rows[True, True](lo, hi, f, terminated, dst, starts[t], offsets, bad)
        elif f.wide:
            _write_rows[True, False](lo, hi, f, terminated, dst, starts[t], offsets, bad)
        else:
            _write_rows[False, False](lo, hi, f, terminated, dst, starts[t], offsets, bad)
        bp[unsafe_offset=t] = bad

    host_parallelize(write, tasks)
    for t in range(tasks):  # small-loop(the tasks)
        if bads[t] >= 0:
            raise Error("ValueError: " + what + " holds a value that is no text (value " + String(bads[t]) + " is not "
                + ("valid Unicode)" if f.wide else "valid UTF-8)"))


def text_fixed_column(f: TextFixed, mut held: List[Int64], what: String) raises:
    """The texts as a column owned by `held` (emptied first): its count + 1 int64 offsets, then the bytes, from the word
    after the last offset."""
    var tasks = _tasks(f)
    var chunk = max(host_predict_chunk(f.count, tasks), 1)
    var starts = List[Int]()
    _measure(f, False, tasks, chunk, starts, what)
    # (one word more than the bytes need: a column of empty values has a real address too)
    held = List[Int64](unsafe_uninit_length=f.count + 1 + starts[tasks] // 8 + 1)
    held[0] = Int64(0)  # (every other offset and every byte a value has is written below: no fill pass over them)
    var offsets = Int(held.unsafe_ptr())
    _write(f, False, tasks, chunk, starts, offsets + 8 * (f.count + 1), offsets, what)
    _ = len(held)


def text_fixed_values(f: TextFixed, dst: Int, dst_bytes: Int, what: String) raises -> Int:
    """The texts NUL-ended, back to back, into `dst`; the bytes written. count * (itemsize + 1) bytes always suffice.
    Nothing is written when they do not fit."""
    var tasks = _tasks(f)
    var chunk = max(host_predict_chunk(f.count, tasks), 1)
    var starts = List[Int]()
    _measure(f, True, tasks, chunk, starts, what)
    var need = starts[tasks]
    if need > dst_bytes or (need > 0 and dst == 0):
        raise Error("ValueError: " + what + ": the texts need " + String(need) + " bytes; the buffer has "
            + String(dst_bytes))
    _write(f, True, tasks, chunk, starts, dst, 0, what)
    return need
