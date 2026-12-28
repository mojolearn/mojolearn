# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The request of the table "mojolearn.signal.more.v1" (signal/more_fn_entry.mojo; lane w752b, 2026-12-23), read by the
modules that serve its operations.

  addresses (MO_ADDRESSES): 0 .. 5 the arrays in the row's order (0: not given), 6 .. 10 the lists of numbers (float64),
    11 the window's text
  ints (MO_INTS): 9 k array k's rank, 9 k + 1 .. 9 k + 8 its extents (k = 0 .. 5), 54 + k its dtype; 60 + j the count of
    list j; 65 the text's bytes; 66 the window's form (0 None, 1 text, 2 a number, 3 values, which are list 4);
    70 .. 99 the operation's words, `mo_word(q, i)` being 70 + i
  floats (MO_FLOATS): the operation's; 11 the window as a number

An array lent on the device (lane w890; the schema's "device_read") has core/device_write.mojo DEVICE_ARRAY_BIT in its
dtype word: `mo_lent` tells the entry, and the function that reads the array takes the bit off (`on_device_array`).

CARE: once per call. No state."""
from core.fn_entry_kit import FN_C128, FN_C64, FnArray, FnF64Ptr, FnIntPtr, FnResult, fn_array, fn_numbers, fn_shape_text, fn_text
from core.device_write import on_device
from core.fn_words import fn_word_int
from signal.sig_math import C64
from signal.table_windows import point_window
from signal.window_name import window_made, window_named
from signal.windows import WIN_KAISER, WinSpec

comptime MO_ADDRESSES = 12
comptime MO_INTS = 100
comptime MO_FLOATS = 12


def mo_array(a: FnIntPtr, q: FnIntPtr, k: Int) raises -> FnArray:
    return fn_array(a, q, k, 9 * k, 54 + k)


@always_inline
def mo_lent(q: FnIntPtr) -> Bool:
    """Whether any array of the call was lent on the device. One bit test a call."""
    return on_device(q[unsafe_offset=54] | q[unsafe_offset=55] | q[unsafe_offset=56] | q[unsafe_offset=57] | q[unsafe_offset=58] | q[unsafe_offset=59])


def mo_list(a: FnIntPtr, q: FnIntPtr, k: Int) -> List[Float64]:
    """List k (0 .. 4); empty when it was not given (`mo_word` says so where that differs)."""
    return fn_numbers(a[unsafe_offset=6 + k], q[unsafe_offset=60 + k])


@always_inline
def mo_word(q: FnIntPtr, i: Int) -> Int:
    return fn_word_int(q, 70 + i)


def mo_window_form(q: FnIntPtr) -> Int:
    """0 None, 1 text, 2 a number, 3 values."""
    return fn_word_int(q, 66)


def mo_whole(v: Float64, what: String) raises -> Int:
    """A number of the request (an element of a list, or a union's one number, which is a float word) as an int."""
    if v - v != 0.0 or Float64(Int(v)) != v:
        raise Error("TypeError: mojolearn.signal: " + what + " must be integers, got " + String(v))
    return Int(v)


def mo_whole_list(a: FnIntPtr, q: FnIntPtr, k: Int, what: String) raises -> List[Int]:
    """List k as whole numbers."""
    var given = mo_list(a, q, k)
    var found = List[Int](capacity=len(given))
    for i in range(len(given)):  # small-loop(a list of axes, lengths or places)
        found.append(mo_whole(given[i], what))
    return found^


def mo_axis(axis: Int, rank: Int) raises -> Int:
    var k = axis + rank if axis < 0 else axis
    if k < 0 or k >= rank:
        raise Error("ValueError: axis " + String(axis) + " is out of bounds for array of dimension " + String(rank))
    return k


def mo_one(name: String, dtype: Int) -> FnResult:
    var names: List[String] = [name.copy()]
    var dtypes: List[Int] = [dtype]
    return FnResult(names^, dtypes^)


def mo_is_complex(x: FnArray) -> Bool:
    return x.dtype == FN_C64 or x.dtype == FN_C128


def mo_numbers(x: FnArray, what: String) raises -> List[Float64]:
    """A real vector of a design's or a system's numbers; a number is one of one element."""
    if x.rank() > 1:
        raise Error("ValueError: mojolearn.signal: " + what + " must be 1-D, got shape " + fn_shape_text(x.dims))
    return fn_numbers(x.address, x.count()) if x.address != 0 else List[Float64]()


def mo_complex(x: FnArray, what: String) raises -> List[C64]:
    """A vector of roots, real or complex128."""
    if x.rank() > 1:
        raise Error("ValueError: mojolearn.signal: " + what + " must be 1-D, got shape " + fn_shape_text(x.dims))
    var pair = x.dtype == FN_C128
    var words = fn_numbers(x.address, x.count() * (2 if pair else 1))
    var v = List[C64](capacity=x.count())
    for i in range(len(words) // (2 if pair else 1)):  # small-loop(a system's roots)
        v.append(C64(words[2 * i], words[2 * i + 1]) if pair else C64(words[i], Float64(0)))
    return v^


def mo_window[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, length: Int, sym: Bool, fname: String) raises -> List[Float64]:
    """The window parameter as `length` values, made on the column: a name (with its parameters), a Kaiser beta, or the
    values themselves; empty when it is None."""
    var form = fn_word_int(q, 66)
    if form == 0:
        return List[Float64]()
    if form == 3:
        return mo_list(a, q, 4)
    if form == 2:
        return point_window[DEVICE](WinSpec(WIN_KAISER, f[unsafe_offset=11], Float64(0), 1, False), length, sym)
    return window_made[DEVICE](window_named(fn_text(a[unsafe_offset=11], q[unsafe_offset=65]), fname), length, sym)
