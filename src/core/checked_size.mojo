# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The one checked arithmetic for numbers that come from outside: a file, a saved state, an array descriptor.

    checked_mul(a, b, what) -> Int           a * b
    checked_add(a, b, what) -> Int           a + b
    checked_count(dims, what) -> Int         the product of the dims; [] is 1
    checked_span(offset, size, total, what)  offset .. offset + size lies inside 0 .. total
    checked_index(i, n, what) -> Int         0 <= i < n
    checked_indices(p, count, low, high, what)   every low <= p[k] < high, in parallel when large
    checked_int(v, what) -> Int              a 64-bit size word as Int

RULES
  * Every number here is a count, a shape, an offset, a length or an index, so a negative one is refused. A SIGNED
    value for which a negative number means something (a -1 marker) is not a size: convert it with Int(v), which holds
    every Int64, and check it where its meaning is known.
  * Use: once at load or admission, before the loop that reads. Prove the span of a whole run of records, then read
    it freely. Never call these per row, element, byte or record: a decoder that learns its next offset inside its
    loop keeps one inline compare there (`size > total - offset`) and builds no text unless it raises.
  * A size is never allocated because it did not wrap: it must also be held to what the input can back (the bytes
    present, or the codec's greatest ratio).
  * checked_count: a zero dimension makes the count 0, and the OTHER dimensions must still multiply without
    wrapping (NumPy's rule), so that strides built from the same dims cannot wrap either. The answer does not depend
    on the order of the dims.
  * checked_span: size 0 at offset == total is inside. `total` is the caller's own number; a negative one is refused.
  * checked_indices: one pass over `count` words, so it is called ONCE per array, at load; count 0 passes. low and high
    may be any Int (low = -1 admits a -1 marker). It is built on core/admitted_ids.mojo `admitted_words_in_range`, the one
    parallel range check of the core; `p` need not be aligned (a stored archive member sits at any file offset); the
    caller keeps the array alive through the call.
  * `what` names the thing in the user's words ("the NIfTI image", "a tree's child ids"). The message is
    "ValueError: <what> ...". A caller whose family has its own words for the refusal tests the numbers itself.
  * Stateless: two copies in two libraries are safe.
"""
from core.admitted_ids import admitted_words_in_range


@no_inline
def _size_error(what: StaticString, words: StaticString) -> Error:
    return Error("ValueError: " + String(what) + " " + String(words))


@no_inline
def _value_error(what: StaticString, words: StaticString, value: Int, after: StaticString, bound: Int) -> Error:
    return Error("ValueError: " + String(what) + " " + String(words) + String(value) + String(after) + String(bound))


@always_inline
def checked_mul(a: Int, b: Int, what: StaticString) raises -> Int:
    """a * b for a, b >= 0, refused when it does not fit an Int."""
    if a < 0 or b < 0:
        raise _size_error(what, "has a negative size")
    if a != 0 and b > Int.MAX // a:
        raise _size_error(what, "is larger than any memory")
    return a * b


@always_inline
def checked_add(a: Int, b: Int, what: StaticString) raises -> Int:
    """a + b for a, b >= 0, refused when it does not fit an Int."""
    if a < 0 or b < 0:
        raise _size_error(what, "has a negative size")
    if b > Int.MAX - a:
        raise _size_error(what, "is larger than any memory")
    return a + b


def checked_count(dims: List[Int], what: StaticString) raises -> Int:
    """The product of `dims` (each >= 0); [] is 1. See the module's rule for a zero dimension."""
    var product = 1
    var empty = False
    for k in range(len(dims)):  # small-loop(the rank)
        var dim = dims[k]
        if dim < 0:
            raise _size_error(what, "has a negative size")
        if dim == 0:
            empty = True
        elif product > Int.MAX // dim:
            raise _size_error(what, "is larger than any memory")
        else:
            product *= dim
    return 0 if empty else product


@always_inline
def checked_span(offset: Int, size: Int, total: Int, what: StaticString) raises:
    """Refuses `size` units at `offset` unless they lie inside `total` units."""
    if offset < 0 or size < 0 or size > total or offset > total - size:
        raise _size_error(what, "reaches past the end of its data")


@always_inline
def checked_index(i: Int, n: Int, what: StaticString) raises -> Int:
    """`i` when 0 <= i < n."""
    if i < 0 or i >= n:
        raise _value_error(what, "is ", i, ", outside 0 to one less than ", n)
    return i


def checked_indices[dt: DType](p: MutPointer[Scalar[dt], MutUntrackedOrigin], count: Int, low: Int, high: Int,
                               what: StaticString) raises:
    """Refuses the `count` integers at `p` unless every one is at least `low` and below `high`."""
    if count < 0:
        raise _size_error(what, "has a negative size")
    if not admitted_words_in_range[dt](Int(p), count, low, high):
        raise _value_error(what, "holds a value outside its range: at least ", low, " and below ", high)


@always_inline
def checked_int(v: Int64, what: StaticString) raises -> Int:
    """A signed 64-bit size word as Int; a negative one is refused."""
    if v < 0:
        raise _size_error(what, "has a negative size")
    return Int(v)


@always_inline
def checked_int(v: UInt64, what: StaticString) raises -> Int:
    """An unsigned 64-bit size word as Int; one of 2**63 or more is refused."""
    if v > UInt64(9223372036854775807):
        raise _size_error(what, "is larger than any memory")
    return Int(v)
