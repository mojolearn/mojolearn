# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The one checked arithmetic for numbers that come from outside: a file, a saved state, an array descriptor.

    checked_mul(a, b, what) -> Int           a * b
    checked_add(a, b, what) -> Int           a + b
    checked_count(dims, what) -> Int         the product of the dims; [] is 1

RULES
  * Every number here is a count, a shape, an offset or a length, so a negative one is refused.
  * Use: once at load or admission, before the loop that reads. Prove the span of a whole run of records
    (`size > total - offset`, which cannot wrap), then read it freely. Never call these per row, element, byte or
    record: a decoder that learns its next offset inside its loop keeps one inline compare there and builds no text
    unless it raises.
  * A size is never allocated because it did not wrap: it must also be held to what the input can back (the bytes
    present, or the codec's greatest ratio), or, where a format's meaning allows any size, to core/memory_room.mojo.
  * checked_count: a zero dimension makes the count 0, and the OTHER dimensions must still multiply without
    wrapping (NumPy's rule), so that strides built from the same dims cannot wrap either. The answer does not depend
    on the order of the dims.
  * `what` names the thing in the user's words ("the NIfTI image", "a tree's child ids"). The message is
    "ValueError: <what> ...". A caller whose family has its own words for the refusal tests the numbers itself.
  * KEEP THIS FILE SMALL AND STILL. It imports nothing, holds no state, and most of the library's units compile it, so an
    edit rebuilds and re-verifies them all. The parallel scan of stored indexes is core/checked_indices.mojo.
"""


@no_inline
def _size_error(what: StaticString, words: StaticString) -> Error:
    return Error("ValueError: " + String(what) + " " + String(words))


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
