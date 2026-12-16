# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Shared pieces of the astro family's native checks (lane nf-orbit, 2026-12-01): pointers over test lists, the
words of one call of the table, float64 references. No `main()` here (a module with one cannot be imported)."""
from astro.math import FPtr, IPtr
from astro.plan import W_LEN, F_LEN, W_N, W_NIN, W_NOUT, W_NSCR, W_CNT, W_STR


def fp(mut v: List[Float32]) -> FPtr:
    return v.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


def ip(mut v: List[Int32]) -> IPtr:
    return v.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


def addr(mut v: List[Float32]) -> Int:
    return Int(v.unsafe_ptr())


def item_words() -> List[Int32]:
    """The integer words of a call whose every slot strides by its own width (set per test)."""
    return List[Int32](length=W_LEN, fill=Int32(0))


def call_words(n: Int, nin: Int, nout: Int, counts: List[Int], strides: List[Int], scratch: Int) -> List[Int]:
    """The table's integer words of a call: the header over zero op words (the test sets its op words)."""
    var p = List[Int](length=W_LEN, fill=0)
    p[W_N] = n
    p[W_NIN] = nin
    p[W_NOUT] = nout
    p[W_NSCR] = scratch
    for s in range(len(counts)):
        p[W_CNT + s] = counts[s]
        p[W_STR + s] = strides[s]
    return p^


def call_floats() -> List[Float64]:
    return List[Float64](length=F_LEN, fill=0.0)


def close(got: Float32, want: Float64, tol: Float64) -> Bool:
    var d = Float64(got) - want
    if d < 0.0:
        d = -d
    return d <= tol


def same_words(a: List[Float32], b: List[Float32]) -> Bool:
    """Bit-for-bit equality (a NaN equals the same NaN word)."""
    from std.memory import bitcast
    if len(a) != len(b):
        return False
    for i in range(len(a)):
        if bitcast[DType.uint32](a[i]) != bitcast[DType.uint32](b[i]):
            return False
    return True
