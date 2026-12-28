# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""SplitMix64 (Steele, Lea, Flood), the one body of the product's integer draws: its step, its finalizer, its stream and
the words the product draws from an index pair. Integer arithmetic only; `+` and `*` on UInt64 wrap. A leaf of the floor:
no import, no state, and no fixture lives here, so no edit of a test fixture moves the key of a unit that draws (audit
w1029a and lane w1078, 2026-12-28: the bodies moved here unchanged from checks/fixture_rng.mojo, which imports them back
for the fixtures and their gate)."""

#: SplitMix64's golden-ratio increment, 2^64 / phi rounded to odd.
comptime GOLDEN64 = UInt64(0x9E3779B97F4A7C15)


@always_inline
def splitmix64(x: UInt64) -> UInt64:
    """splitmix64: golden-ratio increment, then the 30/27/31 finalizer."""
    var z = x + UInt64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> 30)) * UInt64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> 27)) * UInt64(0x94D049BB133111EB)
    return z ^ (z >> 31)


@always_inline
def splitmix64_finalizer(x: UInt64) -> UInt64:
    """splitmix64's finalizer alone, with NO golden-ratio increment."""
    var z = x
    z = (z ^ (z >> 30)) * UInt64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> 27)) * UInt64(0x94D049BB133111EB)
    return z ^ (z >> 31)


@always_inline
def splitmix64_next(mut state: UInt64) -> UInt64:
    """The splitmix64 STREAM: advance `state` by the golden increment, then
    return the finalizer of the new state. `splitmix64_next(s)` returns
    `splitmix64(s_before)` and leaves `s = s_before + GOLDEN`."""
    state = state + UInt64(0x9E3779B97F4A7C15)
    return splitmix64_finalizer(state)


@always_inline
def splitmix_pair(i: Int, salt: Int) -> UInt64:
    """Finalizer of `(i + 1) * GOLDEN + (salt + 1) * M1`: a word that is a function of the index and the salt alone (the
    model-selection splitters' permutation key, DEVIATION 6108)."""
    return splitmix64_finalizer(UInt64(i + 1) * GOLDEN64 + UInt64(salt + 1) * UInt64(0xBF58476D1CE4E5B9))


@always_inline
def mix31_pair(a: UInt64, b: UInt64) -> UInt64:
    """`a * GOLDEN + b * M1`, then `^>>31`, `*M2`, `^>>29`: the two-round mixer of the RaBitQ rotation's signs and of the
    tridiagonal inverse iteration's hash start. NOT splitmix64's finalizer (two rounds, other shifts)."""
    var h = a * GOLDEN64 + b * UInt64(0xBF58476D1CE4E5B9)
    h = h ^ (h >> 31)
    h = h * UInt64(0x94D049BB133111EB)
    return h ^ (h >> 29)
