# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""SplitMix64 (Steele, Lea, Flood), the one body of the product's integer draws: its step, its finalizer and its
stream. Integer arithmetic only; `+` and `*` on UInt64 wrap. A leaf of the floor: no import, no state, and NOTHING ELSE
lives here, so no edit of a test fixture moves the key of a unit that draws (audit w1029a, 2026-12-28: the three bodies
moved here unchanged from checks/fixture_rng.mojo, which imports them back for the fixtures and their gate)."""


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
