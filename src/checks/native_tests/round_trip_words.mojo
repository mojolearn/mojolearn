# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHEN THE TAIL AT A QUANTILE IS THE LEVEL IT WAS ASKED AT (lane w980, 2026-12-28), written once for the native checks that
round-trip a law (checks/native_tests/law_round_trips.mojo, checks/native_tests/one_site_forms.mojo).

A quantile is a float64 word, and the tail read back at it is the level only as far as that word can hold the quantile. Two
things bound it, and a check that names one relative tolerance for every level names neither:

  the word x     Where the tail moves fast against x's spacing no word has the level: argus' upper tail of 1e-12 at chi = 30 is
                 at x = 1 - 1.34e-11, there the words are 1.1e-16 apart, 8e-6 of 1 - x, and the tail goes as (1 - x)^(3/2):
                 the nearest word reads 1e-12 less 1.3e-6 of it (round r51's failing row; the quantile was right to the last
                 place). The same holds beside every finite end of a support and far out in a normal tail. So the level must
                 lie between the tails read TRIP_ULPS words below x and above it: the quantile is within that many words of
                 the true one, which is all a float64 answer can be.
  the level q    A tail that is the exponential of a logarithm (a gamma or beta prefix, a normal tail) holds 1e-16 of that
                 logarithm, |log q| rounding errors of itself: 1.5e-13 at 1e-300. `trip_slack` allows TRIP_SLACK plus sixteen
                 such errors.

No `main()`: a module of helpers, so no file's discovery picks it up."""
from core.d64_words import D64, D64_INF, D64_SIGN, dabs, dlog, dv, dw

#: the words of x to either side between whose tails the level must lie
comptime TRIP_ULPS = 4
#: the relative slack of a tail read back at its quantile, at every level
comptime TRIP_SLACK = Float64(1.0e-11)
#: 2^-52
comptime _ROUNDING = Float64(2.220446049250313e-16)


def beside(w: D64, k: Int) -> D64:
    """The float64 word k words above w (below for k < 0) in the order of the numbers: across 0 from one sign to the other, and
    no further than an infinity. Not for a NaN."""
    var size = Int(dabs(w))
    var place = size if (w >> 63) == UInt64(0) else -size
    place += k
    var most = Int(D64_INF)
    if place > most:
        place = most
    if place < -most:
        place = -most
    if place >= 0:
        return UInt64(place)
    return UInt64(-place) | D64_SIGN


def trip_slack(q: Float64) -> Float64:
    """The relative slack of a tail read back at the quantile of level q, 0 < q < 1 (the module note)."""
    return TRIP_SLACK + 16.0 * _ROUNDING * abs(dv(dlog(dw(q))))


def trip_holds(below: Float64, at: Float64, above: Float64, q: Float64) -> Bool:
    """The level q lies between the least and the greatest of the tails `below`, `at` and `above` (read TRIP_ULPS words below
    the quantile, at it and above it), to `trip_slack`. A NaN beside the quantile is no reading (a word outside what the
    tail's own form takes); a NaN at it holds nothing."""
    if at != at:
        return False
    var least = at
    var most = at
    if below == below:
        if below < least:
            least = below
        if below > most:
            most = below
    if above == above:
        if above < least:
            least = above
        if above > most:
            most = above
    var slack = trip_slack(q)
    return least <= q * (1.0 + slack) and most >= q * (1.0 - slack)
