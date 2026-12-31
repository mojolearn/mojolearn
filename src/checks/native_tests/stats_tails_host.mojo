# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The last stage of the statistics' programs (x_prep/stats_finish.mojo) over the arena a check's program has run in (lane w1280): the
units the product's program stages (x_prep/stats_tests_run.mojo `st_rank_tails`, `st_t_tails`), called one after another, their
binary64 answers read back. For the native checks of the statistics' tests, which build a test's program without that stage."""
from core.d64_words import dv
from x_prep.common import FP, IP
from x_prep.stats_finish import fi_rank_unit, fi_t_unit
from x_prep.stats_measures import _get_d
from x_prep.stats_tests import ST_TAIL_EXACT


def _over[RANK: Bool](arena: List[Float32], base: Int, d: Int, alt: Int, last: Int, blocks: Int) -> List[Float64]:
    """`blocks` d answers of the unit over a copy of the arena with room for them behind it."""
    var words = arena.copy()
    var at = len(words)
    for _ in range(2 * blocks * d):  # small-loop(a check's answers)
        words.append(Float32(0))
    var given: List[Int32] = [Int32(base), Int32(d), Int32(alt), Int32(at), Int32(last)]
    var f = FP(unsafe_from_address=Int(words.unsafe_ptr()))
    var q = IP(unsafe_from_address=Int(given.unsafe_ptr()))
    var found = List[Float64](capacity=blocks * d)
    for c in range(d):  # small-loop(a check's features)
        comptime if RANK:
            fi_rank_unit(c, f, q)
        else:
            fi_t_unit(c, f, q)
    for k in range(blocks * d):  # small-loop(a check's answers)
        found.append(dv(_get_d(f, at + 2 * k)))
    _ = len(words)  # read through their addresses above
    _ = len(given)
    return found^


def host_rank_tails(arena: List[Float32], base: Int, d: Int, alt: Int) -> List[Float64]:
    """d statistics, d p-values and d z statistics from THE TAIL WORDS at arena `base`."""
    return _over[True](arena, base, d, alt, ST_TAIL_EXACT, 3)


def host_t_tails(arena: List[Float32], base: Int, d: Int, alt: Int, null: Int = -1) -> List[Float64]:
    """d statistics, p-values, degrees of freedom, standard errors and estimates of a t-test whose words are at arena `base`; `null`:
    the counts and totals of a resampled null."""
    return _over[False](arena, base, d, alt, null, 5)
