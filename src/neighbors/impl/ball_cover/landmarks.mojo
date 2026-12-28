# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""WHICH ROWS ARE THE LANDMARKS of the random ball cover: their number and their draw, the integers both columns read
(the device index, neighbors/impl/ball_cover/ball_cover.mojo, and the CPU column's, dbscan/host/dbscan_oracle.mojo, which
held a copy of each). A leaf: std and the one splitmix64 body, no device import. No state."""
from std.math import sqrt

from checks.fixture_rng import splitmix64_finalizer


def rbc_n_landmarks(m: Int) -> Int:
    """`index::n_landmarks = raft::sqrt(X_.extent(0))`, `ball_cover.hpp:62`.

    Their `raft::sqrt` of an integer extent returns a double that is then
    truncated into an `int64_t`, so this is `floor(sqrt(m))`. Computed with a
    correction step rather than trusted to the float, because a landmark
    count one too large would index past `R`.
    """
    if m <= 1:
        return 1
    var s = Int(sqrt(Float64(m)))
    while (s + 1) * (s + 1) <= m:
        s += 1
    while s * s > m:
        s -= 1
    if s < 1:
        s = 1
    return s


def rbc_floyd_sample(m: Int, n_landmarks: Int, seed: UInt64) -> List[Int32]:
    """`sample_landmarks`, `ball_cover.cuh:62-108`. See ball_cover.mojo's
    DEVIATION 1.

    Floyd's algorithm draws `n_landmarks` DISTINCT indices from `[0, m)`,
    uniformly over subsets, in `n_landmarks` steps and with no array of size
    m. Theirs draws the same distribution by keying and sorting all m.

    The generator is splitmix64 on `(seed, step)`, so the draw is a pure
    function of the seed exactly as their fixed `RngState(12345)` makes
    theirs a pure function of 12345.
    """
    var picked = List[Int32]()
    var step = UInt64(0)
    for j in range(m - n_landmarks, m):  # small-loop(n_landmarks: about the square root of the row count, landmark ids drawn from the seed): integer draw reads no data, a launch-plan list
        var z = splitmix64_finalizer(seed + step * UInt64(0x9E3779B97F4A7C15))
        step += UInt64(1)
        var t = Int32(Int(z % UInt64(j + 1)))
        var hit = False
        for q in range(len(picked)):  # small-loop(picked: the landmark ids drawn so far, under the square root of the row count): duplicate test of the integer draw
            if picked[q] == t:
                hit = True
                break
        if hit:
            picked.append(Int32(j))
        else:
            picked.append(t)
    return picked^
