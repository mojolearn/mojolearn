# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ARRANGEMENTS OF A PERMUTATION TEST (moved unchanged out of x_prep/stats_tests.mojo by lane w810, 2026-12-23, so that
x_prep/stats_nulls.mojo reads them too): the exact binomial coefficients and one replicate's split of N pooled places in two
groups. A leaf: integers and the resample family's position map alone; no state, no allocation, no launch."""
from core.resample_index_map import draw_row_index


def _gcd(a: Int, b: Int) -> Int:
    var x = a
    var y = b
    while y != 0:
        var r = x % y
        x = y
        y = r
    return x


def st_binom(big: Int, m: Int) -> Int:
    """C(big + m, m) exactly (each step's quotient is exact: C(big + i, i) = C(big + i - 1, i - 1) (big + i) / i,
    divided through the gcd first, so no step exceeds the result). The caller keeps the result below 2^62."""
    var total = 1
    for i in range(1, m + 1):
        var g = _gcd(total, i)
        total = (total // g) * ((big + i) // (i // g))
    return total


def st_binom_fits(big: Int, m: Int) -> Bool:
    """C(big + m, m) < 2^62 (the door's sizes check for the exact Mann-Whitney counts), without overflow: the
    product of `st_binom` tested before each step; it stops at the first step past the bound."""
    comptime LIM = 1 << 62
    var total = 1
    for i in range(1, m + 1):  # driver-loop: over the smaller sample's size, sizes only; stops past 2^62
        var g = _gcd(total, i)
        var a = total // g
        var b = (big + i) // (i // g)
        if a > LIM // b:
            return False
        total = a * b
        if total >= LIM:
            return False
    return True


def st_binom_upto(big: Int, m: Int, bound: Int) -> Int:
    """C(big + m, m) when it is at most `bound`, else -1: `st_binom`'s exact steps, each product tested before it is
    formed (the steps grow, so the first one past the bound ends it); `bound` below 2^31."""
    var total = 1
    for i in range(1, m + 1):  # driver-loop: over the smaller sample's size, sizes only; stops past the bound
        var g = _gcd(total, i)
        var a = total // g
        var b = (big + i) // (i // g)
        if a > bound // b:
            return -1
        total = a * b
    return total


struct _Pick(Movable):
    """Replicate r's first-group membership of N pooled positions, one position at a time, ascending. Mode 1: the
    r-th n1-subset in lexicographic order (a position taken first), by exact integer unranking (`c` = C(left - 1,
    need - 1), the subsets left that take this position); mode 0: selection sampling, the position joins when
    `draw_row_index(key, r, pos, left) < need` (every n1-subset equally likely, exact integers); mode 2: the observed
    split, the first n1 positions."""

    var mode: Int
    var key: UInt64
    var r: Int
    var pos: Int
    var need: Int
    var left: Int
    var rem: Int
    var c: Int

    def __init__(out self, mode: Int, key: UInt64, r: Int, pos0: Int, big: Int, k1: Int):
        self.mode = mode
        self.key = key
        self.r = r
        self.pos = pos0
        self.need = k1
        self.left = big
        self.rem = r
        self.c = 0
        if mode == 1 and k1 > 0:
            # C(big - 1, k1 - 1): at most the call's C(big, k1) <= n_resamples < 2^31
            self.c = st_binom(big - k1, k1 - 1)

    @always_inline
    def take(mut self) -> Bool:
        var m = False
        if self.need > 0:
            if self.mode == 2:
                m = True
            elif self.mode == 1:
                var a = self.left - 1
                if self.rem < self.c:
                    m = True
                    if a > 0:
                        self.c = self.c * (self.need - 1) // a
                else:
                    self.rem -= self.c
                    if a > 0:
                        self.c = self.c * (a - self.need + 1) // a
            else:
                m = Int(draw_row_index(self.key, self.r, self.pos, Int32(self.left))) < self.need
        if m:
            self.need -= 1
        self.left -= 1
        self.pos += 1
        return m
