# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The greatest common divisor of two whole numbers (Euclid). A leaf, no import, no state."""


def gcd_int(a: Int, b: Int) -> Int:
    """Greatest common divisor of two numbers >= 0 (the other one where one is 0)."""
    var x = a
    var y = b
    while y != 0:  # driver-loop: Euclid's steps, a few per call
        var r = x % y
        x = y
        y = r
    return x
