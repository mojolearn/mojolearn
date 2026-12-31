# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Native checks of the numerical derivatives' own parts on the host (suite bodies only, `run_checks`; the TestSuite entry is
checks/native_tests/differentiate_check.mojo): what no answer of a public call shows by itself.

    the weights     of order 4 by hand (-1/6 and 4/3 at the steps 1 and 1/2), and for orders 2 to 16 and two factors that each set takes a
                    straight line's slope as 1 (the sum of w times the step it stands on)
    the pairs       every pair i >= j of four variables once
    the repeats     the elements of a 2 x 3 grid that read one number of a row and of a column
    a long sum      300 ones, two runs of a gradient's terms, are 300"""
from checks.native_tests.testsuite_cases import require
from core.d64_words import D64_ONE, D64_ZERO, dadd, dmul, dv
from differentiate.exact_body import dq_ended, dq_summed
from differentiate.stencil import dq_tables
from differentiate.words import (
    DK_JACOBIAN, DQ_AXES, DQ_CENTRAL, DQ_KIND, DQ_LEN, DQ_M, DQ_MOST_AXES, DQ_PAIRS, DQ_POINTS, DQ_ROWS, DQ_SHAPE, DQ_SIDED, DQ_TABLE, PF, PI,
    PW, ROW_ARGS, ROW_X, dq_pair, dq_place, dq_spread,
)


def _near(value: Float64, wanted: Float64, room: Float64) -> Bool:
    return abs(value - wanted) <= room


def _weights() raises:
    var p = List[Int](length=DQ_LEN, fill=0)
    var numbers = List[UInt64]()
    dq_tables(2, 1, 2.0, p, numbers)
    require(_near(dv(numbers[p[DQ_CENTRAL]]), -1.0 / 6.0, 1e-15) and _near(dv(numbers[p[DQ_CENTRAL] + 1]), 4.0 / 3.0, 1e-15),
            "the central weights of order 4 are not -1/6 and 4/3")
    var factors: List[Float64] = [2.0, 0.5]
    for f in range(len(factors)):  # small-loop(two factors)
        for half in range(1, 9):  # small-loop(the orders 2 to 16)
            var own = List[UInt64]()
            dq_tables(half, 3, factors[f], p, own)
            var central = D64_ZERO
            for k in range(half):  # small-loop(half the order)
                central = dadd(central, dmul(own[p[DQ_CENTRAL] + k], own[p[DQ_TABLE] + 2 * k]))
            var sided = D64_ZERO
            for k in range(2 * half):  # small-loop(the order)
                sided = dadd(sided, dmul(own[p[DQ_SIDED] + k], own[p[DQ_TABLE] + k]))
            # (the one-sided weights of order 16 reach about 1e5, whose rounding is what is left of their sum)
            require(_near(2.0 * dv(central), 1.0, 1e-13), "central weights of half order " + String(half) + " do not give a line's slope")
            require(_near(dv(sided), 1.0, 1e-6), "one-sided weights of half order " + String(half) + " do not give a line's slope")


def _pairs() raises:
    var seen = List[Int](length=16, fill=0)
    for u in range(10):  # small-loop(the pairs of four variables)
        var i = 0
        var j = 0
        dq_pair(4, u, i, j)
        require(i >= j and i < 4 and j >= 0, "pair " + String(u) + " is no pair of four variables")
        seen[4 * i + j] += 1
    for i in range(4):  # small-loop(as above)
        for j in range(4):  # small-loop(as above)
            require(seen[4 * i + j] == (1 if i >= j else 0), "a pair of variables is missing, or stands twice")


def _repeats() raises:
    var p = List[Int32](length=DQ_LEN, fill=Int32(0))
    p[DQ_AXES] = Int32(2)
    p[DQ_SHAPE] = Int32(2)
    p[DQ_SHAPE + 1] = Int32(3)
    p[DQ_ROWS + ROW_X * DQ_MOST_AXES] = Int32(1)         # x is a column of two
    p[DQ_ROWS + ROW_ARGS * DQ_MOST_AXES + 1] = Int32(1)  # args a row of three
    var spec = PI(unsafe_from_address=Int(p.unsafe_ptr()))
    for own in range(2):  # small-loop(x's numbers)
        for f in range(3):  # small-loop(the elements that read one)
            var e = dq_spread(spec, ROW_X, own, f)
            require(e == 3 * own + f and dq_place(spec, ROW_X, e) == own, "a column's number is not read where it is said to be")
    for own in range(3):  # small-loop(args' numbers)
        for f in range(2):  # small-loop(the elements that read one)
            var e = dq_spread(spec, ROW_ARGS, own, f)
            require(e == 3 * f + own and dq_place(spec, ROW_ARGS, e) == own, "a row's number is not read where it is said to be")
    _ = len(p)


def _long_sum() raises:
    var p = List[Int32](length=DQ_LEN, fill=Int32(0))
    p[DQ_KIND] = Int32(DK_JACOBIAN)
    p[DQ_M] = Int32(1)
    p[DQ_PAIRS] = Int32(300)
    p[DQ_POINTS] = Int32(1)
    var terms = List[UInt64](length=300, fill=D64_ONE)
    var parts = List[UInt64](length=2, fill=D64_ZERO)
    var total = List[Float32](length=1, fill=Float32(0))
    var spec = PI(unsafe_from_address=Int(p.unsafe_ptr()))
    var tp = PW(unsafe_from_address=Int(terms.unsafe_ptr()))
    var pp = PW(unsafe_from_address=Int(parts.unsafe_ptr()))
    for u in range(2):  # small-loop(the runs)
        dq_summed(u, spec, False, 300, tp, pp)
    dq_ended(0, 300, pp, PF(unsafe_from_address=Int(total.unsafe_ptr())))
    require(dv(parts[0]) == 256.0 and dv(parts[1]) == 44.0 and total[0] == Float32(300), "300 ones in two runs are not 300")
    _ = len(p)
    _ = len(terms)


def run_checks() raises:
    _weights()
    _pairs()
    _repeats()
    _long_sum()
