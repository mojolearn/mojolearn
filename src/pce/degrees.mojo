# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHICH PRODUCTS OF ITS VARIABLES' POLYNOMIALS AN EXPANSION HOLDS, a leaf (lane w1354; the body of pce/quadrature.mojo's `expansion_degrees`, moved here
unchanged, so that differentiate/propagate_entry.mojo, which expands a program in normal variables, takes the same terms in the same order without the
laws and the kernels of the family). Host, once a call. No state."""
from core.d64_words import D64_ZERO, dadd, ddiv, dfrom_int, dgt, dpow, dw


def truncated_degrees(orders: List[Int], truncation: Float64, least: List[Int], most_terms: Int) -> List[Int]:
    """The degrees of the polynomials, (P, D): every one of at most o_d, the order of its variable, with (sum of (i_d / o_d)^q)^(1/q)
    <= 1, q the truncation: 1 the total degree (of one order for all), below 1 hyperbolic, infinite the full product. By the total
    degree, then by the degrees from the first variable on. `least`: the points of each variable's law, which bound its degrees. None where there
    would be more than `most_terms`."""
    var variables = len(orders)
    var kept = List[List[Int]]()  # by total degree
    var infinite = truncation > 1e300
    var most = 0
    var all = 0
    for d in range(variables):  # small-loop(the variables)
        most = max(most, orders[d])
        all += orders[d]
    var whole = all if infinite or truncation > 1.0 else most
    for _ in range(whole + 1):  # small-loop(the total degrees)
        kept.append(List[Int]())
    var share = List[UInt64](length=variables * (most + 1), fill=D64_ZERO)  # (i / o_d)^q
    for d in range(variables):  # small-loop(the variables)
        for i in range(1, orders[d] + 1):  # small-loop(the degrees)
            if not infinite:
                share[d * (most + 1) + i] = dpow(ddiv(dfrom_int(i), dfrom_int(orders[d])), dw(truncation))
    var bound = dw(1.0 + 1e-9)
    var index = List[Int](length=variables, fill=0)
    var sums = List[UInt64](length=variables + 1, fill=D64_ZERO)  # of the shares before each variable
    var many = 0
    while True:  # driver-loop: over the polynomials of a model
        var total = 0
        for d in range(variables):  # small-loop(the variables)
            total += index[d]
        many += 1
        if many > most_terms:
            return List[Int]()
        kept[total].extend(index.copy())
        # the next one: the last variable that can grow does, those after it return to 0
        var turn = variables - 1
        while turn >= 0:  # small-loop(the variables)
            var degree = index[turn] + 1
            var fits = degree <= orders[turn] and degree < least[turn]
            if fits and not infinite:
                fits = not dgt(dadd(sums[turn], share[turn * (most + 1) + degree]), bound)
            if fits:
                index[turn] = degree
                for e in range(turn, variables):  # small-loop(the variables)
                    sums[e + 1] = dadd(sums[e], share[e * (most + 1) + index[e]])
                break
            index[turn] = 0
            turn -= 1
        if turn < 0:
            break
    var degrees = List[Int](capacity=many * variables)
    for total in range(whole + 1):  # small-loop(the total degrees)
        degrees.extend(kept[total].copy())
    return degrees^
