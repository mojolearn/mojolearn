# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE AAA APPROXIMATION, ITS DRIVER (lane w806, 2026-12-23): scipy.interpolate's AAA (_bary_rational.py) over the cells of
interpolate/aaa_cells.mojo.

THE STEPS. Begin with the mean of the data as the approximation. A step takes the point where it is farthest from the data
(the first of equal ones) for a support point, makes the Loewner matrix of the other points, finds the weights, and
measures the distances anew; it is the last one when the largest is at most rtol times the largest |f|, or at max_terms.
Which point is next is known only once the step before is done: serial by nature; inside a step every point, entry and
pair of columns is a unit of a launch.

THE WEIGHTS where several singular values are the least one, or where there are fewer points than columns: the sum of their
vectors over the root of their number, scipy's. No state."""
from core.d64_math import dcospi, dsinpi
from core.d64_words import D64_ZERO, dadd, ddiv, dfrom_int, dlt, dmul, dsqrt, dv, dw
from core.z64_words import Z64, z_add, z_mul, z_of, z_size, z_sub, z_times
from interpolate.admit import Held
from interpolate.run import InterpRun
from interpolate.words import (
    IC_AXIS, IC_STACK,
    IC_AAA_AT, IC_AAA_ERROR, IC_AAA_LAY, IC_AAA_LENGTH, IC_AAA_RESIDUE, IC_AAA_ROOT, IC_AAA_TURN, IC_AAA_WORST, IP_RUN,
    InterpArgs,
)

#: The sweeps over all pairs of columns, and the steps of the zeros: each ends sooner once nothing moves.
comptime _SWEEPS = 40
comptime _ROOT_STEPS = 96
#: The steps between two looks at whether the zeros still move.
comptime _ROOT_LOOK = 4
#: 2^-46: a sum of numbers is 0 where it is below that part of the sum of their sizes; 2^-44: an imaginary part is 0 where
#: the problem is real and it is below that part of the number, or of the places' reach.
comptime _NOTHING = Float64(1.4210854715202004e-14)
comptime _FLAT = Float64(5.684341886080802e-14)
#: 2.220446049250313e-16, scipy's eps
comptime _EPS = Float64(2.220446049250313e-16)


def number_at(words: List[Float64], i: Int) -> Z64:
    """The i-th complex number of a list of pairs."""
    return Z64(dw(words[2 * i]), dw(words[2 * i + 1]))


def _append(mut words: List[Float64], z: Z64):
    words.append(dv(z[0]))
    words.append(dv(z[1]))


struct Aaa(Movable):
    """The support points, the values there, the weights (pairs of words), the errors of the steps, and whether the last one
    was small enough."""
    var points: List[Float64]
    var values: List[Float64]
    var weights: List[Float64]
    var errors: List[Float64]
    var met: Bool

    def __init__(out self):
        self.points = List[Float64]()
        self.values = List[Float64]()
        self.weights = List[Float64]()
        self.errors = List[Float64]()
        self.met = False


struct AaaRoom(ImplicitlyCopyable, Movable):
    """Where the words of a run over M data and at most m terms are."""
    var count: Int
    var f_at: Int
    var mask_at: Int
    var support_at: Int
    var values_at: Int
    var weights_at: Int
    var matrix_at: Int
    var flags_at: Int
    var errors_at: Int
    var worst_at: Int
    var end: Int

    def __init__(out self, count: Int, terms: Int):
        self.count = count
        self.f_at = 2 * count
        self.mask_at = 4 * count
        self.support_at = self.mask_at + count
        self.values_at = self.support_at + 2 * terms
        self.weights_at = self.values_at + 2 * terms
        self.matrix_at = self.weights_at + 2 * terms
        self.flags_at = self.matrix_at + 2 * terms * (count + terms)
        self.errors_at = self.flags_at + (terms + 1) * (terms + 1) // 2 + terms  # (a word a pair of columns, or a column)
        self.worst_at = self.errors_at + count
        self.end = self.worst_at + 3 * ((count + IP_RUN - 1) // IP_RUN)


def _weights[DEVICE: Bool](mut run: InterpRun[DEVICE], room: AaaRoom, m: Int, counted: Int) raises -> List[Float64]:
    """The weights of the m support points in the run, `counted` of the data in the least squares (module note). Waits."""
    var count = room.count
    var tall = count + m
    run.run[IC_AAA_LAY](m * tall, 24, InterpArgs(0, room.f_at, room.mask_at, room.matrix_at, count, room.support_at,
                                                 room.values_at, m))
    var seats = m + m % 2
    if m > 1:
        for sweep in range(_SWEEPS):  # driver-loop: over the sweeps
            var pairs = seats // 2
            for turn in range(seats - 1):  # driver-loop: over the rounds of the tournament
                run.run[IC_AAA_TURN](pairs, 24 * count + 16 * tall,
                                     InterpArgs(0, 0, 0, room.matrix_at, count, turn, room.flags_at + turn * pairs, m))
            var flags = run.values(room.flags_at, (seats - 1) * pairs)
            var moved = 0.0
            for p in range((seats - 1) * pairs):  # small-loop(one word a pair)
                moved += flags[p]
            if moved == 0.0:
                break
    run.run[IC_AAA_LENGTH](m, 4 * count, InterpArgs(0, 0, 0, room.matrix_at, count, 0, room.flags_at, m))
    var lengths = run.values(room.flags_at, m)
    var least = lengths[0]
    var most = lengths[0]
    for j in range(1, m):  # small-loop(the columns)
        least = min(least, lengths[j])
        most = max(most, lengths[j])
    if counted < m:  # (the null space: singular values below eps times the larger extent times the largest one)
        var part = dv(dmul(dw(_EPS), dw(Float64(max(counted, m)))))
        least = max(least, dv(dmul(dmul(dw(part), dw(part)), dw(most))))
    var sums = List[UInt64](length=2 * m, fill=D64_ZERO)
    var found = 0
    for j in range(m):  # small-loop(the columns)
        if lengths[j] > least:
            continue
        found += 1
        var vector = run.values(room.matrix_at + 2 * (j * tall + count), 2 * m)
        for e in range(2 * m):  # small-loop(the weights)
            sums[e] = dadd(sums[e], dw(vector[e]))
    var over = dsqrt(dfrom_int(found))
    var made = List[Float64](capacity=2 * m)
    for e in range(2 * m):  # small-loop(the weights)
        made.append(dv(ddiv(sums[e], over)))
    return made^


def aaa_fitted[DEVICE: Bool](z: List[Float64], f: List[Float64], rtol: Float64, terms: Int) raises -> Aaa:
    """The approximation of the data (pairs of words, the points all different) with at most `terms` support points."""
    var count = len(z) // 2
    var most = min(terms, count)
    var room = AaaRoom(count, most)
    var run = InterpRun[DEVICE](room.end)
    run.put(0, z.copy())
    run.put(room.f_at, f.copy())
    var mask = List[Float64](length=count, fill=1.0)
    var mean = z_of(D64_ZERO)
    var largest = D64_ZERO
    for i in range(count):  # admission: the mean and the largest of the data
        var own = number_at(f, i)
        mean = z_add(mean, own)
        var size = z_size(own)
        if dlt(largest, size):
            largest = size
    var enough = dv(dmul(dw(rtol), largest))
    var over = ddiv(dw(1.0), dfrom_int(count))
    var made = Aaa()
    var first = List[Float64]()
    _append(first, z_times(mean, over))
    run.put(room.values_at, first^)
    run.put(room.mask_at, mask.copy())
    var runs = (count + IP_RUN - 1) // IP_RUN
    var weights = List[Float64]()
    for m in range(most + 1):  # driver-loop: over the support points (m of them)
        run.run[IC_AAA_ERROR](count, 30 + 24 * m, InterpArgs(0, room.f_at, 0, room.errors_at, count, room.support_at,
                                                             room.values_at, m, room.weights_at))
        run.run[IC_AAA_WORST](runs, 4 * min(count, IP_RUN),
                              InterpArgs(0, 0, room.mask_at, room.errors_at, count, room.worst_at))
        var worst = run.values(room.worst_at, 3 * runs)
        var error = 0.0
        var farthest = 0.0
        var place = -1
        for r in range(runs):  # small-loop(three words a run, in order)
            error = max(error, worst[3 * r])
            if worst[3 * r + 2] >= 0.0 and (place < 0 or worst[3 * r + 1] > farthest):
                farthest = worst[3 * r + 1]
                place = Int(worst[3 * r + 2])
        if m > 0:
            made.errors.append(error)
            made.met = error <= enough
            if made.met:
                break
        if m == most:
            break
        mask[place] = 0.0
        _append(made.points, number_at(z, place))
        _append(made.values, number_at(f, place))
        run.put(room.mask_at, mask.copy())
        run.put(room.support_at, made.points.copy())
        run.put(room.values_at, made.values.copy())
        weights = _weights(run, room, m + 1, count - m - 1)
        run.put(room.weights_at, weights.copy())
    run.finish()
    _keep_weighted(made, weights)
    return made^


def _keep_weighted(mut made: Aaa, weights: List[Float64]):
    """The support points without those whose weight is 0."""
    var points = List[Float64]()
    var values = List[Float64]()
    for j in range(len(weights) // 2):  # small-loop(the support points)
        if weights[2 * j] == 0.0 and weights[2 * j + 1] == 0.0:
            continue
        _append(points, number_at(made.points, j))
        _append(values, number_at(made.values, j))
        _append(made.weights, number_at(weights, j))
    made.points = points^
    made.values = values^


def aaa_weights_again[DEVICE: Bool](z: List[Float64], f: List[Float64], points: List[Float64],
                                    values: List[Float64]) raises -> List[Float64]:
    """The weights of given support points: the least squares over the data that are none of them."""
    var count = len(z) // 2
    var m = len(points) // 2
    var room = AaaRoom(count, m)
    var run = InterpRun[DEVICE](room.end)
    var mask = List[Float64](length=count, fill=1.0)
    var counted = count
    for i in range(count):  # admission: which of the data are support points
        for j in range(m):
            if z[2 * i] == points[2 * j] and z[2 * i + 1] == points[2 * j + 1]:
                mask[i] = 0.0
        if mask[i] == 0.0:
            counted -= 1
    run.put(0, z.copy())
    run.put(room.f_at, f.copy())
    run.put(room.mask_at, mask^)
    run.put(room.support_at, points.copy())
    run.put(room.values_at, values.copy())
    var made = _weights(run, room, m, counted)
    run.finish()
    return made^


def aaa_values[DEVICE: Bool](asked: List[Float64], points: List[Float64], values: List[Float64],
                             weights: List[Float64]) raises -> List[Float64]:
    """The approximation at the points asked for (pairs of words)."""
    var count = len(asked) // 2
    var m = len(points) // 2
    if count == 0:
        return List[Float64]()
    var support_at = 2 * count
    var values_at = support_at + 2 * m
    var weights_at = values_at + 2 * m
    var out_at = weights_at + 2 * m
    var run = InterpRun[DEVICE](out_at + 2 * count)
    run.put(0, asked.copy())
    run.put(support_at, points.copy())
    run.put(values_at, values.copy())
    run.put(weights_at, weights.copy())
    run.run[IC_AAA_AT](count, 30 * m, InterpArgs(0, 0, 0, out_at, count, support_at, values_at, m, weights_at))
    return run.values(out_at, 2 * count)


def aaa_lent_values[DEVICE: Bool](address: Int, count: Int, pairs: Bool, points: List[Float64], values: List[Float64],
                                  weights: List[Float64], paired: Bool) raises -> Held[DEVICE]:
    """`aaa_values` at the `count` points at device `address` (`pairs`: complex ones), the values where they were made: pairs,
    or (not paired) their real parts alone."""
    if count == 0:
        return Held[DEVICE]()
    var m = len(points) // 2
    var support_at = 2 * count
    var values_at = support_at + 2 * m
    var weights_at = values_at + 2 * m
    var out_at = weights_at + 2 * m
    var real_at = out_at + 2 * count  # the real points; then the real parts of the values, and the others
    var heads_at = real_at + 2 * count
    var run = InterpRun[DEVICE](heads_at + 5)
    if pairs:
        run.load(0, address, 2 * count, True)
    else:  # each point behind the next one's place, a 0 between them
        run.load(real_at, address, count, True)
        var heads: List[Float64] = [Float64(count), 1.0, Float64(count), 0.0, 0.0]
        run.put(heads_at, heads^)
        run.run[IC_STACK](count, 8, InterpArgs(real_at, 0, heads_at, 1, 2))
        run.run[IC_STACK](count, 8, InterpArgs(heads_at + 4, 1, heads_at + 2, 1, 2))
    run.put(support_at, points.copy())
    run.put(values_at, values.copy())
    run.put(weights_at, weights.copy())
    run.run[IC_AAA_AT](count, 30 * m, InterpArgs(0, 0, 0, out_at, count, support_at, values_at, m, weights_at))
    if paired:
        return Held[DEVICE](run^, out_at, 2 * count)
    run.run[IC_AXIS](2 * count, 4, InterpArgs(out_at, real_at, 0, 0, 0, 0, 0, 0, 2, 1, count))
    return Held[DEVICE](run^, real_at, count)


def zeros_of_fractions[DEVICE: Bool](places: List[Float64], above: List[Float64], real: Bool) raises -> List[Float64]:
    """The finite zeros of the sum of above_j / (x - places_j), pairs of words (interpolate/aaa_cells.mojo THE ZEROS), in the
    order of their real parts, then of their imaginary ones. real: the problem is, so a zero whose imaginary part is
    rounding has none.

    HOW MANY. Far away the sum is u_0 / y + u_1 / y^2 + .., y the distance to the places' mean and u_k the sum of above_j
    (places_j - mean)^k: each leading u_k that is 0 is a zero at infinity (scipy's generalized eigenvalue there is
    infinite, or some 1e16 by rounding)."""
    var m = len(places) // 2
    var middle = z_of(D64_ZERO)
    for j in range(m):  # small-loop(the places)
        middle = z_add(middle, number_at(places, j))
    middle = z_times(middle, ddiv(dw(1.0), dfrom_int(m)))
    var reach = D64_ZERO
    for j in range(m):  # small-loop(the places)
        var far = z_size(z_sub(number_at(places, j), middle))
        if dlt(reach, far):
            reach = far
    if dv(reach) == 0.0:
        reach = dw(1.0)
    var wanted = m - 1
    var powers = above.copy()
    while wanted > 0:  # small-loop(at most the places)
        var sum = z_of(D64_ZERO)
        var sizes = 0.0
        for j in range(m):  # small-loop(the places)
            var own = number_at(powers, j)
            sum = z_add(sum, own)
            sizes += dv(z_size(own))
        if dv(z_size(sum)) > _NOTHING * sizes:
            break
        wanted -= 1
        for j in range(m):  # small-loop(the places)
            var next_power = z_mul(number_at(powers, j),
                                   z_times(z_sub(number_at(places, j), middle), ddiv(dw(1.0), reach)))
            powers[2 * j] = dv(next_power[0])
            powers[2 * j + 1] = dv(next_power[1])
    if wanted < 1:
        return List[Float64]()
    var start = List[Float64](capacity=2 * wanted)
    for k in range(wanted):  # small-loop(the zeros): around the places, none at a mirror image of another
        var angle = ddiv(dw(2.0 * Float64(k) + 0.5), dfrom_int(wanted))
        _append(start, z_add(middle, z_times(Z64(dcospi(angle), dsinpi(angle)), reach)))
    var other_at = 2 * wanted
    var flags_at = 4 * wanted
    var places_at = flags_at + wanted
    var above_at = places_at + 2 * m
    var run = InterpRun[DEVICE](above_at + 2 * m)
    run.put(0, start^)
    run.put(places_at, places.copy())
    run.put(above_at, above.copy())
    var from_at = 0
    for step in range(_ROOT_STEPS):  # driver-loop: over the steps of the zeros
        run.run[IC_AAA_ROOT](wanted, 40 * (m + wanted), InterpArgs(from_at, other_at - from_at, flags_at, 0, wanted, places_at,
                                                                   above_at, m))
        from_at = other_at - from_at
        if step % _ROOT_LOOK == _ROOT_LOOK - 1:
            var flags = run.values(flags_at, wanted)
            var moved = 0.0
            for k in range(wanted):  # small-loop(one word a zero)
                moved += flags[k]
            if moved == 0.0:
                break
    var found = run.values(from_at, 2 * wanted)
    var order = List[Int](capacity=wanted)
    for k in range(wanted):  # small-loop(the zeros): each into its place
        if real and abs(found[2 * k + 1]) <= _FLAT * max(abs(found[2 * k]), dv(reach)):
            found[2 * k + 1] = 0.0
        var at = len(order)
        while at > 0 and (found[2 * order[at - 1]] > found[2 * k] or (found[2 * order[at - 1]] == found[2 * k]
                                                                       and found[2 * order[at - 1] + 1] > found[2 * k + 1])):
            at -= 1
        order.insert(at, k)
    var made = List[Float64](capacity=2 * wanted)
    for k in range(wanted):  # PACK: the zeros in order
        made.append(found[2 * order[k]])
        made.append(found[2 * order[k] + 1])
    return made^


def residues_at[DEVICE: Bool](poles: List[Float64], z: List[Float64], points: List[Float64], values: List[Float64],
                              weights: List[Float64]) raises -> List[Float64]:
    """Of each pole four numbers: the residue, the distance to the nearest of the points z, and the nearest support point."""
    var count = len(poles) // 2
    var m = len(points) // 2
    if count == 0:
        return List[Float64]()
    var z_at = 2 * count
    var support_at = z_at + len(z)
    var values_at = support_at + 2 * m
    var weights_at = values_at + 2 * m
    var out_at = weights_at + 2 * m
    var run = InterpRun[DEVICE](out_at + 4 * count)
    run.put(0, poles.copy())
    run.put(z_at, z.copy())
    run.put(support_at, points.copy())
    run.put(values_at, values.copy())
    run.put(weights_at, weights.copy())
    run.run[IC_AAA_RESIDUE](count, 40 * m + 12 * (len(z) // 2),
                            InterpArgs(0, z_at, 0, out_at, len(z) // 2, support_at, values_at, m, weights_at))
    return run.values(out_at, 4 * count)
