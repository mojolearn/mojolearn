# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""TENSOR PRODUCTS, WHAT THEIR FUNCTIONS RUN (lane w806, 2026-12-23): values at points, partial derivatives and
antiderivatives, integrals. An axis is worked on by bringing it to the front of the coefficients (interpolate/piece_cells.mojo
`ic_axis`), where the one-dimensional cells of a spline and of a piecewise polynomial take all the rest as curves, and
back: the calculus of one axis has the one body it has in one dimension. Everything stays in the run's own memory, the
coefficients answered too, until their field takes them (interpolate/admit.mojo `Held`). No state."""
from core.d64_words import dv
from core.spline_cells import SPLINE_WIDE
from interpolate.admit import Asked, Held, InterpArray, ip_product
from interpolate.piece_entry import axis_turned, pieces_area, shift_pieces
from interpolate.run import InterpRun
from interpolate.words import (
    IC_FOLD, IC_MISS, IC_SPLINE_SHIFT, IC_TENSOR, IC_TENSOR_PIECE, IP_BLOCK, IP_RUN, InterpArgs, TENSOR_HEAD, TENSOR_WIDE,
    ip_blocks,
)


def _row_steps(sizes: List[Int]) -> List[Int]:
    """The places between two neighbours along each axis, the last axis fastest."""
    var steps = List[Int](length=len(sizes), fill=1)
    for back in range(1, len(sizes)):  # small-loop(the axes)
        var d = len(sizes) - 1 - back
        steps[d] = steps[d + 1] * sizes[d + 1]
    return steps^


def tensor_heads(axes: List[List[Float64]], at: Int, sizes: List[Int], degrees: List[Int], orders: List[Int],
                 powers: List[Int]) -> List[Float64]:
    """The axes' heads (interpolate/tensor_cells.mojo): their places one behind the other from `at` on, `sizes` the
    coefficients along each (the pieces), `powers` a polynomial's coefficients a piece (none: B-splines)."""
    var words = List[Float64](capacity=TENSOR_HEAD * len(axes))
    var steps = _row_steps(sizes)
    var inner = _row_steps(powers)
    var next_at = at
    var pieces = ip_product(sizes, 0, len(sizes))
    for d in range(len(axes)):  # small-loop(the axes)
        var head: List[Int] = [sizes[d], next_at, steps[d], degrees[d], orders[d], inner[d] * pieces if len(powers) > 0 else 0]
        for e in range(TENSOR_HEAD):  # small-loop(the head)
            words.append(dv(UInt64(head[e])))
        next_at += len(axes[d])
    return words^


def places_together(axes: List[List[Float64]]) -> List[Float64]:
    """The axes' places one behind the other."""
    var all = List[Float64]()
    for d in range(len(axes)):  # small-loop(the axes)
        all.extend(axes[d].copy())
    return all^


def tensor_values[DEVICE: Bool](axes: List[List[Float64]], sizes: List[Int], degrees: List[Int], orders: List[Int],
                                powers: List[Int], c: InterpArray, curves: Int, asked: Asked, outside: Int,
                                dst: Int, stays: Bool) raises:
    """The partial derivatives of `orders` at the points asked for (settled), (points, curves) at dst (`stays`: device memory), of the tensor product of
    B-splines of the knots `axes` and the coefficients c, or with `powers` of the piecewise polynomial of those
    breakpoints."""
    if asked.count * curves == 0:
        return
    var out_at = 0
    var run = _valued[DEVICE](axes, sizes, degrees, orders, powers, c, curves, asked, outside, 0, out_at)
    run.take(out_at, asked.count * curves, dst, stays)
    run.finish()


def tensor_miss[DEVICE: Bool](axes: List[List[Float64]], sizes: List[Int], degrees: List[Int], c: InterpArray, asked: Asked,
                              outside: Int, z: InterpArray, w: InterpArray) raises -> Float64:
    """The sum over the points asked for of (w (z - spline))^2, in runs; w not given: ones."""
    var count = asked.count
    if count == 0:
        return 0.0
    var runs = (count + IP_RUN - 1) // IP_RUN
    var out_at = 0
    var run = _valued[DEVICE](axes, sizes, degrees, List[Int](length=len(axes), fill=0), List[Int](), c, 1, asked, outside,
                              3 * count + runs, out_at)
    var z_at = out_at + count
    var w_at = z_at + count
    var parts_at = w_at + count
    run.load(z_at, z.address, count, z.lent)
    if w.given:
        run.load(w_at, w.address, count, w.lent)
    else:
        run.put(w_at, List[Float64](length=count, fill=1.0))
    run.run[IC_MISS](count, 4, InterpArgs(0, z_at, out_at, w_at, parts_at))
    run.run[IC_FOLD](runs, 2 * min(count, IP_RUN), InterpArgs(parts_at, parts_at + count, 0, 0, count, 0, 1, runs))
    var parts = run.values(parts_at + count, runs)
    var total = 0.0
    for r in range(runs):  # small-loop(the runs' sums, in order)
        total += parts[r]
    return total


def _valued[DEVICE: Bool](axes: List[List[Float64]], sizes: List[Int], degrees: List[Int], orders: List[Int],
                          powers: List[Int], c: InterpArray, curves: Int, asked: Asked, outside: Int, more: Int,
                          mut found_at: Int) raises -> InterpRun[DEVICE]:
    """The run that made `tensor_values`' answer, at found_at, with `more` words behind it."""
    var d = len(axes)
    var count = asked.count
    var places = places_together(axes)
    var points_at = len(places)
    var heads_at = points_at + count * d
    var c_at = heads_at + TENSOR_HEAD * d
    var room_at = c_at + c.count()
    var out_at = room_at + asked.room()
    found_at = out_at
    var run = InterpRun[DEVICE](out_at + count * curves + more)
    run.put(0, places^)
    run.put(heads_at, tensor_heads(axes, 0, sizes, degrees, orders, powers))
    run.load(c_at, c.address, c.count(), c.lent)
    asked.lay(run, points_at, room_at)
    var terms = 1
    var work = 0
    var need = 0  # the axes' B-splines or powers together, and whether a frame holds them
    var within = True
    for e in range(d):  # small-loop(the axes)
        var wide = powers[e] if len(powers) > 0 else degrees[e] + 1
        need += wide
        within = within and (wide <= SPLINE_WIDE or len(powers) > 0)
        terms *= wide
        work += 6 * wide * (wide if len(powers) == 0 else 1 + orders[e])
    work += terms * (d + IP_BLOCK)
    var args = InterpArgs(0, c_at, points_at, out_at, d, heads_at, 0, outside, 0, 0, curves)
    within = within and need <= TENSOR_WIDE
    if len(powers) > 0:
        if within:
            run.run[IC_TENSOR_PIECE](count * ip_blocks(curves), work, args)
        else:
            run.run_lent[IC_TENSOR_PIECE](count * ip_blocks(curves), work, args, need)
    elif within:
        run.run[IC_TENSOR](count * ip_blocks(curves), work, args)
    else:
        run.run_lent[IC_TENSOR](count * ip_blocks(curves), work, args, need)
    return run^


def spline_partial[DEVICE: Bool](c: InterpArray, mut sizes: List[Int], trail: Int, mut knots: List[List[Float64]],
                                 mut degrees: List[Int], orders: List[Int]) raises -> Held[DEVICE]:
    """The coefficients (sizes, trail) of the partial derivative of a tensor product of B-splines, each order at most its axis's
    degree; sizes, knots and degrees become the derivative's."""
    var size = ip_product(sizes, 0, len(sizes)) * trail
    var words = 0
    var turned = size
    for d in range(len(sizes)):  # small-loop(the axes): each step's coefficients are no more than the last one's
        words += len(knots[d])
        if orders[d] > 0:
            turned += (orders[d] + 2) * size
    if turned == 0:
        words += 1
    var run = InterpRun[DEVICE](words + turned)
    run.put(0, places_together(knots))
    var at = words
    run.load(at, c.address, size, c.lent)
    var knots_at = 0
    for d in range(len(sizes)):  # driver-loop: over the axes
        var length = len(knots[d])
        if orders[d] > 0:
            var n = sizes[d]
            var k = degrees[d]
            var before = ip_product(sizes, 0, d)
            var after = ip_product(sizes, d + 1, len(sizes)) * trail
            var curves = before * after
            if before > 1:
                at = axis_turned(run, at, before, n, after)
            for j in range(orders[d]):  # driver-loop: over the orders
                var to_at = at + n * curves
                n -= 1
                run.run[IC_SPLINE_SHIFT](n * curves, 4, InterpArgs(knots_at + j, at, to_at, 0, n + 1, k, 0, 0, 0, 0, curves))
                k -= 1
                at = to_at
            at = axis_turned(run, at, n, before, after)
            sizes[d] = n
            degrees[d] = k
            var inner = List[Float64](capacity=length - 2 * orders[d])
            for i in range(orders[d], length - orders[d]):  # PACK: the knots
                inner.append(knots[d][i])
            knots[d] = inner^
        knots_at += length
    return Held[DEVICE](run^, at, ip_product(sizes, 0, len(sizes)) * trail)


struct PieceShape(Movable):
    """The axes of a piecewise tensor product polynomial's coefficients (powers, pieces, trail) as one axis's calculus reads
    them: before the powers' axis, between it and the pieces', and after that."""
    var before: Int
    var middle: Int
    var after: Int

    def __init__(out self, powers: List[Int], pieces: List[Int], trail: Int, d: Int):
        self.before = ip_product(powers, 0, d)
        self.middle = ip_product(powers, d + 1, len(powers)) * ip_product(pieces, 0, d)
        self.after = ip_product(pieces, d + 1, len(pieces)) * trail

    def curves(self) -> Int:
        return self.before * self.middle * self.after


def _to_front[DEVICE: Bool](run: InterpRun[DEVICE], at: Int, form: PieceShape, powers: Int, pieces: Int) raises -> Int:
    """Where (powers, pieces, before, middle, after) stands, made from (before, powers, middle, pieces, after) at `at`."""
    var lead = form.before * powers * form.middle
    var turned = axis_turned(run, at, lead, pieces, form.after) if lead > 1 else at
    var ahead = pieces * form.before
    return axis_turned(run, turned, ahead, powers, form.middle * form.after) if ahead > 1 else turned


def _from_front[DEVICE: Bool](run: InterpRun[DEVICE], at: Int, form: PieceShape, powers: Int, pieces: Int) raises -> Int:
    """The other way."""
    var turned = axis_turned(run, at, powers, pieces * form.before, form.middle * form.after)
    return axis_turned(run, turned, pieces, form.before * powers * form.middle, form.after)


def pieces_partial[DEVICE: Bool](c: InterpArray, mut powers: List[Int], pieces: List[Int], trail: Int,
                                 axes: List[List[Float64]], orders: List[Int]) raises -> Held[DEVICE]:
    """The coefficients (powers, pieces, trail) of the partial derivative of a piecewise tensor product polynomial, a negative
    order an antiderivative taken as often; `powers` becomes the answer's."""
    var layer = ip_product(pieces, 0, len(pieces)) * trail
    var held = powers.copy()
    var size = ip_product(held, 0, len(held)) * layer
    var words = size
    var most = 0  # the running sums' blocks
    for d in range(len(held)):  # small-loop(the axes): the turns and the steps, one behind the other
        if orders[d] == 0:
            continue
        words += 2 * ip_product(held, 0, len(held)) * layer
        var rest = ip_product(held, 0, len(held)) // max(held[d], 1) * layer
        if orders[d] > 0:
            held[d] = max(held[d] - orders[d], 1)
            words += rest * held[d]
        else:
            for _ in range(-orders[d]):  # small-loop(the orders)
                held[d] += 1
                words += rest * held[d]
            most = max(most, ((pieces[d] + IP_RUN - 1) // IP_RUN) * (rest // max(pieces[d], 1)))
        words += 2 * rest * held[d]
    var places = places_together(axes)
    var first = len(places)
    var blocks_at = first + words
    var run = InterpRun[DEVICE](blocks_at + most)
    run.put(0, places^)
    run.load(first, c.address, size, c.lent)
    var at = first
    var x_at = 0
    for d in range(len(held)):  # driver-loop: over the axes
        if orders[d] != 0:
            var form = PieceShape(powers, pieces, trail, d)
            at = _to_front(run, at, form, powers[d], pieces[d])
            at = shift_pieces(run, x_at, at, blocks_at, powers[d], pieces[d], form.curves(), abs(orders[d]), orders[d] < 0)
            at = _from_front(run, at, form, held[d], pieces[d])
            powers[d] = held[d]
        x_at += len(axes[d])
    return Held[DEVICE](run^, at, ip_product(powers, 0, len(powers)) * layer)


def pieces_integral[DEVICE: Bool](c: InterpArray, powers: List[Int], pieces: List[Int], trail: Int,
                                  axes: List[List[Float64]], first_axis: Int, last_axis: Int, ends: List[Float64],
                                  outside: Int) raises -> Held[DEVICE]:
    """The coefficients left once the axes first_axis .. last_axis - 1 are integrated, each between its two words of `ends`."""
    var left_powers = powers.copy()
    var left_pieces = pieces.copy()
    var size = c.count()
    var words = size
    var most = 0
    var rest = size
    for d in range(first_axis, last_axis):  # small-loop(the axes): the turns, the antiderivative, the integrals
        var curves = rest // (powers[d] * pieces[d])
        words += 2 * rest + (powers[d] + 1) * pieces[d] * curves + curves
        most = max(most, ((pieces[d] + IP_RUN - 1) // IP_RUN) * curves)
        rest = curves
    var places = places_together(axes)
    var ends_at = len(places)
    var first = ends_at + len(ends)
    var blocks_at = first + words
    var run = InterpRun[DEVICE](blocks_at + most)
    run.put(0, places^)
    run.put(ends_at, ends.copy())
    run.load(first, c.address, size, c.lent)
    var at = first
    var x_at = 0
    var taken = 0  # the axes already integrated
    for d in range(len(axes)):  # driver-loop: over the axes
        if d >= first_axis and d < last_axis:
            var here = d - taken
            var form = PieceShape(left_powers, left_pieces, trail, here)
            var curves = form.curves()
            var m = left_pieces[here]
            var p = left_powers[here]
            at = _to_front(run, at, form, p, m)
            var made_at = at + p * m * curves
            var out_at = made_at + (p + 1) * m * curves
            pieces_area(run, x_at, at, made_at, ends_at + 2 * taken, out_at, blocks_at, p, m, curves, outside)
            at = out_at  # (before, middle, after): the axes left, in their order
            _ = left_powers.pop(here)
            _ = left_pieces.pop(here)
            taken += 1
        x_at += len(axes[d])
    return Held[DEVICE](run^, at, rest)
