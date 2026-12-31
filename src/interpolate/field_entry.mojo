# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ONE POLYNOMIAL, GRIDS AND SCATTERED POINTS, THE FUNCTIONS (lane w764): barycentric_interpolate, krogh_interpolate,
lagrange, pade, interpn, griddata and rbf_interpolator. Each checks its request (interpolate/admit.mojo), lays out its
words and launches cells of interpolate/field_cells.mojo on its own column (interpolate/run.mojo).

THE NEAREST POINTS are those of the one neighbour-search entry (cluster/neighbor_search.mojo: a KD tree built and asked on
this library's column), which holds float32 coordinates: two points nearer to each other than a float32 can tell are one
to it, and ties go to the lower row. The coordinates are made on the same column (interpolate/coordinate_cells.mojo).

A RADIAL BASIS SYSTEM is full: LU with partial pivoting in its own N x N words (interpolate/run.mojo `solve_full`), all the
neighbourhoods of the points asked for in one stack a round. No state."""
from cluster.neighbor_search import NEIGHBOR_ALGORITHM_KD_TREE, neighbor_tree_knn_once
from cluster.space_tree_cells import TREE_ASKS_SEARCH
from cluster.neighbor_words import NEIGHBOR_CODE_EUCLIDEAN
from core.d64_words import dmul, dv, dw
from core.device_lent import LENT_INFINITE, LENT_NAN, LentAnswers, LentSlots, lent_address, lent_marks
from core.fn_entry_kit import FnF64Ptr, FnIntPtr, FnResult
from core.fold_x_device import fold_x_new, fold_x_release
from core.host_finite_scan import host_all_finite_list
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.neural_context import process_ctx
from core.seed_none import SEED_NONE_SAMPLER, seed_of_none
from core.session_context import sequence_ctx
from core.structured_context import STRUCTURED_CTX_SLOT
from decomposition.structured_run import StWords, st_wait
from interpolate.admit import (
    Asked, IP_LIST, IP_OTHER_AXES, IP_P, InterpArray, Middle, ORDER_BROKEN, ORDER_FALLS, ORDER_REPEATS, ORDER_RISES, ip_field,
    ip_fields, ip_finite,
    ip_alloc, ip_items, ip_needed, ip_one, ip_outside_given, ip_outside_words, ip_product, ip_ranges_of, ip_replaced, ip_shape, ip_write,
)
from interpolate.lent_checks import lent_twice
from interpolate.piece_entry import interpolate_1d
from interpolate.places import Places, axes_lent
from interpolate.run import InterpRun
from interpolate.spline_run import spline_through
from interpolate.triangle_entry import SLOPE_MOST, SLOPE_TOL, ip_simplex_tolerance, scattered_values
from interpolate.words import (
    IC_BACK_MEET, IC_BACK_OVER, IC_BACK_SHARE, IC_MEMBER_KEY, IC_PULL_AT, IC_PULL_RUN, IC_RBF_KEEP, IC_RBF_PULL, IC_RBF_REACH,
    IC_RBF_SLOPE, IP_RUN,
    IC_PADE, IC_PADE_ROW, KNOTS_BETWEEN,
    IC_NARROW, IC_RANGE, IC_RANGE_PART, RANGE_BLOCK,
    GRID_AXES, IC_BARY, IC_BARY_ALL, IC_BARY_MORE, IC_BARY_WEIGHT, IC_GRID, IC_GRID_PCHIP, IC_GRID_SPLINE, IC_JOIN,
    IC_NEWTON, IC_NEWTON_ALL, IC_NEWTON_AT, IC_NEWTON_POWERS, IC_RBF_AT, IC_RBF_FRAME, IC_RBF_ROW, IC_RBF_SIDE, IC_TAKE, IC_WITHIN,
    IP_BLOCK, InterpArgs, LINE_CUBIC,
    LINE_LINEAR, LINE_NEAREST, OUT_EXTEND, OUT_WORDS, POLY_MOST, POLY_ORDERS, RBF_CUBIC, RBF_EXP, RBF_GAUSSIAN, RBF_LINEAR,
    RBF_LOG, RBF_MULTIQUADRIC, RBF_PLAIN, RBF_QUINTIC, RBF_THIN_PLATE, ip_blocks,
)
from neighbors.impl.distance.detail.distance_ops import DIST_L1, DIST_LINF, DIST_LP_UNEXPANDED
from randstreams.stream import rs_permutation_at, rs_stream

comptime _INF = Float64.MAX * 2.0

#: The most nodes of one polynomial: the work grows with their square, and long before this the values lose their digits.
comptime _MOST_NODES = 4096
#: The words of the systems that one round of rbf_interpolator's neighbourhoods holds (512 MiB)
comptime _RBF_ROUND = 64 * 1024 * 1024

comptime GRID_LINEAR = 0
comptime GRID_NEAREST = 1
comptime GRID_SLINEAR = 2
comptime GRID_CUBIC = 3
comptime GRID_QUINTIC = 4
comptime GRID_PCHIP = 5
comptime GRID_SURFACE = 6  # 'splinef2d'

comptime SCATTERED_NEAREST = 0
comptime SCATTERED_LINEAR = 1
comptime SCATTERED_CUBIC = 2


# ---------------------------------------------------------------- one polynomial


def _nodes(array: InterpArray, where: String, name: String, repeats: Bool) raises -> Places:
    """The nodes of a polynomial, in any order; equal ones only side by side (repeats) or not at all."""
    var x = Places(array, where, name)
    _check_nodes(x, where, name, repeats)
    return x^


def _check_nodes(x: Places, where: String, name: String, repeats: Bool) raises:
    var n = x.n
    if n == 0:
        raise Error("ValueError: " + where + ": " + name + " is empty")
    if n > _MOST_NODES:
        raise Error("ValueError: " + where + ": one polynomial takes at most " + String(_MOST_NODES) + " points, got "
                    + String(n))
    if x.state == ORDER_BROKEN:
        raise Error("ValueError: " + where + ": " + name + " must be finite")
    if x.state == ORDER_RISES or (repeats and x.state == ORDER_REPEATS):  # (ascending: equal ones stand side by side)
        return
    var twice = False
    if x.lent:
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            twice = lent_twice(x.address, n, repeats)
    else:
        for i in range(n):  # small-loop(the nodes)
            for j in range(i):
                twice = twice or (x.words[j] == x.words[i] and (not repeats or x.words[i - 1] != x.words[i]))
    if twice:
        raise Error("ValueError: Interpolation points " + name + " must be distinct." if not repeats else
                    "ValueError: Elements of `" + name + "` can't be equal unless they stand side by side.")


def _node_order(n: Int, given: Bool, seed: Int, where: String) raises -> List[Int32]:
    """The nodes' numbers in the order in which the weights' products take them, the seed's."""
    var stream = rs_stream(UInt64(seed) if given else seed_of_none(SEED_NONE_SAMPLER, where), UInt64(0))
    var mixed = List[Int32](capacity=n)
    for k in range(n):  # small-loop(the nodes)
        mixed.append(Int32(Int(rs_permutation_at(stream, UInt64(n), UInt64(k)))))
    return mixed^


def _lay_nodes[DEVICE: Bool](mut run: InterpRun[DEVICE], mut x: Places, at: Int, scale_at: Int, order_at: Int, q: FnIntPtr,
                             where: String) raises:
    """What the weights are made of: the nodes at the run's words `at`, their scale, and they again in the seed's order (0
    behind the function's word 2: none given; its word 3 the seed)."""
    run.put(scale_at, List[Float64](length=1, fill=_node_scale(x)))
    var order = _node_order(x.n, q[unsafe_offset=IP_P + 2] != 0, q[unsafe_offset=IP_P + 3], where)
    if x.lent:
        x.lay(run, at)
        run.lay_places(order^)
        run.run[IC_TAKE](x.n, 1, InterpArgs(at, order_at, 0, 0, x.n, x.n, 0, 0, 0, 1))
        return
    var mixed = List[Float64](capacity=x.n)
    for k in range(x.n):  # small-loop(the nodes)
        mixed.append(x.words[Int(order[k])])
    run.put(order_at, mixed^)
    x.lay(run, at)


def _node_weights(a: FnIntPtr, q: FnIntPtr, n: Int, where: String) raises -> InterpArray:
    """The weights given (wi), one a node, or no array."""
    var weights = InterpArray(a, q, 3)
    if weights.given and (len(weights.dims) != 1 or weights.dims[0] != n):
        raise Error("ValueError: " + where + ": wi must hold one weight a node, " + String(n))
    return weights^


def _node_scale(x: Places) raises -> Float64:
    """4 over the nodes' range: what each factor of the weights' products is multiplied by."""
    var low = x.low
    var high = x.high
    if x.state == ORDER_FALLS:  # (else the first is the least)
        var lows = List[Float64]()
        var highs = List[Float64]()
        ip_ranges_of(x.array(), x.n, 1, lows, highs)
        low = lows[0]
        high = highs[0]
    return 4.0 / (high - low) if high > low else 1.0


def fn_barycentric_weights[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """barycentric_weights(xi, rng, wi, yi, axis): the weights of barycentric_interpolate, which take `wi` for them; the ones
    given, checked, where wi is given; and yi, where it is given, checked against the nodes (scipy's set_yi). 0 yi's axis,
    2 whether a seed is given, 3 the seed."""
    var where = String("mojolearn.interpolate.barycentric_weights")
    var x = _nodes(InterpArray(a, q, 0), where, String("xi"), False)
    var n = x.n
    var y = InterpArray(a, q, 1)
    if y.given and Middle(y.dims, q[unsafe_offset=IP_P], where).n != n:
        raise Error("ValueError: x and y arrays must be equal in length along interpolation axis.")
    var given = _node_weights(a, q, n, where)
    var fields = ip_field(String("wi"))
    var kept = LentAnswers(given.lent or y.lent or x.lent)
    var dst = kept.alloc(fields, 0, ip_one(n))
    if given.given:
        var same = InterpRun[DEVICE](n)
        same.load(0, given.address, n, given.lent)
        same.take(0, n, dst, kept.there)
        same.finish()
        kept.give(fields)
        return fields^
    var run = InterpRun[DEVICE](3 * n + 1)
    _lay_nodes(run, x, 0, 3 * n, n, q, where)
    run.run[IC_BARY_WEIGHT](n, 3 * n, InterpArgs(0, 0, 2 * n, 3 * n, n, n))
    run.take(2 * n, n, dst, kept.there)
    run.finish()
    kept.give(fields)
    return fields^


def fn_barycentric_add_xi[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """barycentric_add_xi(xi, yi, xi_new, yi_new, wi, axis): the nodes, the values and the weights with the new ones behind the
    old. Arrays xi, yi, xi_new, wi, yi_new; 0 the axis. The old weights' own factor may be any (`ic_bary_more`)."""
    var where = String("mojolearn.interpolate.barycentric_add_xi")
    var first = Places(InterpArray(a, q, 0), where, String("xi"))
    var added = Places(InterpArray(a, q, 2), where, String("xi_new"))
    var n = first.n
    var more = added.n
    if n == 0:
        raise Error("ValueError: " + where + ": xi is empty")
    var joined = List[InterpRun[DEVICE]]()  # of lent nodes: all of them, one behind the other
    var x: Places
    if first.lent or added.lent:
        joined.append(InterpRun[DEVICE](n + more))
        first.lay(joined[0], 0)
        added.lay(joined[0], n)
        x = Places(InterpArray(joined[0].address(0), ip_one(n + more), True), where, String("xi"))
    else:
        var all = first.words.copy()
        all.extend(added.words.copy())
        x = Places(all^)
    _check_nodes(x, where, String("xi"), False)
    var weights = _node_weights(a, q, n, where)
    ip_needed(weights, where, String("wi"))
    var y = InterpArray(a, q, 1)
    var y_new = InterpArray(a, q, 4)
    ip_needed(y, where, String("yi"))
    ip_needed(y_new, where, String("yi_new"))
    var at = Middle(y.dims, q[unsafe_offset=IP_P], where)
    if at.n != n:
        raise Error("ValueError: x and y arrays must be equal in length along interpolation axis.")
    var shape = y.dims.copy()
    shape[at.axis] = more
    if y_new.dims != shape:
        raise Error("ValueError: " + where + ": yi_new must have the shape of yi with " + String(more)
                    + " along the axis, one a node of xi_new")
    shape[at.axis] = n + more
    var names: List[String] = [String("xi"), String("yi"), String("wi")]
    var fields = ip_fields(names^)
    var kept = LentAnswers(weights.lent or y.lent or y_new.lent or x.lent)
    x.write(kept, fields, 0)
    var dst = kept.alloc(fields, 1, shape)
    var weights_dst = kept.alloc(fields, 2, ip_one(n + more))
    var held = n * at.curves()
    var size = held + more * at.curves()
    var scale_at = n + more
    var old_at = scale_at + 1
    var made_at = old_at + n
    var y_at = made_at + n + more  # the values, the new ones behind them, then all as they are answered
    var run = InterpRun[DEVICE](y_at + 2 * size)
    run.put(scale_at, List[Float64](length=1, fill=_node_scale(x)))
    x.lay(run, 0)
    run.load(old_at, weights.address, n, weights.lent)
    run.run[IC_BARY_MORE](n + more, 3 * (n + more), InterpArgs(0, n, made_at, scale_at, n, old_at, more))
    run.take(made_at, n + more, weights_dst, kept.there)
    run.load(y_at, y.address, held, y.lent)
    run.load(y_at + held, y_new.address, size - held, y_new.lent)
    run.run[IC_JOIN](size, 4, InterpArgs(y_at, y_at + held, y_at + size, 0, n, more, 0, 0, 0, at.after))
    run.take(y_at + size, size, dst, kept.there and size > 0)
    run.finish()
    _ = len(joined)  # read by the copies above
    kept.give(fields)
    return fields^


def fn_polynomial[DEVICE: Bool](newton: Bool, a: FnIntPtr, q: FnIntPtr, several: Bool = False) raises -> FnResult:
    """barycentric_interpolate, or (newton) krogh_interpolate; several: barycentric_derivatives and krogh_derivatives, the
    orders from 0 on along a first axis. Arrays xi, yi, x and (barycentric) the nodes' weights. 0 the axis, 1 the
    derivative's order, or how many (-1: as many as nodes); the first one's 2 whether a seed is given, 3 the seed."""
    var where = String("mojolearn.interpolate.") + ("krogh_" if newton else "barycentric_") + (
        "derivatives" if several else "interpolate")
    var x = _nodes(InterpArray(a, q, 0), where, String("xi"), newton)
    var n = x.n
    var y = InterpArray(a, q, 1)
    var points = InterpArray(a, q, 2)
    ip_needed(y, where, String("yi"))
    ip_needed(points, where, String("x"))
    var at = Middle(y.dims, q[unsafe_offset=IP_P], where)
    if at.n != n:
        raise Error("ValueError: x and y arrays must be equal in length along interpolation axis.")
    var der = q[unsafe_offset=IP_P + 1]
    var orders = 1
    var shape = ip_replaced(y.dims, at.axis, points.dims)
    if several:
        orders = n if der < 0 else der
        der = 0
        if orders < 1:
            raise Error("ValueError: " + where + ": der takes a number of derivatives from 1 on, got " + String(orders))
        shape.insert(0, orders)
    elif der < 0:
        raise Error("ValueError: " + where + ": der takes an order from 0 on, got " + String(der))
    if der < n and min(der + orders, n) > POLY_MOST:
        raise Error("ValueError: " + where + ": a polynomial's derivatives above order " + String(POLY_MOST - 1)
                    + " lie beyond float64, as their factorials do; pass der")
    var weights = InterpArray()
    if not newton:
        weights = _node_weights(a, q, n, where)
    var fields = ip_field(String("y"))
    var curves = at.curves()
    var count = points.count()
    var size = count * curves
    var kept = LentAnswers(y.lent or points.lent or weights.lent or x.lent)
    if der >= n and not kept.there:  # (a polynomial through n data has no derivative of that order)
        ip_write(fields, 0, List[Float64](length=size, fill=0.0), shape)
        return fields^
    var dst = kept.alloc(fields, 0, shape)
    if size == 0:
        return fields^
    if der >= n:
        var zeros = InterpRun[DEVICE](1)
        zeros.take_rows(0, 0, size, 1, dst, True)
        kept.give(fields)
        return fields^
    # one order below POLY_ORDERS alone is kept in the frame; others are made with those below them, where they are answered
    var every = several or der >= POLY_ORDERS
    var below = der if every else 0
    var y_at = n
    var new_at = y_at + n * curves
    var made_at = new_at + count  # the weights, or the divided differences
    var scale_at = made_at + (n * curves if newton else n)
    var out_at = scale_at + 1
    var order_at = out_at + (below + orders) * size  # the nodes in the order of the weights' products
    var weighs = not newton and not weights.given
    var run = InterpRun[DEVICE](order_at + (n if weighs else 0))
    if weighs:
        _lay_nodes(run, x, 0, scale_at, order_at, q, where)
    else:
        x.lay(run, 0)
    run.load(y_at, y.address, n * curves, y.lent)
    run.load(new_at, points.address, count, points.lent)
    if newton:
        run.run[IC_NEWTON](curves, 3 * n * n, InterpArgs(0, y_at, made_at, 0, n, 0, 0, 0, 0, at.after))
    elif weights.given:
        run.load(made_at, weights.address, n, weights.lent)
    else:
        run.run[IC_BARY_WEIGHT](n, 3 * n, InterpArgs(0, 0, made_at, scale_at, n, order_at))
    var asked = below + orders if every else der  # how many orders, or which one
    var args = InterpArgs(0, made_at if newton else y_at, new_at, out_at, n, 0 if newton else made_at, asked, 0, at.before,
                          at.after, count)
    if every:
        if newton:
            run.run[IC_NEWTON_ALL](size, 3 * n * min(asked, n), args)
        else:
            run.run[IC_BARY_ALL](size, n * (4 + 2 * min(asked, n) * min(asked, n)), args)
    else:
        var work = n * (4 + IP_BLOCK * (der + 1) * (der + 2))
        if newton:
            run.run[IC_NEWTON_AT](count * ip_blocks(curves), work, args)
        else:
            run.run[IC_BARY](count * ip_blocks(curves), work, args)
    run.take(out_at + below * size, orders * size, dst, kept.there)
    run.finish()
    kept.give(fields)
    return fields^


def fn_barycentric_backward[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """barycentric_interpolate_backward(dy, xi, x, axis, wi, rng): arrays xi, dy, x, wi, in barycentric_interpolate's places. 0
    the axis of yi, 2 whether a seed is given, 3 the seed. The answer has yi's extents: word i the sum over the points of g
    times node i's share of the formula there (interpolate/back_cells.mojo)."""
    var where = String("mojolearn.interpolate.barycentric_interpolate_backward")
    var x = _nodes(InterpArray(a, q, 0), where, String("xi"), False)
    var n = x.n
    var g = InterpArray(a, q, 1)
    var points = InterpArray(a, q, 2)
    ip_needed(g, where, String("dy"))
    ip_needed(points, where, String("x"))
    var wide = len(points.dims)
    var rank = len(g.dims) - wide + 1  # yi's
    var axis = q[unsafe_offset=IP_P] + rank if q[unsafe_offset=IP_P] < 0 else q[unsafe_offset=IP_P]
    if rank < 1 or axis < 0 or axis >= rank:
        raise Error("ValueError: " + where + ": dy must have yi's axes with x's in the place of axis "
                    + String(q[unsafe_offset=IP_P]))
    for e in range(wide):  # small-loop(the axes)
        if g.dims[axis + e] != points.dims[e]:
            raise Error("ValueError: " + where + ": dy must have x's shape from axis " + String(axis) + " on")
    var before = ip_product(g.dims, 0, axis)
    var after = ip_product(g.dims, axis + wide, len(g.dims))
    var shape = List[Int]()
    for e in range(axis):  # small-loop(the axes)
        shape.append(g.dims[e])
    shape.append(n)
    for e in range(axis + wide, len(g.dims)):  # small-loop(the axes)
        shape.append(g.dims[e])
    var weights = _node_weights(a, q, n, where)
    var fields = ip_field(String("dyi"))
    var kept = LentAnswers(g.lent or points.lent or weights.lent or x.lent)
    var dst = kept.alloc(fields, 0, shape)
    var count = points.count()
    var size = n * before * after
    if size == 0:
        return fields^
    var runs = (count + IP_RUN - 1) // IP_RUN
    var weights_at = n
    var scale_at = weights_at + n
    var mixed_at = scale_at + 1
    var new_at = mixed_at + n
    var g_at = new_at + count
    var over_at = g_at + count * before * after
    var parts_at = over_at + 2 * count
    var out_at = parts_at + runs * size
    var run = InterpRun[DEVICE](out_at + size)
    if weights.given:
        run.load(weights_at, weights.address, n, weights.lent)
        x.lay(run, 0)
    else:
        _lay_nodes(run, x, 0, scale_at, mixed_at, q, where)
        run.run[IC_BARY_WEIGHT](n, 3 * n, InterpArgs(0, 0, weights_at, scale_at, n, mixed_at))
    run.load(new_at, points.address, count, points.lent)
    run.load(g_at, g.address, count * before * after, g.lent)
    run.run[IC_BACK_OVER](count, 4 * n, InterpArgs(0, 0, new_at, over_at, n, weights_at))
    run.run[IC_BACK_SHARE](runs * size, 6 * IP_RUN, InterpArgs(0, g_at, new_at, over_at, n, weights_at, 0, 0, before, after, count,
                                                               parts_at))
    run.run[IC_BACK_MEET](size, runs + 1, InterpArgs(parts_at, out_at, 0, 0, runs, size))
    run.take(out_at, size, dst, kept.there)
    run.finish()
    kept.give(fields)
    return fields^


def fn_lagrange[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """lagrange(x, w): the coefficients, the highest power first."""
    var where = String("mojolearn.interpolate.lagrange")
    var x = _nodes(InterpArray(a, q, 0), where, String("x"), False)
    var w = InterpArray(a, q, 1)
    ip_needed(w, where, String("w"))
    var n = x.n
    if len(w.dims) != 1 or w.count() != n:
        raise Error("ValueError: " + where + ": x and w must be 1-dimensional and of one length")
    var fields = ip_field(String("coef"))
    var kept = LentAnswers(w.lent or x.lent)
    var dst = kept.alloc(fields, 0, ip_one(n))
    var run = InterpRun[DEVICE](4 * n)
    x.lay(run, 0)
    run.load(n, w.address, n, w.lent)
    run.run[IC_NEWTON](1, 3 * n * n, InterpArgs(0, n, 2 * n, 0, n, 0, 0, 0, 0, 1))
    run.run[IC_NEWTON_POWERS](1, n * n, InterpArgs(0, 2 * n, 0, 3 * n, n))
    run.take(3 * n, n, dst, kept.there)
    run.finish()
    kept.give(fields)
    return fields^


def fn_pade[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """pade(an, m, n). 0 m, 1 whether n is given, 2 n. The m equations of the denominator are a small full system."""
    var where = String("mojolearn.interpolate.pade")
    var an = InterpArray(a, q, 0)
    ip_needed(an, where, String("an"))
    if len(an.dims) != 1:
        raise Error("ValueError: " + where + ": an must be 1-dimensional")
    var terms = an.count()
    var m = q[unsafe_offset=IP_P]
    if m < 0 or m > 512:
        raise Error("ValueError: " + where + ": m must be from 0 to 512, got " + String(m))
    var n = q[unsafe_offset=IP_P + 2]
    if q[unsafe_offset=IP_P + 1] == 0:
        n = terms - 1 - m
        if n < 0:
            raise Error("ValueError: Order of q <m> must be smaller than len(an)-1.")
    if n < 0:
        raise Error("ValueError: Order of p <n> must be greater than 0.")
    if m + n > terms - 1:
        raise Error("ValueError: Order of q+p <m+n> must be smaller than len(an).")
    ip_finite(an, "ValueError: " + where + ": an must be finite")
    var run = InterpRun[DEVICE](terms + n + m + 2)
    run.load(0, an.address, terms, an.lent)
    if m > 0:
        run.system(m * m, m)
        run.run[IC_PADE_ROW](m * m + m, 2, InterpArgs(0, 0, 0, 0, m, n))
        if not run.solve_full(1, m, 1):
            raise Error("LinAlgError: Singular matrix")
    run.run[IC_PADE]((n + 1) + (m + 1), 4 * m + 4, InterpArgs(0, terms, terms + n + 1, 0, m, n))
    var names: List[String] = [String("p"), String("q")]
    var fields = ip_fields(names^)
    var kept = LentAnswers(an.lent)
    run.take(terms, n + 1, kept.alloc(fields, 0, ip_one(n + 1)), kept.there)
    run.take(terms + n + 1, m + 1, kept.alloc(fields, 1, ip_one(m + 1)), kept.there)
    run.finish()
    kept.give(fields)
    return fields^


# ---------------------------------------------------------------- a rectangular grid


def _grid_axes(a: FnIntPtr, where: String) raises -> List[Places]:
    """The places of each axis: the request's list."""
    var axes = List[Places]()
    if a[unsafe_offset=IP_LIST] == 0:
        raise Error("TypeError: " + where + ": points is required, one array an axis")
    var items = ip_items(a, IP_LIST)
    for k in range(len(items)):  # small-loop(the axes)
        if len(items[k].dims) > 1:
            raise Error("ValueError: " + where + ": the points of dimension " + String(k) + " must be 1-dimensional")
        axes.append(Places(InterpArray(items[k].address, ip_one(items[k].count()), items[k].lent), where, String("points")))
    return axes^


def _backwards(n: Int) -> List[Int32]:
    """The places of an axis, the last one first."""
    var moves = List[Int32](capacity=n)
    for i in range(n):  # admission: the axis's places
        moves.append(Int32(n - 1 - i))
    return moves^


def _grid_heads(sizes: List[Int], places: List[Int], steps: List[Int]) -> List[Float64]:
    var words = List[Float64]()
    for d in range(len(sizes)):  # small-loop(the axes)
        words.append(dv(UInt64(sizes[d])))
        words.append(dv(UInt64(places[d])))
        words.append(dv(UInt64(steps[d])))
    return words^


def fn_interpn[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """interpn(points, values, xi, method, bounds_error, fill_value). Arrays 0 values, 1 xi. 0 the method (GRID_*), 1
    bounds_error, 2 fill_value: 0 none, 1 a number (float 0), 2 an array (address 3, 3 its columns, 4 its words)."""
    var where = String("mojolearn.interpolate.interpn")
    var axes = _grid_axes(a, where)
    var d = len(axes)
    var values = InterpArray(a, q, 0)
    var asked = Asked(a, 1)
    ip_needed(values, where, String("values"))
    asked.needed(where)
    if d < 1 or d > GRID_AXES:
        raise Error("ValueError: " + where + ": a grid has from 1 to " + String(GRID_AXES) + " dimensions, got " + String(d))
    var rank = len(values.dims) - (1 if values.pairs else 0)
    if d > rank:
        raise Error("ValueError: There are " + String(d) + " point arrays, but values has " + String(rank) + " dimensions")
    var method = q[unsafe_offset=IP_P]
    if values.pairs and (method == GRID_PCHIP or method == GRID_SURFACE):  # (pchip's slopes are no linear function of the values)
        raise Error("ValueError: " + where + ": the methods 'pchip' and 'splinef2d' take real values, not complex ones")
    var fills: List[Float64] = [f[unsafe_offset=0], 0.0 if values.pairs else f[unsafe_offset=0]]  # an even curve's, an odd one's
    if q[unsafe_offset=IP_P + 2] == 2:
        var given = ip_outside_given(a[unsafe_offset=3], q[unsafe_offset=IP_P + 4], q[unsafe_offset=IP_P + 3], values.pairs,
                                     String("ValueError: fill_value must be either 'None' or of a type compatible with values"))
        if q[unsafe_offset=IP_P + 4] > max(q[unsafe_offset=IP_P + 3], 1):
            raise Error("ValueError: " + where + ": fill_value takes one number")
        fills[0] = given[0]
        fills[1] = given[2]
    if method == GRID_SURFACE:  # RectBivariateSpline(..., s=0): in two dimensions the cubic method's own surface
        if d != 2 or len(values.dims) != 2:
            raise Error("ValueError: The method splinef2d can only be used for 2-dimensional input data")
        if q[unsafe_offset=IP_P + 1] == 0 and q[unsafe_offset=IP_P + 2] == 0:
            raise Error("ValueError: The method splinef2d does not support extrapolation.")
        method = GRID_CUBIC
    var k = 0
    if method == GRID_SLINEAR:
        k = 1
    elif method == GRID_CUBIC or method == GRID_PCHIP:
        k = 3
    elif method == GRID_QUINTIC:
        k = 5
    var turned = List[Bool]()
    var turns = List[InterpRun[DEVICE]]()  # those that hold a lent axis turned round
    for e in range(d):  # small-loop(the axes)
        var n = axes[e].n
        if n != values.dims[e]:
            raise Error("ValueError: There are " + String(n) + " points and " + String(values.dims[e])
                        + " values in dimension " + String(e))
        if n <= k or n == 0:
            raise Error("ValueError: There are " + String(n) + " points in dimension " + String(e) + ", but method needs at "
                        + "least " + String(k + 1) + " points per dimension.")
        var falls = axes[e].state == ORDER_FALLS  # (one that neither ascends nor descends does not ascend turned round)
        if falls and axes[e].lent:
            var turn = InterpRun[DEVICE](2 * n)
            axes[e].lay(turn, 0)
            turn.lay_places(_backwards(n))
            turn.run[IC_TAKE](n, 1, InterpArgs(0, n, 0, 0, n, n, 0, 0, 0, 1))
            axes[e] = Places(InterpArray(turn.address(n), ip_one(n), True), where, String("points"))
            turns.append(turn^)
        elif falls:
            var back = List[Float64](capacity=n)
            for i in range(n):  # admission: the axis's places
                back.append(axes[e].words[n - 1 - i])
            axes[e] = Places(back^)
        if axes[e].state != ORDER_RISES:
            raise Error("ValueError: The points in dimension " + String(e) + " must be strictly ascending or descending")
        turned.append(falls)
    if method >= GRID_SLINEAR and method != GRID_PCHIP:
        ip_finite(values, "ValueError: " + where + ": values must be finite for a spline method")
    # the points: (..., d), or d numbers a point in a 1-D array, or d coordinate arrays
    var wide = len(asked.parts)  # how many coordinates the points asked for have
    if not asked.several():
        ref dims = asked.parts[0].dims
        wide = dims[len(dims) - 1] if len(dims) > 1 else asked.parts[0].count()
    var fits = wide == d
    if not asked.several() and len(asked.parts[0].dims) <= 1:
        fits = wide % d == 0
    if not fits:
        raise Error("ValueError: The requested sample points xi have dimension " + String(wide) + ", but this "
                    + "RegularGridInterpolator has dimension " + String(d))
    if not asked.several() and len(asked.parts[0].dims) <= 1:
        asked.parts[0].dims = List[Int](length=1, fill=wide // d)
        asked.parts[0].dims.append(d)
    asked.settle(d)
    var count = asked.count
    var total = count * d
    if q[unsafe_offset=IP_P + 1] != 0:
        for e in range(d):  # small-loop(the axes)
            if asked.outside(e, d, axes[e].low, axes[e].high):
                raise Error("ValueError: One of the requested xi is out of bounds in dimension " + String(e))
    var curves = ip_product(values.dims, d, len(values.dims))
    var fields = ip_field(String("y"))
    var kept = LentAnswers(values.lent or asked.lent() or axes_lent(axes))
    var dst = ip_alloc(kept, fields, 0, ip_shape(asked.shape, values.dims, d), values.pairs)
    if count * curves == 0:
        return fields^
    var held = values.count()
    var spline = method == GRID_SLINEAR or method == GRID_CUBIC or method == GRID_QUINTIC
    # the words: the points, the fill value (two words), two rooms for the values (each pass writes the other one), then for each axis
    # its places and its knots, then the heads
    var fill_at = total
    var rooms: List[Int] = [total + 2, total + 2 + held]
    var sizes = List[Int]()
    var places = List[Int]()
    var knots = List[Int]()
    var steps = List[Int](length=d, fill=1)
    var next_at = total + 2 + 2 * held
    var out_at = next_at
    next_at += count * curves
    for e in range(d):  # small-loop(the axes)
        sizes.append(axes[e].n)
        places.append(next_at)
        knots.append(next_at + axes[e].n)
        next_at += 2 * axes[e].n + k + 1
        for later in range(e):
            steps[later] *= axes[e].n
    var run = InterpRun[DEVICE](next_at + 6 * d + asked.room())
    asked.lay(run, 0, next_at + 6 * d)
    run.put(fill_at, fills^)
    run.load(rooms[0], values.address, held, values.lent)
    var room = 0
    for e in range(d):  # driver-loop: over the axes given in descending order
        if turned[e]:
            run.lay_places(_backwards(sizes[e]))
            run.run[IC_TAKE](held, 1, InterpArgs(rooms[room], rooms[1 - room], 0, 0, sizes[e], sizes[e], 0, 0, 0,
                                                 steps[e] * curves))
            room = 1 - room
    for e in range(d):  # driver-loop: over the axes
        if not spline:
            axes[e].lay(run, places[e])
        else:  # the coefficients along this axis of the values, or of the coefficients along those before
            axes[e].lay_with_knots(run, places[e], knots[e], k, KNOTS_BETWEEN)
            var after = steps[e] * curves
            if not spline_through(run, places[e], knots[e], rooms[room], rooms[1 - room], k, sizes[e],
                                  held // (sizes[e] * after), after):
                raise Error("LinAlgError: Colocation matrix is singular.")
            room = 1 - room
    var heads_at = next_at
    run.put(heads_at, _grid_heads(sizes, places, steps))
    run.put(heads_at + 3 * d, _grid_heads(sizes, knots, steps))
    var outside = OUT_WORDS if q[unsafe_offset=IP_P + 2] != 0 else OUT_EXTEND
    if method == GRID_PCHIP:
        var values_read = 1
        for e in range(d):  # small-loop(the axes)
            values_read *= 4
        run.run[IC_GRID_PCHIP](count * curves, 60 * values_read,
                               InterpArgs(0, rooms[room], 0, out_at, d, heads_at, 0, outside, fill_at, 0, curves))
    elif spline:
        var terms = 1
        for e in range(d):  # small-loop(the axes)
            terms *= k + 1
        run.run[IC_GRID_SPLINE](count * ip_blocks(curves), 6 * d * (k + 1) * (k + 1) + terms * (d + IP_BLOCK),
                                InterpArgs(0, rooms[room], 0, out_at, d, heads_at + 3 * d, k, outside, fill_at, heads_at,
                                           curves))
    else:
        run.run[IC_GRID](count * ip_blocks(curves), 40 * d + (1 << d) * (d + IP_BLOCK),
                         InterpArgs(0, rooms[room], 0, out_at, d, heads_at, 1 if method == GRID_NEAREST else 0, outside,
                                    fill_at, 0, curves))
    run.take(out_at, count * curves, dst, kept.there)
    run.finish()
    _ = len(turns)  # read by the copies of the axes
    kept.give(fields)
    return fields^


# ---------------------------------------------------------------- scattered points


def _narrowed[DEVICE: Bool](points: InterpArray, n: Int, d: Int, asked: Asked, count: Int, rescale: Bool,
                            mut rows: List[Float32], mut wanted: List[Float32], mut rows_at: Int, mut wanted_at: Int,
                            mut finite: Bool) raises -> InterpRun[DEVICE]:
    """The float32 coordinates the neighbour search holds, of the points and of those asked for: each less the points' least
    one, over its scale (interpolate/coordinate_cells.mojo), a tuple's coordinate arrays brought together. On a GPU both
    stay there, at the words `rows_at` and `wanted_at` of the answered run; else they are `rows` and `wanted`. finite:
    whether all are, asked on the call's own column. The run is finished."""
    var blocks = (n + RANGE_BLOCK - 1) // RANGE_BLOCK
    var asked_words = 0
    var places = List[Int32]()
    var form = 0
    if asked.several():
        form = len(asked.shape) + 1
        for e in range(len(asked.shape)):  # small-loop(the axes: at most 8)
            places.append(Int32(asked.shape[e]))
        for k in range(d):  # small-loop(the coordinates)
            places.append(Int32(asked_words))
            for e in range(len(asked.shape)):  # small-loop(the axes: at most 8)
                places.append(Int32(asked.steps[k][e]))
            asked_words += asked.parts[k].count()
    else:
        asked_words = count * d
    if asked_words > 2147483647:
        raise Error("ValueError: mojolearn.interpolate: too many points are asked for in one call")
    var asked_at = n * d
    var least_at = asked_at + asked_words
    var scale_at = least_at + d
    var pairs_at = scale_at + d
    rows_at = pairs_at + 2 * blocks * d
    wanted_at = rows_at + (n * d + 1) // 2
    var wanted_words = (count * d + 1) // 2
    var run = InterpRun[DEVICE](wanted_at + wanted_words)
    run.load(0, points.address, n * d, points.lent)
    var at = asked_at
    for k in range(len(asked.parts)):  # small-loop(the coordinates' arrays, or the one)
        run.load(at, asked.parts[k].address, asked.parts[k].count(), asked.parts[k].lent)
        at += asked.parts[k].count()
    run.lay_places(places^)
    run.run[IC_RANGE_PART](blocks * d, 2 * RANGE_BLOCK, InterpArgs(0, n, d, pairs_at, blocks))
    run.run[IC_RANGE](d, 2 * blocks, InterpArgs(least_at, scale_at, 0, pairs_at, blocks, 1 if rescale else 0))
    run.run[IC_NARROW]((n * d + 1) // 2, 6, InterpArgs(0, n * d, d, least_at, scale_at, rows_at, 0))
    run.run[IC_NARROW](wanted_words, 16, InterpArgs(asked_at, count * d, d, least_at, scale_at, wanted_at, form))
    comptime if DEVICE:  # the two tables stand one behind the other, the last half word of an odd one 0
        var marks = lent_marks(process_ctx[STRUCTURED_CTX_SLOT](), run.address(rows_at),
                               2 * (wanted_at + wanted_words - rows_at))
        finite = (marks & (LENT_NAN | LENT_INFINITE)) == 0
        run.finish()
    else:
        rows = List[Float32](length=2 * ((n * d + 1) // 2), fill=Float32(0))
        wanted = List[Float32](length=2 * wanted_words, fill=Float32(0))
        run.take(rows_at, (n * d + 1) // 2, Int(rows.unsafe_ptr()))
        run.take(wanted_at, wanted_words, Int(wanted.unsafe_ptr()))
        run.finish()
        finite = host_all_finite_list(rows) and host_all_finite_list(wanted)
    return run^


def _nearest[DEVICE: Bool](points: InterpArray, n: Int, d: Int, asked: Asked, count: Int, k: Int, rescale: Bool,
                           name: String, p: Float64 = 2.0) raises -> StWords[DType.int32, DEVICE]:
    """The k nearest of the n points to each point asked for by the p-norm, nearest first. Each coordinate is measured from the points'
    least one, in float64, so that points far from the origin keep their distances in the search's float32. On a GPU both sets
    of points and the answer stay there: the search reads the first two and writes the last in slots of the fold store."""
    var rows = List[Float32]()
    var wanted = List[Float32]()
    var rows_at = 0
    var wanted_at = 0
    var finite = False
    var run = _narrowed[DEVICE](points, n, d, asked, count, rescale, rows, wanted, rows_at, wanted_at, finite)
    if not finite:
        raise Error("ValueError: mojolearn.interpolate." + name + ": the coordinates' differences must stay below 3.4e38, "
                    + "the largest number the neighbour search holds")
    var found = StWords[DType.int32, DEVICE](count * k, 0, False)
    # (the distances, address 0, are not wanted: a radial function computes its own in float64)
    var code = NEIGHBOR_CODE_EUCLIDEAN if p == 2.0 else (DIST_L1 if p == 1.0 else (DIST_LINF if p == _INF else
                                                                                 DIST_LP_UNEXPANDED))
    comptime if DEVICE:
        var slots = LentSlots()
        var rows_word = slots.word(run.address(rows_at), n * d, True)  # (the run is finished: its words are written)
        var asked_word = slots.word(run.address(wanted_at), count * d, True)
        var ids_word = fold_x_new(sequence_ctx(), count * k)
        try:
            neighbor_tree_knn_once[ASKS=TREE_ASKS_SEARCH](
                name, NEIGHBOR_ALGORITHM_KD_TREE, 30, rows_word, n, d, code, p, asked_word, count, k, False, 0,
                ids_word)  # (it waits: the slot's int32 words are written)
            found.load_from(lent_address(ids_word, count * k), count * k, 0, True)
            st_wait[DEVICE]()
        finally:
            fold_x_release(sequence_ctx(), ids_word)
        slots.keep()  # read by the search
        run.finish()  # its words were the search's points
    else:
        neighbor_tree_knn_once[ASKS=TREE_ASKS_SEARCH](
            name, NEIGHBOR_ALGORITHM_KD_TREE, 30, Int(rows.unsafe_ptr()), n, d, code, p, Int(wanted.unsafe_ptr()), count,
            k, False, 0, Int(found.host.unsafe_ptr()))
    _ = len(rows)  # read by the search through their addresses
    _ = len(wanted)
    return found^


def _coordinates(array: InterpArray, where: String, name: String, mut rows: Int, mut d: Int) raises:
    """A set of points: (rows, d), or a 1-D array of points on a line."""
    ip_needed(array, where, name)
    var rank = len(array.dims)
    if rank < 1:
        raise Error("ValueError: " + where + ": " + name + " must be an array of points")
    d = 1 if rank == 1 else array.dims[rank - 1]
    rows = array.count() // d if d > 0 else 0


def fn_griddata[DEVICE: Bool](nearest: Bool, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """griddata(points, values, xi, method, fill_value, rescale), or (nearest) nearest_nd_interpolator. Arrays points, values,
    xi. 0 the method (SCATTERED_*; 0 for the second), 1 rescale; floats: griddata's fill value and (2) simplex_tolerance; the
    second one's p (1), distance_upper_bound (2) and eps (3), as scipy hands them to its tree's query. The search is exact,
    which every eps allows."""
    var name = String("nearest_nd_interpolator" if nearest else "griddata")
    var where = "mojolearn.interpolate." + name
    var points = InterpArray(a, q, 0)
    var values = InterpArray(a, q, 1)
    var asked = Asked(a, 2)
    var n = 0
    var d = 0
    _coordinates(points, where, String("points"), n, d)
    ip_needed(values, where, String("values"))
    asked.needed(where)
    if len(points.dims) > 2:
        raise Error("ValueError: " + where + ": points must be (n, D), or 1-dimensional")
    if len(values.dims) < 1 or values.dims[0] != n:
        raise Error("ValueError: different number of values and points")
    if n == 0:
        raise Error("ValueError: " + where + ": there are no points")
    ip_finite(points, "ValueError: " + where + ": points must be finite")
    var method = q[unsafe_offset=IP_P]
    var p = 2.0
    var bound = _INF
    if nearest:
        p = f[unsafe_offset=1]
        bound = f[unsafe_offset=2]
        if not (p >= 1.0):
            raise Error("ValueError: Only p-norms with 1<=p<=infinity permitted")
        if not (bound >= 0.0):
            raise Error("ValueError: " + where + ": distance_upper_bound must not be negative")
        if not (f[unsafe_offset=3] >= 0.0):
            raise Error("ValueError: " + where + ": eps must not be negative")
    else:
        ip_simplex_tolerance(f[unsafe_offset=2])
    if d == 1 and not nearest:
        var line = points.copy()
        line.dims = ip_one(n)
        if asked.several():
            raise Error(IP_OTHER_AXES)
        return interpolate_1d[DEVICE](line, values, asked.parts[0], 0, LINE_NEAREST if method == SCATTERED_NEAREST else
                                      (LINE_LINEAR if method == SCATTERED_LINEAR else LINE_CUBIC), 0, 0,
                                      method == SCATTERED_NEAREST,
                                      ip_outside_words(f[unsafe_offset=0], f[unsafe_offset=0], values.pairs), False, where)
    if method == SCATTERED_CUBIC and d > 2:
        raise Error("ValueError: Unknown interpolation method 'cubic' for " + String(d) + " dimensional data")
    if method != SCATTERED_NEAREST:
        return scattered_values[DEVICE](points, values, asked, method == SCATTERED_CUBIC, f[unsafe_offset=0], SLOPE_TOL, SLOPE_MOST, f[unsafe_offset=2],
                                        q[unsafe_offset=IP_P + 1] != 0, name)
    asked.settle(d)
    var count = asked.count
    asked.finite("ValueError: " + where + ": xi must be finite")
    var curves = ip_product(values.dims, 1, len(values.dims))
    var fields = ip_field(String("y"))
    var kept = LentAnswers(points.lent or values.lent or asked.lent())
    var dst = kept.alloc(fields, 0, ip_shape(asked.shape, values.dims, 1))
    if count * curves == 0:
        return fields^
    var found = _nearest[DEVICE](points, n, d, asked, count, 1, q[unsafe_offset=IP_P + 1] != 0, name, p)
    var near = bound == _INF  # (every point has a nearest one)
    var points_at = (n + count) * curves
    var asked_at = points_at + n * d
    var head_at = asked_at + count * d
    var room_at = head_at + d + 2
    var run = InterpRun[DEVICE](points_at if near else room_at + asked.room())
    run.load(0, values.address, n * curves, values.lent)
    run.adopt_places(found)
    run.run[IC_TAKE](count * curves, 1, InterpArgs(0, n * curves, 0, 0, n, count, 0, 0, 0, curves))
    if not near:
        var low = List[Float64]()
        var head = List[Float64]()  # what a coordinate is measured by, then the bound and p
        ip_ranges_of(points, n, d, low, head)
        for e in range(d):  # small-loop(the axes)
            head[e] = head[e] - low[e] if q[unsafe_offset=IP_P + 1] != 0 and head[e] > low[e] else 1.0
        head.append(bound)
        head.append(p)
        run.load(points_at, points.address, n * d, points.lent)
        asked.lay(run, asked_at, room_at)
        run.put(head_at, head^)
        var kind = 1 if p == 1.0 else (2 if p == 2.0 else (0 if p == _INF else 3))
        run.run[IC_WITHIN](count, 30 * d + curves + 60,
                           InterpArgs(points_at, asked_at, n * curves, head_at, d, kind, 0, 0, 0, 0, curves))
    run.take(n * curves, count * curves, dst, kept.there)
    run.finish()
    found.keep()  # the run's own first places, exchanged for the search's
    kept.give(fields)
    return fields^


def _monomials(d: Int, degree: Int) -> List[Float64]:
    """The powers (integers as words) of the monomials of d variables up to `degree`, by degree and then in the order of
    the first variable's power falling."""
    var words = List[Float64]()
    for total in range(degree + 1):  # small-loop(the monomials)
        var own = List[Int](length=d, fill=0)
        own[0] = total
        while True:
            for k in range(d):
                words.append(dv(UInt64(own[k])))
            # the next one: a unit from the last variable before the end that has one, with all of the end's, to its right
            var last = own[d - 1]
            own[d - 1] = 0
            var k = d - 2
            while k >= 0 and own[k] == 0:
                k -= 1
            if k < 0:
                break
            own[k] -= 1
            own[k + 1] = last + 1
    return words^


def _rbf_rows[DEVICE: Bool](run: InterpRun[DEVICE], kind: Int, units: Int, work: Int, words: InterpArgs) raises:
    """The function's class, chosen once a launch."""
    if kind == RBF_THIN_PLATE:
        run.run[IC_RBF_ROW + RBF_LOG](units, work, words)
    elif kind == RBF_GAUSSIAN:
        run.run[IC_RBF_ROW + RBF_EXP](units, work, words)
    else:
        run.run[IC_RBF_ROW + RBF_PLAIN](units, work, words)


def _rbf_at[DEVICE: Bool](run: InterpRun[DEVICE], kind: Int, units: Int, work: Int, words: InterpArgs) raises:
    if kind == RBF_THIN_PLATE:
        run.run[IC_RBF_AT + RBF_LOG](units, work, words)
    elif kind == RBF_GAUSSIAN:
        run.run[IC_RBF_AT + RBF_EXP](units, work, words)
    else:
        run.run[IC_RBF_AT + RBF_PLAIN](units, work, words)


def _kernel_name(kind: Int) -> String:
    """The word of a kernel that has a least degree above 0."""
    return String("quintic" if kind == RBF_QUINTIC else ("cubic" if kind == RBF_CUBIC else "thin_plate_spline"))


def _least_degree(kind: Int) -> Int:
    """The least degree of the polynomial that makes the function's system solvable: -1 none."""
    if kind == RBF_THIN_PLATE or kind == RBF_CUBIC:
        return 1
    if kind == RBF_QUINTIC:
        return 2
    if kind == RBF_LINEAR or kind == RBF_MULTIQUADRIC:
        return 0
    return -1


def fn_rbf[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """rbf_interpolator: `rbf_values` with the answer's own extents; 6 whether the derivatives along the coordinates are asked
    for in place of the values."""
    return rbf_values[DEVICE](a, q, f, True, List[Int](), RBF_GRADIENT if q[unsafe_offset=IP_P + 6] != 0 else RBF_VALUES)


def fn_rbf_backward[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """rbf_interpolator_backward: arrays y, dy (in d's place), x, the smoothing a point; rbf_interpolator's words."""
    return rbf_values[DEVICE](a, q, f, True, List[Int](), RBF_BACK)


def _back_side[DEVICE: Bool](mut run: InterpRun[DEVICE], kind: Int, units: Int, work: Int, words: InterpArgs) raises:
    """IC_RBF_PULL of the function's class, chosen once a launch."""
    if kind == RBF_THIN_PLATE:
        run.run[IC_RBF_PULL + RBF_LOG](units, work, words)
    elif kind == RBF_GAUSSIAN:
        run.run[IC_RBF_PULL + RBF_EXP](units, work, words)
    else:
        run.run[IC_RBF_PULL + RBF_PLAIN](units, work, words)


def _reach[DEVICE: Bool](mut run: InterpRun[DEVICE], kind: Int, units: Int, work: Int, words: InterpArgs) raises:
    """IC_RBF_REACH of the function's class."""
    if kind == RBF_THIN_PLATE:
        run.run[IC_RBF_REACH + RBF_LOG](units, work, words)
    elif kind == RBF_GAUSSIAN:
        run.run[IC_RBF_REACH + RBF_EXP](units, work, words)
    else:
        run.run[IC_RBF_REACH + RBF_PLAIN](units, work, words)


def _slopes_at[DEVICE: Bool](mut run: InterpRun[DEVICE], kind: Int, units: Int, work: Int, words: InterpArgs) raises:
    """IC_RBF_SLOPE of the function's class."""
    if kind == RBF_THIN_PLATE:
        run.run[IC_RBF_SLOPE + RBF_LOG](units, work, words)
    elif kind == RBF_GAUSSIAN:
        run.run[IC_RBF_SLOPE + RBF_EXP](units, work, words)
    else:
        run.run[IC_RBF_SLOPE + RBF_PLAIN](units, work, words)


#: What `rbf_values` answers: the values, their derivatives along the coordinates, or what numbers at the points send back to d
comptime RBF_VALUES = 0
comptime RBF_GRADIENT = 1
comptime RBF_BACK = 2


def rbf_values[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, own_shape: Bool, shape: List[Int],
                             way: Int = RBF_VALUES) raises -> FnResult:
    """RBFInterpolator(y, d, ...)(x). Arrays y, d, x, the smoothing a point. 0 whether neighbors is given, 1 neighbors, 2 the
    kernel (RBF_*), 3 whether epsilon is given, 4 whether degree is, 5 degree; floats: the smoothing, epsilon. The answer's
    extents: own_shape (the points, then d's axes after the first), or `shape`, which holds as many numbers. RBF_GRADIENT: a last
    axis of the D coordinates behind them. RBF_BACK: array 1 holds numbers g of the answer's extents, and the answer, of d's,
    is the sum over the points of g times each datum's part in the value there. The systems are symmetric, so that is the
    solution's first words for the kernels and monomials at the points times g."""
    var back = way == RBF_BACK
    var where = String("mojolearn.interpolate.rbf_interpolator") + ("_backward" if back else "")
    var y = InterpArray(a, q, 0)
    var data = InterpArray(a, q, 1)
    var x = InterpArray(a, q, 2)
    ip_needed(y, where, String("y"))
    ip_needed(data, where, String("dy" if back else "d"))
    ip_needed(x, where, String("x"))
    if len(y.dims) != 2:
        raise Error("ValueError: `y` must be a 2-dimensional array.")
    var n = y.dims[0]
    var d = y.dims[1]
    if not back and (len(data.dims) < 1 or data.dims[0] != n):
        raise Error("ValueError: Expected the first axis of `d` to have length " + String(n) + ".")
    if len(x.dims) != 2:
        raise Error("ValueError: `x` must be a 2-dimensional array.")
    if back and (len(data.dims) < 1 or data.dims[0] != x.dims[0]):
        raise Error("ValueError: " + where + ": the first axis of `dy` must have a number a point of x, " + String(x.dims[0]))
    if x.dims[1] != d:
        raise Error("ValueError: Expected the second axis of `x` to have length " + String(d) + ".")
    if n == 0 or d == 0:
        raise Error("ValueError: " + where + ": there are no data points")
    ip_finite(y, "ValueError: " + where + ": y must be finite")
    if not back:
        ip_finite(data, "ValueError: " + where + ": d must be finite")
    var smooth = InterpArray(a, q, 3)
    if smooth.given and (len(smooth.dims) != 1 or smooth.count() != n):
        raise Error("ValueError: Expected `smoothing` to be a scalar or have shape (" + String(n) + ",).")
    if smooth.given:
        ip_finite(smooth, "ValueError: " + where + ": smoothing must be finite")
    elif not (abs(f[unsafe_offset=0]) <= 1.7976931348623157e308):
        raise Error("ValueError: " + where + ": smoothing must be finite")
    var kind = q[unsafe_offset=IP_P + 2]
    var least = _least_degree(kind)
    var epsilon = 1.0
    if q[unsafe_offset=IP_P + 3] != 0:
        epsilon = f[unsafe_offset=1]
        if not (abs(epsilon) <= 1.7976931348623157e308):
            raise Error("ValueError: " + where + ": epsilon must be finite")
    elif kind >= RBF_MULTIQUADRIC and kind != RBF_THIN_PLATE:
        raise Error("ValueError: `epsilon` must be specified if `kernel` is not one of {'cubic', 'linear', 'quintic', "
                    + "'thin_plate_spline'}.")
    var degree = q[unsafe_offset=IP_P + 5] if q[unsafe_offset=IP_P + 4] != 0 else max(least, 0)
    if degree < -1:
        raise Error("ValueError: `degree` must be at least -1.")
    if degree > 16:
        raise Error("ValueError: " + where + ": degree must be at most 16, got " + String(degree))
    var local = q[unsafe_offset=IP_P] != 0
    var m = n
    if local:
        m = min(q[unsafe_offset=IP_P + 1], n)
        if m < 1:
            raise Error("ValueError: " + where + ": neighbors must be at least 1, got " + String(q[unsafe_offset=IP_P + 1]))
    var count_powers = 1  # (degree + d over d), stopped once it passes the points there are
    for i in range(1, d + 1):  # small-loop(the axes)
        count_powers = count_powers * (degree + i) // i
        if count_powers > 1048576:
            break
    if degree < 0:
        count_powers = 0
    if count_powers > m:
        raise Error("ValueError: At least " + String(count_powers) + " data points are required when `degree` is "
                    + String(degree) + " and the number of dimensions is " + String(d) + ".")
    var fields = ip_field(String("dd") if back else String("f"))
    if q[unsafe_offset=IP_P + 4] != 0 and degree > -1 and degree < least:
        fields.notice(MEMBER_NOTICE_CATEGORY_USER, "`degree` should not be below " + String(least) + " except -1 when `kernel` is '"
                      + _kernel_name(kind) + "'. The interpolant may not be uniquely solvable, and the smoothing parameter "
                      + "may have an unintuitive effect.")
    var count = x.dims[0]
    var kept = LentAnswers(y.lent or data.lent or x.lent or smooth.lent)
    var extents = ip_shape(ip_one(n if back else count), data.dims, 1) if own_shape else shape.copy()
    if way == RBF_GRADIENT:
        extents.append(d)
    var dst = kept.alloc(fields, 0, extents)
    var curves = ip_product(data.dims, 1, len(data.dims))
    if curves == 0 or (count == 0 and not back):
        return fields^
    if count == 0:  # (no point sends anything back)
        var zeros = InterpRun[DEVICE](1)
        zeros.take_rows(0, 0, n * curves, 1, dst, kept.there)
        zeros.finish()
        kept.give(fields)
        return fields^
    ip_finite(x, "ValueError: " + where + ": x must be finite")
    var found = List[StWords[DType.int32, DEVICE]]()  # each point's m data points, one behind the other
    if local:
        found.append(_nearest[DEVICE](y, n, d, Asked(x), count, m, False, String("rbf_interpolator")))
    var powers = _monomials(d, degree)
    var order = m + count_powers
    var size = order * order
    # the systems of a round: one for all the points, or one a point, as many as the room holds
    var each = 1
    if local:
        each = min(max(_RBF_ROUND // (size + (1 if back else curves) * order), 1), count)
    var data_at = n * d
    var numbers = count if back else n  # rows of array 1
    var smooth_at = data_at + numbers * curves
    var powers_at = smooth_at + n
    var scale_at = powers_at + len(powers)
    var frames_at = scale_at + 1
    var new_at = frames_at + 2 * d * each
    var out_at = new_at + count * d
    var answered = n * curves if back else count * curves * (d if way == RBF_GRADIENT else 1)
    # transposed, behind the answer: the points' parts a run and the runs' sums; or, of neighbourhoods, a weight a member, the
    # members' keys, the same in order, and what each run of them adds up to
    var parts_at = out_at + answered
    var members_all = count * m if local else 0
    var keys_at = parts_at + members_all
    var rising_at = keys_at + members_all
    var pulled_at = rising_at + members_all
    var pieces = ((members_all if local else count) + IP_RUN - 1) // IP_RUN
    var end_at = parts_at
    if back:
        end_at = pulled_at + pieces * curves if local else parts_at + pieces * order * curves
    var run = InterpRun[DEVICE](end_at)
    run.load(0, y.address, n * d, y.lent)
    run.load(data_at, data.address, numbers * curves, data.lent)
    if smooth.given:
        run.load(smooth_at, smooth.address, n, smooth.lent)
    else:
        run.put(smooth_at, List[Float64](length=n, fill=f[unsafe_offset=0]))
    run.put(powers_at, powers^)
    run.put(scale_at, List[Float64](length=1, fill=dv(dmul(dw(epsilon), dw(epsilon)))))
    run.load(new_at, x.address, count * d, x.lent)
    var own = 1 if local else 0
    var rounds = (count + each - 1) // each if local else 1
    for turn in range(rounds):  # driver-loop: over the rounds of systems (one unless the neighbourhoods need more room)
        var first = turn * each
        var systems = min(each, count - first) if local else 1
        var asked = systems if local else count
        if local:
            run.lay_places_of(found[0], first * m, systems * m)  # the round's neighbours
        var lines = systems if back and local else systems * curves
        run.system(systems * size, lines * order)
        run.run[IC_RBF_FRAME](systems * d, 2 * m, InterpArgs(0, 0, frames_at, 0, m, d, 0, 0, 0, own))
        _rbf_rows(run, kind, systems * order, order * (3 * d + 30),
                  InterpArgs(0, powers_at, frames_at, smooth_at, m, d, count_powers, kind, scale_at, own))
        if back and local:
            _reach(run, kind, systems * order, 3 * d + 30,
                   InterpArgs(0, powers_at, frames_at, new_at + first * d, m, d, count_powers, kind, scale_at, 1))
        elif back:
            _back_side(run, kind, pieces * order * ip_blocks(curves), IP_RUN * (3 * d + 30 + IP_BLOCK),
                       InterpArgs(0, powers_at, frames_at, new_at, m, d, count_powers, kind, scale_at, count, curves,
                                  parts_at, data_at))
            run.run[IC_BACK_MEET](curves * order, pieces, InterpArgs(parts_at, 0, 0, 0, pieces, curves * order, 1))
        else:
            run.run[IC_RBF_SIDE](systems * curves * order, 2,
                                 InterpArgs(0, 0, 0, data_at, m, d, count_powers, 0, 0, own, curves))
        if not run.solve_full(systems, order, lines):
            if count_powers > 1:
                raise Error("LinAlgError: Singular matrix. The data points must determine the polynomial of degree "
                            + String(degree) + " (points on one line do not determine a plane); degree=-1 leaves it out.")
            raise Error("LinAlgError: Singular matrix.")
        if back and local:
            run.run[IC_RBF_KEEP](systems * m, 2, InterpArgs(0, parts_at + first * m, 0, 0, m, order))
        elif back:
            run.run[IC_RBF_KEEP](curves * m, 2, InterpArgs(0, out_at, 0, 0, m, order, 1, 0, 0, 0, curves))
        elif way == RBF_GRADIENT:
            _slopes_at(run, kind, asked * d * ip_blocks(curves), order * (3 * d + 40 + IP_BLOCK),
                       InterpArgs(0, powers_at, frames_at, new_at + first * d, m, d, count_powers, kind, scale_at, own, curves,
                                  out_at + first * curves * d))
        else:
            _rbf_at(run, kind, asked * ip_blocks(curves), order * (3 * d + 30 + IP_BLOCK),
                    InterpArgs(0, powers_at, frames_at, new_at + first * d, m, d, count_powers, kind, scale_at, own, curves,
                               out_at + first * curves))
        if turn + 1 < rounds:
            run.finish()
    if back and local:  # each datum's members, brought together by a sort, their weights times the numbers of their points
        run.lay_places_of(found[0], 0, members_all)
        run.run[IC_MEMBER_KEY](members_all, 1, InterpArgs(keys_at))
        run.sort_places(keys_at, members_all)
        run.run[IC_TAKE](members_all, 1, InterpArgs(keys_at, rising_at, 0, 0, members_all, members_all, 0, 0, 0, 1))
        run.run[IC_PULL_RUN](pieces * curves, 4 * IP_RUN, InterpArgs(0, parts_at, data_at, pulled_at, m, members_all, 0, 0, 0, 0, curves))
        run.run[IC_PULL_AT](n * curves, 40 + 4 * (members_all // n),
                            InterpArgs(rising_at, parts_at, data_at, pulled_at, m, members_all, out_at, 0, 0, 0, curves))
    run.take(out_at, answered, dst, kept.there)
    run.finish()
    _ = len(found)  # its words were copied to the run's places
    kept.give(fields)
    return fields^
