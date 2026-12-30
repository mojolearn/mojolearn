# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SPHERICAL TRANSFORMS (lanes w899, 2026-12-25, and w1097; docs/plans/SCIENTIFIC_COMPOSITION.md part (f), T-f2; beside the classes since
lane w1110e, answered by signal/rule_rows_transforms.mojo) are linear, so each one's gradient is its adjoint, which is the other one:
with G the gradient of the answer, w_k the weights of the grid's latitudes and h_m = 1 for the orders the real transform holds once
(0, and nlon / 2) and 1/2 for the others,
  analysis   dX = w_k (2 pi / nlon) synthesis(h_m G),   synthesis   dX = analysis(G nlon / (2 pi w_k)) / h_m
in the normalization "ortho", the other ones a factor a degree. The vector transforms are the same with l (l + 1), which the
analysis divides by. In "schmidt" (lane w1097) a vector transform's dP/dtheta carries the factor of degree l, sqrt(2 l + 1), and
its m P / sin that of degree l + 1, sqrt(2 l + 3) (x_fft/sht_plan.mojo `vsht_table`): the first joins like components (theta
with the spheroidal part, phi with the toroidal), the second the others, so its adjoint is two transforms, one a component
of the field. The transforms are linear: no point of the sphere, a pole included, is singular. The weights are read off the
library's own transform of one ring a latitude.

CARE: built once per binding; a backward runs the transforms it is made of. State: none. Unsafe memory operations: none."""
from core.d64_words import dsqrt64  # the owned float64 sqrt: host numbers that enter the gradient's bits
from autograd.function_node_words import OPS_FUNCTION, fn_node_words
from autograd.function_rule_kit import RuleBuild, RuleCall, RuleProgram, RULE_EQ
from autograd.member_rule_kit import member_setting_refuse, MR_CUMSUM
from autograd.rankn import ShapeN

comptime _TWO_PI: Float64 = 6.283185307179586


def _sphere_new(mut p: RuleProgram, name: String, call: RuleCall, nlat: Int, nlon: Int, lmax: Int, mmax: Int) raises -> Int:
    """Another transform object on the call's grid, "ortho"."""
    var text = String("{\"@new\": {\"nlat\": ") + String(nlat) + ", \"nlon\": " + String(nlon) + ", \"lmax\": "
    text += String(lmax) + ", \"mmax\": " + String(mmax) + ", \"grid\": \"" + call.text("grid", String("equiangular"))
    text += "\", \"norm\": \"ortho\", \"csphase\": "
    text += "true}}" if call.truth("csphase", True) else "false}}"
    return p.node(OPS_FUNCTION, List[Int](), fn_node_words(name, text), List[Float32](), ShapeN.of([1]))


def _sphere_call(mut p: RuleProgram, name: String, made: Int, a: Int, dims: List[Int]) raises -> Int:
    var words = fn_node_words(name + ".__call__",
                              String("{\"@state\": {\"@input\": 0}, \"X\": {\"@input\": 1}, \"pairs\": true}"))
    var answer = p.node(OPS_FUNCTION, [made, a], words, List[Float32](), ShapeN.of([ShapeN.of(dims).count(), 1]))
    return p.reshape(answer, dims)


def _ring_weights(mut p: RuleProgram, call: RuleCall, nlat: Int, nlon: Int) raises -> Int:
    """(1, nlat, 1): w_k 2 pi / nlon. The coefficient of degree 0 of the field that is 1 on ring k is w_k sqrt(pi)."""
    var made = _sphere_new(p, String("RealSHT"), call, nlat, 2, 1, 1)
    var each = p.pattern(nlat, RULE_EQ)
    var rings = p.reshape(each, [nlat, nlat, 1])
    var both = p.full([1, 1, 2], Float32(1))
    var fields = p.mul(rings, both)
    var pairs = _sphere_call(p, String("RealSHT"), made, fields, [nlat, 2])
    var real = p.narrow(pairs, 1, 0, 1)
    var weights = p.reshape(real, [1, nlat, 1])
    return p.scale(weights, Float32(2.0 * dsqrt64(0.5 * _TWO_PI) / Float64(nlon)))


def _degrees(mut p: RuleProgram, a: Int, axis: Int, kind: Int, back: Bool) raises -> Int:
    """a times (`back`: over) a number of its degree l on `axis`: kind 0 sqrt(2 l + 1); kind 1 l (l + 1), 1 at l = 0; kind 2
    sqrt(2 l + 3)."""
    var dims = List[Int](length=p.rank(a), fill=1)
    dims[axis] = p.dim(a, axis)
    var ones = p.full(dims, Float32(1))
    var counted = p.node(MR_CUMSUM, [ones], [axis, 0, 0], List[Float32](), ShapeN.of(dims))
    var one = p.number(counted, Float32(1))
    var factor: Int
    if kind != 1:
        var twice = p.scale(counted, Float32(2))
        var odd = p.sub(twice, one) if kind == 0 else p.add(twice, one)
        factor = p.sqrt(odd)
    else:
        var degree = p.sub(counted, one)
        var product = p.mul(degree, counted)
        var none = p.number(product, Float32(0))
        var first = p.compare(RULE_EQ, product, none)
        factor = p.add(product, first)
    return p.div(a, factor) if back else p.mul(a, factor)


def _crossed(mut p: RuleProgram, a: Int, fields: Int, first: Int, second: Int) raises -> Int:
    """Of a's two halves of `fields` pairs on axis 0, component `first` of the one and `second` of the other."""
    var one = p.narrow(a, 0, 0, fields)
    var other = p.narrow(a, 0, fields, fields)
    var left = p.narrow(one, 1, first, 1)
    var right = p.narrow(other, 1, second, 1)
    return p.join([left, right], 1)


def _schmidt_vectors(mut p: RuleProgram, other: String, made: Int, a: Int, fields: Int, nlat: Int, nlon: Int, lmax: Int,
                     mmax: Int, last: Float64, inverse: Bool) raises -> Int:
    """The vector transforms' adjoint in "schmidt" (module note), but for the latitudes' weights and the number of the
    norm: `a` is the coefficients' gradient (fields 2, lmax, mmax, 2), or of the synthesis the points' over the weights."""
    if not inverse:
        var given: List[Int] = [fields, 2, lmax, mmax, 2]
        var near = _degrees(p, a, 1, 0, True)
        var far = _degrees(p, a, 1, 2, True)
        var both = p.join([near, far], 0)
        var pairs = p.reshape(both, [2 * fields, 2, lmax, mmax, 2])
        var to_first = _crossed(p, pairs, fields, 0, 1)  # S over sqrt(2 l + 1), T over sqrt(2 l + 3)
        var near_pairs = p.reshape(near, given)
        var far_pairs = p.reshape(far, given)
        var turned = p.join([far_pairs, near_pairs], 0)
        var to_second = _crossed(p, turned, fields, 0, 1)
        var stacked = p.join([to_first, to_second], 0)
        var sums = _sphere_call(p, other, made, stacked, [2 * fields, 2, nlat, nlon])
        var picked = _crossed(p, sums, fields, 0, 1)
        return p.reshape(picked, [2 * fields, nlat, nlon])
    var field = p.reshape(a, [fields, 2, nlat, nlon])
    var along = p.narrow(field, 1, 0, 1)
    var across = p.narrow(field, 1, 1, 1)
    var none = p.number(along, Float32(0))
    var empty = p.mul(along, none)
    var first = p.join([along, empty], 1)
    var second = p.join([empty, across], 1)
    var stacked = p.join([first, second], 0)
    var sums = _sphere_call(p, other, made, stacked, [4 * fields, lmax, mmax, 2])
    var whole = p.ends(sums, 2, Float32(1), Float32(2), Float32(last))
    whole = _degrees(p, whole, 1, 1, False)
    var near = _degrees(p, whole, 1, 0, False)
    var far = _degrees(p, whole, 1, 2, False)
    var near_pairs = p.reshape(near, [2 * fields, 2, lmax, mmax, 2])
    var far_pairs = p.reshape(far, [2 * fields, 2, lmax, mmax, 2])
    var same = _crossed(p, near_pairs, fields, 0, 1)  # S of the first field, T of the second
    var turned = _crossed(p, far_pairs, fields, 1, 0)  # T of the first, S of the second
    var swapped = p.flip(turned, [1])
    var total = p.add(same, swapped)
    return p.reshape(total, [2 * fields, lmax, mmax, 2])


def sphere_rule(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The programs of a transform's call (grids and coefficients: more axes than a matrix, and complex numbers as pairs); False:
    none for these arguments."""
    var x = call.array("X")
    if x < 0 or call.array("@state") < 0 or call.output != 0 or call.in_ids[x]:
        return False
    if call.named("@fit"):  # (made with settings that are tensors: the refusal names them)
        return member_setting_refuse(call, r)
    var name = String(call.name[byte=:call.name.find(".")])
    var inverse = name.startswith("Inverse")
    var vector = name.endswith("VectorSHT")
    var norm = call.text("norm", String("ortho"))
    var crossed = vector and norm == "schmidt"
    var grid = call.out_shape if inverse else call.in_shapes[x]
    var waves = call.in_shapes[x] if inverse else call.out_shape
    var least = 3 if vector else 2
    if len(call.in_shapes) != 2 or grid.ndim < least or waves.ndim < least + 1 or waves.d[waves.ndim - 1] != 2:
        return False
    var nlat = grid.d[grid.ndim - 2]
    var nlon = grid.d[grid.ndim - 1]
    var lmax = waves.d[waves.ndim - 3]
    var mmax = waves.d[waves.ndim - 2]
    var planes = 2 if vector else 1
    var fields = grid.count() // (planes * nlat * nlon)
    if fields < 1 or fields * planes * lmax * mmax * 2 != waves.count():
        return False
    var g = r.gradient()
    ref p = r.backward
    var weights = _ring_weights(p, call, nlat, nlon)
    var last = 1.0 if 2 * (mmax - 1) == nlon else (2.0 if inverse else 0.5)
    var other = String("Real") if inverse else String("InverseReal")
    other += "VectorSHT" if vector else "SHT"
    var made = _sphere_new(p, other, call, nlat, nlon, lmax, mmax)
    var coefficients: List[Int] = [fields * planes, lmax, mmax, 2]
    var points: List[Int] = [fields * planes, nlat, nlon]
    var given = coefficients.copy()
    if vector:
        given = [fields, 2, lmax, mmax, 2]
    var laid = points.copy()
    if vector:
        laid = [fields, 2, nlat, nlon]
    var root = dsqrt64(2.0 * _TWO_PI)  # "four-pi" and "schmidt": the analysis is this times "ortho", the synthesis over it
    var back: Int
    if inverse:
        var values = p.reshape(g, points)
        var over = p.div(values, weights)
        if crossed:
            back = _schmidt_vectors(p, other, made, over, fields, nlat, nlon, lmax, mmax, last, True)
        else:
            var whole = p.reshape(over, laid)
            var sums = _sphere_call(p, other, made, whole, coefficients)
            back = p.ends(sums, 2, Float32(1), Float32(2), Float32(last))
            if vector:
                back = _degrees(p, back, 1, 1, False)
            if norm == "schmidt":
                back = _degrees(p, back, 1, 0, False)
        if norm != "ortho":
            back = p.scale(back, Float32(1.0 / root))
    else:
        var waves_g = p.reshape(g, coefficients)
        var halved = p.ends(waves_g, 2, Float32(1), Float32(0.5), Float32(last))
        if vector:
            halved = _degrees(p, halved, 1, 1, True)
        if norm == "schmidt" and not vector:
            halved = _degrees(p, halved, 1, 0, True)
        if norm != "ortho":
            halved = p.scale(halved, Float32(root))
        var sums: Int
        if crossed:
            sums = _schmidt_vectors(p, other, made, halved, fields, nlat, nlon, lmax, mmax, last, False)
        else:
            var whole = p.reshape(halved, given)
            sums = _sphere_call(p, other, made, whole, points)
        back = p.mul(sums, weights)
    var dims = r.forward.shapes[x].dims()
    var shaped = r.backward.reshape(back, dims)
    r.give(x, shaped)
    return True
