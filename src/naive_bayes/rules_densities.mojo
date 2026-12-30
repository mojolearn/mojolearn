# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GAUSSIAN DENSITIES OF CLASSES AND MIXTURES (lane w887, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md part (f); beside naive
Bayes and the discriminants since lane w1110e, answered by naive_bayes/rule_rows_densities.mojo): the gradient in X of the log
densities of k Gaussians, or of their softmax, or of the log of their sum: with dZ the gradient of the log densities,
dX = sum_k dZ_k (m_k - x) P_k. GaussianNB's, QuadraticDiscriminantAnalysis' and the Gaussian mixtures'.

CARE: built once per binding; nothing here runs per call but the attribute reads, when a recorded call of the method runs. State:
none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall, RULE_GT, RULE_NE
from autograd.member_rule_kit import member_class_pull, member_items, member_keep, member_kept, member_method


def densities_rule(call: RuleCall, mut r: RuleBuild, x: Int, state: Int, link: String, n: Int, d: Int, c: Int) raises -> Bool:
    """The link is "<family> <what the answer is>": the log densities (joint), their softmax or its logarithm, two classes'
    difference (pair) or the logarithm of their sum (sum)."""
    var cut = link.find(" ")
    var family = String(link[byte=:cut])
    var answer = String(link[byte=cut + 1:])
    var means = String("theta_") if family == "naive" else String("means_")
    var k = call.whole("#" + means, 0)
    if k < 1:
        return False
    if answer == "pair" and call.out_shape.ndim == 2:
        answer = String("joint")
    if answer == "pair" and k != 2:
        return False
    if (answer == "joint" or answer == "softmax" or answer == "log_softmax") and c != k:
        return False
    var centres = member_keep(r, call, state, means, [k, d])
    var shape = call.text("covariance_type", String("full"))
    var precisions = List[Int]()
    var spreads = List[Int]()
    if family == "naive":
        precisions.append(member_keep(r, call, state, String("var_"), [k, d]))
    elif family == "mixture":
        var dims: List[Int] = [k, d, d]
        if shape == "tied":
            dims = [d, d]
        elif shape == "diag":
            dims = [k, d]
        elif shape == "spherical":
            dims = [k, 1]
        precisions.append(member_keep(r, call, state, String("precisions_"), dims))
    else:
        # a class's precision is R diag(1 / s) R^T
        var squares = List[List[Int]]()
        var lines = List[List[Int]]()
        for _ in range(k):  # small-loop(the classes)
            squares.append([d, d])
            lines.append([1, d])
        var turns = member_items(r.forward, call, state, String("rotations_"), squares)
        var sizes = member_items(r.forward, call, state, String("scalings_"), lines)
        for j in range(k):  # small-loop(the classes)
            precisions.append(member_kept(r, turns[j]))
            spreads.append(member_kept(r, sizes[j]))
    var shares = -1
    if answer == "sum":
        var of = member_method(r.forward, call, state, x, String("predict_proba"), [n, k])
        shares = member_kept(r, of)
    var y = -1
    if answer == "softmax" or answer == "log_softmax":
        y = r.keep_answer()
    var given = r.keep_input(x)
    var g = r.gradient()
    ref p = r.backward
    var dz = g
    if answer == "sum":
        var column = p.reshape(g, [n, 1])
        dz = p.mul(shares, column)
    elif answer == "pair":
        var column = p.reshape(g, [n, 1])
        var less = p.scale(column, Float32(-1))
        dz = p.join([less, column], 1)
    elif y >= 0:
        dz = member_class_pull(p, g, y, answer == "log_softmax")
    var back: Int
    if family == "discriminant":
        back = -1
        for j in range(k):  # small-loop(the classes)
            var centre = p.narrow(centres, 0, j, 1)
            var apart = p.sub(centre, given)
            var turned = p.matmul(apart, precisions[j])
            var over = p.div(turned, spreads[j])
            var back_turn = p.transpose(precisions[j])
            var pulled = p.matmul(over, back_turn)
            var weight = p.narrow(dz, 1, j, 1)
            var part = p.mul(pulled, weight)
            back = part if back < 0 else p.add(back, part)
    elif family == "mixture" and shape == "full":
        var stacked = p.reshape(centres, [k, 1, d])
        var points = p.reshape(given, [1, n, d])
        var apart = p.sub(stacked, points)
        var pulled = p.matmul(apart, precisions[0])
        var turned = p.transpose(dz)
        var weight = p.reshape(turned, [k, n, 1])
        var parts = p.mul(pulled, weight)
        var total = p.sum(parts, [0])
        back = p.reshape(total, [n, d])
    elif family == "mixture" and shape == "tied":
        var towards = p.matmul(dz, centres)
        var total = p.sum(dz, [1])
        var away = p.mul(given, total)
        var apart = p.sub(towards, away)
        back = p.matmul(apart, precisions[0])
    else:  # a precision a column (or one for all of them) of each class
        var precision = precisions[0]
        if family == "naive":
            precision = p.reciprocal(precision)
        var scaled = p.mul(centres, precision)
        var towards = p.matmul(dz, scaled)
        var weights = p.matmul(dz, precision)
        var away = p.mul(given, weights)
        back = p.sub(towards, away)
        if family == "naive" and y >= 0:
            # a column whose mean and variance are one number in every class (constant in the fitted data) is left out of
            # every class's sum (naive_bayes/nb.mojo `gnb_jll_unit`): its slope is 0, where the rounding of sum_k dz_k,
            # which is 0, would be multiplied by the reciprocal of a variance near 1e-9
            var first_centre = p.narrow(centres, 0, 0, 1)
            var first_precision = p.narrow(precision, 0, 0, 1)
            var other_centre = p.compare(RULE_NE, centres, first_centre)
            var other_precision = p.compare(RULE_NE, precision, first_precision)
            var differs = p.add(other_centre, other_precision)
            var most = p.largest(differs, [0])
            var none = p.number(most, Float32(0))
            var told = p.compare(RULE_GT, most, none)
            back = p.mul(back, told)
    r.give(x, back)
    return True
