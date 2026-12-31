# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""IterativeImputer.transform IN X (lane w1268), answered by ensemble/rule_rows_selectors.mojo (the form `imputed`). A fitted imputer applies
the same steps, in one order, to every row: fill, then each missing value by its feature's regression on the others. Of a linear
regression every step is affine, so a row's answer is an affine map of the values it has, one map for each pattern of missing values, and
its derivative is the imputer's own answers at steps along the columns: for each column j,

  D_j = (transform(X + s_j e_j) - transform(X)) / s_j        (n, answers), s_j the column's greatest size

in one call of the imputer over n rows a column; the gradient in X_ij is the sum over the answers of D_j times G. A missing value stays
missing under a step: its gradient is 0.

REFUSED in words: sample_posterior, which draws; a number that stands for a missing value; and a map that is not affine at the row (an
estimator that is no linear regression, a value that min_value or max_value holds), told by a second step twice as long.

CARE: once per recorded call one transform of n d rows, and one more of them before a backward. At most 67,108,864 numbers. State: none.
Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall, RuleProgram, RULE_EQ, RULE_GT
from autograd.member_rule_kit import member_kept, member_method

comptime _MOST_VALUES = 67108864


def imputer_words(name: String) -> String:
    """What the refusal of a method of the class adds, "" for another class. Error path only."""
    if not name.startswith("IterativeImputer."):
        return String("")
    return String(". Its rule serves transform in X, for a state fitted on detached tensors, NaN for the missing values and "
                  + "sample_posterior=False")


def _rises(mut p: RuleProgram, call: RuleCall, x: Int, state: Int, answer: Int, n: Int, d: Int, c: Int, length: Float32,
           mut steps: Int) raises -> Int:
    """(d, n, c): the answers at `length` steps along each column less those at X; `steps` (d, 1, 1): the length of one."""
    var there = p.compare(RULE_EQ, x, x)
    var known = p.pick(there, x, p.full([1, 1], Float32(0)))
    var size = p.largest(p.abs(known), [0])  # (1, d)
    var step = p.add(size, p.compare(RULE_EQ, size, p.full([1, 1], Float32(0))))
    steps = p.reshape(step, [d, 1, 1])
    var along = p.reshape(p.mul(p.pattern(d, 0), p.scale(step, length)), [d, 1, d])
    var rows = p.reshape(p.add(p.reshape(x, [1, n, d]), along), [d * n, d])
    var moved = p.reshape(member_method(p, call, state, rows, String("transform"), [d * n, c]), [d, n, c])
    return p.sub(moved, p.reshape(answer, [1, n, c]))


def imputer_rule(call: RuleCall, mut r: RuleBuild, x: Int, state: Int, n: Int, d: Int, c: Int) raises -> Bool:
    """The programs of transform; False: none for this state or these extents."""
    var marker = call.at("missing_values")
    if marker >= 0 and call.values[marker].number == call.values[marker].number:
        return False  # (a number: a step would make it a value)
    if call.truth("sample_posterior", False) or n * d * max(c, d) > _MOST_VALUES:
        return False
    var steps = -1
    var answer = r.n
    var rise = _rises(r.forward, call, x, state, answer, n, d, c, Float32(1), steps)
    var slopes = r.forward.div(rise, steps)
    var held = member_kept(r, slopes)
    var g = r.gradient()
    var each = r.backward.mul(held, r.backward.reshape(g, [1, n, c]))
    var pulled = r.backward.reshape(r.backward.sum(each, [2]), [d, n])
    r.give(x, r.backward.transpose(pulled))
    # the guard: two steps move the answers twice as far as one
    var one = _rises(r.guard, call, x, state, answer, n, d, c, Float32(1), steps)
    var two = _rises(r.guard, call, x, state, answer, n, d, c, Float32(2), steps)
    var bent = r.guard.abs(r.guard.sub(two, r.guard.scale(one, Float32(2))))
    var allowed = r.guard.add(r.guard.abs(r.guard.reshape(answer, [1, n, c])), r.guard.abs(one))
    var floor = r.guard.add(r.guard.scale(allowed, Float32(0.001)), r.guard.full([1, 1, 1], Float32(1.0e-6)))
    var flag = r.guard.worst(r.guard.compare(RULE_GT, bent, floor))
    r.refuse_if(flag, String("the imputer's answer is no affine map of the values a row has: its estimator is no linear regression, or a ")
                + "bound of min_value or max_value holds a value")
    return True
