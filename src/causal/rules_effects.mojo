# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""CAUSAL EFFECTS OF LINEAR MODELS (lanes w1106 and w1106g; docs/plans/SCIENTIFIC_COMPOSITION.md part (f); beside the learners since lane
w1110e, answered by covariance/rule_rows_estimators.mojo): DRLearner, SLearner, TLearner, XLearner .effect, .predict, .ate, statements
of the form `stated` (autograd/member_family.mojo THE STATEMENTS), each in X for a state fitted on detached tensors:

  x b; 0 (a linear S-learner's effect is one number for every row); x (b1 - b0); g t0 + (1 - g) t1, g the propensity; of several
  treatments T1's less T0's, found among the values categories_ shows

Models that are not linear show no coefficients: those calls are taken apart (autograd/member_compose.mojo).

CARE: once per node, set of shapes and of parameters. A recorded call pays the reads of the attributes `effects_reads` lists. State:
none. Unsafe memory operations: none."""
from core.member_schema_types import SCHEMA_VALUE_NONE
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_state import RuleStatement


def effects_reads(call: RuleCall, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
    """What the statement reads of the state, and the extents; False: no rule for these arguments."""
    var x = call.array("X")
    var arms = call.whole("#categories_", 0)
    if x < 0 or call.in_shapes[x].ndim != 2 or arms < 2:
        return False
    var d = call.in_shapes[x].d[1]
    names.append(String("categories_"))
    dims.append([1, arms])
    if call.name.startswith("DRLearner."):
        # (of two treatments coef_ is one row, shown as a vector)
        var featurizer = call.at("featurizer")
        if featurizer >= 0 and call.values[featurizer].kind != SCHEMA_VALUE_NONE:
            return False
        if call.whole("#coef_", 0) != (d if arms == 2 else arms - 1):
            return False
        names.append(String("coef_"))
        dims.append([arms - 1, d])
        return True
    var rows = call.whole("#models_coef_", 0)
    if call.name.startswith("SLearner."):
        return rows == 1
    if rows != (arms if call.name.startswith("TLearner.") else 5 * (arms - 1)):
        return False
    names.append(String("models_coef_"))
    dims.append([rows, d + 1])
    return True


def _contrast_of(call: RuleCall, mut s: RuleStatement, categories: Int) raises -> Int:
    """(1, arms): 1 at the treatment T1 is, -1 at the one T0 is, their sum where they are one; .predict: the second over the first."""
    var arms = s.p.dim(categories, 1)
    if call.name.endswith(".predict"):
        var first = s.p.pad(s.p.full([1, 1], Float32(-1)), 1, 0, arms - 1)
        return s.p.add(first, s.p.pad(s.p.full([1, 1], Float32(1)), 1, 1, arms - 2))
    return s.formula(String("eq(c,b)-eq(c,a)"), [String("c"), String("a"), String("b")],
                     [categories, s.constant(call.real("T0", 0.0)), s.constant(call.real("T1", 1.0))])


def effects_state(call: RuleCall, mut s: RuleStatement, x: Int) raises -> Int:
    """The method's formula."""
    var d = s.p.dim(x, 1)
    var made: Int
    if call.name.startswith("SLearner."):
        # (the treatment's coefficient, whatever the row: the slope in X is 0, and said)
        made = s.p.scale(s.p.sum(x, [1]), Float32(0))
    else:
        var arms = s.p.dim(s.others[0], 1)
        var n = s.p.dim(x, 0)
        var signs = _contrast_of(call, s, s.others[0])  # (1, arms): 1 at T1, -1 at T0
        var models = s.others[1]
        if call.name.startswith("DRLearner."):
            # a treatment's effect over the control: x b, one row of coef_ each
            var each = s.p.matmul(x, s.p.transpose(models))
            made = s.p.sum(s.p.mul(each, s.p.narrow(signs, 1, 1, arms - 1)), [1])
        else:
            var ones = s.p.full([n, 1], Float32(1))
            var wide = s.p.join([x, ones], 1)
            var each = s.p.matmul(wide, s.p.transpose(models))  # (n, the models): their linear answers
            if call.name.startswith("TLearner."):
                made = s.p.sum(s.p.mul(each, signs), [1])
            else:
                # five models for each treatment but the control: g t0 + (1 - g) t1 of the last three
                var table = s.p.reshape(each, [n, arms - 1, 5])
                var blended = s.formula(String("P=sigmoid(g); P*a+(1-P)*b"), [String("a"), String("b"), String("g")],
                                        [s.p.narrow(table, 2, 2, 1), s.p.narrow(table, 2, 3, 1), s.p.narrow(table, 2, 4, 1)])
                made = s.p.sum(s.p.mul(s.p.reshape(blended, [n, arms - 1]), s.p.narrow(signs, 1, 1, arms - 1)), [1])
    if call.name.endswith(".ate"):
        return s.mean(made, [0])
    return made
