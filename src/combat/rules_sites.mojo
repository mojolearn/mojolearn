# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ComBat.transform AS ITS OWN FORMULA (lane w1106e, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part (f); beside the class since
lane w1110e, answered by survival/rule_rows_hazards.mojo), in X for a state fitted on detached tensors and without continuous
covariates: a feature over its site's scale, (x - m) / sqrt(delta) + a constant; a row of the reference site as it is. The site and the
categorical columns are names: constant.

CARE: once per node, set of shapes and of parameters. A recorded call pays the reads of the attributes `sites_reads` lists. State:
none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ
from autograd.function_rule_state import RuleStatement


def _labels(call: RuleCall, name: String) raises -> List[Int]:
    """The columns a list parameter names; none where it is not given."""
    if call.at(name) < 0:
        return List[Int]()
    return call.whole_list(name)


def sites_reads(call: RuleCall, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
    """What the statement reads of the state, and the extents; False: no rule for these arguments."""
    var x = call.array("X")
    if x < 0 or call.in_shapes[x].ndim != 2 or call.out_shape.ndim != 2:
        return False
    var sites = call.whole("#batches_", 0)
    if sites < 1 or len(_labels(call, "continuous_cols")) > 0:
        return False
    names.append(String("batches_"))
    dims.append([1, sites])
    names.append(String("delta_star_"))
    dims.append([sites, call.out_shape.d[1]])
    return True


def sites_state(call: RuleCall, mut s: RuleStatement, x: Int) raises -> Int:
    """The method's formula, -1 where these arguments have none here."""
    var n = s.p.dim(x, 0)
    var width = s.p.dim(x, 1)
    var c = call.out_shape.d[1]
    var site = call.whole("batch_col", 0)
    var names = _labels(call, "categorical_cols")
    names.append(site)
    var named = List[Bool](length=width, fill=False)
    for k in range(len(names)):  # small-loop(the columns that are names)
        var at = names[k] if names[k] >= 0 else names[k] + width
        if at < 0 or at >= width:
            return -1
        named[at] = True
    site = site if site >= 0 else site + width
    var parts = List[Int]()  # the features, in the table's order: a slice for each run of them
    var start = 0
    while start < width:  # small-loop(the runs of columns between two that are names)
        if named[start]:
            start += 1
            continue
        var end = start
        while end < width and not named[end]:  # small-loop(the table's columns)
            end += 1
        parts.append(s.p.narrow(x, 1, start, end - start))
        start = end
    if len(parts) == 0:
        return -1
    var features = s.p.join(parts, 1)
    if s.p.dim(features, 1) != c or call.out_shape.d[0] != n:
        return -1
    var label = s.hold(s.p.narrow(x, 1, site, 1))
    var mine = s.p.compare(RULE_EQ, label, s.others[0])  # (n, sites)
    var scale = s.p.reciprocal(s.p.sqrt(s.p.matmul(mine, s.others[1])))
    if call.at("ref_batch") >= 0:
        var kept = s.p.compare(RULE_EQ, label, s.p.reshape(s.constant(call.real("ref_batch", 0.0)), [1, 1]))
        scale = s.p.pick(kept, s.p.full([n, c], Float32(1)), scale)
    return s.p.mul(features, s.hold(scale))
