# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""MixedLM.predict AS ITS OWN FORMULA (lane w1106, 2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md part (f); beside the model since lane
w1110e, answered by covariance/rule_rows_estimators.mojo): exog b + offset + log(exposure), a statement of the form `stated`
(autograd/member_family.mojo THE STATEMENTS) for a state fitted on detached tensors.

CARE: once per node, set of shapes and of parameters. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_state import RuleStatement


def mean_reads(call: RuleCall, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
    """What the statement reads of the state, and the extents; False: no rule for these arguments."""
    var x = call.array("exog")
    if x < 0:
        return True  # (the model's own rows: constant, and the offset and the exposure move)
    if call.in_shapes[x].ndim != 2:
        return False
    names.append(String("fe_params"))
    dims.append([call.in_shapes[x].d[1]])
    return True


def mean_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The method's formula, -1 where these arguments have none here."""
    var n = call.out_shape.count()
    var made = s.p.full([n], Float32(0))
    var x = s.arg(String("exog"))
    if x >= 0:
        if s.p.dim(x, 0) != n:
            return -1
        var slopes = s.p.reshape(s.others[0], [s.p.dim(x, 1), 1])
        made = s.p.add(made, s.p.line(s.p.matmul(x, slopes)))
    var offset = s.arg(String("offset"))
    if offset >= 0:
        made = s.p.add(made, s.p.line(offset))
    var exposure = s.arg(String("exposure"))
    if exposure >= 0:
        made = s.p.add(made, s.log(s.p.line(exposure)))
    return made
