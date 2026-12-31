# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NORM OF A LIST OF GRADIENTS (lane w1249, 2026-12-31; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4), answered by
training/rule_rows_training.mojo: clip_grad_norm_'s answer, the norm of all the arrays' values together before they are scaled,
N = (sum |g|^p)^(1/p), or the greatest |g|; dN = sign(g) (|g| / N)^(p - 1). A penalty on a gradient's length reads it.

REFUSED in words: a norm of 0, where it has no derivative (p = 1 aside); arrays the call has scaled in their place already, which the
formula finds by not giving the answer again.

CARE: once per node and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ
from autograd.function_rule_state import RuleStatement, stated_checked

comptime NORMS_RULE = 22345


def norms_find(name: String) -> Int:
    return NORMS_RULE if name == "clip_grad_norm_" else -1


def norms_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if norms_find(name) < 0:
        return String("")
    return String(". Its rule serves grads, the norm it answers; the arrays it scales in their place are no output")


def norms_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The norm, -1 where these arguments have none here."""
    var given = s.items(String("grads"))
    if call.complex or call.output != 0 or len(given) < 1:
        return -1
    var lines = List[Int]()
    for k in range(len(given)):  # small-loop(the arrays of the list)
        lines.append(s.p.line(given[k]))
    var size = s.p.abs(s.p.join(lines, 0))
    var p = call.real("norm_type", 2.0)
    var made: Int
    if p - p != p - p:  # (infinity)
        made = s.p.largest(size, [0])
    elif p == 1.0:
        made = s.p.sum(size, [0])
    elif p == 2.0:
        made = s.p.sqrt(s.p.sum(s.p.mul(size, size), [0]))
    elif p > 1.0:
        made = s.p.power(s.p.sum(s.p.power(size, Float32(p)), [0]), Float32(1.0 / p))
    else:
        return -1
    if p != 1.0:
        s.refuse(s.p.compare(RULE_EQ, made, s.p.full([1], Float32(0))), String("the norm is 0, where it has no derivative"))
    stated_checked(s, made, s.answer)
    return made
