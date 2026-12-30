# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE QUADRATURE (lane w1110b, 2026-12-30; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE
INTERFACE): `rule_rows_integrate(operation, ask, made)`. No integral of the table mojolearn.integrate.functions.v1 has a rule;
this says why, where a refusal can say what to do instead (audit w1100b). The initial value problems are
optimize/rule_rows_ivp.mojo's, the integrals of samples signal/rule_rows_integrals.mojo's, and the rule of
interpolate.ppoly, which this table answers too, interpolate/rule_rows_interpolate.mojo's.

WHICH UNIT COMPILES IT: `integrate`; the single library calls it from autograd/rule_rows.mojo. It imports the door alone, so
the unit compiles no rule and none of the kit.

CARE: RULE_OP_WORDS is asked on a refusal's path only. State: none. Unsafe memory operations: none."""
from autograd.rule_door import RuleAsk, RuleMade, RULE_OP_WORDS


def rule_rows_integrate(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the quadrature's rows to one question of the rule door (module note): words alone, so always False."""
    if operation == RULE_OP_WORDS and ask.name == "integrate.solve_bvp":
        made.text += ". A converged solution does not depend on the guesses y and p, and its two programs take no numbers "
        made.text += "of the call: there is nothing here it moves with but the mesh's ends and S, which have no rule. To "
        made.text += "differentiate a boundary value problem in a parameter, write its shooting condition over "
        made.text += "integrate.solve_ivp and solve it with optimize.root"
    return False
