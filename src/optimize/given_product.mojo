# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""minimize's hessp (lane w1354): the product of the Hessian with a vector by a program of the caller's, q(x, p, args) of n values, for Newton-CG,
trust-ncg, trust-krylov and trust-constr, SciPy's four methods that take one. Without it those methods sweep the objective's own program
(usermodel/eval.mojo `um_hessian_product`).

THE PLACE OF THE PROGRAM. Its plan, args bound, stands behind the objective's among that plan's constants, and the last constant says where
(`plan_with_product`): what carries the objective to a kernel carries both, and no instruction of the objective names those words.

`given_product` is asked by the finite differences' instances alone (optimize/difference_body.mojo `hessian_along`, the scheme DIFF_GIVEN), so a solve with
the exact products compiles and tests nothing more. No state."""
from optimize.linalg_body import PF
from usermodel.arith import int_word, word_int
from usermodel.eval import um_forward, um_header, um_load_three, um_plan_words, um_ref
from usermodel.lower import um_plan_header
from usermodel.words import UH_CONST, UH_NCONST, UH_OUT


def plan_with_product(plan: List[Float32], product: List[Float32]) raises -> List[Float32]:
    """The objective's plan with `product` behind it (module note). Once a call."""
    var at = len(plan)
    if at != um_plan_header(plan, UH_CONST) + um_plan_header(plan, UH_NCONST):
        raise Error("RuntimeError: mojolearn.optimize.minimize: the objective's plan does not hold all its words")
    var both = plan.copy()
    both.extend(product.copy())
    both.append(int_word(at))
    both[UH_NCONST] = int_word(um_plan_header(plan, UH_NCONST) + len(product) + 1)
    return both^


@always_inline
def given_product(A: PF, x: PF, v: PF, n: Int, hv: PF, work: PF):
    """hv = q(x, v), `A` the two plans; `work`: the words of one evaluation of q."""
    var plan = A.unsafe_offset(word_int(A[unsafe_offset=um_plan_words(A) - 1]))
    um_load_three(plan, work, x, n, v, n, v)
    um_forward(plan, work)
    var found = um_ref(plan, work, um_header(plan, UH_OUT))
    for j in range(n):  # small-loop(over the variables)
        hv[unsafe_offset=j] = found[unsafe_offset=j]
