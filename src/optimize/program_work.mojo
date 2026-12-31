# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WORK OF ONE EVALUATION OF A SAVED PROGRAM, for a host loop's task count, once: a leaf over the plan's words. Out of
sde/sde_entry.mojo (body unchanged) when the differential-algebraic solver (dae/dae_entry.mojo) became its second user;
the delay equations (dde/dde_entry.mojo) are the third. Once per program and call; no state."""
from usermodel.arith import word_int
from usermodel.lower import um_plan_header
from usermodel.words import UH_INST, UH_NINST, UI_C, UI_K, UI_R, UI_WORDS


def program_work(plan: List[Float32]) -> Int:
    """The scalar operations of one evaluation of a program: about eight for each value an instruction makes, and as many for each
    term of a sum or of a matrix product's (UI_K of them a value)."""
    var at = um_plan_header(plan, UH_INST)
    var terms = 0
    for s in range(um_plan_header(plan, UH_NINST)):  # the program's instructions (admission, once per call)
        var w = at + s * UI_WORDS
        terms += word_int(plan[w + UI_R]) * word_int(plan[w + UI_C]) * max(word_int(plan[w + UI_K]), 1)
    return 8 * terms
