# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""FunctionTransformer's SPECIAL FUNCTIONS' STAGES, BY OP WORD (audit w760; a file of its own by lane w962, 2026-12-27:
x_prep/units_rows.mojo's note): the words [SE_BASE, SU_BASE) of core/prep_stage_words.mojo, one a public code of
core/special_elem_eval.mojo's table. No stage here evaluates a law. For the host's stages (x_prep/host/stages_functions.mojo) and
the device's kernels (x_prep/launch_functions.mojo).

No state, no launch."""
from core.prep_stage_words import SE_BASE, SE_WORDS
from x_prep.common import FP, IP
from x_prep.func_special import SE_N, se_func_unit, se_served
from x_prep.func_special_words import SE_FIRST_WORD, se_code_known


def _function_words_agree() -> Bool:
    """x_prep/func_special_words.mojo names the functions x_prep/func_special.mojo serves (`se_served`)."""
    for c in range(SE_WORDS + 1):  # small-loop(the table's public codes)
        if se_code_known(c) != se_served(c):
            return False
    return True


@always_inline
def check_function_words():
    """core/prep_stage_words.mojo's numbers and x_prep/func_special_words.mojo's are this family's own (no code at run time)."""
    comptime assert SE_N == SE_WORDS, (
        "x_prep: set SE_WORDS of core/prep_stage_words.mojo to x_prep/func_special.mojo SE_N")
    comptime assert SE_FIRST_WORD == SE_BASE, (
        "x_prep: the special functions' op words moved: set SE_FIRST_WORD of x_prep/func_special_words.mojo to SE_BASE")
    comptime assert _function_words_agree(), (
        "x_prep: x_prep/func_special_words.mojo se_code_known names other functions than x_prep/func_special.mojo serves")


def function_stage_served(op: Int) -> Bool:
    """(compile time) Op word `op` is a stage of this family."""
    return op >= SE_BASE and op < SE_BASE + SE_WORDS and se_served(op - SE_BASE)


@always_inline
def run_functions_unit[OP: Int](t: Int, f: FP, q: IP):
    """The unit of op word OP (a word of another family, or a code that is no function of one argument: nothing)."""
    check_function_words()
    comptime if function_stage_served(OP):
        se_func_unit[OP - SE_BASE](t, f, q)
