# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE WORDS OF FunctionTransformer's ELEMENTWISE SPECIAL FUNCTIONS (lane w767, 2026-12-23): which public codes of the table
`mojolearn.special.elementwise.v1` (core/special_elem_eval.mojo) are functions of one argument and one real result, and the
first op word of their stage kind. Admission and the program's assembly (x_prep/sc_prep.mojo `ft_code_known`,
x_prep/prep_scprep_run.mojo `_func_unit`) read these two facts alone. They took them from x_prep/func_special.mojo and
x_prep/stats_tests.mojo, so every library that assembles a prep program, or reads one of sc_prep's words, compiled the
special functions' formulas and the statistics' units, some fifteen thousand lines, and ran none of them: a program runs in
the unit that holds the runners (x_prep/device.mojo, x_prep/host/program.mojo).

HELD EQUAL to the table and to the stage ranges at compile time by each runner (x_prep/stage_split.mojo
`check_stage_kinds`): a code or a range that moves stops the build there, in words. A leaf: no imports, no state."""

#: the first op word of the kind: x_prep/stats_tests.mojo SE_BASE (the words behind the maximum-likelihood fits'):
#: SM_BASE 430 + SM_N 38 + SK_N (41 + ST_DIST_COUNT 130: the 116 laws of lane w803, 11 of lane w808's, 3 further discrete) +
#: SF_N (15 + SFM_COUNT 9). 649 with lane w805's 116 distributions; 663 since the merge with lane w810 (lane w815)
comptime SE_FIRST_WORD = 663


def se_code_known(code: Int) -> Bool:
    """x_prep/func_special.mojo `se_served`, by number. Not the codes of two or three arguments (beta .. factorialk 5 - 12,
    voigt_profile 19, kl_div, huber and pseudo_huber 21 - 23, powm1 28, radian 35, agm 36, expn 38, jv, yv, iv and kn
    42 - 45, ive 53, kv 59, kve 60), of two results (fresnel 20, shichi 39, sici 40) or of a complex one (wofz 18). Host
    side, a few compares once per construction."""
    if code < 1 or code > 62:
        return False
    return not ((code >= 5 and code <= 12) or (code >= 18 and code <= 23) or code == 28 or code == 35 or code == 36
                or (code >= 38 and code <= 40) or (code >= 42 and code <= 45) or code == 53 or code == 59 or code == 60)
