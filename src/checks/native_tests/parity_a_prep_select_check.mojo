# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RFE's counts and mutual information's discrete_features refusals, the parts of the old door tests no current check
covers (audit parity-tests E, chunk 4, 2026-12-09; from e8b04101e1^ bindings/mojolearn/tests/
test_native_prep_select_door.py `test_rfe_matches_former` (n_features_to_select=0.4, step=0.25, and the defaults) and
`test_mutual_info_refusals`). Exact oracles, no fixture: scikit-learn's definitions.

    rfe counts       x_prep/prep_select_run.mojo `rfe_select_count` / `rfe_step_count` on 8 features (scikit-learn's
                     RFE.fit: n_features_to_select None -> n // 2, a float in (0, 1) -> int(n * value), at least 1;
                     step a float in (0, 1) -> int(max(1, step * n)), else int(step); step <= 0 refused):
                     None 4, 0.4 -> 3, 0.05 -> 1, 3 -> 3; step 0.25 -> 2, 0.1 -> 1, 2 -> 2, 0 refused
                     "ValueError: mojolearn: step must be > 0"
    mi masks         `mi_mask_of_bools` / `mi_mask_of_indices` on 8 features: a 3-entry mask refused "ValueError: mojolearn:
                     discrete_features mask has 3 entries; X has 8 features"; index 8 refused "IndexError: mojolearn:
                     discrete_features index 8 is out of bounds for 8 features"; [-1] marks column 7 only; [0, 3]
                     marks columns 0 and 3 only; an 8-entry mask is kept as given

Every case is an independent unit across the host cores (`check_cases`).
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from x_prep.prep_select_run import mi_mask_of_bools, mi_mask_of_indices
# lane seams: moved unchanged from x_prep/prep_select_run.mojo
from core.rfe_source import rfe_select_count, rfe_step_count, RFE_SELECT_HALF, RFE_SELECT_FRACTION, RFE_SELECT_COUNT

comptime D = 8


def rfe_count_case(unit: Int) raises:
    # (kind, fraction, count, expected)
    var kinds: List[Int] = [RFE_SELECT_HALF, RFE_SELECT_FRACTION, RFE_SELECT_FRACTION, RFE_SELECT_COUNT]
    var fractions: List[Float64] = [0.0, 0.4, 0.05, 0.0]
    var counts: List[Int] = [0, 0, 0, 3]
    var wants: List[Int] = [4, 3, 1, 3]
    var got = rfe_select_count(D, kinds[unit], fractions[unit], counts[unit])
    require(got == wants[unit], "rfe_select_count case " + String(unit) + ": " + String(got) + " expected "
        + String(wants[unit]))


def rfe_step_case(unit: Int) raises:
    var label = String("rfe_step_count case ") + String(unit)
    if unit == 3:
        var raised = String("")
        try:
            _ = rfe_step_count(D, False, 0.0, 0)
        except problem:
            raised = String(problem)
        require(raised == "ValueError: mojolearn: step must be > 0", label + ": raised '" + raised + "'")
        return
    var fraction: List[Bool] = [True, True, False]
    var values: List[Float64] = [0.25, 0.1, 0.0]
    var counts: List[Int] = [0, 0, 2]
    var wants: List[Int] = [2, 1, 2]
    var got = rfe_step_count(D, fraction[unit], values[unit], counts[unit])
    require(got == wants[unit], label + ": " + String(got) + " expected " + String(wants[unit]))


def _marks(mask: List[Bool], want: List[Int], label: String) raises:
    require(len(mask) == D, label + ": " + String(len(mask)) + " entries")
    for j in range(D):  # small-loop(oracle: one mask)
        var marked = False
        for k in range(len(want)):  # small-loop(oracle: the expected columns)
            if want[k] == j:
                marked = True
        require(mask[j] == marked, label + ": column " + String(j) + " marked " + String(mask[j]))


def mi_mask_case(unit: Int) raises:
    var label = String("discrete_features case ") + String(unit)
    if unit == 0:
        var raised = String("")
        try:
            var three: List[Bool] = [True, False, True]
            _ = mi_mask_of_bools(three, D)
        except problem:
            raised = String(problem)
        require(raised == "ValueError: mojolearn: discrete_features mask has 3 entries; X has 8 features",
            label + ": raised '" + raised + "'")
    elif unit == 1:
        var raised = String("")
        try:
            var eight: List[Int] = [8]
            _ = mi_mask_of_indices(eight, D)
        except problem:
            raised = String(problem)
        require(raised == "IndexError: mojolearn: discrete_features index 8 is out of bounds for 8 features",
            label + ": raised '" + raised + "'")
    elif unit == 2:
        var last: List[Int] = [-1]
        var want: List[Int] = [7]
        _marks(mi_mask_of_indices(last, D), want, label)
    elif unit == 3:
        var given: List[Int] = [0, 3]
        var want: List[Int] = [0, 3]
        _marks(mi_mask_of_indices(given, D), want, label)
    else:
        var bools: List[Bool] = [True, False, True, False, True, False, True, False]
        var want: List[Int] = [0, 2, 4, 6]
        _marks(mi_mask_of_bools(bools, D), want, label)


def test_rfe_select_count() raises:
    check_cases("rfe_select_count", 4, rfe_count_case)


def test_rfe_step_count() raises:
    check_cases("rfe_step_count", 4, rfe_step_case)


def test_mi_discrete_masks() raises:
    check_cases("mi_discrete_masks", 5, mi_mask_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
