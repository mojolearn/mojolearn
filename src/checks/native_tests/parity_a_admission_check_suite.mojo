# SPDX-License-Identifier: Apache-2.0
"""The core's X shape admission, its decision and its words (lane checks-a, 2026-12-09; suite module, no `main`:
checks/native_tests/parity_a_admission_check.mojo runs it). From the old package's
bindings/mojolearn/tests/test_manifold_native_lifecycle.py at e8b04101e1^
(`test_input_refusals_precede_numeric_execution`: a scalar, a 1-D X, no rows, no columns and a complex X are refused
before any numeric work, in scikit-learn's check_array words). No current check reads core/admitted_f32_plan.mojo
`admitted_x_shape_error` / `admitted_x_shape_refuse`, the one decision every classical estimator's X admission makes.

The words are compared as substrings, never whole: plan section 6b lists these texts as having lost their
"ValueError:" class word, and the check must hold before and after that is restored.

    status   (rank, rows, cols, numeric, complex, classical) -> status: complex classical 1; scalar and 1-D 2;
             no rows 3; no columns 4 (classical); a 3-D X 5; a non-numeric X 6; a non-classical empty X 7; a 2-D
             numeric X with rows and columns 0
    words    status 1 "Complex data not supported: TSNE got a complex X."; 2 "Expected 2D array, got scalar array
             instead (shape=())" and "got 1D array instead (shape=(5,))"; 3 "Found array with 0 sample(s)
             (shape=(0, 3)) while a minimum of 1 is required by TSNE."; 4 "Found array with 0 feature(s) (shape=(5, 0))
             while a minimum of 1 is required by TSNE."; 5 "X must be 2-D, got 3-D shape (2, 2, 2)"; 6 "X has buffer
             format O, which is not a numeric array"

Every row is independent: the table runs across the host cores (`check_cases`).
"""
from checks.native_tests.testsuite_cases import check_cases, require
from core.admitted_f32_plan import admitted_x_shape_error, admitted_x_shape_refuse

comptime PARITY_ADMISSION_STATUS_ROWS = 9
comptime PARITY_ADMISSION_WORD_ROWS = 7


def status_row(unit: Int) raises:
    var ranks: List[Int] = [2, 0, 1, 2, 2, 3, 2, 2, 2]
    var rows: List[Int] = [5, 0, 5, 0, 5, 2, 5, 0, 5]
    var cols: List[Int] = [3, 0, 0, 3, 0, 2, 3, 3, 3]
    var numeric: List[Bool] = [True, True, True, True, True, True, False, True, True]
    var complex: List[Bool] = [True, False, False, False, False, False, False, False, False]
    var classical: List[Bool] = [True, True, True, True, True, False, False, False, True]
    var want: List[Int] = [1, 2, 2, 3, 4, 5, 6, 7, 0]
    var got = admitted_x_shape_error(ranks[unit], rows[unit], cols[unit], numeric[unit], complex[unit],
                                     classical[unit])
    require(got == want[unit], "row " + String(unit) + ": status " + String(got) + ", want " + String(want[unit]))


def word_row(unit: Int) raises:
    var statuses: List[Int] = [1, 2, 2, 3, 4, 5, 6]
    var ranks: List[Int] = [2, 0, 1, 2, 2, 3, 2]
    var shapes: List[String] = ["(5, 3)", "()", "(5,)", "(0, 3)", "(5, 0)", "(2, 2, 2)", "(5, 3)"]
    var wants: List[String] = [
        "Complex data not supported: TSNE got a complex X.",
        "Expected 2D array, got scalar array instead (shape=()). Reshape your data",
        "Expected 2D array, got 1D array instead (shape=(5,)). Reshape your data",
        "Found array with 0 sample(s) (shape=(0, 3)) while a minimum of 1 is required by TSNE.",
        "Found array with 0 feature(s) (shape=(5, 0)) while a minimum of 1 is required by TSNE.",
        "X must be 2-D, got 3-D shape (2, 2, 2)",
        "X has buffer format O, which is not a numeric array",
    ]
    var said = String("")
    try:
        admitted_x_shape_refuse(statuses[unit], ranks[unit], shapes[unit], String("O"), String("TSNE"))
    except problem:
        said = String(problem)
    require(wants[unit] in said, "status " + String(statuses[unit]) + ": expected '" + wants[unit] + "', got '"
            + said + "'")


def check_x_shape_status() raises:
    check_cases("parity_a_admission status", PARITY_ADMISSION_STATUS_ROWS, status_row)


def check_x_shape_words() raises:
    check_cases("parity_a_admission words", PARITY_ADMISSION_WORD_ROWS, word_row)


def run_checks() raises:
    check_x_shape_status()
    check_x_shape_words()
