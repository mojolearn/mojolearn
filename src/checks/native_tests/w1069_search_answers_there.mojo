# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SEARCH SCORES ITS FOLDS' ANSWERS WHERE THEY LIE (lane w1069; model_selection/msel_search_run.mojo, THE ANSWERS THAT STAY
ON THE DEVICE). Four rows, two candidates (n_neighbors 1 and 2), two folds: four answers.

  case 0  GridSearchCV(KNeighborsClassifier, scoring='roc_auc') on x = 0, 1, 10, 11 of the classes 0, 0, 1, 1. A fold trains
          on one row of each class. One neighbour names each test row's class with probability 1: the area is 1. Two
          neighbours are the two training rows: every probability is 1/2, a tie, and the area 1/2.
  case 1  GridSearchCV(KNeighborsRegressor, scoring='neg_mean_absolute_error') on x = y = 0, 1, 2, 3. The folds test the rows
          0, 1 and 2, 3. One neighbour answers 2, 2 and 1, 1: the errors 2, 1 and 1, 2, the mean 1.5. Two answer 2.5 and
          0.5: 2.5, 1.5 and 1.5, 2.5, the mean 2.
  case 2  the same search with scoring='rand_score' beside y = 0, 0, 5, 5: each number is a cluster. Either candidate
          answers a fold's two rows alike, as they are: 1.
  case 3  the search of case 0 with scoring='accuracy' (audit w1069a): the codes are read off the probabilities. One
          neighbour is right on every row: 1. Two tie on every row, and the first class is right on one row of a fold's two:
          1/2.
  case 4  the search of case 1 with no scoring, the regressor's own R^2 (audit w1069a). Either fold's targets lie 1/2 about
          their mean, a spread of 1/2. One neighbour leaves 4 + 1: 1 - 10 = -9. Two leave 25/4 + 9/4 = 17/2: 1 - 17 = -16.

On a GPU column each search makes a slot for each of the four answers, which no other step of it does; on the CPU column none.

Fail-proof: the arm w1069-answers-home (the answers come home): "slots" on a GPU column."""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases_serial, require
from checks.native_tests.parity_b_common import Kw, pb_field, pb_fit, pb_fit_codes, pb_free, pb_grid, pb_new, pb_result
from core.member_device_io import member_handoff_route
from core.member_schema_types import SCHEMA_VALUE_INT, SchemaValue
from core.member_state_table import member_state_find
from core.resident_upload_count import handoff_slots

comptime _ANSWERS = 4  # two candidates, two folds


def _means(base: String, scoring: String, x: List[Float32], y: List[Float32], codes: List[Int32],
           want: List[Float64]) raises:
    """The search's mean_test_score of each candidate, and the slots it made. `codes`: a classifier's y (else empty)."""
    var est = pb_new(base, Kw())
    var search = 0
    try:
        var kw = Kw()
        kw.put_estimator(String("estimator"), est)
        kw.put_int(String("cv"), 2)
        if scoring != "score":  # (the class's own)
            kw.put_text(String("scoring"), scoring)
        kw.put_bool(String("refit"), False)
        search = pb_new(String("GridSearchCV"), kw)
        var grid = List[SchemaValue]()
        for k in range(1, 3):  # small-loop(the two candidates)
            grid.append(SchemaValue(SCHEMA_VALUE_INT, Float64(k), Int64(k), String("")))
        pb_grid(search, 0, String("n_neighbors"), grid)
        var before = handoff_slots()
        if len(codes) > 0:
            pb_fit_codes(search, x, len(x), 1, codes, 2)
        else:
            pb_fit(search, x, len(x), 1, y)
        var made = handoff_slots() - before
        var got = pb_field(pb_result(search, String("cv_results_")), String("mean_test_score"))
        require(len(got) == 2, scoring + ": " + String(len(got)) + " candidates")
        for c in range(len(want)):  # small-loop(the candidates)
            require(got[c] == want[c], scoring + " of candidate " + String(c) + ": " + String(got[c]) + " for " + String(want[c]))
        var there = member_handoff_route(member_state_find(est)[].plan.route)
        require(made == (_ANSWERS if there else 0), scoring + ": " + String(made) + " slots for " + String(_ANSWERS) + " answers")
    finally:
        if search != 0:
            pb_free(search)
        pb_free(est)


def test_search_answers_there() raises:
    def one_case(which: Int) raises:
        var line: List[Float32] = [0.0, 1.0, 2.0, 3.0]
        if which == 0 or which == 3:
            var x: List[Float32] = [0.0, 1.0, 10.0, 11.0]
            var codes: List[Int32] = [0, 0, 1, 1]
            var want: List[Float64] = [1.0, 0.5]
            _means(String("KNeighborsClassifier"), String("roc_auc" if which == 0 else "accuracy"), x, List[Float32](), codes,
                   want)
        elif which == 4:
            var want: List[Float64] = [-9.0, -16.0]
            _means(String("KNeighborsRegressor"), String("score"), line, line, List[Int32](), want)
        elif which == 1:
            var want: List[Float64] = [-1.5, -2.0]
            _means(String("KNeighborsRegressor"), String("neg_mean_absolute_error"), line, line, List[Int32](), want)
        else:
            var y: List[Float32] = [0.0, 0.0, 5.0, 5.0]
            var want: List[Float64] = [1.0, 1.0]
            _means(String("KNeighborsRegressor"), String("rand_score"), line, y, List[Int32](), want)

    check_cases_serial("w1069_search_answers_there", 5, one_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
