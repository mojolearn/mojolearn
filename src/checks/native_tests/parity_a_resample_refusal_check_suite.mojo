# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""permutation_test's admission refusals on the host column (lane checks-a, 2026-12-09; suite module, no `main`:
checks/native_tests/parity_a_resample_refusal_check.mojo runs it). From the old package's
bindings/mojolearn/tests/test_resample_boundary.py at e8b04101e1^
(`test_permutation_refuses_nonfinite_in_second_sample_by_pooled_position`: a non-finite value of the SECOND sample is
named by its position in the pooled sample, 'position 13') and the empty-sample and 'std' arms of
test_resample_surface.py's refusals. No current check reads these words.

The entry is resample/host/resample_host.mojo `host_permutation_test` (the host column's permutation_test). The
first sample is x = 1 .. 10 (n_x 10), so y's index i is pooled position 10 + i:

    0  y[3] NaN: "the pooled sample contains NaN or infinity at position 13"
    1  y[0] +inf: "... at position 10"
    2  x[2] -inf (the first sample keeps its own index): "... at position 2"
    3  y empty: "both samples must be non-empty; got n_x=10 n_y=0"
    4  statistic 'std' with one value in x: "statistic 'std' is ddof=1 and needs at least 2 observations in the
       first sample; got n_x=1"
    5  finite samples are admitted (the control): 0 < p <= 1

Each case owns its samples: independent units across the host cores (`check_cases`).
"""
from std.math import inf, nan
from checks.native_tests.testsuite_cases import check_cases, require
from resample.host.resample_host import host_permutation_test
from resample.resample_intervals import ALT_TWO_SIDED
from resample.resample_statistics import STAT_STD, STAT_DIFF_MEANS

comptime PARITY_RESAMPLE_REFUSAL_CASES = 6


def _ramp(n: Int, start: Float32) -> List[Float32]:
    var values = List[Float32](capacity=n)
    for i in range(n):  # small-loop(a light fixture's values)
        values.append(start + Float32(i))
    return values^


def refusal_case(unit: Int) raises:
    var x = _ramp(10, Float32(1.0))
    var y = _ramp(6, Float32(0.5))
    var statistic = STAT_DIFF_MEANS
    var want = String("")
    if unit == 0:
        y[3] = nan[DType.float32]()
        want = String("permutation_test: the pooled sample contains NaN or infinity at position 13;")
    elif unit == 1:
        y[0] = inf[DType.float32]()
        want = String("permutation_test: the pooled sample contains NaN or infinity at position 10;")
    elif unit == 2:
        x[2] = -inf[DType.float32]()
        want = String("permutation_test: the pooled sample contains NaN or infinity at position 2;")
    elif unit == 3:
        y = List[Float32]()
        want = String("permutation_test: both samples must be non-empty; got n_x=10 n_y=0")
    elif unit == 4:
        x = _ramp(1, Float32(1.0))
        statistic = STAT_STD
        want = String("permutation_test: statistic 'std' is ddof=1 and needs at least 2 observations in the first "
                      + "sample; got n_x=1")
    var said = String("")
    try:
        var result = host_permutation_test(x, y, statistic, 32, UInt64(1), ALT_TWO_SIDED, 0)
        if unit == 5:
            require(result.pvalue.p > Float32(0.0) and result.pvalue.p <= Float32(1.0),
                    "p-value " + String(result.pvalue.p))
    except problem:
        said = String(problem)
    if want.byte_length() == 0:
        require(said.byte_length() == 0, "finite samples were refused: " + said)
    else:
        require(said.startswith(want), "case " + String(unit) + ": expected '" + want + "...', got '" + said + "'")


def check_permutation_refusals() raises:
    check_cases("parity_a_resample refusals", PARITY_RESAMPLE_REFUSAL_CASES, refusal_case)


def run_checks() raises:
    check_permutation_refusals()
