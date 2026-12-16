# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""IterativeImputer options the old door test covered and no current check does (audit parity-tests E, chunk 4,
2026-12-09; from e8b04101e1^ bindings/mojolearn/tests/test_native_prep_iterimp_door.py `test_door_matches_former_route`
CASES: imputation_order 'roman' / 'arabic', max_iter=0, skip_complete=True, missing_values=0.0). The old test compared
the door with the former Python route (gone); these cases assert what scikit-learn's IterativeImputer defines, as exact
invariants, through the typed RUN (x_prep/iterimp_run.mojo `iterimp_fit`) over the host column's x_prep transport
(checks/native_tests/bm_rest_iterimp_host.mojo `HostIterRunner`), with the request words the owner's UNPACK writes
(x_prep/meta_iterimp_owner.mojo :519-529: the same `mark` / `missing` for the initial imputer and the estimator).

Input: the stored 400 x 5 `x0.f32` of fixtures/prep_iterimp/ (correlated, 15% NaN in every column).

    roman          one round's steps are the features in column order (scikit-learn `_get_ordered_idx`: 'roman' is
                   the missing-feature index order, every feature when skip_complete is False); no NaN out; every
                   observed cell is the input's word
    arabic         the same, the features in reverse column order
    max_iter 0     n_iter_ 0, no step; the output is the initial imputation: each missing cell its column's fill,
                   each observed cell the input's word
    skip_complete  column 3 made complete: no step imputes feature 3, n_features_with_missing_ is 4; no NaN out;
                   observed cells kept
    missing 0.0    the NaN cells set to 0.0 and missing_values=0.0 (a numeric missing value, marked NaN first): the
                   output is word for word the NaN input's output with missing_values=nan (the two routes agree)

Every case is an independent unit across the host cores (`check_cases`).
"""
from std.math import isnan
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, fixture_f32, require
from checks.native_tests.bm_rest_iterimp_host import HostIterRunner, PREP_ITERIMP_DIR, ii_output, pos_inf, neg_inf
from checks.native_tests.py2mojo_host_members import host_idn_fam
from core.env_switches import xprep_r3  # audit layer-ens: moved from x_prep/x_prep_native_owner_run.mojo
from x_prep.prep_encode_imputer_run import ImputerFit
from core.prep_kinds import IMP_MEAN  # audit layer-ens: moved from x_prep/prep_encode_imputer_run.mojo
from x_prep.iterimp_run import IterImpFit, iterimp_fit, II_NONE, II_ASCENDING, II_ROMAN, II_ARABIC

comptime N = 400
comptime D = 5


def _nan() -> Float32:
    return Float32(0.0) / Float32(0.0)


def _request(order: Int, max_iter: Int, skip: Bool, mark: Bool, missing: Float64) -> IterImpFit:
    """The owner's request (meta_iterimp_owner.mojo :519-529) for IterativeImputer(missing_values, initial_strategy
    'mean', imputation_order, max_iter, skip_complete, tol 1e-3, random_state None) on the host identical image."""
    var blocked = (host_idn_fam() & 1) != 0
    var init = ImputerFit(N, D, 0, mark, missing, IMP_MEAN, False, blocked, 0.0, False)
    var los = List[Float64](length=D, fill=neg_inf())
    var his = List[Float64](length=D, fill=pos_inf())
    return IterImpFit(init^, N, D, mark, missing, blocked, xprep_r3("work"), False, order, skip, False, False,
                      max_iter, II_NONE, 1e-3, UInt64(0), los^, his^)


def _observed_kept(x: List[Float32], got: List[Float32], label: String) raises:
    require(len(got) == N * D, label + ": " + String(len(got)) + " words, expected " + String(N * D))
    for i in range(N * D):  # small-loop(oracle: one result block)
        require(not isnan(got[i]), label + ": cell " + String(i) + " is NaN")
        if not isnan(x[i]):
            require(got[i] == x[i], label + ": observed cell " + String(i) + " " + String(got[i]) + " expected "
                + String(x[i]))


def order_case(unit: Int) raises:
    var arabic = unit == 1
    var label = String("IterativeImputer imputation_order=") + ("'arabic'" if arabic else "'roman'")
    var x = fixture_f32(PREP_ITERIMP_DIR + "x0.f32", N * D)
    var request = _request(II_ARABIC if arabic else II_ROMAN, 10, False, False, 0.0)
    var runner = HostIterRunner(Int(x.unsafe_ptr()))
    var fitted = iterimp_fit(runner, request)
    require(len(fitted.keep) == D, label + ": kept " + String(len(fitted.keep)))
    require(fitted.n_iter >= 1, label + ": n_iter_ " + String(fitted.n_iter))
    require(len(fitted.seq_j) >= D, label + ": " + String(len(fitted.seq_j)) + " steps")
    for s in range(len(fitted.seq_j)):  # small-loop(oracle: every step, round after round)
        var k = s % D
        var want = (D - 1 - k) if arabic else k
        require(fitted.seq_j[s] == want, label + ": step " + String(s) + " imputes feature " + String(fitted.seq_j[s])
            + ", expected " + String(want))
    _observed_kept(x, ii_output(runner, fitted, N), label)
    _ = len(x)  # X stays alive past every program that read it


def max_iter_zero_case(unit: Int) raises:
    var label = String("IterativeImputer max_iter=0")
    var x = fixture_f32(PREP_ITERIMP_DIR + "x0.f32", N * D)
    var request = _request(II_ASCENDING, 0, False, False, 0.0)
    var runner = HostIterRunner(Int(x.unsafe_ptr()))
    var fitted = iterimp_fit(runner, request)
    require(fitted.n_iter == 0, label + ": n_iter_ " + String(fitted.n_iter) + " expected 0")
    require(len(fitted.seq_j) == 0, label + ": " + String(len(fitted.seq_j)) + " steps, expected none")
    require(len(fitted.fill) == D, label + ": " + String(len(fitted.fill)) + " fill values")
    var got = ii_output(runner, fitted, N)
    require(len(got) == N * D, label + ": width")
    for i in range(N):  # small-loop(oracle: every row)
        for j in range(D):  # small-loop(oracle: one row)
            var want = fitted.fill[j] if isnan(x[i * D + j]) else x[i * D + j]
            require(got[i * D + j] == want, label + ": cell " + String(i) + ", " + String(j) + " "
                + String(got[i * D + j]) + " expected " + String(want))
    _ = len(x)
    _ = unit


def skip_complete_case(unit: Int) raises:
    var label = String("IterativeImputer skip_complete=True, column 3 complete")
    var x = fixture_f32(PREP_ITERIMP_DIR + "x0.f32", N * D)
    for i in range(N):  # small-loop(fixture: column 3 has no missing value)
        if isnan(x[i * D + 3]):
            x[i * D + 3] = Float32(0.25)
    var request = _request(II_ASCENDING, 10, True, False, 0.0)
    var runner = HostIterRunner(Int(x.unsafe_ptr()))
    var fitted = iterimp_fit(runner, request)
    require(fitted.n_missing == D - 1, label + ": n_features_with_missing_ " + String(fitted.n_missing) + " expected "
        + String(D - 1))
    require(len(fitted.seq_j) >= D - 1, label + ": " + String(len(fitted.seq_j)) + " steps")
    for s in range(len(fitted.seq_j)):  # small-loop(oracle: every step)
        require(fitted.seq_j[s] != 3, label + ": step " + String(s) + " imputes the complete feature 3")
    _observed_kept(x, ii_output(runner, fitted, N), label)
    _ = len(x)
    _ = unit


def missing_zero_case(unit: Int) raises:
    var label = String("IterativeImputer missing_values=0.0 against missing_values=nan")
    var x = fixture_f32(PREP_ITERIMP_DIR + "x0.f32", N * D)
    var zeros = x.copy()
    var marked = 0
    for i in range(N * D):  # small-loop(fixture: the NaN cells as 0.0)
        require(x[i] != 0.0, label + ": the fixture holds an observed 0.0 at " + String(i))
        if isnan(x[i]):
            zeros[i] = Float32(0.0)
            marked += 1
    require(marked > 0, label + ": no missing cell")
    var plain = _request(II_ASCENDING, 10, False, False, 0.0)
    var first = HostIterRunner(Int(x.unsafe_ptr()))
    var a = iterimp_fit(first, plain)
    var want = ii_output(first, a, N)
    var numeric = _request(II_ASCENDING, 10, False, True, 0.0)
    var second = HostIterRunner(Int(zeros.unsafe_ptr()))
    var b = iterimp_fit(second, numeric)
    var got = ii_output(second, b, N)
    require(b.n_iter == a.n_iter, label + ": n_iter_ " + String(b.n_iter) + " expected " + String(a.n_iter))
    require(len(got) == len(want), label + ": width")
    for i in range(len(want)):  # small-loop(oracle: one result block)
        require(got[i] == want[i] or (isnan(got[i]) and isnan(want[i])), label + ": word " + String(i) + " "
            + String(got[i]) + " expected " + String(want[i]))
    _ = len(x)  # both inputs stay alive past every program that read them
    _ = len(zeros)
    _ = unit


def test_iterimp_orders() raises:
    check_cases("iterimp_orders", 2, order_case)


def test_iterimp_max_iter_zero() raises:
    check_cases("iterimp_max_iter_zero", 1, max_iter_zero_case)


def test_iterimp_skip_complete() raises:
    check_cases("iterimp_skip_complete", 1, skip_complete_case)


def test_iterimp_missing_zero() raises:
    check_cases("iterimp_missing_zero", 1, missing_zero_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
