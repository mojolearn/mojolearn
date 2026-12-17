# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""GaussianMixture.sample of a model fitted with covariance_type 'tied', 'diag' or 'spherical'
(mixture/full_precisions.mojo, the sample path of mixture/mixture_member.mojo `_sample`).

  LAYOUT  each covariance type's precision factors laid out as the full k x d x d block, against blocks written by
          hand (k = 2, d = 2): full copied, tied repeated, diag on the diagonal, spherical times the identity; an
          unknown type code refused; the value counts of each type.
  DRAWS   the host sample body over the diag model's full block draws the same components as the identity model
          with the same weights and seed, and every value is the identity draw divided by that component's factor
          (means 0 and factors that are powers of two, so the division is exact): a diag model samples as the full
          model with the same parameters.

Fault arm (tools/identity_lanes/native_faults.checks, "mixture-full-precisions"): mixture/sabotage/
full_precisions_diag_transposed.patch writes a diag factor one place off the diagonal; LAYOUT and DRAWS fail.
Cost: no fit; two draws of 64 rows.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from mixture.full_precisions import gmm_factor_count, gmm_full_precisions
from mixture.checks.sample import gmm_sample_host


def _same(got: List[Float32], want: List[Float32], label: String) raises:
    require(len(got) == len(want), label + ": " + String(len(got)) + " values, not " + String(len(want)))
    for i in range(len(want)):  # driver-loop: eight hand-written values
        require(got[i] == want[i], label + ": value " + String(i) + " is " + String(got[i]) + ", not "
            + String(want[i]))


def test_layout_by_covariance_type() raises:
    var full: List[Float32] = [1.0, 2.0, 0.0, 3.0, 4.0, 5.0, 0.0, 6.0]
    _same(gmm_full_precisions(0, 2, 2, Int(full.unsafe_ptr())), full, "full")
    var tied: List[Float32] = [1.0, 2.0, 0.0, 3.0]
    var tied_want: List[Float32] = [1.0, 2.0, 0.0, 3.0, 1.0, 2.0, 0.0, 3.0]
    _same(gmm_full_precisions(1, 2, 2, Int(tied.unsafe_ptr())), tied_want, "tied")
    var diag: List[Float32] = [2.0, 4.0, 0.5, 8.0]
    var diag_want: List[Float32] = [2.0, 0.0, 0.0, 4.0, 0.5, 0.0, 0.0, 8.0]
    _same(gmm_full_precisions(2, 2, 2, Int(diag.unsafe_ptr())), diag_want, "diag")
    var spherical: List[Float32] = [2.0, 0.25]
    var spherical_want: List[Float32] = [2.0, 0.0, 0.0, 2.0, 0.25, 0.0, 0.0, 0.25]
    _same(gmm_full_precisions(3, 2, 2, Int(spherical.unsafe_ptr())), spherical_want, "spherical")
    require(gmm_factor_count(0, 2, 3) == 18 and gmm_factor_count(1, 2, 3) == 9 and gmm_factor_count(2, 2, 3) == 6
        and gmm_factor_count(3, 2, 3) == 2 and gmm_factor_count(4, 2, 3) == -1, "factor counts per covariance type")
    var refused = False
    try:
        _ = gmm_full_precisions(4, 2, 2, Int(full.unsafe_ptr()))
    except error:
        refused = String(error).find("covariance type code 4") >= 0
    require(refused, "an unknown covariance type code is refused by its number")


def test_diag_draws_as_full() raises:
    comptime K = 2
    comptime D = 2
    comptime N = 64
    var weights: List[Float32] = [0.25, 0.75]
    var means = List[Float32](length=K * D, fill=Float32(0.0))
    var identity: List[Float32] = [1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0]
    var diag: List[Float32] = [2.0, 4.0, 0.5, 8.0]
    var full = gmm_full_precisions(2, K, D, Int(diag.unsafe_ptr()))
    var base_labels = List[Int32](length=N, fill=Int32(-1))
    var diag_labels = List[Int32](length=N, fill=Int32(-1))
    var base = gmm_sample_host(weights, means, identity, K, D, N, UInt64(11), base_labels)
    var drawn = gmm_sample_host(weights, means, full, K, D, N, UInt64(11), diag_labels)
    require(len(base) == N * D and len(drawn) == N * D, "draw extents")
    var seen = List[Int](length=K, fill=0)
    for r in range(N):  # driver-loop: 64 checked rows
        require(diag_labels[r] == base_labels[r], "row " + String(r) + ": component differs from the identity draw")
        var c = Int(base_labels[r])
        require(c >= 0 and c < K, "row " + String(r) + ": component " + String(c))
        seen[c] += 1
        for i in range(D):
            var want = base[r * D + i] / diag[c * D + i]
            require(drawn[r * D + i] == want, "row " + String(r) + " feature " + String(i) + ": "
                + String(drawn[r * D + i]) + ", not " + String(want))
    require(seen[0] > 0 and seen[1] > 0, "both components drawn")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
