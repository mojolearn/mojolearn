# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""Random projection inverse_transform WITHOUT compute_inverse_components (Andrew 2026-12-06: as scikit-learn's
`inverse_transform`, the pseudo-inverse of components_ computed on the fly per call). Host column
(x_decomp/rp_owner.mojo `rp_project_run` with `pinv`, the XD_RP_PROJECT word 3 = 3 the member sends,
core/xdecomp_member.mojo `_query_rp_rows`).

    case 0  Gaussian: the on-the-fly product equals, word for word, the product with the pseudo-inverse the fit
            stores under compute_inverse_components=True (`rp_fit_run` inverse: the same `kit_pinv_rows`, the same
            order), and transform(inverse_transform(Y)) == Y within 1e-4 (C pinv(C) = I for the full-row-rank
            components: the projection of the reconstruction onto the row space is Y itself)
    case 1  the same for the sparse matrix (density 0.5)

Fail-proof edits (each must fail its case): in `rp_project_run` add the components as `kit.add(..., rows, d)`
(the transposed shape) under `pinv` (case 0 and 1: the product is refused or differs); hand `kit_pinv_rows` the
Gram instead of the components (both cases: the property fails).
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from x_decomp.cells import F32Ptr
from x_decomp.host import HostExec
from x_decomp.pca_randomized import NoRDev
from x_decomp.decomp_owner_host import HostDecomp
from x_decomp.rp_owner import rp_fit_run, rp_project_run

comptime CASES = 2
comptime _N = 7     # rows of Y (projected queries)
comptime _D = 9     # n_features
comptime _KC = 4    # n_components


def _values(n: Int, salt: Int) -> List[Float32]:
    var out = List[Float32](length=n, fill=Float32(0))
    for i in range(n):  # small-loop(fixture values)
        out[i] = Float32((i * 7 + salt * 5) % 13 - 6) / Float32(8)
    return out^


def _ptr(v: List[Float32]) -> F32Ptr:
    return F32Ptr(unsafe_from_address=Int(v.unsafe_ptr()))


def fixture(unit: Int) raises:
    var sparse = unit == 1
    var density = 0.5 if sparse else 1.0
    var x = _values(_N * _D, 1)   # the fit reads X's shape only (no fused build on the host column)
    var comps = List[Float32](length=_KC * _D, fill=Float32(0))
    var inv = List[Float32](length=_D * _KC, fill=Float32(0))
    _ = rp_fit_run[HostExec, NoRDev, False, HostDecomp](_ptr(x), _N, _D, _KC, sparse, density, 11, True, False,
                                                       _ptr(comps), _ptr(inv))
    var y = _values(_N * _KC, 3)
    var stored = List[Float32](length=_N * _D, fill=Float32(0))
    var fly = List[Float32](length=_N * _D, fill=Float32(0))
    # compute_inverse_components=True: Y inverse_components_^T (word 3 = 0, the matrix d x kc)
    _ = rp_project_run[HostExec, NoRDev, False, HostDecomp](_ptr(y), _N, _KC, _ptr(inv), _D, False, _ptr(stored))
    # without it: Y pinv(components_)^T made in the call (word 3 = 3, the matrix the components kc x d)
    _ = rp_project_run[HostExec, NoRDev, False, HostDecomp](_ptr(y), _N, _KC, _ptr(comps), _D, False, _ptr(fly),
                                                           -1, False, -1, True)
    for i in range(_N * _D):  # small-loop(check cells)
        require(fly[i] == stored[i], "the on-the-fly pseudo-inverse product differs from the stored one at "
                + String(i))
    # transform(inverse_transform(Y)): Z components_^T == Y (C pinv(C) = I)
    var back = List[Float32](length=_N * _KC, fill=Float32(0))
    _ = rp_project_run[HostExec, NoRDev, False, HostDecomp](_ptr(fly), _N, _D, _ptr(comps), _KC, False, _ptr(back))
    for i in range(_N * _KC):  # small-loop(check cells)
        require(abs(Float64(back[i]) - Float64(y[i])) <= 1e-4, "transform(inverse_transform(Y)) != Y at "
                + String(i) + ": " + String(back[i]) + " vs " + String(y[i]))
    _ = x^
    _ = comps^
    _ = inv^
    _ = y^
    _ = stored^
    _ = fly^
    _ = back^


def test_fixtures() raises:
    check_cases("rp_inverse_pinv", CASES, fixture)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
