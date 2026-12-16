# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Random projection inverse_transform WITHOUT compute_inverse_components (Andrew 2026-12-06: do what scikit-learn
does, the pseudo-inverse of components_; orchestrator's decision 2026-12-06: made ONCE per fitted state and kept,
core/xdecomp_member.mojo `_rp_lazy_inverse`). Host column: x_decomp/rp_owner.mojo `rp_project_run` with `pinv`
(the XD_RP_PROJECT word 3 = 3 the member sends) writes the pseudo-inverse alone; the member then takes the stored
inverse's product, as with compute_inverse_components=True.

    case 0  Gaussian: the pseudo-inverse written by `pinv` equals, word for word, the one the fit stores under
            compute_inverse_components=True (`rp_fit_run` inverse: the same `kit_pinv_rows`, the same order), so
            the products with it are equal too; and transform(inverse_transform(Y)) == Y within 1e-4
            (C pinv(C) = I for the full-row-rank components)
    case 1  the same for the sparse matrix (density 0.5)

Fail-proof edits (each must fail its case): in `rp_project_run` add the components as `kit.add(..., rows, d)`
(the transposed shape) under `pinv` (both cases: refused or the words differ); hand `kit_pinv_rows` the Gram
instead of the components (both cases: the words differ).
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
    var values = List[Float32](length=n, fill=Float32(0))
    for i in range(n):  # small-loop(fixture values)
        values[i] = Float32((i * 7 + salt * 5) % 13 - 6) / Float32(8)
    return values^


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
    # without compute_inverse_components: the pseudo-inverse alone (word 3 = 3; X unread, the components' address
    # fills its never-null word; m 0; the matrix the components kc x d; dst d x kc)
    var lazy = List[Float32](length=_D * _KC, fill=Float32(0))
    _ = rp_project_run[HostExec, NoRDev, False, HostDecomp](_ptr(comps), 0, _KC, _ptr(comps), _D, False,
                                                           _ptr(lazy), -1, False, -1, True)
    for i in range(_D * _KC):  # small-loop(check cells)
        require(lazy[i] == inv[i], "the kept pseudo-inverse differs from the fit's stored one at " + String(i))
    # the product the member then takes (word 3 = 0, the stored-inverse path) with each
    var y = _values(_N * _KC, 3)
    var stored = List[Float32](length=_N * _D, fill=Float32(0))
    var kept = List[Float32](length=_N * _D, fill=Float32(0))
    _ = rp_project_run[HostExec, NoRDev, False, HostDecomp](_ptr(y), _N, _KC, _ptr(inv), _D, False, _ptr(stored))
    _ = rp_project_run[HostExec, NoRDev, False, HostDecomp](_ptr(y), _N, _KC, _ptr(lazy), _D, False, _ptr(kept))
    for i in range(_N * _D):  # small-loop(check cells)
        require(kept[i] == stored[i], "the product with the kept pseudo-inverse differs at " + String(i))
    # transform(inverse_transform(Y)): Z components_^T == Y (C pinv(C) = I)
    var back = List[Float32](length=_N * _KC, fill=Float32(0))
    _ = rp_project_run[HostExec, NoRDev, False, HostDecomp](_ptr(kept), _N, _D, _ptr(comps), _KC, False, _ptr(back))
    for i in range(_N * _KC):  # small-loop(check cells)
        require(abs(Float64(back[i]) - Float64(y[i])) <= 1e-4, "transform(inverse_transform(Y)) != Y at "
                + String(i) + ": " + String(back[i]) + " vs " + String(y[i]))
    _ = x^
    _ = comps^
    _ = inv^
    _ = lazy^
    _ = y^
    _ = stored^
    _ = kept^
    _ = back^


def test_fixtures() raises:
    check_cases("rp_inverse_pinv", CASES, fixture)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
