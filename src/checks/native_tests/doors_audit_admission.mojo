# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""The admission rows lane deleted-doors-audit (2026-12-09) put back into the core: each a check, refusal or
conversion the deleted Python doors (bindings/*.mojo, commit e8b04101e1) made before the kernel call and no
successor made. Each test calls the core function every public call reaches (core/member_host_surface.mojo and the
family's admission), in a process with no adapter, and checks the words; each names its fail-proof edit.

    test_ocsvm_x_finite     OneClassSVM's X with a NaN cell is refused at fit and at a query with
                            "ValueError: Input X contains NaN or infinity (OneClassSVM)."; finite X passes.
                            Fail-proof: drop the XNEIGHBORS_HOST_KIND_OCSVM branch of `member_host_admit`.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.member_abi import MemberMatrix, MEMBER_F32, MEMBER_OP_FIT, MEMBER_OP_PREDICT
from core.member_families import MEMBER_FAMILY_XNEIGHBORS
from core.member_admit_words import XNEIGHBORS_HOST_KIND_OCSVM
from core.member_host_surface import member_host_admit


def _refusal(family: Int, kind: Int, operation: Int, x: MemberMatrix, est: String) -> String:
    """The words `member_host_admit` raises for `x` (empty: it passed)."""
    try:
        member_host_admit(family, kind, 0, operation, x, MemberMatrix(), MemberMatrix(), 0, est, False)
    except e:
        return String(e)
    return String("")


def test_ocsvm_x_finite() raises:
    var cells: List[Float32] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    var x = MemberMatrix(Int(cells.unsafe_ptr()), 3, 2, MEMBER_F32)
    var want = String("ValueError: Input X contains NaN or infinity (OneClassSVM).")
    require(_refusal(MEMBER_FAMILY_XNEIGHBORS, XNEIGHBORS_HOST_KIND_OCSVM, MEMBER_OP_FIT, x, "OneClassSVM") == "",
        "finite X is admitted")
    cells[3] = Float32.MAX * 2.0  # +inf
    var at_fit = _refusal(MEMBER_FAMILY_XNEIGHBORS, XNEIGHBORS_HOST_KIND_OCSVM, MEMBER_OP_FIT, x, "OneClassSVM")
    require(at_fit == want, "OneClassSVM non-finite X at fit: got '" + at_fit + "'")
    var at_query = _refusal(MEMBER_FAMILY_XNEIGHBORS, XNEIGHBORS_HOST_KIND_OCSVM, MEMBER_OP_PREDICT, x,
        "OneClassSVM")
    require(at_query == want, "OneClassSVM non-finite X at predict: got '" + at_query + "'")
    _ = cells^


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
