# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# fast-check: compile only: its device words must be the host column's, bit for bit
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""CSP and SPoC's device column equals the host column BIT FOR BIT (lane new-csp, 2026-12-06): the fit (filters_,
patterns_, mean_, std_, the eigenvalues) and the transform ('average_power' log and standardized, 'csp_space') of
every case of signal/checks/csp_suite.mojo (two classes in both orders, the mixed sources, three classes through
Pham's diagonalization, SPoC, a rank-deficient X), and the regularized forms (a float, 'ledoit_wolf', 'oas',
'shrunk', each with 'concat' and 'epoch'), through signal/device/csp_device.mojo's column and
signal/host/csp_host.mojo's on the same inputs: every output word must be the same word (the one-body rule: the
same bodies, and the Cholesky, triangular solves and eigensolver whose host twins mirror the device kernels)."""
from std.testing import TestSuite
from core.neural_context import process_ctx
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from checks.native_tests.testsuite_cases import require
from signal.csp import (
    CspRequest, CspFitted, CspTransform, CSP_ORDER_ALTERNATE, CSP_INTO_POWER, CSP_INTO_SPACE, CSP_REG_FIXED,
    CSP_REG_LEDOIT_WOLF, CSP_REG_OAS, CSP_REG_SHRUNK, CSP_COV_EPOCH,
)
from signal.host.csp_host import csp_fit_host, csp_transform_host
from signal.device.csp_device import csp_fit_device, csp_transform_device
from signal.checks.csp_suite import CspCase, csp_case_two, csp_case_sources, csp_case_spoc, csp_case_rank

comptime _SLOT = (
    "MojolearnXSignalContextIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnXSignalContextFastV1"
)


def _same(a: List[Float32], b: List[Float32], what: String) raises:
    require(len(a) == len(b), what + ": " + String(len(a)) + " host words, " + String(len(b)) + " device words")
    for i in range(len(a)):
        require(a[i] == b[i] or (a[i] != a[i] and b[i] != b[i]), what + ": device != host at word " + String(i))


def _both(c: CspCase, what: String) raises:
    var ctx = process_ctx[_SLOT]()
    var h = csp_fit_host(c.req)
    var d = csp_fit_device(ctx, c.req)
    require(h.rank == d.rank and h.k == d.k, what + ": rank / k differ")
    _same(h.filters, d.filters, what + " filters_")
    _same(h.patterns, d.patterns, what + " patterns_")
    _same(h.mean, d.mean, what + " mean_")
    _same(h.std, d.std, what + " std_")
    _same(h.eigenvalues, d.eigenvalues, what + " eigenvalues")
    for into in range(2):
        for lg in range(2):
            if into == CSP_INTO_SPACE and lg == 0:
                continue
            var words = c.req.n * h.k * (c.req.t if into == CSP_INTO_SPACE else 1)
            var oh = List[Float32](length=words, fill=Float32(0))
            var od = List[Float32](length=words, fill=Float32(0))
            var tr = CspTransform()
            tr.n = c.req.n
            tr.c = c.req.c
            tr.t = c.req.t
            tr.k = h.k
            tr.into = into
            tr.log = lg == 1
            tr.dst = Int(oh.unsafe_ptr())
            csp_transform_host(tr, c.req.x, h.filters, h.mean, h.std)
            tr.dst = Int(od.unsafe_ptr())
            csp_transform_device(ctx, tr, c.req.x, h.filters, h.mean, h.std)
            _same(oh, od, what + " transform " + String(into) + "/" + String(lg))


def test_two_classes_device_equals_host() raises:
    var c = csp_case_two(2)
    _both(c, "two classes")
    var alt = csp_case_two(2)
    alt.req.order = CSP_ORDER_ALTERNATE
    _both(alt, "two classes, alternate")


def test_sources_device_equals_host() raises:
    _both(csp_case_sources(), "sources")


def test_three_classes_device_equals_host() raises:
    _both(csp_case_two(3), "three classes (Pham)")


def test_spoc_device_equals_host() raises:
    _both(csp_case_spoc(), "SPoC")


def test_rank_device_equals_host() raises:
    _both(csp_case_rank(), "rank 2")


def test_regularized_device_equals_host() raises:
    for reg in range(1, 5):  # a float, ledoit_wolf, oas, shrunk
        for epoch in range(2):  # concat, epoch
            var c = csp_case_sources()
            c.req.reg = reg
            c.req.reg_value = 0.25
            if epoch == 1:
                c.req.cov_est = CSP_COV_EPOCH
            _both(c, "reg " + String(reg) + " cov_est " + String(epoch))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
