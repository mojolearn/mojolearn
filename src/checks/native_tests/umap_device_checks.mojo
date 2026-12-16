# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""UMAP on the device: batch determinism of the device route (umap/checks/batch_determinism_device_check.mojo), the
CSR estimator qualification (umap/checks/sparse_estimator_check.mojo), the bounded optimizer controls
(umap/checks/optimizer_controls_check.mojo) and spectral initialization with connected components
(umap/checks/spectral_components_check.mojo).

Registered by lane w47-orphans (2026-12-12): the four family files were standalone main()s that no plan, pixi task,
workflow or tools script ran. Their main()s are now `run_checks()` there; this file is their TestSuite entry. Device
column only: each opens a DeviceContext.
"""
from std.testing import TestSuite
from umap.checks.batch_determinism_device_check import run_checks as run_batch_determinism_device_checks
from umap.checks.sparse_estimator_check import run_checks as run_sparse_estimator_checks
from umap.checks.optimizer_controls_check import run_checks as run_optimizer_controls_checks
from umap.checks.spectral_components_check import run_checks as run_spectral_components_checks


def test_batch_determinism_device() raises:
    run_batch_determinism_device_checks()


def test_sparse_estimator() raises:
    run_sparse_estimator_checks()


def test_optimizer_controls() raises:
    run_optimizer_controls_checks()


def test_spectral_components() raises:
    run_spectral_components_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
