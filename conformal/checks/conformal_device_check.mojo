# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Standalone wrapper of conformal/checks/conformal_device_suite.mojo (lane cov-nf-c-gpu-conformal, 2026-12-01):
`mojo run` it on a GPU box (device versus host words) or a CPU build (the host side as a smoke)."""
from conformal.checks.conformal_device_suite import run_checks


def main() raises:
    run_checks()
    print("conformal device checks: PASS")
