# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Standalone runner of the random survival forest's native checks (survx/checks/rsf_suite.mojo): build with and
without -D MOJOLEARN_COLUMN_CPU (lane nf-portfolio-rsf, 2026-12-01)."""
from survx.checks.rsf_suite import run_checks


def main() raises:
    run_checks()
