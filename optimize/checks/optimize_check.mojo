# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The standalone wrapper of optimize/checks/optimize_suite.mojo (lane nf-lpqp):

    tools/with_identical_mode.sh pixi run mojo run -I . -D MOJOLEARN_COLUMN_CPU optimize/checks/optimize_check.mojo
    tools/with_identical_mode.sh pixi run mojo run -I . optimize/checks/optimize_check.mojo      (a GPU box)
"""
from optimize.checks.optimize_suite import run_checks


def main() raises:
    run_checks()
