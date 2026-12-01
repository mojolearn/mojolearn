# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The standalone wrapper of medimg/checks/region_suite.mojo:

    pixi run mojo run -I . -D MOJOLEARN_NUMERIC_IDENTICAL=1 -D MOJOLEARN_COLUMN_CPU medimg/checks/region_check.mojo
"""
from medimg.checks.region_suite import run_checks


def main() raises:
    run_checks()
    print("PASS medimg regions and morphology")
