# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# native-check: cpu
"""The standalone wrapper of randstreams/checks/randstreams_suite.mojo (a module with `main()` cannot be imported, so
the suite keeps `run_checks()` and this file only calls it). Run from the repository root:

    pixi run mojo run -D MOJOLEARN_NUMERIC_IDENTICAL=1 -I . randstreams/checks/randstreams_main.mojo
"""
from randstreams.checks.randstreams_suite import run_checks


def main() raises:
    run_checks()
    print("PASS randstreams native checks (layout, one body, moments, integers, permutation, Sobol, Halton)")
