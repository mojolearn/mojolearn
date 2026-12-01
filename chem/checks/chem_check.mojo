# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The chem family's host checks, standalone (lane nf-chem, 2026-12-01): chem/checks/chem_suite.mojo `run_checks`.

    pixi run mojo run -I . chem/checks/chem_check.mojo
"""
from chem.checks.chem_suite import run_checks


def main() raises:
    run_checks()
